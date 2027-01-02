# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import argparse
import os
import random
import time
import warnings
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn as nn
import torchvision.models as models
from rich.table import Table
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils import console, get_train_loader_and_sampler, get_val_loader_and_sampler, train, validate

import modelopt.torch.opt as mto
import modelopt.torch.quantization as mtq

# Suppress known ModelOpt PTQ warnings
warnings.filterwarnings(
    "ignore",
    message="Distributed training is initialized but no parallel_state is set",
    category=UserWarning,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CNN QAT using ModelOpt")
    # Data paths
    data_hint = "Path to the %s dataset (ImageNet-style, with subfolders per class)"
    parser.add_argument("--train-data-path", type=Path, required=True, help=data_hint % "Training")
    parser.add_argument("--val-data-path", type=Path, required=True, help=data_hint % "Validation")
    parser.add_argument(
        "--model",
        choices=["resnet50", "efficientnet_v2_m"],
        default="resnet50",
        help="TorchVision model to quantize, with its ImageNet pre-trained weights",
    )
    # Hyperparameters
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size per GPU/process")
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader workers per GPU/process"
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    # Reproducibility
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--placement",
        choices=["module", "graph"],
        default="module",
        help="Quantizer placement: 'module' quantizes the inputs and weights of Conv/Linear modules; "
        "'graph' exports the model and places quantizers where ModelOpt's ONNX path places Q/DQ "
        "for TensorRT, including residual adds and pooling (requires nvidia-modelopt[onnx])",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path.cwd(), help="Directory to save the checkpoints"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA devices found. At least one GPU is required.")

    # torchrun sets these; a plain `python` launch falls back to a single process on GPU 0
    # (select another GPU with CUDA_VISIBLE_DEVICES).
    args.rank = int(os.environ.get("RANK", 0))
    args.world_size = int(os.environ.get("WORLD_SIZE", 1))
    args.multi_gpu = args.world_size > 1

    # Seed and cuDNN settings
    random.seed(args.seed + args.rank)
    torch.manual_seed(args.seed + args.rank)
    cudnn.benchmark = True

    # Create output directory if it doesn't exist
    if args.rank == 0 and args.output_dir and not args.output_dir.exists():
        args.output_dir.mkdir(parents=True, exist_ok=True)

    main_worker(args)


def main_worker(args: argparse.Namespace) -> None:
    def log(msg: str) -> None:
        if args.rank == 0:
            console.print(msg)

    # Setup device
    torch.cuda.manual_seed_all(args.seed + args.rank)

    # Initialize DDP if multi-gpu
    if args.multi_gpu:
        dist.init_process_group(backend="nccl")

    # Load model and initialize loss
    model = models.get_model(args.model, weights="IMAGENET1K_V1").cuda()
    criterion = nn.CrossEntropyLoss().cuda()

    # Validation loaders: one for calibration (0 workers), one for eval
    val_calib_loader, _ = get_val_loader_and_sampler(args, num_workers=0)
    val_loader, _ = get_val_loader_and_sampler(args)

    # FP32 baseline evaluation
    log("Evaluating FP32 baseline...")
    orig_acc = validate(model, val_loader, criterion, args)
    log(f"Original FP32 model accuracy: {orig_acc:.2f}%")

    # PTQ calibration with 512 images
    log("Starting PTQ...")
    quant_cfg = mtq.INT8_DEFAULT_CFG

    def calibrate(m: nn.Module):
        m.eval()
        seen = 0
        with torch.no_grad():
            for images, _ in val_calib_loader:
                m(images.cuda(non_blocking=True))
                seen += images.size(0)
                if seen >= 512:
                    break

    if args.placement == "graph":
        # The model is captured with torch.export; the batch dimension stays dynamic so that
        # partial last batches still run.
        example = next(iter(val_calib_loader))[0].cuda()
        dynamic_shapes = ({0: torch.export.Dim.DYNAMIC},) if args.batch_size > 1 else None
        model = mtq.quantize_graph(
            model, quant_cfg, (example,), calibrate, dynamic_shapes=dynamic_shapes
        )
    else:
        model = mtq.quantize(model, quant_cfg, calibrate)
    ptq_acc = validate(model, val_loader, criterion, args)
    log(f"PTQ model accuracy: {ptq_acc:.2f}%")

    # Wrap model for QAT
    if args.multi_gpu:
        dist.barrier()
        if args.placement == "graph":
            model = mtq.convert_graph_sync_batchnorm(model)
        else:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()])
        log("DDP initialized")

    # Initialize QAT data, optimizer, scheduler
    train_loader, _ = get_train_loader_and_sampler(args)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)

    best_acc = 0.0
    start = time.time()
    log(f"Starting QAT for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        log(f"Epoch {epoch}/{args.epochs}")
        train(model, train_loader, criterion, optimizer, epoch - 1, args)
        scheduler.step()
        acc = validate(model, val_loader, criterion, args)
        if args.rank == 0:
            console.print(f"Epoch {epoch} QAT accuracy: {acc:.2f}%")
            if acc > best_acc:
                best_acc = acc
                ckpt_path = args.output_dir / f"{args.model}_qat_epoch_{epoch}.pth"
                to_save = model.module if hasattr(model, "module") else model
                mto.save(to_save, ckpt_path)
                console.print(f"Saved best QAT model: {ckpt_path} (Acc: {best_acc:.2f}%)")

    if args.rank == 0:
        table = Table(title=f"{args.model} accuracy (Acc@1, %)")
        table.add_column("Model")
        table.add_column("Acc@1", justify="right")
        table.add_row("FP32", f"{orig_acc:.2f}")
        table.add_row("PTQ", f"{ptq_acc:.2f}")
        table.add_row("QAT (best)", f"{best_acc:.2f}")
        console.print(table)
    log(f"Training complete in {time.time() - start:.2f}s")
    if args.multi_gpu:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
