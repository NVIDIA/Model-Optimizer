# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Preview generations of a Hugging Face model, such as before and after it is quantized."""

import os
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any

from transformers import AutoImageProcessor, AutoProcessor

from modelopt.torch.models import get_ptq_spec, hf_model_type
from modelopt.torch.utils.distributed import all_reduce, distribution_plan

__all__ = [
    "generate_excludes_prompt",
    "keep_the_experts_implementation",
    "preview_generate_kwargs",
    "run_text_only_generation",
    "run_vl_preview_generation",
    "run_vlm_preview",
]


def preview_generate_kwargs(model) -> dict[str, Any]:
    """Extra ``generate`` kwargs that keep every rank of a sharded model decoding a preview.

    Each rank previews the first sample of its own calibration shard, so the ranks finish at
    different steps. A model its plan shards runs a collective in every forward (the routed experts'
    all-to-all, FSDP2's all-gathers): a rank that stopped decoding would leave the others blocked in
    it. ``synced_gpus`` keeps every rank stepping until all of them have finished.
    """
    plan = distribution_plan(model)
    sharded = plan.world_size > 1 and (plan.is_expert_parallel or plan.is_fsdp_dense)
    return {"synced_gpus": True} if sharded else {}


@contextmanager
def keep_the_experts_implementation(model) -> Generator[None, None, None]:
    """Keep ``generate`` from switching a MoE's experts to ``batched_mm`` while it decodes.

    On a GPU, ``generate`` runs the experts of a ``grouped_mm`` MoE on ``batched_mm`` for the
    decoding stage and switches them back (``_optimize_model_for_decode``, Transformers 5.0 and
    later). Two things follow. ModelOpt's quantizers sit on the ``eager``, ``grouped_mm`` and
    ``torch_a2a`` forwards, which ``batched_mm`` bypasses, so the preview after PTQ would decode on
    unquantized experts. And Transformers refuses the switch for an FSDP2-wrapped model, whose class
    is a subclass built outside its modeling module: ``FSDPQwen3MoeForCausalLM does not support
    setting experts implementation``. Every module of the model that has the hook is kept from it:
    a model can generate through a submodule, as a Nemotron-VL model's ``chat`` generates through
    its language model.
    """
    modules = [m for m in model.modules() if hasattr(m, "_optimize_model_for_decode")]
    # Put back what each module itself held, if anything: a nested use, or a hook bound per instance.
    own = [(module, vars(module).get("_optimize_model_for_decode")) for module in modules]
    for module in modules:
        module._optimize_model_for_decode = nullcontext
    try:
        yield
    finally:
        for module, held in own:
            if held is None:
                del module._optimize_model_for_decode
            else:
                module._optimize_model_for_decode = held


def run_vlm_preview(
    full_model,
    tokenizer,
    input_ids,
    pyt_ckpt_path,
    stage_name,
    allow_fallback=False,
    trust_remote_code=False,
    images_dir=None,
):
    """Run text-only and VL preview generation for VLM wrappers.

    A VLM wrapper is a model whose ``PTQSpec`` sets ``vlm_wrapper``, which ``hf_ptq.py`` checks
    before calling this. Its image preview passes the model only some of the processor's outputs:
    see :func:`run_vl_preview_generation`.

    Args:
        full_model: The full VL model
        tokenizer: The tokenizer
        input_ids: Input tensor for generation
        pyt_ckpt_path: Path to the model checkpoint
        stage_name: Description of the stage (e.g., "before quantization", "after quantization")
        allow_fallback: Whether to allow fallback to standard generate on failure
        trust_remote_code: Whether to trust remote code for Huggingface models and tokenizers
        images_dir: The directory of sample images for the VL preview, skipped without one
    Returns:
        Generated text response or None if generation failed
    """
    with keep_the_experts_implementation(full_model):
        print(f"Running text-only preview generation for the VLM wrapper ({stage_name})...")
        question = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        lockstep = preview_generate_kwargs(full_model)
        generation_config = {
            "max_new_tokens": 100,
            "do_sample": False,
            "eos_token_id": tokenizer.eos_token_id,
            **lockstep,
        }

        # Try text-only generation (may fail for encoder-decoder models)
        text_response = run_text_only_generation(
            full_model, tokenizer, question, generation_config, pyt_ckpt_path, trust_remote_code
        )

        generated_ids = None
        if text_response is not None:
            print(f"✅ Text-only generation successful: {text_response[:100]}...")
            generated_ids = text_response
        elif allow_fallback:
            print("Text-only generation failed, falling back to standard generate...")
            generated_ids = full_model.generate(input_ids, max_new_tokens=100, **lockstep)

        # Run additional VL test with images
        print(f"Running additional VL test with images ({stage_name})...")
        run_vl_preview_generation(
            full_model,
            tokenizer,
            pyt_ckpt_path,
            stage_name,
            trust_remote_code,
            lockstep,
            images_dir=images_dir,
        )

        return generated_ids


def generate_excludes_prompt(model) -> bool:
    """Return whether ``model.generate()`` returns only the decoder sequence, without the prompt.

    True for encoder-decoder models, so ``hf_ptq.py`` decodes their preview output whole instead
    of slicing off a prompt-length prefix. A model whose spec says ``generate()`` includes the
    prompt, though it is structurally encoder-decoder, is excluded (AR-style decode applies).
    """
    config = model.config
    includes_prompt = get_ptq_spec(hf_model_type(config)).generate_includes_prompt
    return bool(getattr(config, "is_encoder_decoder", False)) and includes_prompt is None


def _load_sample_image(images_dir):
    """The first sample image in ``images_dir`` that opens, or None, saying why there is none."""
    from PIL import Image  # pillow is optional: only the image preview needs it

    if not os.path.exists(images_dir):
        print(f"❌ Warning: Images directory not found at {images_dir}")
        return None

    # Use single image for VL preview to avoid shape mismatch issues
    image_files = ["example1a.jpeg", "example1b.jpeg", "example.jpg", "test.jpg", "sample.png"]
    missing_files = []
    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        if os.path.exists(img_path):
            try:
                image = Image.open(img_path)
                print(f"  ✅ Successfully loaded: {img_file}")
                return image  # Use the first available image
            except Exception as e:
                print(f"  ⚠️  Warning: Could not open {img_file}: {e}")
                missing_files.append(f"{img_file} (corrupted)")
        else:
            missing_files.append(img_file)

    print(f"❌ Warning: No valid sample images found in {images_dir}")
    print(f"   Searched for: {', '.join(image_files)}")
    print(f"   Missing/invalid files: {', '.join(missing_files)}")
    return None


def run_vl_preview_generation(
    model,
    tokenizer,
    model_path,
    stage_name,
    trust_remote_code=False,
    generation_kwargs=None,
    images_dir=None,
):
    """Run preview generation for VL models using sample images.

    It serves the VLM wrappers of :func:`run_vlm_preview`. A model with a ``chat()`` method gets the
    image processor's features. Any other model gets ``generate()`` with only the processor's
    ``pixel_values``, ``input_ids`` and ``attention_mask``, so a model whose vision forward needs
    more, such as Qwen-VL's ``image_grid_thw``, is not supported.

    Args:
        model: The VL model
        tokenizer: The tokenizer
        model_path: Path to the model (for loading image processor)
        stage_name: Description of the stage (e.g., "before quantization")
        trust_remote_code: Whether to trust remote code for Huggingface models and tokenizers
        generation_kwargs: Extra ``generate`` kwargs, such as ``synced_gpus`` for a sharded model
        images_dir: The directory of sample images; without one the preview is skipped
    Returns:
        Generated response text for logging/comparison
    """
    try:
        print(f"Loading sample images for {stage_name} preview...")

        image = None if images_dir is None else _load_sample_image(images_dir)
        found = image is not None
        if (generation_kwargs or {}).get("synced_gpus"):
            # Each node reads the images from its own checkout, while the ranks of a sharded model
            # decode in lockstep: every rank previews, or none does.
            found = all_reduce("VL preview sample image", lambda: image is not None, all)
        if not found:
            print("   VL preview generation requires sample images to test vision capabilities.")
            print("   Skipping VL preview generation.")
            return None

        # Generate response
        question = "Describe this image briefly."  # Updated for single image
        generation_config = {
            "max_new_tokens": 50,
            "do_sample": False,
            "eos_token_id": tokenizer.eos_token_id,
            **(generation_kwargs or {}),
        }

        print(f"Generating VL response ({stage_name})...")

        # Try to detect the VL model has chat method or generate method
        if hasattr(model, "chat"):
            image_processor = AutoImageProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )

            image_features = image_processor([image])  # Pass as list with single image

            # Move image features to the same device as the model
            model_device = model.device
            for key, value in image_features.items():
                if hasattr(value, "to"):  # Check if it's a tensor
                    image_features[key] = value.to(model_device)
                    print(f"    Moved {key} to {model_device}")

            response = model.chat(
                tokenizer=tokenizer,
                question=question,
                generation_config=generation_config,
                **image_features,
            )
        else:
            processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )

            # Use chat template if available, otherwise fall back to default task prompt
            if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
                messages = [
                    {"role": "system", "content": "/no_think"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": "",
                            },
                            {
                                "type": "text",
                                "text": question,
                            },
                        ],
                    },
                ]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                # For models without chat templates (e.g., encoder-decoder VL models),
                # use the tokenizer's bos/eos tokens as a minimal prompt
                prompt = (tokenizer.bos_token or "") + question

            # Process inputs using the processor with single image
            inputs = processor(
                text=[prompt],
                images=[image],  # Pass single image as list
                return_tensors="pt",
            )

            # Move inputs to the same device as the model
            model_device = model.device
            inputs = inputs.to(model_device)
            print(f"    Moved inputs to {model_device}")

            # Verify we have pixel_values for the vision encoder
            if not hasattr(inputs, "pixel_values") or inputs.pixel_values is None:
                raise ValueError(
                    "Processor did not generate pixel_values. Check processor configuration."
                )

            # Generate response using model.generate
            generated_ids = model.generate(
                pixel_values=inputs.pixel_values,
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                **generation_config,
            )

            # Decode the response (trim input tokens like in the working example)
            if generated_ids is None:
                raise ValueError("Model generate returned None")

            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            # Use processor.batch_decode if available, otherwise fall back to tokenizer
            decoder = processor if hasattr(processor, "batch_decode") else tokenizer
            output_text = decoder.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            if output_text is None or len(output_text) == 0:
                raise ValueError("Decoding returned empty output")

            response = output_text[0]

        print(f"✅ VL generation {stage_name} successful!")
        print(f"Question: {question}")
        print(f"Response: {response}")

        # Return the response for comparison/logging
        return response

    except Exception as e:
        if (generation_kwargs or {}).get("synced_gpus"):
            raise  # the other ranks of a sharded model would wait for this one in lockstep
        print(f"❌ VL preview generation {stage_name} failed: {e}")
        print("This may indicate issues with the quantized model")
        return None


def run_text_only_generation(
    model, tokenizer, question, generation_config, model_path, trust_remote_code=False
):
    """Run text-only generation for VL models, supporting both chat and generate methods.

    Args:
        model: The VL model
        tokenizer: The tokenizer
        question: The text question to ask
        generation_config: Generation configuration
        model_path: Path to the model (for loading processor if needed)
        trust_remote_code: Whether to trust remote code for Huggingface models and tokenizers
    Returns:
        Generated response text or None if failed
    """
    try:
        if hasattr(model, "chat"):
            # Use model.chat with None for images (text-only mode)
            response = model.chat(tokenizer, None, question, generation_config, history=None)
            return response
        else:
            processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )

            # Create text-only messages
            messages = [
                {"role": "system", "content": "/no_think"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question,
                        },
                    ],
                },
            ]

            # Apply chat template
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # Process text-only inputs
            inputs = processor(
                text=[prompt],
                images=None,  # No images for text-only
                return_tensors="pt",
            )

            # Move inputs to the same device as the model
            model_device = model.device
            inputs = inputs.to(model_device)

            # Generate response using model.generate
            generated_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                **generation_config,
            )

            # Decode the response (trim input tokens like in the working example)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return output_text[0]

    except Exception as e:
        if generation_config.get("synced_gpus"):
            raise  # the other ranks of a sharded model would wait for this one in lockstep
        print(f"Text-only generation failed: {e}")
        return None
