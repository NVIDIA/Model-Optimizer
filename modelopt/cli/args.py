# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Standard command-line arguments shared by ModelOpt tools.

Each ``add_*_args`` function adds one group of arguments to an ``argparse`` parser, so a tool
composes the groups it needs and every tool spells them the same way. Multi-word flags are also
registered with dashes: vLLM's ``FlexibleArgumentParser`` rewrites ``--foo_bar`` to ``--foo-bar``
before matching.

This module is experimental and subject to change: the groups, their parameters and their flags may
still change while the ``modelopt`` command they are built for takes shape.
"""

import argparse

__all__ = ["add_model_args"]

# The example scripts' own spellings of the model flags from before add_model_args, by role, so
# their existing command lines keep working. add_model_args's docstring table lists them too.
_OLD_MODEL_FLAGS: dict[str | None, tuple[str, ...]] = {
    None: ("--pyt_ckpt_path", "--hf_model_name_or_path"),
    "student": ("--student_hf_path",),
    "teacher": ("--teacher_hf_path",),
}


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    role: str | None = None,
    required: bool = True,
    help_text: str | None = None,
    add_trust_remote_code: bool = True,
) -> None:
    """Add the model to load, ``--model_name_or_path``, and ``--trust_remote_code`` to *parser*.

    The arguments it adds and every spelling each accepts. Each is stored under its flag's name,
    e.g. ``args.model_name_or_path``.

    ==========================  ================================  =================================
    Added when                  Flag                              Also accepted
    ==========================  ================================  =================================
    ``role=None``               ``--model_name_or_path``          ``--model-name-or-path``,
                                                                  ``--model``,
                                                                  ``--pyt_ckpt_path``,
                                                                  ``--pyt-ckpt-path``,
                                                                  ``--hf_model_name_or_path``,
                                                                  ``--hf-model-name-or-path``
    ``role="student"``          ``--student_model_name_or_path``  ``--student-model-name-or-path``,
                                                                  ``--student_hf_path``,
                                                                  ``--student-hf-path``
    ``role="teacher"``          ``--teacher_model_name_or_path``  ``--teacher-model-name-or-path``,
                                                                  ``--teacher_hf_path``,
                                                                  ``--teacher-hf-path``
    any other ``role``          ``--<role>_model_name_or_path``   ``--<role>-model-name-or-path``
    ``add_trust_remote_code``   ``--trust_remote_code``           ``--trust-remote-code``
    ==========================  ================================  =================================

    The model flag takes a Hugging Face model ID or a local checkpoint directory;
    ``--trust_remote_code`` is a ``store_true`` flag. ``--pyt_ckpt_path``,
    ``--hf_model_name_or_path``, ``--student_hf_path`` and ``--teacher_hf_path`` are the example
    scripts' older spellings, kept so their existing command lines still work.

    Args:
        role: For a tool that takes several models, the model this call adds (see the table). A
            role gets no ``--model``, which would be ambiguous between roles.
        add_trust_remote_code: Whether to add ``--trust_remote_code`` too. Pass ``False`` for a
            second model of the same tool, which already added it.

    Example:
        .. code-block:: python

            parser = argparse.ArgumentParser()
            add_model_args(parser)
            add_model_args(parser, role="teacher", add_trust_remote_code=False)
            args = parser.parse_args(
                ["--model", "Qwen/Qwen3-8B", "--teacher_model_name_or_path", "Qwen/Qwen3-32B"]
            )
            args.model_name_or_path, args.teacher_model_name_or_path
    """
    dest = f"{role}_model_name_or_path" if role else "model_name_or_path"
    spellings = [f"--{dest}", *([] if role else ["--model"]), *_OLD_MODEL_FLAGS.get(role, ())]
    subject = f"The {role} model" if role else "The model"
    parser.add_argument(
        # Each spelling followed by its dashed form; dict.fromkeys drops the second --model.
        *dict.fromkeys(form for flag in spellings for form in (flag, flag.replace("_", "-"))),
        dest=dest,
        required=required,
        help=help_text
        or f"{subject} to load: a Hugging Face model ID or a local checkpoint directory.",
    )
    if add_trust_remote_code:
        parser.add_argument(
            "--trust_remote_code",
            "--trust-remote-code",
            action="store_true",
            help="Run the model's own code from its checkpoint; only for checkpoints you trust.",
        )
