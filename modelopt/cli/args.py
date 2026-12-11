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
composes the groups it needs and every tool spells them the same way.

This module is experimental and subject to change: the groups, their parameters and their flags may
still change while the ``modelopt`` command they are built for takes shape.
"""

import argparse
import warnings
from collections.abc import Sequence
from typing import Any

__all__ = ["add_model_args"]


class _LegacyFlagAction(argparse.Action):
    """``argparse`` action for a tool's older spelling of a flag, kept so its command lines work.

    Stores the value where the flag itself would, and warns that the spelling is deprecated. The
    warning is a ``FutureWarning``: Python filters out a ``DeprecationWarning`` raised from inside
    ``argparse`` by default, so the old spelling would go on working with nothing said.
    """

    def __init__(self, option_strings: Sequence[str], dest: str, *, flag: str, **kwargs: Any):
        super().__init__(option_strings, dest, **kwargs)
        self.flag = flag

    def __call__(self, parser, namespace, values, option_string=None):
        """Warn that this spelling is deprecated, then store the value as the flag would."""
        warnings.warn(
            f"{option_string} is deprecated and will be removed in a future release. Use "
            f"{self.flag} instead.",
            FutureWarning,
            stacklevel=2,
        )
        setattr(namespace, self.dest, values)


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    role: str | None = None,
    required: bool = True,
    help: str | None = None,
    add_trust_remote_code: bool = True,
    legacy_flags: Sequence[str] = (),
) -> None:
    """Add the model to load, ``--model_name_or_path``, and ``--trust_remote_code`` to *parser*.

    The arguments it adds and every spelling each accepts. Each is stored under its flag's name,
    e.g. ``args.model_name_or_path``.

    ==========================  ================================  =================================
    Added when                  Flag                              Also accepted
    ==========================  ================================  =================================
    ``role=None``               ``--model_name_or_path``          ``--model``, and the
                                                                  ``legacy_flags``
    ``role="<role>"``           ``--<role>_model_name_or_path``   the ``legacy_flags``
    ``add_trust_remote_code``   ``--trust_remote_code``
    ==========================  ================================  =================================

    The model flag takes a Hugging Face model ID or a local checkpoint directory;
    ``--trust_remote_code`` is a ``store_true`` flag.

    Args:
        role: For a tool that takes several models, the model this call adds, e.g.
            ``role="teacher"`` adds ``--teacher_model_name_or_path``. A role gets no ``--model``,
            which would be ambiguous between roles.
        add_trust_remote_code: Whether to add ``--trust_remote_code`` too. Pass ``False`` for a
            second model of the same tool, which already added it.
        legacy_flags: The tool's own older spellings of the model flag, e.g.
            ``("--pyt_ckpt_path",)``, so its existing command lines keep working. They are left
            out of ``--help``, cannot be combined with the model flag, and warn with a
            ``FutureWarning`` that names it.

    Example:
        .. code-block:: python

            parser = argparse.ArgumentParser()
            add_model_args(parser, legacy_flags=("--pyt_ckpt_path",))
            add_model_args(parser, role="teacher", add_trust_remote_code=False)
            args = parser.parse_args(
                ["--model", "Qwen/Qwen3-8B", "--teacher_model_name_or_path", "Qwen/Qwen3-32B"]
            )
            args.model_name_or_path, args.teacher_model_name_or_path
    """
    dest = f"{role}_model_name_or_path" if role else "model_name_or_path"
    flag = f"--{dest}"
    subject = f"The {role} model" if role else "The model"
    # The flag and its legacy spellings go in a group that takes at most one of them, and, when
    # required, at least one: a required flag would reject a legacy spelling given in its place.
    container = parser.add_mutually_exclusive_group(required=required) if legacy_flags else parser
    container.add_argument(
        flag,
        *([] if role else ["--model"]),
        dest=dest,
        required=required and not legacy_flags,
        help=help or f"{subject} to load: a Hugging Face model ID or a local checkpoint directory.",
    )
    for legacy_flag in legacy_flags:
        container.add_argument(
            legacy_flag, dest=dest, action=_LegacyFlagAction, flag=flag, help=argparse.SUPPRESS
        )
    if add_trust_remote_code:
        parser.add_argument(
            "--trust_remote_code",
            action="store_true",
            help="Run the model's own code from its checkpoint; only for checkpoints you trust.",
        )
