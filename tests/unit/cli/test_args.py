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

"""Tests for modelopt/cli/args.py."""

import argparse
import warnings

import pytest

from modelopt.cli import add_model_args


def _parser(**kwargs) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    add_model_args(parser, **kwargs)
    return parser


@pytest.mark.parametrize("legacy_flags", [(), ("--pyt_ckpt_path",)])
@pytest.mark.parametrize("flag", ["--model_name_or_path", "--model"])
def test_model_flags_set_model_name_or_path_without_warning(flag, legacy_flags):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        args = _parser(legacy_flags=legacy_flags).parse_args([flag, "org/model"])
    assert args.model_name_or_path == "org/model"
    assert not args.trust_remote_code


@pytest.mark.parametrize(
    ("role", "legacy_flag"),
    [
        (None, "--pyt_ckpt_path"),
        (None, "--hf_model_name_or_path"),
        ("student", "--student_hf_path"),
    ],
)
def test_legacy_flag_still_works_and_warns(role, legacy_flag):
    dest = f"{role}_model_name_or_path" if role else "model_name_or_path"
    parser = _parser(role=role, legacy_flags=(legacy_flag,))

    with pytest.warns(FutureWarning, match=f"{legacy_flag} is deprecated .* Use --{dest} instead"):
        args = parser.parse_args([legacy_flag, "org/model"])

    assert getattr(args, dest) == "org/model"


def test_legacy_flags_are_opt_in_and_hidden():
    with pytest.raises(SystemExit):
        _parser().parse_args(["--pyt_ckpt_path", "org/model"])
    help_text = _parser(legacy_flags=("--pyt_ckpt_path",)).format_help()
    assert "--model_name_or_path" in help_text
    assert "--pyt_ckpt_path" not in help_text


def test_legacy_flag_cannot_be_combined_with_the_model_flag():
    parser = _parser(legacy_flags=("--pyt_ckpt_path",))
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "org/a", "--pyt_ckpt_path", "org/b"])


@pytest.mark.parametrize(
    ("dashed", "value"), [("--model-name-or-path", ["org/other"]), ("--trust-remote-code", [])]
)
def test_flags_have_no_dashed_spellings(dashed, value, capsys):
    with pytest.raises(SystemExit):
        _parser().parse_args(["--model", "org/model", dashed, *value])
    assert f"unrecognized arguments: {dashed}" in capsys.readouterr().err


def test_trust_remote_code_is_opt_in():
    assert _parser().parse_args(["--model", "org/model", "--trust_remote_code"]).trust_remote_code


@pytest.mark.parametrize("legacy_flags", [(), ("--pyt_ckpt_path",)])
def test_model_is_required_unless_said_otherwise(legacy_flags, capsys):
    with pytest.raises(SystemExit):
        _parser(legacy_flags=legacy_flags).parse_args([])
    error = capsys.readouterr().err
    assert "--model_name_or_path" in error
    assert "--pyt_ckpt_path" not in error
    parser = _parser(required=False, legacy_flags=legacy_flags)
    assert parser.parse_args([]).model_name_or_path is None


def test_roles_compose_into_one_parser():
    parser = argparse.ArgumentParser()
    add_model_args(parser, role="student", legacy_flags=("--student_hf_path",))
    add_model_args(
        parser, role="teacher", add_trust_remote_code=False, legacy_flags=("--teacher_hf_path",)
    )

    args = parser.parse_args(
        ["--student_model_name_or_path", "org/small", "--teacher_model_name_or_path", "org/big"]
    )

    assert (args.student_model_name_or_path, args.teacher_model_name_or_path) == (
        "org/small",
        "org/big",
    )
    # A role takes no --model alias: it would be ambiguous between roles.
    with pytest.raises(SystemExit):
        parser.parse_args(["--model", "org/small", "--teacher_model_name_or_path", "org/big"])
