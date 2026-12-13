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

"""Deterministic checks for the NeMo Gym evaluation guidance and the skills that point at it.

The behavior cases in each skill's ``evals/evals.json`` are judged by a model; these tests pin the
structure they depend on: the guidance covers Gym only and routes to no tool, its generic references
stay tool-neutral, the skills that must reach it still do, and the NEL files keep the rules NEL runs
rely on.
"""

import json
import re
from pathlib import Path

import pytest

_SKILLS = Path(__file__).resolve().parents[2]
_ROOT = _SKILLS.parent
_GUIDANCE = _SKILLS / "modelopt-eval-guidance"
_GUIDANCE_FILES = sorted(p for p in _GUIDANCE.rglob("*.md") if "tests" not in p.parts)
# the guidance covers the Gym path: its entry file and the two Gym references may name Gym; the other
# references stay worded for any tool
_GYM_FILES = {"SKILL.md", "running-with-gym.md", "interpreting-results.md"}
_GENERIC_FILES = [p for p in _GUIDANCE_FILES if p.name not in _GYM_FILES]


def _text(path):
    return Path(path).read_text()


def test_guidance_has_the_expected_files():
    names = {p.name for p in (_GUIDANCE / "references").glob("*.md")}
    assert names >= {
        "doom-loops.md",
        "external-baseline-check.md",
        "interpreting-results.md",
        "quantization-benchmarks.md",
        "run-validity.md",
        "running-with-gym.md",
    }
    # skill tests are stdlib-only, so check the YAML rule that broke here: a plain one-line value
    # must not contain ": " (block and quoted values may)
    for skill in ("modelopt-eval-guidance", "eval-guidance"):
        frontmatter = _text(_SKILLS / skill / "SKILL.md").split("---", 2)[1]
        assert f"\nname: {skill}\n" in frontmatter
        for key, _, value in (
            line.partition(": ") for line in frontmatter.splitlines() if line[:1].isalpha()
        ):
            value = value.strip()
            if value and value[0] not in "|>'\"":
                assert ": " not in value, f"{skill}: unquoted ': ' in {key}"


@pytest.mark.parametrize("path", _GUIDANCE_FILES, ids=lambda p: str(p.relative_to(_GUIDANCE)))
def test_guidance_relative_links_resolve(path):
    for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", _text(path)):
        if target.startswith(("http", "mailto")):
            continue
        assert (path.parent / target).resolve().exists(), f"{path.name}: broken link {target}"


# NEL runs follow their own skills, so the guidance must not instruct NEL commands.
_TOOL_SPECIFIC = [
    r"`nel (run|status|info|ls)",
    r"\bnemo-evaluator-launcher (run|status)",
    r"NEMO_EVALUATOR_TRUST_PRE_CMD",
]


@pytest.mark.parametrize("path", _GUIDANCE_FILES, ids=lambda p: str(p.relative_to(_GUIDANCE)))
def test_guidance_is_tool_neutral(path):
    text = _text(path)
    for pattern in _TOOL_SPECIFIC:
        assert not re.search(pattern, text, re.IGNORECASE), f"{path.name}: matches {pattern}"


# Generic text names no tool at all: the guidance keeps its Gym facts in the two Gym references and the
# other skills keep theirs in references/tools/<tool>.md (and the gate adapters), so retiring a tool is
# deleting its files, not editing the generic text.
_NAMED_TOOLS = [
    r"\bNEL\b",
    r"\bnemo[- ]?gym\b",
    r"nemo[-_]evaluator",
    r"nemo-skills",
    r"nemo_evaluator_config",
]


@pytest.mark.parametrize("path", _GENERIC_FILES, ids=lambda p: str(p.relative_to(_GUIDANCE)))
def test_generic_guidance_names_no_tool(path):
    text = _text(path)
    for pattern in _NAMED_TOOLS:
        assert not re.search(pattern, text, re.IGNORECASE), f"{path.name}: names a tool ({pattern})"


# The skills that carry tool-specific facts keep them under references/tools/ (and the gate adapters).
_GENERIC_SKILLS = (
    "modelopt-compare-results",
    "modelopt-monitor",
    "modelopt-day0-release",
    "modelopt-quant-recipe-search",
)


def _generic_skill_files(name):
    root = _SKILLS / name
    files = [
        p
        for p in list(root.rglob("*.md")) + list(root.glob("scripts/*.py"))
        if "tests" not in p.parts
        and "tools" not in p.relative_to(root).parts
        and not p.name.endswith("_adapter.py")
    ]
    return sorted(files)


@pytest.mark.parametrize("name", _GENERIC_SKILLS)
def test_generic_skill_files_name_no_tool(name):
    for path in _generic_skill_files(name):
        text = _text(path)
        for pattern in _NAMED_TOOLS:
            assert not re.search(pattern, text, re.IGNORECASE), f"{path}: names a tool ({pattern})"


@pytest.mark.parametrize(
    "name", ["modelopt-compare-results", "modelopt-monitor", "modelopt-day0-release"]
)
def test_skills_with_tool_facts_keep_one_file_per_tool(name):
    names = {p.name for p in (_SKILLS / name / "references/tools").glob("*.md")}
    assert {"nel.md", "gym.md"} <= names


def test_nel_deletion_is_removing_files():
    """The files NEL retirement removes are exactly the tool references and the adapter."""
    adapters = {p.name for p in (_SKILLS / "modelopt-day0-release/scripts").glob("*_adapter.py")}
    assert adapters == {"nel_adapter.py", "gym_adapter.py"}


def test_guidance_reads_running_with_gym_before_the_first_run():
    # Agents that loaded the guidance did not open the Gym file; step 1 must say to read it first
    text = _text(_GUIDANCE / "SKILL.md")
    assert re.search(
        r"^1\. \*\*Before the first run:\*\* \[running-with-gym\.md\]", text, re.MULTILINE
    )
    assert "Do not guess its name" in text  # a tool file was once guessed wrongly
    after_run = text.index("**After each run finishes")
    assert text.index("run-validity.md", after_run) < text.index(
        "interpreting-results.md", after_run
    )


def test_guidance_covers_gym_only_and_routes_to_no_tool():
    # NEL runs load modelopt-evaluation directly; the guidance neither starts every evaluation nor picks a tool
    skill = _text(_GUIDANCE / "SKILL.md")
    description = skill.split("---", 2)[1]
    assert "NeMo Gym evaluations" in description and "Start here" not in description
    assert "about to run" in description and "results are being judged" in description
    assert not re.search(r"\bNEL\b|modelopt-evaluation|modelopt-launching-evals", skill)
    assert not (_GUIDANCE / "references/tools").exists()


def test_run_validity_leaves_the_fault_rule_to_the_tool():
    text = _text(_GUIDANCE / "references/run-validity.md")
    assert "What counts as an evaluation fault is the tool's rule" in text
    assert "Do not add a response-level invalidation of your own" in text


# Skills that must reach the guidance, so a later edit cannot silently cut the link.
@pytest.mark.parametrize(
    "path",
    [
        _ROOT / ".claude/agents/modelopt-model-evaluator.md",
        _ROOT / ".codex/agents/modelopt_model_evaluator.toml",
        _SKILLS / "modelopt-day0-release/SKILL.md",
        _SKILLS / "modelopt-quant-recipe-search/SKILL.md",
    ],
    ids=lambda p: str(p.relative_to(_ROOT)),
)
def test_skills_point_at_the_guidance(path):
    assert "modelopt-eval-guidance" in _text(path)


def test_nel_files_keep_the_rules_nel_runs_rely_on():
    nel = _SKILLS / "modelopt-evaluation"
    validation = _text(nel / "references/run-validation.md")
    for needle in (
        "Bounded Evaluation-Failure Policy",
        "NEL Timeout and Resume Behavior",
        "External Baseline Sanity Check",
        "Timeout and Output-Limit Accounting",
        "NEL Diagnostics",
    ):
        assert needle in validation
    assert "run-validation.md" in _text(nel / "SKILL.md")
    assert "65536" in _text(nel / "references/model-card-research.md")  # NEL numeric fallback
    for name in ("doom_loops.md", "quantization-benchmarks.md"):
        assert (nel / "references" / name).is_file()


def test_evaluator_role_defaults_to_nel_and_points_at_the_skills():
    role = _text(_ROOT / ".claude/agents/modelopt-model-evaluator.md")
    assert "NEL, the default" in role
    for pointer in (
        "modelopt-eval-guidance/SKILL.md",
        "modelopt-compare-results/SKILL.md",
        "common/workspace-management.md",
    ):
        assert pointer in role


# Logic belongs in the skills, so any user of the skills gets it; the subagent files carry only the
# scope, the pointers and the handoff contract. These phrases moved from the evaluator role into the guidance.
_MOVED_FROM_THE_ROLE = [
    "retained PTQ smoke server",
    "Never report scores from an incomplete or invalid run",
    "export of the results to MLflow",
    "serving record",
    "tool-managed deployments",
]


@pytest.mark.parametrize(
    "path",
    [
        _ROOT / ".claude/agents/modelopt-model-evaluator.md",
        _ROOT / ".codex/agents/modelopt_model_evaluator.toml",
    ],
    ids=lambda p: p.name,
)
def test_evaluator_role_holds_no_evaluation_logic(path):
    role = _text(path).lower()
    for phrase in _MOVED_FROM_THE_ROLE:
        assert phrase.lower() not in role, f"{path.name} still carries: {phrase}"
    assert len(role.split()) < 220, "the evaluator role is growing again; put the logic in a skill"


def test_the_moved_rules_are_in_the_guidance():
    guidance = " ".join(
        _text(_GUIDANCE / name).lower() for name in ("SKILL.md", "references/running-with-gym.md")
    )
    for phrase in _MOVED_FROM_THE_ROLE:
        assert phrase.lower() in guidance, phrase


@pytest.mark.parametrize(
    "path", sorted((_ROOT / ".claude/agents").glob("*.md")), ids=lambda p: p.name
)
def test_no_subagent_file_is_a_workflow(path):
    body = _text(path).split("---", 2)[2]
    assert len(body.split()) < 260, f"{path.name}: move workflow text into a skill"


def test_monitor_keeps_each_tools_check_in_its_reference():
    monitor = _text(_SKILLS / "modelopt-monitor/SKILL.md")
    assert "references/tools/" in monitor
    nel = _text(_SKILLS / "modelopt-monitor/references/tools/nel.md")
    assert "type: nel" in nel and "nel status" in nel and "names no evaluation tool" in nel
    gym = _text(_SKILLS / "modelopt-monitor/references/tools/gym.md")
    assert "type: gym" in gym and "run-and-babysit-eval" in gym


def test_compare_results_keeps_each_tools_rules_in_its_reference():
    nel = _text(_SKILLS / "modelopt-compare-results/references/tools/nel.md")
    assert "Score Extraction" in nel and "run-validation.md" in nel
    gym = _text(_SKILLS / "modelopt-compare-results/references/tools/gym.md")
    assert "<agent>/mean/reward" in gym and "nemo-gym-analyzing-results" in gym


def test_gym_score_texts_defer_to_the_headline_table():
    # mean/reward is SciCode's whole-problem accuracy; calling it the headline led an agent to report 12.86, not ~47
    gym = _text(_GUIDANCE / "references/interpreting-results.md")
    assert "headline score is the metric `<agent>/mean/reward`" not in gym
    assert "secondary" not in _text(_GUIDANCE / "references/run-validity.md").lower()
    compare = _text(_SKILLS / "modelopt-compare-results/references/tools/gym.md")
    assert "Which metric is the headline" in compare


def test_guidance_names_the_current_gym_skills():
    # Gym renamed nemo-gym-score-triage and promoted run-and-babysit-eval; the old names are one-line redirects
    gym = _text(_GUIDANCE / "references/running-with-gym.md")
    assert "nemo-gym-run-and-babysit-eval" in gym and "nemo-gym-analyzing-results" in gym
    assert "https://github.com/NVIDIA-NeMo/Gym" in gym and "`skills/` directory" in gym


def test_recipe_search_points_at_each_tools_evaluation_skills():
    text = _text(_SKILLS / "modelopt-quant-recipe-search/SKILL.md")
    assert "modelopt-evaluation" in text and "modelopt-eval-guidance" in text


# General skills are used outside the Day 0 program, so they must reach the evaluation skills
# directly and must not depend on the Day 0 subagent definitions.
@pytest.mark.parametrize(
    "name",
    [
        "modelopt-quant-recipe-search",
        "modelopt-compare-results",
        "modelopt-monitor",
        "modelopt-eval-guidance",
        "modelopt-day0-release",
    ],
)
def test_general_skills_do_not_depend_on_the_day0_evaluator_role(name):
    for path in sorted((_SKILLS / name).rglob("*.md")) + sorted((_SKILLS / name).rglob("*.json")):
        if "tests" in path.parts:
            continue
        assert "evaluator role" not in _text(path).lower(), str(path.relative_to(_SKILLS))


@pytest.mark.parametrize(
    "path",
    [_SKILLS / "common/workspace-management.md", _SKILLS / "common/remote-execution.md"],
    ids=lambda p: p.name,
)
def test_common_skills_do_not_describe_evaluation_as_nel_only(path):
    text = _text(path)
    assert "Evaluation: NEL artifacts" not in text
    assert "A wedged NEL job is" not in text


# Only the skills whose cases were written for this change; the other skills keep their own formats.
_CASE_FILES = [
    _SKILLS / name / "evals/evals.json"
    for name in (
        "modelopt-eval-guidance",
        "modelopt-monitor",
        "modelopt-quant-recipe-search",
        "modelopt-compare-results",
        "modelopt-day0-release",
    )
]


@pytest.mark.parametrize("path", _CASE_FILES, ids=lambda p: p.parent.parent.name)
def test_eval_cases_are_well_formed(path):
    # A file keeps one of the two case formats in use under skills/: id/question/expected_skill or
    # name/skills/query. Either way a case needs a unique id, a prompt and behaviors to judge.
    cases = json.loads(path.read_text())
    ids = [c.get("id") or c.get("name") for c in cases]
    assert all(ids) and len(ids) == len(set(ids)), "missing or duplicate eval case ids"
    for c in cases:
        prompt = c.get("question") or c.get("query")
        # a negative case ("must not trigger") has expected_skill null, so only its presence is required
        assert "expected_skill" in c or c.get("skills"), c.get("id") or c.get("name")
        assert prompt and c["expected_behavior"], c.get("id") or c.get("name")
