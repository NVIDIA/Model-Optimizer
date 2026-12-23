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

import json
import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_CODEX_AGENTS = _ROOT / ".codex" / "agents"
_CLAUDE_AGENTS = _ROOT / ".claude" / "agents"
_PLUGIN_MANIFEST = _ROOT / ".claude-plugin" / "plugin.json"
# A bare `references/...` path belongs to the last SKILL.md named before it.
_REFERENCED_DOC = re.compile(
    r"`((?:[\w-]+/SKILL|common/[\w-]+|(?:[\w-]+/)?references/(?:[\w-]+/)*[\w-]+)\.md)`"
)
# Roles name skill steps as "*A* and *B* steps of `<skill>/references/<file>.md`".
_NAMED_STEPS = re.compile(
    r"((?:\*[^*]+\*(?:,? and |, | through )?)+) steps? of `([\w-]+/references/[\w/-]+\.md)`"
)


def _load_claude_agent(path: Path) -> tuple[str, str]:
    text = path.read_text()
    assert text.startswith("---\n"), f"{path} has no YAML frontmatter"
    frontmatter, body = text.removeprefix("---\n").split("\n---\n", 1)
    names = [
        line.removeprefix("name: ")
        for line in frontmatter.splitlines()
        if line.startswith("name: ")
    ]
    assert len(names) == 1, f"{path} must declare exactly one name"
    return names[0], body.strip()


def _assert_references_exist(instructions: str, source: Path) -> None:
    skill_dir = None
    for match in _REFERENCED_DOC.finditer(instructions):
        reference = Path(match.group(1))
        if reference.parts[0] == "references":
            assert skill_dir is not None, f"{source}: {reference} has no owning skill"
            relative_target = skill_dir / reference
        else:
            relative_target = reference
            if reference.name == "SKILL.md":
                skill_dir = reference.parent

        for skills_root in (_ROOT / "skills", _ROOT / ".agents/skills"):
            target = skills_root / relative_target
            assert target.is_file(), f"{source} references missing file {target.relative_to(_ROOT)}"


def _assert_named_steps_exist(instructions: str, source: Path) -> int:
    matches = list(_NAMED_STEPS.finditer(instructions))
    for match in matches:
        doc = (_ROOT / "skills" / match.group(2)).read_text()
        steps = re.findall(r"^## Step \w+ — (.+)$", doc, re.MULTILINE)
        for title in re.findall(r"\*([^*]+)\*", match.group(1)):
            assert title in steps, f"{source} names a missing step of {match.group(2)}: {title}"
    return len(matches)


def test_agent_definitions_are_synchronized():
    codex = {}
    for path in _CODEX_AGENTS.glob("*.toml"):
        with path.open("rb") as file:
            agent = tomllib.load(file)
        for field in ("name", "description", "developer_instructions"):
            assert agent.get(field), f"{path} is missing {field}"
        name = agent["name"].replace("_", "-")
        assert path.stem.replace("_", "-") == name, f"{path} does not match agent name {name}"
        codex[name] = (path, agent["developer_instructions"].strip())

    claude = {}
    for path in _CLAUDE_AGENTS.glob("*.md"):
        name, instructions = _load_claude_agent(path)
        assert path.stem == name, f"{path} does not match agent name {name}"
        claude[name] = (path, instructions)

    assert codex.keys() == claude.keys()

    # The plugin installs only the agents its manifest lists.
    listed = json.loads(_PLUGIN_MANIFEST.read_text())["agents"]
    assert sorted(listed) == sorted(
        f"./{path.relative_to(_ROOT)}" for path, _ in claude.values()
    ), f"{_PLUGIN_MANIFEST} must list every agent in {_CLAUDE_AGENTS}"

    named_steps = 0
    for name, (codex_path, codex_instructions) in codex.items():
        claude_path, claude_instructions = claude[name]
        assert codex_instructions == claude_instructions, (
            f"Core instructions differ between {codex_path} and {claude_path}"
        )
        _assert_references_exist(codex_instructions, codex_path)
        named_steps += _assert_named_steps_exist(codex_instructions, codex_path)

        assert not claude_path.is_symlink(), f"{claude_path} must be canonical content"
    assert named_steps, "no agent names a skill step; update _NAMED_STEPS"
