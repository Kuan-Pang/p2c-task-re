"""The tasks of a rewardkit dataset as training problems: the prompt the solver sees, and the folder whose
tests/ grade its answer.

    tasks = load_tasks("outputs/datasets/m1_atlas_rr106_defs_rewardkit")
    tasks[0].prompt        # instruction.md without its canary line: the single-shot agent's one user message

The prompt is what Harbor gives the single-shot agent (`p2c_task_re.harbor_agent.SingleShotAgent`):
instruction.md through Harbor's `strip_canary`, copied below so this project does not depend on Harbor.
tests/test_tasks.py checks the copy against Harbor's own function on every task of both datasets.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

# harbor 0.26.0, harbor/models/task/task.py:12-31
_CANARY_LINE_RE = re.compile(r"^(<!--.*canary.*-->|#.*canary.*)$", re.IGNORECASE)


def strip_canary(text: str) -> str:
    """Harbor's `strip_canary`: drop the leading canary comment lines and the blank lines after them."""
    lines = text.split("\n")
    idx = 0
    while idx < len(lines) and _CANARY_LINE_RE.match(lines[idx].strip()):
        idx += 1
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1
    return "\n".join(lines[idx:])


@dataclass(frozen=True)
class Task:
    """One task folder: `name` is its folder name, `family` and `paper_id` its task.toml metadata."""

    name: str
    folder: Path
    family: str
    paper_id: str
    prompt: str

    @property
    def tests(self) -> Path:
        return self.folder / "tests"


def load_tasks(dataset: Path | str) -> list[Task]:
    """Every task folder of a rewardkit dataset, sorted by name. A folder without task.toml is skipped
    (the dataset's manifest.json and rewardkit.json sit beside the task folders); a task folder missing
    instruction.md or tests/test.sh is refused."""
    root = Path(dataset).resolve()
    if not root.is_dir():
        raise ValueError(f"the dataset folder {root} does not exist")
    tasks = []
    for folder in sorted(p for p in root.iterdir() if (p / "task.toml").is_file()):
        for needed in ("instruction.md", "tests/test.sh"):
            if not (folder / needed).is_file():
                raise ValueError(f"{folder} has no {needed}")
        meta = tomllib.loads((folder / "task.toml").read_text())
        metadata = meta.get("metadata", {})
        prompt = strip_canary((folder / "instruction.md").read_text())
        tasks.append(
            Task(
                name=folder.name,
                folder=folder,
                family=str(metadata.get("family", "unknown")),
                paper_id=str(metadata.get("paper_id", "")),
                prompt=prompt,
            )
        )
    if not tasks:
        raise ValueError(f"{root} holds no task folders (none has a task.toml)")
    return tasks
