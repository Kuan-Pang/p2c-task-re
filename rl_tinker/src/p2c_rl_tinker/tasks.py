"""The tasks of a rewardkit dataset as training problems: the prompt the solver sees, and the folder whose
tests/ grade its answer.

    tasks = load_tasks("outputs/datasets/m1_atlas_rr106_defs_rewardkit")
    tasks[0].prompt        # instruction.md without its canary line: the single-shot agent's one user message

Harbor loads the task definition and provides the same instruction it gives a single-shot agent.
The training adapter consumes this text without starting a Harbor agent or environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from harbor.models.task.task import Task as HarborTask
from harbor.models.task.task import strip_canary as strip_canary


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
        try:
            task = HarborTask(folder)
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid Harbor task {folder}: {exc}") from exc
        if task.has_steps:
            raise ValueError(f"{folder} declares task steps. The training adapter expects one instruction.")
        if not (folder / "tests/test.sh").is_file():
            raise ValueError(f"{folder} has no tests/test.sh")
        metadata = task.config.metadata
        tasks.append(
            Task(
                name=folder.name,
                folder=folder,
                family=str(metadata.get("family", "unknown")),
                paper_id=str(metadata.get("paper_id", "")),
                prompt=task.instruction,
            )
        )
    if not tasks:
        raise ValueError(f"{root} holds no task folders (none has a task.toml)")
    return tasks
