"""The M1 dataset variant for the experiment oracle: a copy of a rewardkit dataset whose task.toml carries
the answer schema, so that the oracle's `submit_answer` can check an answer without reading tests/.

    uv run python -m p2c_task_re.exp_oracle.dataset outputs/datasets/m1_bench_defs_rewardkit \\
        outputs/datasets/m1_bench_defs_oracle

Per task, two lines go at the end of `[metadata]` in task.toml, written in the TOML style of
`stages.rewardkit` (`_toml`), and read back with tomllib before anything is written:

    "answer_schema" = "<JSON>"     families.answer_fields_schema(rubric.family, rubric.core), from
                                   tests/rubric.json at build time (the agent never reads tests/)
    "answer_word_cap" = <int>      rubric.rationale_word_cap

Every other file, and every other byte of task.toml, is copied as it is. The target must not exist or be
empty: an existing dataset is never rewritten. The copy is built beside the target and moved into place
whole, and `exp_oracle_dataset.json` at its top records the source and what was added. (stages.rewardkit
says to re-run it rather than edit its task.toml; this is a separate variant folder, not such an edit.)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from p2c_task_re.families import answer_fields_schema
from p2c_task_re.stages.rewardkit import _toml

__all__ = ["ADDED_KEYS", "RECORD_NAME", "DatasetError", "build_variant", "metadata_lines", "with_metadata"]

ADDED_KEYS = ("answer_schema", "answer_word_cap")
RECORD_NAME = "exp_oracle_dataset.json"


class DatasetError(ValueError):
    """The source or the target cannot be used."""


def metadata_lines(rubric: dict[str, Any]) -> dict[str, Any]:
    """The values added to `[metadata]`, from a task's rubric.json."""
    schema = answer_fields_schema(rubric["family"], rubric["core"])
    return {
        "answer_schema": json.dumps(schema, ensure_ascii=False),
        "answer_word_cap": int(rubric["rationale_word_cap"]),
    }


def with_metadata(task_toml: str, added: dict[str, Any]) -> str:
    """task.toml with `added` written as the last lines of its `[metadata]` table; every other line kept.
    Raises DatasetError when there is no `[metadata]` table, a key is there already, or the result does
    not read back as the source plus `added`."""
    source = tomllib.loads(task_toml)
    metadata = source.get("metadata")
    if not isinstance(metadata, dict):
        raise DatasetError("task.toml has no [metadata] table")
    if clash := sorted(set(added) & set(metadata)):
        raise DatasetError(f"task.toml [metadata] already holds {clash}")
    lines = task_toml.split("\n")
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "[metadata]")
    except StopIteration:
        raise DatasetError("task.toml writes no [metadata] header line") from None
    end = start + 1
    last = start  # the last key line of the table
    while end < len(lines) and not lines[end].lstrip().startswith("["):
        if lines[end].strip() and not lines[end].lstrip().startswith("#"):
            last = end
        end += 1
    new = [f"{_toml(key)} = {_toml(value)}" for key, value in added.items()]
    text = "\n".join([*lines[: last + 1], *new, *lines[last + 1 :]])
    written = tomllib.loads(text)
    if written.get("metadata") != metadata | added or {
        k: v for k, v in written.items() if k != "metadata"
    } != {k: v for k, v in source.items() if k != "metadata"}:
        raise DatasetError("task.toml did not read back as the source plus the added metadata")
    return text


def build_variant(source: Path | str, target: Path | str) -> list[Path]:
    """Copy dataset `source` to `target` with the answer schema in every task's task.toml; returns the
    task folders written. A task folder is one that holds tests/rubric.json and task.toml."""
    source, target = Path(source), Path(target)
    tasks = sorted(path.parent.parent for path in source.glob("*/tests/rubric.json"))
    if not tasks:
        raise DatasetError(f"no task folders (*/tests/rubric.json) under {source}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise DatasetError(f"{target} already holds files; a dataset is not rewritten in place")
    if source.resolve() in (target.resolve(), *target.resolve().parents) or not target.name:
        raise DatasetError(f"{target} is not a folder outside the source dataset {source}")
    building = target.with_name(target.name + ".building")
    if building.exists() or building.is_symlink():
        raise DatasetError(f"{building} exists: another build is running, or one was interrupted; remove it")
    rewritten: dict[str, str] = {}
    added_per_task: dict[str, dict[str, Any]] = {}
    for task in tasks:  # every task checked before a file is written
        rubric = json.loads((task / "tests" / "rubric.json").read_text(encoding="utf-8"))
        added = metadata_lines(rubric)
        try:
            rewritten[task.name] = with_metadata((task / "task.toml").read_text(encoding="utf-8"), added)
        except (DatasetError, tomllib.TOMLDecodeError) as error:
            raise DatasetError(f"{task / 'task.toml'}: {error}") from error
        added_per_task[task.name] = {"family": rubric["family"], "answer_word_cap": added["answer_word_cap"]}
    try:
        shutil.copytree(source, building, symlinks=True)
        for name, text in rewritten.items():
            (building / name / "task.toml").write_text(text, encoding="utf-8")
        record = {
            "source": str(source),
            "made_by": "p2c_task_re.exp_oracle.dataset",
            "added_metadata": list(ADDED_KEYS),
            "tasks": added_per_task,
        }
        (building / RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            target.rmdir()  # empty, checked above
        building.rename(target)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return [target / task.name for task in tasks]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("source", type=Path, help="a rewardkit dataset (outputs/datasets/<name>)")
    parser.add_argument("target", type=Path, help="the new dataset folder (must not exist or be empty)")
    args = parser.parse_args(argv)
    try:
        written = build_variant(args.source, args.target)
    except (DatasetError, OSError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(written)} tasks -> {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
