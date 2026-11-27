"""Build the premises-hidden variant of a finished dataset.

    uv run python scripts/hide_premises.py <sources.json> <out_dir>

sources.json maps each task id to {"task": <dataset task folder>, "candidate": <run>/candidates/<id>/v<N>}.
Each output folder is the task folder as shipped (same rubric and gold) with tests/question.md rewritten to
the new instruction.md without its canary line, so the judge reads the question the solver gets, and the
body of `# Background` replaced by the one-line setup the pipeline's own no-Background probe uses
(gates/difficulty.setup_line, read back from <candidate>/probes/prior/instruction.md): start cell type and
species; for a forward or mechanism question the context and the perturbation; for a backward question the
observed outcome, which is what the question asks about; for a discriminating-experiment question nothing
more. The Question and Answer format are the shipped task's, unchanged.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from p2c_task_re.gates.difficulty import _background, replace_background
from p2c_task_re.run import TASK_FILES
from p2c_task_re.stages.package import strip_canary


def main(sources_path: str, out_dir: str) -> None:
    sources = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    for source in sources.values():
        # a rewardkit or oracle task: its judge prompts hold the uncut question, and only question.md is
        # rewritten here, so the judge would still see the premises
        if baked := sorted((Path(source["task"]) / "tests").glob("*/judge_prompt.md")):
            raise SystemExit(f"{baked[0]} exists: give the stages.package dataset, not a repackaged one")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for task_id, source in sorted(sources.items()):
        task, candidate = Path(source["task"]), Path(source["candidate"])
        probe = (candidate / "probes" / "prior" / "instruction.md").read_text(encoding="utf-8")
        setup = _background(probe).group("body").strip()
        shipped = (task / "instruction.md").read_text(encoding="utf-8")
        target = out / task_id
        for entry in TASK_FILES:
            if (task / entry).is_dir():
                shutil.copytree(task / entry, target / entry)
            elif (task / entry).exists():
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(task / entry, target / entry)
        instruction = replace_background(shipped, setup)
        (target / "instruction.md").write_text(instruction, encoding="utf-8")
        (target / "tests" / "question.md").write_text(strip_canary(instruction), encoding="utf-8")
        hidden = _background(shipped).group("body").strip()
        manifest.append(
            {
                "task_id": task_id,
                "task": str(task),
                "candidate": str(candidate),
                "setup": setup,
                "hidden_background_words": len(hidden.split()),
                "setup_words": len(setup.split()),
            }
        )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{len(manifest)} tasks -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
