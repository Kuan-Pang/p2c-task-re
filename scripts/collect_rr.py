"""Gather the questions of the round-robin generation runs into one new dataset folder.

    PYTHONPATH=scripts uv run python scripts/collect_rr.py <order.json> <out_dataset> <run_dir> ...
        [--max N]                                         (from the repo root)

Reads each run's dataset/ (the package stage's final selection) and candidates/<task>/status.json, and the
order.json of scripts/atlas_round_robin.py (each paper's perturbation class). Writes <out_dataset>/<task>/
(copies of the packaged task folders), <out_dataset>/sources.json (task -> {"task", "candidate"}, the file
scripts/keep_definitions.py reads), <out_dataset>/selection.json and <out_dataset>/target_classes.json (the
perturbation classes of each question's own target triplets, looked up in the atlas index by row_id; a target
the atlas lacks counts in `in_atlas`). Nothing in the run folders changes.

With more questions than --max, the questions are taken by round robin over the perturbation classes their
papers were drawn for: classes ordered by their earliest-drawn paper, at most two questions per paper,
earliest-drawn paper first within a class.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from atlas_round_robin import INDEX, perturbation_class

from p2c_task_re.run import candidate_seeds
from p2c_task_re.stages.select import Seed


def target_classes(rows: list[dict]) -> dict[str, dict]:
    """task -> its seed's target triplets and their perturbation classes in the atlas index."""
    db = sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)
    seeds: dict[str, dict] = {}
    out = {}
    for row in rows:
        run = row["candidate"].split("/candidates/")[0]
        if run not in seeds:
            lines = Path(run, "seeds.jsonl").read_text(encoding="utf-8").splitlines()
            seeds[run] = candidate_seeds([Seed.model_validate_json(line) for line in lines if line.strip()])
        seed = seeds[run][row["task_id"]]
        extraction = json.loads(Path(run, "papers", seed.paper_id, "extraction.json").read_text())
        targets = seed.target if isinstance(seed.target, list) else [seed.target]
        classes: set[str] = set()
        found = 0
        for index in targets:
            record = db.execute(
                "SELECT rid FROM record WHERE row_id = ?", (f"{extraction['uuid']}:{index}",)
            ).fetchone()
            if record:
                found += 1
                query = "SELECT kind, action FROM perturbagen WHERE rid = ?"
                classes.update(perturbation_class(kind, action) for kind, action in db.execute(query, record))
        out[row["task_id"]] = {"targets": targets, "classes": sorted(classes), "in_atlas": found}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("order", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--max", type=int, default=None)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: write a new folder")
    order = json.loads(args.order.read_text())
    rank = {row["paper_id"]: i for i, row in enumerate(order)}
    klass = {row["paper_id"]: row["class"] for row in order}

    found = []
    for run in args.runs:
        for task in sorted(p for p in (run / "dataset").iterdir() if p.is_dir()):
            status = json.loads((run / "candidates" / task.name / "status.json").read_text())
            assert status["status"] == "accepted", task
            paper_id = task.name.split("-f", 1)[0]
            found.append(
                {
                    "task_id": task.name,
                    "paper_id": paper_id,
                    "class": klass.get(paper_id, "?"),
                    "task": str(task),
                    "candidate": str(run / "candidates" / task.name / f"v{status['version']}"),
                }
            )
    ids = [row["task_id"] for row in found]
    assert len(ids) == len(set(ids)), "a task id occurs in two runs"

    chosen = found
    if args.max is not None and len(found) > args.max:
        by_class: dict[str, list[dict]] = defaultdict(list)
        for row in sorted(found, key=lambda row: (rank.get(row["paper_id"], 1 << 30), row["task_id"])):
            by_class[row["class"]].append(row)
        classes = sorted(
            by_class, key=lambda label: min(rank.get(r["paper_id"], 1 << 30) for r in by_class[label])
        )
        per_paper: Counter = Counter()
        chosen = []
        while len(chosen) < args.max and any(by_class.values()):
            for label in classes:
                while by_class[label] and len(chosen) < args.max:
                    row = by_class[label].pop(0)
                    if per_paper[row["paper_id"]] < 2:
                        per_paper[row["paper_id"]] += 1
                        chosen.append(row)
                        break

    args.out.mkdir(parents=True)
    for row in chosen:
        shutil.copytree(row["task"], args.out / row["task_id"])
    sources = {
        row["task_id"]: {"task": str(args.out / row["task_id"]), "candidate": row["candidate"]}
        for row in chosen
    }
    (args.out / "sources.json").write_text(json.dumps(sources, indent=1))
    (args.out / "selection.json").write_text(
        json.dumps(
            {"found": len(found), "chosen": [row["task_id"] for row in chosen], "rows": found}, indent=1
        )
    )
    (args.out / "target_classes.json").write_text(json.dumps(target_classes(chosen), indent=1))
    print(f"{len(found)} accepted, {len(chosen)} chosen into {args.out}")
    print("by class:", dict(Counter(row["class"] for row in chosen).most_common()))
    print("by family:", dict(Counter(row["task_id"].split("-")[1] for row in chosen).most_common()))


if __name__ == "__main__":
    main()
