"""Data for the page's atlas-harness part: the definitions-only questions answered with the p2c atlas to query.

    uv run python scripts/results_page/build_harness_data.py <data.json> <harbor.json> <out.json>

Run it from the repo root, after build_harbor_data.py. Reads every trial of jobs/p2c-exp-simulation-harness-v1
and compares it with the single-shot Harbor run of the same questions (harbor.json). Rows and columns follow
those files. Outcomes are named as in build_harbor_data.py (R, C, M, P, J, W).

Intervals are 95%, from resampling whole papers (a paper's questions and all models' answers go together):
every resample when there are at most 6 papers, otherwise 200,000 draws with a fixed seed.
"""

import datetime
import itertools
import json
import random
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from build_harbor_data import trial

JOB = Path("jobs/p2c-exp-simulation-harness-v1")
INDEX = "outputs/atlas/p2c_v2_r3/atlas.sqlite"
DRAWS = 200_000


def paper(task: str) -> str:
    return task.split("-f", 1)[0]  # 2025.12.29.696903-f2-bwd-02


def interval(pairs: list[tuple[str, float]]) -> list[float]:
    """The 95% interval of the mean of `pairs` (task, difference)."""
    groups = defaultdict(list)
    for task, diff in pairs:
        groups[paper(task)].append(diff)
    sums = [(sum(v), len(v)) for v in groups.values()]
    n = len(sums)
    if n <= 6:
        picks = itertools.product(range(n), repeat=n)
    else:
        rng = random.Random(0)
        picks = ([rng.randrange(n) for _ in range(n)] for _ in range(DRAWS))
    means = sorted(sum(sums[i][0] for i in pick) / sum(sums[i][1] for i in pick) for pick in picks)
    return [means[int(0.025 * len(means))], means[int(0.975 * len(means))]]


def main(data_path: str, harbor_path: str, out_path: str) -> None:
    order = [q["id"] for q in json.loads(Path(data_path).read_text())["questions"]]
    HB = json.loads(Path(harbor_path).read_text())
    ids, single = [m["id"] for m in HB["models"]], HB["cells"]
    con = sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)
    in_index = {row[0] for row in con.execute("select doi_suffix from paper")}
    in_atlas = [paper(q) in in_index for q in order]

    by, caps, own = {}, set(), {}
    for path in sorted(JOB.glob("*__*/result.json")):
        t = trial(path.parent)
        result = json.loads(path.read_text())
        meta = result["agent_result"]["metadata"]["atlas"]
        caps.add(result["config"]["agent"]["kwargs"]["max_tokens"])
        assert meta["profile"] == "poc-none" and (t["task"], t["model"]) not in by
        by[t["task"], t["model"]] = t | {"actions": meta["actions"], "reveals": meta["reveals"]}
        own[t["task"], t["model"]] = meta["own_paper_outcomes"] > 0
    assert len(by) == len(order) * len(ids) == 595 and caps == {32000}
    assert {t["effort"] for t in by.values()} == {"high"}
    assert {q for q, i in zip(order, in_atlas, strict=True) if i} >= {
        q for (q, _), seen in own.items() if seen
    }

    cells = {
        mid: [
            [
                by[q, mid]["letter"],
                *(round(by[q, mid]["rewards"][k], 4) for k in ("reward", "core", "rationale")),
                by[q, mid]["actions"],
                by[q, mid]["reveals"],
                int(own[q, mid]),
            ]
            for q in order
        ]
        for mid in ids
    }

    def compare(keep) -> dict:
        pairs = [
            (q, cells[mid][i][1], single[mid][i][1]) for mid in ids for i, q in enumerate(order) if keep(i)
        ]
        return {
            "n": len(pairs),
            "single": statistics.fmean(s for *_, s in pairs),
            "harness": statistics.fmean(h for _, h, _ in pairs),
            "interval": interval([(q, h - s) for q, h, s in pairs]),
        }

    job = json.loads((JOB / "result.json").read_text())
    started, finished = (datetime.datetime.fromisoformat(job[k]) for k in ("started_at", "finished_at"))
    letters = [c[0] for row in cells.values() for c in row]
    out = {
        "models": [
            {
                "id": m["id"],
                "name": m["name"],
                "passed": sum(c[0] == "P" for c in cells[m["id"]]),
                "mean": statistics.fmean(c[1] for c in cells[m["id"]]),
                "single": statistics.fmean(c[1] for c in single[m["id"]]),
            }
            for m in HB["models"]
        ],
        "cells": cells,
        "in_atlas": in_atlas,
        "counts": {k: letters.count(k) for k in "PJWRCM"},
        "single_counts": HB["total"]["counts"],
        "all": compare(lambda i: True),
        "inside": compare(lambda i: in_atlas[i]),
        "outside": compare(lambda i: not in_atlas[i]),
        "outside_counts": {
            k: sum(row[i][0] == k for row in cells.values() for i, x in enumerate(in_atlas) if not x)
            for k in "PJWRCM"
        },
        "outside_single": {
            k: sum(single[m][i][0] == k for m in ids for i, x in enumerate(in_atlas) if not x)
            for k in "PJWRCM"
        },
        "inside_by_question": [
            statistics.fmean(cells[m][i][1] - single[m][i][1] for m in ids)
            for i, x in enumerate(in_atlas)
            if x
        ],
        "own_shown": sum(own.values()),
        "solver": round(sum(t["solver"] for t in by.values()), 2),
        "judge": round(sum(t["judge"] for t in by.values()), 2),
        "minutes": round((finished - started).total_seconds() / 60),
        "actions": statistics.fmean(t["actions"] for t in by.values()),
        "reveals": statistics.fmean(t["reveals"] for t in by.values()),
    }
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    print({k: v for k, v in out.items() if k not in ("cells", "models", "in_atlas")})
    for m in sorted(out["models"], key=lambda m: -m["mean"]):
        print(f"{m['name']:20} {m['single']:.3f} -> {m['mean']:.3f}  passed {m['passed']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
