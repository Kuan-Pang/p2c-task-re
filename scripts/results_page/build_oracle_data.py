"""Data for the page's oracle part: the definitions-only questions answered through the experiment oracle.

    uv run python scripts/results_page/build_oracle_data.py <data.json> <harbor.json> <harness.json> <out.json>

Run it from the repo root, after build_harness_data.py. Reads every trial of jobs/m1-defs-oracle-v1 and compares
it with the single-shot Harbor run of the same questions (harbor.json) and with the atlas-harness run
(harness.json). Rows and columns follow those files. Outcomes are named as in build_harbor_data.py (R, C, M, P,
J, W). "Inside" is the six questions whose paper is in the atlas-harness run's index (harness.json's in_atlas);
the oracle's own index holds the paper of all 35 and hides it on every question.

Intervals are 95%, from resampling whole papers, as in build_harness_data.py.
"""

import datetime
import json
import statistics
import sys
from pathlib import Path

from build_harbor_data import trial
from build_harness_data import interval

JOB = Path("jobs/m1-defs-oracle-v1")
SOURCES = {
    "submit_answer": "S",
    "reply_json": "J",
    "forced_schema": "F",
    "forced_retry": "F",
    "raw": "X",
    "none": "X",
}


def main(data_path: str, harbor_path: str, harness_path: str, out_path: str) -> None:
    order = [q["id"] for q in json.loads(Path(data_path).read_text())["questions"]]
    HB = json.loads(Path(harbor_path).read_text())
    HN = json.loads(Path(harness_path).read_text())
    ids, single, atlas, in_atlas = [m["id"] for m in HB["models"]], HB["cells"], HN["cells"], HN["in_atlas"]

    by, caps, profiles = {}, set(), set()
    for path in sorted(JOB.glob("*__*/result.json")):
        t = trial(path.parent)
        result = json.loads(path.read_text())
        meta = result["agent_result"]["metadata"]["oracle"]
        caps.add(result["config"]["agent"]["kwargs"]["max_tokens"])
        profiles.add(meta["profile"])
        assert (t["task"], t["model"]) not in by, path
        by[t["task"], t["model"]] = t | {
            "queries": meta["queries"],
            "opens": meta["opens"],
            "source": SOURCES[meta["answer_source"]],
            "labels": meta["labels"],
            "own": meta["own_paper_records"] + meta["own_paper_outcomes"] + meta["own_paper_experiments"],
            "blocked": meta["blocklist_rows"],
            "hidden": meta["hidden_records"],
        }
    assert len(by) == len(order) * len(ids) == 595 and caps == {32000} and profiles == {"m1-eval-ext"}
    assert {t["effort"] for t in by.values()} == {"high"}
    assert (
        sum(t["own"] + t["blocked"] for t in by.values()) == 0
    )  # the audit faults a trial before either is shown

    cells = {
        mid: [
            [
                by[q, mid]["letter"],
                *(round(by[q, mid]["rewards"][k], 4) for k in ("reward", "core", "rationale")),
                by[q, mid]["queries"],
                by[q, mid]["opens"],
                by[q, mid]["source"],
            ]
            for q in order
        ]
        for mid in ids
    }

    def compare(base, keep) -> dict:
        pairs = [
            (q, cells[mid][i][1], base[mid][i][1]) for mid in ids for i, q in enumerate(order) if keep(i)
        ]
        return {
            "n": len(pairs),
            "base": statistics.fmean(b for *_, b in pairs),
            "oracle": statistics.fmean(o for _, o, _ in pairs),
            "interval": interval([(q, o - b) for q, o, b in pairs]),
        }

    def graded(base, keep) -> dict:
        """The same comparison over the pairs where both answers were graded (no refusal, cut-off or malformed)."""
        pairs = [
            (q, cells[mid][i][1], base[mid][i][1])
            for mid in ids
            for i, q in enumerate(order)
            if keep(i) and cells[mid][i][0] in "PJW" and base[mid][i][0] in "PJW"
        ]
        return {
            "n": len(pairs),
            "base": statistics.fmean(b for *_, b in pairs),
            "oracle": statistics.fmean(o for _, o, _ in pairs),
            "interval": interval([(q, o - b) for q, o, b in pairs]),
        }

    def mean_over(rows, keep) -> float:
        return statistics.fmean(c[1] for i, c in enumerate(rows) if keep(i))

    outside = lambda i: not in_atlas[i]  # noqa: E731
    job = json.loads((JOB / "result.json").read_text())
    started, finished = (datetime.datetime.fromisoformat(job[k]) for k in ("started_at", "finished_at"))
    config = json.loads((JOB / "config.json").read_text())
    letters = [c[0] for row in cells.values() for c in row]
    sources = [c[6] for row in cells.values() for c in row]
    out = {
        "models": [
            {
                "id": m["id"],
                "name": m["name"],
                "passed": sum(c[0] == "P" for c in cells[m["id"]]),
                "mean": mean_over(cells[m["id"]], lambda i: True),
                "single": mean_over(single[m["id"]], lambda i: True),
                "atlas": mean_over(atlas[m["id"]], lambda i: True),
                "mean29": mean_over(cells[m["id"]], outside),
                "single29": mean_over(single[m["id"]], outside),
                "atlas29": mean_over(atlas[m["id"]], outside),
            }
            for m in HB["models"]
        ],
        "cells": cells,
        "in_atlas": in_atlas,
        "counts": {k: letters.count(k) for k in "PJWRCM"},
        "sources": {k: sources.count(k) for k in "SJFX"},
        "vs_single": {
            "all": compare(single, lambda i: True),
            "inside": compare(single, lambda i: in_atlas[i]),
            "outside": compare(single, outside),
        },
        "vs_atlas": {
            "all": compare(atlas, lambda i: True),
            "inside": compare(atlas, lambda i: in_atlas[i]),
            "outside": compare(atlas, outside),
        },
        "graded_vs_single": graded(single, outside),
        "graded_vs_atlas": graded(atlas, outside),
        "base_counts": {
            "single": {
                k: sum(single[m][i][0] == k for m in ids for i in range(len(order))) for k in "PJWRCM"
            },
            "atlas": {k: sum(atlas[m][i][0] == k for m in ids for i in range(len(order))) for k in "PJWRCM"},
        },
        "solver": round(sum(t["solver"] for t in by.values()), 2),
        "judge": round(sum(t["judge"] for t in by.values()), 2),
        "minutes": round((finished - started).total_seconds() / 60),
        "n_concurrent": config["n_concurrent_trials"],
        "queries": statistics.fmean(t["queries"] for t in by.values()),
        "opens": statistics.fmean(t["opens"] for t in by.values()),
        "labels": {k: sum(t["labels"][k] for t in by.values()) for k in ("close", "related", "distant")},
        "over_cap": sum(t["over_cap"] for t in by.values()),
        "hidden_records": statistics.median(t["hidden"] for t in by.values()),
    }
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    print({k: v for k, v in out.items() if k not in ("cells", "models", "in_atlas")})
    for m in sorted(out["models"], key=lambda m: -m["mean"]):
        print(
            f"{m['name']:20} single {m['single']:.3f} atlas {m['atlas']:.3f} -> oracle {m['mean']:.3f}  passed {m['passed']}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
