"""Compare two gradings of the same stored answers (two `bench_report.py` output folders).

    uv run python scripts/judge_compare.py <report_a> <report_b> <label_a> <label_b> <out.json>

Reads each folder's responses.jsonl, pairs trials by (task, model), checks the response text is identical,
and writes per-model means and pass counts under each judge, trial-level pass agreement and the flips,
criterion-level verdict agreement, and the rank correlation of the two leaderboards.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

CONTROLS = ("oracle", "nop")


def load(folder: str) -> dict[tuple[str, str], dict]:
    rows = [
        json.loads(line)
        for line in (Path(folder) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return {(r["task"], r["model"]): r for r in rows}


def spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = fmean(rx), fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def main(argv: list[str]) -> None:
    a, b = load(argv[0]), load(argv[1])
    la, lb = argv[2], argv[3]
    keys = sorted(k for k in a if k in b and k[1] not in CONTROLS)
    assert all(a[k]["response"] == b[k]["response"] for k in keys), (
        "the two gradings are not of the same answers"
    )
    models = list(dict.fromkeys(k[1] for k in keys))
    per_model = []
    for m in models:
        mine = [k for k in keys if k[1] == m]
        per_model.append(
            {
                "model": m,
                la: {
                    "mean": round(fmean(a[k]["s"] for k in mine), 3),
                    "passed": sum(bool(a[k]["passed"]) for k in mine),
                },
                lb: {
                    "mean": round(fmean(b[k]["s"] for k in mine), 3),
                    "passed": sum(bool(b[k]["passed"]) for k in mine),
                },
                "mean_judge": {
                    la: round(fmean(a[k]["s_judge"] for k in mine), 3),
                    lb: round(fmean(b[k]["s_judge"] for k in mine), 3),
                },
            }
        )
    flips = Counter((bool(a[k]["passed"]), bool(b[k]["passed"])) for k in keys)
    crit = Counter()
    for k in keys:
        vb = {c["id"]: c["verdict"] for c in b[k]["criteria"]}
        for c in a[k]["criteria"]:
            if c["points"] and c["id"] in vb:
                crit[(c["verdict"], vb[c["id"]])] += 1
    out = {
        "labels": [la, lb],
        "n_trials": len(keys),
        "per_model": per_model,
        "pass_table": {
            f"{la}_pass_{lb}_pass": flips[(True, True)],
            f"{la}_pass_{lb}_fail": flips[(True, False)],
            f"{la}_fail_{lb}_pass": flips[(False, True)],
            f"{la}_fail_{lb}_fail": flips[(False, False)],
        },
        "pass_agreement": round((flips[(True, True)] + flips[(False, False)]) / len(keys), 3),
        "criteria_table": {f"{x}->{y}": n for (x, y), n in sorted(crit.items())},
        "criteria_agreement": round(
            sum(n for (x, y), n in crit.items() if x == y) / max(sum(crit.values()), 1), 3
        ),
        "spearman_mean_score": round(
            spearman([p[la]["mean"] for p in per_model], [p[lb]["mean"] for p in per_model]), 3
        ),
        "core_changes": sum(a[k]["s_core"] != b[k]["s_core"] for k in keys),
    }
    Path(argv[4]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_model"}, indent=1))
    for p in sorted(per_model, key=lambda p: -p[la]["mean"]):
        print(
            f"{p['model']:22s} {la} {p[la]['mean']:.3f} ({p[la]['passed']:2d})   "
            f"{lb} {p[lb]['mean']:.3f} ({p[lb]['passed']:2d})   "
            f"rationale {p['mean_judge'][la]:.2f} -> {p['mean_judge'][lb]:.2f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
