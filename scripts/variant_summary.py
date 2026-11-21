"""Put several runs of the same questions side by side: one column group per variant of the question set.

    uv run python scripts/variant_summary.py <out.md> <label>=<results_dir> [<label>=<results_dir> ...]

Each results dir is a `scripts/bench_report.py` output (its responses.jsonl). Only the (question, model) pairs
present in every run are counted, so a model missing from one run is left out of all columns; the header
says how many models and trials that leaves. Writes whole-run, per-family, per-model and per-question
tables. "Core right" is `s_core >= 0.9` on a readable answer; a trial is readable when it was not refused,
cut off at the output cap or malformed. Unreadable trials score 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import fmean

CONTROLS = ("oracle", "nop")


def load(folder: str) -> dict[tuple[str, str], dict]:
    lines = (Path(folder) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    return {(r["task"], r["model"]): r for r in rows if r["model"] not in CONTROLS}


def readable(r: dict) -> bool:
    return not (r["refusal"] or r["cut_off"] or r["malformed"])


def core_right(r: dict) -> bool:
    return readable(r) and (r["s_core"] or 0) >= 0.9


def cells(rows: list[dict]) -> list[str]:
    n = len(rows)
    return [
        f"{sum(bool(r['passed']) for r in rows)}/{n}",
        f"{sum(core_right(r) for r in rows)}/{n}",
        f"{fmean(r['s'] or 0 for r in rows):.3f}",
        str(n - sum(readable(r) for r in rows)),
    ]


def table(
    title: str, first: str, groups: dict[str, list[tuple[str, str]]], runs: dict[str, dict]
) -> list[str]:
    head = [first] + [
        f"{label}: {what}" for label in runs for what in ("passed", "core right", "mean", "unreadable")
    ]
    lines = [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, keys in groups.items():
        row = [name] + [c for run in runs.values() for c in cells([run[k] for k in keys])]
        lines.append("| " + " | ".join(row) + " |")
    return [*lines, ""]


def main(argv: list[str]) -> None:
    out = Path(argv[0])
    runs = {label: load(folder) for label, folder in (arg.split("=", 1) for arg in argv[1:])}
    common = sorted(set.intersection(*(set(run) for run in runs.values())))
    tasks = sorted({t for t, _ in common})
    models = sorted({m for _, m in common})
    assert len(common) == len(tasks) * len(models), "the runs do not share a full question x model grid"
    first = next(iter(runs.values()))
    family = {t: first[t, models[0]]["family"] for t in tasks}
    md = [
        f"# {' vs '.join(runs)}: {len(tasks)} questions x {len(models)} models",
        "",
        f"The {len(common)} trials present in every run. Unreadable trials (refused, cut off, malformed) "
        "score 0.",
        "",
        *table("Whole run", "", {"all": common}, runs),
        *table(
            "By family",
            "Family",
            {f: [k for k in common if family[k[0]] == f] for f in sorted(set(family.values()))},
            runs,
        ),
        *table("By model", "Model", {m: [k for k in common if k[1] == m] for m in models}, runs),
        *table("By question", "Question", {f"`{t}`": [k for k in common if k[0] == t] for t in tasks}, runs),
    ]
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(common)} common trials ({len(tasks)} questions x {len(models)} models) -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
