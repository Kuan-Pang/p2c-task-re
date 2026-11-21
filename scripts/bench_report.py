"""Tables for a benchmark run of the `evaluate` stage: every response with its score, and a leaderboard.

    uv run python scripts/bench_report.py <out_dir> <run_folder> [<run_folder> ...] [--calls <json>]

Each run folder is one `p2c-pipeline +experiment=eval models=bench ...` run (its eval/ and calls.jsonl).
Writes into <out_dir>:
    responses.jsonl   one line per trial: task, model, the response text as the model wrote it, the scores,
                      per-criterion verdicts, refusal / cut-off flags, tokens, cost, the trial folder
    results.csv       the same rows without the response text and criteria
    leaderboard.md    per model: mean score, pass rate, core and rationale parts; how many trials scored 0
                      without a readable answer (refused by the provider, cut off at the output cap,
                      malformed JSON) and the mean over the rest; invalid trials; spend. Then by family,
                      and a task x model matrix
`--calls` names a JSON file mapping task id to a reviewer call (accept / fix / reject); with it the
leaderboard is also given over the questions not called "reject".
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

CUT_OFF = {"length", "max_tokens", "max_output_tokens"}  # the three providers' words for the output cap
CONTROLS = ("oracle", "nop")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def trials(run: Path):
    """One dict per trial folder under run/eval, with the ledger's spend for it."""
    spend: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    ledger = run / "calls.jsonl"
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            call = json.loads(line)
            role = "solver" if call["role"] == "solver" else "judge"
            spend[call.get("tag") or ""][role] += call.get("cost_usd") or 0.0
    for trial_dir in sorted((run / "eval").glob("*/*/[0-9][0-9]")):
        task, agent, sample = trial_dir.parts[-3:]
        row = {"task": task, "model": agent, "sample": int(sample), "trial_dir": str(trial_dir)}
        grading = trial_dir / "grading.json"
        solver = read_json(trial_dir / "solver.json") if (trial_dir / "solver.json").exists() else {}
        answer = trial_dir / "answer.json"
        row["response"] = answer.read_text(encoding="utf-8") if answer.exists() else None
        row["valid"] = grading.exists() and not (trial_dir / "error.txt").exists()
        error = trial_dir / "error.txt"
        row["error"] = error.read_text(encoding="utf-8").strip()[:300] if error.exists() else None
        g = read_json(grading) if grading.exists() else {}
        for key in ("s", "s_core", "s_judge", "passed", "status", "answer_format", "truncated"):
            row[key if key != "truncated" else "rationale_over_word_cap"] = g.get(key)
        row["criteria"] = [
            {"id": c.get("id"), "verdict": c.get("verdict"), "points": c.get("points")}
            for c in g.get("criteria") or []
        ]
        row["refusal"] = bool(solver.get("refusal"))
        row["refusal_category"] = solver.get("refusal_category")
        row["stop_reason"] = solver.get("stop_reason")
        # Cut off: stopped at the output cap without an answer the grader could read. A reply that hit the
        # cap after a complete answer is graded like any other.
        row["cut_off"] = solver.get("stop_reason") in CUT_OFF and g.get("status") == "invalid_answer"
        # An answer the grader could not read although the model finished it: not JSON as the task asks.
        row["malformed"] = bool(
            g.get("status") == "invalid_answer" and solver and not row["refusal"] and not row["cut_off"]
        )
        row["served_by"] = solver.get("served_by")
        for key in ("input_tokens", "output_tokens", "latency_s"):
            row[key] = solver.get(key)
        tag = f"{task}/{agent}/{sample}"
        row["solver_usd"] = round(spend[tag]["solver"], 6)
        row["judge_usd"] = round(spend[tag]["judge"], 6)
        yield row


def mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return fmean(values) if values else None


def fmt(value, digits=2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def board(rows: list[dict], models: list[str]) -> list[str]:
    lines = [
        "| Model | Questions | Mean score | Pass rate | Core | Rationale | Refused | Cut off "
        "| Malformed JSON | Mean score, readable answers only | Invalid trials | Spend |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    stats = []
    for model in models:
        mine = [r for r in rows if r["model"] == model]
        valid = [r for r in mine if r["valid"]]
        readable = [r for r in valid if not (r["refusal"] or r["cut_off"] or r["malformed"])]
        spend = sum(r["solver_usd"] + r["judge_usd"] for r in mine)
        cells = [
            model,
            str(len(valid)),
            fmt(mean(r["s"] for r in valid), 3),
            fmt(mean(r["passed"] for r in valid)),
            fmt(mean(r["s_core"] for r in valid)),
            fmt(mean(r["s_judge"] for r in valid)),
            str(sum(r["refusal"] for r in valid)),
            str(sum(r["cut_off"] for r in valid)),
            str(sum(r["malformed"] for r in valid)),
            fmt(mean(r["s"] for r in readable), 3) if model != "nop" else "–",
            str(len(mine) - len(valid)),
            f"${spend:.2f}",
        ]
        order = (model in CONTROLS, -(mean(r["s"] for r in valid) or 0.0))
        stats.append((order, "| " + " | ".join(cells) + " |"))
    return lines + [line for _, line in sorted(stats)]


def main(argv: list[str]) -> None:
    calls = {}
    if "--calls" in argv:
        at = argv.index("--calls")
        calls = read_json(Path(argv[at + 1]))
        argv = argv[:at] + argv[at + 2 :]
    out, runs = Path(argv[0]), [Path(a) for a in argv[1:]]
    out.mkdir(parents=True, exist_ok=True)
    rows = [row for run in runs for row in trials(run)]
    families = {}
    for run in runs:
        dataset = Path(read_json(run / "config.json")["eval"]["dataset"])
        for rubric in dataset.glob("*/tests/rubric.json"):
            r = read_json(rubric)
            families[rubric.parts[-3]] = r["family"] + (f" {r['direction']}" if r.get("direction") else "")
    for row in rows:
        row["family"] = families.get(row["task"])
        row["call"] = calls.get(row["task"])

    with (out / "responses.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    flat = [k for k in rows[0] if k not in ("response", "criteria")]
    with (out / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=flat, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    models = list(dict.fromkeys(r["model"] for r in rows))
    tasks = sorted({r["task"] for r in rows})
    n_solvers = sum(m not in CONTROLS for m in models)
    md = [f"# Benchmark results: {len(tasks)} questions x {n_solvers} models", ""]
    md += ["## All questions", "", *board(rows, models), ""]
    if calls:
        kept = [r for r in rows if r["call"] != "reject"]
        n = len({r["task"] for r in kept})
        md += [f"## Without the questions called reject ({n} questions)", "", *board(kept, models), ""]
    md += ["## Mean score by family", ""]
    fams = sorted({r["family"] for r in rows if r["family"]})
    counts = {f: len({r["task"] for r in rows if r["family"] == f}) for f in fams}
    md += ["| Model | " + " | ".join(f"{f} ({counts[f]})" for f in fams) + " |", "|---|" + "---|" * len(fams)]
    for model in models:
        cells = [
            fmt(mean(r["s"] for r in rows if r["model"] == model and r["family"] == f and r["valid"]))
            for f in fams
        ]
        md.append(f"| {model} | " + " | ".join(cells) + " |")
    md += [
        "",
        "## Per question: pass (P), fail (.), refused (R), cut off (C), malformed (M), invalid (!)",
        "",
    ]
    solvers = [m for m in models if m not in CONTROLS]
    head = ["Question", "Family", "Call", *solvers, "Passed by"]
    md += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    by = {(r["task"], r["model"]): r for r in rows}
    for task in tasks:
        cells, passed = [], 0
        for model in solvers:
            r = by.get((task, model))
            if r is None or not r["valid"]:
                cells.append("!")
            elif r["refusal"] or r["cut_off"] or r["malformed"]:
                cells.append("R" if r["refusal"] else "C" if r["cut_off"] else "M")
            else:
                cells.append("P" if r["passed"] else ".")
                passed += bool(r["passed"])
        row = [f"`{task}`", families.get(task, ""), calls.get(task, ""), *cells, f"{passed}/{len(solvers)}"]
        md.append("| " + " | ".join(row) + " |")
    (out / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    total = sum(r["solver_usd"] + r["judge_usd"] for r in rows)
    print(f"{len(rows)} trials, {sum(not r['valid'] for r in rows)} invalid, spend ${total:.2f} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
