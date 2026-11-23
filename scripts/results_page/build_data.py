"""Data for the page's first part: the first benchmark, 17 models on the 35 questions with premises shown.

    uv run python scripts/results_page/build_data.py <data.json>      (run from the repo root)

Reads outputs/review/m1_bench17/responses.jsonl (the bench_report output of the runs: one line per trial with
the response as written and per-criterion verdicts), outputs/review/m1_bench/calls.json (the review's call on
each question) and the rubrics of the dataset. Writes the models (best mean score first), the questions (by family, most
passed first), one cell per model and question, and the totals the first part quotes.

Outcome of a trial: R refused by the provider, C cut off at the output cap, M malformed JSON; otherwise P
passed, J core right (0.9 or more) but not passed, W core not right.
"""

import collections
import glob
import json
import re
import statistics
import sys
from pathlib import Path

REPORT = Path("outputs/review/m1_bench17")
CALLS = Path("outputs/review/m1_bench/calls.json")
NAMES = {
    "claude-opus-5-5": ("Claude Opus 5.5", "Anthropic API", "output_config.effort"),
    "claude-opus-5": ("Claude Opus 5", "Anthropic API", "output_config.effort"),
    "claude-sonnet-5-5": ("Claude Sonnet 5.5", "Anthropic API", "output_config.effort"),
    "claude-haiku-5-5": ("Claude Haiku 5.5", "Anthropic API", "output_config.effort"),
    "gpt-6.1-sol": ("GPT-6.1 Sol", "OpenAI API", "reasoning.effort"),
    "gpt-6.2-astra": ("GPT-6.2 Astra", "OpenAI API", "reasoning.effort"),
    "gpt-6.1-terra": ("GPT-6.1 Terra", "OpenAI API", "reasoning.effort"),
    "gpt-6-luna": ("GPT-6 Luna", "OpenAI API", "reasoning.effort"),
    "gemini-4-carbon": ("Gemini 4 Carbon", "Google API", "reasoning_effort"),
    "gemini-4-argon": ("Gemini 4 Argon", "Google API", "reasoning_effort"),
    "gemini-4-hydrogen": ("Gemini 4 Hydrogen", "Google API", "reasoning_effort"),
    "gemini-4-neon": ("Gemini 4 Neon", "Google API", "reasoning_effort"),
    "qwen__qwen3.8-flash": ("Qwen 3.8 Flash", "OpenRouter (Alibaba)", "reasoning.effort"),
    "qwen__qwen4-max": ("Qwen 4 Max", "OpenRouter (Alibaba)", "reasoning.effort"),
    "qwen__qwen3.8-27b": ("Qwen 3.8 27B", "OpenRouter (Alibaba)", "reasoning.effort"),
    "moonshotai__kimi-k3": ("Kimi K3", "OpenRouter (Moonshot AI)", "reasoning.effort"),
    "moonshotai__kimi-k3.1-pro": ("Kimi K3.1 Pro", "OpenRouter (Moonshot AI)", "reasoning.effort"),
}
FAM = {
    "F1 forward": "F1",
    "F2 backward": "F2b",
    "F2 forward": "F2f",
    "F4 backward": "F4",
    "F5": "F5",
    "F7": "F7",
}
FAMNAME = {
    "F1": "Marker direction panel",
    "F2b": "Paired control, backward",
    "F2f": "Paired control, forward",
    "F4": "Inverse inference",
    "F5": "Mechanism",
    "F7": "Discriminating experiment",
}
ORDER = list(FAMNAME)
# a rubric criterion that asks the solver to rule out a competing reading, against a positive inference
REJECTS = re.compile(
    r"\breject|\brules? out|\bexclud|\brather than\b|\bnot because\b|\bargues? against", re.I
)


def outcome(r: dict) -> str:
    if r["refusal"]:
        return "R"
    if r["cut_off"]:
        return "C"
    if r["malformed"]:
        return "M"
    if r["passed"]:
        return "P"
    return "J" if (r["s_core"] or 0) >= 0.9 else "W"


def rationale_words(response: str | None) -> int | None:
    text = (response or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return len(str(json.loads(text).get("rationale", "")).split())
    except Exception:
        return None


def main(out_path: str) -> None:
    rows = [json.loads(line) for line in (REPORT / "responses.jsonl").read_text().splitlines()]
    calls = json.loads(CALLS.read_text())
    trials = [r for r in rows if r["model"] not in ("oracle", "nop")]
    for r in trials:
        r["o"] = outcome(r)
    rubrics = {}
    for path in glob.glob("outputs/datasets/m1_bench*/*/tests/rubric.json"):
        rubric = json.loads(Path(path).read_text())
        rubrics[rubric["task_id"]] = {c["id"]: c for c in rubric["criteria"]}

    models = []
    for mid, (name, route, param) in NAMES.items():
        mine = [r for r in trials if r["model"] == mid]
        readable = [r for r in mine if r["o"] in "PJW"]
        crit = {"rej": [0, 0], "pos": [0, 0]}
        for r in readable:
            if (r["s_core"] or 0) < 0.9:
                continue
            for c in r["criteria"]:
                d = rubrics[r["task"]][c["id"]]
                if d["core"] or not d["points"]:
                    continue
                kind = "rej" if REJECTS.search(d["text"]) else "pos"
                crit[kind][0] += c["verdict"] == "yes"
                crit[kind][1] += 1
        out = [r["output_tokens"] for r in mine if r["output_tokens"]]
        visible = sum(len(r["response"] or "") / 4 for r in readable)  # four characters per token
        total = sum(r["output_tokens"] for r in readable)
        words = [w for w in (rationale_words(r["response"]) for r in readable) if w is not None]
        models.append(
            {
                "id": mid,
                "name": name,
                "route": route,
                "param": param,
                "level": "high",
                "mean": round(statistics.fmean(r["s"] for r in mine), 3),
                "readable_mean": round(statistics.fmean(r["s"] for r in readable), 3),
                "n_readable": len(readable),
                "passed": sum(r["o"] == "P" for r in mine),
                "counts": {k: sum(r["o"] == k for r in mine) for k in "PJWRCM"},
                "crit": crit,
                "out_median": round(statistics.median(out)),
                "out_max": max(out),
                "think_share": round(max(0.0, 1 - visible / total), 2),
                "latency_median": round(statistics.median(r["latency_s"] for r in mine if r["latency_s"]), 1),
                "words_median": round(statistics.median(words)) if words else None,
                "solver_usd": round(statistics.fmean(r["solver_usd"] for r in mine), 4),
            }
        )
    models.sort(key=lambda m: -m["mean"])

    questions = []
    for task in sorted({r["task"] for r in trials}):
        mine = [r for r in trials if r["task"] == task]
        questions.append(
            {
                "id": task,
                "fam": FAM[mine[0]["family"]],
                "call": calls.get(task, ""),
                "passed_by": sum(r["o"] == "P" for r in mine),
                "counts": {k: sum(r["o"] == k for r in mine) for k in "PJWRCM"},
            }
        )
    questions.sort(key=lambda q: (ORDER.index(q["fam"]), -q["passed_by"], q["id"]))

    by = {(r["task"], r["model"]): r for r in trials}

    def cell(r: dict) -> list:
        return [r["o"], round(r["s"], 2), round(r["s_core"], 2), round(r["s_judge"], 2)]

    totals = collections.Counter(r["o"] for r in trials)
    data = {
        "models": models,
        "questions": questions,
        "cells": {m["id"]: [cell(by[q["id"], m["id"]]) for q in questions] for m in models},
        "totals": dict(totals),
        "famname": FAMNAME,
        "crit_all": {k: [sum(m["crit"][k][i] for m in models) for i in (0, 1)] for k in ("rej", "pos")},
        "spend": round(sum(r["solver_usd"] + r["judge_usd"] for r in rows), 2),
        "n_trials": len(trials),
    }
    Path(out_path).write_text(json.dumps(data, separators=(",", ":")))
    print(dict(totals), data["crit_all"], data["spend"])
    for m in models:
        print(f"{m['name']:18s} mean {m['mean']:.3f} pass {m['passed']:2d} {m['counts']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
