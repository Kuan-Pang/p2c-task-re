"""Data for the page's second part: the definitions-only benchmark run with `harbor run`, graded by rewardkit.

    uv run python scripts/results_page/build_harbor_data.py <data.json> <examples.json> <out.json>

Run it from the repo root.

Reads every trial of jobs/bench-m1-defs (result.json and verifier/reward-details.json), the definitions-only
dataset and its manifest, the first benchmark's answers for the same 17 models (premises shown, in-process
grader), the two calibration summaries, the audit of the job, and the pass count of an earlier in-process run
of these questions. Rows and columns follow data.json, so the
grids of both parts line up; the two models added on 2026-11-20 come last.

Outcome of a Harbor trial: R, C or M when the gate scored it 0 without the judge (refused by the provider,
cut off at the output cap, or not the JSON asked for); otherwise P when `passed` is 1, J when the core is
right (`core` at 0.9 or more) and it did not pass, and W when the core is not right.
"""

import collections
import datetime
import json
import re
import statistics
import sys
from pathlib import Path

JOB = Path("jobs/bench-m1-defs")
SHOWN = "outputs/review/m1_bench17/responses.jsonl"  # the first benchmark, with the two added models
DATASET = Path("outputs/datasets/m1_bench_defs")
CALIBRATION = "outputs/review/harbor_native/calibration"
AUDIT = "outputs/review/harbor_native/bench_m1_defs_audit.txt"
# an in-process run of the same 17 models on these questions; the page quotes its pass count in one caveat
EARLIER = "outputs/review/m1_bench_defs/responses.jsonl"
CUT_OFF = {"length", "max_tokens", "max_output_tokens"}
KEYS = ("reward", "core", "rationale", "passed", "valid_answer")
ADDED = {"moonshotai__kimi-k3": "Kimi K3", "moonshotai__kimi-k3.1-pro": "Kimi K3.1 Pro"}


def judge_usd(detail):
    if isinstance(detail, list):
        return sum(judge_usd(item) for item in detail)
    if not isinstance(detail, dict):
        return 0.0
    own = (detail.get("usage") or {}).get("cost_usd") or 0.0
    return own + sum(judge_usd(c.get("detail")) for c in detail.get("components") or [])


def shown_outcome(r):
    if r["refusal"]:
        return "R"
    if r["cut_off"]:
        return "C"
    if r["malformed"]:
        return "M"
    if r["passed"]:
        return "P"
    return "J" if (r["s_core"] or 0) >= 0.9 else "W"


def shown_side(rows):
    """The first benchmark's figures for a set of its trials (in-process grader)."""
    letters = [shown_outcome(r) for r in rows]
    readable = [r for r, k in zip(rows, letters, strict=True) if k in "PJW"]
    return {
        "n": len(rows),
        "counts": {k: letters.count(k) for k in "PJWRCM"},
        "passed": letters.count("P"),
        "core_right": letters.count("P") + letters.count("J"),
        "readable": len(readable),
        "mean": statistics.fmean(r["s"] or 0 for r in rows),
        "readable_mean": statistics.fmean(r["s"] or 0 for r in readable) if readable else None,
        "rationale": statistics.fmean(r["s_judge"] or 0 for r in readable) if readable else None,
    }


def trial(folder):
    result = json.loads((folder / "result.json").read_text())
    details = json.loads((folder / "verifier" / "reward-details.json").read_text())
    rewards = result["verifier_result"]["rewards"]
    assert set(rewards) == set(KEYS) and result["exception_info"] is None, folder
    meta = result["agent_result"]["metadata"]
    gated = "answer_is_usable" in json.dumps(details["valid_answer"])
    assert gated == (rewards["valid_answer"] == 0), folder
    if gated:
        assert not any(rewards.values()), folder
        letter = "R" if meta.get("refusal") else "C" if meta.get("stop_reason") in CUT_OFF else "M"
    else:
        letter = "P" if rewards["passed"] >= 0.5 else "J" if rewards["core"] >= 0.9 else "W"
    judged = [c for part in details.values() if part.get("kind") == "llm" for c in part["criteria"]]
    for c in judged:
        assert len(c["samples"]) == 3 and None not in c["samples"], folder
    info = result["agent_info"]["model_info"]
    return {
        "task": result["task_name"].split("/", 1)[1],
        "model": info["name"].replace("/", "__"),
        "letter": letter,
        "rewards": rewards,
        "solver": result["agent_result"]["cost_usd"] or 0.0,
        "judge": sum(judge_usd(part) for part in details.values()),
        "judged_core": details["core"].get("kind") == "llm",
        "out": result["agent_result"]["n_output_tokens"] or 0,
        "criteria": len(judged),
        "split": sum(len(set(c["samples"])) > 1 for c in judged),
        "zero_weight": sum(c["weight"] == 0 for c in judged),
        "effort": (result["config"]["agent"].get("kwargs") or {}).get("reasoning_effort"),
    }


def side(rows):
    """The Harbor run's figures for a set of its trials. Means are stored unrounded: the page rounds once."""
    letters = [r["letter"] for r in rows]
    judged = [r for r in rows if r["letter"] in "PJW"]
    mean = lambda key, over: statistics.fmean(r["rewards"][key] for r in over) if over else None  # noqa: E731
    return {
        "n": len(rows),
        "counts": {k: letters.count(k) for k in "PJWRCM"},
        "passed": letters.count("P"),
        "core_right": sum(r["rewards"]["core"] >= 0.9 for r in rows),
        "judged": len(judged),
        "mean": mean("reward", rows),
        "core": mean("core", rows),
        "rationale": mean("rationale", rows),
        "valid_answer": mean("valid_answer", rows),
        "pass_rate": mean("passed", rows),
        "judged_mean": mean("reward", judged),
        "judged_rationale": mean("rationale", judged),
        "solver_usd": round(sum(r["solver"] for r in rows), 2),
        "judge_usd": round(sum(r["judge"] for r in rows), 2),
        "out_median": round(statistics.median(r["out"] for r in rows if r["out"])),
        "se": statistics.stdev(r["rewards"]["reward"] for r in rows) / len(rows) ** 0.5,
    }


def calibration(variant):
    text = Path(f"{CALIBRATION}/{variant}/summary.md").read_text()

    def grab(pattern):
        found = re.search(pattern, text)
        assert found, pattern
        return [float(x) if "." in x else int(x) for x in found.groups()]

    (n,) = grab(r"Compared: (\d+) whose")
    criteria, same, share = grab(r"Criterion verdicts compared: (\d+); same verdict (\d+) \(([\d.]+)%\)")
    stricter, looser = grab(r"stored yes, rewardkit no (\d+); stored no, rewardkit yes (\d+)")
    reward_then, reward_now = grab(r"Mean reward: stored ([\d.]+), rewardkit ([\d.]+)")
    rat_then, rat_now = grab(r"Mean rationale score: stored ([\d.]+), rewardkit ([\d.]+)")
    pass_then, pass_now, flipped = grab(r"Passed: stored (\d+), rewardkit (\d+); (\d+) trials changed side")
    return {
        "n": n,
        "criteria": criteria,
        "same": same,
        "share": share,
        "stricter": stricter,
        "looser": looser,
        "reward": [reward_then, reward_now],
        "rationale": [rat_then, rat_now],
        "passed": [pass_then, pass_now],
        "flipped": flipped,
    }


def background(path):
    text = Path(path).read_text(encoding="utf-8")
    return re.search(r"^# Background\n(.*?)(?=^# Question\b)", text, re.S | re.M).group(1).strip()


def main(data_path, examples_path, out_path):
    D = json.loads(Path(data_path).read_text())
    order = [q["id"] for q in D["questions"]]
    fam = {q["id"]: q["fam"] for q in D["questions"]}
    roster = {m["id"]: m["name"] for m in D["models"]} | ADDED
    manifest = {m["task_id"]: m for m in json.loads((DATASET / "manifest.json").read_text())}
    assert set(manifest) == set(order)

    trials = [trial(p.parent) for p in sorted(JOB.glob("*/result.json"))]
    by = {(t["task"], t["model"]): t for t in trials}
    assert len(trials) == len(by) == len(order) * len(roster) == 595
    assert {t["task"] for t in trials} == set(order) and {t["model"] for t in trials} == set(roster)
    assert {t["effort"] for t in trials} == {"high"}

    shown = {
        (r["task"], r["model"]): r
        for r in map(json.loads, Path(SHOWN).read_text().splitlines())
        if r["model"] in roster
    }
    assert set(shown) == set(by)

    models = []
    for mid, name in roster.items():
        s = shown_side([shown[q, mid] for q in order])
        if mid not in ADDED:  # the first part of the page shows these 15 from data.json: the two must agree
            first = next(m for m in D["models"] if m["id"] == mid)
            assert s["counts"] == first["counts"] and round(s["mean"], 3) == first["mean"], mid
        models.append(
            {
                "id": mid,
                "name": name,
                "added": mid in ADDED,
                "shown": s,
                "now": side([by[q, mid] for q in order]),
            }
        )
    # the added models go last in the first part's order, better premises-shown mean first
    models.sort(key=lambda m: (m["added"], -m["shown"]["mean"] if m["added"] else 0))
    ids = [m["id"] for m in models]

    def shown_cell(r):
        return [
            shown_outcome(r),
            round(r["s"] or 0, 4),
            round(r["s_core"] or 0, 4),
            round(r["s_judge"] or 0, 4),
        ]

    cells = {
        mid: [
            [
                by[q, mid]["letter"],
                *(round(by[q, mid]["rewards"][k], 4) for k in ("reward", "core", "rationale")),
            ]
            for q in order
        ]
        for mid in ids
    }
    questions = []
    for q in order:
        rows, before, m = (
            [by[q, mid] for mid in ids],
            [shown_outcome(shown[q, mid]) for mid in ids],
            manifest[q],
        )
        questions.append(
            {
                "id": q,
                "fam": fam[q],
                "kept_words": m["kept_background_words"],
                "shipped_words": m["shipped_background_words"],
                "status": m["status"],
                "n_open": len(m["open_issues"]),
                "well_posed": m["well_posed"],
                "passed": [before.count("P"), sum(r["letter"] == "P" for r in rows)],
                "core": [sum(k in "PJ" for k in before), sum(r["rewards"]["core"] >= 0.9 for r in rows)],
                "judged": sum(r["letter"] in "PJW" for r in rows),
            }
        )
    examples = []
    for e in json.loads(Path(examples_path).read_text()):
        t, m, x = e["id"], manifest[e["id"]], next(x for x in questions if x["id"] == e["id"])
        kept = background(DATASET / t / "instruction.md")
        assert len(kept.split()) == m["kept_background_words"], t
        examples.append(
            {
                "id": t,
                "kept": kept,
                "kept_words": m["kept_background_words"],
                "shipped_words": m["shipped_background_words"],
                "units": m["units"],
                "status": m["status"],
                "n_open": len(m["open_issues"]),
                "counts": side([by[t, mid] for mid in ids])["counts"],
                "core_right": x["core"][1],
                "judged": x["judged"],
                "passed": x["passed"][1],
                "passed_shown": x["passed"][0],
            }
        )
    by_family = []
    for f in dict.fromkeys(fam.values()):
        rows = [by[q, mid] for q in order if fam[q] == f for mid in ids]
        by_family.append({"fam": f, "questions": sum(v == f for v in fam.values()), **side(rows)})

    # the two leaders against the third model, question by question
    ranked = sorted(models, key=lambda m: -m["now"]["mean"])
    lead = []
    for m in ranked[:2]:
        diffs = [
            by[q, m["id"]]["rewards"]["reward"] - by[q, ranked[2]["id"]]["rewards"]["reward"] for q in order
        ]
        lead.append(
            {
                "id": m["id"],
                "delta": statistics.fmean(diffs),
                "se": statistics.stdev(diffs) / len(diffs) ** 0.5,
            }
        )
    # the questions the most cut-off model finished, and how the other models did on the same ones
    most_cut = max(models, key=lambda m: m["now"]["counts"]["C"])
    done = [q for q in order if by[q, most_cut["id"]]["letter"] in "PJW"]
    same = {
        m["id"]: statistics.fmean(by[q, m["id"]]["rewards"]["reward"] for q in done)
        for m in models
        if all(by[q, m["id"]]["letter"] in "PJW" for q in done)
    }
    core_now = {x["id"]: x["core"][1] for x in questions}
    judged_core = sorted({t["task"] for t in trials if t["judged_core"]})
    assert {fam[q] for q in judged_core} == {"F5", "F7"}

    job = json.loads((JOB / "result.json").read_text())
    started, finished = (datetime.datetime.fromisoformat(job[k]) for k in ("started_at", "finished_at"))
    config = json.loads((JOB / "config.json").read_text())
    audit = Path(AUDIT).read_text()
    boundary = re.search(
        r"For (\d+), the opposite outcome would flip passed: (\d+) fails would become passes and "
        r"(\d+) passes would become fails",
        audit,
    )
    assert boundary and "No grading error found in any of the 595 trials" in audit
    assert "gpt-6-luna, 5 trials" in audit and "followed by exactly one stray closing brace" in audit
    flips = re.search(r"- Would become a pass: (.*)\n- Would become a fail: (.*)\n", audit)
    boundary_models = re.findall(r"([\w.-]+) and \d{4}\.", flips.group(1) + "; " + flips.group(2))
    kept_share = {
        f: statistics.median(
            m["kept_background_words"] / m["shipped_background_words"]
            for q, m in manifest.items()
            if fam[q] == f
        )
        for f in dict.fromkeys(fam.values())
    }
    earlier = [r for r in map(json.loads, Path(EARLIER).read_text().splitlines()) if r["model"] in roster]
    assert {(r["task"], r["model"]) for r in earlier} == set(by) and len(earlier) == len(by)
    statuses = [m["status"] for m in manifest.values()]
    total = side(trials)
    out = {
        "models": models,
        "cells": cells,
        "cells_shown": {mid: [shown_cell(shown[q, mid]) for q in order] for mid in ids},
        "total": total,
        "shown17": shown_side(list(shown.values())),
        "questions": questions,
        "examples": examples,
        "by_family": by_family,
        "build": {
            "clean": statuses.count("clean"),
            "open": statuses.count("open_issues"),
            "well_posed": dict(collections.Counter(m["well_posed"] for m in manifest.values())),
            "median_shipped": statistics.median(m["shipped_background_words"] for m in manifest.values()),
            "median_kept": statistics.median(m["kept_background_words"] for m in manifest.values()),
            "kept_share": kept_share,
            "undefined_questions": sum(
                any(x.startswith("undefined in the result") for x in m["open_issues"])
                for m in manifest.values()
            ),
            "leftover_questions": sum(
                any(x.startswith("the result still states") for x in m["open_issues"])
                for m in manifest.values()
            ),
        },
        "criteria": sum(t["criteria"] for t in trials),
        "split": sum(t["split"] for t in trials),
        "split_trials": sum(t["split"] > 0 for t in trials),
        "zero_weight": sum(t["zero_weight"] for t in trials),
        "boundary": [int(x) for x in boundary.groups()],
        "boundary_models": boundary_models,
        "minutes": round((finished - started).total_seconds() / 60),
        "n_concurrent": config["n_concurrent_trials"],
        "retries": job["stats"]["n_retries"],
        "errors": job["stats"]["n_errored_trials"],
        "lead": lead,
        "third": ranked[2]["id"],
        "finished": {
            "id": most_cut["id"],
            "n": len(done),
            "core": sorted(core_now[q] for q in done),
            "same": same,
        },
        "judged_core": len(judged_core),
        "calibration": {v: calibration(v) for v in ("shown", "defs")},
        "spend": {
            "solver": round(sum(t["solver"] for t in trials), 2),
            "judge": round(sum(t["judge"] for t in trials), 2),
        },
        "earlier_in_process": {"n": len(earlier), "passed": sum(shown_outcome(r) == "P" for r in earlier)},
        "spend_added_shown": round(
            sum(r["solver_usd"] + r["judge_usd"] for k, r in shown.items() if k[1] in ADDED), 2
        ),
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    show = lambda s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}  # noqa: E731
    print("harbor", show(total))
    print("shown ", show(out["shown17"]))
    print(
        "split",
        out["split"],
        "of",
        out["criteria"],
        "|",
        out["minutes"],
        "min at -n",
        out["n_concurrent"],
        "| retries",
        out["retries"],
        "errors",
        out["errors"],
        "| spend",
        out["spend"],
        "| added, shown",
        out["spend_added_shown"],
    )
    for m in ranked:
        n, s = m["now"], m["shown"]
        print(
            f"{m['name']:20} reward {n['mean']:.3f} pass {s['passed']:2}->{n['passed']:2} core {s['core_right']:2}->"
            f"{n['core_right']:2} {n['counts']} ${n['solver_usd']} ${n['judge_usd']}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
