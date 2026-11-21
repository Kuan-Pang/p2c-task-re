"""Data for the page's third part: four OpenAI models at five reasoning-effort levels, definitions-only questions.

    uv run python scripts/results_page/build_effort_data.py <data.json> <out.json>      (run from the repo root)

Reads the bench_report output of each level and, for the grading history, the run folders themselves. For the
three models that are in the 17-model definitions-only run, `high` is their rows of that run and the other four
levels are the sweep's own runs; GPT-6.2 Sol, added afterwards and not in that run, has a run of its own at all
five levels (`sol_<level>`). Cost is the solver's (tokens at list price, as the ledger has it); judging is
reported apart, as spent (every grading pass) and as one pass costs (the tokens of the grading that was kept).
"""

import glob
import json
import random
import statistics
import sys
from pathlib import Path

from p2c_task_re.grading import grade

LEVELS = ["low", "medium", "high", "xhigh", "max"]
SWEEP = "outputs/review/m1_bench_defs_effort"
FOLDER = {level: f"{SWEEP}/{level}" for level in LEVELS} | {"high": "outputs/review/m1_bench_defs"}
MODELS = ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]  # dearest first
OWN_RUNS = {
    "gpt-6.2-sol": "sol"
}  # models whose five levels are all runs of the sweep: <SWEEP>/<prefix>_<level>
NAMES = {"gpt-6.2-sol": "GPT-6.2 Sol"}  # models data.json does not list
COMPARISONS = len(MODELS) * (len(LEVELS) - 1)
RESAMPLES = 10000
DATASET = Path("outputs/datasets/m1_bench_defs")
JUDGE = "claude-sonnet-5-5"
JUDGE_PRICE = {"input": 2.0, "output": 10.0}  # models.roles.judge.price_per_mtok in every run's config.json
# the sweep's own run folders (the 17-model run that supplies `high` for three models is not one of them)
RUNS = {
    f"{prefix}{level}": f"outputs/runs/bench_m1_defs_effort_{prefix}{level}"
    for prefix, levels in (("", ["low", "medium", "xhigh", "max"]), ("sol_", LEVELS))
    for level in levels
}


def load(level):
    """(task, model) -> trial row at one level, each model from the folder that holds it."""
    out = {}
    for folder in [FOLDER[level]] + [f"{SWEEP}/{prefix}_{level}" for prefix in OWN_RUNS.values()]:
        for line in Path(folder, "responses.jsonl").read_text().splitlines():
            r = json.loads(line)
            own = OWN_RUNS.get(r["model"])
            if r["model"] in MODELS and (
                folder.endswith(f"/{own}_{level}") if own else folder == FOLDER[level]
            ):
                assert (r["task"], r["model"]) not in out
                out[r["task"], r["model"]] = r
    return out


def outcome(r):
    if r["refusal"]:
        return "R"
    if r["cut_off"]:
        return "C"
    if r["malformed"]:
        return "M"
    if r["passed"]:
        return "P"
    return "J" if (r["s_core"] or 0) >= 0.9 else "W"


def kept_grading(r):
    """The grading.json a trial ended with (its votes, statuses and the judge tokens it took)."""
    return json.loads((Path(r["trial_dir"]) / "grading.json").read_text())


def solver_usd(r):
    """A trial's solver cost as the run recorded it (bench_report's row rounds it to six decimals)."""
    return json.loads((Path(r["trial_dir"]) / "solver.json").read_text())["cost_usd"] or 0


def one_pass_usd(r):
    usage = kept_grading(r)["judge_usage"].get(JUDGE, {})
    return (
        usage.get("input_tokens", 0) * JUDGE_PRICE["input"]
        + usage.get("output_tokens", 0) * JUDGE_PRICE["output"]
    ) / 1e6


def repaired(r):
    """A malformed answer read with its one stray closing brace dropped: (core right, score counting the core only).

    Every malformed answer in the sweep is a complete answer object followed by one extra `}`. The grader's strict
    parser rejects it; this reads it and scores the core without the judge, so the rationale counts 0 (a lower
    bound). A core that only the judge can score is left as not right (None).
    """
    text = (r["response"] or "").strip()
    assert text.endswith("}"), r["trial_dir"]
    parsed = grade.parse_answer(text[:-1].rstrip())
    assert parsed is not None, r["trial_dir"]
    tests = DATASET / r["task"] / "tests"
    rubric, gold = (
        json.loads((tests / "rubric.json").read_text()),
        json.loads((tests / "gold.json").read_text()),
    )
    if any(c.get("core") for c in rubric["criteria"]):
        return None, 0.0
    core = grade.score_core(rubric, gold["answer"], parsed.answer, {})
    return core.score >= 0.9, rubric["w_core"] * core.score


def lenient(r):
    """(core right, score) with malformed answers read as `repaired` reads them; other trials as graded."""
    if outcome(r) == "M":
        right, s = repaired(r)
        return float(bool(right)), s
    return float(outcome(r) in "PJ"), r["s"] or 0


def point(rows):
    o = [outcome(r) for r in rows]
    n = len(rows)
    readable = [r for r, k in zip(rows, o, strict=True) if k in "PJW"]
    mal = [repaired(r) for r, k in zip(rows, o, strict=True) if k == "M"]
    return {
        "n": n,
        "counts": {k: o.count(k) for k in "PJWRCM"},
        "passed": o.count("P"),
        "core_right": o.count("P") + o.count("J"),
        "readable": len(readable),
        "mean": round(statistics.fmean(r["s"] or 0 for r in rows), 3),
        "se": round(statistics.stdev(r["s"] or 0 for r in rows) / n**0.5, 3),
        "mean_readable": round(statistics.fmean(r["s"] or 0 for r in readable), 3) if readable else None,
        "rationale": round(statistics.fmean(r["s_judge"] or 0 for r in readable), 3) if readable else None,
        "mean_lenient": round(statistics.fmean(lenient(r)[1] for r in rows), 3),
        "core_lenient": int(sum(lenient(r)[0] for r in rows)),
        "mal_core_right": sum(1 for right, _ in mal if right),
        "mal_core_judged": sum(1 for right, _ in mal if right is None),
        "cost": round(sum(solver_usd(r) for r in rows), 7),
        "judge_usd": round(sum(r["judge_usd"] or 0 for r in rows), 2),
        "judge_one_pass": round(sum(one_pass_usd(r) for r in rows), 2),
        "out_median": round(statistics.median(r["output_tokens"] for r in rows)),
        "out_total": sum(r["output_tokens"] for r in rows),
        "out_max": max(r["output_tokens"] for r in rows),
        "lat_median": round(statistics.median(r["latency_s"] for r in rows), 1),
        "lat_max": round(max(r["latency_s"] for r in rows)),
    }


def paired(a, b, rng):
    """Mean of b - a over the questions: its standard error, a 95% interval from resampling the questions, and the
    interval widened for all the model-by-level comparisons against low (Bonferroni, `lo_all`/`hi_all`)."""
    d = [y - x for x, y in zip(a, b, strict=True)]
    n = len(d)
    means = sorted(statistics.fmean(rng.choices(d, k=n)) for _ in range(RESAMPLES))
    k, k_all = int(0.025 * RESAMPLES), int(0.025 / COMPARISONS * RESAMPLES)
    return {
        "delta": round(statistics.fmean(d), 3),
        "se": round(statistics.stdev(d) / n**0.5, 3),
        "lo": round(means[k], 3),
        "hi": round(means[RESAMPLES - 1 - k], 3),
        "lo_all": round(means[k_all], 3),
        "hi_all": round(means[RESAMPLES - 1 - k_all], 3),
        "up": sum(x > 1e-9 for x in d),
        "down": sum(x < -1e-9 for x in d),
    }


def grading_history():
    """What the regrade passes did, read from the sweep's run folders (set-aside gradings are kept beside the
    final one as grading.fallback*.json; summary.before_regrade.json is the first pass's summary)."""
    h = {
        "ungraded_first_pass": 0,
        "fallback_first_pass": 0,
        "graded_twice_more": 0,
        "compared": 0,
        "score_changed": 0,
        "pass_changed": 0,
        "changes": [],
        "fallback_votes_left": 0,
    }
    for name, base in RUNS.items():
        (run,) = glob.glob(base + "/*/eval")
        first = json.loads(Path(run, "summary.before_regrade.json").read_text())
        ungraded = {(row["task_id"], row["agent"]) for row in first["rows"] if row["n_invalid"]}
        h["ungraded_first_pass"] += len(ungraded)
        for trial in sorted(glob.glob(run + "/*/*/01")):
            task, agent = trial.split("/")[-3:-1]
            final = json.loads(Path(trial, "grading.json").read_text())
            h["fallback_votes_left"] += any(
                v["model"] != JUDGE for c in final["criteria"] for v in c.get("votes", [])
            )
            earlier = sorted(glob.glob(trial + "/grading.fallback*.json"))
            was_ungraded = (task, agent) in ungraded
            h["graded_twice_more"] += len(earlier) + was_ungraded >= 2
            if not earlier:
                continue
            h["fallback_first_pass"] += not was_ungraded
            h["compared"] += 1
            old = [json.loads(Path(p).read_text()) for p in earlier]
            if any(abs(o["s"] - final["s"]) > 1e-9 for o in old):
                h["score_changed"] += 1
                h["changes"].append(
                    {
                        "run": name,
                        "task": task,
                        "model": agent,
                        "final": final["s"],
                        "earlier": [o["s"] for o in old],
                    }
                )
            h["pass_changed"] += any(o["passed"] != final["passed"] for o in old)
    return h


def main(data_path, out_path):
    D = json.loads(Path(data_path).read_text())
    names = {m["id"]: m["name"] for m in D["models"]} | NAMES
    tasks = [q["id"] for q in D["questions"]]
    runs = {level: load(level) for level in LEVELS}
    for level, run in runs.items():
        assert set(run) == {(t, m) for t in tasks for m in MODELS}, (level, len(run))
    rng = random.Random(0)
    score = lambda level, m: [runs[level][t, m]["s"] or 0 for t in tasks]  # noqa: E731
    core = lambda level, m: [float(outcome(runs[level][t, m]) in "PJ") for t in tasks]  # noqa: E731
    passed = lambda level, m: [float(outcome(runs[level][t, m]) == "P") for t in tasks]  # noqa: E731
    score_len = lambda level, m: [lenient(runs[level][t, m])[1] for t in tasks]  # noqa: E731
    models = []
    for m in MODELS:
        points = [{"effort": level, **point([runs[level][t, m] for t in tasks])} for level in LEVELS]
        vs_low = {
            level: {
                "mean": paired(score("low", m), score(level, m), rng),
                "core": paired(core("low", m), core(level, m), rng),
                "mean_lenient": paired(score_len("low", m), score_len(level, m), rng),
            }
            for level in LEVELS[1:]
        }
        # where a level was cut off on some questions: every level's mean over the questions that level finished
        same = {}
        for level in LEVELS:
            done = [t for t in tasks if outcome(runs[level][t, m]) != "C"]
            if len(done) < len(tasks):
                same[level] = {
                    "n": len(done),
                    "means": {
                        lv: round(statistics.fmean(runs[lv][t, m]["s"] or 0 for t in done), 3)
                        for lv in LEVELS
                    },
                }
        models.append(
            {
                "id": m,
                "name": names[m],
                "points": points,
                "vs_low": vs_low,
                "same_questions": same,
                "high_reused": m not in OWN_RUNS,
            }
        )
    pooled = [
        {"effort": level, **point([runs[level][t, m] for m in MODELS for t in tasks])} for level in LEVELS
    ]
    # the models together: one value per question (its mean over the models), resampled over questions
    both = lambda f, level: [statistics.fmean(f(level, m)[i] for m in MODELS) for i in range(len(tasks))]  # noqa: E731
    pooled_vs_low = {
        level: {
            "mean": paired(both(score, "low"), both(score, level), rng),
            "core": paired(both(core, "low"), both(core, level), rng),
            "passed": paired(both(passed, "low"), both(passed, level), rng),
            "mean_lenient": paired(both(score_len, "low"), both(score_len, level), rng),
        }
        for level in LEVELS[1:]
    }
    pooled_vs_medium = {
        level: {"mean": paired(both(score, "medium"), both(score, level), rng)} for level in LEVELS[2:]
    }
    # how stable the passes are: (question, model) cells by the number of levels they pass at
    cells = [[outcome(runs[level][t, m]) == "P" for level in LEVELS] for m in MODELS for t in tasks]
    turnover = {
        "every_level": sum(all(c) for c in cells),
        "some_level": sum(any(c) for c in cells),
        "questions_ever_passed": len(
            {t for m in MODELS for t in tasks if any(outcome(runs[level][t, m]) == "P" for level in LEVELS)}
        ),
    }
    # how often the kept gradings' three votes disagreed
    split = total = 0
    for level in LEVELS:
        for r in runs[level].values():
            for c in kept_grading(r)["criteria"]:
                votes = {v["verdict"] for v in c.get("votes", []) if v["valid"]}
                total += bool(votes)
                split += len(votes) > 1
    new = [
        runs[level][t, m]
        for level in LEVELS
        for m in MODELS
        for t in tasks
        if level != "high" or m in OWN_RUNS
    ]
    out = {
        "levels": LEVELS,
        "models": models,
        "pooled": pooled,
        "pooled_vs_low": pooled_vs_low,
        "pooled_vs_medium": pooled_vs_medium,
        "turnover": turnover,
        "n_questions": len(tasks),
        "n_trials": len(tasks) * len(MODELS),
        "new_trials": len(new),
        "comparisons": COMPARISONS,
        "spend_solver": round(sum(solver_usd(r) for r in new), 2),
        "spend_total": round(sum(solver_usd(r) + (r["judge_usd"] or 0) for r in new), 2),
        "spend_judge": round(sum(r["judge_usd"] or 0 for r in new), 2),
        "spend_judge_one_pass": round(sum(one_pass_usd(r) for r in new), 2),
        "grading": grading_history(),
        "split_votes": {"split": split, "criteria": total},
    }
    Path(out_path).write_text(json.dumps(out, separators=(",", ":")))
    for m in models:
        print(
            m["name"],
            [
                (p["effort"], p["mean"], p["passed"], p["core_right"], round(p["cost"], 3), p["out_median"])
                for p in m["points"]
            ],
        )
    print("pooled vs low", {k: v["mean"] for k, v in pooled_vs_low.items()})
    print(
        "turnover",
        turnover,
        "| grading",
        {k: v for k, v in out["grading"].items() if k != "changes"},
        "| split",
        out["split_votes"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
