"""Grade stored answers again with a rewardkit dataset and compare with the grading they already have.

    uv run python scripts/rewardkit_calibrate.py <rewardkit dataset> <out_dir> <run folder> [...]
        [--per-task N] [--seed S] [--workers W] [--models id,id]

Each run folder is an in-process `evaluate` run (eval/<task>/<model>/01/{answer.json, grading.json}) of the
dataset the rewardkit dataset was repackaged from. For every task, N stored trials whose answer was readable
(grading status ok or contradiction) are drawn at random; each answer is put in a scratch workspace and the
task's own tests/test.sh is run on it, exactly as Harbor's verifier would, with the live judge. No solver is
called. An answer the stored grading calls invalid is never drawn: both graders score it 0 without a judge.
Writes <out_dir>/trials.jsonl (one line per trial, written as each finishes: both gradings, per-criterion
verdicts) and <out_dir>/summary.md: how often the two graders agree on a criterion, on the core, on the pass
flag, and how far the scores move. A trial already in trials.jsonl is not run again.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

VENV_BIN = Path(sys.executable).parent


def stored_trials(runs: list[Path], models: set[str] | None) -> dict[str, list[Path]]:
    """task id -> the trial folders with a readable, graded answer."""
    by_task: dict[str, list[Path]] = {}
    for run in runs:
        for grading in sorted(run.glob("eval/*/*/01/grading.json")):
            trial = grading.parent
            if models and trial.parent.name not in models:
                continue
            if json.loads(grading.read_text())["status"] in ("ok", "contradiction"):
                by_task.setdefault(trial.parents[1].name, []).append(trial)
    return by_task


def criteria_of(detail: object) -> dict[str, dict]:
    """Every judged criterion in reward-details.json, by name."""
    found: dict[str, dict] = {}
    if isinstance(detail, dict):
        if detail.get("kind") == "llm":
            found |= {c["name"]: c for c in detail["criteria"]}
        for component in detail.get("components") or []:
            found |= criteria_of(component.get("detail"))
    return found


def regrade(trial: Path, dataset: Path, work: Path) -> dict:
    task, model = trial.parents[1].name, trial.parent.name
    tests = (dataset / task / "tests").resolve()  # test.sh changes directory, so every path is absolute
    scratch = (work / trial.parents[3].parent.name / task / model).resolve()  # one folder per stored trial
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "app" / "output").mkdir(parents=True)
    shutil.copyfile(trial / "answer.json", scratch / "app" / "output" / "answer.json")
    env = os.environ | {
        "TESTS_DIR": str(tests),
        "OUTPUT_DIR": str(scratch / "app" / "output"),
        "VERIFIER_DIR": str(scratch / "verifier"),
        "PATH": f"{VENV_BIN}:{os.environ['PATH']}",
        "PYTHONDONTWRITEBYTECODE": "1",  # the tests folder is the dataset's own: leave no __pycache__ in it
    }
    done = subprocess.run(["bash", str(tests / "test.sh")], env=env, capture_output=True, text=True)
    (scratch / "test-stdout.txt").write_text(done.stdout + done.stderr)
    old = json.loads((trial / "grading.json").read_text())
    row = {
        "task": task,
        "model": model,
        "trial": str(trial),
        "exit": done.returncode,
        "old": {k: old[k] for k in ("status", "s", "s_core", "s_judge", "passed")},
        "old_criteria": {
            c["id"]: {"verdict": c["verdict"], "points": c["points"], "core": c["core"]}
            for c in old["criteria"]
        },
    }
    reward_path = scratch / "verifier" / "reward.json"
    if not reward_path.exists():
        return row | {"new": None, "error": (done.stdout + done.stderr)[-600:]}
    details = json.loads((scratch / "verifier" / "reward-details.json").read_text())
    judged = {name: c for detail in details.values() for name, c in criteria_of(detail).items()}
    usage = [d.get("usage", {}) for detail in details.values() for d in _leaves(detail)]
    return row | {
        "new": json.loads(reward_path.read_text()),
        "new_criteria": {
            name: {"value": c["value"], "samples": c.get("samples"), "agreement": c.get("agreement")}
            for name, c in judged.items()
        },
        "judge_usd": round(sum(u.get("cost_usd") or 0 for u in usage), 4),
    }


def _leaves(detail: dict) -> list[dict]:
    if detail.get("kind") == "group":
        return [leaf for c in detail["components"] for leaf in _leaves(c["detail"])]
    return [detail]


def summary(rows: list[dict]) -> str:
    graded = [r for r in rows if r.get("new")]
    failed = [r for r in rows if not r.get("new")]
    clean = [r for r in graded if r["old"]["status"] == "ok"]  # the old veto zeroes a contradiction trial
    pairs = [
        (r, cid, old, r["new_criteria"][cid])
        for r in clean
        for cid, old in r["old_criteria"].items()
        if cid in r["new_criteria"]
    ]
    agree = [p for p in pairs if (p[2]["verdict"] == "yes") == (p[3]["value"] >= 0.5)]
    scored = [p for p in pairs if p[2]["points"] > 0 or p[2]["core"]]
    scored_agree = [p for p in scored if (p[2]["verdict"] == "yes") == (p[3]["value"] >= 0.5)]
    old_yes_new_no = sum(1 for p in pairs if p[2]["verdict"] == "yes" and p[3]["value"] < 0.5)
    old_no_new_yes = sum(1 for p in pairs if p[2]["verdict"] != "yes" and p[3]["value"] >= 0.5)
    split = sum(1 for p in pairs if p[3]["agreement"] is not None and p[3]["agreement"] < 1)
    core_same = sum(1 for r in clean if abs(r["old"]["s_core"] - r["new"]["core"]) < 1e-4)
    ds = [r["new"]["reward"] - r["old"]["s"] for r in clean]
    dj = [r["new"]["rationale"] - r["old"]["s_judge"] for r in clean]
    pass_old = sum(bool(r["old"]["passed"]) for r in clean)
    pass_new = sum(r["new"]["passed"] >= 0.5 for r in clean)
    flips = [
        (r["task"], r["model"]) for r in clean if bool(r["old"]["passed"]) != (r["new"]["passed"] >= 0.5)
    ]
    if not clean:
        return f"# No trial was graded ({len(failed)} failed); see the test-stdout.txt files under work/.\n"
    lines = [
        "# rewardkit grading against the stored grading, same answers",
        "",
        f"- Trials graded again: {len(graded)} ({len(failed)} failed to grade). Compared: {len(clean)} whose "
        "stored grading has status ok.",
        f"- Criterion verdicts compared: {len(pairs)}; same verdict {len(agree)} "
        f"({100 * len(agree) / max(1, len(pairs)):.1f}%). Among criteria that carry points or are core: "
        f"{len(scored_agree)} of {len(scored)} ({100 * len(scored_agree) / max(1, len(scored)):.1f}%).",
        f"- Disagreements: stored yes, rewardkit no {old_yes_new_no}; stored no, rewardkit yes "
        f"{old_no_new_yes}.",
        f"- rewardkit's three votes were not unanimous on {split} of {len(pairs)} criteria.",
        f"- Core score identical on {core_same} of {len(clean)} trials.",
        f"- Mean reward: stored {fmean(r['old']['s'] for r in clean):.3f}, rewardkit "
        f"{fmean(r['new']['reward'] for r in clean):.3f} (mean change {fmean(ds):+.3f}, "
        f"mean absolute change {fmean(abs(d) for d in ds):.3f}).",
        f"- Mean rationale score: stored {fmean(r['old']['s_judge'] for r in clean):.3f}, rewardkit "
        f"{fmean(r['new']['rationale'] for r in clean):.3f} (mean change {fmean(dj):+.3f}).",
        f"- Passed: stored {pass_old}, rewardkit {pass_new}; {len(flips)} trials changed side.",
        f"- Judge spend: ${sum(r.get('judge_usd') or 0 for r in graded):.2f}, "
        f"${fmean(r.get('judge_usd') or 0 for r in graded):.3f} per trial.",
        "",
        "## Trials whose pass flag changed",
        "",
        *(f"- `{task}` / {model}" for task, model in flips),
        "",
        "## Trials that failed to grade",
        "",
        *(f"- `{r['task']}` / {r['model']}: exit {r['exit']}" for r in failed),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--per-task", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = args.out_dir / "trials.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    rows = [r for r in rows if r.get("new")]
    done = {r["trial"] for r in rows}
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))  # drop earlier failures; they run again
    rng = random.Random(args.seed)
    by_task = stored_trials(args.runs, set(filter(None, args.models.split(","))) or None)
    chosen = []
    for task in sorted(by_task):
        if not (args.dataset / task).is_dir():
            continue
        picks = rng.sample(by_task[task], min(args.per_task, len(by_task[task])))
        chosen += [t for t in picks if str(t) not in done]
    print(f"{len(chosen)} trials to grade, {len(done)} already graded")
    with ThreadPoolExecutor(args.workers) as pool, log.open("a") as out:
        for row in pool.map(lambda t: regrade(t, args.dataset, args.out_dir / "work"), chosen):
            rows.append(row)
            out.write(json.dumps(row) + "\n")  # as each finishes: a paid grading is never lost to a crash
            out.flush()
            new = row["new"]
            print(row["task"], row["model"], "old", row["old"]["s"], "new", new and new["reward"], flush=True)
    (args.out_dir / "summary.md").write_text(summary(rows))
    print(summary(rows))


if __name__ == "__main__":
    main()
