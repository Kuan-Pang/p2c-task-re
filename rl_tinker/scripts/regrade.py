"""Grade stored answers again with another dataset's test.sh, to compare two judge settings on the same
answers.

    cd rl_tinker && nice uv run python scripts/regrade.py plan.json [--parallel 6]

`plan.json` is a list of sets: {"set", "dataset", "answers"[, "repeat"]}. `answers` is a jsonl file with one
record per answer: {"key", "task", "folder"}, where `folder` is a grade folder written by the grader (its
app/output/answer.json is graded again; its verifier/reward-details.json is the reference grade). Each set
writes outputs/rl/judge_checks/<set>/: grades/ (the grader's folders and judge_spend.json) and results.jsonl
(one record per graded answer and repeat: key, repeat, reward and its parts, the judge's per-criterion values,
judge_usd, folder). A rerun skips the (key, repeat) pairs already in results.jsonl.

**At most `--parallel` gradings run at once across all the sets.** Each grading starts a rewardkit process,
which costs about 4 CPU-seconds whatever the judge, so on a 4-CPU allocation keep it at about 6 (a batched
single-sample grading takes about 10 s). The sets' gradings are interleaved, so slow and fast sets share it.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import sys
from pathlib import Path

from p2c_rl_tinker.grader import REPO, GradeFailed, Grader, GraderConfig
from p2c_rl_tinker.tasks import load_tasks


def criteria(folder: str) -> dict[str, dict[str, float]]:
    """Per judged section (rationale, and a judged core), each criterion's value."""
    details = json.loads((Path(folder) / "verifier" / "reward-details.json").read_text())
    out = {}
    for section, d in details.items():
        if isinstance(d, dict) and d.get("kind") == "llm":
            out[section] = {c["name"]: float(c["value"]) for c in d.get("criteria") or []}
    return out


def plan_work(entry: dict, parallel: int) -> tuple[Grader, dict, Path, list[tuple[dict, int]]]:
    out = REPO / "outputs" / "rl" / "judge_checks" / entry["set"]
    out.mkdir(parents=True, exist_ok=True)
    tasks = {t.name: t for t in load_tasks(entry["dataset"])}
    answers = [json.loads(line) for line in Path(entry["answers"]).read_text().splitlines() if line.strip()]
    results = out / "results.jsonl"
    done = set()
    if results.is_file():
        done = {(r["key"], r["repeat"]) for r in map(json.loads, results.read_text().splitlines()) if r}
    todo = [(a, k) for a in answers for k in range(entry.get("repeat", 1)) if (a["key"], k) not in done]
    print(f"{entry['set']}: {len(todo)} to do, {len(done)} done", flush=True)
    grader = Grader(GraderConfig(work_dir=str(out / "grades"), max_parallel=parallel))
    return grader, tasks, results, todo


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("--parallel", type=int, default=6)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    limit = asyncio.Semaphore(args.parallel)
    sets = [(entry, *plan_work(entry, args.parallel)) for entry in plan]

    async def one(entry, grader, tasks, results, a: dict, k: int) -> None:
        answer = (Path(a["folder"]) / "app" / "output" / "answer.json").read_text(encoding="utf-8")
        async with limit:
            try:
                g = await grader.grade(tasks[a["task"]], answer)
            except GradeFailed as exc:
                print(f"failed: {entry['set']} {a['key']}: {str(exc)[:200]}", file=sys.stderr, flush=True)
                return
        record = {
            "key": a["key"],
            "task": a["task"],
            "repeat": k,
            "reward": g.reward,
            "core": g.core,
            "rationale": g.rationale,
            "valid_answer": g.valid_answer,
            "passed": g.passed,
            "gated": g.gated,
            "judge_usd": g.judge_usd,
            "attempts": g.attempts,
            "seconds": g.seconds,
            "criteria": criteria(g.folder),
            "folder": g.folder,
        }
        with results.open("a") as f:
            f.write(json.dumps(record) + "\n")

    queues = [
        [(entry, grader, tasks, results, a, k) for a, k in todo]
        for entry, grader, tasks, results, todo in sets
    ]
    # interleave the sets, so a slow set (many judge calls per grading) is not left for last
    work = [w for w in itertools.chain.from_iterable(itertools.zip_longest(*queues)) if w is not None]
    await asyncio.gather(*(one(*w) for w in work))
    for entry, grader, *_ in sets:
        print(
            entry["set"],
            json.dumps({"usd": round(grader.spent_usd, 4), "graded": grader.graded, "failed": grader.failed}),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
