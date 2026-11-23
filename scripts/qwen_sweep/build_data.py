"""Collect the Qwen3.8-27B rollout sweep (local vLLM server) into one JSON file for the results page.

    uv run python scripts/qwen_sweep/build_data.py <out.json>

Six Harbor jobs: {single-shot, atlas} x {low, medium, xhigh}, 35 definitions-only questions x 16 rollouts
(jobs/m1-defs-qwen-local-*-k16). For each job and question it keeps every rollout's scores, and adds the
numbers a GRPO-style study needs: the spread of the reward within a question's group of rollouts, and the
chance that a group of k rollouts drawn from the 16 is not all one value (a group whose rewards are all
equal gives every rollout an advantage of zero). A trial without a reward (`SolverTimeLimit`,
`AtlasTimeLimit`, an API error) is counted, not scored. A grading whose votes came from another judge than
the task's own (`judge.model`) is counted as `fallback`.
"""

import json
import re
import statistics as st
import sys
import tomllib
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "outputs/datasets/m1_bench_defs_rewardkit"
JUDGE = "anthropic/claude-sonnet-5-5"
EFFORTS = ("low", "medium", "xhigh")
AGENTS = {"single": "m1-defs-qwen-local-{e}-k16", "atlas": "m1-defs-qwen-local-atlas-{e}-k16"}
KS = (2, 4, 8, 16)
ATLAS_KEYS = ("turns", "actions", "reveals", "stop", "own_papers")
# The same model through OpenRouter, one trial per question: the earlier benchmark runs.
EARLIER = {"single": "bench-m1-defs", "atlas": "p2c-exp-simulation-harness-v1"}
EARLIER_MODEL = "qwen/qwen3.8-27b"


def tasks() -> list[dict]:
    out = []
    for name in json.loads((DATASET / "rewardkit.json").read_text())["tasks"]:
        meta = tomllib.loads((DATASET / name / "task.toml").read_text())["metadata"]
        out.append({"id": name, "family": meta["family"], "direction": meta.get("direction", "")})
    return out


def trial(path: Path) -> dict:
    r = json.loads(path.read_text())
    ar = r.get("agent_result") or {}
    md = ar.get("metadata") or {}
    atlas = md.get("atlas") or {}
    ex = r.get("exception_info") or {}
    rewards = (r.get("verifier_result") or {}).get("rewards")
    judges = set()
    details = path.parent / "verifier" / "reward-details.json"
    if details.exists():
        judges = set(re.findall(r'"model": "([^"]+)"', details.read_text()))
    return {
        "task": r["task_name"].split("/")[-1],
        "rewards": rewards,
        "exception": ex.get("exception_type"),
        "out": ar.get("n_output_tokens"),
        "latency": md.get("latency_s"),
        "fallback": bool(judges - {JUDGE}),
        "atlas": {k: atlas.get(k) for k in ATLAS_KEYS} if atlas else None,
    }


def p_informative(values: list[float], k: int) -> float | None:
    """Chance that k rollouts drawn without replacement from `values` are not all one value (None: fewer)."""
    n = len(values)
    if n < k:
        return None
    counts: dict[float, int] = {}
    for v in values:
        counts[round(v, 6)] = counts.get(round(v, 6), 0) + 1
    return 1 - sum(comb(c, k) for c in counts.values()) / comb(n, k)


def median(values: list) -> float | None:
    values = [v for v in values if v]
    return st.median(values) if values else None


def job(name: str, order: list[str]) -> dict | None:
    folder = ROOT / "jobs" / name
    if not folder.exists():
        return None
    trials = [trial(p) for p in sorted(folder.glob("*__*/result.json"))]
    by_task: dict[str, list[dict]] = {t: [] for t in order}
    for t in trials:
        by_task.setdefault(t["task"], []).append(t)
    cells = []
    for t in order:
        graded = [x["rewards"] for x in by_task[t] if x["rewards"]]
        rw = [g["reward"] for g in graded]
        cells.append(
            {
                "n": len(by_task[t]),
                "graded": len(graded),
                "reward": rw,
                "core": [g["core"] for g in graded],
                "passed": [g["passed"] for g in graded],
                "mean": st.mean(rw) if rw else None,
                "sd": st.pstdev(rw) if len(rw) > 1 else None,
                "pass_rate": st.mean(g["passed"] for g in graded) if graded else None,
                "inf": {k: p_informative(rw, k) for k in KS},
            }
        )
    graded = [x for x in trials if x["rewards"]]
    full = [c for c in cells if c["graded"] >= 2]
    summary = {
        "trials": len(trials),
        "graded": len(graded),
        "no_reward": {
            e: sum(1 for x in trials if not x["rewards"] and x["exception"] == e)
            for e in sorted({x["exception"] or "none" for x in trials if not x["rewards"]})
        },
        "fallback": sum(1 for x in graded if x["fallback"]),
        "reward": st.mean(x["rewards"]["reward"] for x in graded) if graded else None,
        "core": st.mean(x["rewards"]["core"] for x in graded) if graded else None,
        "rationale": st.mean(x["rewards"]["rationale"] for x in graded) if graded else None,
        "passed": st.mean(x["rewards"]["passed"] for x in graded) if graded else None,
        "valid": st.mean(x["rewards"]["valid_answer"] for x in graded) if graded else None,
        "pass_at_k": st.mean(1.0 if any(c["passed"]) else 0.0 for c in full) if full else None,
        "sd_mean": st.mean(c["sd"] for c in full) if full else None,
        "groups_varied": sum(1 for c in full if c["sd"] and c["sd"] > 0),
        "groups_all_zero": sum(1 for c in full if max(c["reward"]) == 0),
        "groups_all_pass": sum(1 for c in full if min(c["passed"]) == 1),
        "groups_pass_mixed": sum(1 for c in full if 0 < sum(c["passed"]) < len(c["passed"])),
        "inf": {
            k: st.mean(v) if (v := [c["inf"][k] for c in full if c["inf"][k] is not None]) else None
            for k in KS
        },
        "out_median": median([x["out"] for x in trials]),
        "latency_median": median([x["latency"] for x in trials]),
    }
    if any(x["atlas"] for x in trials):
        a = [x["atlas"] for x in trials if x["atlas"]]
        summary["atlas"] = {
            "actions": st.mean(x["actions"] or 0 for x in a),
            "reveals": st.mean(x["reveals"] or 0 for x in a),
            "turns": st.mean(x["turns"] or 0 for x in a),
            "answered": sum(1 for x in a if x["stop"] == "answered"),
        }
    return {"job": name, "summary": summary, "cells": cells}


def earlier(name: str, order: list[str]) -> dict | None:
    folder = ROOT / "jobs" / name
    out: dict[str, float] = {}
    for p in folder.glob("*__*/result.json"):
        r = json.loads(p.read_text())
        if EARLIER_MODEL not in json.dumps(r.get("config", {}).get("agent", {})):
            continue
        rw = (r.get("verifier_result") or {}).get("rewards")
        if rw:
            out[r["task_name"].split("/")[-1]] = rw["reward"]
    if not out:
        return None
    return {"job": name, "mean": st.mean(out.values()), "n": len(out), "cells": [out.get(t) for t in order]}


def main() -> None:
    ts = tasks()
    order = [t["id"] for t in ts]
    data = {"tasks": ts, "ks": KS, "judge": JUDGE, "jobs": {}, "earlier": {}}
    for agent, pattern in AGENTS.items():
        for e in EFFORTS:
            j = job(pattern.format(e=e), order)
            if j:
                data["jobs"][f"{agent}-{e}"] = j
        data["earlier"][agent] = earlier(EARLIER[agent], order)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=1))
    for key, j in data["jobs"].items():
        s = j["summary"]
        print(
            key,
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items() if k != "inf"},
            {k: round(v, 3) for k, v in s["inf"].items() if v is not None},
        )


if __name__ == "__main__":
    main()
