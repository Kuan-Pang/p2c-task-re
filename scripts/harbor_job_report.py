"""What a Harbor job of rewardkit tasks cost and scored, per model, including the judge's spend.

    uv run python scripts/harbor_job_report.py jobs/<job> [jobs/<job> ...]

Harbor's own tables and `harbor view` count the solver's tokens only. The judge's spend is in each trial's
verifier/reward-details.json (`usage.cost_usd` of every judged component); this adds it up. Per agent and
model, best mean reward first, it prints the trials, how many ended without a reward, the mean of every
reward key over the trials that have one, how many passed and had the core right, how many answers were
unusable and why, and the solver and judge spend.

An unusable answer is one `finalize.py gate` scored 0 without the judge. It counts as 0 in every mean, so a
model that is often refused or cut off has a low mean for that reason: read the Unusable column beside it.
The causes come from the agent's record of the model call: refused by the provider, cut off at the output
cap, or anything else (a reply that is not the JSON the task asks for).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

KEYS = ("reward", "core", "rationale", "passed", "valid_answer")
CUT_OFF = {"length", "max_tokens", "max_output_tokens"}  # the providers' words for the output cap


def judge_usd(detail: object) -> float:
    """The judge spend recorded under one entry of reward-details.json."""
    if isinstance(detail, list):
        return sum(judge_usd(item) for item in detail)
    if not isinstance(detail, dict):
        return 0.0
    own = (detail.get("usage") or {}).get("cost_usd") or 0.0
    return own + sum(judge_usd(c.get("detail")) for c in detail.get("components") or [])


def value(rewards: dict, key: str) -> float:
    """A reward key; the first task layout called `valid_answer` `answer_format`."""
    if key == "valid_answer" and key not in rewards:
        return rewards.get("answer_format", 0.0)
    return rewards.get(key, 0.0)


def report(job: Path) -> str:
    rows: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for result_path in sorted(job.glob("*/result.json")):
        result = json.loads(result_path.read_text())
        info = result["agent_info"]
        effort = ((result["config"]["agent"].get("kwargs") or {}).get("reasoning_effort")) or "-"
        details_path = result_path.parent / "verifier" / "reward-details.json"
        details = json.loads(details_path.read_text()) if details_path.exists() else {}
        rewards = (result.get("verifier_result") or {}).get("rewards")
        metadata = (result.get("agent_result") or {}).get("metadata") or {}
        gated = "answer_is_usable" in json.dumps(details.get("valid_answer", {}))
        cause = None
        if gated:
            refused, cut = metadata.get("refusal"), metadata.get("stop_reason") in CUT_OFF
            cause = "refused" if refused else "cut off" if cut else "not the JSON asked for"
        rows[info["name"], (info.get("model_info") or {}).get("name") or "-", effort].append(
            {
                "rewards": rewards,
                "unusable": cause,
                "error": (result.get("exception_info") or {}).get("exception_type"),
                "solver": (result.get("agent_result") or {}).get("cost_usd") or 0.0,
                "judge": sum(judge_usd(detail) for detail in details.values()),
            }
        )
    head = ["Agent", "Model", "Effort", "Trials", "No reward", *KEYS, "Passed", "Core right", "Unusable"]
    head += ["Solver $", "Judge $"]
    lines = [f"## {job}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def mean_reward(item: tuple) -> float:
        graded = [t["rewards"] for t in item[1] if t["rewards"]]
        return fmean(value(r, "reward") for r in graded) if graded else -1.0

    for (agent, model, effort), trials in sorted(rows.items(), key=mean_reward, reverse=True):
        graded = [t["rewards"] for t in trials if t["rewards"]]
        means = [f"{fmean(value(r, k) for r in graded):.3f}" if graded else "-" for k in KEYS]
        passed = sum(value(r, "passed") >= 0.5 for r in graded)
        counts = [str(passed), str(sum(r["core"] >= 0.9 for r in graded))]
        causes = [t["unusable"] for t in trials if t["unusable"]]
        why = ", ".join(f"{causes.count(c)} {c}" for c in dict.fromkeys(causes))
        unusable = f"{len(causes)} ({why})" if causes else "0"
        spend = [f"{sum(t[k] for t in trials):.2f}" for k in ("solver", "judge")]
        cells = [agent, model, effort, str(len(trials)), str(len(trials) - len(graded)), *means, *counts]
        lines.append("| " + " | ".join([*cells, unusable, *spend]) + " |")
    everything = [t for trials in rows.values() for t in trials]
    errors = sorted({t["error"] for t in everything if t["error"]})
    lines += [
        "",
        f"{len(everything)} trials; solver ${sum(t['solver'] for t in everything):.2f}, "
        f"judge ${sum(t['judge'] for t in everything):.2f}."
        + (f" Exceptions recorded: {', '.join(errors)}." if errors else ""),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print("\n".join(report(Path(arg)) for arg in sys.argv[1:]))
