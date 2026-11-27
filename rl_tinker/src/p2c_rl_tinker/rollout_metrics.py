"""Per-batch diagnostics for single-turn rollouts, before the optimizer drops flat groups."""

from collections import defaultdict
from collections.abc import Iterable
from statistics import fmean


def summarize_rollouts(rows: Iterable[dict]) -> dict[str, float | int]:
    """Summarize one split and iteration of the cookbook's rollout summaries.

    Sampling and grader-failure rates include every recorded answer. Quality metrics use graded
    answers, including gated answers, and exclude imputed rewards from failed grades. Group rates
    give equal weight to each group with at least one graded answer.
    """
    sampled = []
    graded = []
    by_group = defaultdict(list)
    for row in rows:
        metrics = row["steps"][-1]["metrics"]
        sampled.append(metrics)
        if metrics["grade_failed"]:
            continue
        graded.append(metrics)
        by_group[row["group_idx"]].append(row["total_reward"])

    out = {"rollouts": len(sampled), "graded_rollouts": len(graded), "graded_groups": len(by_group)}
    if not sampled:
        return out
    out.update(
        grader_failure_rate=1 - len(graded) / len(sampled),
        sampled_tokens=fmean(m["sampled_tokens"] for m in sampled),
        answer_words=fmean(m["answer_words"] for m in sampled),
        cutoff_rate=fmean(m["cut_off"] for m in sampled),
    )
    if not graded:
        return out

    spreads = [max(rewards) - min(rewards) for rewards in by_group.values()]
    high_core = [m for m in graded if m["core"] >= 0.9]
    out.update(
        reward=fmean(reward for rewards in by_group.values() for reward in rewards),
        core=fmean(m["core"] for m in graded),
        rationale=fmean(m["rationale"] for m in graded),
        pass_rate=fmean(m["passed"] for m in graded),
        gated_rate=fmean(m["gated"] for m in graded),
        core_floor_rate=len(high_core) / len(graded),
        rationale_floor_rate=fmean(m["rationale"] >= 0.5 for m in graded),
        flat_group_rate=fmean(spread == 0 for spread in spreads),
        mean_group_reward_range=fmean(spreads),
    )
    if high_core:
        out["rationale_miss_given_high_core"] = fmean(m["rationale"] < 0.5 for m in high_core)
    return out
