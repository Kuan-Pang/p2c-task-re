import pytest

from p2c_rl_tinker.rollout_metrics import summarize_rollouts


def row(group, reward, *, core=0.0, rationale=0.0, passed=0, failed=False):
    metrics = {"grade_failed": failed, "sampled_tokens": 12, "answer_words": 4, "cut_off": 0}
    if not failed:
        metrics.update(core=core, rationale=rationale, passed=passed, gated=0)
    return {"group_idx": group, "total_reward": reward, "steps": [{"metrics": metrics}]}


def test_flat_groups_count_and_failed_grades_do_not_change_quality():
    rows = [
        row(0, 0.5, core=0.9, rationale=0.2),
        row(0, 0.5, core=0.9, rationale=0.2),
        row(1, 0.0),
        row(1, 1.0, core=1.0, rationale=1.0, passed=1),
        row(1, 0.7, failed=True),
    ]
    metrics = summarize_rollouts(rows)
    assert (metrics["rollouts"], metrics["graded_rollouts"], metrics["graded_groups"]) == (5, 4, 2)
    assert metrics["grader_failure_rate"] == pytest.approx(0.2)
    assert metrics["flat_group_rate"] == metrics["mean_group_reward_range"] == 0.5
    assert metrics["reward"] == 0.5
    assert metrics["pass_rate"] == metrics["rationale_floor_rate"] == 0.25
    assert metrics["core_floor_rate"] == 0.75
    assert metrics["rationale_miss_given_high_core"] == pytest.approx(2 / 3)


def test_absent_denominators_are_not_plotted_as_zero():
    assert "rationale_miss_given_high_core" not in summarize_rollouts([row(0, 0)])
    failures = summarize_rollouts([row(0, 0.9, failed=True)])
    assert failures["grader_failure_rate"] == 1 and "reward" not in failures
    assert summarize_rollouts([]) == {"rollouts": 0, "graded_rollouts": 0, "graded_groups": 0}
