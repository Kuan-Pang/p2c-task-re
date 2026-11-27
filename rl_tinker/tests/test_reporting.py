import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tinker_cookbook.utils import ml_log

from p2c_rl_tinker.reporting import CHECKPOINT_STEP, chart_metrics, checkpoint_for_eval, training_charts


def rollout(group, reward):
    metrics = {
        "answer_words": 5,
        "sampled_tokens": 8,
        "cut_off": 0,
        "grade_failed": 0,
        "passed": int(reward == 1),
        "gated": 0,
        "rationale": reward,
        "core": reward,
    }
    return {"group_idx": group, "total_reward": reward, "steps": [{"metrics": metrics}]}


def test_training_history_keeps_raw_rows_and_plots_the_unfiltered_scores(tmp_path, monkeypatch):
    run = Mock(id="abc", entity="e", project="p", url="url", settings=SimpleNamespace(mode="online"))
    sdk = Mock()
    sdk.init.return_value = run
    monkeypatch.setattr(ml_log, "wandb", sdk)
    for step, stem, rows in (
        (0, "train", [rollout(0, 1), rollout(0, 0), rollout(1, 0), rollout(1, 0)]),
        (0, "eval_test", [rollout(0, 1)]),
        (1, "eval_test", [rollout(0, 0)]),
    ):
        folder = tmp_path / f"iteration_{step:06d}"
        folder.mkdir(exist_ok=True)
        (folder / f"{stem}_rollout_summaries.jsonl").write_text("\n".join(map(json.dumps, rows)))
    for name, cost in (("grades", 2.5), ("grades_heldout", 1.5)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "judge_spend.json").write_text(json.dumps({"usd": cost}))

    original = ml_log.WandbLogger
    with training_charts({"test_setting": 1}):
        logger = ml_log.WandbLogger(log_dir=tmp_path, project="p")
        logger.log_metrics({"progress/batch": 0, "env/all/reward/total": 0.5, "test/raw": 1}, step=0)
        logger.log_metrics({"test/raw": 0}, step=1)
        logger.log_metrics({"cost/cumulative_usd": 13.5}, step=1)
        logger.close()
    assert ml_log.WandbLogger is original
    assert json.loads((tmp_path / "p2c_wandb_run.json").read_text())["id"] == "abc"
    assert [call.kwargs for call in sdk.log.call_args_list] == [{"step": 0}, {"step": 1}, {"step": 1}]
    train, final_eval, costs = [call.args[0] for call in sdk.log.call_args_list]
    assert train["train/reward"] == 0.25 and train["env/all/reward/total"] == 0.5
    assert train["train/flat_group_rate"] == 0.5
    assert "train/post_update_kl" not in train
    assert train["eval/reward"] == 1 and final_eval["eval/reward"] == 0
    assert [row[CHECKPOINT_STEP] for row in (train, final_eval, costs)] == [0, 1, 1]
    assert costs["cost/judge_usd"] == 4 and not any(k.startswith(("train/", "eval/")) for k in costs)
    run.define_metric.assert_any_call("eval/*", step_metric=CHECKPOINT_STEP, step_sync=False)
    run.summary.update.assert_called_with({"judge/usd": 2.5, "judge_heldout/usd": 1.5})


def test_measured_post_update_kl_is_available_on_its_update_row(tmp_path):
    metrics = {"progress/batch": 3, "optim/kl_sample_train_v2": 0.0, "kl_pre_post_v2": 0.07}
    assert chart_metrics(tmp_path, 3, metrics)["train/post_update_kl"] == 0.07
    assert "train/post_update_kl" not in chart_metrics(tmp_path, 4, {"test/raw": 1})


def test_standalone_eval_resolves_the_actual_checkpoint_without_guessing(tmp_path):
    (tmp_path / "checkpoints.jsonl").write_text(json.dumps({"sampler_path": "model/final", "batch": 7}))
    assert checkpoint_for_eval(tmp_path, None, None) == 0
    assert checkpoint_for_eval(tmp_path, "model/final", None) == 7
    assert checkpoint_for_eval(tmp_path, "other/final", None) is None
    assert checkpoint_for_eval(tmp_path, "other/final", 4) == 4
    with pytest.raises(ValueError, match="inconsistent"):
        checkpoint_for_eval(tmp_path, "model/final", 12)
