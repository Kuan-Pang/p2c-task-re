"""train.py: the Config the CLI builds, the preflight, and the resume guard. No Tinker call."""

from __future__ import annotations

import json

import chz
import pytest
from conftest import HELD_OUT, TRAIN, needs
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure

from p2c_rl_tinker import train


def cli(**overrides) -> train.CLIConfig:
    return train.resolve(chz.Blueprint(train.CLIConfig).apply({"run_name": "t", **overrides}).make())


def test_the_config_is_the_plans(tmp_path):
    config = train.build_config(cli(log_path=str(tmp_path / "run")))
    assert (config.model_name, config.lora_rank, config.learning_rate) == ("Qwen/Qwen3.8-27B", 32, 4.275e-5)
    assert (config.wandb_project, config.wandb_name, config.session_name) == ("p2c-post-train", "t", "t")
    assert (config.max_tokens, config.renderer_name, config.temperature) == (
        32000,
        "qwen3_8_medium_reasoning",
        1.0,
    )
    assert config.loss_fn == "importance_sampling" and config.async_config is None
    assert config.remove_constant_reward_groups and config.num_epochs == 1
    assert (config.eval_every, config.save_every, config.rolling_save_every) == (9, 9, 1)
    assert config.rolling_ttl_seconds == 7 * 24 * 3600
    strategy = config.effective_rollout_strategy()
    assert isinstance(strategy, RetryOnFailure) and strategy.per_rollout_timeout == 0
    builder = config.dataset_builder
    assert (builder.group_size, builder.groups_per_batch, builder.epochs, builder.test_group_size) == (
        8,
        8,
        2,
        4,
    )
    assert builder.work_dir == str(tmp_path / "run" / "grades")
    assert builder.dataset.endswith("outputs/datasets/m1_atlas_rr106_defs_rewardkit_b1")
    assert builder.test_dataset.endswith("outputs/datasets/m1_bench_defs_rewardkit_b1")


def test_the_pilot_arguments_parse():
    config = train.build_config(cli(max_steps=1, groups_per_batch=2, test_dataset=None))
    assert config.max_steps == 1 and config.dataset_builder.test_dataset is None
    assert config.dataset_builder.groups_per_batch == 2
    assert config.log_path.endswith("outputs/rl/t")


def test_native_verifier_applies_to_both_splits_and_policy_drift_is_opt_in():
    config = train.build_config(cli(verifier_backend="harbor", compute_post_kl=True))
    assert config.dataset_builder.grader_config().verifier_backend == "harbor"
    assert config.dataset_builder.grader_config(held_out=True).verifier_backend == "harbor"
    assert config.compute_post_kl and not train.build_config(cli()).compute_post_kl


def test_preflight_names_missing_keys_and_wandb_credentials(monkeypatch):
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(train, "wandb_credentials", lambda: False)
    problems = train.preflight(cli())
    assert any("TINKER_API_KEY" in p for p in problems)
    assert not any("ANTHROPIC_API_KEY" in p for p in problems)
    assert any("W&B has no credentials" in p for p in problems)
    assert not any("W&B" in p for p in train.preflight(cli(wandb_project=None)))
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert not any("W&B" in p for p in train.preflight(cli()))


def test_the_lr_defaults_to_the_cookbooks_rl_start_and_the_run_name_spells_out_the_settings():
    from datetime import UTC, datetime

    raw = chz.Blueprint(train.CLIConfig).apply({}).make()
    resolved = train.resolve(raw, now=datetime(2026, 11, 26, 7, 5, tzinfo=UTC))
    assert resolved.learning_rate == pytest.approx(0.0004275 * 0.1)
    assert resolved.run_name == "rr106-b1-qwen38-27b-med-lr4.275e-05-r32-g8x8-e2-20261126-0705"
    assert train.resolve(chz.replace(raw, learning_rate=1e-5, run_name="x")).learning_rate == 1e-5
    with pytest.raises(ValueError, match="resolved"):
        train.build_config(raw)


def test_a_resume_with_a_changed_layout_is_refused(tmp_path):
    train.record_config(tmp_path, cli(), {"steps": 27})
    first = json.loads((tmp_path / "p2c_config.json").read_text())
    assert first["cli"]["seed"] == 0 and first["versions"]["harbor-rewardkit"] == "0.2.4"
    train.record_config(tmp_path, cli(grader_parallel=8), {"steps": 27})  # not a layout field: allowed
    assert len((tmp_path / "p2c_resumes.jsonl").read_text().splitlines()) == 1
    assert json.loads((tmp_path / "p2c_config.json").read_text()) == first  # the first record is kept
    with pytest.raises(SystemExit, match="seed"):
        train.record_config(tmp_path, cli(seed=1), {"steps": 27})


@needs(TRAIN)
@needs(HELD_OUT)
async def test_the_dry_run_layout(tmp_path, capsys):
    assert await train.cli_main(cli(log_path=str(tmp_path / "run"), dry_run=True)) == 0
    layout = json.loads(capsys.readouterr().out)
    assert (layout["steps"], layout["groups"], layout["rollouts"], layout["last_batch"]) == (27, 212, 1696, 4)
    assert layout["test_tasks"] == 35 and layout["distinct_tasks"] == 106
    assert not (tmp_path / "run").exists()  # a dry run writes nothing


def test_a_judge_override_goes_to_training_only_and_into_the_name(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    raw = chz.Blueprint(train.CLIConfig).apply({"judge": "openai/gpt-6.1-terra"}).make()
    resolved = train.resolve(raw, now=datetime(2026, 11, 26, 8, 0, tzinfo=UTC))
    assert resolved.run_name == "rr106-b1-qwen38-27b-med-lr4.275e-05-r32-g8x8-e2-jgpt61terra-20261126-0800"
    config = train.build_config(chz.replace(resolved, log_path=str(tmp_path / "run")))
    builder = config.dataset_builder
    train_grader, held_out_grader = builder.grader_config(), builder.grader_config(held_out=True)
    assert train_grader.judge == "openai/gpt-6.1-terra" and held_out_grader.judge is None
    assert held_out_grader.work_dir == str(tmp_path / "run" / "grades_heldout")
    assert train_grader.work_dir == str(tmp_path / "run" / "grades")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert any("OPENAI_API_KEY" in p for p in train.preflight(resolved))
