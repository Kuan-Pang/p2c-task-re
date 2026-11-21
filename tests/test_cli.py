"""Tests for the `p2c-pipeline` console script and run.py's stage list (PLAN §10): the installed script
composes the repo's configs from any folder, an eval run goes end to end offline, unbuilt stages fail before
anything runs, and a run folder resumes by skipping what exists. The candidate loop and the M1 stages are
tested in tests/test_run_loop.py.

The console-script tests run the real script in a subprocess with the API keys removed from its
environment, so "offline" is checked rather than assumed. The run.py tests call `run_pipeline` directly.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import Message
from hydra import compose, initialize_config_dir

from p2c_task_re import llm, run
from p2c_task_re.cli import CONFIG_DIR
from p2c_task_re.config import Config, validate
from p2c_task_re.ledger import BudgetExceeded
from p2c_task_re.run import PipelineError

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples" / "tasks"
PIPELINE = Path(sys.executable).parent / "p2c-pipeline"
TASK_IDS = sorted(path.name for path in EXAMPLES.iterdir() if (path / "tests" / "rubric.json").exists())
BUILT = "facts, select, candidates, package, review, evaluate"


def pipeline(*args: str, cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    """Run the installed console script with no API keys in its environment."""
    env = {key: value for key, value in os.environ.items() if not key.endswith("_API_KEY")}
    return subprocess.run(
        [str(PIPELINE), *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=300
    )


def compose_config(*overrides: str) -> Config:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return validate(compose(config_name="pipeline", overrides=list(overrides)))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------ console script


def test_cfg_job_prints_the_composed_config_from_any_folder(tmp_path: Path) -> None:
    proc = pipeline("+experiment=eval", "--cfg", "job", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "run_stages:\n- evaluate\n" in proc.stdout
    assert "judge_regrade:" in proc.stdout
    assert list(tmp_path.iterdir()) == []  # printing the config runs nothing and writes nothing


def test_eval_with_nop_runs_end_to_end_offline(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    proc = pipeline(
        "+experiment=eval", "eval.dataset=examples/tasks", "eval.agents=[nop]", f"hydra.run.dir={run_dir}"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    assert (run_dir / ".hydra" / "config.yaml").is_file()
    assert "evaluate: 3 tasks" in (run_dir / "pipeline.log").read_text(encoding="utf-8")
    snapshot = read_json(run_dir / "config.json")
    assert snapshot["run_stages"] == ["evaluate"]
    assert snapshot["eval"] == {"dataset": "examples/tasks", "agents": ["nop"], "k": 1}
    assert not (run_dir / "calls.jsonl").exists()  # nop makes no model call

    summary = read_json(run_dir / "eval" / "summary.json")
    assert summary["judge_models"] == ["claude-sonnet-5-5", "gpt-6.1-sol"]
    assert [(row["task_id"], row["agent"]) for row in summary["rows"]] == [(t, "nop") for t in TASK_IDS]
    for row in summary["rows"]:
        assert (row["n_valid"], row["mean_s"], row["pass_rate"]) == (1, 0.0, 0.0)
        trial = run_dir / "eval" / row["task_id"] / "nop" / "01"
        assert read_json(trial / "reward.json") == {"reward": 0.0, "core": 0.0, "judged": 0.0}
        assert read_json(trial / "grading.json")["status"] == "invalid_answer"


def test_the_full_run_fails_fast_naming_the_m2_audit(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    proc = pipeline("+experiment=full", f"hydra.run.dir={run_dir}")
    assert proc.returncode == 1
    assert f"not built yet (M2 adds audit); built so far: {BUILT}" in proc.stdout
    assert "Traceback" not in proc.stdout + proc.stderr
    assert sorted(path.name for path in run_dir.iterdir()) == [".hydra", "pipeline.log"]  # Hydra's own


def test_a_yaml_typo_stops_the_script_with_one_line_per_key(tmp_path: Path) -> None:
    configs = shutil.copytree(CONFIG_DIR, tmp_path / "configs")
    stages = configs / "stages" / "default.yaml"
    typo = stages.read_text(encoding="utf-8").replace("judge_samples: 3", "judge_sampels: 3")
    stages.write_text(typo, encoding="utf-8")
    proc = pipeline(
        "--config-path", str(configs), "+experiment=eval", "eval.dataset=examples/tasks",
        f"hydra.run.dir={tmp_path / 'run'}",
    )  # fmt: skip
    assert proc.returncode == 1
    assert "p2c-pipeline: invalid config (2 problem(s)):" in proc.stdout
    assert "  stages.grading.judge_samples: required key is missing\n" in proc.stdout
    assert "  stages.grading.judge_sampels: unknown key (misspelled?)\n" in proc.stdout
    assert "Traceback" not in proc.stdout + proc.stderr


# ------------------------------------------------------------------------------------- stage order


def test_stages_run_in_pipeline_order_whatever_the_config_order() -> None:
    names = [stage.name for stage in run.STAGES]
    assert names == ["facts", "select", "candidates", "audit", "package", "review", "evaluate"]
    assert [stage.name for stage in run.planned_stages(["evaluate", "evaluate"])] == ["evaluate"]
    planned = run.planned_stages(["review", "package", "select", "candidates", "facts"])
    assert [stage.name for stage in planned] == ["facts", "select", "candidates", "package", "review"]


def test_the_pilot_is_built_and_the_full_run_waits_for_the_m2_audit() -> None:
    pilot = compose_config("+experiment=pilot").run_stages
    assert [stage.name for stage in run.planned_stages(pilot)] == pilot
    with pytest.raises(PipelineError, match=r"\(M2 adds audit\); built so far: facts, select, candidates"):
        run.planned_stages(compose_config("+experiment=full").run_stages)


@pytest.mark.parametrize("stage", ["facts", "select", "package", "review"])
def test_the_pilot_stages_need_the_pilot_block(tmp_path: Path, stage: str) -> None:
    cfg = compose_config(f"run_stages=[{stage}]")
    with pytest.raises(PipelineError, match=r"need the `pilot` block: run with `\+experiment=pilot`"):
        run.run_pipeline(cfg, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_an_unknown_or_empty_stage_list_is_refused() -> None:
    with pytest.raises(PipelineError, match="unknown stage.*evalute.*The stages, in order: facts, select"):
        run.planned_stages(["evalute"])
    with pytest.raises(PipelineError, match=r"\+experiment=eval"):
        run.planned_stages([])


@pytest.mark.parametrize(
    ("dataset", "message"),
    [("null", "needs eval.dataset"), ("/no/such/folder", "is not a folder"), ("{empty}", "holds no task")],
)
def test_a_bad_dataset_fails_before_anything_is_written(tmp_path: Path, dataset: str, message: str) -> None:
    (tmp_path / "empty").mkdir()
    cfg = compose_config("+experiment=eval", f"eval.dataset={dataset.format(empty=tmp_path / 'empty')}")
    with pytest.raises(PipelineError, match=message):
        run.run_pipeline(cfg, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_agents_expand_roles_to_their_models_once_each() -> None:
    cfg = compose_config("eval.agents=[oracle,panel,judge,nop]")
    agents = run.eval_agents(cfg)
    assert agents[0] == "oracle" and agents[-1] == "nop"
    assert [agent.model for agent in agents[1:-1]] == ["gpt-6.1-sol", "claude-sonnet-5-5"]  # judge = panel's


# ----------------------------------------------------------------------------------- run folder


class FakeAnthropic:
    """Answers every solver call with text that is not JSON (a valid 0 that needs no judge call)."""

    def __init__(self) -> None:
        self.messages = self
        self.calls = 0

    def stream(self, **_: Any) -> FakeAnthropic:
        self.calls += 1
        return self

    def __enter__(self) -> FakeAnthropic:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def get_final_message(self) -> Message:
        return Message.model_validate(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "I think it goes down."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1000, "output_tokens": 500},  # $0.007 at $2/$10 per Mtok
            }
        )


@pytest.fixture
def fake_anthropic(monkeypatch: pytest.MonkeyPatch) -> FakeAnthropic:
    client = FakeAnthropic()
    monkeypatch.setattr(llm, "get_client", lambda provider: client)
    return client


def eval_config(*overrides: str) -> Config:
    return compose_config("+experiment=eval", f"eval.dataset={EXAMPLES}", "concurrency=1", *overrides)


def test_a_finished_stage_is_skipped_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = eval_config("eval.agents=[nop]")
    run.run_pipeline(cfg, tmp_path)
    summary = (tmp_path / "eval" / "summary.json").read_bytes()

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("evaluate ran again")

    monkeypatch.setattr(run, "evaluate", fail)
    run.run_pipeline(cfg.model_copy(update={"budget_usd": 5.0, "concurrency": 4}), tmp_path)
    assert (tmp_path / "eval" / "summary.json").read_bytes() == summary
    assert read_json(tmp_path / "config.json")["budget_usd"] == 5.0


def test_a_finished_stage_with_an_invalid_trial_runs_again_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = eval_config("eval.agents=[nop]")
    run.run_pipeline(cfg, tmp_path)
    path = tmp_path / "eval" / "summary.json"
    summary = read_json(path)
    summary["rows"][0] |= {"n_valid": 0, "n_invalid": 1}  # as a transient API failure leaves it
    path.write_text(json.dumps(summary), encoding="utf-8")

    run.run_pipeline(cfg, tmp_path)  # the runner reads finished trials back and re-runs the rest
    again = read_json(path)
    assert [row["n_invalid"] for row in again["rows"]] == [0] * len(again["rows"])
    assert again["rows"][0]["n_resumed"] == 1  # the trial folder itself was finished, so nothing was re-run


def test_resuming_with_a_different_config_is_refused(tmp_path: Path) -> None:
    run.run_pipeline(eval_config("eval.agents=[nop]"), tmp_path)
    changed = eval_config("eval.agents=[nop]", "eval.k=2", "stages.grading.judge_samples=1")
    refused = r"different config \(changed: eval.k, stages.grading.judge_samples\)"
    with pytest.raises(PipelineError, match=refused):
        run.run_pipeline(changed, tmp_path)


def older_snapshot(cfg: Config, path: Path, *, without: tuple[str, ...] = ("build", "critic")) -> str:
    """Write the config.json of a run folder made before the `without` blocks of `stages` existed, as the
    M1 pilot folders were (no stages.build, no stages.critic). Returns the text written."""
    snapshot = cfg.model_dump(mode="json")
    for block in without:
        del snapshot["stages"][block]
    path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return path.read_text(encoding="utf-8")


def test_a_run_folder_older_than_a_config_key_resumes_under_the_value_it_ran_with(tmp_path: Path) -> None:
    assert run.ADDED_KEYS == {
        "stages.build.rationale_ask": False,
        "stages.critic.stem_blocking": False,
        "models.roles.bench": None,
    }
    cfg, path = eval_config(), tmp_path / "config.json"
    older_snapshot(cfg, path)
    stored = read_json(path)
    assert "build" not in stored["stages"] and "critic" not in stored["stages"]
    assert run.changed_keys(stored, cfg.model_dump(mode="json")) == ["stages.build", "stages.critic"]
    assert run.changed_keys(run.with_added_keys(stored), cfg.model_dump(mode="json")) == []
    assert "build" not in stored["stages"]  # with_added_keys returns a copy
    del stored["models"]["roles"]["bench"]  # a folder from before the bench role existed: it ran without one
    assert run.changed_keys(run.with_added_keys(stored), cfg.model_dump(mode="json")) == []

    run.write_snapshot(cfg, path)  # both keys false, as the run behaved: not a change
    stages = read_json(path)["stages"]  # and the rewritten snapshot carries the new keys
    assert stages["build"] == {"rationale_ask": False} and stages["critic"] == {"stem_blocking": False}
    assert read_json(path) == cfg.model_dump(mode="json")


@pytest.mark.parametrize(
    ("overrides", "changed"),
    [
        (["stages.build.rationale_ask=true"], "stages.build.rationale_ask"),
        (["stages.critic.stem_blocking=true"], "stages.critic.stem_blocking"),
        (
            ["stages.build.rationale_ask=true", "stages.critic.stem_blocking=true"],
            "stages.build.rationale_ask, stages.critic.stem_blocking",
        ),
    ],
)
def test_turning_a_new_key_on_is_a_change_to_an_older_run_folder(
    tmp_path: Path, overrides: list[str], changed: str
) -> None:
    path = tmp_path / "config.json"
    before = older_snapshot(eval_config(), path)
    with pytest.raises(PipelineError, match=rf"different config \(changed: {changed}\)"):
        run.write_snapshot(eval_config(*overrides), path)
    assert path.read_text(encoding="utf-8") == before  # a refused resume rewrites nothing


def test_a_key_missing_from_the_snapshot_that_is_not_an_added_key_is_still_a_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, path = eval_config(), tmp_path / "config.json"
    # A whole block, and one key of a block, that ADDED_KEYS does not name.
    before = older_snapshot(cfg, path, without=("build", "critic", "facts"))
    with pytest.raises(PipelineError, match=r"different config \(changed: stages.facts\)"):
        run.write_snapshot(cfg, path)
    assert path.read_text(encoding="utf-8") == before
    snapshot = cfg.model_dump(mode="json")
    del snapshot["stages"]["grading"]["judge_retries"]
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(PipelineError, match=r"different config \(changed: stages.grading.judge_retries\)"):
        run.write_snapshot(cfg, path)

    # The same snapshot that resumes above is refused once a key is no longer listed: nothing but the
    # constant excuses a missing key.
    monkeypatch.setattr(run, "ADDED_KEYS", {"stages.build.rationale_ask": False})
    older_snapshot(cfg, path)
    with pytest.raises(PipelineError, match=r"different config \(changed: stages.critic\)"):
        run.write_snapshot(cfg, path)


def test_only_an_absent_key_is_read_as_its_older_value(tmp_path: Path) -> None:
    """A key the snapshot holds keeps its stored value, a null block is not an absent one, and a
    RESUMABLE change still passes next to the added keys."""
    cfg, path = eval_config(), tmp_path / "config.json"
    snapshot = cfg.model_dump(mode="json")
    snapshot["stages"]["build"]["rationale_ask"] = True
    assert run.with_added_keys(snapshot) == snapshot
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(PipelineError, match=r"different config \(changed: stages.build.rationale_ask\)"):
        run.write_snapshot(cfg, path)

    snapshot["stages"]["build"] = None
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(PipelineError, match=r"different config \(changed: stages.build\)"):
        run.write_snapshot(cfg, path)

    older_snapshot(cfg, path)
    run.write_snapshot(cfg.model_copy(update={"budget_usd": 5.0}), path)
    assert read_json(path)["budget_usd"] == 5.0


def test_solver_calls_go_to_the_ledger_and_the_budget_stops_the_run(
    tmp_path: Path, fake_anthropic: FakeAnthropic
) -> None:
    with pytest.raises(BudgetExceeded):
        run.run_pipeline(eval_config("eval.agents=[generator]", "budget_usd=0.01"), tmp_path)
    assert fake_anthropic.calls == 2  # $0.007 each: the third call finds $0.014 spent of $0.01
    assert not (tmp_path / "eval" / "summary.json").exists()

    # Raising the budget is the one change a resume may make that matters here; the stage then reruns.
    # The first task's trial finished before the stop, and the second was solved but stopped before its
    # grading, so only the third task's solver call is new.
    run.run_pipeline(eval_config("eval.agents=[generator]", "budget_usd=1.0"), tmp_path)
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2 + 1 and {call["role"] for call in calls} == {"solver"}
    assert len({call["tag"] for call in calls}) == 3, "no task was solved twice"
    assert calls[-1]["tag"].endswith("/claude-sonnet-5-5/01")
    rows = read_json(tmp_path / "eval" / "summary.json")["rows"]
    assert {(row["agent"], row["n_valid"], row["mean_s"]) for row in rows} == {("claude-sonnet-5-5", 1, 0.0)}
    assert len(rows) == 3
