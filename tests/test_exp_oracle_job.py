"""harbor_job's `--agent exp-oracle --oracle-profile`: the job config that runs a roster through OracleAgent.

Run with `uv run pytest tests/test_exp_oracle_job.py -q`.

The single-shot and atlas paths are pinned by tests/test_atlas_agent.py and tests/test_llm_vllm.py, which
this addition leaves as they were; the tests here check the new path and that the paths do not mix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("harbor")

import yaml  # noqa: E402
from atlas_fixtures import mini_index, mini_store  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.models.job.config import JobConfig  # noqa: E402

from p2c_task_re import harbor_job, llm  # noqa: E402
from p2c_task_re.atlas.config import AtlasProfile  # noqa: E402
from p2c_task_re.exp_oracle import agent as agent_module  # noqa: E402
from p2c_task_re.exp_oracle.agent import OracleAgent  # noqa: E402
from p2c_task_re.exp_oracle.config import OracleProfile  # noqa: E402
from p2c_task_re.harbor_env import SAFE_AGENTS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ORACLE_AGENT = "p2c_task_re.exp_oracle.agent:OracleAgent"
ROSTER = str(REPO / "configs" / "models" / "bench.yaml")


def bench_specs() -> list[llm.RoleSpec]:
    return harbor_job.unique(harbor_job.roster(REPO / "configs" / "models" / "bench.yaml"))


def oracle_profile(**fields: Any) -> OracleProfile:
    return OracleProfile.model_validate({"name": "oracle-poc", "index": str(mini_index())} | fields)


def oracle_job(tmp_path: Path, **kwargs: Any) -> dict:
    data = tmp_path / "m1_bench_defs_oracle"
    data.mkdir(exist_ok=True)
    kwargs.setdefault("oracle", oracle_profile())
    kwargs.setdefault("n_concurrent", 1)
    return harbor_job.job_config(data, bench_specs()[:2], job_name="oracle-poc", **kwargs)


def test_a_job_config_for_the_oracle_agent_carries_the_resolved_profile(tmp_path: Path) -> None:
    config = oracle_job(tmp_path, controls=["nop"])
    *models, nop = config["agents"]
    assert nop == {"name": "nop"} and len(models) == 2
    for entry, spec in zip(models, bench_specs(), strict=False):
        assert (entry["name"], entry["import_path"]) == ("p2c-exp-oracle", ORACLE_AGENT)
        assert entry["model_name"] == harbor_job.harbor_name(spec)
        assert set(entry["kwargs"]) == {"reasoning_effort", "oracle"}
        oracle = entry["kwargs"]["oracle"]
        assert oracle["index"] == str(mini_index().resolve()) and oracle["index_id"] == mini_store().index_id
        assert oracle["name"] == "oracle-poc" and oracle["budgets"]["max_calls"] == 6
        assert entry["override_timeout_sec"] == oracle["budgets"]["deadline_sec"] + 300 == 5700
        OracleAgent.preflight(entry["kwargs"])
    assert config["override_error_policy"] == {
        "ApiError": {"should_grade": False},
        "RewardFileNotFoundError": {"should_retry": True},
        "OracleHarnessError": dict(harbor_job.NOT_A_SCORE),
        "OracleTimeLimit": dict(harbor_job.NOT_A_SCORE),
    }
    parsed = JobConfig.model_validate(yaml.safe_load(yaml.safe_dump(config, sort_keys=False)))
    assert parsed.agents[0].override_timeout_sec == 5700
    assert not parsed.retry.is_retryable("OracleHarnessError") and not parsed.retry.is_retryable(
        "OracleTimeLimit"
    )
    assert parsed.override_error_policy["OracleTimeLimit"].should_grade is False
    built = AgentFactory.create_agent_from_config(parsed.agents[0], logs_dir=tmp_path)
    assert isinstance(built, OracleAgent) and built.profile.index_id == mini_store().index_id
    low = oracle_job(tmp_path, effort="low", max_tokens=32000)
    assert [e["kwargs"]["reasoning_effort"] for e in low["agents"]] == ["low", "low"]
    assert [e["kwargs"]["max_tokens"] for e in low["agents"]] == [32000, 32000]


def test_an_oracle_job_refuses_more_trials_than_its_pool_and_a_mix_with_an_atlas_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert harbor_job.ORACLE_EPISODE_THREADS == agent_module.EPISODE_POOL._max_workers == 288
    assert harbor_job.max_oracle_trials() == 256
    monkeypatch.setattr(harbor_job, "ORACLE_EPISODE_THREADS", 36)
    assert oracle_job(tmp_path, n_concurrent=4)["n_concurrent_trials"] == 4
    with pytest.raises(ValueError, match=r"-n 5 is more oracle trials .* pool has 36, .*use -n 4 or less"):
        oracle_job(tmp_path, n_concurrent=5)
    atlas = AtlasProfile.model_validate({"name": "poc", "index": str(mini_index())})
    with pytest.raises(ValueError, match="do not go in one job"):
        oracle_job(tmp_path, atlas=atlas)
    with pytest.raises(ValueError, match="no index at"):
        oracle_job(tmp_path, oracle=oracle_profile(index=str(tmp_path / "no-such-index")))
    with pytest.raises(ValueError, match="pins index_id"):
        oracle_job(tmp_path, oracle=oracle_profile(index_id="f" * 16))


def test_without_an_oracle_profile_the_other_jobs_are_written_as_before(tmp_path: Path) -> None:
    plain = oracle_job(tmp_path, oracle=None)
    assert {entry["name"] for entry in plain["agents"]} == {"p2c-single-shot"}
    assert "OracleHarnessError" not in plain["override_error_policy"]
    atlas = oracle_job(
        tmp_path, oracle=None, atlas=AtlasProfile.model_validate({"name": "a", "index": str(mini_index())})
    )
    assert {entry["name"] for entry in atlas["agents"]} == {"p2c-atlas"}
    assert set(atlas["override_error_policy"]) == {
        "ApiError",
        "RewardFileNotFoundError",
        "AtlasHarnessError",
        "AtlasTimeLimit",
    }
    assert harbor_job.AGENTS[:2] == ("single-shot", "atlas") and harbor_job.AGENTS[2] == "exp-oracle"


def test_the_command_writes_an_oracle_job_file_and_refuses_what_cannot_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "m1_bench_defs_oracle"
    data.mkdir()
    profile = tmp_path / "oracle.yaml"
    profile.write_text(
        f"name: oracle-file\nindex: {mini_index()}\n"
        "budgets: {deadline_sec: 900, final_answer_reserve_sec: 300}\n"
    )
    atlas_profile = tmp_path / "atlas.yaml"
    atlas_profile.write_text(f"name: atlas-file\nindex: {mini_index()}\n")
    out = tmp_path / "job.yaml"
    head = [
        str(out),
        "--dataset",
        str(data),
        "--job-name",
        "oracle-one",
        "--roster",
        ROSTER,
        "--models",
        "gpt-6-luna",
    ]
    assert harbor_job.main([*head, "--agent", "exp-oracle", "--oracle-profile", str(profile), "-n", "4"]) == 0
    written = JobConfig.model_validate(yaml.safe_load(out.read_text()))
    (solver,) = written.agents
    assert (solver.name, solver.import_path, solver.model_name) == (
        "p2c-exp-oracle",
        ORACLE_AGENT,
        "openai/gpt-6-luna",
    )
    assert solver.kwargs["oracle"]["name"] == "oracle-file" and solver.override_timeout_sec == 1200
    assert written.n_concurrent_trials == 4
    capsys.readouterr()

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(f"name: o\nindex: {mini_index()}\nbudgets: {{max_actions: 3}}\n")
    for bad, said in (
        (["--agent", "exp-oracle"], "go together"),
        (["--oracle-profile", str(profile)], "go together"),
        (
            ["--agent", "atlas", "--atlas-profile", str(atlas_profile), "--oracle-profile", str(profile)],
            "go together",
        ),
        (
            [
                "--agent",
                "exp-oracle",
                "--oracle-profile",
                str(profile),
                "--atlas-profile",
                str(atlas_profile),
            ],
            "go together",
        ),
        (["--agent", "exp-oracle", "--oracle-profile", str(unknown_key)], "budgets.max_actions"),
        (["--agent", "exp-oracle", "--oracle-profile", str(tmp_path / "missing.yaml")], "cannot read"),
    ):
        out.unlink(missing_ok=True)
        assert harbor_job.main([*head, *bad]) == 1
        assert said in capsys.readouterr().err and not out.exists()


def test_the_local_environment_admits_the_oracle_agent() -> None:
    assert ORACLE_AGENT in SAFE_AGENTS
