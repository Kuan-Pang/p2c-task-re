"""scripts/exp_oracle_job_report.py on a fake jobs folder: rewards, the GRPO group numbers, stops and
answer sources, oracle use, own-paper rows and spend, and the per-trial CSV."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent


def load_report() -> Any:
    spec = importlib.util.spec_from_file_location(
        "exp_oracle_job_report", REPO / "scripts" / "exp_oracle_job_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def oracle_block(**changed: Any) -> dict:
    block = {
        "profile": "m1-eval-ext",
        "index": "p2c_v2_ext_r2",
        "index_id": "ext123",
        "stop": "submitted",
        "forced_by": None,
        "answer_source": "submit_answer",
        "turns": 3,
        "calls": 4,
        "charged": 3,
        "labels": {"close": 1, "related": 2, "distant": 1},
        "relaxed": 1,
        "invalid_answers": 0,
        "nudges": 0,
        "errors": {},
        "own_paper_records": 0,
        "own_paper_outcomes": 0,
        "own_paper_experiments": 0,
        "own_paper_end_states": 0,
        "own_paper_end_states_named": 0,
    }
    return block | changed


def write_trial(
    job: Path, name: str, *, effort: str, oracle: dict | None, reward: float | None, queries: int = 2
) -> None:
    folder = job / name
    (folder / "verifier").mkdir(parents=True)
    (folder / "agent").mkdir()
    agent_name = "p2c-exp-oracle" if oracle is not None else "p2c-single-shot"
    result = {
        "task_name": f"p2c/{name.split('__')[0]}",
        "trial_name": name,
        "config": {
            "agent": {"name": agent_name, "model_name": "vllm/qwen", "kwargs": {"reasoning_effort": effort}}
        },
        "agent_info": {"name": agent_name, "model_info": {"name": "qwen", "provider": "vllm"}},
        "agent_result": {
            "n_input_tokens": 1000,
            "n_output_tokens": 100,
            "cost_usd": 0.01,
            "metadata": {"oracle": oracle} if oracle else {},
        },
        "verifier_result": {"rewards": {"reward": reward, "core": reward}} if reward is not None else None,
        "exception_info": None if reward is not None else {"exception_type": "OracleHarnessError"},
    }
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if reward is not None:
        details = {"core": {"usage": {"cost_usd": 0.02}}}
        (folder / "verifier" / "reward-details.json").write_text(json.dumps(details), encoding="utf-8")
    if oracle is not None:
        lines = [{"seq": i, "tool": "query_experiment", "asked": {}} for i in range(queries)]
        lines.append({"seq": queries, "tool": "open_experiment"})
        text = "".join(json.dumps(line) + "\n" for line in lines)
        (folder / "agent" / "oracle_actions.jsonl").write_text(text, encoding="utf-8")


def report_rows(printed: str) -> list[dict[str, str]]:
    table = [
        [c.strip() for c in line.strip("|").split("|")]
        for line in printed.splitlines()
        if line.startswith("|")
    ]
    head, _, *body = table
    return [dict(zip(head, cells, strict=True)) for cells in body]


def test_the_report_gives_rewards_grpo_numbers_and_oracle_use(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = load_report()
    job = tmp_path / "jobs" / "oracle-k4"
    # low: task a 1, 0 (SD 0.5), task b 1, 1 (dead), task c one trial only (no group), one harness fault.
    write_trial(job, "a__1", effort="low", oracle=oracle_block(), reward=1.0)
    write_trial(job, "a__2", effort="low", oracle=oracle_block(stop="forced_final", forced_by="max_turns",
                answer_source="forced_schema", invalid_answers=2), reward=0.0)  # fmt: skip
    write_trial(job, "b__1", effort="low", oracle=oracle_block(relaxed=0), reward=1.0)
    write_trial(job, "b__2", effort="low", oracle=oracle_block(own_paper_records=2), reward=1.0)
    write_trial(job, "c__1", effort="low", oracle=oracle_block(), reward=0.5)
    write_trial(job, "c__2", effort="low", oracle=oracle_block(stop=None, answer_source=None), reward=None)
    write_trial(job, "a__3", effort="high", oracle=None, reward=0.25)
    out = tmp_path / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    rows = {row["Effort"]: row for row in report_rows(printed)}
    low = rows["low"]
    assert low["Trials"] == "6" and low["No reward"] == "1" and low["Reward"] == "0.700"
    assert (
        low["Groups"] == "2" and low["Mean SD"] == "0.250" and low["SD < 0.05"] == "1" and low["Mixed"] == "1"
    )
    assert low["Stops"] == "4 submitted, 1 forced_final (max_turns 1), 1 none"
    assert low["Answer source"] == "4 submit_answer, 1 forced_schema, 1 none"
    assert low["Calls"] == "4.0" and low["Labels"] == "close 6 / related 12 / distant 6"
    assert low["Relaxed"] == "42%"  # 5 relaxed of 12 queries counted in oracle_actions.jsonl
    assert low["Invalid"] == "2" and low["Own paper"] == "2 in 1 of 6"
    assert low["Solver $"] == "0.06" and low["Judge $"] == "0.10"
    high = rows["high"]
    assert high["Agent"] == "p2c-single-shot" and high["Stops"] == "-" and high["Groups"] == "0"
    assert "Exceptions recorded: 1 OracleHarnessError." in printed
    assert "Index: p2c_v2_ext_r2 (index_id ext123)." in printed
    with out.open(encoding="utf-8") as handle:
        trials = list(csv.DictReader(handle))
    assert len(trials) == 7 and set(trials[0]) == set(report.CSV_FIELDS)
    first = next(row for row in trials if row["trial"] == "a__1")
    assert (
        first["queries"] == "2"
        and first["labels_related"] == "2"
        and first["answer_source"] == "submit_answer"
    )


def test_a_reward_harbor_marks_invalid_is_not_graded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An ApiError trial is still verified (reward 0.0, no answer.json), but result.json says reward_valid
    # false: it is left out of the mean and of the GRPO groups, as a trial without a reward is.
    report = load_report()
    job = tmp_path / "jobs" / "oracle-api-error"
    write_trial(job, "a__1", effort="low", oracle=oracle_block(), reward=1.0)
    write_trial(job, "a__2", effort="low", oracle=oracle_block(), reward=1.0)
    write_trial(job, "a__3", effort="low", oracle=oracle_block(), reward=0.0)
    path = job / "a__3" / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result |= {"reward_valid": False, "exception_info": {"exception_type": "ApiError"}}
    path.write_text(json.dumps(result), encoding="utf-8")
    assert report.trial_row(path)["graded"] is False
    assert report.trial_row(job / "a__1" / "result.json")["graded"] is True
    assert report.main([str(job)]) == 0
    (low,) = report_rows(capsys.readouterr().out)
    assert low["Trials"] == "3" and low["No reward"] == "1" and low["Reward"] == "1.000"
    assert low["Groups"] == "1" and low["Mean SD"] == "0.000" and low["SD < 0.05"] == "1"
    assert low["Mixed"] == "0"
    out = tmp_path / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    with out.open(encoding="utf-8") as handle:
        graded = {row["trial"]: row["graded"] for row in csv.DictReader(handle)}
    assert graded == {"a__1": "True", "a__2": "True", "a__3": "False"}


def test_a_missing_job_folder_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert load_report().main([str(tmp_path / "nope")]) == 1
    assert "not a job folder" in capsys.readouterr().err


def test_the_report_shows_the_audits_blocklist_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # `blocklist_rows` (the audit's own read of the blocklist and the own paper) must be 0, as own paper.
    # A block written before the audit counted it has no such key: that trial is left out of the count.
    report = load_report()
    job = tmp_path / "jobs" / "oracle-audit"
    write_trial(job, "a__1", effort="low", oracle=oracle_block(blocklist_rows=0), reward=1.0)
    write_trial(job, "a__2", effort="low", oracle=oracle_block(blocklist_rows=3), reward=0.0)
    write_trial(job, "a__3", effort="low", oracle=oracle_block(), reward=0.0)
    write_trial(job, "a__4", effort="high", oracle=None, reward=0.25)
    out = tmp_path / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    rows = {row["Effort"]: row for row in report_rows(capsys.readouterr().out)}
    assert rows["low"]["Blocklist"] == "3 in 1 of 2" and rows["high"]["Blocklist"] == "-"
    with out.open(encoding="utf-8") as handle:
        trials = {row["trial"]: row for row in csv.DictReader(handle)}
    assert [trials[name]["blocklist_rows"] for name in ("a__1", "a__2", "a__3")] == ["0", "3", ""]
