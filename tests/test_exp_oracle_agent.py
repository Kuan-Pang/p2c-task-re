"""OracleAgent (exp_oracle/agent.py) as Harbor sees it: files, context, task reading and error mapping.

Run with `uv run pytest tests/test_exp_oracle_agent.py -q`.

Whole trials run offline: the profile points at the synthetic mini index, the task is a folder made in
tmp_path, the model is a scripted stand-in for `llm.complete`, and the toolbox is the stand-in of
tests/test_exp_oracle_episode.py (put in place of `agent.open_toolbox`), so nothing here needs the real
oracle tools. The Harbor CLI is not started.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("harbor")

from atlas_fixtures import PAPER_SUFFIX, mini_index, mini_store  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.agents.installed.base import ApiError  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.trajectories import Trajectory  # noqa: E402
from harbor.models.trial.config import AgentConfig  # noqa: E402
from harbor.utils.trajectory_validator import validate_trajectory  # noqa: E402
from test_exp_oracle_episode import (  # noqa: E402
    ENVELOPE,
    GUIDE,
    SCHEMA,
    FakeToolbox,
    fenced,
    query,
    reply,
    submit,
)

from p2c_task_re import llm  # noqa: E402
from p2c_task_re.atlas import SCHEMA_VERSION  # noqa: E402
from p2c_task_re.atlas.config import ProfileError  # noqa: E402
from p2c_task_re.atlas.view import TaskRef  # noqa: E402
from p2c_task_re.exp_oracle import agent as agent_module  # noqa: E402
from p2c_task_re.exp_oracle.agent import (  # noqa: E402
    AGENT_NAME,
    RUN_MARGIN_SEC,
    OracleAgent,
    oracle_task,
)
from p2c_task_re.exp_oracle.config import OracleProfile, resolve_profile  # noqa: E402
from p2c_task_re.exp_oracle.episode import FINAL_NOTES, NUDGE  # noqa: E402
from p2c_task_re.exp_oracle.errors import OracleHarnessError, OracleTimeLimit  # noqa: E402
from p2c_task_re.harbor_agent import ANSWER_PATH  # noqa: E402
from p2c_task_re.harbor_atlas_agent import NOT_SENT  # noqa: E402
from p2c_task_re.llm import Completion  # noqa: E402

INSTRUCTION = "## Question\n\nWhat does JQ1 do to BRD2 in AsPC-1 cells?\n\n## Answer format\n\nOne JSON.\n"
OWN_PAPER = PAPER_SUFFIX[1]
TASK_NAME = "2025.03.14.000001-f1-fwd-01"
FILES = ["answer.json", "oracle_actions.jsonl", "trajectory.json"]  # calls.jsonl comes from the real client


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def profile_dict(**budgets: Any) -> dict:
    profile = OracleProfile.model_validate(
        {
            "name": "oracle-test",
            "index": str(mini_index()),
            "leakage": {"rules": ["source_paper"]},
            "budgets": budgets,
        }
    )
    return resolve_profile(profile).model_dump(mode="json")


def make_task(
    tmp_path: Path,
    *,
    name: str = TASK_NAME,
    paper_id: str | None = OWN_PAPER,
    schema: str | None = "json",
) -> Path:
    """A task folder as Harbor lays one out; the answer schema as a JSON string, a TOML table or none."""
    task = tmp_path / "dataset" / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests" / "gold.json").write_text('{"answer": "GOLD-SENTINEL"}', encoding="utf-8")
    lines = ["[metadata]", 'family = "F1"']
    if paper_id:
        lines.append(f'paper_id = "{paper_id}"')
    if schema == "json":
        lines.append(f"answer_schema = {json.dumps(json.dumps(SCHEMA))}")
    text = f'[task]\nname = "p2c/{name}"\n\n' + "\n".join(lines) + "\n"
    if schema == "table":
        text += _toml_table("metadata.answer_schema", SCHEMA)
    (task / "task.toml").write_text(text, encoding="utf-8")
    return task


def _toml_table(name: str, value: dict) -> str:
    """`value` as TOML tables (enough for SCHEMA: strings, lists of strings, booleans, nested tables)."""
    scalars, tables = [], []
    for key, item in value.items():
        if isinstance(item, dict):
            tables.append(_toml_table(f"{name}.{json.dumps(key)}", item))
        else:
            scalars.append(f"{json.dumps(key)} = {json.dumps(item)}")
    return f"\n[{name}]\n" + "\n".join(scalars) + "\n" + "".join(tables)


class FakeEnvironment:
    def __init__(self, task_dir: Path) -> None:
        self.environment_dir = task_dir / "environment"
        self.environment_name = task_dir.name
        self.uploads: dict[str, str] = {}

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")


class FakeModel:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies: list[Any] = []

    def complete(self, spec: llm.RoleSpec, messages: str | list[dict], **kwargs: Any) -> Completion:
        self.requests.append({"spec": spec, "messages": copy.deepcopy(messages), **kwargs})
        answer = self.replies.pop(0)
        if callable(answer):
            answer = answer(self.requests[-1])
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake.complete)
    return fake


@pytest.fixture
def toolboxes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[FakeToolbox, TaskRef, dict | None]]:
    """Every toolbox the agent opened, with the task and the schema it was opened for."""
    opened: list[tuple[FakeToolbox, TaskRef, dict | None]] = []

    def open_toolbox(profile: OracleProfile, task: TaskRef, answer_schema: dict | None) -> FakeToolbox:
        toolbox = FakeToolbox(answer_schema, max_calls=profile.budgets.max_calls, task=task)
        opened.append((toolbox, task, answer_schema))
        return toolbox

    monkeypatch.setattr(agent_module, "open_toolbox", open_toolbox)
    return opened


def agent(tmp_path: Path, oracle: dict | None = None, **kwargs: Any) -> OracleAgent:
    logs = tmp_path / "agent"
    logs.mkdir(exist_ok=True)
    return OracleAgent(
        logs_dir=logs, model_name="claude-sonnet-5-5", oracle=oracle or profile_dict(), **kwargs
    )


def trial(tmp_path: Path, oracle: dict | None = None, *, task: Path | None = None) -> SimpleNamespace:
    environment, context = FakeEnvironment(task or make_task(tmp_path)), AgentContext()
    built = agent(tmp_path, oracle)
    run(built.run(INSTRUCTION, environment, context))
    logs = tmp_path / "agent"
    return SimpleNamespace(
        agent=built,
        environment=environment,
        context=context,
        logs=logs,
        trajectory=Trajectory.model_validate_json((logs / "trajectory.json").read_text(encoding="utf-8")),
        actions=[json.loads(line) for line in (logs / "oracle_actions.jsonl").read_text().splitlines()],
    )


def three_turns(model: FakeModel) -> None:
    """A query, a reply with no call (nudged), then a submit."""
    model.replies += [reply("Asking.", (query("c1"),)), reply("Hmm."), reply("", (submit("c2"),))]


# ---------------------------------------------------------------------------------- a whole trial


def test_a_trial_writes_its_files_and_uploads_the_envelope(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    three_turns(model)
    done = trial(tmp_path)
    assert sorted(path.name for path in done.logs.iterdir()) == FILES
    assert json.loads(done.environment.uploads[ANSWER_PATH]) == ENVELOPE
    assert list(done.environment.uploads) == [ANSWER_PATH]
    assert (done.logs / "answer.json").read_text(encoding="utf-8") == json.dumps(ENVELOPE)
    first = model.requests[0]
    assert first["messages"] == [{"role": "user", "content": INSTRUCTION}] and first["system"] == GUIDE
    # The toolbox was opened for the task's short name and paper, with the schema from task.toml.
    [(toolbox, task, schema)] = toolboxes
    assert task == TaskRef(TASK_NAME, OWN_PAPER) and schema == SCHEMA
    assert [(a["turn"], a["call_id"], a["action"]) for a in done.actions] == [
        (1, "c1", "query_experiment"),
        (3, "c2", "submit_answer"),
    ]
    assert "GOLD-SENTINEL" not in "".join(path.read_text() for path in done.logs.iterdir())


def test_the_context_carries_the_totals_and_the_oracle_block(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    three_turns(model)
    context = trial(tmp_path).context
    assert (context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens) == (3000, 300, 0)
    assert context.cost_usd == pytest.approx(0.009)
    assert context.model_usage["claude-sonnet-5-5"].n_input_tokens == 3000
    metadata = context.metadata
    assert (metadata["stop_reason"], metadata["model"], metadata["refusal"]) == (
        "tool_use",
        "claude-sonnet-5-5",
        False,
    )
    assert (metadata["input_tokens"], metadata["output_tokens"], metadata["latency_s"]) == (3000, 300, 1.5)
    assert "atlas" not in metadata
    oracle = metadata["oracle"]
    assert oracle == {
        "profile": "oracle-test",
        "index": mini_index().name,
        "index_id": mini_store().index_id,
        "schema_version": SCHEMA_VERSION,
        "task_id": TASK_NAME,
        "paper_id": OWN_PAPER,
        "own_papers": 1,
        "leakage_rules": ["source_paper"],
        "hidden_papers": 1,
        "hidden_records": 12,
        "hidden_end_state_experiments": 0,
        "notes": [],
        "answer_schema": True,
        "first_call_wait_s": oracle["first_call_wait_s"],
        "stop": "submitted",
        "forced_by": None,
        "answer_source": "submit_answer",
        "turns": 3,
        "timed_out_turns": 0,
        "turned_away_turns": 0,
        "lost_call_turns": 0,
        "calls": 2,
        "charged": 1,
        "queries": 1,
        "opens": 0,
        "labels": {"related": 1},
        "relaxed": 0,
        "invalid_answers": 0,
        "nudges": 1,
        "errors": {},
        "calls_not_run": 0,
        "own_paper_records": 0,
        "own_paper_experiments": 0,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
    }
    assert 0 <= oracle["first_call_wait_s"] < 60
    assert str(mini_index().parent) not in json.dumps(metadata)


def test_the_trajectory_is_valid_atif_with_the_oracle_block(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    three_turns(model)
    done = trial(tmp_path)
    assert validate_trajectory(done.logs / "trajectory.json")
    trajectory = done.trajectory
    assert [s.source for s in trajectory.steps] == ["system", "user", "agent", "agent", "user", "agent"]
    system, user, first, second, nudge, last = trajectory.steps
    assert system.message.startswith(GUIDE)
    [line] = system.message.removeprefix(GUIDE).strip().splitlines()
    assert line.startswith(f"{NOT_SENT} oracle profile oracle-test") and "max_calls=6" in line
    assert f"index_id={mini_store().index_id}" in line
    assert user.message == INSTRUCTION and nudge.message == NUDGE
    assert json.loads(first.observation.results[0].content)["budget"] == {"calls_left": 5, "replies_left": 9}
    assert [c.function_name for c in last.tool_calls] == ["submit_answer"]
    assert (trajectory.agent.name, trajectory.agent.model_name) == (AGENT_NAME, "claude-sonnet-5-5")
    assert [t["function"]["name"] for t in trajectory.agent.tool_definitions] == [
        "query_experiment",
        "open_experiment",
        "submit_answer",
    ]
    assert trajectory.final_metrics.extra == {"oracle": done.context.metadata["oracle"]}
    assert not (done.logs / "trajectory.tmp").exists()


def test_a_forced_final_is_uploaded_with_its_note_shown(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    model.replies += [reply("", (query("c1"),)), reply(json.dumps(ENVELOPE), parsed=ENVELOPE)]
    done = trial(tmp_path, profile_dict(max_turns=2))
    assert json.loads(done.environment.uploads[ANSWER_PATH]) == ENVELOPE
    note = done.trajectory.steps[-2]
    assert (note.source, note.message, note.extra["forced_by"]) == (
        "user",
        FINAL_NOTES["max_turns"],
        "max_turns",
    )
    oracle = done.context.metadata["oracle"]
    assert (oracle["stop"], oracle["forced_by"], oracle["answer_source"]) == (
        "forced_final",
        "max_turns",
        "forced_schema",
    )
    assert model.requests[-1]["schema"]["properties"]["answer"] == SCHEMA


def test_an_answer_with_no_envelope_is_uploaded_as_the_raw_text(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    model.replies += [reply("no idea"), reply("still no idea")]
    done = trial(tmp_path, profile_dict(max_turns=1))
    assert done.environment.uploads == {ANSWER_PATH: "still no idea"}
    assert done.context.metadata["oracle"]["answer_source"] == "raw"


# ---------------------------------------------------------------------------------- the task


def test_the_task_schema_is_read_as_a_json_string_a_table_or_not_at_all(tmp_path: Path) -> None:
    for kind, expected in (("json", SCHEMA), ("table", SCHEMA), (None, None)):
        task = make_task(tmp_path / str(kind), schema=kind)
        found, schema = oracle_task(FakeEnvironment(task))
        assert found == TaskRef(TASK_NAME, OWN_PAPER) and schema == expected
    bare = make_task(tmp_path / "bare", paper_id=None, schema=None)
    assert oracle_task(FakeEnvironment(bare)) == (TaskRef(TASK_NAME, None), None)
    (bare / "task.toml").unlink()
    assert oracle_task(FakeEnvironment(bare)) == (TaskRef(TASK_NAME, None), None)


def test_a_schema_that_is_not_a_json_object_is_a_harness_error(tmp_path: Path) -> None:
    task = make_task(tmp_path, schema=None)
    path = task / "task.toml"
    base = path.read_text(encoding="utf-8")
    for line, said in (
        ('answer_schema = "{not json"', "not JSON"),
        ('answer_schema = "[1, 2]"', "not a JSON object"),
    ):
        path.write_text(base + line + "\n", encoding="utf-8")
        with pytest.raises(OracleHarnessError, match=said):
            oracle_task(FakeEnvironment(task))
    path.write_text("[metadata\n", encoding="utf-8")
    with pytest.raises(OracleHarnessError, match="cannot read"):
        oracle_task(FakeEnvironment(task))


def test_a_task_without_a_schema_takes_any_answer_object(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    model.replies += [reply(fenced({"answer": {"free": "form"}, "rationale": "r"}))]
    done = trial(tmp_path, task=make_task(tmp_path, schema=None))
    assert json.loads(done.environment.uploads[ANSWER_PATH]) == {"answer": {"free": "form"}, "rationale": "r"}
    assert toolboxes[0][2] is None and done.context.metadata["oracle"]["answer_schema"] is False


# ------------------------------------------------------------------------------ the error mapping


def test_a_failed_model_call_is_an_api_error(tmp_path: Path, model: FakeModel, toolboxes: list) -> None:
    model.replies += [llm.LLMError("500 from the provider")]
    with pytest.raises(ApiError, match="500 from the provider"):
        trial(tmp_path / "failed")
    model.replies += [llm.RetryAfterTooLong("quota", retry_after_s=86_400.0, left_s=10.0)]
    with pytest.raises(ApiError, match="quota"):
        trial(tmp_path / "turned-away")


def test_the_last_call_out_of_time_is_a_time_limit(tmp_path: Path, model: FakeModel, toolboxes: list) -> None:
    model.replies += [llm.LLMTimeout("no reply in time")]
    with pytest.raises(OracleTimeLimit, match="no reply in time"):
        trial(tmp_path, profile_dict(max_turns=1))


def test_an_audit_fault_or_a_broken_toolbox_is_a_harness_error(
    tmp_path: Path, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def faulty(profile: OracleProfile, task: TaskRef, schema: dict | None) -> FakeToolbox:
        return FakeToolbox(schema, task=task, fault_on="query_experiment")

    monkeypatch.setattr(agent_module, "open_toolbox", faulty)
    model.replies += [reply("", (query("c1"),))]
    with pytest.raises(OracleHarnessError, match="own paper"):
        trial(tmp_path / "audit")

    def broken(profile: OracleProfile, task: TaskRef, schema: dict | None) -> FakeToolbox:
        raise KeyError("no such table")

    monkeypatch.setattr(agent_module, "open_toolbox", broken)
    with pytest.raises(OracleHarnessError, match="KeyError"):
        trial(tmp_path / "broken")


def test_an_upload_the_environment_refuses_is_a_harness_error(
    tmp_path: Path, model: FakeModel, toolboxes: list
) -> None:
    class Refusing(FakeEnvironment):
        async def upload_file(self, source_path: Path | str, target_path: str) -> None:
            raise OSError("disk full")

    model.replies += [reply("", (submit("c1"),))]
    with pytest.raises(OracleHarnessError, match="could not be uploaded"):
        run(agent(tmp_path).run(INSTRUCTION, Refusing(make_task(tmp_path)), AgentContext()))
    assert json.loads((tmp_path / "agent" / "answer.json").read_text()) == ENVELOPE


def test_a_trial_that_outruns_its_time_is_given_up_as_a_time_limit(
    tmp_path: Path, model: FakeModel, toolboxes: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    asked = threading.Event()

    def stuck(request: dict[str, Any]) -> Completion:
        asked.set()
        release.wait(10)
        return reply("", (submit("c1"),))

    model.replies += [stuck]
    # The trial gives up at deadline_sec + RUN_MARGIN_SEC after it started: here 0.5 s.
    monkeypatch.setattr(agent_module, "RUN_MARGIN_SEC", 0.5 - 60)
    environment = FakeEnvironment(make_task(tmp_path))
    try:
        with pytest.raises(OracleTimeLimit, match="no answer 0.5 s after the trial started"):
            run(
                agent(tmp_path, profile_dict(deadline_sec=60, final_answer_reserve_sec=0)).run(
                    INSTRUCTION, environment, AgentContext()
                )
            )
    finally:
        release.set()
    assert asked.is_set() and environment.uploads == {}
    assert RUN_MARGIN_SEC == 285.0  # inside harbor_job's 300 s margin


# --------------------------------------------------------------------------- options and Harbor


def test_preflight_refuses_unknown_options_and_a_missing_index(tmp_path: Path) -> None:
    OracleAgent.preflight({"oracle": profile_dict()})
    with pytest.raises(Exception, match="max_steps"):
        OracleAgent.preflight({"oracle": profile_dict(), "max_steps": 3})
    gone = profile_dict() | {"index": str(tmp_path / "no-such-index")}
    with pytest.raises(ProfileError, match="no index at"):
        OracleAgent.preflight({"oracle": gone})


def test_harbor_builds_the_agent_from_its_import_path(tmp_path: Path) -> None:
    config = AgentConfig(
        name=AGENT_NAME,
        import_path="p2c_task_re.exp_oracle.agent:OracleAgent",
        model_name="anthropic/claude-sonnet-5-5",
        kwargs={"reasoning_effort": "low", "oracle": profile_dict()},
    )
    built = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
    assert isinstance(built, OracleAgent) and built.name() == "p2c-exp-oracle"
    assert built.profile.name == "oracle-test" and built.spec.effort == "low"
