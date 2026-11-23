"""AtlasAgent as Harbor sees it, the job config that names it, and the job report (build contract §6.2).

Run with `uv run pytest tests/test_atlas_agent.py -q`.

The agent runs whole trials offline: the atlas is the synthetic mini index, the task is a folder made in
tmp_path, and the model is a scripted stand-in for `llm.complete` (one test goes one layer down and fakes
the Anthropic SDK client instead, so the real `llm.complete` and its tool-calling path run). The Harbor CLI
is not started.
"""

from __future__ import annotations

import asyncio
import copy
import csv
import errno
import importlib.util
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("harbor")

import anthropic  # noqa: E402
import httpx2  # noqa: E402  (the HTTP library both SDKs are built on here)
import openai  # noqa: E402
import yaml  # noqa: E402
from anthropic.types import Message  # noqa: E402
from atlas_fixtures import CHAINS, PAPER_SUFFIX, mini_index, mini_store  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.agents.installed.base import ApiError  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.job.config import JobConfig  # noqa: E402
from harbor.models.task.config import TaskConfig  # noqa: E402
from harbor.models.trajectories import Trajectory  # noqa: E402
from harbor.models.trial.config import AgentConfig  # noqa: E402
from harbor.models.trial.error_policy import policy_for  # noqa: E402
from harbor.models.trial.paths import TrialPaths  # noqa: E402
from harbor.utils.trajectory_validator import validate_trajectory  # noqa: E402
from openai.types.chat import ChatCompletion  # noqa: E402
from openai.types.responses import Response  # noqa: E402

from p2c_task_re import harbor_atlas_agent, harbor_job, llm  # noqa: E402
from p2c_task_re.atlas import SCHEMA_VERSION  # noqa: E402
from p2c_task_re.atlas import config as atlas_config  # noqa: E402
from p2c_task_re.atlas.config import AtlasProfile, ProfileError, resolve_profile  # noqa: E402
from p2c_task_re.atlas.episode import (  # noqa: E402
    FINAL_MARGIN_SEC,
    FINAL_NOTES,
    TIMED_OUT,
    TURNED_AWAY,
)
from p2c_task_re.atlas.view import TaskRef  # noqa: E402
from p2c_task_re.harbor_agent import ANSWER_PATH, SingleShotAgent  # noqa: E402
from p2c_task_re.harbor_atlas_agent import (  # noqa: E402
    NOT_SENT,
    RUN_MARGIN_SEC,
    AtlasAgent,
    AtlasHarnessError,
    AtlasOptions,
    AtlasTimeLimit,
    task_ref,
)
from p2c_task_re.harbor_env import SAFE_AGENTS, LocalEnvironment  # noqa: E402
from p2c_task_re.llm import Completion, ToolCall  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ATLAS_AGENT = "p2c_task_re.harbor_atlas_agent:AtlasAgent"
INSTRUCTION = (
    "## Question\n\nWhat does compound ZX-17 do to ALPHA-1 cells?\n\n## Answer format\n\nOne JSON.\n"
)
ANSWER = '{"answer": {"choice": "marker M3 down"}, "rationale": "R1 says so."}'
OWN_PAPER = PAPER_SUFFIX[1]  # the question is written from paper P1 (records R1..R12)
FILES = ["answer.json", "atlas_actions.jsonl", "trajectory.json"]  # plus calls.jsonl under the real client


def run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


# ------------------------------------------------------------------------------------------ helpers


def profile_dict(
    *,
    rules: tuple[str, ...] = (),
    actions: dict[str, Any] | None = None,
    leakage: dict[str, Any] | None = None,
    **budgets: Any,
) -> dict:
    """An atlas profile over the mini index, as the mapping a job config carries."""
    profile = AtlasProfile.model_validate(
        {
            "name": "test-profile",
            "index": str(mini_index()),
            "leakage": {"rules": list(rules)} | (leakage or {}),
            "actions": actions or {},
            "budgets": budgets,
        }
    )
    return resolve_profile(profile).model_dump(mode="json")


def make_task(
    tmp_path: Path, name: str = "2025.03.14.000001-f1-fwd-01", paper_id: str | None = OWN_PAPER
) -> Path:
    """A task folder as Harbor lays one out: task.toml, environment/, and a gold file no agent may read."""
    task = tmp_path / "dataset" / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests" / "gold.json").write_text('{"answer": "GOLD-SENTINEL"}', encoding="utf-8")
    metadata = (
        f'[metadata]\nfamily = "F1"\npaper_id = "{paper_id}"\n' if paper_id else '[metadata]\nfamily = "F1"\n'
    )
    (task / "task.toml").write_text(f'[task]\nname = "p2c/{name}"\n\n{metadata}', encoding="utf-8")
    return task


class FakeEnvironment:
    """What the agent uses of a Harbor environment: where the task is, and upload_file."""

    def __init__(self, task_dir: Path) -> None:
        self.environment_dir = task_dir / "environment"
        self.environment_name = task_dir.name
        self.uploads: dict[str, str] = {}

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")


def call(name: str, arguments: dict[str, Any], call_id: str) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def search(call_id: str, query: str = "ZX-17") -> ToolCall:
    return call("search_evidence", {"query": query, "limit": 3}, call_id)


def reveal(call_id: str, *records: str) -> ToolCall:
    return call("reveal_outcome", {"records": list(records)}, call_id)


def reply(
    text: str = "",
    calls: tuple[ToolCall, ...] = (),
    *,
    refusal: bool = False,
    stop: str | None = None,
    cost: float | None = 0.004,
    cache: tuple[int | None, int | None] = (None, None),
) -> Completion:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in calls]
    return Completion(
        text=text,
        parsed=None,
        refusal=refusal,
        refusal_category="bio" if refusal else None,
        model="claude-sonnet-5-5",
        fallback_used=False,
        stop_reason=stop or ("refusal" if refusal else "tool_use" if calls else "end_turn"),
        input_tokens=1200,
        output_tokens=300,
        cost_usd=cost,
        latency_s=1.5,
        tool_calls=list(calls),
        assistant_turn=[{"role": "assistant", "content": blocks}] if blocks else [],
        cache_read_input_tokens=cache[0],
        cache_creation_input_tokens=cache[1],
    )


class FakeModel:
    """Stands in for llm.complete: records each request and answers with the next scripted reply (a
    Completion, an exception, or a function of the request giving one)."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.replies: list[Any] = []

    def complete(self, spec: llm.RoleSpec, messages: str | list[dict], **kwargs: Any) -> Completion:
        request = {"spec": spec, "messages": copy.deepcopy(messages), **kwargs}
        self.requests.append(request)
        answer = self.replies.pop(0)
        if callable(answer):
            answer = answer(request)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(llm, "complete", fake.complete)
    return fake


def agent(tmp_path: Path, atlas: dict | None = None, **kwargs: Any) -> AtlasAgent:
    logs = tmp_path / "agent"
    logs.mkdir(exist_ok=True)
    return AtlasAgent(logs_dir=logs, model_name="claude-sonnet-5-5", atlas=atlas or profile_dict(), **kwargs)


def trial(
    tmp_path: Path, model: FakeModel, atlas: dict | None = None, *, task: Path | None = None
) -> SimpleNamespace:
    """Run one trial with whatever `model.replies` holds; everything a test wants to look at."""
    environment, context = FakeEnvironment(task or make_task(tmp_path)), AgentContext()
    built = agent(tmp_path, atlas)
    run(built.run(INSTRUCTION, environment, context))
    logs = tmp_path / "agent"
    return SimpleNamespace(
        agent=built,
        environment=environment,
        context=context,
        logs=logs,
        trajectory=Trajectory.model_validate_json((logs / "trajectory.json").read_text(encoding="utf-8")),
        actions=[json.loads(line) for line in (logs / "atlas_actions.jsonl").read_text().splitlines()],
    )


def three_turns(model: FakeModel) -> None:
    """A search, a reveal of one of the question's own records, then the answer."""
    model.replies += [reply("Searching.", (search("c1"),)), reply("", (reveal("c2", "R1"),)), reply(ANSWER)]


# ---------------------------------------------------------------------------------- a whole trial


def test_a_trial_leaves_its_files_and_uploads_only_the_answer_as_written(
    tmp_path: Path, model: FakeModel
) -> None:
    three_turns(model)
    done = trial(tmp_path, model)
    assert sorted(path.name for path in done.logs.iterdir()) == FILES
    assert done.environment.uploads == {ANSWER_PATH: ANSWER}
    assert (done.logs / "answer.json").read_text(encoding="utf-8") == ANSWER
    # The model was sent the tool guide as the system message and the instruction as given.
    first = model.requests[0]
    assert first["messages"] == [{"role": "user", "content": INSTRUCTION}]
    assert first["system"].startswith("You can query the p2c atlas") and first["role"] == "solver"
    assert [tool.name for tool in first["tools"]][:2] == ["resolve_entity", "search_evidence"]
    assert first["spec"].model == "claude-sonnet-5-5" and len(model.requests) == 3
    # One line per action the Toolbox ran, with the turn it belongs to and the atlas row ids.
    assert [(a["turn"], a["call_id"], a["seq"], a["action"]) for a in done.actions] == [
        (1, "c1", 1, "search_evidence"),
        (2, "c2", 2, "reveal_outcome"),
    ]
    assert done.actions[1]["returned"]["records"] == {"R1": mini_store().record(1).row_id}
    assert done.actions[1]["charged"] == {"actions": 1, "reveals": 1}
    assert "GOLD-SENTINEL" not in "".join(path.read_text() for path in done.logs.iterdir())


def test_the_context_sums_the_turns_and_keeps_the_keys_the_reports_read(
    tmp_path: Path, model: FakeModel
) -> None:
    three_turns(model)
    context = trial(tmp_path, model).context
    assert (context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens) == (3600, 900, 0)
    assert context.cost_usd == pytest.approx(0.012)
    usage = context.model_usage["claude-sonnet-5-5"]
    assert (usage.n_input_tokens, usage.n_output_tokens) == (3600, 900) and usage.cost_usd == pytest.approx(
        0.012
    )
    metadata = context.metadata
    assert (metadata["refusal"], metadata["stop_reason"], metadata["model"]) == (
        False,
        "end_turn",
        "claude-sonnet-5-5",
    )
    assert (metadata["input_tokens"], metadata["output_tokens"], metadata["latency_s"]) == (3600, 900, 4.5)
    assert metadata["cost_usd"] == pytest.approx(0.012) and "text" not in metadata
    assert "tool_calls" not in metadata and "assistant_turn" not in metadata
    atlas = metadata["atlas"]
    assert atlas == {
        "profile": "test-profile",
        # Which index: its folder's name, never the path, and the version of its tables. Two builds from
        # the same source files share the id.
        "index": mini_index().name,
        "index_id": mini_store().index_id,
        "schema_version": SCHEMA_VERSION,
        "task_id": "2025.03.14.000001-f1-fwd-01",
        "paper_id": OWN_PAPER,
        "own_papers": 1,
        "leakage_rules": [],
        "hidden_records": 0,
        "hidden_end_state_experiments": 0,
        "notes": [],
        "first_call_wait_s": atlas["first_call_wait_s"],
        "stop": "answered",
        "forced_by": None,
        "turns": 3,
        "timed_out_turns": 0,
        "turned_away_turns": 0,
        "lost_call_turns": 0,
        "calls": 2,
        "actions": 2,
        "reveals": 1,
        "hypotheses": 0,
        "errors": {},
        "calls_not_run": 0,
        "own_paper_records": atlas["own_paper_records"],
        "own_paper_outcomes": 1,
        "own_paper_experiments": atlas["own_paper_experiments"],
        "own_paper_end_states": 0,
        # The search returned a record of experiment E2, which record R2 of the same paper ends in: the
        # card shows that end state's name, though the experiment was not read in full.
        "own_paper_end_states_named": 1,
        "cache_read_input_tokens": None,  # the scripted replies report no cache figure
        "cache_creation_input_tokens": None,
    }
    assert atlas["own_paper_records"] >= 1  # no rule is on, so the question's own paper is found
    assert atlas["own_paper_experiments"] >= 1  # and each record card names its experiment
    assert 0 <= atlas["first_call_wait_s"] < 60
    assert atlas["index"] == "index" and "/" not in atlas["index"]
    assert atlas["schema_version"] == mini_store().meta()["schema_version"] == "3"
    assert str(mini_index().parent) not in json.dumps(metadata)  # result.json must be able to hold it


def test_the_trajectory_is_valid_atif_with_the_calls_and_their_observations(
    tmp_path: Path, model: FakeModel
) -> None:
    three_turns(model)
    done = trial(tmp_path, model)
    path = done.logs / "trajectory.json"
    assert validate_trajectory(path)  # Harbor's own validator, on the file as written
    trajectory = done.trajectory
    assert [step.step_id for step in trajectory.steps] == [1, 2, 3, 4, 5]
    assert [step.source for step in trajectory.steps] == ["system", "user", "agent", "agent", "agent"]
    system, user, first, second, last = trajectory.steps
    # Step 1: the guide the model was sent, then one line about the profile that it was not sent.
    guide = model.requests[0]["system"]
    assert system.message.startswith(guide)
    [profile_line] = system.message.removeprefix(guide).strip().splitlines()
    assert profile_line.startswith(f"{NOT_SENT} atlas profile test-profile")
    for part in (
        f"index_id={mini_store().index_id}",
        "leakage rules=none",
        "max_actions=20",
        "max_reveals=15",
        "max_turns=30",
        "max_total_tokens=1200000",
        "max_usd=5",
        "deadline_sec=2400",
        "final_answer_reserve_sec=900",
    ):
        assert part in profile_line
    assert NOT_SENT not in guide
    assert user.message == INSTRUCTION
    # Each model call is one agent step: its text, its calls, and one observation per call.
    assert (first.message, second.message, last.message) == ("Searching.", "", ANSWER)
    assert [(c.tool_call_id, c.function_name, c.arguments) for c in first.tool_calls] == [
        ("c1", "search_evidence", {"query": "ZX-17", "limit": 3})
    ]
    [found] = first.observation.results
    assert found.source_call_id == "c1" and json.loads(found.content)["budget"]["actions_left"] == 19
    assert found.extra == {"ran": True, "error": None, "seq": 1, "charged": {"actions": 1, "reveals": 0}}
    [shown] = second.observation.results
    assert shown.source_call_id == "c2" and json.loads(shown.content)["outcomes"][0]["record"] == "R1"
    assert last.tool_calls is None and last.observation is None
    for step in (first, second, last):
        assert (step.model_name, step.reasoning_effort, step.llm_call_count) == (
            "claude-sonnet-5-5",
            "high",
            1,
        )
        assert (step.metrics.prompt_tokens, step.metrics.completion_tokens) == (1200, 300)
        assert step.metrics.cost_usd == pytest.approx(0.004)
        assert step.extra["model"] == "claude-sonnet-5-5" and "tool_calls" not in step.extra
        assert (step.extra["kept_in_history"], step.extra["timed_out"]) == (True, False)
        assert step.metrics.cached_tokens is None and step.metrics.extra is None
    assert [step.extra["turn"] for step in (first, second, last)] == [1, 2, 3]
    assert last.extra["stop_reason"] == "end_turn" and last.extra["refusal"] is False
    # The agent header lists the tools in OpenAI's function form; the totals close the file.
    assert (trajectory.agent.name, trajectory.agent.model_name) == ("p2c-atlas", "claude-sonnet-5-5")
    names = [tool["function"]["name"] for tool in trajectory.agent.tool_definitions]
    assert names == [tool.name for tool in model.requests[0]["tools"]] and len(names) == 8
    assert all(tool["type"] == "function" for tool in trajectory.agent.tool_definitions)
    final = trajectory.final_metrics
    assert (final.total_prompt_tokens, final.total_completion_tokens, final.total_steps) == (3600, 900, 5)
    assert final.total_cost_usd == pytest.approx(0.012) and final.total_cached_tokens is None
    assert final.extra["atlas"] == done.context.metadata["atlas"]
    assert not (done.logs / "trajectory.tmp").exists()


def test_the_files_and_the_context_are_current_after_every_turn(tmp_path: Path, model: FakeModel) -> None:
    logs = tmp_path / "agent"
    context = AgentContext()
    seen: list[dict[str, Any]] = []

    def looking(answer: Completion) -> Any:
        def respond(request: dict[str, Any]) -> Completion:
            trajectory = Trajectory.model_validate_json(
                (logs / "trajectory.json").read_text(encoding="utf-8")
            )
            seen.append(
                {
                    "steps": [step.source for step in trajectory.steps],
                    "actions": len((logs / "atlas_actions.jsonl").read_text().splitlines()),
                    "tokens": context.n_input_tokens,
                    "turns": context.metadata["atlas"]["turns"],
                    "stop": context.metadata["atlas"]["stop"],
                }
            )
            return answer

        return respond

    model.replies += [looking(reply("", (search("c1"),))), looking(reply("", (search("c2", "QR-5"),)))]
    model.replies.append(llm.LLMError("anthropic call failed: overloaded"))
    environment = FakeEnvironment(make_task(tmp_path))
    with pytest.raises(ApiError, match="overloaded"):
        run(agent(tmp_path).run(INSTRUCTION, environment, context))
    # Before the first call the file holds the guide and the instruction; then one step more per turn.
    assert seen == [
        {"steps": ["system", "user"], "actions": 0, "tokens": 0, "turns": 0, "stop": None},
        {"steps": ["system", "user", "agent"], "actions": 1, "tokens": 1200, "turns": 1, "stop": None},
    ]
    # The failed third call uploads nothing, and what the two turns before it spent is still reported.
    assert environment.uploads == {} and not (logs / "answer.json").exists()
    assert (context.n_input_tokens, context.n_output_tokens) == (2400, 600)
    assert context.cost_usd == pytest.approx(0.008) and context.metadata["atlas"]["actions"] == 2
    final = Trajectory.model_validate_json((logs / "trajectory.json").read_text(encoding="utf-8"))
    assert [step.source for step in final.steps] == ["system", "user", "agent", "agent"]
    policy = policy_for("ApiError")  # Harbor retries it, and otherwise the reward is not valid
    assert (policy.should_retry, policy.has_valid_reward) == (True, False)


def test_a_forced_last_call_shows_its_note_as_a_user_step(tmp_path: Path, model: FakeModel) -> None:
    model.replies += [reply("", (search("c1"),)), reply(ANSWER, (search("c9"),))]
    done = trial(tmp_path, model, profile_dict(max_turns=2))
    assert validate_trajectory(done.logs / "trajectory.json")
    assert [step.source for step in done.trajectory.steps] == ["system", "user", "agent", "user", "agent"]
    note, last = done.trajectory.steps[3:]
    assert note.message == FINAL_NOTES["max_turns"]
    assert note.extra == {"harness_note": True, "forced_by": "max_turns"}
    assert model.requests[1]["tool_choice"] == "none"
    assert model.requests[1]["messages"][-1] == {"role": "user", "content": FINAL_NOTES["max_turns"]}
    # A call the model made although the tools were off is shown as not run.
    [stray] = last.observation.results
    assert stray.source_call_id == "c9" and stray.content.startswith("[not run")
    assert stray.extra == {"ran": False, "error": "not_run", "seq": None, "charged": None}
    atlas = done.context.metadata["atlas"]
    assert (atlas["stop"], atlas["forced_by"], atlas["turns"], atlas["calls_not_run"]) == (
        "forced_final",
        "max_turns",
        2,
        1,
    )
    assert done.environment.uploads == {ANSWER_PATH: ANSWER} and len(done.actions) == 1


@pytest.mark.parametrize("text", ["I can't help with that.", ""])
def test_a_refusal_is_uploaded_too(tmp_path: Path, model: FakeModel, text: str) -> None:
    model.replies += [reply("", (search("c1"),)), reply(text, refusal=True)]
    done = trial(tmp_path, model)
    assert done.environment.uploads == {ANSWER_PATH: text}
    metadata = done.context.metadata
    assert (metadata["refusal"], metadata["refusal_category"], metadata["stop_reason"]) == (
        True,
        "bio",
        "refusal",
    )
    assert (metadata["atlas"]["stop"], metadata["atlas"]["turns"]) == ("refusal", 2)


def test_with_no_action_enabled_the_trial_is_one_call_with_no_tool(tmp_path: Path, model: FakeModel) -> None:
    model.replies.append(reply(ANSWER))
    done = trial(tmp_path, model, profile_dict(actions={"enabled": []}))
    [request] = model.requests
    assert request["tools"] == [] and request["system"] is None and request["messages"] == INSTRUCTION
    assert done.trajectory.agent.tool_definitions is None and done.actions == []
    assert [step.source for step in done.trajectory.steps] == ["system", "user", "agent"]
    # No system message was sent: the first step holds only the line about the profile, marked as such.
    assert done.trajectory.steps[0].message.startswith(f"{NOT_SENT} atlas profile test-profile")
    assert done.environment.uploads == {ANSWER_PATH: ANSWER}
    atlas = done.context.metadata["atlas"]
    assert (atlas["stop"], atlas["turns"], atlas["actions"]) == ("answered", 1, 0)


def test_an_unpriced_model_reports_no_cost_instead_of_a_part_of_it(tmp_path: Path, model: FakeModel) -> None:
    model.replies += [reply("", (search("c1"),)), reply(ANSWER, cost=None)]
    done = trial(tmp_path, model)
    assert done.context.cost_usd is None and done.context.model_usage["claude-sonnet-5-5"].cost_usd is None
    assert done.trajectory.final_metrics.total_cost_usd is None
    assert done.context.n_input_tokens == 2400


# ------------------------------------------------------------------------ the question's own paper


def test_the_task_is_named_to_the_atlas_by_its_short_name_and_paper_id_only(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    ref = task_ref(FakeEnvironment(task))
    assert ref == TaskRef(task_id="2025.03.14.000001-f1-fwd-01", paper_id=OWN_PAPER)
    assert [field for field in TaskRef.__dataclass_fields__] == ["task_id", "paper_id"]
    assert task_ref(FakeEnvironment(make_task(tmp_path, "no-paper", None))) == TaskRef("no-paper", None)
    bare = tmp_path / "bare-task"
    (bare / "environment").mkdir(parents=True)
    assert task_ref(FakeEnvironment(bare)) == TaskRef("bare-task", None)
    (bare / "task.toml").write_text("not = [toml", encoding="utf-8")
    with pytest.raises(AtlasHarnessError, match="task.toml"):
        task_ref(FakeEnvironment(bare))


def test_the_real_task_folders_carry_the_paper_id_where_the_agent_reads_it() -> None:
    task = next(path for path in sorted((REPO / "examples" / "tasks").iterdir()) if "-f4-" in path.name)
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text(encoding="utf-8"))
    ref = task_ref(FakeEnvironment(task))
    assert ref.task_id == task.name == config.task.short_name
    assert ref.paper_id == config.metadata["paper_id"] and task.name.startswith(ref.paper_id)


def test_the_source_paper_rule_keeps_the_questions_own_records_out_of_the_trial(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies += [reply("", (search("c1"), reveal("c2", "R1"))), reply(ANSWER)]
    done = trial(tmp_path, model, profile_dict(rules=("source_paper",)))
    atlas = done.context.metadata["atlas"]
    assert (atlas["leakage_rules"], atlas["own_papers"], atlas["hidden_records"]) == (["source_paper"], 1, 12)
    assert (atlas["own_paper_records"], atlas["own_paper_outcomes"]) == (0, 0)
    found, hidden = (json.loads(result.content) for result in done.trajectory.steps[2].observation.results)
    assert found["hits"] and all(hit["paper"] != "P1" for hit in found["hits"])
    assert hidden["error"]["code"] == "unknown_handle"  # R1 is the question's own: it does not exist here
    assert atlas["errors"] == {"unknown_handle": 1} and atlas["reveals"] == 0
    assert "leakage rules=['source_paper']" in done.trajectory.steps[0].message


def test_a_rule_that_cannot_be_applied_to_the_task_fails_the_trial_as_a_harness_error(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies.append(reply(ANSWER))
    environment = FakeEnvironment(make_task(tmp_path, "no-paper", None))
    built = agent(tmp_path, profile_dict(rules=("source_paper",)))
    with pytest.raises(AtlasHarnessError, match="LeakageError.*paper_id"):
        run(built.run(INSTRUCTION, environment, AgentContext()))
    assert model.requests == [] and environment.uploads == {}  # fails closed: the model is never asked
    # The job config's error policy keeps such a trial from being graded as a zero.
    override = JobConfig.model_validate(atlas_job(tmp_path)).override_error_policy["AtlasHarnessError"]
    policy = policy_for("AtlasHarnessError", override)
    assert (policy.should_retry, policy.should_grade, policy.has_valid_reward) == (False, False, False)


def test_a_question_whose_paper_is_not_in_the_atlas_says_so_in_the_metadata(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies += [reply("", (search("c1"),)), reply(ANSWER)]
    done = trial(
        tmp_path, model, task=make_task(tmp_path, "2031.01.01.999999-f1-fwd-01", "2031.01.01.999999")
    )
    atlas = done.context.metadata["atlas"]
    assert (atlas["paper_id"], atlas["own_papers"], atlas["own_paper_records"]) == ("2031.01.01.999999", 0, 0)


# ------------------------------------------------------------------ options, preflight, the factory


def test_an_unknown_option_fails_preflight() -> None:
    good = {"reasoning_effort": "medium", "atlas": profile_dict()}
    AtlasAgent.preflight(good)
    with pytest.raises(ValueError, match="Unknown option 'bogus'"):
        AtlasAgent.preflight({**good, "bogus": 1})
    with pytest.raises(ValueError, match=r"Unknown option 'atlas\.budgets\.max_steps'"):
        AtlasAgent.preflight({"atlas": {**good["atlas"], "budgets": {"max_steps": 3}}})
    with pytest.raises(ValueError, match="atlas"):
        AtlasAgent.preflight({"reasoning_effort": "medium"})  # the profile is required
    with pytest.raises(ValueError, match="reasoning_effort"):
        AtlasAgent.preflight({**good, "reasoning_effort": "extreme"})
    with pytest.raises(ValueError, match="leakage.rules"):
        AtlasAgent.preflight({"atlas": {**good["atlas"], "leakage": {"rules": ["no_such_rule"]}}})
    # Harbor runs the same check on an agent entry before it queues any trial.
    entry = AgentConfig(
        name="p2c-atlas", import_path=ATLAS_AGENT, model_name="claude-sonnet-5-5", kwargs=good
    )
    AgentFactory.run_preflight(entry, skip_credential_checks=True)
    with pytest.raises(ValueError, match="bogus"):
        AgentFactory.run_preflight(
            entry.model_copy(update={"kwargs": {**good, "bogus": 1}}), skip_credential_checks=True
        )


def test_preflight_refuses_a_profile_whose_index_is_missing_or_is_another_one(tmp_path: Path) -> None:
    good = profile_dict()
    with pytest.raises(ProfileError, match="no index at"):
        AtlasAgent.preflight({"atlas": {**good, "index": str(tmp_path / "no-such-index")}})
    with pytest.raises(ProfileError, match="pins index_id"):
        AtlasAgent.preflight({"atlas": {**good, "index_id": "0" * 16}})


def test_harbor_builds_the_agent_from_its_import_path_with_the_profile(tmp_path: Path) -> None:
    config = AgentConfig(
        name="p2c-atlas",
        import_path=ATLAS_AGENT,
        model_name="anthropic/claude-sonnet-5-5",
        kwargs={"reasoning_effort": "medium", "atlas": profile_dict(max_actions=7)},
    )
    built = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
    assert isinstance(built, AtlasAgent) and isinstance(built.options, AtlasOptions)
    assert (built.spec.effort, built.spec.provider, built.spec.price_per_mtok.input) == (
        "medium",
        "anthropic",
        2.0,
    )
    assert (built.profile.name, built.profile.budgets.max_actions) == ("test-profile", 7)
    assert AtlasAgent.name() == "p2c-atlas" and AtlasAgent.import_path() == ATLAS_AGENT
    info = built.to_agent_info()
    assert (info.name, info.model_info.name) == ("p2c-atlas", "claude-sonnet-5-5")
    assert AtlasAgent.capabilities.reasoning_effort and AtlasAgent.capabilities.atif
    assert not AtlasAgent.capabilities.mcp_servers and not AtlasAgent.capabilities.skills
    with pytest.raises(ValueError, match="bogus"):
        AtlasAgent(logs_dir=tmp_path, model_name="claude-sonnet-5-5", atlas=profile_dict(), bogus=1)


def test_a_profile_without_a_pinned_index_id_records_the_id_of_the_index_it_opened(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies.append(reply(ANSWER))
    unpinned = {**profile_dict(), "index_id": None}
    done = trial(tmp_path, model, unpinned)
    assert done.context.metadata["atlas"]["index_id"] == mini_store().index_id
    assert f"index_id={mini_store().index_id}" in done.trajectory.steps[0].message


# ------------------------------------------------------------------------------- LocalEnvironment


def test_the_local_environment_admits_the_agent_and_gets_nothing_but_the_answer(
    tmp_path: Path, model: FakeModel
) -> None:
    assert ATLAS_AGENT in SAFE_AGENTS
    task = make_task(tmp_path)
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    env = LocalEnvironment(
        environment_dir=task / "environment",
        environment_name=task.name,
        session_id="t__env",
        trial_paths=paths,
        task_env_config=TaskConfig.model_validate_toml((task / "task.toml").read_text()).environment,
    )
    config = {"agent": {"name": "p2c-atlas", "import_path": ATLAS_AGENT}}
    paths.config_path.write_text(json.dumps(config), encoding="utf-8")
    run(env.start(force_build=False))
    three_turns(model)
    built = AtlasAgent(logs_dir=paths.agent_dir, model_name="claude-sonnet-5-5", atlas=profile_dict())
    context = AgentContext()
    run(built.run(INSTRUCTION, env, context))
    output = env.root / "app" / "output"
    assert [path.name for path in output.iterdir()] == ["answer.json"]  # nothing else goes to /app/output
    assert (output / "answer.json").read_text(encoding="utf-8") == ANSWER
    assert sorted(path.name for path in paths.agent_dir.iterdir()) == FILES
    assert context.metadata["atlas"]["task_id"] == task.name


# ------------------------------------------------------------------- a Harbor timeout mid-episode


def test_after_a_harbor_timeout_the_worker_thread_makes_no_further_model_call(
    tmp_path: Path, model: FakeModel
) -> None:
    in_flight, release, returned = threading.Event(), threading.Event(), threading.Event()

    def slow(request: dict[str, Any]) -> Completion:
        in_flight.set()
        assert release.wait(20)
        returned.set()
        return reply("", (search("c1"),))

    model.replies += [slow, reply(ANSWER)]
    environment = FakeEnvironment(make_task(tmp_path))
    built = agent(tmp_path)

    async def timed_out() -> None:
        with pytest.raises(TimeoutError):  # what Harbor's own agent timeout does to `run`
            await asyncio.wait_for(built.run(INSTRUCTION, environment, AgentContext()), timeout=0.5)
        assert in_flight.is_set() and not returned.is_set()
        release.set()  # the call that was in flight when Harbor gave up now returns

    run(timed_out())  # asyncio.run waits for the worker thread before it returns
    assert returned.is_set()
    assert len(model.requests) == 1 and len(model.replies) == 1  # the answer was never asked for
    assert environment.uploads == {} and not (tmp_path / "agent" / "answer.json").exists()
    assert (tmp_path / "agent" / "atlas_actions.jsonl").read_text() == ""  # and its calls never ran
    trajectory = Trajectory.model_validate_json((tmp_path / "agent" / "trajectory.json").read_text())
    assert [step.source for step in trajectory.steps] == ["system", "user"]


# ----------------------------------------------------------------------------- the trial's time


def test_a_trial_applies_the_profiles_deadline_to_its_calls(
    tmp_path: Path, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real clock: the model may act for two seconds (deadline 4 s, reserve 2 s). Its first reply takes
    all the time the call was given, so the next call is the forced one."""
    # The one definition: the profile is checked against it and the loop reads it.
    monkeypatch.setattr(atlas_config, "MIN_TURN_SEC", 0.05)

    def slow(request: dict[str, Any]) -> Completion:
        time.sleep(request["timeout_s"] + 0.05)
        return reply("", (search("c1"),))

    model.replies += [slow, reply(ANSWER)]
    done = trial(tmp_path, model, profile_dict(deadline_sec=4, final_answer_reserve_sec=2))
    acting, forced = model.requests
    assert (acting["tool_choice"], forced["tool_choice"]) == ("auto", "none")
    assert 0 < acting["timeout_s"] <= 2.0  # what is left of the acting time, counted from the start of run
    assert 200 < forced["timeout_s"] <= 2.0 + FINAL_MARGIN_SEC  # the reserve and the margin past the deadline
    assert forced["messages"][-1] == {"role": "user", "content": FINAL_NOTES["deadline"]}
    atlas = done.context.metadata["atlas"]
    assert (atlas["stop"], atlas["forced_by"], atlas["turns"], atlas["actions"]) == (
        "forced_final",
        "deadline",
        2,
        1,
    )
    assert done.environment.uploads == {ANSWER_PATH: ANSWER}


def test_the_trials_time_runs_from_the_start_of_run_and_the_wait_before_the_loop_is_recorded(
    tmp_path: Path, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = harbor_atlas_agent.open_toolbox

    def late(*args: Any) -> Any:
        time.sleep(0.3)  # stands for a trial that waited for a worker thread before it could start
        return opened(*args)

    monkeypatch.setattr(harbor_atlas_agent, "open_toolbox", late)
    model.replies.append(reply(ANSWER))
    done = trial(tmp_path, model, profile_dict(deadline_sec=1000, final_answer_reserve_sec=300))
    assert 600 < model.requests[0]["timeout_s"] <= 700 - 0.3  # the wait came out of the acting time
    waited = done.context.metadata["atlas"]["first_call_wait_s"]
    assert 0.3 <= waited < 60 and waited == round(waited, 3)
    assert done.trajectory.final_metrics.extra["atlas"]["first_call_wait_s"] == waited


def test_an_acting_turn_out_of_time_is_shown_as_a_dropped_step_and_the_trial_still_answers(
    tmp_path: Path, model: FakeModel
) -> None:
    lost = llm.LLMTimeout("anthropic claude-sonnet-5-5 call failed: no reply within timeout_s=1500")
    model.replies += [reply("", (search("c1"),)), lost, reply(ANSWER)]
    done = trial(tmp_path, model)
    assert done.environment.uploads == {ANSWER_PATH: ANSWER}
    assert [request["tool_choice"] for request in model.requests] == ["auto", "auto", "none"]
    atlas = done.context.metadata["atlas"]
    assert (atlas["stop"], atlas["forced_by"], atlas["turns"], atlas["timed_out_turns"]) == (
        "forced_final",
        "deadline",
        3,
        1,
    )
    assert atlas["turned_away_turns"] == 0
    assert validate_trajectory(done.logs / "trajectory.json")
    steps = done.trajectory.steps
    assert [step.source for step in steps] == ["system", "user", "agent", "agent", "user", "agent"]
    dropped, note, last = steps[3:]
    assert (dropped.message, dropped.tool_calls, dropped.observation) == ("", None, None)
    assert (dropped.extra["timed_out"], dropped.extra["kept_in_history"]) == (True, False)
    assert (dropped.extra["turn"], dropped.extra["stop_reason"]) == (2, TIMED_OUT)
    assert [step.extra["turned_away"] for step in steps if step.source == "agent"] == [False] * 3
    assert (dropped.metrics.prompt_tokens, dropped.metrics.completion_tokens) == (0, 0)
    assert note.message == FINAL_NOTES["deadline"] and last.message == ANSWER
    assert (last.extra["timed_out"], last.extra["kept_in_history"]) == (False, True)
    # The turn that came to nothing reported no tokens: the totals are those of the two replies.
    assert (done.context.n_input_tokens, done.context.n_output_tokens) == (2400, 600)
    assert done.context.cost_usd == pytest.approx(0.008)


def test_a_last_call_out_of_time_ends_the_trial_as_a_time_limit_and_not_as_an_api_error(
    tmp_path: Path, model: FakeModel
) -> None:
    lost = llm.LLMTimeout("anthropic claude-sonnet-5-5 call failed: no reply within timeout_s=1170")
    model.replies += [reply("", (search("c1"),)), lost]
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    with pytest.raises(AtlasTimeLimit, match="no reply within timeout_s=1170") as raised:
        run(agent(tmp_path, profile_dict(max_turns=2)).run(INSTRUCTION, environment, context))
    assert not isinstance(raised.value, ApiError | AtlasHarnessError | llm.LLMError)
    assert not issubclass(AtlasTimeLimit, AtlasHarnessError) and not issubclass(AtlasTimeLimit, ApiError)
    assert environment.uploads == {} and not (tmp_path / "agent" / "answer.json").exists()
    # What the turn before it spent is still reported, and the trial recorded no end.
    assert (context.n_input_tokens, context.metadata["atlas"]["stop"]) == (1200, None)
    assert context.metadata["atlas"]["turns"] == 1


def turned_away(request: dict[str, Any]) -> Exception:
    """A scripted call the provider turns away at once, asking for a longer wait than the call has."""
    return llm.RetryAfterTooLong(
        "anthropic claude-sonnet-5-5 call for role 'solver' failed: the provider asked for a wait of "
        f"5000 s before another attempt, with {request['timeout_s']:.0f} s left of the call's time",
        retry_after_s=5000.0,
        left_s=request["timeout_s"],
    )


@pytest.mark.parametrize("on", ["the first call", "an acting turn", "the forced call", "the control's call"])
def test_a_call_the_provider_turns_away_ends_the_trial_as_an_api_error_on_any_call(
    tmp_path: Path, model: FakeModel, on: str
) -> None:
    """A rate limit that asks for a longer wait than the call has left is the provider failing. It is not
    the acting time being over (no forced answer from a model that was never slow) and not the trial's
    time being over (`AtlasTimeLimit` is not run again; `ApiError` is)."""
    acted = [] if on in ("the first call", "the control's call") else [reply("", (search("c1"),))]
    model.replies += [*acted, turned_away, reply(ANSWER)]
    atlas = profile_dict(max_turns=2) if on == "the forced call" else profile_dict()
    if on == "the control's call":
        atlas = profile_dict(actions={"enabled": []})
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    with pytest.raises(ApiError, match="the provider asked for a wait of 5000 s") as raised:
        run(agent(tmp_path, atlas).run(INSTRUCTION, environment, context))
    assert not isinstance(raised.value, AtlasTimeLimit) and isinstance(raised.value.__cause__, llm.LLMError)
    # The failing call was the last one made: no forced call after it, and nothing is answered.
    assert len(model.requests) == len(acted) + 1 and len(model.replies) == 1
    choice = "none" if on == "the forced call" else "auto"
    assert model.requests[-1]["tool_choice"] == choice
    assert environment.uploads == {} and not (tmp_path / "agent" / "answer.json").exists()
    recorded = context.metadata["atlas"]
    assert (recorded["stop"], recorded["forced_by"], recorded["timed_out_turns"]) == (None, None, 0)
    assert recorded["turns"] == len(acted)  # what was done before it is still reported
    # Harbor runs such a trial again, and a trial that keeps failing so is not graded.
    config = JobConfig.model_validate(atlas_job(tmp_path))
    policy = policy_for("ApiError", config.override_error_policy["ApiError"])
    assert config.retry.is_retryable("ApiError") and policy.should_retry and not policy.should_grade


def asked_to_wait(wait: float) -> Any:
    def refused(request: dict[str, Any]) -> Exception:
        return llm.RetryAfterTooLong(
            f"anthropic claude-sonnet-5-5 call for role 'solver' failed: the provider asked for a wait of "
            f"{wait:g} s before another attempt, with {request['timeout_s']:.0f} s left of the call's time",
            retry_after_s=wait,
            left_s=request["timeout_s"],
        )

    return refused


def test_a_short_wait_ends_the_acting_time_and_the_trial_still_answers_but_a_quota_is_an_api_error(
    tmp_path: Path, model: FakeModel
) -> None:
    """100 s to act in and 900 s kept for the answer. A provider that asks an acting turn to wait 300 s
    cannot be waited for by that turn, but the forced call can: the trial answers, and is not thrown away
    and run again. The turn is counted as turned away, not as one that ran out of time."""
    model.replies += [reply("", (search("c1"),)), asked_to_wait(300.0), reply(ANSWER)]
    done = trial(tmp_path, model, profile_dict(deadline_sec=1000, final_answer_reserve_sec=900))
    assert done.environment.uploads == {ANSWER_PATH: ANSWER}
    assert [request["tool_choice"] for request in model.requests] == ["auto", "auto", "none"]
    assert 1200 < model.requests[2]["timeout_s"] <= 1000 + FINAL_MARGIN_SEC
    atlas = done.context.metadata["atlas"]
    assert (atlas["stop"], atlas["forced_by"], atlas["turns"]) == ("forced_final", "deadline", 3)
    assert (atlas["timed_out_turns"], atlas["turned_away_turns"]) == (0, 1)
    assert done.trajectory.final_metrics.extra["atlas"]["turned_away_turns"] == 1
    # The turn is shown as an empty step that is not in the history, like one that ran out of time.
    dropped = done.trajectory.steps[3]
    assert (dropped.extra["turned_away"], dropped.extra["timed_out"]) == (True, False)
    assert (dropped.extra["kept_in_history"], dropped.message, dropped.tool_calls) == (False, "", None)
    assert (dropped.extra["turn"], dropped.extra["stop_reason"]) == (2, TURNED_AWAY)
    assert validate_trajectory(done.logs / "trajectory.json")

    # The default profile: 1500 s to act in, 900 s kept, and the forced call may run until 2670 s. It
    # has room for a wait of 1600 s, but a wait longer than the reserve is a quota and not a passing rate
    # limit: the provider's failure, and Harbor runs the trial again.
    for wait in (1600.0, 2660.0):
        model.replies[:] = [reply("", (search("c1"),)), asked_to_wait(wait), reply("never asked for")]
        environment, context = FakeEnvironment(make_task(tmp_path, f"another-task-{wait:g}")), AgentContext()
        with pytest.raises(ApiError, match=f"the provider asked for a wait of {wait:g} s"):
            run(agent(tmp_path).run(INSTRUCTION, environment, context))
        assert environment.uploads == {} and len(model.replies) == 1
        recorded = context.metadata["atlas"]
        assert (recorded["turns"], recorded["timed_out_turns"], recorded["turned_away_turns"]) == (1, 0, 0)


def test_a_wait_the_provider_asks_for_is_an_api_error_even_if_the_error_is_a_timeout_too(
    tmp_path: Path, model: FakeModel
) -> None:
    """`run` names the provider's wait before it names a timeout, so the trial is run again whatever the
    two error classes are to one another."""

    class Both(llm.RetryAfterTooLong, llm.LLMTimeout):
        pass

    model.replies += [reply("", (search("c1"),)), Both("the provider asked for a wait of 5000 s")]
    environment = FakeEnvironment(make_task(tmp_path))
    with pytest.raises(ApiError, match="asked for a wait of 5000 s"):
        run(agent(tmp_path, profile_dict(max_turns=2)).run(INSTRUCTION, environment, AgentContext()))
    assert model.requests[-1]["tool_choice"] == "none" and environment.uploads == {}


class PoolEnvironment(FakeEnvironment):
    """An environment that copies the answer in a thread of asyncio's default pool, as LocalEnvironment
    does."""

    def _copy(self, source_path: Path | str, target_path: str) -> None:
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await asyncio.to_thread(self._copy, source_path, target_path)


def test_an_answer_whose_upload_waits_for_a_thread_is_a_time_limit_inside_the_trials_own_time(
    tmp_path: Path, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pool of one thread. The trial answers after 1.2 s; by then a job that outlives it (a model call
    of an earlier trial, say) is waiting for the thread and gets it first, so the upload of the answer
    queues behind it. `run` gives up 3 s after the trial started, counted from the start and not from
    the answer, and the upload that never began is withdrawn."""
    monkeypatch.setattr(harbor_atlas_agent, "RUN_MARGIN_SEC", -2400 + 3.0)
    release, taken = threading.Event(), threading.Event()

    def holds_the_thread() -> None:
        taken.set()
        assert release.wait(20)

    def answers(request: dict[str, Any]) -> Completion:
        # Queued while this trial still holds the pool's one thread: it is next in line for it.
        loops[0].call_soon_threadsafe(loops[0].run_in_executor, None, holds_the_thread)
        time.sleep(1.2)
        return reply(ANSWER)

    model.replies.append(answers)
    environment, context = PoolEnvironment(make_task(tmp_path)), AgentContext()
    built = agent(tmp_path)
    took: list[float] = []
    loops: list[asyncio.AbstractEventLoop] = []

    async def under_harbor() -> None:
        loops.append(asyncio.get_running_loop())
        loops[0].set_default_executor(ThreadPoolExecutor(1))
        started = time.monotonic()
        try:
            # The outer limit stands for Harbor's own timeout, which would grade the missing answer.
            with pytest.raises(
                AtlasTimeLimit, match="the answer was not uploaded 3 s after the trial started"
            ):
                await asyncio.wait_for(built.run(INSTRUCTION, environment, context), timeout=8)
            took.append(time.monotonic() - started)
            assert taken.is_set()
        finally:
            release.set()

    run(under_harbor())  # asyncio.run waits for the pool's thread before it returns
    assert 2.9 <= took[0] < 3.9  # the trial's limit, not a second one that began with the upload
    # The episode did end and its answer is in the agent's folder; it was never copied to the task.
    assert (tmp_path / "agent" / "answer.json").read_text(encoding="utf-8") == ANSWER
    assert environment.uploads == {} and context.metadata["atlas"]["stop"] == "answered"


def test_an_upload_in_time_is_made(tmp_path: Path, model: FakeModel) -> None:
    model.replies.append(reply(ANSWER))
    environment, context = PoolEnvironment(make_task(tmp_path)), AgentContext()
    run(agent(tmp_path).run(INSTRUCTION, environment, context))
    assert environment.uploads == {ANSWER_PATH: ANSWER}


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("the copy into the environment timed out"),
        OSError(errno.ETIMEDOUT, "Connection timed out"),  # a TimeoutError too, from a network file system
        OSError(errno.ENOSPC, "No space left on device"),
        RuntimeError("docker cp exited with 1"),
    ],
    ids=["TimeoutError", "ETIMEDOUT", "ENOSPC", "RuntimeError"],
)
def test_an_answer_the_environment_fails_to_take_is_a_harness_error_and_never_a_models_zero(
    tmp_path: Path, model: FakeModel, error: Exception
) -> None:
    """The model answered and the host could not copy the file. Harbor takes any TimeoutError that leaves
    `run` for its own agent timeout and grades the missing answer as a zero, and grades a plain failure by
    default; so whatever the environment's copy raises leaves `run` as AtlasHarnessError."""

    class Fails(FakeEnvironment):
        async def upload_file(self, source_path: Path | str, target_path: str) -> None:
            raise error

    model.replies.append(reply(ANSWER))
    environment, context = Fails(make_task(tmp_path)), AgentContext()
    built = agent(tmp_path)

    async def under_harbor() -> None:
        # Harbor's own pattern: `except asyncio.TimeoutError` around this is its AgentTimeoutError.
        await asyncio.wait_for(built.run(INSTRUCTION, environment, context), timeout=60)

    with pytest.raises(AtlasHarnessError, match="the answer could not be uploaded") as raised:
        run(under_harbor())
    assert not isinstance(raised.value, TimeoutError | OSError | AtlasTimeLimit | ApiError)
    assert raised.value.__cause__ is error
    assert type(error).__name__ in str(raised.value) and "answer.json of the agent's folder" in str(
        raised.value
    )
    # The answer is kept beside the trial's other files; the trial recorded how its episode ended.
    assert (tmp_path / "agent" / "answer.json").read_text(encoding="utf-8") == ANSWER
    assert environment.uploads == {} and context.metadata["atlas"]["stop"] == "answered"
    # The job neither runs such a trial again nor grades it.
    config = JobConfig.model_validate(atlas_job(tmp_path))
    policy = policy_for("AtlasHarnessError", config.override_error_policy["AtlasHarnessError"])
    assert (policy.should_retry, policy.should_grade, policy.has_valid_reward) == (False, False, False)
    assert not config.retry.is_retryable("AtlasHarnessError")
    # Left as they were, both kinds would have been graded.
    assert policy_for("AgentTimeoutError").should_grade and policy_for(type(error).__name__).should_grade


def test_an_answer_that_cannot_be_written_to_the_agents_folder_is_a_harness_error_too(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies.append(reply(ANSWER))
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    built = agent(tmp_path)
    (tmp_path / "agent" / "answer.json").mkdir()  # nothing can be written over a folder
    with pytest.raises(AtlasHarnessError, match="the answer could not be written to answer.json") as raised:
        run(built.run(INSTRUCTION, environment, context))
    assert isinstance(raised.value.__cause__, OSError) and "IsADirectoryError" in str(raised.value)
    assert environment.uploads == {} and context.metadata["atlas"]["stop"] == "answered"


def test_a_trial_that_outruns_its_time_is_given_up_before_harbors_timeout_would_grade_it(
    tmp_path: Path, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run` waits for its worker until the profile's deadline plus RUN_MARGIN_SEC; here that is 1 s."""
    monkeypatch.setattr(harbor_atlas_agent, "RUN_MARGIN_SEC", -2400 + 1.0)
    in_flight, release, returned = threading.Event(), threading.Event(), threading.Event()

    def stuck(request: dict[str, Any]) -> Completion:
        in_flight.set()
        assert release.wait(20)
        returned.set()
        return reply("", (search("c1"),))

    model.replies += [stuck, reply(ANSWER)]
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    built = agent(tmp_path)

    async def given_up() -> None:
        started = time.monotonic()
        with pytest.raises(AtlasTimeLimit, match="no answer 1 s after the trial started"):
            await built.run(INSTRUCTION, environment, context)
        assert time.monotonic() - started < 10 and in_flight.is_set() and not returned.is_set()
        release.set()  # the call that was in flight now returns, to a worker that was told to stop

    run(given_up())  # the episodes' pool outlives the event loop: the worker may still be on its way out
    assert returned.wait(20)
    time.sleep(0.5)  # time enough for a second call, if the worker went on to one
    assert len(model.requests) == 1 and len(model.replies) == 1
    assert environment.uploads == {} and not (tmp_path / "agent" / "answer.json").exists()


def test_the_time_limits_lie_inside_one_another_and_a_time_limit_is_neither_retried_nor_graded(
    tmp_path: Path,
) -> None:
    # The last model call ends before `run` gives up, and `run` gives up before Harbor's timeout.
    assert (FINAL_MARGIN_SEC, RUN_MARGIN_SEC, harbor_job.ATLAS_TIMEOUT_MARGIN_SEC) == (270, 285, 300)
    config = JobConfig.model_validate(atlas_job(tmp_path))
    assert set(config.override_error_policy) == {
        "ApiError",
        "RewardFileNotFoundError",
        "AtlasHarnessError",
        "AtlasTimeLimit",
    }
    policy = policy_for("AtlasTimeLimit", config.override_error_policy["AtlasTimeLimit"])
    assert (policy.should_retry, policy.should_grade, policy.has_valid_reward) == (False, False, False)
    assert not config.retry.is_retryable("AtlasTimeLimit")
    assert AtlasTimeLimit.__name__ == "AtlasTimeLimit"  # Harbor finds the policy by the class's name
    # Without the override Harbor would retry it and grade the missing answer as a valid zero.
    assert policy_for("AtlasTimeLimit").should_grade and policy_for("AtlasTimeLimit").has_valid_reward


# ---------------------------------------------- what the metadata carries: cache, notes, the audit


def test_a_reply_cut_off_with_calls_pending_is_dropped_and_its_spend_still_reported(
    tmp_path: Path, model: FakeModel
) -> None:
    cut = reply("thinking at length", (search("c2", "QR-5"),), stop="max_tokens")
    model.replies += [reply("", (search("c1"),)), cut, reply(ANSWER)]
    done = trial(tmp_path, model)
    context = done.context
    assert (context.metadata["atlas"]["stop"], context.metadata["atlas"]["forced_by"]) == (
        "forced_final",
        "cut_off",
    )
    # Three replies were billed, the dropped one too: tokens and cost in every total.
    assert (context.n_input_tokens, context.n_output_tokens) == (3600, 900)
    assert context.cost_usd == pytest.approx(0.012)
    usage = context.model_usage["claude-sonnet-5-5"]
    assert (usage.n_input_tokens, usage.n_output_tokens) == (3600, 900)
    assert usage.cost_usd == pytest.approx(0.012)
    final = done.trajectory.final_metrics
    assert (final.total_prompt_tokens, final.total_completion_tokens) == (3600, 900)
    assert final.total_cost_usd == pytest.approx(0.012)
    agents = [step for step in done.trajectory.steps if step.source == "agent"]
    assert [step.extra["kept_in_history"] for step in agents] == [True, False, True]
    assert [step.extra["timed_out"] for step in agents] == [False, False, False]
    [not_run] = agents[1].observation.results
    assert not_run.content == "[not run: the reply was cut off]" and len(done.actions) == 1
    assert context.metadata["atlas"]["calls_not_run"] == 1


def test_the_prompt_cache_counts_reach_the_context_the_trajectory_and_the_metadata(
    tmp_path: Path, model: FakeModel
) -> None:
    model.replies += [
        reply("", (search("c1"),), cache=(None, 1000)),
        reply("", (search("c2", "QR-5"),), cache=(1000, 150)),
        reply(ANSWER, cache=(1150, 0)),
    ]
    done = trial(tmp_path, model)
    context = done.context
    # Harbor's `n_cache_tokens` is the part of the input that was read from the cache.
    assert (context.n_input_tokens, context.n_cache_tokens) == (3600, 2150)
    assert context.model_usage["claude-sonnet-5-5"].n_cache_tokens == 2150
    atlas = context.metadata["atlas"]
    assert (atlas["cache_read_input_tokens"], atlas["cache_creation_input_tokens"]) == (2150, 1150)
    agents = [step for step in done.trajectory.steps if step.source == "agent"]
    assert [step.metrics.cached_tokens for step in agents] == [None, 1000, 1150]
    assert [step.metrics.extra for step in agents] == [
        {"cache_creation_input_tokens": 1000},
        {"cache_creation_input_tokens": 150},
        {"cache_creation_input_tokens": 0},
    ]
    assert done.trajectory.final_metrics.total_cached_tokens == 2150
    assert validate_trajectory(done.logs / "trajectory.json")


def test_the_metadata_carries_what_the_view_noted_about_its_rules(tmp_path: Path, model: FakeModel) -> None:
    model.replies.append(reply(ANSWER))
    elsewhere = make_task(tmp_path, "2031.01.01.999999-f1-fwd-01", "2031.01.01.999999")
    done = trial(tmp_path, model, profile_dict(rules=("source_paper",)), task=elsewhere)
    atlas = done.context.metadata["atlas"]
    assert atlas["notes"] == ["source_paper: no atlas paper has the task's paper_id; the rule hides nothing"]
    assert (atlas["hidden_records"], atlas["hidden_end_state_experiments"]) == (0, 0)

    # With end-state experiments hidden, the count of them and the view's note about them are carried too.
    model.replies.append(reply(ANSWER))
    done = trial(tmp_path, model, profile_dict(leakage={"end_state_experiments": "hide"}), task=elsewhere)
    atlas = done.context.metadata["atlas"]
    assert atlas["hidden_end_state_experiments"] == len(CHAINS) and atlas["hidden_records"] > 0
    [note] = atlas["notes"]
    assert note.startswith(f"end_state_experiments hide: {len(CHAINS)} experiments")
    assert "end_state_experiments=hide" in done.trajectory.steps[0].message


def test_the_metadata_counts_own_paper_experiments_and_end_states_read_without_a_record_handle(
    tmp_path: Path, model: FakeModel
) -> None:
    """Record R2 of the question's own paper ends in the state that experiment E2 of that paper starts
    from: reading E2 in full shows that end state as a setup, with no reveal."""
    [(rid, eid)] = [(rid, eid) for rid, eid in CHAINS.items() if mini_store().record(rid).pid == 1]
    inspect = call("inspect_experiment", {"experiment": f"E{eid}"}, "c1")
    model.replies += [reply("", (inspect,)), reply(ANSWER)]
    task = make_task(tmp_path)
    done = trial(tmp_path, model, task=task)
    atlas = done.context.metadata["atlas"]
    assert (atlas["own_paper_end_states"], atlas["own_paper_outcomes"], atlas["reveals"]) == (1, 0, 0)
    assert atlas["own_paper_experiments"] >= 1
    assert atlas["own_paper_end_states_named"] == 1  # read in full is named too
    [line] = done.actions
    assert (line["own_paper_end_states"], line["own_paper_experiment_handles"][0][0]) == (1, "E")
    assert line["own_paper_end_states_named"] == 1
    # Under the source_paper rule the experiment is not there to read.
    model.replies += [reply("", (inspect,)), reply(ANSWER)]
    hidden = trial(tmp_path, model, profile_dict(rules=("source_paper",)), task=task)
    atlas = hidden.context.metadata["atlas"]
    assert (atlas["own_paper_experiments"], atlas["own_paper_end_states"]) == (0, 0)
    assert atlas["own_paper_end_states_named"] == 0


def test_the_metadata_counts_an_end_state_experiment_that_a_result_only_named(
    tmp_path: Path, model: FakeModel
) -> None:
    """The end state of record R2 is the name of experiment E2. That name is on the card of every record
    of E2 and in the sibling list of the paper's other experiments, so it can be read with E2 never
    opened: `own_paper_end_states` (read in full) stays 0 and `own_paper_end_states_named` counts it."""
    [(rid, eid)] = [(rid, eid) for rid, eid in CHAINS.items() if mini_store().record(rid).pid == 1]
    other = next(e.eid for e in mini_store().experiments_of_paper(1) if e.eid != eid)
    card = search("c1", "ZX-17")  # returns a record of E2
    siblings = call("inspect_experiment", {"experiment": f"E{other}"}, "c2")  # lists E2 as a sibling
    elsewhere = search("c3", "QR-5")  # nothing of the question's paper
    model.replies += [reply("", (card,)), reply("", (siblings,)), reply("", (elsewhere,)), reply(ANSWER)]
    task = make_task(tmp_path)
    done = trial(tmp_path, model, task=task)
    by_card, by_list, neither = done.actions
    assert f"E{eid}" in by_card["own_paper_experiment_handles"] and by_card["returned"]["experiments"]
    assert [line["own_paper_end_states_named"] for line in done.actions] == [1, 1, 0]
    assert [line["own_paper_end_states"] for line in done.actions] == [0, 0, 0]
    assert f"E{eid}" in by_list["own_paper_experiment_handles"] and neither["own_paper_experiments"] == 0
    atlas = done.context.metadata["atlas"]
    # One experiment, named twice: the trial's count is of distinct experiments.
    assert (atlas["own_paper_end_states"], atlas["own_paper_end_states_named"]) == (0, 1)
    assert (atlas["own_paper_outcomes"], atlas["reveals"]) == (0, 0)
    assert done.trajectory.final_metrics.extra["atlas"]["own_paper_end_states_named"] == 1
    # The counter is the audit's alone: no observation the model was sent holds its name.
    sent = json.dumps([request["messages"] for request in model.requests])
    assert "own_paper" not in sent and "end_states_named" not in sent
    # Under the source_paper rule there is nothing of that paper to name.
    model.replies += [reply("", (card,)), reply("", (siblings,)), reply(ANSWER)]
    hidden = trial(tmp_path, model, profile_dict(rules=("source_paper",)), task=task)
    assert hidden.context.metadata["atlas"]["own_paper_end_states_named"] == 0
    assert [line["own_paper_end_states_named"] for line in hidden.actions] == [0, 0]


# --------------------------------------------------------- the real llm.complete, a faked SDK client


class FakeStream:
    def __init__(self, message: Message) -> None:
        self.message = message

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def __iter__(self) -> Any:
        return iter(())  # no events to show: the reply is whole

    def get_final_message(self) -> Message:
        return self.message


class FakeAnthropic:
    """The Anthropic SDK client as llm.py uses it: `messages.stream(...)` answering from a queue."""

    def __init__(self, *contents: list[dict[str, Any]]) -> None:
        self.contents, self.calls, self.options = list(contents), [], []
        self.messages = self

    def with_options(self, **options: Any) -> FakeAnthropic:
        self.options.append(options)  # every call of the loop has a `timeout_s`
        return self

    def stream(self, **kwargs: Any) -> FakeStream:
        self.calls.append(copy.deepcopy(kwargs))
        content = self.contents.pop(0)
        calls = any(block["type"] == "tool_use" for block in content)
        return FakeStream(
            Message.model_validate(
                {
                    "id": f"msg_{len(self.calls)}",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": content,
                    "stop_reason": "tool_use" if calls else "end_turn",
                    "usage": {"input_tokens": 1000, "output_tokens": 200},
                }
            )
        )


def test_a_trial_through_the_real_model_client_writes_the_call_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    client = FakeAnthropic(
        [
            thinking,
            {"type": "tool_use", "id": "toolu_1", "name": "search_evidence", "input": {"query": "ZX-17"}},
        ],
        [{"type": "tool_use", "id": "toolu_2", "name": "reveal_outcome", "input": {"records": ["R1"]}}],
        [{"type": "text", "text": ANSWER}],
    )
    monkeypatch.setattr(llm, "get_client", lambda provider: client)
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    run(agent(tmp_path).run(INSTRUCTION, environment, context))
    logs = tmp_path / "agent"
    assert sorted(path.name for path in logs.iterdir()) == sorted([*FILES, "calls.jsonl"])
    assert environment.uploads == {ANSWER_PATH: ANSWER}
    calls = [json.loads(line) for line in (logs / "calls.jsonl").read_text().splitlines()]
    assert [(c["role"], c["tag"], c["stop_reason"]) for c in calls] == [
        ("solver", "turn-1", "tool_use"),
        ("solver", "turn-2", "tool_use"),
        ("solver", "turn-3", "end_turn"),
    ]
    assert all(c["input_tokens"] == 1000 and c["model_used"] == "claude-sonnet-5-5" for c in calls)
    assert "ZX-17" not in (logs / "calls.jsonl").read_text()  # metadata only: no prompt or reply text
    # The requests the SDK was handed: the tools, the system guide, and a history that pairs each call
    # with its result, the thinking block echoed as it came.
    first, second, third = client.calls
    assert [tool["name"] for tool in first["tools"]][:2] == ["resolve_entity", "search_evidence"]
    assert first["system"].startswith("You can query the p2c atlas") and "tool_choice" not in third
    assert second["messages"][1]["content"][0] == thinking
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
    assert [m["role"] for m in third["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert (context.n_input_tokens, context.n_output_tokens) == (3000, 600)
    assert context.cost_usd == pytest.approx(3 * (1000 * 2.0 + 200 * 10.0) / 1e6)
    assert validate_trajectory(logs / "trajectory.json")
    assert context.metadata["atlas"]["own_paper_outcomes"] == 1


# ------------------------------------------- the control's request is the single-shot agent's request


class FakeSdk:
    """One object standing in for each SDK client llm.py uses: `messages.stream` (Anthropic),
    `responses.create` (OpenAI) and `chat.completions.create` (Gemini, OpenRouter). Every request gets
    the same reply; `calls` holds the keyword arguments of each, `options` what `with_options` was asked
    for (a call with `timeout_s` asks for a client bounded by it)."""

    def __init__(self, answer: Any) -> None:
        self.answer, self.calls, self.options = answer, [], []
        self.messages = self.responses = self
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **options: Any) -> FakeSdk:
        self.options.append(options)
        return self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(kwargs))
        return self.answer

    def stream(self, **kwargs: Any) -> FakeStream:
        return FakeStream(self.create(**kwargs))


def answer_on(provider: str, model_id: str) -> Any:
    """A reply that is just the answer, as the provider's SDK object."""
    if provider == "anthropic":
        data = {"id": "msg_1", "type": "message", "role": "assistant", "model": model_id}
        data |= {"content": [{"type": "text", "text": ANSWER}], "stop_reason": "end_turn"}
        return Message.model_validate(data | {"usage": {"input_tokens": 900, "output_tokens": 80}})
    if provider == "openai":
        usage = {
            "input_tokens": 900,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 80,
            "output_tokens_details": {"reasoning_tokens": 40},
            "total_tokens": 980,
        }
        text = {"type": "output_text", "text": ANSWER, "annotations": []}
        said = {"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": [text]}
        data = {"id": "resp_1", "object": "response", "created_at": 0, "model": model_id, "output": [said]}
        data |= {"status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        return Response.model_validate(data | {"usage": usage})
    choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": ANSWER}}
    usage = {"prompt_tokens": 900, "completion_tokens": 80, "total_tokens": 980}
    data = {"id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": model_id}
    return ChatCompletion.model_validate(data | {"choices": [choice], "usage": usage})


@pytest.mark.parametrize(
    ("provider", "name"),
    [
        ("anthropic", "anthropic/claude-sonnet-5-5"),
        ("openai", "openai/gpt-6-luna"),
        ("google", "gemini/gemini-4-neon"),
        ("openrouter", "openrouter/qwen/qwen3.8-flash"),
    ],
)
def test_the_control_sends_the_request_the_single_shot_agent_sends(
    provider: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no action enabled the two agents differ in plumbing only: the keyword arguments the SDK is
    handed are equal on every wire format, system message and input shape included."""
    clients: dict[str, FakeSdk] = {}
    for kind in ("single", "control"):
        logs = tmp_path / kind
        logs.mkdir()
        client = clients[kind] = FakeSdk(answer_on(provider, name.split("/", 1)[1]))
        monkeypatch.setattr(llm, "get_client", lambda asked, client=client: client)
        environment, context = FakeEnvironment(make_task(tmp_path, f"task-{kind}")), AgentContext()
        if kind == "single":
            built = SingleShotAgent(logs_dir=logs, model_name=name)
        else:
            built = AtlasAgent(logs_dir=logs, model_name=name, atlas=profile_dict(actions={"enabled": []}))
        assert built.spec.provider == provider
        run(built.run(INSTRUCTION, environment, context))
        assert environment.uploads == {ANSWER_PATH: ANSWER} and len(client.calls) == 1
    single, control = clients["single"], clients["control"]
    assert control.calls == single.calls
    [request] = control.calls
    assert not {"system", "instructions", "tools", "tool_choice", "cache_control"} & set(request)
    assert json.dumps(INSTRUCTION)[1:-1] in json.dumps(request)  # sent once, as it was given
    # The one difference is outside the request: the loop's call is bounded by the trial's time.
    assert single.options == [] and [options["max_retries"] for options in control.options] == [0]


# ------------------------------------- a rate limit with a long wait, through the real SDK clients


SEARCH_ARGUMENTS = '{"query": "ZX-17", "limit": 3}'
RATE_LIMITED = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}


def tool_call_on_the_wire(provider: str, model_id: str) -> httpx2.Response:
    """A reply that calls search_evidence once, as the provider's API sends it."""
    if provider == "anthropic":
        usage = {"input_tokens": 900, "output_tokens": 1}
        start = {"id": "msg_1", "type": "message", "role": "assistant", "model": model_id, "content": []}
        start |= {"stop_reason": None, "stop_sequence": None, "usage": usage}
        block = {"type": "tool_use", "id": "toolu_1", "name": "search_evidence", "input": {}}
        events = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": block},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": SEARCH_ARGUMENTS},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": usage | {"output_tokens": 40},
            },
            {"type": "message_stop"},
        ]
        text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=text.encode())
    if provider == "openai":
        asked = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "search_evidence"}
        asked |= {"arguments": SEARCH_ARGUMENTS, "status": "completed"}
        usage = {
            "input_tokens": 900,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 40,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 940,
        }
        data = {"id": "resp_1", "object": "response", "created_at": 0, "model": model_id, "output": [asked]}
        data |= {"status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        return httpx2.Response(200, json=data | {"usage": usage})
    function = {"name": "search_evidence", "arguments": SEARCH_ARGUMENTS}
    message = {"role": "assistant", "content": None}
    message |= {"tool_calls": [{"id": "call_1", "type": "function", "function": function}]}
    choice = {"index": 0, "finish_reason": "tool_calls", "message": message}
    usage = {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940}
    data = {"id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": model_id}
    return httpx2.Response(200, json=data | {"choices": [choice], "usage": usage})


class Provider:
    """Stands in for the network under a real SDK client: answers each request with the next reply and
    keeps the request bodies."""

    def __init__(self, *replies: httpx2.Response) -> None:
        self.replies, self.bodies = list(replies), []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        return self.replies.pop(0)

    def client(self, provider: str) -> Any:
        """The provider's SDK client with `llm.get_client`'s retries and timeout, over this object."""
        kind = anthropic.Anthropic if provider == "anthropic" else openai.OpenAI
        return kind(
            api_key="test-placeholder",
            base_url=f"https://{provider}.invalid/v1",
            max_retries=llm.MAX_RETRIES,
            timeout=llm.TIMEOUT_S,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self)),
        )


@pytest.mark.parametrize("forced", [False, True], ids=["an acting turn", "the forced call"])
@pytest.mark.parametrize(
    ("provider", "name"),
    [
        ("anthropic", "anthropic/claude-sonnet-5-5"),
        ("openai", "openai/gpt-6-luna"),
        ("google", "gemini/gemini-4-neon"),
        ("openrouter", "openrouter/qwen/qwen3.8-flash"),
    ],
)
def test_a_rate_limit_with_a_long_wait_ends_the_trial_as_an_api_error_through_the_real_client(
    provider: str, name: str, forced: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second request of a trial is answered 429 with `retry-after: 5000`, more than any call of the
    default profile has left (1500 s to act in, 2670 s for the last call). The real `llm.complete` tells
    that from a timeout, and the trial ends at once as an ApiError: the 429 is not waited out, not taken
    for the acting time being over (which would force an answer) and not for the trial's time limit."""
    model_id = name.split("/", 1)[1]
    wire = Provider(
        tool_call_on_the_wire(provider, model_id),
        httpx2.Response(429, headers={"retry-after": "5000"}, json=RATE_LIMITED),
    )
    client = wire.client(provider)
    monkeypatch.setattr(llm, "get_client", lambda asked: client)
    logs = tmp_path / "agent"
    logs.mkdir()
    built = AtlasAgent(logs_dir=logs, model_name=name, atlas=profile_dict(max_turns=2 if forced else 30))
    environment, context = FakeEnvironment(make_task(tmp_path)), AgentContext()
    started = time.monotonic()
    with pytest.raises(ApiError, match=r"asked for a wait of 5000 s .* 429") as raised:
        run(built.run(INSTRUCTION, environment, context))
    assert time.monotonic() - started < 20  # at once: nothing waits for the 5000 s or for a deadline
    cause = raised.value.__cause__
    assert isinstance(cause, llm.RetryAfterTooLong) and not isinstance(cause, llm.LLMTimeout)
    assert cause.retry_after_s == 5000.0
    assert (2600 < cause.left_s <= 2400 + FINAL_MARGIN_SEC) if forced else (1400 < cause.left_s <= 1500)
    # Two requests and no third: the turned-away call is not sent again and no answer is forced after it.
    acted, refused = wire.bodies
    assert wire.replies == [] and "tool_choice" not in acted
    none = {"type": "none"} if provider == "anthropic" else "none"
    assert refused.get("tool_choice") == (none if forced else None)
    assert environment.uploads == {} and not (logs / "answer.json").exists()
    atlas = context.metadata["atlas"]
    assert (atlas["stop"], atlas["forced_by"], atlas["turns"], atlas["timed_out_turns"]) == (None, None, 1, 0)
    assert atlas["actions"] == 1  # the search of the first turn ran and is reported
    # The call ledger holds the reply and the failure, which reads as the provider's wait, not a timeout.
    first, second = [json.loads(line) for line in (logs / "calls.jsonl").read_text().splitlines()]
    assert (first["tag"], first["error"], second["tag"]) == ("turn-1", None, "turn-2")
    assert "asked for a wait of 5000 s" in second["error"] and "no reply within" not in second["error"]


# ----------------------------------------------------------------------------------- harbor_job


def bench_specs() -> list[llm.RoleSpec]:
    return harbor_job.unique(harbor_job.roster(REPO / "configs" / "models" / "bench.yaml"))


def atlas_job(tmp_path: Path, **kwargs: Any) -> dict:
    data = tmp_path / "m1_bench_defs_rk2"
    data.mkdir(exist_ok=True)
    kwargs.setdefault("atlas", AtlasProfile.model_validate({"name": "poc", "index": str(mini_index())}))
    kwargs.setdefault("n_concurrent", 1)  # what any host may run: the most depends on its CPU count
    return harbor_job.job_config(data, bench_specs()[:2], job_name="atlas-poc", **kwargs)


def test_a_job_config_for_the_atlas_agent_carries_the_resolved_profile(tmp_path: Path) -> None:
    config = atlas_job(tmp_path, controls=["oracle", "nop"])
    *models, oracle, nop = config["agents"]
    assert (oracle, nop) == ({"name": "oracle"}, {"name": "nop"})
    assert len(models) == 2
    for entry, spec in zip(models, bench_specs(), strict=False):
        assert (entry["name"], entry["import_path"]) == ("p2c-atlas", ATLAS_AGENT)
        assert entry["model_name"] == harbor_job.harbor_name(spec)
        assert set(entry["kwargs"]) == {"reasoning_effort", "atlas"}
        assert entry["kwargs"]["reasoning_effort"] == spec.effort
        atlas = entry["kwargs"]["atlas"]
        # Resolved: an absolute index path and the index's id, so the job file says what was run.
        assert atlas["index"] == str(mini_index().resolve()) and atlas["index_id"] == mini_store().index_id
        assert atlas["name"] == "poc" and atlas["budgets"]["max_actions"] == 20
        assert entry["override_timeout_sec"] == atlas["budgets"]["deadline_sec"] + 300 == 2700
        AtlasAgent.preflight(entry["kwargs"])
    # The file is plain YAML that Harbor reads back, and the agent gets its profile from it unchanged.
    parsed = JobConfig.model_validate(yaml.safe_load(yaml.safe_dump(config, sort_keys=False)))
    assert parsed.agents[0].override_timeout_sec == 2700
    assert AtlasProfile.model_validate(parsed.agents[0].kwargs["atlas"]).index_id == mini_store().index_id
    assert parsed.override_error_policy["ApiError"].should_grade is False
    assert parsed.retry.is_retryable("ApiError") and not parsed.retry.is_retryable("AtlasHarnessError")
    built = AgentFactory.create_agent_from_config(parsed.agents[0], logs_dir=tmp_path)
    assert isinstance(built, AtlasAgent) and built.profile.name == "poc"
    low = atlas_job(tmp_path, effort="low")
    assert [entry["kwargs"]["reasoning_effort"] for entry in low["agents"]] == ["low", "low"]


def test_an_atlas_job_refuses_more_trials_at_once_than_the_episode_pool_has_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every atlas trial holds a thread of the agent's own pool; some are kept spare for model calls that
    # outlive their trial.
    assert harbor_job.EPISODE_THREADS == harbor_atlas_agent.EPISODE_POOL._max_workers == 288
    assert harbor_job.max_atlas_trials() == 288 - harbor_job.SPARE_THREADS == 256
    monkeypatch.setattr(harbor_job, "EPISODE_THREADS", 36)
    assert atlas_job(tmp_path, n_concurrent=4)["n_concurrent_trials"] == 4
    refusal = r"-n 5 is more atlas trials at once .* the pool has 36, .* 32 are kept spare .*use -n 4 or less"
    with pytest.raises(ValueError, match=refusal):
        atlas_job(tmp_path, n_concurrent=5)
    # The single-shot job is written as it always was.
    assert atlas_job(tmp_path, atlas=None, n_concurrent=9)["n_concurrent_trials"] == 9

    profile = tmp_path / "poc.yaml"
    profile.write_text(f"name: poc-file\nindex: {mini_index()}\n")
    out = tmp_path / "job.yaml"
    command = [str(out), "--dataset", str(tmp_path / "m1_bench_defs_rk2"), "--job-name", "atlas-one"]
    command += ["--roster", str(REPO / "configs" / "models" / "bench.yaml"), "--models", "gpt-6-luna"]
    command += ["--agent", "atlas", "--atlas-profile", str(profile)]
    assert harbor_job.main([*command, "-n", "5"]) == 1
    assert "use -n 4 or less" in capsys.readouterr().err and not out.exists()
    assert harbor_job.main([*command, "-n", "4"]) == 0
    assert JobConfig.model_validate(yaml.safe_load(out.read_text())).n_concurrent_trials == 4


def test_a_job_can_set_one_output_cap_for_every_model_and_the_agents_run_with_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = atlas_job(tmp_path, max_tokens=32000)
    assert [entry["kwargs"]["max_tokens"] for entry in config["agents"]] == [32000, 32000]
    parsed = JobConfig.model_validate(yaml.safe_load(yaml.safe_dump(config, sort_keys=False)))
    for entry, spec in zip(parsed.agents, bench_specs(), strict=False):
        built = AgentFactory.create_agent_from_config(entry, logs_dir=tmp_path)
        assert built.spec == spec.model_copy(update={"max_tokens": 32000}) and spec.max_tokens > 32000
    single = atlas_job(tmp_path, atlas=None, max_tokens=32000)
    parsed = JobConfig.model_validate(yaml.safe_load(yaml.safe_dump(single, sort_keys=False)))
    built = AgentFactory.create_agent_from_config(parsed.agents[0], logs_dir=tmp_path)
    assert built.spec.max_tokens == 32000
    # Without it the job says nothing and the roster's cap holds.
    plain = atlas_job(tmp_path)
    assert all("max_tokens" not in entry["kwargs"] for entry in plain["agents"])
    for wrong in (0, -1, bench_specs()[0].max_tokens + 1):
        with pytest.raises(ValueError, match=r"--max-tokens .* is not between 1 and the roster's cap"):
            atlas_job(tmp_path, max_tokens=wrong)

    data = tmp_path / "m1_bench_defs_rk2"
    data.mkdir(exist_ok=True)
    out = tmp_path / "job.yaml"
    command = [str(out), "--dataset", str(data), "--job-name", "one"]
    command += ["--roster", str(REPO / "configs" / "models" / "bench.yaml")]
    assert harbor_job.main([*command, "--max-tokens", "32000"]) == 0  # 32,000 is under every model's limit
    written = JobConfig.model_validate(yaml.safe_load(out.read_text()))
    assert len(written.agents) == 17 and {a.kwargs["max_tokens"] for a in written.agents} == {32000}
    assert harbor_job.main([*command, "--max-tokens", "128000"]) == 1  # more than Gemini's
    assert "gemini-4-carbon, 32768" in capsys.readouterr().err


def test_episodes_run_at_once_beyond_the_default_pool_and_leave_it_free(
    tmp_path: Path, model: FakeModel
) -> None:
    """More trials at once than asyncio's default pool has threads: all of them are in their model call at
    the same time, and the uploads, which do use that pool, still go through."""
    n = 40  # the default pool has 32 threads at most
    together = threading.Barrier(n)

    def answers(request: dict[str, Any]) -> Completion:
        together.wait(30)  # passes only when all n episodes are inside their model call
        return reply(ANSWER)

    model.replies += [answers] * n
    environments = [PoolEnvironment(make_task(tmp_path / str(i))) for i in range(n)]
    agents = [agent(tmp_path / str(i)) for i in range(n)]

    async def all_at_once() -> None:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        trials = (a.run(INSTRUCTION, e, AgentContext()) for a, e in zip(agents, environments, strict=True))
        await asyncio.gather(*trials)

    run(all_at_once())
    assert all(environment.uploads == {ANSWER_PATH: ANSWER} for environment in environments)


def test_the_single_shot_job_config_is_what_it_was(tmp_path: Path) -> None:
    config = atlas_job(tmp_path, atlas=None)
    assert config["agents"] == [
        {
            "name": "p2c-single-shot",
            "import_path": "p2c_task_re.harbor_agent:SingleShotAgent",
            "model_name": harbor_job.harbor_name(spec),
            "kwargs": {"reasoning_effort": spec.effort},
        }
        for spec in bench_specs()[:2]
    ]
    assert config["override_error_policy"] == {
        "ApiError": {"should_grade": False},
        "RewardFileNotFoundError": {"should_retry": True},
    }
    assert list(config) == [
        "job_name",
        "jobs_dir",
        "n_attempts",
        "n_concurrent_trials",
        "retry",
        "override_error_policy",
        "environment",
        "agents",
        "datasets",
    ]


def test_a_job_config_refuses_a_profile_whose_index_is_missing_or_is_another_one(tmp_path: Path) -> None:
    missing = AtlasProfile.model_validate({"name": "poc", "index": str(tmp_path / "no-such-index")})
    with pytest.raises(ValueError, match="no index at"):
        atlas_job(tmp_path, atlas=missing)
    other = AtlasProfile.model_validate({"name": "poc", "index": str(mini_index()), "index_id": "f" * 16})
    with pytest.raises(ValueError, match="pins index_id"):
        atlas_job(tmp_path, atlas=other)


def test_the_command_writes_an_atlas_job_file_and_refuses_what_cannot_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "m1_bench_defs_rk2"
    data.mkdir()
    profile = tmp_path / "poc.yaml"
    budgets = "{deadline_sec: 900, final_answer_reserve_sec: 300}"
    profile.write_text(f"name: poc-file\nindex: {mini_index()}\nbudgets: {budgets}\n")
    roster = str(REPO / "configs" / "models" / "bench.yaml")
    out = tmp_path / "job.yaml"
    head = [str(out), "--dataset", str(data), "--job-name", "atlas-one", "--roster", roster]
    head += ["--models", "gpt-6-luna"]
    assert harbor_job.main([*head, "--agent", "atlas", "--atlas-profile", str(profile), "--also", "nop"]) == 0
    written = JobConfig.model_validate(yaml.safe_load(out.read_text()))
    solver, control = written.agents
    assert (solver.name, solver.import_path, solver.model_name) == (
        "p2c-atlas",
        ATLAS_AGENT,
        "openai/gpt-6-luna",
    )
    assert solver.kwargs["atlas"]["name"] == "poc-file" and solver.override_timeout_sec == 1200
    assert solver.kwargs["atlas"]["index_id"] == mini_store().index_id and control.name == "nop"
    capsys.readouterr()

    # Without the option the command writes what it always wrote.
    assert harbor_job.main(head) == 0
    (plain,) = JobConfig.model_validate(yaml.safe_load(out.read_text())).agents
    assert (plain.name, plain.kwargs, plain.override_timeout_sec) == (
        "p2c-single-shot",
        {"reasoning_effort": "high"},
        None,
    )
    capsys.readouterr()

    gone = tmp_path / "gone.yaml"
    gone.write_text(f"name: gone\nindex: {tmp_path / 'no-such-index'}\n")
    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(f"name: poc\nindex: {mini_index()}\nbudgets: {{max_steps: 3}}\n")
    for bad, said in (
        (["--agent", "atlas", "--atlas-profile", str(gone)], "no index at"),
        (["--agent", "atlas", "--atlas-profile", str(unknown_key)], "budgets.max_steps"),
        (["--agent", "atlas", "--atlas-profile", str(tmp_path / "no-such-profile.yaml")], "cannot read"),
        (["--agent", "atlas"], "go together"),
        (["--atlas-profile", str(profile)], "go together"),
    ):
        out.unlink(missing_ok=True)
        assert harbor_job.main([*head, *bad]) == 1
        assert said in capsys.readouterr().err and not out.exists()  # an error line and no file


# ------------------------------------------------------------------------------- the job report


def load_report() -> Any:
    spec = importlib.util.spec_from_file_location(
        "atlas_job_report", REPO / "scripts" / "atlas_job_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_trial(
    job: Path, name: str, *, model: str, atlas: dict | None, rewards: dict | None, **extra: Any
) -> None:
    folder = job / name
    (folder / "verifier").mkdir(parents=True)
    agent_name = "p2c-atlas" if atlas is not None else "p2c-single-shot"
    result = {
        "task_name": f"p2c/{name.split('__')[0]}",
        "trial_name": name,
        "config": {
            "agent": {
                "name": agent_name,
                "model_name": f"anthropic/{model}",
                # `job_profile`: the atlas profile as the job config carries it (the index as a path).
                "kwargs": {"reasoning_effort": "high"}
                | ({"atlas": extra["job_profile"]} if "job_profile" in extra else {}),
            }
        },
        "agent_info": {"name": agent_name, "model_info": {"name": model, "provider": "anthropic"}},
        "agent_result": {
            "n_input_tokens": 5000,
            "n_output_tokens": 800,
            "cost_usd": extra.get("cost", 0.25),
            "metadata": {"refusal": False, "stop_reason": "end_turn"} | ({"atlas": atlas} if atlas else {}),
        },
        "verifier_result": {"rewards": rewards} if rewards else None,
        "exception_info": {"exception_type": extra["exception"]} if "exception" in extra else None,
    }
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if rewards:
        details = {
            "core": {"usage": {"cost_usd": 0.1}},
            "rationale": {"components": [{"detail": {"usage": {"cost_usd": 0.05}}}]},
        }
        (folder / "verifier" / "reward-details.json").write_text(json.dumps(details), encoding="utf-8")


def atlas_block(**changed: Any) -> dict:
    block = {
        "profile": "poc-none",
        "index": "p2c_v2_r3",
        "index_id": "abc123",
        "schema_version": "3",
        "stop": "answered",
        "forced_by": None,
        "turns": 4,
        "timed_out_turns": 0,
        "turned_away_turns": 0,
        "lost_call_turns": 0,
        "calls": 5,
        "actions": 4,
        "reveals": 2,
        "hypotheses": 1,
        "calls_not_run": 0,
        "own_papers": 1,
        "hidden_records": 0,
        "hidden_end_state_experiments": 0,
        "notes": [],
        "first_call_wait_s": 0.02,
        "own_paper_records": 0,
        "own_paper_outcomes": 0,
        "own_paper_experiments": 0,
        "own_paper_end_states": 0,
        "own_paper_end_states_named": 0,
        "cache_read_input_tokens": None,
        "cache_creation_input_tokens": None,
    }
    return block | changed


def rewards_of(reward: float, passed: float) -> dict:
    return {"reward": reward, "core": reward, "rationale": reward, "passed": passed, "valid_answer": 1.0}


def report_rows(printed: str) -> list[dict[str, str]]:
    """The table a report printed, one dict per row, by column title."""
    table = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in printed.splitlines()
        if line.startswith("|")
    ]
    head, _, *body = table
    return [dict(zip(head, cells, strict=True)) for cells in body]


def test_the_job_report_counts_scores_use_stops_and_own_paper_contact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = load_report()
    job = tmp_path / "jobs" / "atlas-poc"
    sonnet = {"model": "claude-sonnet-5-5"}
    write_trial(
        job,
        "t1__a",
        **sonnet,
        # A record card named an experiment that a record of the question's paper ends in; the
        # experiment itself was not read in full.
        atlas=atlas_block(
            own_paper_records=3, own_paper_outcomes=1, own_paper_experiments=1, own_paper_end_states_named=1
        ),
        rewards=rewards_of(1.0, 1.0),
    )
    write_trial(
        job,
        "t2__b",
        **sonnet,
        atlas=atlas_block(
            stop="forced_final", forced_by="max_turns", turns=24, actions=20, reveals=10, own_paper_records=2
        ),
        rewards=rewards_of(0.5, 0.0),
    )
    write_trial(
        job,
        "t3__c",
        **sonnet,
        atlas=atlas_block(stop="refusal", turns=2, actions=1, reveals=0, own_papers=0),
        rewards=rewards_of(0.0, 0.0),
    )
    write_trial(
        job,
        "t4__d",
        **sonnet,
        atlas=atlas_block(stop=None, turns=3, actions=3, reveals=0),
        rewards=None,
        exception="AgentTimeoutError",
    )
    write_trial(
        job, "t1__e", model="claude-haiku-5-5", atlas=atlas_block(), rewards=rewards_of(0.2, 0.0), cost=0.05
    )
    write_trial(job, "t1__f", model="claude-haiku-5-5", atlas=None, rewards=rewards_of(0.1, 0.0), cost=0.01)

    out = tmp_path / "out" / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    rows = report_rows(printed)
    assert [(row["Agent"], row["Model"]) for row in rows] == [
        ("p2c-atlas", "claude-sonnet-5-5"),  # best mean reward first
        ("p2c-atlas", "claude-haiku-5-5"),
        ("p2c-single-shot", "claude-haiku-5-5"),
    ]
    sonnet_row, haiku_row, baseline = rows
    assert (sonnet_row["Profile"], sonnet_row["Effort"], sonnet_row["Trials"], sonnet_row["No reward"]) == (
        "poc-none",
        "high",
        "4",
        "1",
    )
    assert [sonnet_row[key] for key in ("reward", "core", "rationale", "passed", "valid_answer")] == [
        "0.500",
        "0.500",
        "0.500",
        "0.333",
        "1.000",
    ]
    assert (sonnet_row["Passed"], sonnet_row["Turns"], sonnet_row["Actions"], sonnet_row["Reveals"]) == (
        "1",
        "8.2",
        "7.0",
        "3.0",
    )
    assert sonnet_row["Stops"] == "1 answered, 1 forced_final (max_turns 1), 1 refusal, 1 none"
    assert (sonnet_row["Own paper"], sonnet_row["Own outcomes"], sonnet_row["Not in atlas"]) == (
        "2 of 4",
        "1 of 4",
        "1",
    )
    # Harbor's own timeout is not the agent's time limit, and no trial here reports a cache figure.
    assert (sonnet_row["Time limit"], sonnet_row["Own end states"], sonnet_row["Cache read"]) == (
        "0",
        "0 of 4",
        "-",
    )
    # Read in full by none, named to one: the first is a lower bound, the second stands beside it.
    assert sonnet_row["Named end states"] == "1 of 4" and haiku_row["Named end states"] == "0 of 1"
    head = list(sonnet_row)
    assert head[head.index("Own end states") + 1] == "Named end states"
    assert (sonnet_row["Solver $"], sonnet_row["Judge $"]) == ("1.00", "0.45")
    assert (haiku_row["Stops"], haiku_row["Own paper"], haiku_row["Solver $"]) == (
        "1 answered",
        "0 of 1",
        "0.05",
    )
    atlas_columns = ("Profile", "Turns", "Stops", "Own paper", "Own end states", "Named end states")
    assert [baseline[key] for key in atlas_columns] == ["-"] * 6 and baseline["Time limit"] == "0"
    assert (baseline["Cache read"], baseline["Not in atlas"], baseline["Solver $"]) == ("-", "-", "0.01")
    assert "6 trials; solver $1.06, judge $0.75. Exceptions recorded: 1 AgentTimeoutError." in printed
    # Which index the five atlas trials ran on, once, under the table; they agree, so nothing is flagged.
    assert printed.count("Atlas index: p2c_v2_r3 (index_id abc123, schema 3).") == 1
    assert printed.index("Atlas index:") > printed.rindex("|") and "MIXED" not in printed
    assert "ran out of time" not in printed and "Noted by the leakage view" not in printed
    assert "Acting turns dropped" not in printed and "told by the provider to wait" not in printed
    assert "began their loop" not in printed

    with out.open(encoding="utf-8", newline="") as handle:
        trials = list(csv.DictReader(handle))
    assert len(trials) == 6 and tuple(trials[0]) == report.CSV_FIELDS
    by_trial = {row["trial"]: row for row in trials}
    forced = by_trial["t2__b"]
    fields = report.CSV_FIELDS
    assert fields[fields.index("profile") + 1 : fields.index("model")] == (
        "index",
        "index_id",
        "schema_version",
    )
    assert (forced["index"], forced["index_id"], forced["schema_version"]) == ("p2c_v2_r3", "abc123", "3")
    assert (by_trial["t1__f"]["index"], by_trial["t1__f"]["schema_version"]) == ("", "")  # the baseline
    assert (forced["job"], forced["task"], forced["agent"], forced["profile"]) == (
        "atlas-poc",
        "t2",
        "p2c-atlas",
        "poc-none",
    )
    assert (forced["stop"], forced["forced_by"], forced["turns"], forced["actions"]) == (
        "forced_final",
        "max_turns",
        "24",
        "20",
    )
    assert (forced["reward"], forced["own_paper_records"]) == ("0.5", "2")
    assert (forced["first_call_wait_s"], forced["timed_out_turns"], forced["notes"]) == ("0.02", "0", "")
    assert fields[fields.index("timed_out_turns") + 1] == "turned_away_turns"
    assert fields[fields.index("turned_away_turns") + 1] == "lost_call_turns"
    assert forced["lost_call_turns"] == "0"
    assert (forced["turned_away_turns"], by_trial["t1__f"]["turned_away_turns"]) == ("0", "")  # the baseline
    assert (by_trial["t1__a"]["own_paper_experiments"], by_trial["t1__a"]["own_paper_end_states"]) == (
        "1",
        "0",
    )
    assert "own_paper_end_states_named" in report.CSV_FIELDS
    assert [by_trial[name]["own_paper_end_states_named"] for name in ("t1__a", "t2__b", "t1__f")] == [
        "1",
        "0",
        "",
    ]
    assert float(forced["judge_usd"]) == pytest.approx(0.15)
    assert (by_trial["t4__d"]["exception"], by_trial["t4__d"]["reward"], by_trial["t4__d"]["stop"]) == (
        "AgentTimeoutError",
        "",
        "",
    )
    assert (by_trial["t1__f"]["agent"], by_trial["t1__f"]["turns"], by_trial["t1__f"]["profile"]) == (
        "p2c-single-shot",
        "",
        "",
    )

    assert report.main([str(tmp_path / "no-such-job")]) == 1


def test_the_job_report_shows_time_limits_cut_offs_by_turn_cache_use_and_the_views_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = load_report()
    job = tmp_path / "jobs" / "atlas-slow"
    slow = {"model": "gemini-4-carbon"}
    hid_nothing = "source_paper: no atlas paper has the task's paper_id; the rule hides nothing"
    blocked = "blocklist: {} experiments that a blocked record ends in are hidden with their {} records"
    # Cut off at the output cap on the first turn, twice, and once after the model had acted.
    for name, turns in (("t1__a", 1), ("t2__b", 1), ("t3__c", 2)):
        notes = [hid_nothing] if turns == 1 else [hid_nothing, blocked.format(2, 9)]
        write_trial(
            job,
            name,
            **slow,
            atlas=atlas_block(stop="cut_off", turns=turns, notes=notes),
            rewards=rewards_of(0.0, 0.0),
        )
    # Two trials whose time was over before they had an answer: not graded, counted beside the means.
    for name in ("t4__d", "t5__e"):
        write_trial(
            job,
            name,
            **slow,
            atlas=atlas_block(
                stop=None,
                turns=2,
                timed_out_turns=1,
                notes=[blocked.format(1, 4)],
                first_call_wait_s=report.LATE_START_SEC if name == "t4__d" else 1412.4,
            ),
            rewards=None,
            exception="AtlasTimeLimit",
        )
    # An experiment of the question's own paper was named, with no record of it returned; and one that a
    # record of that paper ends in was read in full. The cache figures cover 4000 of the 5000 input tokens.
    write_trial(
        job,
        "t6__f",
        **slow,
        atlas=atlas_block(
            own_paper_experiments=2,
            own_paper_end_states=1,
            own_paper_end_states_named=2,
            cache_read_input_tokens=4000,
            cache_creation_input_tokens=900,
            timed_out_turns=1,
            stop="forced_final",
            forced_by="deadline",
        ),
        rewards=rewards_of(1.0, 1.0),
    )
    out = tmp_path / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    [row] = report_rows(printed)
    assert (row["Trials"], row["No reward"], row["Time limit"]) == ("6", "2", "2")
    assert row["reward"] == "0.250"  # the mean of the four graded trials: the two others are not zeros
    assert row["Stops"] == "3 cut_off (turn 1: 2, later: 1), 2 none, 1 forced_final (deadline 1)"
    assert (row["Own paper"], row["Own outcomes"], row["Own end states"]) == ("1 of 6", "0 of 6", "1 of 6")
    assert row["Named end states"] == "1 of 6"  # trials, not experiments: two were named in that one
    assert row["Cache read"] == "80%"
    columns = [cell.strip() for cell in printed.splitlines()[2].strip("|").split("|")]
    assert columns[4:8] == ["Trials", "No reward", "Time limit", "reward"]  # beside the means
    assert "Exceptions recorded: 2 AtlasTimeLimit." in printed
    # No turn of this job was turned away by the provider: the line names both kinds all the same.
    assert (
        "Acting turns dropped: 3 in 3 trials ran out of time, none were told by the provider to wait. "
        "Only a turn that ran out of time was billed, and that bill is not in the solver spend."
    ) in printed
    # Two trials waited for a worker thread before their loop began; the others started within 0.02 s.
    assert "2 trials began their loop 10 s or more after they started (the longest wait 1412 s)" in printed
    # Notes that differ only in their numbers are one line; the most frequent note comes first.
    noted = printed[printed.index("Noted by the leakage view:") :].splitlines()[1:3]
    assert noted == [
        f"- 3 trials: {hid_nothing}",
        "- 3 trials: blocklist: N experiments that a blocked record ends in are hidden with their N records",
    ]
    with out.open(encoding="utf-8", newline="") as handle:
        by_trial = {line["trial"]: line for line in csv.DictReader(handle)}
    assert by_trial["t3__c"]["notes"] == f"{hid_nothing} | {blocked.format(2, 9)}"
    assert (by_trial["t4__d"]["exception"], by_trial["t4__d"]["timed_out_turns"]) == ("AtlasTimeLimit", "1")
    cached = by_trial["t6__f"]
    assert (cached["cache_read_input_tokens"], cached["cache_creation_input_tokens"]) == ("4000", "900")
    assert (cached["own_paper_experiments"], cached["own_paper_end_states"]) == ("2", "1")
    assert cached["own_paper_end_states_named"] == "2"
    assert by_trial["t1__a"]["cache_read_input_tokens"] == ""


def test_the_job_report_counts_a_turn_the_provider_turned_away_apart_from_one_that_ran_out_of_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job that met rate limits must not read as a job with slow replies and a hidden bill: a turn the
    provider told to wait began no reply and was billed nothing."""
    report = load_report()
    sonnet = {"model": "claude-sonnet-5-5", "rewards": rewards_of(1.0, 1.0)}
    forced = {"stop": "forced_final", "forced_by": "deadline"}
    job = tmp_path / "jobs" / "atlas-rate-limited"
    write_trial(job, "t1__a", atlas=atlas_block(turned_away_turns=1, **forced), **sonnet)
    write_trial(job, "t2__b", atlas=atlas_block(turned_away_turns=1, **forced), **sonnet)
    write_trial(job, "t3__c", atlas=atlas_block(), **sonnet)
    # A trial from before the key was recorded reads as 0, in the line and in the CSV.
    old = {key: value for key, value in atlas_block(**forced).items() if key != "turned_away_turns"}
    write_trial(job, "t4__d", atlas=old | {"timed_out_turns": 1}, **sonnet)
    write_trial(job, "t5__e", model="claude-sonnet-5-5", atlas=None, rewards=rewards_of(0.1, 0.0))
    out = tmp_path / "trials.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    line = (
        "Acting turns dropped: 1 in 1 trial ran out of time, 2 in 2 trials were told by the provider to "
        "wait. Only a turn that ran out of time was billed, and that bill is not in the solver spend."
    )
    assert printed.count("Acting turns dropped") == 1 and line in printed.splitlines()
    assert printed.index(line) > printed.rindex("|")  # under the table
    with out.open(encoding="utf-8", newline="") as handle:
        by_trial = {row["trial"]: row for row in csv.DictReader(handle)}
    counts = {name: (row["timed_out_turns"], row["turned_away_turns"]) for name, row in by_trial.items()}
    assert counts == {
        "t1__a": ("0", "1"),
        "t2__b": ("0", "1"),
        "t3__c": ("0", "0"),
        "t4__d": ("1", "0"),
        "t5__e": ("", ""),  # not an atlas trial: no count
    }

    # Only turned-away turns: nothing ran out of time, and the line still says whose bill is missing.
    for name in ("t4__d", "t5__e"):
        shutil.rmtree(job / name)
    assert report.main([str(job)]) == 0
    assert (
        "Acting turns dropped: none ran out of time, 2 in 2 trials were told by the provider to wait. "
        "Only a turn that ran out of time was billed"
    ) in capsys.readouterr().out
    assert report.dropped_line([{"timed_out_turns": 0, "turned_away_turns": None}]) is None
    # One turn reads right too: "1 in 1 trial was told", not "were told".
    assert report.dropped_line([{"timed_out_turns": 0, "turned_away_turns": 1}]) == (
        "Acting turns dropped: none ran out of time, 1 in 1 trial was told by the provider to wait. Only a "
        "turn that ran out of time was billed, and that bill is not in the solver spend."
    )
    one_each = [
        {"timed_out_turns": 1, "turned_away_turns": 0},
        {"timed_out_turns": None, "turned_away_turns": 1},
    ]
    assert report.dropped_line(one_each).startswith(
        "Acting turns dropped: 1 in 1 trial ran out of time, 1 in 1 trial was told by the provider to wait."
    )
    two_in_one = [{"timed_out_turns": 0, "turned_away_turns": 2}]
    assert "none ran out of time, 2 in 1 trial were told by the provider" in report.dropped_line(two_in_one)


def test_the_job_report_flags_trials_that_ran_on_different_builds_of_the_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two builds from the same source files have one `index_id`: the folder's name and the schema version
    are what tells a trial on one from a trial on the other."""
    report = load_report()
    sonnet = {"model": "claude-sonnet-5-5", "rewards": rewards_of(1.0, 1.0)}
    mixed = tmp_path / "jobs" / "atlas-mixed"
    for name in ("t1__a", "t2__b", "t3__c"):
        write_trial(mixed, name, atlas=atlas_block(), **sonnet)
    for name in ("t4__d", "t5__e"):
        write_trial(mixed, name, atlas=atlas_block(index="p2c_v2_r2", schema_version="2"), **sonnet)
    # A trial that ended before its loop began recorded no block: it opened no index and is not counted,
    # though its job config names one.
    write_trial(
        mixed,
        "t6__f",
        model="claude-sonnet-5-5",
        atlas=None,
        rewards=None,
        exception="AtlasHarnessError",
        job_profile={"name": "poc-none", "index": "/data/atlas/p2c_v2_r1", "index_id": "abc123"},
    )
    out = tmp_path / "mixed.csv"
    assert report.main([str(mixed), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("MIXED atlas indexes") == 1 and "Atlas index:" not in printed
    assert (
        "MIXED atlas indexes, the trials are not comparable as one group: "
        "3 trials on p2c_v2_r3 (index_id abc123, schema 3); "
        "2 trials on p2c_v2_r2 (index_id abc123, schema 2)."
    ) in printed
    assert "Across these jobs" not in printed  # one job: its own line says it
    with out.open(encoding="utf-8", newline="") as handle:
        by_trial = {line["trial"]: line for line in csv.DictReader(handle)}
    assert (by_trial["t4__d"]["index"], by_trial["t4__d"]["schema_version"]) == ("p2c_v2_r2", "2")
    # The folder's name only, from the job config, for the trial that recorded nothing.
    assert (by_trial["t6__f"]["index"], by_trial["t6__f"]["index_id"]) == ("p2c_v2_r1", "abc123")
    assert by_trial["t6__f"]["schema_version"] == ""

    # A job from before the two fields were recorded: the name comes from its job config, the schema
    # version is said to be unknown, and no trial of it disagrees with another.
    before = tmp_path / "jobs" / "atlas-before"
    old = {key: value for key, value in atlas_block().items() if key not in ("index", "schema_version")}
    job_profile = {"name": "poc-none", "index": "/data/atlas/p2c_v2_r2", "index_id": "abc123"}
    for name in ("t1__a", "t2__b"):
        write_trial(before, name, atlas=old, job_profile=job_profile, **sonnet)
    baseline = tmp_path / "jobs" / "single-shot"
    write_trial(baseline, "t1__a", model="claude-sonnet-5-5", atlas=None, rewards=rewards_of(0.1, 0.0))
    assert report.main([str(before), str(baseline)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("Atlas index: p2c_v2_r2 (index_id abc123, schema not recorded).") == 1
    assert "/data/atlas" not in printed and "MIXED" not in printed and "Across these jobs" not in printed
    assert "Atlas index" not in printed[printed.index("## " + str(baseline)) :]  # no atlas trial, no line

    # Two jobs that each ran on one index, but not on the same one, given together.
    r3 = tmp_path / "jobs" / "atlas-r3"
    write_trial(r3, "t1__a", atlas=atlas_block(), **sonnet)
    assert report.main([str(before), str(r3)]) == 0
    printed = capsys.readouterr().out
    assert printed.count("Atlas index:") == 2 and printed.count("MIXED atlas indexes") == 1
    assert printed.rstrip().splitlines()[-1] == (
        "Across these jobs: MIXED atlas indexes, the trials are not comparable as one group: "
        "2 trials on p2c_v2_r2 (index_id abc123, schema not recorded); "
        "1 trial on p2c_v2_r3 (index_id abc123, schema 3)."
    )


def test_the_job_report_shows_no_count_for_a_counter_the_trials_did_not_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job run before a counter existed has no number for it: the cell is `-`, not `0 of n`, which
    would read as "looked and found none". Trials that did record it are counted among themselves."""
    report = load_report()
    old = {key: value for key, value in atlas_block().items() if key != "own_paper_end_states_named"}
    # Older still: before experiments and end states were counted. It did return records of the paper.
    older = {key: value for key, value in old.items() if key != "own_paper_end_states"}
    older = {key: value for key, value in older.items() if key != "own_paper_experiments"}
    older["own_paper_records"] = 2
    job = tmp_path / "jobs" / "atlas-before"
    write_trial(job, "t1__a", model="claude-sonnet-5-5", atlas=old, rewards=rewards_of(1.0, 1.0))
    write_trial(job, "t2__b", model="claude-sonnet-5-5", atlas=older, rewards=rewards_of(1.0, 1.0))
    out = tmp_path / "before.csv"
    assert report.main([str(job), "--csv", str(out)]) == 0
    [row] = report_rows(capsys.readouterr().out)
    # A trial that recorded one of a cell's two counters is counted by that one.
    assert (row["Own paper"], row["Own end states"], row["Named end states"]) == ("1 of 2", "0 of 1", "-")
    with out.open(encoding="utf-8", newline="") as handle:
        assert [line["own_paper_end_states_named"] for line in csv.DictReader(handle)] == ["", ""]

    # Two trials of the same model run since, one of which was shown such a name.
    for name, named in (("t3__c", 0), ("t4__d", 3)):
        block = atlas_block(own_paper_experiments=named, own_paper_end_states_named=named)
        write_trial(job, name, model="claude-sonnet-5-5", atlas=block, rewards=rewards_of(1.0, 1.0))
    assert report.main([str(job)]) == 0
    [row] = report_rows(capsys.readouterr().out)
    assert (row["Own paper"], row["Own end states"], row["Named end states"]) == (
        "2 of 4",
        "0 of 3",
        "1 of 2",
    )
