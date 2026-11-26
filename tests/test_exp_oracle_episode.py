"""The experiment oracle's loop (exp_oracle/episode.py) with a scripted model and a stand-in toolbox.

Run with `uv run pytest tests/test_exp_oracle_episode.py -q`.

`Script` stands in for `llm.complete` as in tests/test_atlas_episode.py. `FakeToolbox` implements the
interface of `exp_oracle.tools.OracleToolbox` that the loop uses (guide, specs, call -> OracleResult,
calls_left, replies_left, counters, log, submitted, answer_schema), so these tests do not depend on the
real toolbox; one test at the end runs the real one on the mini atlas, when it can be imported.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import pytest
from atlas_fixtures import PAPER_SUFFIX, mini_index
from test_llm import FakeChat, use
from test_llm_vllm import local_reply

from p2c_task_re import llm
from p2c_task_re.atlas.episode import FINAL_MARGIN_SEC, MAX_LOST_CALLS, NOT_RUN, Step
from p2c_task_re.atlas.view import TaskRef
from p2c_task_re.exp_oracle.config import OracleProfile
from p2c_task_re.exp_oracle.episode import (
    FINAL_NOTES,
    NUDGE,
    OracleEpisode,
    answer_problems,
    envelope_of,
    envelope_schema,
    extract_envelope,
    run_oracle_episode,
)
from p2c_task_re.exp_oracle.errors import OracleHarnessError
from p2c_task_re.families import answer_fields_schema
from p2c_task_re.llm import Completion, Price, RoleSpec, ToolCall, ToolSpec

INSTRUCTION = "## Question\n\nWhat does JQ1 do to BRD2 in AsPC-1 cells?\n\n## Answer format\n\nOne JSON.\n"
SCHEMA = answer_fields_schema("F1", {"markers": ["BRD2", "MYC"], "classes": ["up", "down", "unchanged"]})
ANSWER = {"markers": {"BRD2": "up", "MYC": "down"}}
ENVELOPE = {"answer": ANSWER, "rationale": "R10535 shows MYC down."}
SPEC = RoleSpec(provider="anthropic", model="claude-sonnet-5-5", price_per_mtok=Price(input=2.0, output=10.0))
VLLM = RoleSpec(provider="vllm", model="Qwen/Qwen3.8-27B", effort="xhigh")
FAR = 1_000_000.0
GUIDE = "You can run experiments through an experiment oracle before you answer."


def profile_of(**budgets: Any) -> OracleProfile:
    answer = budgets.pop("answer", {})
    leakage = budgets.pop("leakage", {})
    return OracleProfile.model_validate(
        {"name": "test", "index": str(mini_index()), "leakage": leakage, "budgets": budgets, "answer": answer}
    )


# ------------------------------------------------------------------------------- the stand-ins


@dataclass
class FakeResult:
    """What OracleToolbox.call returns."""

    observation: dict
    text: str
    log: dict
    submitted: dict | None = None


class FakeView:
    def __init__(self, task: TaskRef) -> None:
        self.task = task

    def describe(self) -> dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "paper_id": self.task.paper_id,
            "rules": ["source_paper"],
            "own_papers": 1,
            "hidden_papers": 1,
            "hidden_end_state_experiments": 0,
            "hidden_records": 12,
            "outcomes": "revealable",
            "end_state_experiments": "show",
            "notes": [],
        }


def _spec(name: str) -> ToolSpec:
    return ToolSpec(
        name=name, description=f"the {name} tool", parameters={"type": "object", "properties": {}}
    )


class FakeToolbox:
    """The OracleToolbox interface: query and open cost 1, submit is free and validated against the schema,
    and the `max_invalid`-th invalid answer after the first ones is taken as it is."""

    def __init__(
        self,
        answer_schema: dict | None = SCHEMA,
        *,
        max_calls: int = 6,
        max_invalid: int = 2,
        task: TaskRef | None = None,
        fault_on: str | None = None,
    ) -> None:
        self.answer_schema = answer_schema
        self.calls_left = max_calls
        self.replies_left = 0
        self.max_invalid = max_invalid
        self.log: list[dict] = []
        self.submitted: dict | None = None
        self.invalid = 0
        self.errors: dict[str, int] = {}
        self.replies_left_seen: list[int] = []
        self.view = FakeView(task or TaskRef("task-1", PAPER_SUFFIX[1]))
        self.fault_on = fault_on

    def guide(self) -> str:
        return GUIDE

    def specs(self) -> list[ToolSpec]:
        return [_spec("query_experiment"), _spec("open_experiment"), _spec("submit_answer")]

    def counters(self) -> dict[str, Any]:
        return {
            "calls": len(self.log),
            "charged": sum(line["charged"] for line in self.log),
            "queries": sum(line["action"] == "query_experiment" for line in self.log),
            "opens": sum(line["action"] == "open_experiment" for line in self.log),
            "errors": dict(self.errors),
            "invalid_answers": self.invalid,
            "labels": {"related": sum(line["action"] == "query_experiment" for line in self.log)},
            "relaxed": 0,
            "own_paper_records": 0,
            "own_paper_experiments": 0,
        }

    def call(self, name: str, arguments: dict[str, Any]) -> FakeResult:
        if name == self.fault_on:
            raise OracleHarnessError("the audit found a row of the question's own paper")
        self.replies_left_seen.append(self.replies_left)
        submitted, error, charged = None, None, 0
        if name == "submit_answer":
            answer = arguments.get("answer")
            problems = answer_problems(answer, self.answer_schema or {"type": "object"})
            if problems and self.invalid < self.max_invalid:
                self.invalid += 1
                error = "invalid_answer"
                observation: dict[str, Any] = {"error": {"code": error, "message": "; ".join(problems)}}
            else:
                submitted = {"answer": answer, "rationale": arguments.get("rationale", "")}
                self.submitted = submitted
                observation = {"submitted": True}
        elif name in ("query_experiment", "open_experiment"):
            if self.calls_left <= 0:
                error = "budget_exhausted"
                observation = {"error": {"code": error, "message": "no calls left"}}
            else:
                self.calls_left -= 1
                charged = 1
                observation = {"matches": [{"record": "R10535", "overall": "related"}]}
        else:
            error = "bad_argument"
            observation = {"error": {"code": error, "message": f"no tool {name}"}}
        if error:
            self.errors[error] = self.errors.get(error, 0) + 1
        observation["budget"] = {"calls_left": self.calls_left, "replies_left": self.replies_left}
        log = {"seq": len(self.log) + 1, "action": name, "charged": charged, "error": error}
        self.log.append(log)
        return FakeResult(observation, json.dumps(observation), log, submitted)


def call(name: str, arguments: dict[str, Any], call_id: str, *, error: str | None = None) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, arguments_error=error)


def query(call_id: str) -> ToolCall:
    return call("query_experiment", {"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"]}, call_id)


def submit(call_id: str, envelope: dict | None = None) -> ToolCall:
    return call("submit_answer", envelope or ENVELOPE, call_id)


def reply(
    text: str = "",
    calls: tuple[ToolCall, ...] = (),
    *,
    stop: str | None = None,
    refusal: bool = False,
    parsed: dict | None = None,
    tokens: tuple[int, int] = (1000, 100),
    cost: float | None = 0.003,
) -> Completion:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in calls]
    return Completion(
        text=text,
        parsed=parsed,
        refusal=refusal,
        refusal_category="bio" if refusal else None,
        model="claude-sonnet-5-5",
        fallback_used=False,
        stop_reason=stop or ("refusal" if refusal else "tool_use" if calls else "end_turn"),
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        cost_usd=cost,
        latency_s=0.5,
        tool_calls=list(calls),
        assistant_turn=[{"role": "assistant", "content": blocks}] if blocks else [],
    )


class Script:
    """Stands in for llm.complete: records every request, answers with the next scripted reply (a
    Completion, an exception, or a function of the request)."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def complete(self, spec: RoleSpec, messages: str | list[dict], **kwargs: Any) -> Completion:
        request = {"spec": spec, "messages": copy.deepcopy(messages), **kwargs}
        self.requests.append(request)
        assert self.replies, "the loop asked for more replies than the script holds"
        answer = self.replies.pop(0)
        if callable(answer):
            answer = answer(request)
        if isinstance(answer, Exception):
            raise answer
        return answer


def run(
    script: Script,
    profile: OracleProfile | None = None,
    *,
    toolbox: FakeToolbox | None = None,
    spec: RoleSpec = SPEC,
    **kwargs: Any,
) -> OracleEpisode:
    profile = profile or profile_of()
    kwargs.setdefault("deadline", FAR)
    return run_oracle_episode(
        spec,
        INSTRUCTION,
        toolbox or FakeToolbox(),
        profile,
        complete=script.complete,
        clock=kwargs.pop("clock", lambda: 0.0),
        **kwargs,
    )


def fenced(value: Any) -> str:
    return f"Here is my answer.\n\n```json\n{json.dumps(value)}\n```\n"


def user_texts(request: dict[str, Any]) -> list[str]:
    return [
        m["content"] for m in request["messages"] if m["role"] == "user" and isinstance(m["content"], str)
    ]


# ------------------------------------------------------------------------------- submit_answer


def test_a_submitted_answer_ends_the_episode_and_the_calls_after_it_do_not_run() -> None:
    toolbox = FakeToolbox()
    script = Script(
        reply("Asking the oracle.", (query("c1"),)),
        reply("", (query("c2"), submit("c3"), query("c4"))),
    )
    seen: list[Step] = []
    episode = run(script, toolbox=toolbox, on_step=seen.append)

    assert (episode.stop, episode.forced_by, episode.answer_source, episode.turns) == (
        "submitted",
        None,
        "submit_answer",
        2,
    )
    assert episode.envelope == ENVELOPE and json.loads(episode.answer_text) == ENVELOPE
    assert seen == episode.steps
    last = episode.steps[-1].actions
    assert [(a.call_id, a.ran, a.error) for a in last] == [
        ("c2", True, None),
        ("c3", True, None),
        ("c4", False, NOT_RUN),
    ]
    assert episode.calls_not_run == 1 and toolbox.calls_left == 4
    for request in script.requests:
        assert request["system"] == GUIDE and request["role"] == "solver"
        assert request["messages"][0] == {"role": "user", "content": INSTRUCTION}
        assert request["tools"] == toolbox.specs() and request["tool_choice"] == "auto"
        assert request.get("schema") is None
    # The second request carries the first reply and its observation.
    second = script.requests[1]["messages"]
    assert second[1]["role"] == "assistant" and second[2]["content"][0]["tool_use_id"] == "c1"
    assert episode.actions == toolbox.log and episode.counters["calls"] == 3
    assert (episode.input_tokens, episode.output_tokens, episode.latency_s) == (2000, 200, 1.0)
    assert episode.cost_usd == pytest.approx(0.006)


def test_every_observation_shows_the_replies_left_after_its_turn() -> None:
    toolbox = FakeToolbox()
    script = Script(
        reply("", (query("c1"),)), reply("", (query("c2"), query("c3"))), reply("", (submit("c4"),))
    )
    episode = run(script, profile_of(max_turns=10), toolbox=toolbox)
    assert toolbox.replies_left_seen == [9, 8, 8, 7]
    budgets = [json.loads(a.observation)["budget"] for step in episode.steps for a in step.actions]
    assert budgets == [
        {"calls_left": 5, "replies_left": 9},
        {"calls_left": 4, "replies_left": 8},
        {"calls_left": 3, "replies_left": 8},
        {"calls_left": 3, "replies_left": 7},
    ]


def test_an_invalid_answer_is_sent_back_and_the_episode_goes_on() -> None:
    toolbox = FakeToolbox()
    wrong = {"answer": {"markers": {"BRD2": "sideways"}}, "rationale": "?"}
    script = Script(reply("", (submit("c1", wrong),)), reply("", (submit("c2"),)))
    episode = run(script, toolbox=toolbox)
    first = json.loads(episode.steps[0].actions[0].observation)
    assert (
        first["error"]["code"] == "invalid_answer" and episode.steps[0].actions[0].error == "invalid_answer"
    )
    assert (episode.stop, episode.invalid_answers, episode.envelope) == ("submitted", 1, ENVELOPE)
    # The refusal went back to the model as a failed tool result.
    [result] = [
        b
        for m in script.requests[1]["messages"]
        if isinstance(m["content"], list)
        for b in m["content"]
        if b.get("type") == "tool_result"
    ]
    assert result["tool_use_id"] == "c1" and result["is_error"] is True


def test_unreadable_arguments_are_answered_with_bad_argument_and_the_budget() -> None:
    toolbox = FakeToolbox()
    broken = call("query_experiment", {}, "c1", error="the arguments are not a JSON object")
    episode = run(Script(reply("", (broken,)), reply("", (submit("c2"),))), toolbox=toolbox)
    action = episode.steps[0].actions[0]
    observation = json.loads(action.observation)
    assert (action.ran, action.error) == (False, "bad_argument")
    assert observation["budget"] == {"calls_left": 6, "replies_left": 9}
    assert (
        "write the arguments again" in observation["error"]["message"]
        and toolbox.log[0]["action"] == "submit_answer"
    )


def test_a_harness_fault_inside_a_call_is_raised() -> None:
    with pytest.raises(OracleHarnessError, match="own paper"):
        run(Script(reply("", (query("c1"),))), toolbox=FakeToolbox(fault_on="query_experiment"))


# ------------------------------------------------------------------------------ answered by JSON


def test_a_reply_without_a_call_that_holds_a_valid_envelope_is_the_answer() -> None:
    other = {"answer": {"markers": {"BRD2": "down", "MYC": "down"}}, "rationale": "draft"}
    text = f"A draft: {json.dumps(other)}\nOn reflection:{fenced(ENVELOPE)}"
    episode = run(Script(reply("", (query("c1"),)), reply(text)))
    assert (episode.stop, episode.answer_source, episode.forced_by) == ("answered", "reply_json", None)
    assert episode.envelope == ENVELOPE  # the last one
    assert json.loads(episode.answer_text) == ENVELOPE and episode.nudges == 0


def test_a_reply_without_a_call_or_a_valid_answer_is_nudged_once() -> None:
    script = Script(reply("I think BRD2 goes up."), reply(fenced(ENVELOPE)))
    episode = run(script)
    assert (episode.stop, episode.answer_source, episode.nudges) == ("answered", "reply_json", 1)
    second = script.requests[1]
    assert second["messages"][-1] == {"role": "user", "content": NUDGE}
    assert second["messages"][-2]["role"] == "assistant"  # the text reply stays in the history
    assert second["tools"] and second["tool_choice"] == "auto"
    assert episode.steps[1].note == NUDGE and episode.steps[0].note is None


def test_with_no_nudge_left_the_last_call_is_forced() -> None:
    wrong = {"answer": {"markers": {"BRD2": "sideways"}}, "rationale": "?"}
    script = Script(
        reply("Hmm."),
        reply(f"still thinking {json.dumps(wrong)}"),  # an envelope that does not validate
        reply(json.dumps(ENVELOPE), parsed=ENVELOPE),
    )
    episode = run(script)
    assert (episode.stop, episode.forced_by, episode.answer_source) == (
        "forced_final",
        "nudges",
        "forced_schema",
    )
    assert episode.nudges == 1 and episode.envelope == ENVELOPE
    last = script.requests[2]
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES["nudges"]}
    assert last["tool_choice"] == "none" and last["schema"] == envelope_schema(SCHEMA)


def test_a_nudge_that_a_safety_stop_keeps_from_being_sent_is_not_counted() -> None:
    # The reply without a call earns a nudge, but its tokens force the next call, which carries only the
    # final note: no NUDGE was sent.
    script = Script(reply("Hmm.", tokens=(700_000, 10)), reply(json.dumps(ENVELOPE), parsed=ENVELOPE))
    episode = run(script)
    assert episode.forced_by == "max_total_tokens"
    assert NUDGE not in user_texts(script.requests[1])
    assert episode.nudges == 0 == sum(step.note == NUDGE for step in episode.steps)


def test_no_nudge_is_sent_when_the_next_reply_is_the_last() -> None:
    script = Script(reply("", (query("c1"),)), reply("Hmm."), reply(json.dumps(ENVELOPE), parsed=ENVELOPE))
    episode = run(script, profile_of(max_turns=3))
    assert (episode.forced_by, episode.nudges) == ("max_turns", 0)
    assert user_texts(script.requests[2])[-1] == FINAL_NOTES["max_turns"]
    assert NUDGE not in user_texts(script.requests[2])


# ----------------------------------------------------------------------------------- forced final


def test_the_last_reply_is_forced_with_the_envelope_schema_and_its_parsed_object_is_the_answer() -> None:
    toolbox = FakeToolbox()
    script = Script(reply("", (query("c1"),)), reply(json.dumps(ENVELOPE), parsed=ENVELOPE))
    episode = run(script, profile_of(max_turns=2), toolbox=toolbox)
    assert (episode.stop, episode.forced_by, episode.answer_source) == (
        "forced_final",
        "max_turns",
        "forced_schema",
    )
    final = script.requests[1]
    assert final["schema"] == {
        "type": "object",
        "properties": {"answer": SCHEMA, "rationale": {"type": "string"}},
        "required": ["answer", "rationale"],
        "additionalProperties": False,
    }
    assert final["tool_choice"] == "none" and final["tools"] == toolbox.specs()
    assert final["messages"][-1] == {"role": "user", "content": FINAL_NOTES["max_turns"]}
    assert (
        "tools are off" in FINAL_NOTES["max_turns"] and "only the answer object" in FINAL_NOTES["max_turns"]
    )
    assert final["timeout_s"] == FAR + FINAL_MARGIN_SEC
    step = episode.steps[-1]
    assert (step.forced_by, step.note, step.turn) == ("max_turns", FINAL_NOTES["max_turns"], 2)
    assert toolbox.replies_left == 0


def test_a_forced_reply_without_a_parsed_object_is_read_from_its_text() -> None:
    episode = run(Script(reply(fenced(ENVELOPE))), profile_of(max_turns=1))
    assert (episode.stop, episode.answer_source, episode.envelope) == (
        "forced_final",
        "forced_extract",
        ENVELOPE,
    )
    assert episode.turns == 1


def test_a_failed_structured_call_is_made_again_without_a_schema_at_effort_none_on_vllm() -> None:
    script = Script(llm.LLMError("json_schema is not supported"), reply(fenced(ENVELOPE)))
    episode = run(script, profile_of(max_turns=1), spec=VLLM)
    first, second = script.requests
    assert first["schema"] is not None and first["spec"].effort == "xhigh"
    assert second["schema"] is None and second["spec"].effort == "none" and second["tool_choice"] == "none"
    assert second["messages"] == first["messages"]
    assert (episode.answer_source, episode.stop, episode.turns) == ("forced_retry", "forced_final", 1)
    assert episode.steps[0].note == FINAL_NOTES["max_turns"] and episode.steps[0].completion.text


def test_an_unreadable_forced_reply_is_asked_again_at_the_same_effort_on_other_providers() -> None:
    script = Script(reply("I cannot decide.", parsed=None), reply(fenced(ENVELOPE)))
    episode = run(script, profile_of(max_turns=1))
    first, second = script.requests
    assert second["spec"] == SPEC and second["schema"] is None and second["tag"] == "turn-2-retry"
    assert (episode.answer_source, episode.turns) == ("forced_retry", 2)
    assert (episode.steps[0].note, episode.steps[1].note) == (FINAL_NOTES["max_turns"], None)
    assert [s.forced_by for s in episode.steps] == ["max_turns", "max_turns"]


def test_when_nothing_parses_the_raw_last_text_is_the_answer() -> None:
    script = Script(reply("no idea", parsed=None), reply("still no idea"))
    episode = run(script, profile_of(max_turns=1))
    assert (episode.answer_source, episode.envelope, episode.answer_text) == ("raw", None, "still no idea")


def test_a_failed_retry_keeps_the_first_forced_text_and_a_second_failure_is_raised() -> None:
    episode = run(Script(reply("no idea"), llm.LLMError("down")), profile_of(max_turns=1))
    assert (episode.answer_source, episode.answer_text) == ("raw", "no idea")
    with pytest.raises(llm.LLMError, match="down again"):
        run(Script(llm.LLMError("down"), llm.LLMError("down again")), profile_of(max_turns=1))


def test_a_forced_call_out_of_time_is_raised() -> None:
    with pytest.raises(llm.LLMTimeout):
        run(Script(llm.LLMTimeout("no reply")), profile_of(max_turns=1))


def test_the_envelope_schema_without_a_task_schema_takes_any_object() -> None:
    episode = run(
        Script(reply(fenced({"answer": {"anything": 1}}))), profile_of(max_turns=1), toolbox=FakeToolbox(None)
    )
    assert episode.envelope == {"answer": {"anything": 1}, "rationale": ""}
    assert envelope_schema(None)["properties"]["answer"] == {"type": "object"}


class BoundedChat(FakeChat):
    """FakeChat for a call given `timeout_s`, which llm.py makes through `with_options`."""

    def with_options(self, **options: Any) -> BoundedChat:
        return self


def test_the_forced_final_on_vllm_sends_a_json_schema_and_no_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """One layer down: the real llm.complete builds the vLLM request of the forced call."""
    client = use(monkeypatch, "vllm", BoundedChat(local_reply(json.dumps(ENVELOPE))))
    toolbox = FakeToolbox()
    episode = run_oracle_episode(
        VLLM.model_copy(update={"price_per_mtok": Price(input=0.0, output=0.0)}),
        INSTRUCTION,
        toolbox,
        profile_of(max_turns=1),
        deadline=FAR,
        clock=lambda: 0.0,
    )
    (kwargs,) = client.calls
    assert "tools" not in kwargs and "tool_choice" not in kwargs
    assert kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": envelope_schema(SCHEMA), "strict": True},
    }
    assert kwargs["messages"][0] == {"role": "system", "content": GUIDE}
    assert (episode.answer_source, episode.envelope) == ("forced_schema", ENVELOPE)


# --------------------------------------------------------------------------- cut off, lost calls


def test_a_reply_cut_off_with_calls_is_dropped_and_forces_the_last_call() -> None:
    toolbox = FakeToolbox()
    script = Script(
        reply("", (query("c1"),), stop="max_tokens"),
        reply(json.dumps(ENVELOPE), parsed=ENVELOPE),
    )
    episode = run(script, toolbox=toolbox)
    cut = episode.steps[0]
    assert (cut.kept, [a.ran for a in cut.actions]) == (False, [False]) and toolbox.log == []
    assert (episode.forced_by, episode.stop) == ("cut_off", "forced_final")
    final = script.requests[1]["messages"]
    assert final == [
        {"role": "user", "content": INSTRUCTION},
        {"role": "user", "content": FINAL_NOTES["cut_off"]},
    ]


def test_a_cut_off_forced_reply_ends_as_cut_off() -> None:
    episode = run(Script(reply(fenced(ENVELOPE), stop="max_tokens")), profile_of(max_turns=1))
    assert (episode.stop, episode.answer_source) == ("cut_off", "forced_extract")


def test_a_lost_call_is_asked_for_again_and_too_many_force_the_last_call() -> None:
    lost = reply("I will call the tool.", stop="tool_use")
    episode = run(Script(lost, reply("", (submit("c1"),))))
    assert episode.steps[0].lost_call and not episode.steps[0].kept and episode.stop == "submitted"

    script = Script(*[lost] * (MAX_LOST_CALLS + 1), reply(json.dumps(ENVELOPE), parsed=ENVELOPE))
    episode = run(script)
    assert (episode.forced_by, episode.lost_call_turns) == ("lost_call", MAX_LOST_CALLS + 1)
    assert all(r["messages"] == [{"role": "user", "content": INSTRUCTION}] for r in script.requests[:-1])


# ----------------------------------------------------------------------------- other stops, time


def test_a_refusal_ends_the_episode_with_its_text() -> None:
    episode = run(Script(reply("I cannot help with that.", refusal=True)))
    assert (episode.stop, episode.answer_source, episode.answer_text) == (
        "refusal",
        "raw",
        "I cannot help with that.",
    )


def test_the_safety_stops_force_the_last_call() -> None:
    big = reply("", (query("c1"),), tokens=(700_000, 10))
    episode = run(Script(big, reply(fenced(ENVELOPE))))
    assert episode.forced_by == "max_total_tokens"
    pricey = reply("", (query("c1"),), cost=6.0)
    assert run(Script(pricey, reply(fenced(ENVELOPE)))).forced_by == "max_usd"
    # Less than MIN_TURN_SEC of acting time left: the first call is already the forced one.
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=600)
    episode = run(Script(reply(fenced(ENVELOPE))), profile, deadline=1000.0, clock=lambda: 380.0)
    assert episode.forced_by == "deadline" and episode.turns == 1


def test_an_acting_turn_out_of_time_is_dropped_and_the_next_call_is_forced() -> None:
    script = Script(llm.LLMTimeout("slow"), reply(json.dumps(ENVELOPE), parsed=ENVELOPE))
    episode = run(script)
    assert episode.steps[0].timed_out and episode.timed_out_turns == 1
    assert (episode.forced_by, episode.answer_source) == ("deadline", "forced_schema")
    # The acting turn had the acting time, the forced one the deadline plus the margin.
    assert script.requests[0]["timeout_s"] == FAR - 600
    assert script.requests[1]["timeout_s"] == FAR + FINAL_MARGIN_SEC


def test_a_long_wait_on_an_acting_turn_is_raised() -> None:
    with pytest.raises(llm.RetryAfterTooLong):
        run(Script(llm.RetryAfterTooLong("quota", retry_after_s=86_400.0, left_s=10.0)))


def test_a_cancelled_episode_makes_no_further_call() -> None:
    from p2c_task_re.atlas.episode import EpisodeCancelled

    stop = iter([False, False, True])
    with pytest.raises(EpisodeCancelled):
        run(Script(reply("", (query("c1"),)), reply("unused")), cancelled=lambda: next(stop, True))


# ------------------------------------------------------------------------- the trajectory renders


def test_the_atlas_trajectory_renders_an_oracle_episode() -> None:
    pytest.importorskip("harbor")
    from p2c_task_re.harbor_atlas_agent import trajectory_of

    toolbox = FakeToolbox()
    script = Script(reply("Hmm."), reply("", (query("c1"), submit("c2"), query("c3"))))
    episode = run(script, toolbox=toolbox)
    trajectory = trajectory_of(
        INSTRUCTION,
        episode.steps,
        SPEC,
        guide=GUIDE,
        profile_line="[not sent to the model] oracle profile test",
        tools=toolbox.specs(),
        started="2026-11-23T00:00:00+00:00",
        agent="p2c-exp-oracle",
        version="0",
        model_name="claude-sonnet-5-5",
    )
    sources = [step.source for step in trajectory.steps]
    assert sources == ["system", "user", "agent", "user", "agent"]
    assert trajectory.steps[3].message == NUDGE and trajectory.steps[3].extra["harness_note"] is True
    results = trajectory.steps[4].observation.results
    assert [r.extra["ran"] for r in results] == [True, True, False]
    assert results[2].content == "[not run: this reply ended the episode]"


# ------------------------------------------------------------------------ envelopes and the schema


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (json.dumps(ENVELOPE), ENVELOPE),
        (fenced(ENVELOPE), ENVELOPE),
        ("prose {not json} then " + json.dumps(ENVELOPE) + " and after", ENVELOPE),
        ('{"answer": {"markers": {"BRD2": "up", "MYC": "down"}}}', {"answer": ANSWER, "rationale": ""}),
        (
            'braces in strings: {"answer": {"markers": {"BRD2": "up", "MYC": "down"}}, '
            '"rationale": "a } b {"}',
            {"answer": ANSWER, "rationale": "a } b {"},
        ),
        ("no json at all", None),
        ('{"markers": {"BRD2": "up", "MYC": "down"}}', None),  # no answer key
        ('{"answer": {"markers": {"BRD2": "up"}}, "rationale": "x"}', None),  # MYC is missing
        ('{"answer": "up", "rationale": "x"}', None),  # not an object
        ('{"answer": {"markers": {"BRD2": "up", "MYC": "down"}}, "rationale": 3}', None),
        ("truncated " + json.dumps(ENVELOPE)[:-3], None),
    ],
)
def test_the_envelope_is_the_last_balanced_object_with_an_answer_that_validates(
    text: str, expected: Any
) -> None:
    assert extract_envelope(text, SCHEMA) == expected


def test_the_last_envelope_wins_even_when_it_does_not_validate() -> None:
    wrong = {"answer": {"markers": {"BRD2": "sideways"}}, "rationale": "?"}
    assert extract_envelope(json.dumps(ENVELOPE) + " " + json.dumps(wrong), SCHEMA) is None


def test_answer_problems_reads_the_subset_the_family_schemas_use() -> None:
    f3 = answer_fields_schema("F3", {"arms": ["A", "B", "C"]})
    assert answer_problems({"ranking": [["A"], ["B", "C"]]}, f3) == []
    assert answer_problems({"ranking": []}, f3) == ["answer.ranking needs at least 1 items"]
    assert answer_problems({"ranking": [["D"]]}, f3) == [
        "answer.ranking[0][0] must be one of ['A', 'B', 'C'], not 'D'"
    ]
    assert answer_problems({"ranking": [["A"]], "extra": 1}, f3) == [
        "answer.extra is not a key of the answer"
    ]
    assert answer_problems({}, f3) == ["answer.ranking is missing"]
    assert answer_problems([], f3) == ["answer must be of type object, not list"]
    assert answer_problems(True, {"type": "integer"}) and not answer_problems(3, {"type": "integer"})
    assert envelope_of({"answer": ANSWER, "rationale": "r", "extra": 1}, SCHEMA) == {
        "answer": ANSWER,
        "rationale": "r",
    }


# ------------------------------------------------------------- one run with the real toolbox, if built


def test_an_episode_runs_with_the_real_toolbox_on_the_mini_atlas() -> None:
    tools = pytest.importorskip("p2c_task_re.exp_oracle.tools")
    profile = profile_of(leakage={"rules": ["source_paper"]})
    toolbox = tools.open_toolbox(profile, TaskRef("task-1", PAPER_SUFFIX[1]), SCHEMA)
    script = Script(
        reply("", (call("query_experiment", {"agents": ["ZX-17"], "readouts": ["M3"]}, "c1"),)),
        reply("", (submit("c2"),)),
    )
    episode = run(script, profile, toolbox=toolbox)
    assert (episode.stop, episode.answer_source, episode.envelope) == ("submitted", "submit_answer", ENVELOPE)
    first = json.loads(episode.steps[0].actions[0].observation)
    assert first["budget"]["replies_left"] == profile.budgets.max_turns - 1
    assert script.requests[0]["system"] == toolbox.guide()
    assert [spec.name for spec in script.requests[0]["tools"]] == [
        "query_experiment",
        "open_experiment",
        "submit_answer",
    ]
