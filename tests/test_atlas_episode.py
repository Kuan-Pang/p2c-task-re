"""The atlas agent's loop (atlas/episode.py) on the synthetic mini atlas, with a scripted model.

Run with `uv run pytest tests/test_atlas_episode.py -q`.

`Script` stands in for `llm.complete`: it records every request (a copy of the history as it was sent) and
answers with the next scripted reply. The Toolbox is the real one over the mini index, so the observations
are real action results; no model is called and nothing under /lfs is read.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types import Message
from atlas_fixtures import PAPER_SUFFIX, mini_index, mini_store
from openai.types.chat import ChatCompletion
from openai.types.responses import Response

from p2c_task_re import llm
from p2c_task_re.atlas import config as atlas_config
from p2c_task_re.atlas import episode as episode_module
from p2c_task_re.atlas.config import MIN_TURN_SEC, AtlasProfile
from p2c_task_re.atlas.episode import (
    CLOSING_NOTE,
    FINAL_MARGIN_SEC,
    FINAL_NOTES,
    MAX_LOST_CALLS,
    NOT_RUN,
    TIMED_OUT,
    TURNED_AWAY,
    Episode,
    EpisodeCancelled,
    Step,
    run_episode,
)
from p2c_task_re.atlas.tools import FINAL_ANSWER, Toolbox
from p2c_task_re.atlas.view import TaskRef, View
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import Completion, Price, RoleSpec, ToolCall

INSTRUCTION = (
    "## Question\n\nWhat does compound ZX-17 do to ALPHA-1 cells?\n\n## Answer format\n\nOne JSON.\n"
)
ANSWER = '{"answer": {"choice": "marker M3 down"}, "rationale": "R1 says so."}'
TASK = TaskRef("task-1", PAPER_SUFFIX[1])
SPECS = {
    "anthropic": RoleSpec(
        provider="anthropic", model="claude-sonnet-5-5", price_per_mtok=Price(input=2.0, output=10.0)
    ),
    "openai": RoleSpec(provider="openai", model="gpt-6-luna"),
    "google": RoleSpec(provider="google", model="gemini-4-neon"),
}
SPEC = SPECS["anthropic"]
FAR = 1_000_000.0  # a deadline no test reaches


def profile_of(*, actions: dict[str, Any] | None = None, **budgets: Any) -> AtlasProfile:
    return AtlasProfile.model_validate(
        {"name": "test", "index": str(mini_index()), "actions": actions or {}, "budgets": budgets}
    )


def toolbox_of(profile: AtlasProfile, task: TaskRef = TASK) -> Toolbox:
    return Toolbox(View(mini_store(), profile, task), profile)


def call(name: str, arguments: dict[str, Any], call_id: str, *, error: str | None = None) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, arguments_error=error)


def search(call_id: str, query: str = "ZX-17") -> ToolCall:
    return call("search_evidence", {"query": query, "limit": 2}, call_id)


def reply(
    text: str = "",
    calls: tuple[ToolCall, ...] = (),
    *,
    stop: str | None = None,
    refusal: bool = False,
    tokens: tuple[int, int] = (1000, 100),
    cost: float | None = 0.003,
    cache: tuple[int | None, int | None] = (None, None),
) -> Completion:
    """A model reply. Its `assistant_turn` is an Anthropic-style assistant message naming the calls, so a
    test can find the turn in the history of the next request."""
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
        input_tokens=tokens[0],
        output_tokens=tokens[1],
        cost_usd=cost,
        latency_s=0.5,
        tool_calls=list(calls),
        assistant_turn=[{"role": "assistant", "content": blocks}] if blocks else [],
        cache_read_input_tokens=cache[0],
        cache_creation_input_tokens=cache[1],
    )


class Script:
    """Stands in for llm.complete. A scripted reply may be a Completion, an exception to raise, or a
    function of the request that returns one of the two."""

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
    profile: AtlasProfile | None = None,
    *,
    toolbox: Toolbox | None = None,
    spec: RoleSpec = SPEC,
    **kwargs: Any,
) -> Episode:
    profile = profile or profile_of()
    kwargs.setdefault("deadline", FAR)
    return run_episode(
        spec,
        INSTRUCTION,
        toolbox or toolbox_of(profile),
        profile,
        complete=script.complete,
        clock=kwargs.pop("clock", lambda: 0.0),
        **kwargs,
    )


def observations(episode: Episode) -> list[dict[str, Any]]:
    """Every observation the model was sent, in order, decoded."""
    return [json.loads(a.observation) for step in episode.steps for a in step.actions if a.observation]


def results_in(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The Anthropic tool_result blocks of a request's history, in order."""
    return [
        block
        for message in request["messages"]
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result"
    ]


# ------------------------------------------------------------------------------- a normal episode


def test_an_episode_runs_the_calls_and_ends_with_the_reply_that_makes_none() -> None:
    profile = profile_of()
    toolbox = toolbox_of(profile)
    script = Script(
        reply("Looking for the compound.", (search("c1"),)),
        reply("", (call("reveal_outcome", {"records": ["R1"]}, "c2"),)),
        reply(ANSWER),
    )
    seen: list[Step] = []
    episode = run(script, profile, toolbox=toolbox, on_step=seen.append)

    assert (episode.answer_text, episode.stop, episode.forced_by, episode.turns) == (
        ANSWER,
        "answered",
        None,
        3,
    )
    assert [step.turn for step in seen] == [1, 2, 3] and seen == episode.steps
    assert [len(step.actions) for step in seen] == [1, 1, 0]
    first, second, third = script.requests
    # The system message is the tool guide, the first user turn the instruction as given, on every call.
    for request in script.requests:
        assert request["system"] == toolbox.guide()
        assert request["messages"][0] == {"role": "user", "content": INSTRUCTION}
        assert request["tools"] == toolbox.specs() and request["tool_choice"] == "auto"
        assert request["role"] == "solver"
    assert [request["tag"] for request in script.requests] == ["turn-1", "turn-2", "turn-3"]
    assert len(first["messages"]) == 1
    # The second request holds the first reply as the provider wants it back, then one result per call.
    assert second["messages"][1]["content"][-1] == {
        "type": "tool_use",
        "id": "c1",
        "name": "search_evidence",
        "input": {"query": "ZX-17", "limit": 2},
    }
    [result] = results_in(second)
    assert result["tool_use_id"] == "c1" and "is_error" not in result
    observation = json.loads(result["content"])
    assert [hit["record"] for hit in observation["hits"]] and list(observation)[-1] == "budget"
    assert observation["budget"] == {"actions_left": 19, "reveals_left": 15}
    assert [r["tool_use_id"] for r in results_in(third)] == ["c1", "c2"]
    revealed = json.loads(results_in(third)[1]["content"])
    assert revealed["outcomes"][0]["record"] == "R1" and revealed["budget"]["reveals_left"] == 14

    # What the model was sent is what the Toolbox returned, and the episode carries the Toolbox's log.
    assert [a.observation for step in episode.steps for a in step.actions] == [
        json.dumps(entry, ensure_ascii=False, separators=(",", ":")) for entry in observations(episode)
    ]
    assert episode.actions == toolbox.log and [e["action"] for e in episode.actions] == [
        "search_evidence",
        "reveal_outcome",
    ]
    assert episode.steps[0].actions[0].log is toolbox.log[0]
    assert episode.counters == toolbox.counters()
    assert (episode.counters["actions"], episode.counters["reveals"]) == (2, 1)
    assert episode.counters["own_paper_outcomes"] == 1  # R1 is a record of the question's own paper
    assert (episode.input_tokens, episode.output_tokens) == (3000, 300)
    assert episode.cost_usd == pytest.approx(0.009) and episode.known_usd == pytest.approx(0.009)
    assert episode.latency_s == 1.5 and episode.calls_not_run == 0
    assert (episode.timed_out_turns, episode.cache_read_input_tokens) == (0, None)
    assert episode.cache_creation_input_tokens is None and not any(step.timed_out for step in seen)


@pytest.mark.parametrize("provider", sorted(SPECS))
def test_the_history_is_built_with_the_providers_helpers_and_never_by_provider(provider: str) -> None:
    spec = SPECS[provider]
    script = Script(reply("", (search("c1"), search("c2", "QR-5"))), reply(ANSWER))
    episode = run(script, spec=spec)
    assert episode.stop == "answered"
    history = script.requests[1]["messages"]
    texts = [action.observation for action in episode.steps[0].actions]
    calls = episode.steps[0].completion.tool_calls
    expected = [
        llm.user_message(spec, INSTRUCTION),
        *llm.assistant_history(spec, episode.steps[0].completion),
        *llm.tool_results(spec, list(zip(calls, texts, strict=True))),
    ]
    assert history == expected
    assert len(texts) == 2 and texts[0] != texts[1]


def test_several_calls_of_one_reply_run_in_order_and_each_is_charged() -> None:
    script = Script(
        reply("", (search("c1"), call("reveal_outcome", {"records": ["R1"]}, "c2"), search("c3", "QR-5"))),
        reply(ANSWER),
    )
    episode = run(script)
    assert [entry["action"] for entry in episode.actions] == [
        "search_evidence",
        "reveal_outcome",
        "search_evidence",
    ]
    assert [entry["budget"]["actions_left"] for entry in observations(episode)] == [19, 18, 17]
    assert [r["tool_use_id"] for r in results_in(script.requests[1])] == ["c1", "c2", "c3"]
    assert episode.turns == 2


def test_the_answer_is_the_reply_exactly_as_written() -> None:
    odd = "  ```json\n{'not': json}\n```\nand some prose after it \n\n"
    assert run(Script(reply(odd))).answer_text == odd
    empty = run(Script(reply("")))
    assert (empty.answer_text, empty.stop, empty.turns) == ("", "answered", 1)


def test_an_unknown_price_makes_the_total_cost_unknown() -> None:
    episode = run(Script(reply("", (search("c1"),), cost=0.004), reply(ANSWER, cost=None)))
    assert episode.cost_usd is None and episode.known_usd == pytest.approx(0.004)


# -------------------------------------------------------------------------- the Toolbox's budgets


def test_a_used_up_action_budget_is_answered_by_the_tools_and_does_not_force_the_end() -> None:
    script = Script(
        reply("", (search("c1"), search("c2", "QR-5"), search("c3", "GENEA"))),
        reply("", (search("c4"),)),
        reply(ANSWER),
    )
    episode = run(script, profile_of(max_actions=2))
    codes = [entry.get("error", {}).get("code") for entry in observations(episode)]
    assert codes == [None, None, "budget_exhausted", "budget_exhausted"]
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "auto"]
    assert (episode.stop, episode.forced_by, episode.turns) == ("answered", None, 3)
    assert episode.counters["actions"] == 2 and episode.counters["errors"] == {"budget_exhausted": 2}
    # An error result is flagged as one where the provider's format has a flag for it.
    assert [r.get("is_error", False) for r in results_in(script.requests[2])] == [False, False, True, True]


def test_a_used_up_reveal_budget_is_answered_by_the_tools_too() -> None:
    reveal = call("reveal_outcome", {"records": ["R1", "R2"]}, "c1")
    again = call("reveal_outcome", {"records": ["R3"]}, "c2")
    episode = run(Script(reply("", (reveal,)), reply("", (again,)), reply(ANSWER)), profile_of(max_reveals=1))
    first, second = observations(episode)
    assert [item["record"] for item in first["outcomes"]] == ["R1"]
    assert second["error"]["code"] == "reveals_exhausted"
    assert (episode.stop, episode.counters["reveals"]) == ("answered", 1)


# ---------------------------------------------------------------------------- the forced last call


def test_the_last_turn_is_forced_without_tools_when_the_turns_run_out() -> None:
    script = Script(
        reply("", (search("c1"),)),
        reply("", (search("c2", "QR-5"),)),
        reply(ANSWER),
    )
    episode = run(script, profile_of(max_turns=3))
    assert (episode.stop, episode.forced_by, episode.turns) == ("forced_final", "max_turns", 3)
    assert episode.answer_text == ANSWER
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "none"]
    last = script.requests[2]
    assert last["tools"] == script.requests[0]["tools"] != []  # the tools stay in the request
    # The calls of the turn before ran, their results are in the history, and the note comes after them.
    assert [r["tool_use_id"] for r in results_in(last)] == ["c1", "c2"]
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES["max_turns"]}
    assert sum(message == last["messages"][-1] for message in last["messages"]) == 1
    assert episode.counters["actions"] == 2
    assert (episode.steps[2].forced_by, episode.steps[2].note) == ("max_turns", FINAL_NOTES["max_turns"])
    assert [step.note for step in episode.steps[:2]] == [None, None]
    assert not script.replies


def test_one_turn_means_the_first_call_is_already_the_last() -> None:
    script = Script(reply(ANSWER))
    episode = run(script, profile_of(max_turns=1))
    assert (episode.stop, episode.forced_by, episode.turns) == ("forced_final", "max_turns", 1)
    assert script.requests[0]["tool_choice"] == "none"
    assert [m["content"] for m in script.requests[0]["messages"]] == [INSTRUCTION, FINAL_NOTES["max_turns"]]


def test_the_last_turn_is_forced_when_the_acting_time_is_over() -> None:
    now = [0.0]

    def slow(request: dict[str, Any]) -> Completion:
        now[0] += 400.0  # each model call takes 400 seconds
        return reply("", (search(f"c{len(script.requests)}"),))

    def final(request: dict[str, Any]) -> Completion:
        return reply(ANSWER)

    script = Script(slow, slow, final)
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    episode = run(script, profile, deadline=1000.0, clock=lambda: now[0])
    # The model acts until 700 s (the deadline less the reserve): after 400 s there are 300 s of that
    # left, after 800 s none.
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "none"]
    assert (episode.stop, episode.forced_by, episode.turns) == ("forced_final", "deadline", 3)
    assert script.requests[2]["messages"][-1]["content"] == FINAL_NOTES["deadline"]
    assert episode.counters["actions"] == 2  # the calls made before the deadline still ran
    # Each call is given the time it has: an acting turn what is left of the acting time, the forced
    # call what is left until the margin past the deadline.
    assert [request["timeout_s"] for request in script.requests] == [
        700.0,
        300.0,
        1000.0 + FINAL_MARGIN_SEC - 800.0,
    ]


@pytest.mark.parametrize(
    ("budgets", "forced_by"),
    [({"max_total_tokens": 2000}, "max_total_tokens"), ({"max_usd": 0.005}, "max_usd")],
)
def test_the_last_turn_is_forced_when_tokens_or_dollars_reach_their_cap(
    budgets: dict[str, Any], forced_by: str
) -> None:
    # Each reply is 1100 tokens and $0.003: both caps are reached after the second.
    script = Script(reply("", (search("c1"),)), reply("", (search("c2"),)), reply(ANSWER))
    episode = run(script, profile_of(**budgets))
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "none"]
    assert (episode.stop, episode.forced_by) == ("forced_final", forced_by)
    assert episode.counters["actions"] == 2


@pytest.mark.parametrize(
    ("budgets", "forced_by"),
    [
        # One reply is 1000 tokens in, 100 out and $0.003. The input alone stays under a cap of 1100.
        ({"max_total_tokens": 1100}, "max_total_tokens"),
        ({"max_total_tokens": 1101}, None),
        ({"max_usd": 0.003}, "max_usd"),
        ({"max_usd": 0.0031}, None),
    ],
)
def test_a_cap_is_reached_at_exactly_its_value_and_output_tokens_count_toward_it(
    budgets: dict[str, Any], forced_by: str | None
) -> None:
    script = Script(reply("", (search("c1"),)), reply(ANSWER))
    episode = run(script, profile_of(**budgets))
    assert episode.forced_by == forced_by
    assert script.requests[1]["tool_choice"] == ("none" if forced_by else "auto")
    assert episode.stop == ("forced_final" if forced_by else "answered")


@pytest.mark.parametrize(
    ("spent", "choice"), [(700.0 - MIN_TURN_SEC, "auto"), (700.5 - MIN_TURN_SEC, "none")]
)
def test_an_acting_turn_is_started_with_the_minimum_of_acting_time_left_and_not_with_less(
    spent: float, choice: str
) -> None:
    now = [0.0]

    def first(request: dict[str, Any]) -> Completion:
        now[0] = spent
        return reply("", (search("c1"),))

    script = Script(first, reply(ANSWER))
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    episode = run(script, profile, deadline=1000.0, clock=lambda: now[0])
    assert script.requests[1]["tool_choice"] == choice
    assert episode.forced_by == (None if choice == "auto" else "deadline")
    # The turn that is still started has exactly what is left of the acting time.
    expected = MIN_TURN_SEC if choice == "auto" else 1000.0 + FINAL_MARGIN_SEC - spent
    assert script.requests[1]["timeout_s"] == expected
    assert MIN_TURN_SEC > 0


def test_the_least_acting_time_is_the_one_the_profile_is_checked_against(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One definition, in atlas/config.py: the loop has no number of its own, so the window a profile is
    refused for and the window the loop stops acting at cannot drift apart."""
    assert MIN_TURN_SEC == atlas_config.MIN_TURN_SEC == 30.0
    assert not hasattr(episode_module, "MIN_TURN_SEC") and "MIN_TURN_SEC" not in episode_module.__all__

    def second_choice() -> str:
        now = [0.0]

        def first(request: dict[str, Any]) -> Completion:
            now[0] = 620.0  # 80 s of the 700 s of acting time are left
            return reply("", (search("c1"),))

        script = Script(first, reply(ANSWER))
        run(script, profile, deadline=1000.0, clock=lambda: now[0])
        return script.requests[1]["tool_choice"]

    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    assert second_choice() == "auto"
    monkeypatch.setattr(atlas_config, "MIN_TURN_SEC", 80.5)
    assert second_choice() == "none"
    monkeypatch.setattr(atlas_config, "MIN_TURN_SEC", 80.0)
    assert second_choice() == "auto"  # exactly the least time is still enough
    # A window the loop would never act in is refused where the profile is made, by the same number: the
    # window has to hold two turns of the least time, so that a trial that starts a little late still acts.
    with pytest.raises(ValueError, match="no action would ever run"):
        profile_of(deadline_sec=459, final_answer_reserve_sec=300)
    assert profile_of(deadline_sec=460, final_answer_reserve_sec=300).budgets.deadline_sec == 460


# ------------------------------------------------------------------------------- the forced note


def test_every_cause_has_its_own_note_and_all_end_in_the_same_closing_sentence() -> None:
    assert CLOSING_NOTE == (
        "No more tool calls can be made. Reply now with exactly the one JSON object the instruction's "
        "Answer format asks for, and nothing before or after it."
    )
    assert FINAL_ANSWER.removeprefix("reply ") in CLOSING_NOTE  # the tool guide's wording for the answer
    causes = {"cut_off", "lost_call", "max_turns", "max_total_tokens", "max_usd", "deadline"}
    assert set(FINAL_NOTES) == causes
    for note in FINAL_NOTES.values():
        opening = note.removesuffix(" " + CLOSING_NOTE)
        assert opening and opening != note and opening.endswith(".")
        assert "action" not in note and "used up" not in note
        assert not any(character.isdigit() for character in note)  # no figure that differs per model
    assert FINAL_NOTES["cut_off"].startswith(
        "Your last reply was cut off at the output limit before it was complete, and none of its tool "
        "calls ran. "
    )
    # Replies, size and time are the limits the guide names; each has its own first sentence.
    assert (
        len({FINAL_NOTES[cause] for cause in ("cut_off", "max_turns", "max_total_tokens", "deadline")}) == 4
    )
    assert "last reply" in FINAL_NOTES["max_turns"] and "size limit" in FINAL_NOTES["max_usd"]
    assert "size limit" in FINAL_NOTES["max_total_tokens"] and "time limit" in FINAL_NOTES["deadline"]


@pytest.mark.parametrize(
    ("budgets", "cause"),
    [
        ({"max_turns": 2}, "max_turns"),
        ({"max_total_tokens": 1100}, "max_total_tokens"),
        ({"max_usd": 0.003}, "max_usd"),
    ],
)
def test_the_note_names_the_limit_that_was_reached_while_actions_are_left(
    budgets: dict[str, Any], cause: str
) -> None:
    script = Script(reply("", (search("c1"),)), reply(ANSWER))
    episode = run(script, profile_of(**budgets))
    last = script.requests[1]
    assert json.loads(results_in(last)[-1]["content"])["budget"]["actions_left"] == 19
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES[cause]}
    assert (episode.forced_by, episode.steps[-1].note) == (cause, FINAL_NOTES[cause])
    assert sum(message.get("content") == FINAL_NOTES[cause] for message in last["messages"]) == 1


# ------------------------------------------------------------------------- a call out of its time


def timed_out(clock: list[float]) -> Any:
    """A scripted call that takes all the time it was given and then fails as llm.complete does."""

    def lost(request: dict[str, Any]) -> Exception:
        clock[0] += request["timeout_s"]
        return llm.LLMTimeout(f"no reply within timeout_s={request['timeout_s']:g}")

    return lost


def test_an_acting_turn_that_runs_out_of_time_is_dropped_and_the_last_call_forced() -> None:
    now = [0.0]
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    toolbox = toolbox_of(profile)
    script = Script(reply("", (search("c1"),)), timed_out(now), reply(ANSWER))
    seen: list[Step] = []
    episode = run(
        script, profile, toolbox=toolbox, deadline=1000.0, clock=lambda: now[0], on_step=seen.append
    )
    assert (episode.answer_text, episode.stop, episode.forced_by) == (ANSWER, "forced_final", "deadline")
    assert (episode.turns, episode.timed_out_turns, episode.turned_away_turns) == (3, 1, 0)
    assert not any(step.turned_away for step in episode.steps)
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "none"]
    assert [request["tag"] for request in script.requests] == ["turn-1", "turn-2", "turn-3"]
    # The turn had the 700 s of acting time; the forced call has the reserve and the margin past it.
    assert [request["timeout_s"] for request in script.requests] == [700.0, 700.0, 300.0 + FINAL_MARGIN_SEC]
    lost = episode.steps[1]
    assert lost.timed_out and not lost.kept and (lost.text, lost.actions) == ("", ())
    assert (lost.forced_by, lost.note, lost.completion.stop_reason) == (None, None, TIMED_OUT)
    assert (lost.input_tokens, lost.output_tokens, lost.cost_usd, lost.latency_s) == (0, 0, 0.0, 700.0)
    assert lost.completion.model == SPEC.model and seen == episode.steps  # it is reported like a turn
    assert [step.timed_out for step in episode.steps] == [False, True, False]
    # Nothing of the lost turn is in the history: the turn before it, its result, then the note.
    last = script.requests[2]
    assert last["messages"][:-1] == script.requests[1]["messages"]
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES["deadline"]}
    assert [entry["action"] for entry in toolbox.log] == ["search_evidence"]
    assert (episode.input_tokens, episode.output_tokens) == (2000, 200)
    assert episode.cost_usd == pytest.approx(0.006) and episode.latency_s == 701.0


def test_a_last_call_that_runs_out_of_time_raises_the_timeout() -> None:
    seen: list[Step] = []
    script = Script(reply("", (search("c1"),)), llm.LLMTimeout("no reply within timeout_s=1170"))
    with pytest.raises(llm.LLMTimeout, match="1170"):
        run(script, profile_of(max_turns=2), on_step=seen.append)
    assert [request["tool_choice"] for request in script.requests] == ["auto", "none"]
    assert [step.turn for step in seen] == [1]

    # After an acting turn ran out of time, the forced call is the last one too: no third try.
    now = [0.0]
    seen = []
    again = Script(timed_out(now), timed_out(now), reply("never asked for"))
    with pytest.raises(llm.LLMTimeout):
        run(again, on_step=seen.append, clock=lambda: now[0])
    assert [request["tool_choice"] for request in again.requests] == ["auto", "none"]
    assert [(step.turn, step.timed_out) for step in seen] == [(1, True)]


def test_a_cancelled_episode_does_not_go_on_after_a_turn_that_ran_out_of_time() -> None:
    now, gave_up, seen = [0.0], [False], []

    def lost(request: dict[str, Any]) -> Exception:
        gave_up[0] = True
        return llm.LLMTimeout("no reply within timeout_s=700")

    script = Script(lost, reply(ANSWER))
    with pytest.raises(EpisodeCancelled):
        run(script, on_step=seen.append, clock=lambda: now[0], cancelled=lambda: gave_up[0])
    assert len(script.requests) == 1 and not seen


def test_a_call_that_offers_no_tool_has_the_answering_calls_time_and_no_second_try() -> None:
    profile = profile_of(actions={"enabled": []}, deadline_sec=1000, final_answer_reserve_sec=300)
    script = Script(reply(ANSWER))
    episode = run(script, profile, deadline=1000.0)
    assert (episode.stop, episode.forced_by) == ("answered", None)
    assert script.requests[0]["timeout_s"] == 1000.0 + FINAL_MARGIN_SEC
    # The control is one call, as the single-shot agent is: out of time means no answer, not a retry.
    again = Script(llm.LLMTimeout("no reply within timeout_s=1270"), reply("never asked for"))
    with pytest.raises(llm.LLMTimeout):
        run(again, profile, deadline=1000.0)
    assert len(again.requests) == 1


# ----------------------------------------------------- a wait the provider asks for is not a timeout


def turned_away(wait: float = 5000.0) -> Any:
    """A scripted call the provider turns away at once, asking for a longer wait than the call has."""

    def refused(request: dict[str, Any]) -> Exception:
        left = request["timeout_s"]
        assert wait > left
        return llm.RetryAfterTooLong(
            f"the provider asked for a wait of {wait:g} s before another attempt, with {left:g} s left",
            retry_after_s=wait,
            left_s=left,
        )

    return refused


def test_an_acting_turn_the_provider_turns_away_fails_the_episode_and_forces_no_answer() -> None:
    seen: list[Step] = []
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    toolbox = toolbox_of(profile)
    script = Script(reply("", (search("c1"),)), turned_away(), reply("never asked for"))
    with pytest.raises(
        llm.RetryAfterTooLong, match="asked for a wait of 5000 s .* with 700 s left"
    ) as failed:
        run(script, profile, toolbox=toolbox, deadline=1000.0, on_step=seen.append)
    assert (failed.value.retry_after_s, failed.value.left_s) == (5000.0, 700.0)
    assert isinstance(failed.value, llm.LLMError) and not isinstance(failed.value, llm.LLMTimeout)
    # No forced call follows and no turn is recorded as out of time: the model was not slow.
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto"]
    assert len(script.replies) == 1
    assert [(step.turn, step.timed_out) for step in seen] == [(1, False)]
    assert [entry["action"] for entry in toolbox.log] == ["search_evidence"]

    # On the very first call too: nothing was done, and nothing is answered.
    first = Script(turned_away(), reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(first, profile, deadline=1000.0, on_step=seen.append)
    assert len(first.requests) == 1 and len(seen) == 1


def test_a_forced_call_the_provider_turns_away_fails_the_episode_as_a_failed_call() -> None:
    seen: list[Step] = []
    script = Script(reply("", (search("c1"),)), turned_away(), reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong) as failed:
        run(script, profile_of(max_turns=2), deadline=2400.0, on_step=seen.append)
    assert not isinstance(failed.value, llm.LLMTimeout)  # the caller must not take it for the time limit
    assert failed.value.left_s == 2400.0 + FINAL_MARGIN_SEC
    assert [request["tool_choice"] for request in script.requests] == ["auto", "none"]
    assert [step.turn for step in seen] == [1] and len(script.replies) == 1

    # The forced call after an acting turn that did run out of time is no different.
    now = [0.0]
    again = Script(timed_out(now), turned_away(), reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(again, deadline=2400.0, clock=lambda: now[0])
    assert [request["tool_choice"] for request in again.requests] == ["auto", "none"]

    # And the one call of the control, which is timed like the forced call.
    control = Script(turned_away(), reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(control, profile_of(actions={"enabled": []}), deadline=2400.0)
    assert len(control.requests) == 1


def test_a_wait_the_provider_asks_for_is_never_taken_for_the_time_limit_whatever_else_it_is() -> None:
    """The loop tells the two apart by what the error says, not by how the classes happen to be related:
    an error that is both is still the provider's wait."""

    class Both(llm.RetryAfterTooLong, llm.LLMTimeout):
        pass

    seen: list[Step] = []
    script = Script(Both("a wait of 5000 s was asked for"), reply("never asked for"))
    with pytest.raises(Both):
        run(script, on_step=seen.append)
    assert len(script.requests) == 1 and not seen  # no dropped turn, no forced call


def asked_to_wait(wait: float | None, clock: list[float] | None = None, at: float | None = None) -> Any:
    """A scripted call the provider turns away with a wait of `wait` s (None: it names none), longer than
    what the call has left. `clock` is set to `at` first, when given: the time the request was made."""

    def refused(request: dict[str, Any]) -> Exception:
        if clock is not None and at is not None:
            clock[0] = at
        left = request["timeout_s"]
        assert wait is None or not wait <= left
        return llm.RetryAfterTooLong(
            f"the provider asked for a wait of {wait} s before another attempt, with {left:g} s left",
            retry_after_s=wait,
            left_s=left,
        )

    return refused


def test_a_short_wait_near_the_end_of_the_acting_time_ends_the_acting_and_the_forced_call_answers() -> None:
    """40 s of acting time are left when the second turn starts, and the provider asks it to wait 60 s.
    The turn cannot, but the forced call has 610 s: the acting time is over, as after a turn that ran out
    of time, and the episode is not thrown away for a wait that fits."""
    now = [0.0]

    def first(request: dict[str, Any]) -> Completion:
        now[0] = 660.0
        return reply("", (search("c1"),))

    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    toolbox = toolbox_of(profile)
    script = Script(first, asked_to_wait(60.0), reply(ANSWER))
    seen: list[Step] = []
    episode = run(
        script, profile, toolbox=toolbox, deadline=1000.0, clock=lambda: now[0], on_step=seen.append
    )
    assert (episode.answer_text, episode.stop, episode.forced_by) == (ANSWER, "forced_final", "deadline")
    assert [request["tool_choice"] for request in script.requests] == ["auto", "auto", "none"]
    # The turn had the 40 s that were left; the forced call has all the time to the end of the last call.
    assert [request["timeout_s"] for request in script.requests[1:]] == [40.0, 340.0 + FINAL_MARGIN_SEC]
    # The turn is dropped like one that ran out of time, and nothing of it is in the history. It is
    # counted apart: it did not run out of time, and unlike such a turn it was billed nothing.
    assert (episode.turns, episode.timed_out_turns, episode.turned_away_turns) == (3, 0, 1)
    assert seen == episode.steps
    lost = episode.steps[1]
    assert lost.turned_away and not lost.timed_out and not lost.kept
    assert (lost.text, lost.actions) == ("", ())
    assert (lost.forced_by, lost.note, lost.completion.stop_reason) == (None, None, TURNED_AWAY)
    assert (lost.input_tokens, lost.output_tokens, lost.cost_usd, lost.latency_s) == (0, 0, 0.0, 0.0)
    assert [step.turned_away for step in episode.steps] == [False, True, False]
    last = script.requests[2]
    assert last["messages"][:-1] == script.requests[1]["messages"]
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES["deadline"]}
    assert [entry["action"] for entry in toolbox.log] == ["search_evidence"]


@pytest.mark.parametrize(
    ("wait", "at", "fits"),
    [
        (300.0, 660.0, True),  # exactly the reserve
        (300.5, 660.0, False),  # more than the reserve: a quota, though the forced call has 610 s
        (610.0 - MIN_TURN_SEC, 660.0, False),  # what fitted before the reserve was the measure
        # The provider answers late, at 950 s: the forced call would have 320 s, less than the reserve
        # and the least time of a turn. The wait, then exactly that least time to answer in:
        (320.0 - MIN_TURN_SEC, 950.0, True),
        (320.5 - MIN_TURN_SEC, 950.0, False),
        (5000.0, 660.0, False),
        (float("inf"), 660.0, False),
        (float("nan"), 660.0, False),
        (None, 660.0, False),  # no wait was named: nothing says the forced call would be let in
    ],
)
def test_a_wait_is_the_end_of_the_acting_time_only_when_it_is_short_and_the_forced_call_has_room_for_it(
    wait: float | None, at: float, fits: bool
) -> None:
    """Short is at most `final_answer_reserve_sec` (300 s here). Room is measured when the provider
    answers, not when the turn was asked: the turn starts at 600 s with 100 s of acting time, the refusal
    comes at `at`, and the forced call would then have 1270 s less `at`."""
    now = [600.0]
    seen: list[Step] = []
    profile = profile_of(deadline_sec=1000, final_answer_reserve_sec=300)
    script = Script(asked_to_wait(wait, now, at=at), reply(ANSWER))
    if fits:
        episode = run(script, profile, deadline=1000.0, clock=lambda: now[0], on_step=seen.append)
        assert (episode.stop, episode.forced_by) == ("forced_final", "deadline")
        assert (episode.timed_out_turns, episode.turned_away_turns) == (0, 1)
        assert [request["timeout_s"] for request in script.requests] == [100.0, 1270.0 - at]
        assert episode.steps[0].latency_s == at - 600.0
    else:
        with pytest.raises(llm.RetryAfterTooLong) as failed:
            run(script, profile, deadline=1000.0, clock=lambda: now[0], on_step=seen.append)
        assert not isinstance(failed.value, llm.LLMTimeout)
        # No forced call and no dropped turn: the episode failed on the provider's wait.
        assert len(script.requests) == 1 and not seen


def test_at_the_shipped_times_a_quota_fails_the_episode_and_a_short_wait_late_in_it_does_not() -> None:
    """2400 s with 900 s kept for the answer. A first turn told to wait 1600 s met a quota: the forced
    call could sit it out (it may run to 2670 s), but the trial would be graded without one action, so it
    fails and is run again. A turn at 1400 s told to wait 300 s met a passing rate limit."""
    profile = profile_of(deadline_sec=2400, final_answer_reserve_sec=900)
    seen: list[Step] = []
    quota = Script(asked_to_wait(1600.0), reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong) as failed:
        run(quota, profile, deadline=2400.0, on_step=seen.append)
    assert (failed.value.retry_after_s, failed.value.left_s) == (1600.0, 1500.0)
    assert [request["tool_choice"] for request in quota.requests] == ["auto"] and not seen
    for wait in (1500.5, 2640.0):  # the forced call has room for each, with 30 s to answer in
        with pytest.raises(llm.RetryAfterTooLong):
            run(Script(asked_to_wait(wait), reply("never asked for")), profile, deadline=2400.0)

    def third_turn_told_to_wait(wait: float) -> tuple[Script, Episode]:
        now = [0.0]

        def acts(request: dict[str, Any]) -> Completion:
            now[0] = 1400.0 if len(script.requests) == 2 else now[0]
            return reply("", (search(f"c{len(script.requests)}"),))

        script = Script(acts, acts, asked_to_wait(wait), reply(ANSWER))
        return script, run(script, profile, deadline=2400.0, clock=lambda: now[0])

    for wait in (300.0, 900.0):  # up to the reserve
        late, episode = third_turn_told_to_wait(wait)
        assert (episode.answer_text, episode.stop, episode.forced_by) == (ANSWER, "forced_final", "deadline")
        assert (episode.turns, episode.timed_out_turns, episode.turned_away_turns) == (4, 0, 1)
        assert [request["tool_choice"] for request in late.requests] == ["auto", "auto", "auto", "none"]
        assert [request["timeout_s"] for request in late.requests[2:]] == [100.0, 1000.0 + FINAL_MARGIN_SEC]
    with pytest.raises(llm.RetryAfterTooLong):  # the forced call would have 1270 s for it
        third_turn_told_to_wait(900.5)


def test_a_short_wait_on_a_call_that_no_other_call_follows_still_fails_the_episode() -> None:
    """Only an acting turn has a forced call after it to do the waiting. The forced call and the control's
    one call were given all the time there is: a wait they have no room for fails the episode, however
    short it is."""
    short = llm.RetryAfterTooLong("the provider asked for a wait of 5 s", retry_after_s=5.0, left_s=1.0)
    script = Script(reply("", (search("c1"),)), short, reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(script, profile_of(max_turns=2), deadline=2400.0)
    assert [request["tool_choice"] for request in script.requests] == ["auto", "none"]

    # The forced call that follows a turn dropped for such a wait is the last one too: no third try.
    now, seen = [1400.0], []
    again = Script(asked_to_wait(300.0), short, reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(again, deadline=2400.0, clock=lambda: now[0], on_step=seen.append)
    assert [(step.turn, step.turned_away, step.timed_out) for step in seen] == [(1, True, False)]
    assert [request["tool_choice"] for request in again.requests] == ["auto", "none"]

    control = Script(short, reply("never asked for"))
    with pytest.raises(llm.RetryAfterTooLong):
        run(control, profile_of(actions={"enabled": []}), deadline=2400.0)
    assert len(control.requests) == 1


def test_a_cancelled_episode_does_not_go_on_after_a_turn_that_was_told_to_wait() -> None:
    gave_up, seen = [False], []

    def refused(request: dict[str, Any]) -> Exception:
        gave_up[0] = True
        return llm.RetryAfterTooLong("a wait of 300 s", retry_after_s=300.0, left_s=100.0)

    script = Script(refused, reply(ANSWER))
    with pytest.raises(EpisodeCancelled):
        run(script, deadline=2400.0, clock=lambda: 1400.0, on_step=seen.append, cancelled=lambda: gave_up[0])
    assert len(script.requests) == 1 and not seen


def test_the_prompt_cache_counts_are_summed_over_the_replies_that_report_them() -> None:
    script = Script(
        reply("", (search("c1"),), cache=(None, 900)),
        reply("", (search("c2", "QR-5"),), cache=(900, 150)),
        reply(ANSWER, cache=(1050, 0)),
    )
    episode = run(script)
    assert (episode.cache_read_input_tokens, episode.cache_creation_input_tokens) == (1950, 1050)
    assert episode.input_tokens == 3000  # the cached part is inside the input tokens, not beside them


def test_tool_calls_in_the_forced_last_reply_are_not_run() -> None:
    script = Script(reply("", (search("c1"),)), reply(ANSWER, (search("c2"),)))
    episode = run(script, profile_of(max_turns=2))
    assert (episode.stop, episode.answer_text, episode.turns) == ("forced_final", ANSWER, 2)
    [stray] = episode.steps[1].actions
    assert (stray.ran, stray.error, stray.observation, stray.log) == (False, NOT_RUN, "", None)
    assert (episode.counters["calls"], episode.calls_not_run) == (1, 1)


# ------------------------------------------------------------------------------ refusal and cut-off


@pytest.mark.parametrize("text", ["", "I can't help with that."])
def test_a_refusal_in_the_middle_ends_the_episode_with_its_text(text: str) -> None:
    script = Script(reply("", (search("c1"),)), reply(text, refusal=True), reply("never asked for"))
    episode = run(script)
    assert (episode.answer_text, episode.stop, episode.forced_by, episode.turns) == (text, "refusal", None, 2)
    assert len(script.requests) == 2 and episode.steps[1].completion.refusal
    assert episode.counters["actions"] == 1


@pytest.mark.parametrize("stop", ["tool_use", "tool_calls"])
@pytest.mark.parametrize("text", ["", '{"answer": {"arms": {}}}</parameter>\n</invoke>'])
def test_a_reply_whose_announced_tool_call_did_not_arrive_is_no_answer_and_is_asked_for_again(
    stop: str, text: str
) -> None:
    """Seen live with Claude Sonnet 5.5: stop reason `tool_use`, no tool call in the reply, and either only
    thinking or an answer with stray tool markup at its end."""
    script = Script(reply("", (search("c1"),)), reply(text, stop=stop), reply(ANSWER))
    episode = run(script)
    assert (episode.stop, episode.forced_by, episode.turns) == ("answered", None, 3)
    assert episode.answer_text == ANSWER and episode.lost_call_turns == 1
    assert [(step.lost_call, step.kept) for step in episode.steps] == [
        (False, True),
        (True, False),
        (False, True),
    ]
    # The same request again: nothing of the dropped reply is in it, and the tools are still on.
    second, third = script.requests[1:]
    assert third["messages"] == second["messages"] and third["tool_choice"] == "auto"
    # It was billed, so it stays in the totals.
    assert (episode.input_tokens, episode.output_tokens) == (3000, 300)


def test_lost_calls_are_asked_for_again_only_so_often_and_then_the_last_call_is_forced() -> None:
    lost = [reply("", stop="tool_use") for _ in range(MAX_LOST_CALLS + 1)]
    script = Script(*lost, reply(ANSWER))
    episode = run(script)
    assert (episode.stop, episode.forced_by) == ("forced_final", "lost_call")
    assert episode.turns == MAX_LOST_CALLS + 2 and episode.lost_call_turns == MAX_LOST_CALLS + 1
    assert script.requests[-1]["tool_choice"] == "none"
    assert script.requests[-1]["messages"][-1]["content"] == FINAL_NOTES["lost_call"]
    assert episode.answer_text == ANSWER


def test_a_stop_for_a_tool_call_is_an_answer_where_no_call_can_be_made() -> None:
    # The forced last call and the control's one call offer no tool: whatever comes back is the answer.
    forced = run(Script(reply(ANSWER, stop="tool_use")), profile_of(max_turns=1))
    assert (forced.stop, forced.answer_text, forced.lost_call_turns) == ("forced_final", ANSWER, 0)
    refused = run(Script(reply("no", stop="tool_use", refusal=True)))
    assert (refused.stop, refused.lost_call_turns) == ("refusal", 0)
    with_calls = run(Script(reply("", (search("c1"),), stop="tool_use"), reply(ANSWER)))
    assert with_calls.lost_call_turns == 0 and with_calls.steps[0].kept


def test_a_reply_cut_off_with_calls_pending_is_dropped_and_the_last_call_forced() -> None:
    profile = profile_of()
    toolbox = toolbox_of(profile)
    half = call("reveal_outcome", {}, "c3", error="the reply was cut off (max_tokens) while this call ...")
    script = Script(
        reply("", (search("c1"),)),
        reply("thinking at length", (search("c2", "QR-5"), half), stop="max_tokens"),
        reply(ANSWER),
    )
    episode = run(script, profile, toolbox=toolbox)
    assert (episode.stop, episode.forced_by, episode.turns) == ("forced_final", "cut_off", 3)
    assert episode.answer_text == ANSWER
    # None of the cut-off reply's calls ran, not even the one that was complete.
    assert [entry["action"] for entry in toolbox.log] == ["search_evidence"]
    cut = episode.steps[1]
    assert not cut.kept and [(a.ran, a.error, a.observation) for a in cut.actions] == [
        (False, NOT_RUN, ""),
        (False, NOT_RUN, ""),
    ]
    assert episode.calls_not_run == 2 and episode.steps[0].kept and episode.steps[2].kept
    # The last request holds nothing of that reply: the first turn, its result, then the note.
    last = script.requests[2]
    assert last["tool_choice"] == "none"
    assert last["messages"][-1] == {"role": "user", "content": FINAL_NOTES["cut_off"]}
    assert last["messages"][:-1] == script.requests[1]["messages"]
    assert "c2" not in json.dumps(last["messages"]) and "thinking at length" not in json.dumps(
        last["messages"]
    )
    assert [r["tool_use_id"] for r in results_in(last)] == ["c1"]
    assert episode.steps[2].note == FINAL_NOTES["cut_off"]
    # What the dropped reply cost is billed all the same, so it stays in the totals.
    assert (episode.input_tokens, episode.output_tokens) == (3000, 300)
    assert episode.cost_usd == pytest.approx(0.009) and episode.known_usd == pytest.approx(0.009)
    assert (cut.input_tokens, cut.output_tokens, cut.cost_usd) == (1000, 100, 0.003)
    assert episode.timed_out_turns == 0 and not cut.timed_out


@pytest.mark.parametrize("stop", ["max_tokens", "length", "max_output_tokens"])
def test_an_answer_that_is_cut_off_is_saved_as_far_as_it_got(stop: str) -> None:
    episode = run(Script(reply('{"answer": {"cho', stop=stop)))
    assert (episode.answer_text, episode.stop, episode.forced_by) == ('{"answer": {"cho', "cut_off", None)


def test_a_forced_last_reply_that_is_cut_off_is_reported_as_cut_off() -> None:
    script = Script(reply("", (search("c1"),)), reply('{"answ', stop="max_tokens"))
    episode = run(script, profile_of(max_turns=2))
    assert (episode.answer_text, episode.stop, episode.forced_by) == ('{"answ', "cut_off", "max_turns")


# ---------------------------------------------------------------------------------- bad arguments


def test_bad_arguments_twice_are_answered_and_the_episode_goes_on() -> None:
    profile = profile_of()
    toolbox = toolbox_of(profile)
    unreadable = call("search_evidence", {}, "c2", error='the arguments are not a JSON object: {"query": ')
    script = Script(
        reply("", (call("search_evidence", {"query": "ZX-17", "limit": 99, "bogus": 1}, "c1"),)),
        reply("", (unreadable,)),
        reply("", (search("c3"),)),
        reply(ANSWER),
    )
    episode = run(script, profile, toolbox=toolbox)
    assert (episode.stop, episode.turns, episode.answer_text) == ("answered", 4, ANSWER)
    schema, parse, good = observations(episode)
    # The first is refused by the Toolbox's own check, the second never reaches the Toolbox.
    assert schema["error"]["code"] == "bad_argument" and "bogus" in schema["error"]["message"]
    assert parse["error"]["code"] == "bad_argument"
    assert "not a JSON object" in parse["error"]["message"] and "again" in parse["error"]["message"]
    assert parse["budget"] == {"actions_left": 20, "reveals_left": 15} and list(parse)[-1] == "budget"
    assert good["hits"] and good["budget"]["actions_left"] == 19  # neither bad call was charged
    actions = [action for step in episode.steps for action in step.actions]
    assert [(a.ran, a.error) for a in actions] == [
        (True, "bad_argument"),
        (False, "bad_argument"),
        (True, None),
    ]
    assert [entry["error"] for entry in toolbox.log] == ["bad_argument", None]
    assert episode.calls_not_run == 1 and episode.counters["actions"] == 1
    flags = [r.get("is_error", False) for r in results_in(script.requests[3])]
    assert flags == [True, True, False]


def test_a_call_to_a_tool_that_does_not_exist_is_answered_and_not_charged() -> None:
    script = Script(reply("", (call("run_python", {"code": "import os"}, "c1"),)), reply(ANSWER))
    episode = run(script)
    [observation] = observations(episode)
    assert observation["error"]["code"] == "action_disabled"
    assert observation["budget"]["actions_left"] == 20 and episode.stop == "answered"


# ------------------------------------------------------------------------------ no actions enabled


def test_with_no_action_enabled_the_model_is_offered_no_tool_and_answers_in_one_turn() -> None:
    profile = profile_of(actions={"enabled": []})
    toolbox = toolbox_of(profile)
    script = Script(reply(ANSWER))
    episode = run(script, profile, toolbox=toolbox)
    [request] = script.requests
    assert request["tools"] == [] and request["tool_choice"] == "auto"
    # No system message and the instruction as the plain string: what the single-shot agent sends.
    assert toolbox.guide() == "" and request["system"] is None
    assert request["messages"] == INSTRUCTION
    assert (episode.stop, episode.turns, episode.answer_text) == ("answered", 1, ANSWER)
    assert episode.actions == [] and episode.counters["calls"] == 0


def test_with_no_action_enabled_a_call_the_model_makes_anyway_is_refused() -> None:
    profile = profile_of(actions={"enabled": []})
    script = Script(reply("", (search("c1"),)), reply(ANSWER))
    episode = run(script, profile)
    [observation] = observations(episode)
    assert observation["error"]["code"] == "action_disabled" and episode.counters["actions"] == 0
    # Only the first request is the bare instruction; once there is a history, the history is sent.
    first, second = script.requests
    assert first["messages"] == INSTRUCTION and second["messages"][0]["content"] == INSTRUCTION
    assert [result["tool_use_id"] for result in results_in(second)] == ["c1"]
    # And a first call that is already the forced one carries its note.
    forced = Script(reply(ANSWER))
    run(forced, profile_of(actions={"enabled": []}, max_turns=1))
    assert [m["content"] for m in forced.requests[0]["messages"]] == [INSTRUCTION, FINAL_NOTES["max_turns"]]


# --------------------------------------------------------------------- failures, ledger, giving up


def test_a_failed_model_call_raises_what_the_single_shot_agent_gets() -> None:
    seen: list[Step] = []
    script = Script(reply("", (search("c1"),)), llm.LLMError("anthropic call failed: overloaded"))
    with pytest.raises(llm.LLMError, match="overloaded"):
        run(script, on_step=seen.append)
    assert [step.turn for step in seen] == [1]  # the turn before the failure was reported


def test_every_model_call_goes_through_the_ledger_it_is_given(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "calls.jsonl")
    script = Script(reply("", (search("c1"),)), reply(ANSWER))
    run(script, ledger=ledger)
    assert [request["ledger"] for request in script.requests] == [ledger, ledger]


def test_a_cancelled_episode_makes_no_further_model_call() -> None:
    gave_up = [False]

    def then_give_up(request: dict[str, Any]) -> Completion:
        gave_up[0] = True  # the caller gives up while this call is in flight
        return reply("", (search("c1"),))

    profile = profile_of()
    toolbox = toolbox_of(profile)
    seen: list[Step] = []
    script = Script(then_give_up, reply(ANSWER))
    with pytest.raises(EpisodeCancelled):
        run(script, profile, toolbox=toolbox, on_step=seen.append, cancelled=lambda: gave_up[0])
    assert len(script.requests) == 1 and not seen and toolbox.log == []

    never = Script(reply(ANSWER))
    with pytest.raises(EpisodeCancelled):
        run(never, cancelled=lambda: True)
    assert never.requests == []


def test_the_default_model_is_llm_complete_looked_up_when_the_episode_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = Script(reply(ANSWER))
    monkeypatch.setattr(llm, "complete", script.complete)
    profile = profile_of()
    episode = run_episode(SPEC, INSTRUCTION, toolbox_of(profile), profile, deadline=FAR, clock=lambda: 0.0)
    assert episode.answer_text == ANSWER and len(script.requests) == 1


def test_the_loop_imports_nothing_of_harbor() -> None:
    probe = (
        "import sys, p2c_task_re.atlas.episode; "
        "print(sorted(m for m in sys.modules if m == 'harbor' or m.startswith('harbor.')))"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_a_step_reports_its_tokens_cost_and_times() -> None:
    episode = run(Script(reply("", (search("c1"),), tokens=(1500, 250), cost=0.0055), reply(ANSWER)))
    first = episode.steps[0]
    assert (first.input_tokens, first.output_tokens, first.cost_usd, first.latency_s) == (
        1500,
        250,
        0.0055,
        0.5,
    )
    assert first.text == "" and first.asked_at <= first.answered_at <= episode.steps[1].asked_at
    assert isinstance(first.actions[0].arguments, dict) and first.actions[0].name == "search_evidence"


# ------------------------------------------------ the real llm.complete, a faked client per wire format


class FakeSdk:
    """One object standing in for each SDK client llm.py uses: `messages.stream` (Anthropic),
    `responses.create` (OpenAI) and `chat.completions.create` (Gemini, OpenRouter). It answers every
    request with the next reply the test queued, as the real SDK's response object."""

    def __init__(self, *replies: Any) -> None:
        self.replies, self.calls, self.options = list(replies), [], []
        self.messages = self.responses = self
        self.chat = SimpleNamespace(completions=self)

    def with_options(self, **options: Any) -> FakeSdk:
        self.options.append(options)  # a call with `timeout_s` asks for a client bounded by it
        return self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(kwargs))
        return self.replies.pop(0)

    def stream(self, **kwargs: Any) -> Any:
        return _Stream(self.create(**kwargs))


class _Stream:
    def __init__(self, reply: Any) -> None:
        self.reply = reply

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def __iter__(self) -> Any:
        return iter(())  # no events to show: the reply is whole

    def get_final_message(self) -> Any:
        return self.reply


SEARCH_ARGUMENTS = {"query": "ZX-17", "limit": 2}


def anthropic_replies() -> list[Message]:
    def message(content: list[dict[str, Any]], stop: str) -> Message:
        usage = {"input_tokens": 1000, "output_tokens": 200}
        data = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5"}
        return Message.model_validate(data | {"content": content, "stop_reason": stop, "usage": usage})

    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    use = {"type": "tool_use", "id": "call_1", "name": "search_evidence", "input": SEARCH_ARGUMENTS}
    return [message([thinking, use], "tool_use"), message([{"type": "text", "text": ANSWER}], "end_turn")]


def openai_replies() -> list[Response]:
    def response(output: list[dict[str, Any]]) -> Response:
        usage = {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 200,
            "output_tokens_details": {"reasoning_tokens": 150},
            "total_tokens": 1200,
        }
        data = {"id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6-luna"}
        data |= {"status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        return Response.model_validate(data | {"output": output, "usage": usage})

    asked = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "search_evidence"}
    asked |= {"arguments": json.dumps(SEARCH_ARGUMENTS), "status": "completed"}
    text = {"type": "output_text", "text": ANSWER, "annotations": []}
    said = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [text]}
    return [response([asked]), response([said])]


def chat_replies() -> list[ChatCompletion]:
    def completion(message: dict[str, Any], finish: str) -> ChatCompletion:
        choice = {"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}
        usage = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}
        data = {"id": "chatcmpl_1", "object": "chat.completion", "created": 0, "model": "gemini-4-neon"}
        return ChatCompletion.model_validate(data | {"choices": [choice], "usage": usage})

    function = {"name": "search_evidence", "arguments": json.dumps(SEARCH_ARGUMENTS)}
    asked = {"content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": function}]}
    return [completion(asked, "tool_calls"), completion({"content": ANSWER}, "stop")]


@pytest.mark.parametrize(
    ("provider", "replies"),
    [("anthropic", anthropic_replies), ("openai", openai_replies), ("google", chat_replies)],
)
def test_the_loop_runs_through_the_real_model_client_on_every_wire_format(
    provider: str, replies: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two turns and a forced last call: the tools, the echoed turn, the tool result and the note reach
    each SDK in that provider's shape, and the provider's "none" choice is sent with the tools kept."""
    client = FakeSdk(*replies())
    monkeypatch.setattr(llm, "get_client", lambda asked: client)
    spec = SPECS[provider]
    profile = profile_of(max_turns=2)
    toolbox = toolbox_of(profile)
    ledger = Ledger(tmp_path / "calls.jsonl")
    episode = run_episode(spec, INSTRUCTION, toolbox, profile, ledger=ledger, deadline=FAR, clock=lambda: 0.0)

    assert (episode.answer_text, episode.stop, episode.forced_by) == (ANSWER, "forced_final", "max_turns")
    assert [entry["action"] for entry in toolbox.log] == ["search_evidence"]
    assert toolbox.log[0]["arguments"] == SEARCH_ARGUMENTS and toolbox.log[0]["error"] is None
    observation = episode.steps[0].actions[0].observation
    assert json.loads(observation)["hits"]
    assert (episode.input_tokens, episode.output_tokens) == (2000, 400)
    lines = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(line["role"], line["tag"], line["provider"]) for line in lines] == [
        ("solver", "turn-1", provider),
        ("solver", "turn-2", provider),
    ]

    first, last = client.calls
    names = [tool.name for tool in toolbox.specs()]
    if provider == "anthropic":
        assert [tool["name"] for tool in first["tools"]] == names and first["tools"] == last["tools"]
        assert first["system"] == toolbox.guide() and "tool_choice" not in first
        assert last["tool_choice"] == {"type": "none"}
        user, assistant, results = last["messages"]
        assert user == {"role": "user", "content": INSTRUCTION}
        assert [block["type"] for block in assistant["content"]] == ["thinking", "tool_use"]
        assert results["role"] == "user" and results["content"] == [
            {"type": "tool_result", "tool_use_id": "call_1", "content": observation},
            {"type": "text", "text": FINAL_NOTES["max_turns"]},
        ]
    elif provider == "openai":
        assert [tool["name"] for tool in first["tools"]] == names and first["tools"] == last["tools"]
        assert first["instructions"] == toolbox.guide() and "tool_choice" not in first
        assert last["tool_choice"] == "none"
        user, asked, result, note = last["input"]
        assert user == {"role": "user", "content": INSTRUCTION}
        assert (asked["type"], asked["call_id"], asked["name"]) == (
            "function_call",
            "call_1",
            "search_evidence",
        )
        assert result == {"type": "function_call_output", "call_id": "call_1", "output": observation}
        assert note == {"role": "user", "content": FINAL_NOTES["max_turns"]}
    else:
        assert [tool["function"]["name"] for tool in first["tools"]] == names and first["tools"] == last[
            "tools"
        ]
        assert "tool_choice" not in first and last["tool_choice"] == "none"
        system, user, assistant, result, note = last["messages"]
        assert system == {"role": "system", "content": toolbox.guide()}
        assert user == {"role": "user", "content": INSTRUCTION}
        assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["id"] == "call_1"
        assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == SEARCH_ARGUMENTS
        assert result == {"role": "tool", "tool_call_id": "call_1", "content": observation}
        assert note == {"role": "user", "content": FINAL_NOTES["max_turns"]}
