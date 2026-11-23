"""The atlas agent's loop: model -> actions -> observations -> ... -> final answer. No Harbor in here.

    toolbox = open_toolbox(profile, TaskRef(task_id, paper_id))
    episode = run_episode(spec, instruction, toolbox, profile, ledger=ledger,
                          deadline=time.monotonic() + profile.budgets.deadline_sec)
    episode.answer_text          # the final reply, exactly as the model wrote it
    episode.stop                 # answered | forced_final | refusal | cut_off

There is no command for this module: `p2c_task_re.harbor_atlas_agent.AtlasAgent` runs it inside a Harbor
trial, and tests/test_atlas_episode.py drives it with a scripted stand-in for `llm.complete`.

One turn is one model call. The system message is `toolbox.guide()`, the first user turn is the instruction
verbatim, and every call offers `toolbox.specs()`. A reply's tool calls run in order through `toolbox.call`;
the reply and its results go into the one history list and the next turn follows. The episode ends with:

    answered       a reply with no tool call: its text is the answer
    forced_final   the loop made one last call with the tools switched off (`Episode.forced_by` says why)
    refusal        the provider reported a refusal: the reply's text, possibly empty, is the answer
    cut_off        the answering reply stopped at the output cap: its text, as far as it got, is the answer

The last call is forced (`tool_choice="none"`, after a short user note, `FINAL_NOTES`) when `max_turns - 1`
turns are used, when the trial's tokens or dollars reach their cap, when the acting time is over, or when a
reply was cut off while it held tool calls. Such a cut-off reply is dropped whole: none of its calls run and
it does not enter the history, so nothing half-written is sent back. A reply that says it ended in a tool
call and holds none is dropped too (`Step.lost_call`), and the same request is made again; after
`MAX_LOST_CALLS` of them the last call is forced. The action and reveal budgets are the Toolbox's: when they
run out the tools answer `budget_exhausted` and the model decides what to do.

Time. `deadline` is when the episode should be over and `final_answer_reserve_sec` (R) is kept for the last
call, so the model acts until `deadline - R`:

    an acting turn      is not started with less than `config.MIN_TURN_SEC` of acting time left (the last
                        call is forced instead, `forced_by: deadline`), and is given what is left of the
                        acting time as its `timeout_s`. When it runs out of it (`llm.LLMTimeout`) the turn
                        is dropped like a cut-off one (`Step.timed_out`) and the next call is the forced one.
    the forced call     may take until `deadline + FINAL_MARGIN_SEC`, so it always has R plus that margin.
                        When it runs out of time `llm.LLMTimeout` is raised to the caller: the trial has no
                        answer.

`MIN_TURN_SEC` is defined once, in atlas/config.py, where a profile whose acting time is shorter than it is
refused; the loop reads it there when an episode starts.

A provider that turns the request away and asks for a wait longer than the call has left
(`llm.RetryAfterTooLong`: a rate limit or a quota, not a slow reply) used up no time, and what follows
depends on how long the wait is:

    on an acting turn   when the wait is short, the acting time is over: the turn is dropped
                        (`Step.turned_away`, counted apart from a turn that ran out of time) and the next
                        call is the forced one, which waits as it is told. Short is both of: at most
                        `final_answer_reserve_sec` (a longer wait is a quota, not a passing rate limit),
                        and, with `config.MIN_TURN_SEC` to answer in after it, within what the forced call
                        would have (`deadline + FINAL_MARGIN_SEC` less the time now). When the wait is
                        longer, or the error names none, the error is raised to the caller: the trial
                        fails as a failed call and can be run again.
    the forced call     the error is raised to the caller, as from a call that offers no tool: a failed
                        call like any other, not the trial's time running out.

With no action offered (the control) there is no system message and the one request is the single-shot
agent's request; a call that offers no tool can only be answered, so it is given the forced call's time.

A call whose arguments could not be read (`ToolCall.arguments_error`) is not run; it is answered with a
`bad_argument` observation so the model can write it again. Nothing here repairs or validates the answer:
it is saved as written, like the single-shot agent's, so both are measured the same way. A failed model
call raises `llm.LLMError`, as it does for the single-shot agent (`llm.RetryAfterTooLong` is one).

`Completion.input_tokens` holds the whole prompt of a call, the part read from Anthropic's prompt cache
included, and that is what counts toward `max_total_tokens`; the cache's own two counts are kept beside it
(`Episode.cache_read_input_tokens`, `cache_creation_input_tokens`; None when no call reported any).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from p2c_task_re import llm
from p2c_task_re.atlas import config
from p2c_task_re.atlas.config import AtlasProfile
from p2c_task_re.atlas.tools import FINAL_ANSWER, Toolbox, encode
from p2c_task_re.evaluate import SOLVER_ROLE
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import Completion, RoleSpec

__all__ = [
    "ActionStep",
    "CLOSING_NOTE",
    "CALL_STOP_REASONS",
    "Episode",
    "EpisodeCancelled",
    "FINAL_MARGIN_SEC",
    "FINAL_NOTES",
    "MAX_LOST_CALLS",
    "Step",
    "TIMED_OUT",
    "TURNED_AWAY",
    "cache_tokens",
    "run_episode",
]

Stop = Literal["answered", "forced_final", "refusal", "cut_off"]
ForcedBy = Literal["cut_off", "lost_call", "max_turns", "max_total_tokens", "max_usd", "deadline"]

# The user note that precedes the forced last call: one per cause, each saying only what is true of that
# cause, all ending in the same sentence. The limits are named as the tool guide names them ("replies",
# "time and size limits") and carry no number: token and dollar figures differ per model.
CLOSING_NOTE = f"No more tool calls can be made. Reply now{FINAL_ANSWER.removeprefix('reply')}."
FINAL_NOTES: dict[ForcedBy, str] = {
    "cut_off": (
        "Your last reply was cut off at the output limit before it was complete, and none of its tool "
        "calls ran. " + CLOSING_NOTE
    ),
    "lost_call": "Your last reply announced a tool call that did not arrive. " + CLOSING_NOTE,
    "max_turns": "This is your last reply for this question. " + CLOSING_NOTE,
    "max_total_tokens": "The size limit of this run is reached. " + CLOSING_NOTE,
    "max_usd": "The size limit of this run is reached. " + CLOSING_NOTE,
    "deadline": "The time limit of this run is nearly reached. " + CLOSING_NOTE,
}
# The forced last call may run this long past `deadline`. The caller's own limits have to lie beyond it:
# harbor_atlas_agent.RUN_MARGIN_SEC, and beyond that harbor_job.ATLAS_TIMEOUT_MARGIN_SEC.
FINAL_MARGIN_SEC = 270.0
NOT_RUN = "not_run"  # the `error` of a call the loop did not run (cut-off reply, or the forced last call)
TIMED_OUT = "timed_out"  # the `stop_reason` of the stand-in for a reply that did not come in its time
TURNED_AWAY = "turned_away"  # the same for a turn the provider turned away with a short wait
# The providers' words for a reply that ends in a tool call. A reply that ends so and holds no call lost it
# (Claude Sonnet 5.5 does this now and then: only thinking came, or text with stray tool markup). It is no
# answer. It is dropped and the same request is made again, at most MAX_LOST_CALLS times in an episode.
CALL_STOP_REASONS = frozenset({"tool_use", "tool_calls"})
MAX_LOST_CALLS = 3


class EpisodeCancelled(RuntimeError):
    """The caller's `cancelled()` turned true: the loop stopped without making another model call."""


@dataclass(frozen=True, slots=True)
class ActionStep:
    """One tool call of a turn and what it was answered with."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    observation: str  # the text the model was sent for this call ("" when the call was not answered)
    error: str | None  # the observation's error code, or NOT_RUN
    ran: bool  # False: the Toolbox never saw the call
    log: dict[str, Any] | None = None  # the Toolbox's log line (never shown to the model)


@dataclass(frozen=True, slots=True)
class Step:
    """One turn: the model call and the actions it asked for."""

    turn: int
    text: str
    actions: tuple[ActionStep, ...]
    completion: Completion
    forced_by: ForcedBy | None  # set on the forced last call
    note: str | None  # the user note the loop put before this call
    kept: bool  # False: a reply left out of the history (cut off with calls pending, or never arrived)
    asked_at: str  # ISO 8601, UTC
    answered_at: str
    # True: the call ran out of its time and returned nothing. `completion` is then a stand-in with no
    # text, tokens or cost: the provider reports none for a reply it did not finish, and bills them.
    timed_out: bool = False
    # True: the provider turned the call away and asked for a short wait past the acting time (module
    # docstring). `completion` is a stand-in here too, and nothing was billed: no reply was begun.
    turned_away: bool = False
    # True: the reply said it ended in a tool call and held none (CALL_STOP_REASONS). Billed as any reply.
    lost_call: bool = False

    @property
    def input_tokens(self) -> int:
        return self.completion.input_tokens

    @property
    def output_tokens(self) -> int:
        return self.completion.output_tokens

    @property
    def cost_usd(self) -> float | None:
        return self.completion.cost_usd

    @property
    def latency_s(self) -> float:
        return self.completion.latency_s


@dataclass(slots=True)
class Episode:
    """A finished episode. `cost_usd` is None when any call's price is unknown (`known_usd` is the part
    that is known, which is what `max_usd` is checked against)."""

    answer_text: str
    stop: Stop
    forced_by: ForcedBy | None
    steps: list[Step]
    turns: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    known_usd: float
    latency_s: float
    calls_not_run: int  # tool calls the Toolbox never saw: unreadable arguments, cut-off or forced turn
    timed_out_turns: int = 0  # acting turns that ran out of time (`Step.timed_out`; 0 or 1), in no total
    turned_away_turns: int = 0  # acting turns the provider told to wait (`Step.turned_away`; 0 or 1)
    lost_call_turns: int = 0  # acting turns whose tool call did not arrive (`Step.lost_call`)
    cache_read_input_tokens: int | None = None  # the part of `input_tokens` read from the prompt cache
    cache_creation_input_tokens: int | None = None  # the part of `input_tokens` written to it
    actions: list[dict[str, Any]] = field(default_factory=list)  # the Toolbox's log
    counters: dict[str, Any] = field(default_factory=dict)  # the Toolbox's counters


def run_episode(
    spec: RoleSpec,
    instruction: str,
    toolbox: Toolbox,
    profile: AtlasProfile,
    *,
    ledger: Ledger | None = None,
    deadline: float,
    on_step: Callable[[Step], None] | None = None,
    complete: Callable[..., Completion] | None = None,
    clock: Callable[[], float] = time.monotonic,
    cancelled: Callable[[], bool] | None = None,
) -> Episode:
    """Run one question to its final answer.

    `deadline` is a reading of `clock` (default `time.monotonic`): the moment the whole episode should be
    over. The model acts until `final_answer_reserve_sec` before it and the last call may run
    `FINAL_MARGIN_SEC` past it (module docstring); every call is given the time it has as `timeout_s`.
    Raises `llm.LLMTimeout` when the last call does not end in its time and `llm.LLMError` when a call
    fails, which includes `llm.RetryAfterTooLong`: the provider asked for a longer wait than the call had
    left (from the last call always; from an acting turn unless the wait is a short one, module
    docstring). `complete` stands in for `llm.complete` (the default, looked up when the
    episode starts).
    `on_step` is called after every turn, once its actions have run. `cancelled` is polled before and
    after every model call; when it turns true the loop raises EpisodeCancelled, so a caller that gave up
    (a Harbor timeout) is not left with a thread that keeps calling the model. A ledger with a budget of
    its own would raise `BudgetExceeded` before the forced last call: give `max_usd` through the profile
    instead.
    """
    complete = complete or llm.complete
    budgets = profile.budgets
    # No guide (no action is offered: the control) means no system message, and the instruction then goes
    # as the plain string the single-shot agent sends, so the control's request is that agent's request.
    system = toolbox.guide() or None
    specs = toolbox.specs()
    history: list[dict] = [llm.user_message(spec, instruction)]
    steps: list[Step] = []
    tokens, known_usd = 0, 0.0
    after_cut_off = after_timeout = False
    lost_calls = 0
    acting_ends = deadline - budgets.final_answer_reserve_sec
    # An acting turn is not started with less than this left of the acting time. Read when the episode
    # starts, from the one place that defines it: a profile is checked against the same number.
    min_turn = config.MIN_TURN_SEC

    def stopped() -> None:
        if cancelled is not None and cancelled():
            raise EpisodeCancelled(f"cancelled after {len(steps)} turns")

    while True:
        turn = len(steps) + 1
        forced_by: ForcedBy | None = None
        if after_cut_off:
            forced_by = "cut_off"
        elif lost_calls > MAX_LOST_CALLS:
            forced_by = "lost_call"
        elif after_timeout:
            forced_by = "deadline"
        elif turn >= budgets.max_turns:
            forced_by = "max_turns"
        elif tokens >= budgets.max_total_tokens:
            forced_by = "max_total_tokens"
        elif known_usd >= budgets.max_usd:
            forced_by = "max_usd"
        elif acting_ends - clock() < min_turn:
            forced_by = "deadline"
        note = None
        if forced_by is not None:
            note = FINAL_NOTES[forced_by]
            history.append(llm.user_message(spec, note))

        stopped()
        asked_at, asked = _now(), clock()
        # A call that no other call can follow has the answering call's time: the forced call, and any
        # call that offers no tool.
        last = forced_by is not None or not specs
        try:
            reply = complete(
                spec,
                instruction if not specs and len(history) == 1 else history,
                role=SOLVER_ROLE,
                system=system,
                ledger=ledger,
                tag=f"turn-{turn}",
                tools=specs,
                tool_choice="none" if forced_by else "auto",
                timeout_s=(deadline + FINAL_MARGIN_SEC if last else acting_ends) - asked,
            )
        except (llm.RetryAfterTooLong, llm.LLMTimeout) as failed:
            if last:
                raise
            # The provider turned the request away and asked for a longer wait than the acting turn had
            # left: no time was used up. Checked before anything else the error may be. A wait no longer
            # than the reserve, which the forced call can sit out and still have a turn's time to answer
            # in, ends the acting time. A longer one is a quota, or would be told to the forced call too:
            # the episode fails.
            away = isinstance(failed, llm.RetryAfterTooLong)
            if away and not _fits(
                failed.retry_after_s,
                min(budgets.final_answer_reserve_sec, deadline + FINAL_MARGIN_SEC - clock() - min_turn),
            ):
                raise
            # Nothing came back, so nothing enters the history; what is left of the time is the answer's.
            stopped()
            after_timeout = True
            lost = _no_reply(spec, clock() - asked, TURNED_AWAY if away else TIMED_OUT)
            kind = {"turned_away": True} if away else {"timed_out": True}
            steps.append(Step(turn, "", (), lost, None, None, False, asked_at, _now(), **kind))
            if on_step is not None:
                on_step(steps[-1])
            continue
        stopped()
        tokens += reply.input_tokens + reply.output_tokens
        known_usd += reply.cost_usd or 0.0
        calls = reply.tool_calls
        cut = llm.was_cut_off(reply)
        lost_call = not last and not calls and not reply.refusal and reply.stop_reason in CALL_STOP_REASONS

        stop: Stop | None = None
        kept = True
        if reply.refusal:
            stop = "refusal"
        elif lost_call:
            kept, lost_calls = False, lost_calls + 1
        elif forced_by is not None or not calls:
            stop = "cut_off" if cut else "forced_final" if forced_by is not None else "answered"
        if stop is not None or lost_call:
            actions = tuple(_not_run(call) for call in calls)
        elif cut:
            actions, kept, after_cut_off = tuple(_not_run(call) for call in calls), False, True
        else:
            actions = tuple(_act(toolbox, call) for call in calls)
            history += llm.assistant_history(spec, reply)
            history += llm.tool_results(
                spec,
                [(call, action.observation) for call, action in zip(calls, actions, strict=True)],
                failed={action.call_id for action in actions if action.error is not None},
            )

        step = Step(
            turn=turn,
            text=reply.text,
            actions=actions,
            completion=reply,
            forced_by=forced_by,
            note=note,
            kept=kept,
            asked_at=asked_at,
            answered_at=_now(),
            lost_call=lost_call,
        )
        steps.append(step)
        if on_step is not None:
            on_step(step)
        if stop is not None:
            costs = [each.cost_usd for each in steps]
            replies = [each.completion for each in steps]
            return Episode(
                answer_text=reply.text,
                stop=stop,
                forced_by=forced_by,
                steps=steps,
                turns=len(steps),
                input_tokens=sum(each.input_tokens for each in steps),
                output_tokens=sum(each.output_tokens for each in steps),
                cost_usd=None if None in costs else sum(costs),
                known_usd=known_usd,
                latency_s=round(sum(each.latency_s for each in steps), 3),
                calls_not_run=sum(not action.ran for each in steps for action in each.actions),
                timed_out_turns=sum(each.timed_out for each in steps),
                turned_away_turns=sum(each.turned_away for each in steps),
                lost_call_turns=sum(each.lost_call for each in steps),
                cache_read_input_tokens=cache_tokens(replies, "cache_read_input_tokens"),
                cache_creation_input_tokens=cache_tokens(replies, "cache_creation_input_tokens"),
                actions=list(toolbox.log),
                counters=toolbox.counters(),
            )


def _act(toolbox: Toolbox, call: llm.ToolCall) -> ActionStep:
    """Run one call, or answer it with `bad_argument` when its arguments could not be read."""
    if call.arguments_error is not None:
        observation = {
            "error": {
                "code": "bad_argument",
                "message": f"{call.arguments_error}; write the arguments again as one JSON object",
            },
            "budget": {"actions_left": toolbox.actions_left, "reveals_left": toolbox.reveals_left},
        }
        return ActionStep(call.id, call.name, call.arguments, encode(observation), "bad_argument", ran=False)
    result = toolbox.call(call.name, call.arguments)
    return ActionStep(
        call.id, call.name, call.arguments, result.text, result.log.get("error"), ran=True, log=result.log
    )


def _not_run(call: llm.ToolCall) -> ActionStep:
    return ActionStep(call.id, call.name, call.arguments, "", NOT_RUN, ran=False)


def _fits(wait: float | None, room: float) -> bool:
    """Whether a wait the provider asked for (seconds; None: it named none) is over within `room`."""
    return wait is not None and wait <= room


def _no_reply(spec: RoleSpec, seconds: float, stop_reason: str) -> Completion:
    """What stands in a Step for the reply of a call that ran out of time (`Step.timed_out`, TIMED_OUT),
    or was told to wait past the acting time (`Step.turned_away`, TURNED_AWAY)."""
    return Completion(
        text="",
        parsed=None,
        refusal=False,
        refusal_category=None,
        model=spec.model,
        fallback_used=False,
        stop_reason=stop_reason,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        latency_s=round(seconds, 3),
    )


def cache_tokens(replies: Iterable[Completion], name: str) -> int | None:
    """One of the two prompt-cache counts (`cache_read_input_tokens`, `cache_creation_input_tokens`)
    summed over `replies`, or None when none of them reports it."""
    counts = [count for reply in replies if (count := getattr(reply, name)) is not None]
    return sum(counts) if counts else None


def _now() -> str:
    return datetime.now(UTC).isoformat()
