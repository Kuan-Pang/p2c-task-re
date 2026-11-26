"""The oracle agent's loop: model -> oracle calls -> observations -> ... -> the answer envelope (no Harbor).

    toolbox = open_toolbox(profile, TaskRef(task_id, paper_id), answer_schema)
    episode = run_oracle_episode(spec, instruction, toolbox, profile, ledger=ledger,
                                 deadline=time.monotonic() + profile.budgets.deadline_sec)
    episode.answer_text      # what answer.json holds: the envelope as JSON, or the raw last text
    episode.stop             # submitted | answered | forced_final | refusal | cut_off
    episode.answer_source    # submit_answer | reply_json | forced_schema | forced_extract | forced_retry
                             # | raw

There is no command for this module: `p2c_task_re.exp_oracle.agent.OracleAgent` runs it inside a Harbor
trial, and tests/test_exp_oracle_episode.py drives it with a scripted stand-in for `llm.complete`.

It is the atlas harness's loop (`atlas/episode.py`, which this module reads from and does not change) with
an answer at its end. A turn's `Step` and `ActionStep` are the atlas loop's, so the atlas agent's
`trajectory_of` renders an oracle trajectory unchanged. One turn is one model call. The system message is
`toolbox.guide()`, the first user turn the instruction verbatim, and every acting turn offers
`toolbox.specs()`. Before each turn the toolbox is told how many replies are left after it
(`toolbox.replies_left`), because every observation shows it. A reply's tool calls run in order.

The answer is taken in this order:

    submitted      a `submit_answer` the toolbox accepted (`OracleResult.submitted`). The calls of the same
                   reply after it are not run (`ActionStep.ran` False).
    answered       a reply with no tool call whose text holds an answer envelope that validates: the last
                   balanced `{...}` in it (bare or in a fenced block) that parses as a JSON object with an
                   `answer` object (`extract_envelope`). A reply with neither is sent `NUDGE`, while
                   `answer.nudges` are left and the next reply is not the last one; otherwise the last
                   call is forced (`forced_by: nudges`).
    forced_final   the last call: a user note (`FINAL_NOTES`, one per cause) saying the tools are off and
                   to reply with only the answer object, then one call with tool_choice "none" and
                   `schema=` the envelope (`envelope_schema`). Its `parsed` object, else the envelope found
                   in its text, is the answer. When neither validates, or the structured-output call
                   fails with an `llm.LLMError` that is no timeout and no wait, the call is made once more
                   without a schema, at effort "none" for the `vllm` provider and at the same effort for
                   the others, and its text is read the same way. When that finds nothing either, the
                   answer is the raw text of the last reply (`answer_source: raw`); it grades as invalid.
    refusal        the provider reported a refusal: its text is the answer, as it stands
    cut_off        the forced last reply stopped at the output cap: read as the forced final's

The last call is forced (`forced_by`) when it is the last reply (`max_turns`, which wins over the others),
when the trial's tokens or dollars reach their cap, when the acting time is over (`deadline`), after a reply
cut off at the output cap (`cut_off`: such a reply is dropped whole, none of its calls run, and it does not
enter the history), after more than `MAX_LOST_CALLS` replies that announced a tool call and held none
(`lost_call`: each is dropped and the same request made again), or when no nudge is left (`nudges`).

The forced call keeps the tools in the request, with tool_choice "none". For the `vllm` provider that is the
request with no tools (llm.complete sends none on such a turn) and `response_format` json_schema; for the
other providers a history that holds tool calls needs the tools beside it (llm.py), so tools=None would be
refused there.

Time, as in atlas/episode.py: the model acts until `deadline - final_answer_reserve_sec`, each acting turn
with what is left of that as its `timeout_s`, and no acting turn is started with less than
`atlas.config.MIN_TURN_SEC` left. An `llm.LLMTimeout` on an acting turn drops it (`Step.timed_out`) and the
next call is the forced one, which may run until `deadline + FINAL_MARGIN_SEC`. An `llm.LLMTimeout` on the
forced call is raised. A provider's wait (`llm.RetryAfterTooLong`) is handled as atlas/episode.py does: a
short one on an acting turn ends the acting time (`Step.turned_away`), any other is raised. The second
forced call (the one without a schema) is made only with time left; when it fails, the first one's text
is the answer, and when there is no first one, its error is raised.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from p2c_task_re import llm
from p2c_task_re.atlas import config as atlas_config
from p2c_task_re.atlas.episode import (  # the atlas loop's own small helpers, read as they are
    CALL_STOP_REASONS,
    FINAL_MARGIN_SEC,
    MAX_LOST_CALLS,
    NOT_RUN,
    TIMED_OUT,
    TURNED_AWAY,
    ActionStep,
    EpisodeCancelled,
    Step,
    _fits,
    _no_reply,
    _now,
    cache_tokens,
)
from p2c_task_re.atlas.tools import encode
from p2c_task_re.evaluate import SOLVER_ROLE
from p2c_task_re.exp_oracle.config import OracleProfile
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import Completion, RoleSpec

if TYPE_CHECKING:
    from p2c_task_re.exp_oracle.tools import OracleToolbox

__all__ = [
    "AnswerSource",
    "CLOSING_NOTE",
    "FINAL_NOTES",
    "ForcedBy",
    "NUDGE",
    "OracleEpisode",
    "Stop",
    "answer_problems",
    "envelope_of",
    "envelope_schema",
    "extract_envelope",
    "run_oracle_episode",
]

Stop = Literal["submitted", "answered", "forced_final", "refusal", "cut_off"]
ForcedBy = Literal["max_turns", "max_total_tokens", "max_usd", "deadline", "cut_off", "lost_call", "nudges"]
AnswerSource = Literal[
    "submit_answer", "reply_json", "forced_schema", "forced_extract", "forced_retry", "raw"
]

NUDGE = "No tool call and no valid answer object: call submit_answer with your answer."
CLOSING_NOTE = (
    "The tools are off now. Reply with only the answer object, "
    '{"answer": <the object the Answer format shows>, "rationale": "<your reasons>"}, and nothing else.'
)
FINAL_NOTES: dict[ForcedBy, str] = {
    "max_turns": "This is your last reply for this question. " + CLOSING_NOTE,
    "max_total_tokens": "The size limit of this run is reached. " + CLOSING_NOTE,
    "max_usd": "The size limit of this run is reached. " + CLOSING_NOTE,
    "deadline": "The time limit of this run is nearly reached. " + CLOSING_NOTE,
    "cut_off": (
        "Your last reply was cut off at the output limit before it was complete, and none of its tool "
        "calls ran. " + CLOSING_NOTE
    ),
    "lost_call": "Your last reply announced a tool call that did not arrive. " + CLOSING_NOTE,
    "nudges": "Your reply held no tool call and no valid answer object. " + CLOSING_NOTE,
}


@dataclass(slots=True)
class OracleEpisode:
    """A finished episode. `cost_usd` is None when any call's price is unknown (`known_usd` is the part
    that is known, which is what `max_usd` is checked against)."""

    answer_text: str  # what answer.json holds: json.dumps(envelope), or the raw last text
    envelope: dict[str, Any] | None  # {"answer": ..., "rationale": ...}, None when none was found
    stop: Stop
    forced_by: ForcedBy | None
    steps: list[Step]
    turns: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    known_usd: float
    latency_s: float
    calls_not_run: int  # tool calls the toolbox never saw: unreadable, cut off, after a submit, forced turn
    nudges: int  # NUDGE notes sent
    invalid_answers: int  # submit_answer calls the toolbox refused as invalid
    answer_source: AnswerSource
    timed_out_turns: int = 0
    turned_away_turns: int = 0
    lost_call_turns: int = 0
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    actions: list[dict[str, Any]] = field(default_factory=list)  # the toolbox's log
    counters: dict[str, Any] = field(default_factory=dict)  # the toolbox's counters


def envelope_schema(answer_schema: dict[str, Any] | None) -> dict[str, Any]:
    """The schema of the whole answer envelope, as the forced last call asks for it."""
    return {
        "type": "object",
        "properties": {
            "answer": answer_schema if answer_schema is not None else {"type": "object"},
            "rationale": {"type": "string"},
        },
        "required": ["answer", "rationale"],
        "additionalProperties": False,
    }


def run_oracle_episode(
    spec: RoleSpec,
    instruction: str,
    toolbox: OracleToolbox,
    profile: OracleProfile,
    *,
    ledger: Ledger | None = None,
    deadline: float,
    on_step: Callable[[Step], None] | None = None,
    complete: Callable[..., Completion] | None = None,
    clock: Callable[[], float] = time.monotonic,
    cancelled: Callable[[], bool] | None = None,
) -> OracleEpisode:
    """Run one question to its answer envelope (module docstring).

    `deadline` is a reading of `clock`: the moment the whole episode should be over. Raises `llm.LLMTimeout`
    when the forced call does not end in its time, and `llm.LLMError` when a call fails (from an acting
    turn, any error but a timeout and a short wait; from the forced call, any error the call without a
    schema could not stand in for). `complete` stands in for `llm.complete` (the default, looked up when the
    episode starts). `on_step` is called after every turn, once its calls have run. `cancelled` is polled
    before and after every model call; when it turns true the loop raises `EpisodeCancelled`.
    """
    complete = complete or llm.complete
    budgets, answers = profile.budgets, profile.answer
    schema = toolbox.answer_schema
    system = toolbox.guide()
    specs = toolbox.specs()
    history: list[dict] = [llm.user_message(spec, instruction)]
    steps: list[Step] = []
    tokens, known_usd = 0, 0.0
    pending: ForcedBy | None = None  # what forces the next call, when something already does
    lost_calls = nudges = granted = 0  # nudges: NUDGE notes sent; granted: replies that earned one
    acting_ends = deadline - budgets.final_answer_reserve_sec
    min_turn = atlas_config.MIN_TURN_SEC
    note: str | None = None  # a user note to put before the next call (a nudge)

    def stopped() -> None:
        if cancelled is not None and cancelled():
            raise EpisodeCancelled(f"cancelled after {len(steps)} turns")

    def record(step: Step) -> None:
        steps.append(step)
        if on_step is not None:
            on_step(step)

    def finish(
        stop: Stop, forced_by: ForcedBy | None, envelope: dict | None, source: AnswerSource, raw: str
    ) -> OracleEpisode:
        costs = [each.cost_usd for each in steps]
        replies = [each.completion for each in steps]
        counters = toolbox.counters()
        return OracleEpisode(
            answer_text=json.dumps(envelope, ensure_ascii=False) if envelope is not None else raw,
            envelope=envelope,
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
            nudges=nudges,
            invalid_answers=int(counters.get("invalid_answers", 0)),
            answer_source=source,
            timed_out_turns=sum(each.timed_out for each in steps),
            turned_away_turns=sum(each.turned_away for each in steps),
            lost_call_turns=sum(each.lost_call for each in steps),
            cache_read_input_tokens=cache_tokens(replies, "cache_read_input_tokens"),
            cache_creation_input_tokens=cache_tokens(replies, "cache_creation_input_tokens"),
            actions=list(toolbox.log),
            counters=counters,
        )

    while True:
        turn = len(steps) + 1
        forced_by: ForcedBy | None = None
        if turn >= budgets.max_turns:
            forced_by = "max_turns"
        elif pending is not None:
            forced_by = pending
        elif tokens >= budgets.max_total_tokens:
            forced_by = "max_total_tokens"
        elif known_usd >= budgets.max_usd:
            forced_by = "max_usd"
        elif acting_ends - clock() < min_turn:
            forced_by = "deadline"
        if forced_by is not None:
            return _forced_final(
                spec,
                history,
                toolbox,
                forced_by,
                steps,
                complete=complete,
                system=system,
                specs=specs,
                ledger=ledger,
                deadline=deadline,
                clock=clock,
                record=record,
                stopped=stopped,
                finish=finish,
            )

        toolbox.replies_left = budgets.max_turns - turn
        if note is not None:
            history.append(llm.user_message(spec, note))
            if note == NUDGE:
                nudges += 1
        sent_note, note = note, None
        stopped()
        asked_at, asked = _now(), clock()
        try:
            reply = complete(
                spec,
                history,
                role=SOLVER_ROLE,
                system=system,
                ledger=ledger,
                tag=f"turn-{turn}",
                tools=specs,
                tool_choice="auto",
                timeout_s=acting_ends - asked,
            )
        except (llm.RetryAfterTooLong, llm.LLMTimeout) as failed:
            # As atlas/episode.py: a short wait ends the acting time, a longer one fails the episode; a
            # turn out of time is dropped and the next call is the forced one.
            away = isinstance(failed, llm.RetryAfterTooLong)
            if away and not _fits(
                failed.retry_after_s,
                min(budgets.final_answer_reserve_sec, deadline + FINAL_MARGIN_SEC - clock() - min_turn),
            ):
                raise
            stopped()
            pending = "deadline"
            lost = _no_reply(spec, clock() - asked, TURNED_AWAY if away else TIMED_OUT)
            kind = {"turned_away": True} if away else {"timed_out": True}
            record(Step(turn, "", (), lost, None, sent_note, False, asked_at, _now(), **kind))
            continue
        stopped()
        tokens += reply.input_tokens + reply.output_tokens
        known_usd += reply.cost_usd or 0.0
        calls = reply.tool_calls
        cut = llm.was_cut_off(reply)
        lost_call = not calls and not reply.refusal and reply.stop_reason in CALL_STOP_REASONS

        if reply.refusal:
            record(_step(turn, reply, tuple(_not_run(call) for call in calls), sent_note, True, asked_at))
            envelope = extract_envelope(reply.text, schema)
            return finish("refusal", None, envelope, "reply_json" if envelope else "raw", reply.text)
        if lost_call:
            lost_calls += 1
            record(_step(turn, reply, (), sent_note, False, asked_at, lost_call=True))
            if lost_calls > MAX_LOST_CALLS:
                pending = "lost_call"
            continue
        if calls and cut:
            record(_step(turn, reply, tuple(_not_run(call) for call in calls), sent_note, False, asked_at))
            pending = "cut_off"
            continue
        if not calls:
            envelope = extract_envelope(reply.text, schema)
            if envelope is not None:
                record(_step(turn, reply, (), sent_note, True, asked_at))
                return finish("answered", None, envelope, "reply_json", reply.text)
            if cut:  # a cut-off text: nothing half-written goes back
                record(_step(turn, reply, (), sent_note, False, asked_at))
                pending = "cut_off"
                continue
            record(_step(turn, reply, (), sent_note, True, asked_at))
            history += llm.assistant_history(spec, reply)
            # Counted in `nudges` only when it is sent: a safety stop can force the next call first.
            if granted < answers.nudges and turn + 1 < budgets.max_turns:
                granted += 1
                note = NUDGE
            else:
                pending = "nudges"
            continue

        actions: list[ActionStep] = []
        submitted: dict | None = None
        for call in calls:
            if submitted is not None:
                actions.append(_not_run(call))
                continue
            action, accepted = _act(toolbox, call)
            actions.append(action)
            submitted = accepted
        if submitted is not None:
            record(_step(turn, reply, tuple(actions), sent_note, True, asked_at))
            return finish("submitted", None, dict(submitted), "submit_answer", reply.text)
        history += llm.assistant_history(spec, reply)
        history += llm.tool_results(
            spec,
            [(call, action.observation) for call, action in zip(calls, actions, strict=True)],
            failed={action.call_id for action in actions if action.error is not None},
        )
        record(_step(turn, reply, tuple(actions), sent_note, True, asked_at))


def _forced_final(
    spec: RoleSpec,
    history: list[dict],
    toolbox: OracleToolbox,
    forced_by: ForcedBy,
    steps: list[Step],
    *,
    complete: Callable[..., Completion],
    system: str,
    specs: list[llm.ToolSpec],
    ledger: Ledger | None,
    deadline: float,
    clock: Callable[[], float],
    record: Callable[[Step], None],
    stopped: Callable[[], None],
    finish: Callable[..., OracleEpisode],
) -> OracleEpisode:
    """The last call, with the tools off, and its one retry without a schema (module docstring)."""
    schema = toolbox.answer_schema
    note = FINAL_NOTES[forced_by]
    history.append(llm.user_message(spec, note))
    toolbox.replies_left = 0
    ends = deadline + FINAL_MARGIN_SEC

    def ask(call_spec: RoleSpec, with_schema: bool, retry: bool, step_note: str | None) -> Completion:
        stopped()
        turn = len(steps) + 1
        asked_at = _now()
        reply = complete(
            call_spec,
            history,
            role=SOLVER_ROLE,
            system=system,
            ledger=ledger,
            tag=f"turn-{turn}-retry" if retry else f"turn-{turn}",
            tools=specs,
            tool_choice="none",
            schema=envelope_schema(schema) if with_schema else None,
            timeout_s=ends - clock(),
        )
        stopped()
        actions = tuple(_not_run(call) for call in reply.tool_calls)
        record(Step(turn, reply.text, actions, reply, forced_by, step_note, True, asked_at, _now()))
        return reply

    def stop_of(reply: Completion) -> Stop:
        return "cut_off" if llm.was_cut_off(reply) else "forced_final"

    first: Completion | None = None
    try:
        first = ask(spec, True, False, note)
    except (llm.LLMTimeout, llm.RetryAfterTooLong):
        raise
    except llm.LLMError:
        pass  # the structured-output path failed: asked again below without a schema
    if first is not None:
        if first.refusal:
            envelope = extract_envelope(first.text, schema)
            return finish("refusal", forced_by, envelope, "forced_extract" if envelope else "raw", first.text)
        if isinstance(first.parsed, dict) and (envelope := envelope_of(first.parsed, schema)) is not None:
            return finish(stop_of(first), forced_by, envelope, "forced_schema", first.text)
        if (envelope := extract_envelope(first.text, schema)) is not None:
            return finish(stop_of(first), forced_by, envelope, "forced_extract", first.text)
        if ends - clock() <= 0:
            return finish(stop_of(first), forced_by, None, "raw", first.text)

    retry_spec = spec.model_copy(update={"effort": "none"}) if spec.provider == "vllm" else spec
    try:
        second = ask(retry_spec, False, True, None if first is not None else note)
    except llm.LLMError:
        if first is None:
            raise
        return finish(stop_of(first), forced_by, None, "raw", first.text)
    if second.refusal:
        envelope = extract_envelope(second.text, schema)
        return finish("refusal", forced_by, envelope, "forced_retry" if envelope else "raw", second.text)
    envelope = extract_envelope(second.text, schema)
    return finish(stop_of(second), forced_by, envelope, "forced_retry" if envelope else "raw", second.text)


def _step(
    turn: int,
    reply: Completion,
    actions: tuple[ActionStep, ...],
    note: str | None,
    kept: bool,
    asked_at: str,
    *,
    lost_call: bool = False,
) -> Step:
    """The Step of an acting turn that came back."""
    return Step(
        turn=turn,
        text=reply.text,
        actions=actions,
        completion=reply,
        forced_by=None,
        note=note,
        kept=kept,
        asked_at=asked_at,
        answered_at=_now(),
        lost_call=lost_call,
    )


def _act(toolbox: OracleToolbox, call: llm.ToolCall) -> tuple[ActionStep, dict | None]:
    """Run one call, or answer it with `bad_argument` when its arguments could not be read. Also returns
    the envelope the toolbox accepted, when the call was a `submit_answer` it took."""
    if call.arguments_error is not None:
        observation = {
            "error": {
                "code": "bad_argument",
                "message": f"{call.arguments_error}; write the arguments again as one JSON object",
            },
            "budget": {"calls_left": toolbox.calls_left, "replies_left": toolbox.replies_left},
        }
        action = ActionStep(
            call.id, call.name, call.arguments, encode(observation), "bad_argument", ran=False
        )
        return action, None
    result = toolbox.call(call.name, call.arguments)
    error = result.log.get("error") if isinstance(result.log, dict) else None
    action = ActionStep(call.id, call.name, call.arguments, result.text, error, ran=True, log=result.log)
    return action, result.submitted


def _not_run(call: llm.ToolCall) -> ActionStep:
    return ActionStep(call.id, call.name, call.arguments, "", NOT_RUN, ran=False)


# --- the answer envelope -----------------------------------------------------------------------------


def envelope_of(value: Any, schema: dict[str, Any] | None) -> dict[str, Any] | None:
    """`{"answer": ..., "rationale": ...}` from a parsed object, when its `answer` validates against the
    task's answer schema (an object, when there is none) and its `rationale`, if any, is a string; else
    None. A missing rationale is taken as ""; other keys are dropped."""
    if not isinstance(value, dict) or not isinstance(value.get("answer"), dict):
        return None
    rationale = value.get("rationale", "")
    if not isinstance(rationale, str):
        return None
    if answer_problems(value["answer"], schema or {"type": "object"}):
        return None
    return {"answer": value["answer"], "rationale": rationale}


def extract_envelope(text: str, schema: dict[str, Any] | None) -> dict[str, Any] | None:
    """The answer envelope a reply's text holds: of the balanced `{...}` spans that parse as JSON objects
    with an `answer` object (outermost first, so an envelope's inner objects are not read on their own),
    the last one, when it validates (`envelope_of`). A fenced block is found like a bare one."""
    found: Any = None
    for value in _json_objects(text):
        if isinstance(value.get("answer"), dict):
            found = value
    return None if found is None else envelope_of(found, schema)


def _json_objects(text: str) -> Iterator[dict[str, Any]]:
    """Every balanced `{...}` of `text` that parses as a JSON object, left to right; the inside of one that
    parses is not searched again."""
    at = 0
    while (start := text.find("{", at)) != -1:
        end = _closing(text, start)
        if end is not None:
            try:
                value = json.loads(text[start : end + 1])
            except (json.JSONDecodeError, RecursionError):
                value = None
            if isinstance(value, dict):
                yield value
                at = end + 1
                continue
        at = start + 1


def _closing(text: str, start: int) -> int | None:
    """The index of the `}` that closes the `{` at `start`, reading JSON strings as strings."""
    depth, quoted, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
    "null": (type(None),),
}


def answer_problems(value: Any, schema: dict[str, Any], path: str = "answer") -> list[str]:
    """What keeps `value` from fitting `schema`, one line each (empty: it fits). It reads the subset of
    JSON schema `families.answer_fields_schema` writes (type, properties, required, additionalProperties,
    enum, items, minItems, maxItems, minLength) and ignores every other keyword."""
    kind = schema.get("type")
    if isinstance(kind, str) and kind in _TYPES:
        number = kind in ("integer", "number")
        if not isinstance(value, _TYPES[kind]) or (number and isinstance(value, bool)):
            return [f"{path} must be of type {kind}, not {type(value).__name__}"]
    problems: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path} must be one of {schema['enum']}, not {value!r}")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        problems.append(f"{path} must be at least {schema['minLength']} characters long")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{path} needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{path} takes at most {schema['maxItems']} items")
        if isinstance(items := schema.get("items"), dict):
            for index, item in enumerate(value):
                problems += answer_problems(item, items, f"{path}[{index}]")
    if isinstance(value, dict):
        properties = schema.get("properties") or {}
        for key in schema.get("required") or ():
            if key not in value:
                problems.append(f"{path}.{key} is missing")
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in properties:
                problems += answer_problems(item, properties[key], f"{path}.{key}")
            elif extra is False:
                problems.append(f"{path}.{key} is not a key of the answer")
            elif isinstance(extra, dict):
                problems += answer_problems(item, extra, f"{path}.{key}")
    return problems
