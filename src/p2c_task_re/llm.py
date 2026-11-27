"""Provider calls for every LLM role: Anthropic Messages and OpenAI Responses (PLAN §3 roster, §10 `llm.py`).

`complete()` is the one entry point. It sends no temperature or top_p (Sonnet 5.5 rejects non-default
sampling, so repeated samples are repeated calls) except at the `vllm` provider's effort "none" (below),
requests JSON through each provider's structured-output mode when a schema is given, reports refusals
instead of retrying them, and records every call in the ledger.
Transient errors (429, 5xx, connection) are retried by the SDK clients themselves (`MAX_RETRIES`), which
covers a request until its reply starts. A streamed Anthropic reply that breaks after that is no SDK's to
retry: with tools in the request it is asked for again here (`STREAM_RETRIES`), without them the call fails
as it always did. A call given `timeout_s` ends inside that time or raises `LLMTimeout`: the SDK's retries
are off for it and `_send` does them, inside the time left, each attempt on a thread of its own that the
caller stops waiting for when the time is up (`_in_time`).

Three more providers serve benchmark solvers only (`models.roles.bench`), all through the OpenAI SDK's Chat
Completions client (`CHAT_PROVIDERS`). `google` is Google's OpenAI-compatible Gemini API and `openrouter` is
OpenRouter, each at its own endpoint (`CHAT_ENDPOINTS`). `vllm` is a vLLM server of our own (llm_servers/),
found through the environment (`LOCAL_ENDPOINTS`). `tinker` is a server of ours too
(rl_tinker/src/p2c_rl_tinker/server.py): it samples a model on Tinker, base weights or RL-trained ones, and
answers in vLLM's shape. None of them is a judge or a pipeline role.

The `tinker` provider is the `vllm` provider in everything below (`LOCAL_PROVIDERS`) except its efforts: the
server takes whichever its model has a renderer for (Qwen3.8: low, medium, xhigh; GLM-5.3: low, high, max),
which `TINKER_EFFORTS` repeats so that a RoleSpec naming another is refused before any call (and the server
refuses it with 400 too). "none" is not one of them. The server takes no tools, so the tinker provider is a
single-shot solver only (harbor_job refuses it for the atlas and exp-oracle agents).

The `vllm` provider differs from the other two in six ways:
- Its effort levels are the served model's chat template's (`VLLM_EFFORTS`, Qwen3.8's). "none" turns thinking
  off and sends the model card's non-thinking sampling (`VLLM_NO_THINKING_SAMPLING`). This is the one place
  this module sends sampling parameters; with thinking on, the server applies the model's own defaults.
- A request waits up to `VLLM_TIMEOUT_S` for its reply, because a long reply arrives only once it is done.
- An empty reply is the model's answer and not a failed call: the server is ours, so no flaky host is
  behind it, and asking again would resample a rollout that came out badly.
- The reasoning the server returns goes back with the assistant turn of a tool loop (`CHAT_ECHO_FIELDS`), so
  the template can keep the earlier thinking in the prompt.
- A tool-free turn (`tool_choice="none"`) sends no tools. Qwen3.8's template has no `tool_choice` and would
  still tell the model how to call them, and the server's tool parser deletes a call written on such a turn
  from the reply, leaving it empty. The history's calls and results render without the tools.
- A request the server stopped (`finish_reason` "abort": it was shut down, or preempted, mid-reply) is a
  failed call, not an answer.

Tool calling (the atlas harness) is the same entry point with `tools=[ToolSpec, ...]`. The reply's calls come
back as `Completion.tool_calls`; a loop keeps one history list and never looks at the provider:

    history = [user_message(spec, instruction)]
    reply = complete(spec, history, role=..., system=..., tools=specs)
    history += assistant_history(spec, reply)                     # the turn as the provider wants it back
    history += tool_results(spec, [(call, text) for call in reply.tool_calls])   # one result per call
    final = complete(spec, history, role=..., system=..., tools=specs, tool_choice="none")

Once a history holds tool calls, every later request must pass the same `tools` (use `tool_choice="none"`
for a tool-free turn), and every call of an appended turn needs its result before the next request.

On Anthropic a request with tools asks for the prompt cache (`cache_control`), since each turn of a loop
sends the turns before it again; `Completion.input_tokens` stays the whole prompt and the cost prices the
cached parts at their own rates (`Price`). No other request is changed by this.
"""

import contextlib
import functools
import json
import os
import random
import socket
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Collection, Iterator
from typing import Literal

import anthropic
import httpx2  # the HTTP library both SDKs are built on here: its Timeout, and the errors of a broken stream
import openai
from pydantic import BaseModel, ConfigDict, Field, model_validator

from p2c_task_re.ledger import CallRecord, Ledger

Provider = Literal["anthropic", "openai", "google", "openrouter", "vllm", "tinker"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
# A role's effort (`RoleSpec`): the five, and "none" (thinking off), which only the `vllm` provider takes.
SolverEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
ToolChoice = Literal["auto", "none"]

# The Chat Completions providers: base URL and the environment variable that holds the key.
CHAT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
# A vLLM server of ours (llm_servers/): the environment variables that hold its base URL and its key, which
# `llm-server env` prints. They are read when the provider's client is first made, once per process.
LOCAL_ENDPOINTS: dict[str, tuple[str, str]] = {
    "vllm": ("P2C_VLLM_BASE_URL", "P2C_VLLM_API_KEY"),
    # A Tinker-backed server of ours (rl_tinker/scripts/harbor_eval.sbatch starts one and sets both).
    "tinker": ("P2C_TINKER_BASE_URL", "P2C_TINKER_API_KEY"),
}
# The servers of ours: long waits, an empty reply is the answer, "abort" is a failed call (module docstring).
LOCAL_PROVIDERS = frozenset(LOCAL_ENDPOINTS)
CHAT_PROVIDERS = frozenset({*CHAT_ENDPOINTS, *LOCAL_ENDPOINTS})
# The levels a `tinker` server's model takes: its renderers' (rl_tinker server.RENDERERS), by base model id.
# Trained weights (`<base id>+<run>`) take their base's. A model not listed here is left to the server.
TINKER_EFFORTS: dict[str, frozenset[str]] = {
    "Qwen/Qwen3.8-27B": frozenset({"low", "medium", "xhigh"}),
    "zai-org/GLM-5.3-Flash": frozenset({"low", "high", "max"}),
}
# The levels the `vllm` provider takes. These are Qwen3.8's chat template's: it thinks at low, medium or
# xhigh (its default) and refuses any other level. "none" turns thinking off (`enable_thinking: false`).
VLLM_EFFORTS = frozenset({"none", "low", "medium", "xhigh"})
# Qwen3.8's model card: the sampling for non-thinking mode (top_k 20, as in thinking mode, comes from the
# model's generation_config.json, which the server applies). Thinking mode's sampling is all from there.
VLLM_NO_THINKING_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5}
# How long a `vllm` request waits for its reply. A reply that is not streamed arrives whole at the end:
# 128,000 tokens take 1.5 hours at 23 tokens a second (128 requests at once on 2 A100s). A request queued
# behind the server's `max-num-seqs` waits longer still.
VLLM_TIMEOUT_S = 6 * 3600.0
# Our five effort levels as each Chat Completions provider spells them. Gemini's compatibility layer takes
# `reasoning_effort` up to "high"; OpenRouter's `reasoning.effort` goes up to "xhigh".
CHAT_EFFORT: dict[str, dict[str, str]] = {
    "google": {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"},
    "openrouter": {"low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"},
}
# OpenRouter serves an open-weights model from many hosts at different quantizations (qwen/qwen3.8-27b:
# 25 hosts, 4-bit to 16-bit, on 2026-11-19). A model listed here is served only by the named hosts, in
# order, with no fallback to any other, so its answers come from one deployment: the model maker's own.
OPENROUTER_HOSTS: dict[str, list[str]] = {
    "qwen/qwen3.8-flash": ["Alibaba"],
    "qwen/qwen4-max": ["Alibaba"],
    "qwen/qwen3.8-27b": ["Alibaba"],
    "moonshotai/kimi-k3": ["Moonshot AI"],
    "moonshotai/kimi-k3.1-pro": ["Moonshot AI"],
}
# A reply that ends for one of these reasons may be empty and still be the model's answer.
EMPTY_IS_AN_ANSWER = frozenset({"length", "content_filter"})
# The providers' words for a reply that was cut off: at the output cap, or at the end of the context window.
CUT_OFF_STOP_REASONS = frozenset(
    {"max_tokens", "model_context_window_exceeded", "max_output_tokens", "length"}
)
# What a Chat Completions provider puts on the assistant message beside the standard fields and needs back
# with it on the next request: Gemini's thought signatures, OpenRouter's reasoning blocks. (A tool call's own
# extra fields are echoed whole, whatever they are.)
CHAT_ECHO_FIELDS: dict[str, tuple[str, ...]] = {
    "google": ("extra_content",),
    "openrouter": ("reasoning_details",),
    "vllm": ("reasoning",),  # vLLM's reasoning parser puts the thinking here; the template reads it back
    "tinker": ("reasoning",),  # the Tinker server returns it the same way
}
# Anthropic with tools: how often a paused turn is resumed, and how often a request is sent again after
# the SDK could not read the tool input the model wrote.
PAUSE_RESUMES = 3
TOOL_JSON_RETRIES = 1

MAX_RETRIES = 4
TIMEOUT_S = 900.0
# A call with `timeout_s` waits for the provider as long as it has time left, not `TIMEOUT_S`. These are how
# long one attempt of it may take to connect, and the pause before this module's own retry when the provider
# names none (the first one, doubling up to the cap).
CONNECT_TIMEOUT_S = 10.0
RETRY_PAUSE_S = (0.5, 8.0)
# Anthropic with tools and no `timeout_s`: how often a reply that broke after it had started is asked for
# again. (With `timeout_s` such a failure is one of the `MAX_RETRIES`.)
STREAM_RETRIES = 2
# The error types the Messages API reports inside a stream that another request may not meet.
TRANSIENT_STREAM_ERRORS = frozenset({"overloaded_error", "api_error", "timeout_error", "rate_limit_error"})
# Anthropic's prompt cache: what reading from it and writing to it (5-minute entries) cost, as multiples of
# the input price, for a model whose `Price` names no rate of its own.
CACHE_READ_X = 0.1
CACHE_WRITE_X = 1.25
# How deep a tool call's arguments may nest (an object in a list in an object is three levels). No tool
# takes anything near it; a model that writes more has written nothing that can be run.
MAX_NESTING = 64
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# PLAN §10: the refusal fallback may change the answering model only where its identity does not matter.
FALLBACK_ELIGIBLE_ROLES = frozenset({"generator", "critic", "adversary"})


class Price(BaseModel):
    """USD per million tokens; None = unknown.

    `cache_read` and `cache_write` are the rates for prompt tokens read from and written to Anthropic's
    prompt cache; unset, they are `CACHE_READ_X` and `CACHE_WRITE_X` times `input`. Some models read for less
    than that (the roster entry can say so), so the default errs high.

    `cost_usd` is the list price. Only Anthropic's cache is priced: where a provider caches on its own
    and bills the repeated part of a prompt for less (OpenAI, Gemini), the figure is an upper bound on the
    bill. OpenRouter's figure is the one it billed.
    """

    model_config = ConfigDict(extra="forbid")

    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_write: float | None = None


class RoleSpec(BaseModel):
    """One role entry of `configs/models/*.yaml`."""

    model_config = ConfigDict(extra="forbid")

    provider: Provider
    model: str
    effort: SolverEffort = "high"
    max_tokens: int = 32000
    price_per_mtok: Price = Price()

    @model_validator(mode="after")
    def _effort_is_one_the_provider_takes(self) -> "RoleSpec":
        if self.provider == "vllm" and self.effort not in VLLM_EFFORTS:
            raise ValueError(
                f"the vllm provider takes effort {', '.join(sorted(VLLM_EFFORTS))}, not {self.effort!r} "
                "(Qwen3.8's chat template refuses any other level)"
            )
        if self.provider != "vllm" and self.effort == "none":  # tinker included: its servers think
            raise ValueError(f"effort 'none' is the vllm provider's only, not {self.provider}'s")
        takes = TINKER_EFFORTS.get(self.model.split("+", 1)[0]) if self.provider == "tinker" else None
        if takes is not None and self.effort not in takes:
            raise ValueError(
                f"the tinker server's {self.model.split('+', 1)[0]} takes effort {', '.join(sorted(takes))}, "
                f"not {self.effort!r} (its renderers)"
            )
        return self


class ToolSpec(BaseModel):
    """One tool the model may call. `parameters` is the JSON schema (an object schema) of its arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    parameters: dict


class ToolCall(BaseModel):
    """One call the model asked for; `id` is what its result must name (`tool_results`).

    `arguments_error` is set, and `arguments` is `{}`, when the arguments cannot be trusted: they are not a
    JSON object, they nest deeper than `MAX_NESTING` levels, or the reply was cut off while the call was
    being written. Such a call must not be run; answer it with an error result so the model can write it
    again.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments: dict
    arguments_error: str | None = None


class Completion(BaseModel):
    """One model answer. On a refusal, `text` is whatever was emitted (maybe partial) and `parsed` is None."""

    text: str
    parsed: dict | None
    refusal: bool
    refusal_category: str | None
    model: str  # the model that actually answered; differs from the request when a fallback fired
    served_by: str | None = None  # OpenRouter only: the host that served the call
    fallback_used: bool
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_s: float
    # Tool calling. Both fields stay out of `model_dump()`, so the records written from a Completion
    # (solver.json, Harbor's agent metadata, the trajectory step) are what they were before tools existed;
    # read the attributes. A refused reply reports no calls: a refusal can stop inside one.
    tool_calls: list[ToolCall] = Field(default_factory=list, exclude=True)
    # The reply as provider-format history entries (see `assistant_history`): Anthropic's assistant message
    # with every content block, thinking included, as received; the Responses output items; the Chat
    # assistant message with its `tool_calls`.
    assistant_turn: list[dict] = Field(default_factory=list, exclude=True)
    # Anthropic's prompt cache: how many of `input_tokens` were read from it and how many were written to
    # it. None where the provider reports no such figure (every other provider, today). Out of
    # `model_dump()` like the two fields above.
    cache_read_input_tokens: int | None = Field(default=None, exclude=True)
    cache_creation_input_tokens: int | None = Field(default=None, exclude=True)


class LLMError(RuntimeError):
    """A call that failed after the retries (or with a non-retryable error such as a 400)."""


class LLMTimeout(LLMError):
    """A call given `timeout_s` that did not end in that time. Nothing of a reply is returned, and what the
    provider had generated by then is billed and not counted."""


class RetryAfterTooLong(LLMError):
    """A call given `timeout_s` that the provider told to wait (`retry-after` or `retry-after-ms`, as on a
    429 or 503) for longer than the time the call had left. Not an `LLMTimeout`: no time was used up, the
    provider is turning requests away, and the same request sent again now would be told the same.

    `retry_after_s` is the wait the provider asked for and `left_s` the time the call had left, both in
    seconds (None on an instance made from a message alone).
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None, left_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.left_s = left_s


class IncompleteStream(RuntimeError):
    """A streamed reply whose body ended without the events that close it: not the model's whole reply."""


class _TimeIsUp(Exception):
    """Raised inside a call whose deadline has passed; `complete` reports it as `LLMTimeout`."""


class _AskedToWait(Exception):
    """Raised inside a call whose provider asked for a wait that ends after the deadline; `complete`
    reports it as `RetryAfterTooLong`."""

    def __init__(self, message: str, wait: float, left: float):
        super().__init__(message)
        self.wait, self.left = wait, left


class _TooDeep(Exception):
    """Raised by `_encodable` for a value nested deeper than `MAX_NESTING`."""


# ── roster ────────────────────────────────────────────────────────────────────────────────────────


def load_roster(cfg_models: dict) -> dict[str, RoleSpec | list[RoleSpec] | None]:
    """Turn the resolved `models` config (its `roles:` block) into RoleSpecs; list roles stay lists."""
    _fallback_roles(cfg_models)  # fail at startup on a forbidden `refusal_fallback` entry
    roster: dict[str, RoleSpec | list[RoleSpec] | None] = {}
    for role, value in cfg_models["roles"].items():
        if value is None:
            roster[role] = None
        elif isinstance(value, list):
            roster[role] = [RoleSpec.model_validate(v) for v in value]
        else:
            roster[role] = RoleSpec.model_validate(value)
    return roster


def allows_refusal_fallback(cfg_models: dict, role: str) -> bool:
    """Whether `role` is listed under `refusal_fallback:` and may therefore pass `allow_fallback=True`."""
    return role in _fallback_roles(cfg_models)


def _fallback_roles(cfg_models: dict) -> set[str]:
    listed = set(cfg_models.get("refusal_fallback") or [])
    if forbidden := listed - FALLBACK_ELIGIBLE_ROLES:
        raise ValueError(
            f"refusal_fallback may list only {sorted(FALLBACK_ELIGIBLE_ROLES)}, got {sorted(forbidden)}"
        )
    return listed


# ── calls ─────────────────────────────────────────────────────────────────────────────────────────


@functools.cache
def get_client(provider: Provider) -> anthropic.Anthropic | openai.OpenAI:
    """One SDK client per provider, created on first use; the key comes from the environment."""
    if provider == "anthropic":
        return anthropic.Anthropic(max_retries=MAX_RETRIES, timeout=TIMEOUT_S)
    if provider in CHAT_ENDPOINTS:
        base_url, key_env = CHAT_ENDPOINTS[provider]
        key = os.environ.get(key_env)
        if not key:
            raise RuntimeError(f"{key_env} is not set, so the {provider} provider cannot be called")
        return openai.OpenAI(base_url=base_url, api_key=key, max_retries=MAX_RETRIES, timeout=TIMEOUT_S)
    if provider in LOCAL_ENDPOINTS:
        url_env, key_env = LOCAL_ENDPOINTS[provider]
        base_url, key = os.environ.get(url_env), os.environ.get(key_env)
        if not base_url or not key:
            raise RuntimeError(
                f"{url_env} and {key_env} must both be set to call the {provider} provider; "
                "llm_servers/.venv/bin/llm-server env prints them for a running server"
            )
        timeout = httpx2.Timeout(VLLM_TIMEOUT_S, connect=CONNECT_TIMEOUT_S)
        return openai.OpenAI(base_url=base_url, api_key=key, max_retries=MAX_RETRIES, timeout=timeout)
    return openai.OpenAI(max_retries=MAX_RETRIES, timeout=TIMEOUT_S)


def cost_usd(
    price: Price,
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float | None:
    """The list price of a call. `input_tokens` is the whole prompt; the two cache counts are the parts of
    it that were read from and written to Anthropic's prompt cache, priced at their own rates (`Price`)."""
    if price.input is None or price.output is None:
        return None
    read_rate = CACHE_READ_X * price.input if price.cache_read is None else price.cache_read
    write_rate = CACHE_WRITE_X * price.input if price.cache_write is None else price.cache_write
    plain_tokens = input_tokens - cache_read_tokens - cache_write_tokens
    return (
        plain_tokens * price.input
        + cache_read_tokens * read_rate
        + cache_write_tokens * write_rate
        + output_tokens * price.output
    ) / 1e6


def complete(
    spec: RoleSpec,
    messages: str | list[dict],
    *,
    role: str,
    system: str | None = None,
    schema: dict | None = None,
    ledger: Ledger | None = None,
    allow_fallback: bool = False,
    tag: str | None = None,
    tools: list[ToolSpec] | None = None,
    tool_choice: ToolChoice = "auto",
    timeout_s: float | None = None,
) -> Completion:
    """Call `spec`'s model once and return its answer.

    `messages` is a user prompt or a provider-format message list. `schema` is a JSON schema for the answer,
    written in the strict subset both providers accept (every object has `additionalProperties: false` and
    lists all its properties as `required`); `parsed` is None if the text is not a JSON object (a refusal,
    or output cut off at `max_tokens`). `allow_fallback` turns on Anthropic's server-side refusal fallback;
    no other provider has one, so there it is recorded as requested-but-unused. Raises `BudgetExceeded`
    before the call if the ledger's budget is spent, and `LLMError` if the call fails.

    `tools` are the tools the model may call (None or empty: none, and the request is what it always was);
    the calls it asks for are `Completion.tool_calls`. `tool_choice="none"` keeps the tools in the request,
    which a history that holds tool calls needs, and tells the provider not to call any; the `vllm` provider
    instead sends no tools then (module docstring).

    `timeout_s` is the wall time the whole call may take: every attempt, the pauses between retries, and on
    Anthropic the resumes of a paused turn and the request sent again after unreadable tool input. When it
    runs out the call raises `LLMTimeout` (an `LLMError`) whatever the provider is doing at that moment
    (not answering, sending a reply slowly, gone silent halfway); the reply in flight is dropped and its
    connection closed, and an attempt whose request was not yet written is not sent (`_request_leaving`).
    A request that is out and that no reply has begun to is left to end on a thread of its own (see
    `_in_time`); that thread and its connection stay for as long as a server keeps the request alive
    with header bytes or 1xx replies, which is accepted. One attempt may wait for the provider as long as
    there is time left. A provider that answers "not now" and names a wait longer than the time left ends
    the call at once with `RetryAfterTooLong`, which is an `LLMError` and not an `LLMTimeout`. None (every
    caller but a tool loop) leaves the call unbounded in total, as it always was: each wait for the
    provider is `TIMEOUT_S` at most and the SDK retries `MAX_RETRIES` times.
    """
    if tool_choice not in ("auto", "none"):
        raise ValueError(f"tool_choice must be 'auto' or 'none', got {tool_choice!r}")
    tools = tools or None
    if ledger is not None:
        ledger.check_budget()
    if allow_fallback and spec.provider != "anthropic":
        warnings.warn(
            f"{spec.provider} has no server-side refusal fallback; allow_fallback is ignored", stacklevel=2
        )

    start = time.monotonic()
    # A year at most: "no limit" written as inf or a huge number must stay a time a wait can be given.
    deadline = None if timeout_s is None else start + min(timeout_s, 366 * 86400.0)
    try:
        if spec.provider == "anthropic":
            completion = _complete_anthropic(
                spec, messages, system, schema, allow_fallback, tools, tool_choice, deadline
            )
        elif spec.provider in CHAT_PROVIDERS:
            completion = _complete_chat(spec, messages, system, schema, tools, tool_choice, deadline)
        else:
            completion = _complete_openai(spec, messages, system, schema, tools, tool_choice, deadline)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, _TimeIsUp):
            error = f"no reply within timeout_s={timeout_s:g}: {exc}"
        elif isinstance(exc, _AskedToWait):
            error = str(exc)
        body = getattr(exc, "body", None)  # an SDK status error: Gemini's says why only in the body
        if body and str(body) not in error:
            error = f"{error} | {body}"
        if ledger is not None:
            ledger.record(
                CallRecord(
                    role=role,
                    tag=tag,
                    provider=spec.provider,
                    model_requested=spec.model,
                    fallback_requested=allow_fallback,
                    latency_s=round(time.monotonic() - start, 3),
                    error=error[:500],
                )
            )
        message = f"{spec.provider} {spec.model} call for role {role!r} failed: {error}"
        if isinstance(exc, _TimeIsUp):
            raise LLMTimeout(message) from exc
        if isinstance(exc, _AskedToWait):
            raise RetryAfterTooLong(message, retry_after_s=exc.wait, left_s=exc.left) from exc
        raise LLMError(message) from exc

    completion.latency_s = round(time.monotonic() - start, 3)
    if ledger is not None:
        ledger.record(
            CallRecord(
                role=role,
                tag=tag,
                provider=spec.provider,
                model_requested=spec.model,
                model_used=completion.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
                cost_usd=completion.cost_usd,
                refusal=completion.refusal,
                refusal_category=completion.refusal_category,
                stop_reason=completion.stop_reason,
                fallback_requested=allow_fallback,
                fallback_used=completion.fallback_used,
                latency_s=completion.latency_s,
            )
        )
    return completion


_PACED: dict[str, float] = {}  # model -> when its next request may go out (time.monotonic)
_PACING = threading.Lock()


def _pace(model: str, deadline: float | None) -> None:
    """Wait for this model's next free slot when `P2C_REQUESTS_PER_MINUTE` ("model=18,other=60") names it:
    a Chat Completions account limit that would otherwise be met with errors, and by every retry again. The
    process's requests for the model, retries included, go out evenly spaced. A slot past `deadline` is
    not waited for: the call goes out and ends as it would have."""
    limits = dict(
        entry.split("=") for entry in os.environ.get("P2C_REQUESTS_PER_MINUTE", "").split(",") if entry
    )
    if model not in limits:
        return
    with _PACING:
        now = time.monotonic()
        slot = max(now, _PACED.get(model, now))
        _PACED[model] = slot + 60.0 / float(limits[model])
    if deadline is None or slot < deadline:
        time.sleep(slot - now)


def _send[T](
    provider: Provider, request: Callable[..., T], deadline: float | None, *, stream_retries: int = 0
) -> T:
    """`request(client)` on `provider`'s client, sent again after a failure that another try may not meet.

    Without a deadline the client is the shared one, whose SDK retries what fails before a reply starts
    (`MAX_RETRIES`); only a reply that broke after it had started (`_broke_midway`) is asked for again
    here, `stream_retries` times. With a deadline the SDK's retries are off, every attempt may wait for
    the provider as long as there is time left and is given up at the deadline (`_in_time`), so the
    retries are all here: `MAX_RETRIES` of them, for the failures the SDK would retry and for a reply
    that broke midway. Raises `_TimeIsUp` when the deadline has passed, or when this module's own pause
    before the next attempt would pass it, and `_AskedToWait` when the pause the provider asked for
    would (waiting out a pause that ends too late helps nobody).
    """
    client = get_client(provider)
    failures = 0
    while True:
        try:
            if deadline is None:
                return request(client)
            return _in_time(functools.partial(request, _bounded(client, deadline)), deadline)
        except _TimeIsUp:
            raise
        except Exception as exc:
            failures += 1
            reason = f"{type(exc).__name__}: {exc}"[:300]
            if deadline is None:
                if failures > stream_retries or not _broke_midway(exc):
                    raise
                time.sleep(_retry_pause(exc, failures))
                continue
            if not (_broke_midway(exc) or _sdk_would_retry(exc)):
                raise
            left = deadline - time.monotonic()
            if left <= 0:
                raise _TimeIsUp(f"the last attempt failed with {reason}") from exc
            if failures > MAX_RETRIES:
                raise
            asked = _wait_asked_for(exc)
            if asked is not None and asked >= left:
                raise _AskedToWait(
                    f"the provider asked for a wait of {_seconds(asked)} before another attempt, with "
                    f"{_seconds(left)} left of the call's time, after {reason}",
                    asked,
                    left,
                ) from exc
            pause = _retry_pause(exc, failures)
            if pause >= left:
                raise _TimeIsUp(
                    f"a retry was due in {_seconds(pause)} with {_seconds(left)} left, after {reason}"
                ) from exc
            time.sleep(pause)


def _seconds(amount: float) -> str:
    return f"{amount:.0f} s" if amount >= 10 else f"{amount:.1f} s"


def _bounded(client, deadline: float):
    """`client` for one attempt that must not outlast `deadline`: no SDK retries, and no wait for the
    provider longer than the time left. That is the whole time left and not `TIMEOUT_S` at most: a
    provider that sends nothing until its reply is ready may need longer than that, and the deadline
    bounds the wait already. It shares the connection pool, and has `_request_leaving` told of each
    request and `_reply_began` of each reply."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise _TimeIsUp("no time was left to send a request in")
    # The SDK clients keep their HTTP client in `_client`; a stand-in for one has none, and no hook.
    http = getattr(client, "_client", None)
    if isinstance(http, httpx2.Client):
        with _HOOK_LOCK:
            for kind, hook in (("request", _request_leaving), ("response", _reply_began)):
                if hook not in http.event_hooks[kind]:
                    http.event_hooks[kind].append(hook)
    timeout = httpx2.Timeout(left, connect=min(CONNECT_TIMEOUT_S, left))
    return client.with_options(timeout=timeout, max_retries=0)


class _Attempt:
    """One request sent under a deadline, as the two threads that share it see it.

    The request runs on a thread of its own (`_in_time`) so that the caller can leave at the deadline
    whatever that thread is waiting for. What it leaves behind has to end too. The request is checked
    against the clock before it is written (`_request_leaving`), the reply when its headers arrive and
    as its body is read (`_reply_began`, `_Watched`), and
    `give_up` shuts down the connection the reply is arriving on, which ends a read that is waiting for
    bytes that do not come. `sock` is that connection only while it is this attempt's: `let_go` clears it
    before the connection goes back to the pool, under the lock `give_up` holds, so a connection that
    another call may have taken is never touched.
    """

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.lock = threading.Lock()
        self.sock: socket.socket | None = None
        self.replying = False  # the headers of a reply have arrived
        self.given_up = False

    def check(self, found: str = "the reply was still arriving") -> None:
        if self.given_up or time.monotonic() >= self.deadline:
            raise _TimeIsUp(found)

    def reply_began(self, sock: socket.socket | None) -> None:
        with self.lock:
            self.check()
            self.replying, self.sock = True, sock

    def let_go(self) -> None:
        with self.lock:
            self.sock = None

    def give_up(self) -> None:
        with self.lock:
            self.given_up = True
            if self.sock is not None:
                # The socket itself, under any TLS layer: the reader then sees the connection end.
                with contextlib.suppress(OSError):
                    socket.socket.shutdown(self.sock, socket.SHUT_RDWR)


class _Watched(httpx2.SyncByteStream):
    """The body of a reply to an `_Attempt`: each piece that arrives is a look at the clock, and closing
    it (which is what hands the connection back to the pool) first takes the connection from the attempt.

    A provider's keep-alive bytes pass through here like any others: the pings of a Messages stream, which
    the SDK shows to nobody and which restart the read timeout each time, and the blanks some hosts send
    ahead of a reply that is not streamed."""

    def __init__(self, body: httpx2.SyncByteStream, attempt: _Attempt):
        self.body, self.attempt = body, attempt

    def __iter__(self) -> Iterator[bytes]:
        for piece in self.body:
            self.attempt.check()
            yield piece

    def close(self) -> None:
        self.attempt.let_go()
        self.body.close()


_HOOK_LOCK = threading.Lock()
_THREAD = threading.local()  # `.attempt`: the `_Attempt` a thread started by `_in_time` is making
_NOT_SENT = "the request had not been sent"


def _request_leaving(request: httpx2.Request) -> None:
    """Request hook on an SDK's HTTP client (`_bounded` puts it there): called on the thread that sends
    the request, before a connection is taken for it. For a request that is not an `_Attempt` (any call
    without `timeout_s`) it does nothing. An attempt whose time has run out is stopped here, and once
    more at the last step before the first byte of the request is written, through the HTTP library's
    `trace` extension: the name lookup, the connection and the handshake come between the two and any of
    them may be what took the time. A provider is then not sent a request that nobody waits for."""
    attempt: _Attempt | None = getattr(_THREAD, "attempt", None)
    if attempt is None:
        return
    attempt.check(_NOT_SENT)
    traced = request.extensions.get("trace")

    def before_the_first_byte(event: str, info: dict) -> None:
        if event.endswith(".send_request_headers.started"):  # `http11.` or `http2.`
            attempt.check(_NOT_SENT)
        if traced is not None:
            traced(event, info)

    request.extensions["trace"] = before_the_first_byte


def _reply_began(response: httpx2.Response) -> None:
    """Response hook on an SDK's HTTP client (`_bounded` puts it there): called on the thread that sent
    the request when a reply's headers are in and its body is not yet read. For a request that is not an
    `_Attempt` (any call without `timeout_s`) it does nothing. Raising here makes the HTTP client close
    the reply."""
    attempt: _Attempt | None = getattr(_THREAD, "attempt", None)
    if attempt is None:
        return
    response.stream = _Watched(response.stream, attempt)
    network = response.extensions.get("network_stream")  # absent on a transport that is not a network
    sock = network.get_extra_info("socket") if network is not None else None
    attempt.reply_began(sock if isinstance(sock, socket.socket) else None)


def _in_time[T](request: Callable[[], T], deadline: float) -> T:
    """`request()`, or `_TimeIsUp` at `deadline` if it has not ended by then.

    The time limits of the HTTP library are per step (connecting, each read), so a reply that keeps a
    little arriving, or a connection that is slow at every step, outlasts any of them. The request
    therefore runs on a thread of its own and this one waits for it no longer than the deadline. At the
    deadline the attempt is given up (`_Attempt.give_up`). Its thread ends at once if a reply had begun.
    If none had, there is no reply to close yet: the thread ends when the step it is in does (no step
    waits longer than the time the attempt started with, unless the server keeps it alive byte by byte).
    A request not written by then is not written (`_request_leaving`), and a reply that begins after
    that is closed unread.
    """
    attempt = _Attempt(deadline)
    results: list[T] = []
    failures: list[BaseException] = []
    ended = threading.Event()

    def run() -> None:
        _THREAD.attempt = attempt
        try:
            results.append(request())
        except BaseException as exc:
            failures.append(exc)
        finally:
            ended.set()

    threading.Thread(target=run, name="llm-attempt", daemon=True).start()
    try:
        in_time = ended.wait(deadline - time.monotonic())
    finally:
        if not ended.is_set():
            attempt.give_up()
    if not in_time:
        raise _TimeIsUp("the reply was still arriving" if attempt.replying else "no reply had begun")
    if failures:
        raise failures[0]
    return results[0]


def _broke_midway(exc: Exception) -> bool:
    """Whether `exc` is a streamed reply breaking after it had started, which no SDK retry covers: the
    connection dropped (the SDK lets the HTTP library's own error through), the body ended early, or the
    stream carried an `error` event of a passing kind (raised by the SDK as a status error on a 200)."""
    if isinstance(exc, httpx2.TransportError | IncompleteStream):
        return True
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code < 400:
        body = exc.body if isinstance(exc.body, dict) else {}
        inner = body.get("error") if isinstance(body.get("error"), dict) else {}
        return inner.get("type") in TRANSIENT_STREAM_ERRORS
    return False


def _sdk_would_retry(exc: Exception) -> bool:
    """Whether `exc` is a failure the SDK clients retry when their own retries are on: no connection or
    no answer in time, and the statuses that mean "not now" (408, 409, 429, 5xx) unless the server says
    otherwise in `x-should-retry`."""
    if isinstance(exc, anthropic.APIConnectionError | openai.APIConnectionError):  # timeouts are these too
        return True
    if isinstance(exc, anthropic.APIStatusError | openai.APIStatusError):
        told = exc.response.headers.get("x-should-retry")
        if told in ("true", "false"):
            return told == "true"
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


def _retry_pause(exc: Exception, failures: int) -> float:
    """Seconds to wait before the next attempt: what the provider asked for (`_wait_asked_for`) or, when
    it named nothing, `RETRY_PAUSE_S` doubling per failure with the SDKs' jitter."""
    asked = _wait_asked_for(exc)
    if asked is not None:
        return asked
    first, cap = RETRY_PAUSE_S
    return min(first * 2 ** (failures - 1), cap) * (1 - 0.25 * random.random())


def _wait_asked_for(exc: Exception) -> float | None:
    """The seconds the provider asked to be left alone for, in the headers of the reply that `exc` is
    (`retry-after-ms`, else `retry-after`); None when it named no wait."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for name, per_second in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        try:
            asked = float(headers.get(name)) / per_second
        except (TypeError, ValueError):
            continue
        if asked > 0:
            return asked
    return None


def _complete_anthropic(
    spec: RoleSpec,
    messages: str | list[dict],
    system: str | None,
    schema: dict | None,
    allow_fallback: bool,
    tools: list[ToolSpec] | None = None,
    tool_choice: ToolChoice = "auto",
    deadline: float | None = None,
) -> Completion:
    output_config: dict = {"effort": spec.effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    kwargs: dict = {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "messages": (
            [{"role": "user", "content": messages}]
            if isinstance(messages, str)
            else _merge_user_turns(messages)
        ),
        "thinking": {"type": "adaptive"},
        "output_config": output_config,
    }
    if system is not None:
        kwargs["system"] = system
    if tools:
        # Tool input is left on the API's default, which checks each parameter before sending it on;
        # `eager_input_streaming` would only move an unreadable input into this client, which shows the
        # stream to nobody.
        kwargs["tools"] = [
            {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
            for tool in tools
        ]
        if tool_choice == "none":
            kwargs["tool_choice"] = {"type": "none"}
        else:
            # A tool loop sends every earlier turn again with each request. This asks the API to keep the
            # prompt up to its last block in the prompt cache and to read the part an earlier request left
            # there, so a turn pays the full input price only for what is new. Not on the tool-free turn:
            # a changed `tool_choice` cannot read what the turns before it wrote for the messages, and
            # nothing follows it to read what it would write, at more than the plain price.
            kwargs["cache_control"] = {"type": "ephemeral"}

    if allow_fallback:  # the fallback lives on the beta surface only
        kwargs |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    again = {"beta": allow_fallback, "deadline": deadline, "stream_retries": STREAM_RETRIES if tools else 0}
    message = _anthropic_message(kwargs, json_retries=TOOL_JSON_RETRIES if tools else 0, **again)
    replies = [message]
    # `pause_turn`: a tool loop on Anthropic's side stopped at its limit. Sending the paused turn back as it
    # came, with nothing added, resumes it. (No tool of ours runs there, so this is a guard, not a path.)
    while tools and message.stop_reason == "pause_turn" and len(replies) <= PAUSE_RESUMES:
        kwargs = kwargs | {"messages": [*kwargs["messages"], _anthropic_turn(message)]}
        message = _anthropic_message(kwargs, json_retries=TOOL_JSON_RETRIES, **again)
        replies.append(message)

    text = "".join(block.text for reply in replies for block in reply.content if block.type == "text")
    refusal = message.stop_reason == "refusal"
    # A fallback-served answer carries a `fallback_message` entry in usage.iterations (beta responses only).
    iterations = [it for reply in replies for it in getattr(reply.usage, "iterations", None) or []]
    # `usage.input_tokens` is only the part of the prompt that the cache neither held nor took in; the
    # prompt is that plus the two cache counts (both 0 or absent when no cache was asked for).
    cache_read = _cache_tokens(replies, "cache_read_input_tokens")
    cache_write = _cache_tokens(replies, "cache_creation_input_tokens")
    input_tokens = sum(reply.usage.input_tokens for reply in replies) + (cache_read or 0) + (cache_write or 0)
    output_tokens = sum(reply.usage.output_tokens for reply in replies)
    calls = [
        _tool_call(block.id, block.name, block.input) for block in message.content if block.type == "tool_use"
    ]
    # The SDK reads a cut-off tool input leniently, so a half-written one can look like a whole object.
    if calls and message.stop_reason in CUT_OFF_STOP_REASONS and message.content[-1].type == "tool_use":
        _distrust_last(calls, message.stop_reason)
    return Completion(
        text=text,
        parsed=_parse_json(text) if schema is not None and not refusal else None,
        refusal=refusal,
        refusal_category=message.stop_details.category if refusal and message.stop_details else None,
        model=message.model,
        fallback_used=any(it.type == "fallback_message" for it in iterations),
        stop_reason=message.stop_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        # A fallback answer is priced at the requested model's rate (Sonnet 5.5 falls back to Sonnet 5:
        # same price).
        cost_usd=cost_usd(
            spec.price_per_mtok,
            input_tokens,
            output_tokens,
            cache_read_tokens=cache_read or 0,
            cache_write_tokens=cache_write or 0,
        ),
        latency_s=0.0,
        tool_calls=[] if refusal else calls,
        assistant_turn=[_anthropic_turn(reply) for reply in replies if reply.content],
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )


def _cache_tokens(replies: list, field: str) -> int | None:
    """One of the usage's two cache counts, summed over the replies of a call; None if none reports it."""
    counts = [getattr(reply.usage, field, None) for reply in replies]
    return None if all(count is None for count in counts) else sum(count or 0 for count in counts)


def _anthropic_message(
    kwargs: dict, *, beta: bool, json_retries: int, stream_retries: int, deadline: float | None
):
    """Stream one Messages call to its end and return the final message.

    With tools in the request the SDK raises `ValueError` when it cannot read the tool input the model wrote
    at all. The call it belongs to has no id yet, so there is nothing to answer: the request is sent again,
    `json_retries` times at most. A reply that broke on its way is another matter and `_send`'s to ask for
    again. Either way the request is the same one: nothing of a failed attempt was added to the history.
    (The tokens of a failed attempt are billed and are not counted here.)
    """

    def read(client):
        api = client.beta.messages if beta else client.messages
        with api.stream(**kwargs) as stream:
            return _final_message(stream, deadline)

    for _ in range(json_retries):
        try:
            return _send("anthropic", read, deadline, stream_retries=stream_retries)
        except ValueError:
            continue
    return _send("anthropic", read, deadline, stream_retries=stream_retries)


def _final_message(stream, deadline: float | None):
    """The message a Messages stream adds up to, once it has been closed by the API.

    A body that ends cleanly before its closing events leaves a message with no `stop_reason`: half a reply
    (a tool input may be half an object that reads whole), so it is a failed attempt, not an answer. With a
    deadline the stream is read event by event and given up (`_TimeIsUp`) once the deadline has passed;
    the bytes under the events are watched as well (`_Watched`), since the SDK shows no event for a ping.
    """
    if deadline is not None:
        for _ in stream:
            _check_the_clock(deadline)
    message = stream.get_final_message()
    if message.stop_reason is None:
        raise IncompleteStream("the stream ended before the message was complete (no stop_reason)")
    return message


def _check_the_clock(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise _TimeIsUp("the reply was still arriving")


def _merge_user_turns(messages: list[dict]) -> list[dict]:
    """`messages` with each run of consecutive user turns written as one turn (a note sent after tool
    results is such a run).

    Anthropic's reference says in one place that the API combines consecutive same-role turns and in another
    that it refuses them, so they are combined here and the request is valid either way. Tool results stay
    first in the combined turn, which is where the API requires them. A list with no such run is returned
    as it is.
    """
    merged: list[dict] = []
    for message in messages:
        if merged and message.get("role") == "user" and merged[-1].get("role") == "user":
            parts = [_text_blocks(merged[-1]["content"]), _text_blocks(message["content"])]
            merged[-1] = {"role": "user", "content": [block for part in parts for block in part]}
        else:
            merged.append(message)
    return merged if len(merged) < len(messages) else messages


def _text_blocks(content: str | list) -> list:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _anthropic_turn(message) -> dict:
    """A reply as the assistant message that goes back in the history: every block, thinking included, as
    it was received (the API refuses a thinking block that was changed). A tool input goes back as
    `_encodable` leaves it, which is as received unless it holds a character no request can carry; one
    nested too deep to be a call (`MAX_NESTING`) goes back empty."""
    content = []
    for block in message.content:
        if block.type == "tool_use":
            try:
                sendable = _encodable(block.input)
            except _TooDeep:
                sendable = {}
            block = block.model_copy(update={"input": sendable})
        content.append(_wire(block))
    return {"role": "assistant", "content": content}


def _complete_openai(
    spec: RoleSpec,
    messages: str | list[dict],
    system: str | None,
    schema: dict | None,
    tools: list[ToolSpec] | None = None,
    tool_choice: ToolChoice = "auto",
    deadline: float | None = None,
) -> Completion:
    kwargs: dict = {
        "model": spec.model,
        "input": messages,
        "reasoning": {"effort": spec.effort},  # the SDK accepts all five of our levels as-is
        "max_output_tokens": spec.max_tokens,
    }
    if system is not None:
        kwargs["instructions"] = system
    if schema is not None:
        json_schema = {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}
        kwargs["text"] = {"format": json_schema}
    if tools:
        # `strict` is off: strict mode needs every property listed as required, and tools have optional ones.
        kwargs["tools"] = [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "strict": False,
            }
            for tool in tools
        ]
        if tool_choice == "none":
            kwargs["tool_choice"] = "none"

    response = _send("openai", lambda client: client.responses.create(**kwargs), deadline)
    if response.status == "failed":
        raise RuntimeError(f"response failed: {response.error}")

    texts, refusals = [], []
    calls: list[ToolCall] = []
    for item in response.output:
        if item.type == "function_call":
            calls.append(_tool_call(item.call_id, item.name, item.arguments))
            if item.status == "incomplete":
                _distrust_last(calls, "incomplete")
        # Commentary-phase messages are not the answer (same rule as the SDK's own parser).
        if item.type != "message" or item.phase not in (None, "final_answer"):
            continue
        for part in item.content:
            if part.type == "output_text":
                texts.append(part.text)
            elif part.type == "refusal":
                refusals.append(part.refusal)
    incomplete = response.incomplete_details.reason if response.incomplete_details else None
    refusal = bool(refusals) or incomplete == "content_filter"
    text = "".join(texts) or "".join(refusals)
    if calls and incomplete in CUT_OFF_STOP_REASONS and response.output[-1].type == "function_call":
        _distrust_last(calls, incomplete)
    usage = response.usage
    input_tokens = usage.input_tokens if usage else 0
    output_tokens = usage.output_tokens if usage else 0
    return Completion(
        text=text,
        parsed=_parse_json(text) if schema is not None and not refusal else None,
        refusal=refusal,
        refusal_category="content_filter" if incomplete == "content_filter" else None,
        model=response.model,
        fallback_used=False,
        stop_reason=incomplete or response.status,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd(spec.price_per_mtok, input_tokens, output_tokens),
        latency_s=0.0,
        tool_calls=[] if refusal else calls,
        assistant_turn=_responses_turn(response.output),
    )


def _responses_turn(output: list) -> list[dict]:
    """A response's output items as the input items that carry it into the next request.

    Reasoning items go back with the calls and messages they led to. One that nothing follows (the reply was
    cut off while the model was thinking) is left out, because the API refuses a reasoning item sent without
    the item after it. A call's arguments go back as `_echo_arguments` writes them.
    """
    items = list(output)
    while items and items[-1].type == "reasoning":
        items.pop()
    turn = []
    for item in items:
        entry = _wire(item)
        if item.type == "function_call":
            entry = _encodable(entry | {"arguments": _echo_arguments(item.arguments)})
        turn.append(entry)
    return turn


def _complete_chat(
    spec: RoleSpec,
    messages: str | list[dict],
    system: str | None,
    schema: dict | None,
    tools: list[ToolSpec] | None = None,
    tool_choice: ToolChoice = "auto",
    deadline: float | None = None,
) -> Completion:
    """One Chat Completions call to a `CHAT_PROVIDERS` provider (Gemini's compatibility API, OpenRouter, a
    vLLM server of ours)."""
    chat = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)
    if system is not None:
        chat = [{"role": "system", "content": system}, *chat]
    kwargs: dict = {"model": spec.model, "messages": chat}
    if spec.provider == "google":
        effort = CHAT_EFFORT[spec.provider][spec.effort]
        kwargs |= {"max_completion_tokens": spec.max_tokens, "reasoning_effort": effort}
    elif spec.provider == "openrouter":
        # OpenRouter's own request fields ride in the body; `usage.include` returns the billed cost.
        effort = CHAT_EFFORT[spec.provider][spec.effort]
        kwargs["max_tokens"] = spec.max_tokens
        kwargs["extra_body"] = {"reasoning": {"effort": effort}, "usage": {"include": True}}
        if hosts := OPENROUTER_HOSTS.get(spec.model):
            kwargs["extra_body"]["provider"] = {"order": hosts, "allow_fallbacks": False}
    elif spec.effort == "none":  # vllm, thinking off: the template's switch and the model card's sampling
        kwargs |= {"max_tokens": spec.max_tokens, **VLLM_NO_THINKING_SAMPLING}
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    else:  # vllm and tinker: the server hands `reasoning_effort` to the chat template (tinker: the renderer)
        kwargs |= {"max_tokens": spec.max_tokens, "reasoning_effort": spec.effort}
    if schema is not None:
        json_schema = {"name": "answer", "schema": schema, "strict": True}
        kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema}
    if tools and not (spec.provider in LOCAL_PROVIDERS and tool_choice == "none"):
        kwargs["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]
        if tool_choice == "none":
            kwargs["tool_choice"] = "none"

    def request(client):
        _pace(spec.model, deadline)
        return client.chat.completions.create(**kwargs)

    response = _send(spec.provider, request, deadline)
    # OpenRouter reports an upstream failure as a 200: an `error` body with no choices, or an error on the
    # choice beside whatever was generated before it. Either is a failed call, not an answer.
    failure = getattr(response, "error", None)
    if not response.choices:
        raise RuntimeError(f"response has no choices: {failure}")
    choice = response.choices[0]
    failure = failure or getattr(choice, "error", None)
    if failure or choice.finish_reason == "error":
        raise RuntimeError(f"generation failed upstream: {failure or 'finish_reason error'}")
    if spec.provider in LOCAL_PROVIDERS and choice.finish_reason == "abort":  # the server's shutdown ended it
        raise RuntimeError("the server stopped the request before it was done (finish_reason abort)")
    declined = getattr(choice.message, "refusal", None)
    refusal = bool(declined) or choice.finish_reason == "content_filter"
    text = choice.message.content or declined or ""
    calls, turn = _chat_tool_calls(spec, choice)
    local = spec.provider in LOCAL_PROVIDERS
    if not text and not calls and choice.finish_reason not in EMPTY_IS_AN_ANSWER and not local:
        # Nothing came back and nothing says why (a cold or scaling host does this): worth another try. From
        # a server of ours it is what the model wrote (all of it thinking, say): its answer, as it stands.
        raise RuntimeError(f"empty reply with finish_reason {choice.finish_reason!r}")

    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    if usage and usage.total_tokens:
        # Gemini reports its thinking tokens only in the total; they are billed as output.
        output_tokens = max(output_tokens, usage.total_tokens - input_tokens)
    billed = getattr(usage, "cost", None) if usage else None  # OpenRouter's own figure for this call
    return Completion(
        text=text,
        parsed=_parse_json(text) if schema is not None and not refusal else None,
        refusal=refusal,
        refusal_category="content_filter" if choice.finish_reason == "content_filter" else None,
        model=response.model or spec.model,
        served_by=getattr(response, "provider", None),
        fallback_used=False,
        stop_reason=choice.finish_reason,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=(
            float(billed)
            if isinstance(billed, int | float)
            else cost_usd(spec.price_per_mtok, input_tokens, output_tokens)
        ),
        latency_s=0.0,
        tool_calls=[] if refusal else calls,
        assistant_turn=[turn],
    )


def _chat_tool_calls(spec: RoleSpec, choice) -> tuple[list[ToolCall], dict]:
    """A Chat Completions choice's tool calls, and the assistant message that goes back in the history.

    The message carries the content, the calls (each with whatever extra fields the provider put on it; an id
    is made up when the provider sent none, and used in both places) and the provider's `CHAT_ECHO_FIELDS`.
    """
    message = choice.message
    calls: list[ToolCall] = []
    echoed: list[dict] = []
    for raw in getattr(message, "tool_calls", None) or []:
        function = getattr(raw, "function", None)
        if function is None:  # not a function call, so not a tool this client offered
            continue
        call_id = raw.id or f"call_{uuid.uuid4().hex[:12]}"
        calls.append(_tool_call(call_id, function.name or "", function.arguments))
        entry = _wire(raw) | {"id": call_id, "type": "function"}
        entry["function"] = entry["function"] | {"arguments": _echo_arguments(function.arguments)}
        echoed.append(_encodable(entry))
    if choice.finish_reason in CUT_OFF_STOP_REASONS:
        _distrust_last(calls, choice.finish_reason)

    turn: dict = {"role": "assistant", "content": message.content}
    if echoed:
        turn["tool_calls"] = echoed
    extra = getattr(message, "model_extra", None) or {}
    turn |= {key: extra[key] for key in CHAT_ECHO_FIELDS[spec.provider] if extra.get(key) is not None}
    return calls, turn


# ── tool calling: the history a loop keeps ────────────────────────────────────────────────────────


def user_message(spec: RoleSpec, text: str) -> dict:
    """A user turn as one entry of `spec`'s provider-format history."""
    return {"role": "user", "content": text}


def assistant_history(spec: RoleSpec, completion: Completion) -> list[dict]:
    """The entries to append to the history after `completion`, so that the next request is valid.

    Every call the turn holds then needs its result (`tool_results`) before the next request, the calls
    marked with `arguments_error` included. After a reply that was cut off (`was_cut_off`) the other way out
    is to append nothing and ask again.
    """
    if completion.assistant_turn:
        return list(completion.assistant_turn)
    return [{"role": "assistant", "content": completion.text}] if completion.text else []


def tool_results(
    spec: RoleSpec, results: list[tuple[ToolCall, str]], *, failed: Collection[str] = ()
) -> list[dict]:
    """The entries that carry tool outputs back, one result per call of the turn before, in order.

    Anthropic takes them as one user turn of `tool_result` blocks, the Responses API as
    `function_call_output` items, Chat Completions as `role: "tool"` messages. `failed` holds the ids of the
    calls whose output is an error; only Anthropic's format has a field for that.
    """
    if not results:
        return []
    if spec.provider == "anthropic":
        blocks = [
            {"type": "tool_result", "tool_use_id": call.id, "content": text}
            | ({"is_error": True} if call.id in failed else {})
            for call, text in results
        ]
        return [{"role": "user", "content": blocks}]
    if spec.provider in CHAT_PROVIDERS:
        return [{"role": "tool", "tool_call_id": call.id, "content": text} for call, text in results]
    return [{"type": "function_call_output", "call_id": call.id, "output": text} for call, text in results]


def was_cut_off(completion: Completion) -> bool:
    """Whether the reply stopped at the output cap or the end of the context window, whatever the provider
    calls it. Its last tool call, if it was writing one, is marked with `arguments_error`."""
    return completion.stop_reason in CUT_OFF_STOP_REASONS


def _tool_call(call_id: str, name: str, raw: object) -> ToolCall:
    """A call from its arguments as received: a JSON string (Chat, Responses) or parsed input (Anthropic).

    The name and every string of the arguments come out `_encodable`: a model can write `\\ud800` in its
    JSON, which parses to a character that no file, log line or later request can hold. Arguments nested
    deeper than `MAX_NESTING` are reported like any others that cannot be run, whether the parser gave up
    on them or read them.
    """
    name = _encodable(name)
    value = raw
    try:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            value = {}  # how some hosts write a call that has no arguments
        elif isinstance(raw, str):
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = None
        value = _encodable(value)
    except (_TooDeep, RecursionError):
        error = f"the arguments are nested too deep (more than {MAX_NESTING} levels)"
        return ToolCall(id=call_id, name=name, arguments={}, arguments_error=error)
    if isinstance(value, dict):
        return ToolCall(id=call_id, name=name, arguments=value)
    shown = raw if isinstance(raw, str) else json.dumps(raw, default=str)
    error = _encodable(f"the arguments are not a JSON object: {shown[:300]}")
    return ToolCall(id=call_id, name=name, arguments={}, arguments_error=error)


def _encodable[T](value: T, _level: int = 0) -> T:
    """`value` with each character that cannot be written as UTF-8 replaced by `?`: in a string, and in the
    keys, values and items of dicts and lists at any depth. Such a character is a lone surrogate, which is
    what a JSON escape like `\\ud800` decodes to. Text that can be written comes back equal to what went in
    (astral characters such as emoji are pairs on the wire and one character here: untouched).

    Raises `_TooDeep` for a dict or list inside more than `MAX_NESTING - 1` others, so that no value a
    model wrote can use up the stack here or in whatever walks the result next."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-8", "replace").decode("utf-8")
        return value
    if isinstance(value, dict | list):
        if _level >= MAX_NESTING:
            raise _TooDeep(f"nested deeper than {MAX_NESTING} levels")
        if isinstance(value, dict):
            return {_encodable(key): _encodable(item, _level + 1) for key, item in value.items()}
        return [_encodable(item, _level + 1) for item in value]
    return value


def _distrust_last(calls: list[ToolCall], stop_reason: str | None) -> None:
    """Mark the last call as not to be run: the reply stopped (`stop_reason`) while it was being written."""
    if calls:
        last = calls[-1]
        last.arguments_error = last.arguments_error or (
            f"the reply was cut off ({stop_reason}) while this call was being written"
        )
        last.arguments = {}


def _echo_arguments(raw: object) -> str:
    """A call's arguments as they go back to a provider that carries them as a JSON string: as received
    when they are a JSON object, otherwise that object (`{}` for unreadable text) written out, since a
    provider that must parse them cannot be relied on to take back text nobody could read."""
    call = _tool_call("", "", raw)
    if isinstance(raw, str) and raw.strip() and call.arguments_error is None:
        return raw
    return json.dumps(call.arguments)


def _wire(item: BaseModel) -> dict:
    """An SDK response object as the SDK itself would send it back: the fields the API set, under their
    wire names, without the SDK's own additions."""
    return item.model_dump(
        mode="json",
        exclude_unset=True,
        by_alias=True,
        exclude=getattr(item, "__api_exclude__", None),
        warnings=False,
    )


def _parse_json(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, RecursionError):  # the second: nested deeper than the parser goes
        return None
    return value if isinstance(value, dict) else None
