"""Provider calls for every LLM role: Anthropic Messages and OpenAI Responses (PLAN §3 roster, §10 `llm.py`).

`complete()` is the one entry point. It sends no temperature or top_p (Sonnet 5.5 rejects non-default
sampling, so repeated samples are repeated calls), requests JSON through each provider's structured-output
mode when a schema is given, reports refusals instead of retrying them, and records every call in the ledger.
Transient errors (429, 5xx, connection) are retried by the SDK clients themselves (`MAX_RETRIES`).

Two more providers serve benchmark solvers only (`models.roles.bench`), both through the OpenAI SDK's Chat
Completions client pointed at the provider's own endpoint (`CHAT_ENDPOINTS`): `google` is Google's
OpenAI-compatible Gemini API, `openrouter` is OpenRouter. Neither is a judge or a pipeline role.
"""

import functools
import json
import os
import time
import warnings
from typing import Literal

import anthropic
import openai
from pydantic import BaseModel, ConfigDict

from p2c_task_re.ledger import CallRecord, Ledger

Provider = Literal["anthropic", "openai", "google", "openrouter"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# The Chat Completions providers: base URL and the environment variable that holds the key.
CHAT_ENDPOINTS: dict[str, tuple[str, str]] = {
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}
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

MAX_RETRIES = 4
TIMEOUT_S = 900.0
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# PLAN §10: the refusal fallback may change the answering model only where its identity does not matter.
FALLBACK_ELIGIBLE_ROLES = frozenset({"generator", "critic", "adversary"})


class Price(BaseModel):
    """USD per million tokens; None = unknown."""

    model_config = ConfigDict(extra="forbid")

    input: float | None = None
    output: float | None = None


class RoleSpec(BaseModel):
    """One role entry of `configs/models/*.yaml`."""

    model_config = ConfigDict(extra="forbid")

    provider: Provider
    model: str
    effort: Effort = "high"
    max_tokens: int = 32000
    price_per_mtok: Price = Price()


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


class LLMError(RuntimeError):
    """A call that failed after the SDK's own retries (or with a non-retryable error such as a 400)."""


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
    return openai.OpenAI(max_retries=MAX_RETRIES, timeout=TIMEOUT_S)


def cost_usd(price: Price, input_tokens: int, output_tokens: int) -> float | None:
    if price.input is None or price.output is None:
        return None
    return (input_tokens * price.input + output_tokens * price.output) / 1e6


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
) -> Completion:
    """Call `spec`'s model once and return its answer.

    `messages` is a user prompt or a provider-format message list. `schema` is a JSON schema for the answer,
    written in the strict subset both providers accept (every object has `additionalProperties: false` and
    lists all its properties as `required`); `parsed` is None if the text is not a JSON object (a refusal,
    or output cut off at `max_tokens`). `allow_fallback` turns on Anthropic's server-side refusal fallback;
    no other provider has one, so there it is recorded as requested-but-unused. Raises `BudgetExceeded`
    before the call if the ledger's budget is spent, and `LLMError` if the call fails.
    """
    if ledger is not None:
        ledger.check_budget()
    if allow_fallback and spec.provider != "anthropic":
        warnings.warn(
            f"{spec.provider} has no server-side refusal fallback; allow_fallback is ignored", stacklevel=2
        )

    start = time.monotonic()
    try:
        if spec.provider == "anthropic":
            completion = _complete_anthropic(spec, messages, system, schema, allow_fallback)
        elif spec.provider in CHAT_ENDPOINTS:
            completion = _complete_chat(spec, messages, system, schema)
        else:
            completion = _complete_openai(spec, messages, system, schema)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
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
        raise LLMError(f"{spec.provider} {spec.model} call for role {role!r} failed: {error}") from exc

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


def _complete_anthropic(
    spec: RoleSpec, messages: str | list[dict], system: str | None, schema: dict | None, allow_fallback: bool
) -> Completion:
    output_config: dict = {"effort": spec.effort}
    if schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    kwargs: dict = {
        "model": spec.model,
        "max_tokens": spec.max_tokens,
        "messages": [{"role": "user", "content": messages}] if isinstance(messages, str) else messages,
        "thinking": {"type": "adaptive"},
        "output_config": output_config,
    }
    if system is not None:
        kwargs["system"] = system

    client = get_client("anthropic")
    api = client.messages
    if allow_fallback:  # the fallback lives on the beta surface only
        api = client.beta.messages
        kwargs |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
    with api.stream(**kwargs) as stream:
        message = stream.get_final_message()

    text = "".join(block.text for block in message.content if block.type == "text")
    refusal = message.stop_reason == "refusal"
    # A fallback-served answer carries a `fallback_message` entry in usage.iterations (beta responses only).
    iterations = getattr(message.usage, "iterations", None) or []
    return Completion(
        text=text,
        parsed=_parse_json(text) if schema is not None and not refusal else None,
        refusal=refusal,
        refusal_category=message.stop_details.category if refusal and message.stop_details else None,
        model=message.model,
        fallback_used=any(it.type == "fallback_message" for it in iterations),
        stop_reason=message.stop_reason,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
        # A fallback answer is priced at the requested model's rate (Sonnet 5.5 falls back to Sonnet 5:
        # same price).
        cost_usd=cost_usd(spec.price_per_mtok, message.usage.input_tokens, message.usage.output_tokens),
        latency_s=0.0,
    )


def _complete_openai(
    spec: RoleSpec, messages: str | list[dict], system: str | None, schema: dict | None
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

    response = get_client("openai").responses.create(**kwargs)
    if response.status == "failed":
        raise RuntimeError(f"response failed: {response.error}")

    texts, refusals = [], []
    for item in response.output:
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
    )


def _complete_chat(
    spec: RoleSpec, messages: str | list[dict], system: str | None, schema: dict | None
) -> Completion:
    """One Chat Completions call to a `CHAT_ENDPOINTS` provider (Gemini's compatibility API, OpenRouter)."""
    chat = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)
    if system is not None:
        chat = [{"role": "system", "content": system}, *chat]
    effort = CHAT_EFFORT[spec.provider][spec.effort]
    kwargs: dict = {"model": spec.model, "messages": chat}
    if spec.provider == "google":
        kwargs |= {"max_completion_tokens": spec.max_tokens, "reasoning_effort": effort}
    else:  # OpenRouter's own request fields ride in the body; `usage.include` returns the billed cost
        kwargs["max_tokens"] = spec.max_tokens
        kwargs["extra_body"] = {"reasoning": {"effort": effort}, "usage": {"include": True}}
        if hosts := OPENROUTER_HOSTS.get(spec.model):
            kwargs["extra_body"]["provider"] = {"order": hosts, "allow_fallbacks": False}
    if schema is not None:
        json_schema = {"name": "answer", "schema": schema, "strict": True}
        kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema}

    response = get_client(spec.provider).chat.completions.create(**kwargs)
    # OpenRouter reports an upstream failure as a 200: an `error` body with no choices, or an error on the
    # choice beside whatever was generated before it. Either is a failed call, not an answer.
    failure = getattr(response, "error", None)
    if not response.choices:
        raise RuntimeError(f"response has no choices: {failure}")
    choice = response.choices[0]
    failure = failure or getattr(choice, "error", None)
    if failure or choice.finish_reason == "error":
        raise RuntimeError(f"generation failed upstream: {failure or 'finish_reason error'}")
    declined = getattr(choice.message, "refusal", None)
    refusal = bool(declined) or choice.finish_reason == "content_filter"
    text = choice.message.content or declined or ""
    if not text and choice.finish_reason not in EMPTY_IS_AN_ANSWER:
        # Nothing came back and nothing says why (a cold or scaling host does this): worth another try.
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
    )


def _parse_json(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
