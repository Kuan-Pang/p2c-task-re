"""Offline tests for llm.py: request shapes, refusal/fallback reporting, cost, roster loading (PLAN §3, §10).

The fakes return real SDK response objects (validated from dicts), so attribute access matches the SDKs.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types import Message
from anthropic.types.beta import BetaMessage
from omegaconf import OmegaConf
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from pydantic import ValidationError

from p2c_task_re import llm
from p2c_task_re.ledger import BudgetExceeded, CallRecord, Ledger
from p2c_task_re.llm import LLMError, Price, RoleSpec, complete, cost_usd

SONNET = RoleSpec(
    provider="anthropic", model="claude-sonnet-5-5", price_per_mtok=Price(input=2.0, output=10.0)
)
GPT = RoleSpec(provider="openai", model="gpt-6.1-sol")
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


# ── fakes ─────────────────────────────────────────────────────────────────────────────────────────


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeMessages:
    def __init__(self, message=None, error=None):
        self.message, self.error, self.calls = message, error, []

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return FakeStream(self.message)


class FakeAnthropic:
    def __init__(self, message=None, error=None):
        self.messages = FakeMessages(message, error)
        self.beta = SimpleNamespace(messages=FakeMessages(message, error))


class FakeResponses:
    def __init__(self, response):
        self.response, self.calls = response, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeOpenAI:
    def __init__(self, response):
        self.responses = FakeResponses(response)


def anthropic_message(
    text="", *, stop_reason="end_turn", category=None, model="claude-sonnet-5-5", iterations=None, beta=False
):
    data = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_details": {"type": "refusal", "category": category} if stop_reason == "refusal" else None,
        "usage": {"input_tokens": 1000, "output_tokens": 500},
    }
    if beta:
        data["usage"]["iterations"] = iterations
        return BetaMessage.model_validate(data)
    return Message.model_validate(data)


def openai_response(content, *, status="completed", incomplete=None, model="gpt-6.1-sol-2026-10-01"):
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": model,
            "status": status,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": content,
                },
            ],
            "usage": {
                "input_tokens": 200,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 300,
                "output_tokens_details": {"reasoning_tokens": 250},
                "total_tokens": 500,
            },
        }
    )


class FakeChat:
    def __init__(self, response):
        self.response, self.calls = response, []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def chat_completion(text, *, model="gemini-4-carbon", finish="stop", refusal=None, total=140, **extra):
    """A Chat Completions reply of 100 prompt and 40 completion tokens; `extra` lands on `usage`, as
    OpenRouter's `cost` does."""
    prompt, completion = 100, 40
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": text, "refusal": refusal},
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
                **extra,
            },
        }
    )


def use(monkeypatch, provider, client):
    monkeypatch.setattr(llm, "get_client", lambda p: client if p == provider else pytest.fail(p))
    return client


# ── anthropic ─────────────────────────────────────────────────────────────────────────────────────


def test_anthropic_plain_request_shape(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message("hello")))
    out = complete(SONNET, "hi", role="generator", system="be brief")

    (kwargs,) = client.messages.calls
    assert kwargs == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 32000,
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "system": "be brief",
    }
    assert not client.beta.messages.calls
    assert out.text == "hello" and out.parsed is None and not out.refusal and not out.fallback_used
    assert out.model == "claude-sonnet-5-5" and out.stop_reason == "end_turn"
    assert (out.input_tokens, out.output_tokens) == (1000, 500)
    assert out.cost_usd == pytest.approx(1000 * 2e-6 + 500 * 10e-6)


def test_anthropic_schema_uses_structured_output(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message('{"answer": "KO"}')))
    messages = [{"role": "user", "content": "q"}]
    out = complete(SONNET, messages, role="critic", schema=SCHEMA)

    (kwargs,) = client.messages.calls
    assert kwargs["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert kwargs["messages"] == messages and "system" not in kwargs
    assert all(m["role"] != "assistant" for m in kwargs["messages"])  # no prefill
    assert out.parsed == {"answer": "KO"}


def test_anthropic_truncated_json_parses_to_none(monkeypatch):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message('{"answer": "K', stop_reason="max_tokens")))
    out = complete(SONNET, "q", role="critic", schema=SCHEMA)
    assert out.parsed is None and out.stop_reason == "max_tokens" and not out.refusal


def test_an_answer_nested_deeper_than_the_parser_goes_parses_to_none(monkeypatch):
    # Text the JSON parser gives up on with RecursionError is text that is not a JSON object: the call
    # comes back with `parsed` None like any other such answer, and is not a failed call.
    endless = "[" * 200_000 + "]" * 200_000
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(endless)))
    out = complete(SONNET, "q", role="critic", schema=SCHEMA)
    assert out.parsed is None and out.text == endless and not out.refusal


def test_anthropic_refusal(monkeypatch):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message("", stop_reason="refusal", category="bio")))
    out = complete(SONNET, "q", role="panel", schema=SCHEMA)
    assert out.refusal and out.refusal_category == "bio" and out.parsed is None
    assert out.stop_reason == "refusal"


def test_anthropic_fallback_request_and_reporting(monkeypatch):
    served = anthropic_message(
        "ok",
        model="claude-sonnet-5",
        beta=True,
        iterations=[
            {
                "type": "message",
                "input_tokens": 1000,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
            {
                "type": "fallback_message",
                "model": "claude-sonnet-5",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        ],
    )
    client = use(monkeypatch, "anthropic", FakeAnthropic(served))
    out = complete(SONNET, "q", role="generator", allow_fallback=True)

    assert not client.messages.calls
    (kwargs,) = client.beta.messages.calls
    assert kwargs["betas"] == ["server-side-fallback-2026-07-01"] and kwargs["fallbacks"] == "default"
    assert out.fallback_used and out.model == "claude-sonnet-5" and not out.refusal


def test_anthropic_fallback_requested_but_not_needed(monkeypatch):
    plain = anthropic_message(
        "ok",
        beta=True,
        iterations=[
            {
                "type": "message",
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            }
        ],
    )
    use(monkeypatch, "anthropic", FakeAnthropic(plain))
    out = complete(SONNET, "q", role="generator", allow_fallback=True)
    assert not out.fallback_used and out.model == "claude-sonnet-5-5"


# ── openai ────────────────────────────────────────────────────────────────────────────────────────


def test_openai_plain_request_shape(monkeypatch):
    client = use(
        monkeypatch,
        "openai",
        FakeOpenAI(openai_response([{"type": "output_text", "text": "hello", "annotations": []}])),
    )
    out = complete(GPT, "hi", role="panel", system="be brief")

    (kwargs,) = client.responses.calls
    assert kwargs == {
        "model": "gpt-6.1-sol",
        "input": "hi",
        "reasoning": {"effort": "high"},
        "max_output_tokens": 32000,
        "instructions": "be brief",
    }
    assert out.text == "hello" and not out.refusal and out.parsed is None
    assert out.model == "gpt-6.1-sol-2026-10-01" and out.stop_reason == "completed"
    assert (out.input_tokens, out.output_tokens) == (200, 300)
    assert out.cost_usd is None  # price unknown


def test_openai_schema_uses_strict_json_schema(monkeypatch):
    content = [{"type": "output_text", "text": '{"answer": "KO"}', "annotations": []}]
    client = use(monkeypatch, "openai", FakeOpenAI(openai_response(content)))
    out = complete(GPT, [{"role": "user", "content": "q"}], role="checker", schema=SCHEMA)

    (kwargs,) = client.responses.calls
    assert kwargs["text"] == {
        "format": {"type": "json_schema", "name": "answer", "schema": SCHEMA, "strict": True}
    }
    assert "temperature" not in kwargs and "top_p" not in kwargs
    assert out.parsed == {"answer": "KO"}


def test_openai_refusal_content_item(monkeypatch):
    use(monkeypatch, "openai", FakeOpenAI(openai_response([{"type": "refusal", "refusal": "I can't help."}])))
    out = complete(GPT, "q", role="panel", schema=SCHEMA)
    assert out.refusal and out.parsed is None and out.text == "I can't help."
    assert out.refusal_category is None


def test_openai_content_filter_counts_as_refusal(monkeypatch):
    use(
        monkeypatch,
        "openai",
        FakeOpenAI(openai_response([], status="incomplete", incomplete="content_filter")),
    )
    out = complete(GPT, "q", role="panel")
    assert out.refusal and out.refusal_category == "content_filter" and out.stop_reason == "content_filter"


def test_openai_fallback_is_recorded_not_faked(monkeypatch, tmp_path):
    client = use(
        monkeypatch,
        "openai",
        FakeOpenAI(openai_response([{"type": "output_text", "text": "x", "annotations": []}])),
    )
    ledger = Ledger(tmp_path / "calls.jsonl")
    with pytest.warns(UserWarning, match="no server-side refusal fallback"):
        out = complete(GPT, "q", role="generator", allow_fallback=True, ledger=ledger)
    (kwargs,) = client.responses.calls
    assert "fallbacks" not in kwargs and not out.fallback_used
    (line,) = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert json.loads(line)["fallback_requested"] is True and json.loads(line)["fallback_used"] is False


# ── cost, ledger integration, errors ──────────────────────────────────────────────────────────────


# ── chat completions providers (benchmark solvers) ────────────────────────────────────────────────

GEMINI = RoleSpec(
    provider="google", model="gemini-4-carbon", price_per_mtok=Price(input=2.0, output=10.0), effort="max"
)
QWEN = RoleSpec(
    provider="openrouter", model="qwen/qwen4-max", price_per_mtok=Price(input=1.0, output=4.0), effort="max"
)


def test_google_request_shape_and_thinking_tokens_are_billed_as_output(monkeypatch):
    # Gemini's compatibility API counts thinking only in total_tokens: 100 in, 40 visible, 360 thought.
    client = use(monkeypatch, "google", FakeChat(chat_completion("hello", total=500)))
    out = complete(GEMINI, "hi", role="solver", system="be brief")

    (kwargs,) = client.calls
    assert kwargs == {
        "model": "gemini-4-carbon",
        "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        "max_completion_tokens": 32000,
        "reasoning_effort": "high",  # the compatibility layer stops at high
    }
    assert out.text == "hello" and not out.refusal and out.stop_reason == "stop"
    assert (out.input_tokens, out.output_tokens) == (100, 400)
    assert out.cost_usd == pytest.approx((100 * 2.0 + 400 * 10.0) / 1e6)


def test_openrouter_request_shape_and_cost_comes_from_the_response(monkeypatch):
    reply = chat_completion("hello", model="qwen/qwen4-max", cost=0.0123)
    reply.provider = "Alibaba"  # OpenRouter names the serving host beside the standard fields
    client = use(monkeypatch, "openrouter", FakeChat(reply))
    out = complete(QWEN, [{"role": "user", "content": "hi"}], role="solver", schema=SCHEMA)

    (kwargs,) = client.calls
    assert kwargs == {
        "model": "qwen/qwen4-max",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 32000,
        "extra_body": {
            "reasoning": {"effort": "xhigh"},
            "usage": {"include": True},
            "provider": {"order": ["Alibaba"], "allow_fallbacks": False},  # llm.OPENROUTER_HOSTS
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": SCHEMA, "strict": True},
        },
    }
    assert out.model == "qwen/qwen4-max" and out.parsed is None  # "hello" is not a JSON object
    assert (out.input_tokens, out.output_tokens) == (100, 40)
    assert out.cost_usd == pytest.approx(0.0123)  # the billed figure, not the price table's
    assert out.served_by == "Alibaba"


def test_an_openrouter_model_with_no_listed_host_is_routed_freely(monkeypatch):
    other = QWEN.model_copy(update={"model": "qwen/qwen3.8-max-prime"})
    client = use(monkeypatch, "openrouter", FakeChat(chat_completion("hello", model=other.model)))
    out = complete(other, "hi", role="solver")
    assert "provider" not in client.calls[0]["extra_body"] and out.served_by is None


def test_openrouter_without_a_reported_cost_uses_the_price_table(monkeypatch):
    use(monkeypatch, "openrouter", FakeChat(chat_completion('{"answer": "x"}', model="qwen/qwen4-max")))
    out = complete(QWEN, "hi", role="solver", schema=SCHEMA)
    assert out.parsed == {"answer": "x"}
    assert out.cost_usd == pytest.approx((100 * 1.0 + 40 * 4.0) / 1e6)


@pytest.mark.parametrize(
    ("reply", "category"),
    [
        (chat_completion(None, finish="content_filter"), "content_filter"),
        (chat_completion(None, refusal="I can't help with that."), None),
    ],
)
def test_chat_refusals_are_reported_not_raised(monkeypatch, reply, category):
    use(monkeypatch, "google", FakeChat(reply))
    out = complete(GEMINI, "hi", role="solver", schema=SCHEMA)
    assert out.refusal and out.parsed is None and out.refusal_category == category
    assert out.text == ("" if category else "I can't help with that.")


def test_a_chat_reply_with_no_choices_is_a_failed_call(monkeypatch, tmp_path):
    empty = ChatCompletion.model_construct(id="x", choices=[], model="qwen/qwen4-max", usage=None)
    use(monkeypatch, "openrouter", FakeChat(empty))
    ledger = Ledger(tmp_path / "calls.jsonl")
    with pytest.raises(LLMError, match="no choices"):
        complete(QWEN, "hi", role="solver", ledger=ledger)
    [line] = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    record = CallRecord.model_validate_json(line)
    assert record.error and "no choices" in record.error and record.provider == "openrouter"


def _with_choice(reply: ChatCompletion, **fields) -> ChatCompletion:
    for name, value in fields.items():
        setattr(reply.choices[0], name, value)
    return reply


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        # OpenRouter carries a mid-generation failure on the choice, beside the partial text.
        (
            _with_choice(chat_completion('{"answer": "par', model="qwen/qwen4-max"), error={"code": 502}),
            "generation failed upstream: {'code': 502}",
        ),
        # The live client does not validate finish_reason, so "error" arrives as sent.
        (
            _with_choice(chat_completion("", model="qwen/qwen4-max"), finish_reason="error"),
            "generation failed upstream: finish_reason error",
        ),
        # A cold host returns nothing and no reason.
        (chat_completion("", model="qwen/qwen4-max"), "empty reply with finish_reason 'stop'"),
        (chat_completion(None, model="qwen/qwen4-max"), "empty reply with finish_reason 'stop'"),
    ],
)
def test_an_upstream_failure_inside_a_200_is_a_failed_call_not_an_answer(monkeypatch, reply, message):
    use(monkeypatch, "openrouter", FakeChat(reply))
    with pytest.raises(LLMError, match=message):
        complete(QWEN, "hi", role="solver")


def test_an_answer_cut_off_at_the_cap_is_still_the_models_answer(monkeypatch):
    use(monkeypatch, "google", FakeChat(chat_completion("", finish="length", total=32100)))
    out = complete(GEMINI, "hi", role="solver")
    assert out.text == "" and not out.refusal and out.stop_reason == "length"
    assert out.output_tokens == 32000  # all of it thinking


def test_a_status_errors_body_reaches_the_ledger(monkeypatch, tmp_path):
    class Quota(Exception):
        body = [{"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exceeded for the day"}}]

        def __str__(self):
            return "Error code: 429"

    class Failing:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(Quota())))

    use(monkeypatch, "google", Failing())
    with pytest.raises(LLMError, match=r"Error code: 429 \| .*RESOURCE_EXHAUSTED"):
        complete(GEMINI, "hi", role="solver", ledger=Ledger(tmp_path / "calls.jsonl"))
    assert "quota exceeded for the day" in (tmp_path / "calls.jsonl").read_text(encoding="utf-8")


def test_chat_fallback_is_recorded_not_faked(monkeypatch):
    use(monkeypatch, "google", FakeChat(chat_completion("hello")))
    with pytest.warns(UserWarning, match="google has no server-side refusal fallback"):
        out = complete(GEMINI, "hi", role="generator", allow_fallback=True)
    assert not out.fallback_used


def test_chat_clients_point_at_the_providers_own_endpoint(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder")
    llm.get_client.cache_clear()
    try:
        google, router = llm.get_client("google"), llm.get_client("openrouter")
        assert str(google.base_url) == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert str(router.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
        assert google.max_retries == router.max_retries == llm.MAX_RETRIES
        monkeypatch.delenv("GEMINI_API_KEY")
        llm.get_client.cache_clear()
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
            llm.get_client("google")
    finally:
        llm.get_client.cache_clear()


def test_cost_usd():
    assert cost_usd(Price(input=2.0, output=10.0), 1_000_000, 100_000) == pytest.approx(3.0)
    assert cost_usd(Price(input=2.0, output=None), 10, 10) is None
    assert cost_usd(Price(), 10, 10) is None


def test_cost_usd_prices_the_cached_parts_of_the_prompt_at_their_own_rates():
    # 1M prompt tokens: 800k read from Anthropic's prompt cache, 100k written to it, 100k neither.
    parts = dict(cache_read_tokens=800_000, cache_write_tokens=100_000)
    plain = Price(input=2.0, output=10.0)
    # No cache rates named: a read costs 0.1x the input price, a write 1.25x.
    assert cost_usd(plain, 1_000_000, 100_000, **parts) == pytest.approx(0.2 + 0.16 + 0.25 + 1.0)
    named = Price(input=2.0, output=10.0, cache_read=0.1, cache_write=4.0)
    assert cost_usd(named, 1_000_000, 100_000, **parts) == pytest.approx(0.2 + 0.08 + 0.4 + 1.0)
    free_reads = Price(input=2.0, output=10.0, cache_read=0.0)  # a rate of 0 is a rate, not "unset"
    assert cost_usd(free_reads, 1_000_000, 100_000, **parts) == pytest.approx(0.2 + 0.0 + 0.25 + 1.0)
    # With nothing cached the figure is the one it always was, to the last bit.
    for tokens in ((1000, 500), (43012, 517), (1_234_567, 89_012)):
        assert cost_usd(plain, *tokens) == (tokens[0] * 2.0 + tokens[1] * 10.0) / 1e6
    assert cost_usd(Price(output=10.0, cache_read=0.1), 10, 10, **parts) is None


def test_a_roster_entry_may_name_cache_rates_and_need_not():
    entry = {"provider": "anthropic", "model": "claude-sonnet-5-5"}
    assert RoleSpec.model_validate(entry).price_per_mtok == Price()
    priced = entry | {"price_per_mtok": {"input": 2.0, "output": 10.0, "cache_read": 0.1}}
    price = RoleSpec.model_validate(priced).price_per_mtok
    assert (price.cache_read, price.cache_write) == (0.1, None)
    with pytest.raises(ValidationError):
        RoleSpec.model_validate(entry | {"price_per_mtok": {"input": 2.0, "cached_input": 0.2}})


def test_complete_records_metadata_only(monkeypatch, tmp_path):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message("SECRET ANSWER")))
    ledger = Ledger(tmp_path / "calls.jsonl")
    complete(SONNET, "SECRET PROMPT", role="judge", system="SECRET SYSTEM", ledger=ledger, tag="t-01")

    raw = (tmp_path / "calls.jsonl").read_text()
    assert "SECRET" not in raw
    record = CallRecord.model_validate_json(raw)
    assert (record.role, record.tag, record.model_requested, record.model_used) == (
        "judge",
        "t-01",
        "claude-sonnet-5-5",
        "claude-sonnet-5-5",
    )
    assert record.cost_usd == pytest.approx(0.007) and record.error is None
    assert ledger.spent(role="judge") == pytest.approx(0.007)


def test_complete_records_refusals(monkeypatch, tmp_path):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message("", stop_reason="refusal", category="bio")))
    ledger = Ledger(tmp_path / "calls.jsonl")
    complete(SONNET, "q", role="panel", ledger=ledger)
    record = CallRecord.model_validate_json((tmp_path / "calls.jsonl").read_text())
    assert record.refusal and record.refusal_category == "bio" and record.stop_reason == "refusal"


def test_complete_failure_is_recorded_and_raised(monkeypatch, tmp_path):
    use(monkeypatch, "anthropic", FakeAnthropic(error=ConnectionError("network down")))
    ledger = Ledger(tmp_path / "calls.jsonl")
    with pytest.raises(LLMError, match="network down") as info:
        complete(SONNET, "q", role="critic", ledger=ledger)
    assert isinstance(info.value.__cause__, ConnectionError)
    record = CallRecord.model_validate_json((tmp_path / "calls.jsonl").read_text())
    assert record.error == "ConnectionError: network down" and record.model_used is None


def test_budget_exceeded_blocks_the_call(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message("ok")))
    ledger = Ledger(None, budget_usd=0.01)
    complete(SONNET, "q", role="generator", ledger=ledger)  # $0.007, under budget
    complete(SONNET, "q", role="generator", ledger=ledger)  # starts under budget, ends at $0.014
    with pytest.raises(BudgetExceeded):
        complete(SONNET, "q", role="generator", ledger=ledger)
    assert len(client.messages.calls) == 2


def test_get_client_sets_retries(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    llm.get_client.cache_clear()
    try:
        assert llm.get_client("anthropic").max_retries == llm.MAX_RETRIES
        assert llm.get_client("openai").max_retries == llm.MAX_RETRIES
        assert llm.get_client("openai") is llm.get_client("openai")
    finally:
        llm.get_client.cache_clear()


# ── roster ────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def cfg_models(repo_root: Path) -> dict:
    return OmegaConf.to_container(OmegaConf.load(repo_root / "configs/models/default.yaml"), resolve=True)


def test_load_roster_from_default_yaml(cfg_models):
    roster = llm.load_roster(cfg_models)
    assert roster["generator"] == RoleSpec(
        provider="anthropic",
        model="claude-sonnet-5-5",
        effort="high",
        max_tokens=128000,
        price_per_mtok=Price(input=2.0, output=10.0),
    )
    assert [s.model for s in roster["panel"]] == ["gpt-6.1-sol", "claude-sonnet-5-5"]
    assert [s.provider for s in roster["checker"]] == ["openai", "anthropic"]
    assert roster["judge_regrade"].model == "gpt-6.1-sol"
    assert roster["judge_regrade"].price_per_mtok == Price(input=2.0, output=10.0)
    assert roster["heldout"] is None


def test_refusal_fallback_roles(cfg_models):
    assert all(llm.allows_refusal_fallback(cfg_models, r) for r in ("generator", "critic", "adversary"))
    measured = ("panel", "checker", "judge", "judge_regrade", "heldout")
    assert not any(llm.allows_refusal_fallback(cfg_models, r) for r in measured)


def test_refusal_fallback_rejects_measured_roles(cfg_models):
    cfg_models["refusal_fallback"] = ["generator", "panel"]
    with pytest.raises(ValueError, match="panel"):
        llm.load_roster(cfg_models)


def test_role_spec_rejects_sampling_params():
    with pytest.raises(ValidationError):
        RoleSpec(provider="anthropic", model="claude-sonnet-5-5", temperature=0.0)
