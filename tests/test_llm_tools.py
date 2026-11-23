"""Offline tests for tool calling in llm.py: the three wire formats (build contract §5).

For each of Anthropic Messages (streamed), OpenAI Responses and Chat Completions (Gemini's OpenAI-compatible
endpoint, OpenRouter): the tools go out in the provider's shape, a tool-call reply comes back as
`Completion.tool_calls`, a second request built with `assistant_history` + `tool_results` is valid,
`tool_choice="none"` is sent, arguments that cannot be trusted are reported and not raised, and a call
without tools sends exactly what it sent before.

Two kinds of fake, neither of which leaves the process. Most tests replace the SDK client, as
tests/test_llm.py does, and return real SDK response objects. The `wire` tests at the end keep the real SDK
client and replace its HTTP transport, so they see the request body the SDK writes and the reply objects it
builds. `conforms` checks a request piece against the SDK's own request type for it; a piece that needs
`provider_fields` is one the SDK's types do not know, which only a live call can confirm.

The later sections cover what a tool loop leans on beside the shapes: Anthropic's prompt cache and its token
counts, a streamed reply that breaks on its way, `timeout_s` (with a clock the test moves, so nothing
sleeps; then against a server on 127.0.0.1 with waits of a second or two, for what only a socket and wall
time can show), and arguments that hold a character no file can or that nest without end.

Everything named here is invented (cell line ALPHA-1, compound ZX-17).

    uv run pytest tests/test_llm_tools.py -q
"""

import contextlib
import copy
import dataclasses
import gc
import json
import re
import socket
import threading
import time
from types import SimpleNamespace

import anthropic
import httpx2  # the HTTP library both SDKs are built on here
import openai
import pytest
from anthropic.types import (
    CacheControlEphemeralParam,
    Message,
    MessageParam,
    ParsedTextBlock,
    TextBlockParam,
    ThinkingBlockParam,
    ToolChoiceNoneParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
    ToolUseBlockParam,
)
from anthropic.types.beta import BetaMessage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    Response,
    ResponseFunctionToolCallParam,
    ResponseOutputMessageParam,
    ResponseReasoningItemParam,
)
from openai.types.responses.response_input_item_param import FunctionCallOutput
from pydantic import TypeAdapter, ValidationError

from p2c_task_re import llm
from p2c_task_re.ledger import CallRecord, Ledger
from p2c_task_re.llm import (
    Completion,
    LLMError,
    LLMTimeout,
    Price,
    RetryAfterTooLong,
    RoleSpec,
    ToolCall,
    ToolSpec,
    assistant_history,
    complete,
    tool_results,
    user_message,
    was_cut_off,
)

SONNET = RoleSpec(
    provider="anthropic", model="claude-sonnet-5-5", price_per_mtok=Price(input=2.0, output=10.0)
)
GPT = RoleSpec(provider="openai", model="gpt-6.1-sol")
GEMINI = RoleSpec(provider="google", model="gemini-4-carbon", effort="max")
QWEN = RoleSpec(provider="openrouter", model="qwen/qwen4-max", effort="max")

SEARCH = ToolSpec(
    name="search_evidence",
    description="Search the records of the atlas by what was done to which cells.",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
        "required": ["query"],
        "additionalProperties": False,
    },
)
REVEAL = ToolSpec(
    name="reveal_outcome",
    description="Show what happened in the named records.",
    parameters={
        "type": "object",
        "properties": {"records": {"type": "array", "items": {"type": "string"}}},
        "required": ["records"],
    },
)
TOOLS = [SEARCH, REVEAL]
QUESTION = "What does compound ZX-17 do to marker M3 in cell line ALPHA-1?"
GUIDE = "You may search a synthetic atlas."
FOUND = '{"hits": [{"record": "R7", "perturbation": "compound ZX-17"}], "budget": {"actions_left": 19}}'
NOTHING = '{"error": {"code": "unknown_handle", "message": "no such record"}, "budget": {"actions_left": 19}}'
NOTE = "Reply now with your final answer."  # what a loop says before its last, tool-free turn

# What each provider's request is without tools: the shapes tests/test_llm.py pins.
ANTHROPIC_PLAIN = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 32000,
    "messages": [{"role": "user", "content": QUESTION}],
    "thinking": {"type": "adaptive"},
    "output_config": {"effort": "high"},
    "system": GUIDE,
}
OPENAI_PLAIN = {
    "model": "gpt-6.1-sol",
    "input": QUESTION,
    "reasoning": {"effort": "high"},
    "max_output_tokens": 32000,
    "instructions": GUIDE,
}
GOOGLE_PLAIN = {
    "model": "gemini-4-carbon",
    "messages": [{"role": "system", "content": GUIDE}, {"role": "user", "content": QUESTION}],
    "max_completion_tokens": 32000,
    "reasoning_effort": "high",
}
OPENROUTER_PLAIN = {
    "model": "qwen/qwen4-max",
    "messages": [{"role": "system", "content": GUIDE}, {"role": "user", "content": QUESTION}],
    "max_tokens": 32000,
    "extra_body": {
        "reasoning": {"effort": "xhigh"},
        "usage": {"include": True},
        "provider": {"order": ["Alibaba"], "allow_fallbacks": False},
    },
}
ANTHROPIC_TOOLS = [
    {"name": SEARCH.name, "description": SEARCH.description, "input_schema": SEARCH.parameters},
    {"name": REVEAL.name, "description": REVEAL.description, "input_schema": REVEAL.parameters},
]
# A request with tools that the model may call: the tools, and the prompt cache asked for.
ANTHROPIC_LOOP = ANTHROPIC_PLAIN | {"tools": ANTHROPIC_TOOLS, "cache_control": {"type": "ephemeral"}}
OPENAI_TOOLS = [
    {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
        "strict": False,
    }
    for tool in TOOLS
]
CHAT_TOOLS = [
    {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }
    for tool in TOOLS
]


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────


def conforms(value: dict, param: type, *, provider_fields: tuple[str, ...] = ()) -> None:
    """`value` is a valid instance of the SDK's request type `param` and has no key that type does not name
    (`provider_fields` excepted: a provider's own additions, which the SDK passes through unread)."""
    TypeAdapter(param).validate_python(value)
    unknown = set(value) - set(param.__annotations__) - set(provider_fields)
    assert not unknown, f"{param.__name__} has no field {sorted(unknown)}"


ANTHROPIC_BLOCKS = {
    "text": TextBlockParam,
    "thinking": ThinkingBlockParam,
    "tool_use": ToolUseBlockParam,
    "tool_result": ToolResultBlockParam,
}
RESPONSES_ITEMS = {
    "reasoning": ResponseReasoningItemParam,
    "function_call": ResponseFunctionToolCallParam,
    "function_call_output": FunctionCallOutput,
    "message": ResponseOutputMessageParam,
}


def anthropic_history_conforms(messages: list[dict]) -> None:
    for message in messages:
        TypeAdapter(MessageParam).validate_python(message)
        assert set(message) == {"role", "content"}
        for block in [] if isinstance(message["content"], str) else message["content"]:
            conforms(block, ANTHROPIC_BLOCKS[block["type"]])
    # Every tool_use is answered, in order, by the tool_result blocks that open the next user turn.
    for turn, after in zip(messages, messages[1:], strict=False):
        asked = [b["id"] for b in turn["content"] if isinstance(b, dict) and b["type"] == "tool_use"]
        if turn["role"] == "assistant" and asked:
            answered = [b["tool_use_id"] for b in after["content"][: len(asked)]]
            assert after["role"] == "user" and answered == asked


def responses_history_conforms(items: list[dict]) -> None:
    for item in items:
        conforms(item, RESPONSES_ITEMS[item["type"]] if "type" in item else EasyInputMessageParam)
    asked = [item["call_id"] for item in items if item.get("type") == "function_call"]
    answered = [item["call_id"] for item in items if item.get("type") == "function_call_output"]
    assert asked == answered
    assert items[-1].get("type") != "reasoning"  # the API refuses a reasoning item with nothing after it


def chat_history_conforms(messages: list[dict], *, provider_fields: tuple[str, ...] = ()) -> None:
    kinds = {
        "user": ChatCompletionUserMessageParam,
        "assistant": ChatCompletionAssistantMessageParam,
        "tool": ChatCompletionToolMessageParam,
    }
    for index, message in enumerate(messages):
        if message["role"] == "system":
            continue
        conforms(message, kinds[message["role"]], provider_fields=provider_fields)
        calls = message.get("tool_calls") or []
        for call in calls:
            conforms(call, ChatCompletionMessageFunctionToolCallParam, provider_fields=provider_fields)
            assert isinstance(json.loads(call["function"]["arguments"]), dict)
        answers = messages[index + 1 : index + 1 + len(calls)]
        assert [answer.get("tool_call_id") for answer in answers] == [call["id"] for call in calls]


def use(monkeypatch, provider, client):
    monkeypatch.setattr(llm, "get_client", lambda p: client if p == provider else pytest.fail(p))
    return client


# ── fakes: the SDK clients, each answering from a queue of replies ────────────────────────────────


class FakeStream:
    def __init__(self, reply):
        self.reply = reply

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        if isinstance(self.reply, Exception):  # the SDK raises while it reads the stream, not before
            raise self.reply
        return self.reply


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def stream(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return FakeStream(self.replies.pop(0))


class FakeAnthropic:
    def __init__(self, *replies):
        self.messages = FakeMessages(replies)
        self.beta = SimpleNamespace(messages=FakeMessages(replies))


class FakeOpenAI:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.responses = self

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.replies.pop(0)


class FakeChat(FakeOpenAI):
    def __init__(self, *replies):
        super().__init__(*replies)
        self.chat = SimpleNamespace(completions=self)


THINKING = {"type": "thinking", "thinking": "", "signature": "sig-7f3a"}


def tool_use(call_id, name, arguments):
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def anthropic_message(
    content, *, stop_reason="tool_use", category=None, usage=(1000, 500), cached=None, beta=False
):
    """`cached` is (read, written): the prompt cache's two counts, which `usage[0]` then does not include."""
    data = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_details": {"type": "refusal", "category": category} if stop_reason == "refusal" else None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }
    if cached is not None:
        data["usage"] |= {"cache_read_input_tokens": cached[0], "cache_creation_input_tokens": cached[1]}
    return (BetaMessage if beta else Message).model_validate(data)


REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-91c2"}


def function_call(call_id, name, arguments, *, status="completed"):
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    }


def output_message(text):
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def openai_response(output, *, status="completed", incomplete=None):
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-6.1-sol-2026-10-01",
            "status": status,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": output,
            "usage": {
                "input_tokens": 200,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": 300,
                "output_tokens_details": {"reasoning_tokens": 250},
                "total_tokens": 500,
            },
        }
    )


def chat_call(call_id, name, arguments, **extra):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}, **extra}


def chat_completion(message, *, finish="tool_calls", model="gemini-4-carbon"):
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", **message}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        }
    )


# ── anthropic ─────────────────────────────────────────────────────────────────────────────────────

ANTHROPIC_CALLS = [
    THINKING,
    {"type": "text", "text": "I will look this up."},
    tool_use("toolu_1", "search_evidence", {"query": "ZX-17 ALPHA-1", "limit": 3}),
    tool_use("toolu_2", "reveal_outcome", {"records": ["R7"]}),
]


def test_anthropic_sends_the_tools_in_its_shape(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS)))
    complete(SONNET, QUESTION, role="solver", system=GUIDE, tools=TOOLS)

    (kwargs,) = client.messages.calls
    assert kwargs == ANTHROPIC_LOOP  # no tool_choice: auto is the default
    for tool in kwargs["tools"]:
        conforms(tool, ToolParam)
    assert not client.beta.messages.calls


def test_anthropic_tool_calls_are_parsed_and_the_turn_is_kept_whole(monkeypatch):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS)))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)

    assert out.tool_calls == [
        ToolCall(id="toolu_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}),
        ToolCall(id="toolu_2", name="reveal_outcome", arguments={"records": ["R7"]}),
    ]
    assert out.text == "I will look this up." and out.stop_reason == "tool_use"
    assert not out.refusal and not was_cut_off(out)
    assert (out.input_tokens, out.output_tokens) == (1000, 500)
    assert out.cost_usd == pytest.approx(1000 * 2e-6 + 500 * 10e-6)
    # The thinking block, signature included, goes back exactly as it came.
    assert out.assistant_turn == [{"role": "assistant", "content": ANTHROPIC_CALLS}]
    assert assistant_history(SONNET, out) == out.assistant_turn


def test_anthropic_second_request_carries_the_turn_and_its_results(monkeypatch):
    said = [THINKING, {"type": "text", "text": "Marker M3 goes down."}]
    answer = anthropic_message(said, stop_reason="end_turn")
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS), answer))

    history = [user_message(SONNET, QUESTION)]
    first = complete(SONNET, history, role="solver", system=GUIDE, tools=TOOLS)
    history += assistant_history(SONNET, first)
    search, reveal = first.tool_calls
    history += tool_results(SONNET, [(search, FOUND), (reveal, NOTHING)], failed={reveal.id})
    second = complete(SONNET, history, role="solver", system=GUIDE, tools=TOOLS)

    one, two = client.messages.calls
    assert one == ANTHROPIC_LOOP
    assert two == one | {
        "messages": [
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": ANTHROPIC_CALLS},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": FOUND},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": NOTHING, "is_error": True},
                ],
            },
        ]
    }
    anthropic_history_conforms(two["messages"])
    assert (
        second.text == "Marker M3 goes down." and second.tool_calls == [] and second.stop_reason == "end_turn"
    )
    assert second.assistant_turn == [{"role": "assistant", "content": said}]


def test_anthropic_tool_choice_none_keeps_the_tools_in_the_request(monkeypatch):
    reply = anthropic_message([{"type": "text", "text": "final"}], stop_reason="end_turn")
    client = use(monkeypatch, "anthropic", FakeAnthropic(reply))
    asked = [
        (ToolCall(id="toolu_1", name="search_evidence", arguments={}), FOUND),
        (ToolCall(id="toolu_2", name="reveal_outcome", arguments={}), NOTHING),
    ]
    history = [
        user_message(SONNET, QUESTION),
        {"role": "assistant", "content": ANTHROPIC_CALLS},
        *tool_results(SONNET, asked),
        user_message(SONNET, NOTE),
    ]
    sent = copy.deepcopy(history)
    out = complete(SONNET, history, role="solver", system=GUIDE, tools=TOOLS, tool_choice="none")

    (kwargs,) = client.messages.calls
    assert kwargs["tools"] == ANTHROPIC_TOOLS and kwargs["tool_choice"] == {"type": "none"}
    conforms(kwargs["tool_choice"], ToolChoiceNoneParam)
    assert out.text == "final" and out.tool_calls == []
    # The note after the tool results goes out in the same user turn, results first; the caller's list
    # is left as it was.
    assert kwargs["messages"] == [
        *history[:2],
        {"role": "user", "content": [*history[2]["content"], {"type": "text", "text": NOTE}]},
    ]
    anthropic_history_conforms(kwargs["messages"])
    assert history == sent


def test_anthropic_user_turns_in_a_row_go_out_as_one():
    alone = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert llm._merge_user_turns(alone) is alone  # nothing to merge: the list itself
    apart = [*alone, {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]
    assert llm._merge_user_turns(apart) == [
        *alone,
        {"role": "user", "content": [{"type": "text", "text": "c"}, {"type": "text", "text": "d"}]},
    ]
    assert len(apart) == 4 and apart[2] == {"role": "user", "content": "c"}


def test_anthropic_tools_ride_the_fallback_surface_too(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS, beta=True)))
    out = complete(SONNET, QUESTION, role="generator", tools=TOOLS, allow_fallback=True)
    (kwargs,) = client.beta.messages.calls
    assert kwargs["tools"] == ANTHROPIC_TOOLS and kwargs["fallbacks"] == "default"
    assert kwargs["cache_control"] == {"type": "ephemeral"}  # the beta surface takes the same field
    assert [call.name for call in out.tool_calls] == ["search_evidence", "reveal_outcome"]


def test_anthropic_a_call_the_cap_cut_into_is_reported_not_run(monkeypatch):
    # The SDK reads a cut-off input leniently: half of it arrives looking like a whole object.
    content = [
        THINKING,
        tool_use("toolu_1", "search_evidence", {"query": "ZX-17"}),
        tool_use("toolu_2", "reveal_outcome", {"records": ["R7"]}),
    ]
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(content, stop_reason="max_tokens")))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)

    whole, cut = out.tool_calls
    assert whole == ToolCall(id="toolu_1", name="search_evidence", arguments={"query": "ZX-17"})
    assert cut.id == "toolu_2" and cut.arguments == {} and "cut off (max_tokens)" in cut.arguments_error
    assert was_cut_off(out) and out.stop_reason == "max_tokens" and not out.refusal
    # The turn itself is not rewritten, and answering both calls makes a valid next request.
    assert out.assistant_turn == [{"role": "assistant", "content": content}]
    history = [user_message(SONNET, QUESTION), *assistant_history(SONNET, out)]
    history += tool_results(SONNET, [(whole, FOUND), (cut, cut.arguments_error)], failed={cut.id})
    anthropic_history_conforms(history)


def test_anthropic_a_reply_cut_off_after_its_text_keeps_its_calls(monkeypatch):
    content = [tool_use("toolu_1", "search_evidence", {"query": "ZX-17"}), {"type": "text", "text": "And th"}]
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(content, stop_reason="max_tokens")))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert out.tool_calls == [ToolCall(id="toolu_1", name="search_evidence", arguments={"query": "ZX-17"})]


def test_anthropic_input_that_is_not_an_object_is_reported_not_raised(monkeypatch):
    reply = anthropic_message([tool_use("toolu_1", "search_evidence", {})])
    # The stream helper builds blocks without validating them, so this is how a non-object input arrives.
    reply.content[0] = ToolUseBlock.model_construct(
        id="toolu_1", name="search_evidence", input=["ZX-17"], type="tool_use"
    )
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    (call,) = out.tool_calls
    assert call.arguments == {} and call.arguments_error == 'the arguments are not a JSON object: ["ZX-17"]'


def test_anthropic_a_refusal_reports_no_calls(monkeypatch, tmp_path):
    content = [THINKING, tool_use("toolu_1", "search_evidence", {"query": "ZX"})]
    reply = anthropic_message(content, stop_reason="refusal", category="bio")
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    ledger = Ledger(tmp_path / "calls.jsonl")
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS, ledger=ledger)
    assert out.refusal and out.refusal_category == "bio" and out.stop_reason == "refusal"
    assert out.tool_calls == [] and out.text == ""
    record = CallRecord.model_validate_json((tmp_path / "calls.jsonl").read_text())
    assert record.refusal and record.stop_reason == "refusal" and record.error is None


def test_anthropic_a_paused_turn_is_sent_back_as_it_came_and_resumed(monkeypatch):
    paused_content = [THINKING, {"type": "text", "text": "Still working. "}]
    paused = anthropic_message(paused_content, stop_reason="pause_turn", usage=(1000, 100))
    done = anthropic_message([{"type": "text", "text": "Done."}], stop_reason="end_turn", usage=(1100, 50))
    client = use(monkeypatch, "anthropic", FakeAnthropic(paused, done))
    out = complete(SONNET, QUESTION, role="solver", system=GUIDE, tools=TOOLS)

    one, two = client.messages.calls
    assert two == one | {
        "messages": [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": paused_content}]
    }
    assert out.text == "Still working. Done." and out.stop_reason == "end_turn"
    assert (out.input_tokens, out.output_tokens) == (2100, 150)  # both calls are billed
    assert out.assistant_turn == [
        {"role": "assistant", "content": paused_content},
        {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
    ]


def test_anthropic_a_turn_that_stays_paused_is_returned_after_the_cap(monkeypatch):
    paused = anthropic_message([{"type": "text", "text": "."}], stop_reason="pause_turn")
    client = use(monkeypatch, "anthropic", FakeAnthropic(*[paused] * 10))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert len(client.messages.calls) == 1 + llm.PAUSE_RESUMES and out.stop_reason == "pause_turn"


def test_anthropic_unreadable_tool_input_is_asked_for_again_once(monkeypatch):
    unreadable = ValueError("Unable to parse tool parameter JSON from model.")
    reply = anthropic_message(ANTHROPIC_CALLS)
    client = use(monkeypatch, "anthropic", FakeAnthropic(unreadable, reply))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert len(client.messages.calls) == 2 and client.messages.calls[0] == client.messages.calls[1]
    assert len(out.tool_calls) == 2

    client = use(monkeypatch, "anthropic", FakeAnthropic(unreadable, unreadable, reply))
    with pytest.raises(LLMError, match="Unable to parse tool parameter JSON"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert len(client.messages.calls) == 1 + llm.TOOL_JSON_RETRIES

    client = use(monkeypatch, "anthropic", FakeAnthropic(unreadable, reply))
    with pytest.raises(LLMError):  # without tools nothing is sent twice, as before
        complete(SONNET, QUESTION, role="solver")
    assert len(client.messages.calls) == 1


def test_anthropic_a_request_the_api_refuses_is_not_sent_again(monkeypatch):
    # Only unreadable tool input (the SDK's ValueError) earns a second request.
    refused = anthropic.BadRequestError(
        "the request is not valid",
        response=httpx2.Response(400, request=httpx2.Request("POST", "https://anthropic.invalid")),
        body={"type": "error", "error": {"type": "invalid_request_error", "message": "not valid"}},
    )
    client = use(monkeypatch, "anthropic", FakeAnthropic(refused, anthropic_message(ANTHROPIC_CALLS)))
    with pytest.raises(LLMError, match="BadRequestError"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert len(client.messages.calls) == 1


def test_anthropic_a_paused_turn_is_not_resumed_without_tools(monkeypatch):
    paused = anthropic_message([{"type": "text", "text": "."}], stop_reason="pause_turn")
    client = use(monkeypatch, "anthropic", FakeAnthropic(paused, paused))
    out = complete(SONNET, QUESTION, role="solver")
    assert len(client.messages.calls) == 1 and out.stop_reason == "pause_turn"  # one request, as before


def test_anthropic_a_reply_with_no_content_adds_no_turn_to_the_history(monkeypatch):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message([], stop_reason="end_turn")))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert out.assistant_turn == [] and assistant_history(SONNET, out) == []  # the API refuses an empty turn


@pytest.mark.parametrize(
    "without", [{}, {"tools": None}, {"tools": []}, {"tools": [], "tool_choice": "none"}]
)
def test_anthropic_without_tools_the_request_is_what_it_was(monkeypatch, without):
    reply = anthropic_message([THINKING, {"type": "text", "text": "hello"}], stop_reason="end_turn")
    client = use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(SONNET, QUESTION, role="solver", system=GUIDE, **without)
    assert client.messages.calls == [ANTHROPIC_PLAIN]
    assert out.text == "hello" and out.tool_calls == [] and out.stop_reason == "end_turn"


def test_anthropic_the_sdks_own_additions_do_not_go_back():
    # `messages.stream()` returns text blocks with a `parsed_output` the API does not accept back.
    block = ParsedTextBlock.model_construct(type="text", text="x", parsed_output={"k": 1})
    assert llm._wire(block) == {"type": "text", "text": "x"}


# ── openai responses ──────────────────────────────────────────────────────────────────────────────

SEARCH_ARGS = '{"query": "ZX-17 ALPHA-1", "limit": 3}'
OPENAI_CALLS = [
    REASONING,
    function_call("call_1", "search_evidence", SEARCH_ARGS),
    function_call("call_2", "reveal_outcome", '{"records": ["R7"]}'),
]


def test_openai_sends_the_tools_in_its_shape(monkeypatch):
    client = use(monkeypatch, "openai", FakeOpenAI(openai_response(OPENAI_CALLS)))
    complete(GPT, QUESTION, role="solver", system=GUIDE, tools=TOOLS)

    (kwargs,) = client.calls
    assert kwargs == OPENAI_PLAIN | {"tools": OPENAI_TOOLS}
    for tool in kwargs["tools"]:
        conforms(tool, FunctionToolParam)


def test_openai_tool_calls_are_parsed_and_the_output_items_are_kept(monkeypatch):
    use(monkeypatch, "openai", FakeOpenAI(openai_response(OPENAI_CALLS)))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)

    assert out.tool_calls == [
        ToolCall(id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}),
        ToolCall(id="call_2", name="reveal_outcome", arguments={"records": ["R7"]}),
    ]
    assert out.text == "" and out.stop_reason == "completed" and not out.refusal and not was_cut_off(out)
    assert (out.input_tokens, out.output_tokens) == (200, 300)
    assert out.assistant_turn == OPENAI_CALLS  # the reasoning item goes back with the calls it led to


def test_openai_second_request_carries_the_items_and_their_outputs(monkeypatch):
    answer = openai_response([dict(REASONING, id="rs_2"), output_message("Marker M3 goes down.")])
    client = use(monkeypatch, "openai", FakeOpenAI(openai_response(OPENAI_CALLS), answer))

    history = [user_message(GPT, QUESTION)]
    first = complete(GPT, history, role="solver", system=GUIDE, tools=TOOLS)
    history += assistant_history(GPT, first)
    search, reveal = first.tool_calls
    history += tool_results(GPT, [(search, FOUND), (reveal, NOTHING)], failed={reveal.id})
    second = complete(GPT, history, role="solver", system=GUIDE, tools=TOOLS)

    one, two = client.calls
    assert one == OPENAI_PLAIN | {"input": [{"role": "user", "content": QUESTION}], "tools": OPENAI_TOOLS}
    assert two == one | {
        "input": [
            {"role": "user", "content": QUESTION},
            *OPENAI_CALLS,
            {"type": "function_call_output", "call_id": "call_1", "output": FOUND},
            {"type": "function_call_output", "call_id": "call_2", "output": NOTHING},
        ]
    }
    responses_history_conforms(two["input"])
    assert second.text == "Marker M3 goes down." and second.tool_calls == []
    responses_history_conforms([*two["input"], *assistant_history(GPT, second)])


def test_openai_tool_choice_none_keeps_the_tools_in_the_request(monkeypatch):
    client = use(monkeypatch, "openai", FakeOpenAI(openai_response([output_message("final")])))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS, tool_choice="none")
    (kwargs,) = client.calls
    assert kwargs["tools"] == OPENAI_TOOLS and kwargs["tool_choice"] == "none"
    assert out.text == "final" and out.tool_calls == []


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ('{"query": "ZX-17 AL', 'not a JSON object: {"query": "ZX-17 AL'),  # not JSON
        ('["ZX-17"]', 'not a JSON object: ["ZX-17"]'),  # JSON, not an object
    ],
)
def test_openai_malformed_arguments_are_reported_not_raised(monkeypatch, arguments, said):
    output = [REASONING, function_call("call_1", "search_evidence", arguments)]
    use(monkeypatch, "openai", FakeOpenAI(openai_response(output)))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)

    (call,) = out.tool_calls
    assert call.id == "call_1" and call.arguments == {} and said in call.arguments_error
    # What goes back is an object the provider can read; the call is answered like any other.
    assert out.assistant_turn == [REASONING, function_call("call_1", "search_evidence", "{}")]
    history = [user_message(GPT, QUESTION), *assistant_history(GPT, out)]
    responses_history_conforms(history + tool_results(GPT, [(call, call.arguments_error)]))


def test_openai_a_call_the_cap_cut_into_is_reported_and_a_dangling_reasoning_item_is_dropped(monkeypatch):
    # The cut call's arguments read as a whole object, and it is not the last item: only its own
    # `status` says it is not to be trusted.
    output = [
        REASONING,
        function_call("call_1", "search_evidence", SEARCH_ARGS),
        function_call("call_2", "search_evidence", '{"query": "ZX"}', status="incomplete"),
        dict(REASONING, id="rs_2"),
    ]
    reply = openai_response(output, status="incomplete", incomplete="max_output_tokens")
    use(monkeypatch, "openai", FakeOpenAI(reply))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)

    whole, cut = out.tool_calls
    assert whole.arguments == {"query": "ZX-17 ALPHA-1", "limit": 3} and whole.arguments_error is None
    assert cut.arguments == {} and "cut off (incomplete)" in cut.arguments_error
    assert was_cut_off(out) and out.stop_reason == "max_output_tokens"
    assert [item["type"] for item in out.assistant_turn] == ["reasoning", "function_call", "function_call"]
    history = [user_message(GPT, QUESTION), *assistant_history(GPT, out)]
    responses_history_conforms(history + tool_results(GPT, [(whole, FOUND), (cut, cut.arguments_error)]))


def test_openai_a_reply_cut_off_inside_its_last_call_is_not_trusted_even_if_it_reads_whole(monkeypatch):
    output = [function_call("call_1", "search_evidence", '{"query": "ZX"}')]
    reply = openai_response(output, status="incomplete", incomplete="max_output_tokens")
    use(monkeypatch, "openai", FakeOpenAI(reply))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    assert (
        out.tool_calls[0].arguments == {}
        and "cut off (max_output_tokens)" in out.tool_calls[0].arguments_error
    )


def test_openai_a_reply_cut_off_after_its_message_keeps_its_calls(monkeypatch):
    output = [function_call("call_1", "search_evidence", SEARCH_ARGS), output_message("And th")]
    reply = openai_response(output, status="incomplete", incomplete="max_output_tokens")
    use(monkeypatch, "openai", FakeOpenAI(reply))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    assert was_cut_off(out) and out.tool_calls == [
        ToolCall(id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3})
    ]


def test_openai_an_item_goes_back_under_the_apis_field_names(monkeypatch):
    # `async` is a Python keyword, so the SDK keeps the field as `async_`; the API knows only `async`.
    call = function_call("call_1", "search_evidence", SEARCH_ARGS) | {"async": True}
    reply = openai_response([call])
    assert reply.output[0].async_ is True
    use(monkeypatch, "openai", FakeOpenAI(reply))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    assert out.assistant_turn == [call]


def test_openai_a_refusal_reports_no_calls(monkeypatch):
    output = [function_call("call_1", "search_evidence", SEARCH_ARGS)]
    reply = openai_response(output, status="incomplete", incomplete="content_filter")
    use(monkeypatch, "openai", FakeOpenAI(reply))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    assert out.refusal and out.refusal_category == "content_filter" and out.tool_calls == []


@pytest.mark.parametrize(
    "without", [{}, {"tools": None}, {"tools": []}, {"tools": [], "tool_choice": "none"}]
)
def test_openai_without_tools_the_request_is_what_it_was(monkeypatch, without):
    client = use(monkeypatch, "openai", FakeOpenAI(openai_response([REASONING, output_message("hello")])))
    out = complete(GPT, QUESTION, role="solver", system=GUIDE, **without)
    assert client.calls == [OPENAI_PLAIN]
    assert out.text == "hello" and out.tool_calls == [] and out.stop_reason == "completed"


# ── chat completions (Gemini's compatibility API, OpenRouter) ─────────────────────────────────────

SIGNATURE = {"google": {"thought_signature": "sig-b2e0"}}  # where Gemini puts it: on the tool call
GEMINI_CALLS = [
    chat_call("call_1", "search_evidence", SEARCH_ARGS, extra_content=SIGNATURE),
    chat_call("call_2", "reveal_outcome", '{"records": ["R7"]}'),
]


@pytest.mark.parametrize(("spec", "plain"), [(GEMINI, GOOGLE_PLAIN), (QWEN, OPENROUTER_PLAIN)])
def test_chat_sends_the_tools_in_its_shape(monkeypatch, spec, plain):
    reply = chat_completion({"content": None, "tool_calls": GEMINI_CALLS}, model=spec.model)
    client = use(monkeypatch, spec.provider, FakeChat(reply))
    complete(spec, QUESTION, role="solver", system=GUIDE, tools=TOOLS)

    (kwargs,) = client.calls
    assert kwargs == plain | {"tools": CHAT_TOOLS}
    for tool in kwargs["tools"]:
        conforms(tool, ChatCompletionFunctionToolParam)


def test_chat_a_tool_call_reply_is_parsed_not_taken_for_an_empty_reply(monkeypatch):
    # No content and a finish reason that is neither `length` nor `content_filter`: the empty-reply guard
    # would have raised on this.
    reply = chat_completion({"content": None, "tool_calls": GEMINI_CALLS})
    use(monkeypatch, "google", FakeChat(reply))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)

    assert out.tool_calls == [
        ToolCall(id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}),
        ToolCall(id="call_2", name="reveal_outcome", arguments={"records": ["R7"]}),
    ]
    assert out.text == "" and out.stop_reason == "tool_calls" and not out.refusal and not was_cut_off(out)
    assert (out.input_tokens, out.output_tokens) == (100, 40)
    # The thought signature Gemini put on the first call goes back on it.
    assert out.assistant_turn == [{"role": "assistant", "content": None, "tool_calls": GEMINI_CALLS}]


def test_chat_a_tool_call_turn_is_counted_and_billed_like_any_reply(monkeypatch):
    # Thinking tokens that show only in the total, and the cost OpenRouter says it billed.
    body = chat_completion({"content": None, "tool_calls": GEMINI_CALLS}, model=QWEN.model).model_dump(
        mode="json", exclude_unset=True
    )
    body["usage"] = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 500, "cost": 0.0123}
    use(monkeypatch, "openrouter", FakeChat(ChatCompletion.model_validate(body)))
    out = complete(QWEN, QUESTION, role="solver", tools=TOOLS)
    assert len(out.tool_calls) == 2
    assert (out.input_tokens, out.output_tokens) == (100, 400) and out.cost_usd == pytest.approx(0.0123)


def test_chat_second_request_carries_the_assistant_message_and_tool_messages(monkeypatch):
    first_reply = chat_completion({"content": None, "tool_calls": GEMINI_CALLS})
    answer = chat_completion({"content": "Marker M3 goes down."}, finish="stop")
    client = use(monkeypatch, "google", FakeChat(first_reply, answer))

    history = [user_message(GEMINI, QUESTION)]
    first = complete(GEMINI, history, role="solver", system=GUIDE, tools=TOOLS)
    history += assistant_history(GEMINI, first)
    search, reveal = first.tool_calls
    history += tool_results(GEMINI, [(search, FOUND), (reveal, NOTHING)], failed={reveal.id})
    second = complete(GEMINI, history, role="solver", system=GUIDE, tools=TOOLS)

    one, two = client.calls
    assert one == GOOGLE_PLAIN | {"tools": CHAT_TOOLS}
    assert two == one | {
        "messages": [
            {"role": "system", "content": GUIDE},
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": None, "tool_calls": GEMINI_CALLS},
            {"role": "tool", "tool_call_id": "call_1", "content": FOUND},
            {"role": "tool", "tool_call_id": "call_2", "content": NOTHING},
        ]
    }
    chat_history_conforms(two["messages"], provider_fields=("extra_content",))
    assert second.text == "Marker M3 goes down." and second.tool_calls == []
    assert second.assistant_turn == [{"role": "assistant", "content": "Marker M3 goes down."}]


def test_openrouter_reasoning_blocks_go_back_with_the_assistant_message(monkeypatch):
    blocks = [{"type": "reasoning.encrypted", "data": "enc-5d11", "id": "rs_1", "index": 0}]
    message = {
        "content": "Looking it up.",
        "reasoning": "The compound name is the handle to search by.",
        "reasoning_details": blocks,
        "tool_calls": [chat_call("call_1", "search_evidence", SEARCH_ARGS)],
    }
    reply = chat_completion(message, model="qwen/qwen4-max")
    client = use(
        monkeypatch, "openrouter", FakeChat(reply, chat_completion({"content": "ok"}, finish="stop"))
    )

    history = [user_message(QWEN, QUESTION)]
    first = complete(QWEN, history, role="solver", system=GUIDE, tools=TOOLS)
    assert first.text == "Looking it up." and len(first.tool_calls) == 1
    assert first.assistant_turn == [
        {
            "role": "assistant",
            "content": "Looking it up.",
            "tool_calls": [chat_call("call_1", "search_evidence", SEARCH_ARGS)],
            "reasoning_details": blocks,  # and not the `reasoning` text, which is a display copy
        }
    ]
    history += assistant_history(QWEN, first) + tool_results(QWEN, [(first.tool_calls[0], FOUND)])
    complete(QWEN, history, role="solver", system=GUIDE, tools=TOOLS)

    one, two = client.calls
    assert one == OPENROUTER_PLAIN | {"tools": CHAT_TOOLS}
    assert two == one | {"messages": [{"role": "system", "content": GUIDE}, *history]}
    chat_history_conforms(two["messages"], provider_fields=("reasoning_details",))


def test_gemini_extra_content_on_the_message_goes_back_with_it(monkeypatch):
    # Beside the signature on a call, Gemini can put one on the message itself.
    on_message = {"google": {"thought_signature": "sig-4c1d"}}
    message = {
        "content": None,
        "tool_calls": [chat_call("call_1", "search_evidence", SEARCH_ARGS)],
        "extra_content": on_message,
    }
    answer = chat_completion({"content": "ok"}, finish="stop")
    client = use(monkeypatch, "google", FakeChat(chat_completion(message), answer))

    history = [user_message(GEMINI, QUESTION)]
    first = complete(GEMINI, history, role="solver", tools=TOOLS)
    assert first.assistant_turn == [{"role": "assistant", **message}]
    history += assistant_history(GEMINI, first) + tool_results(GEMINI, [(first.tool_calls[0], FOUND)])
    complete(GEMINI, history, role="solver", tools=TOOLS)
    assert client.calls[1]["messages"][1]["extra_content"] == on_message
    chat_history_conforms(client.calls[1]["messages"], provider_fields=("extra_content",))


@pytest.mark.parametrize("spec", [GEMINI, QWEN])
def test_chat_tool_choice_none_keeps_the_tools_in_the_request(monkeypatch, spec):
    reply = chat_completion({"content": "final"}, finish="stop", model=spec.model)
    client = use(monkeypatch, spec.provider, FakeChat(reply))
    out = complete(spec, QUESTION, role="solver", tools=TOOLS, tool_choice="none")
    (kwargs,) = client.calls
    assert kwargs["tools"] == CHAT_TOOLS and kwargs["tool_choice"] == "none"
    assert out.text == "final" and out.tool_calls == []


def test_chat_malformed_arguments_are_reported_not_raised(monkeypatch):
    calls = [
        chat_call("call_1", "search_evidence", '{"query": "ZX-17 AL'),  # not JSON
        chat_call("call_2", "search_evidence", '"ZX-17"'),  # JSON, not an object
        chat_call("call_3", "record_hypothesis", ""),  # how some hosts write "no arguments"
    ]
    use(monkeypatch, "openrouter", FakeChat(chat_completion({"content": None, "tool_calls": calls})))
    out = complete(QWEN, QUESTION, role="solver", tools=TOOLS)

    broken, scalar, bare = out.tool_calls
    assert broken.arguments == {} and 'not a JSON object: {"query": "ZX-17 AL' in broken.arguments_error
    assert scalar.arguments == {} and scalar.arguments_error == 'the arguments are not a JSON object: "ZX-17"'
    assert bare.arguments == {} and bare.arguments_error is None
    # What goes back is something every host can parse, and each call can be answered.
    (turn,) = out.assistant_turn
    assert [call["function"]["arguments"] for call in turn["tool_calls"]] == ["{}", "{}", "{}"]
    history = [user_message(QWEN, QUESTION), turn]
    history += tool_results(QWEN, [(call, call.arguments_error or FOUND) for call in out.tool_calls])
    chat_history_conforms(history)


def test_chat_a_call_without_an_id_is_given_one_used_on_both_sides(monkeypatch):
    reply = chat_completion({"content": None, "tool_calls": [chat_call("", "search_evidence", SEARCH_ARGS)]})
    use(monkeypatch, "google", FakeChat(reply))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)
    (call,) = out.tool_calls
    assert call.id.startswith("call_") and len(call.id) > len("call_")
    assert out.assistant_turn[0]["tool_calls"][0]["id"] == call.id
    assert tool_results(GEMINI, [(call, FOUND)])[0]["tool_call_id"] == call.id


def test_chat_a_call_the_cap_cut_into_is_reported_not_run(monkeypatch):
    calls = [
        chat_call("call_1", "search_evidence", SEARCH_ARGS),
        chat_call("call_2", "reveal_outcome", '{"records": ["R7"]}'),
    ]
    reply = chat_completion({"content": None, "tool_calls": calls}, finish="length")
    use(monkeypatch, "google", FakeChat(reply))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)
    whole, cut = out.tool_calls
    assert whole.arguments_error is None and whole.arguments == {"query": "ZX-17 ALPHA-1", "limit": 3}
    assert cut.arguments == {} and "cut off (length)" in cut.arguments_error
    assert was_cut_off(out) and out.stop_reason == "length"


def test_chat_a_refusal_reports_no_calls(monkeypatch):
    reply = chat_completion({"content": None, "tool_calls": GEMINI_CALLS}, finish="content_filter")
    use(monkeypatch, "google", FakeChat(reply))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)
    assert out.refusal and out.refusal_category == "content_filter" and out.tool_calls == []


def test_chat_an_empty_reply_with_no_calls_is_still_a_failed_call(monkeypatch):
    use(monkeypatch, "openrouter", FakeChat(chat_completion({"content": None}, finish="stop")))
    with pytest.raises(LLMError, match="empty reply with finish_reason 'stop'"):
        complete(QWEN, QUESTION, role="solver", tools=TOOLS)
    use(
        monkeypatch,
        "openrouter",
        FakeChat(chat_completion({"content": None, "tool_calls": []}, finish="stop")),
    )
    with pytest.raises(LLMError, match="empty reply with finish_reason 'stop'"):
        complete(QWEN, QUESTION, role="solver", tools=TOOLS)


@pytest.mark.parametrize(("spec", "plain"), [(GEMINI, GOOGLE_PLAIN), (QWEN, OPENROUTER_PLAIN)])
@pytest.mark.parametrize(
    "without", [{}, {"tools": None}, {"tools": []}, {"tools": [], "tool_choice": "none"}]
)
def test_chat_without_tools_the_request_is_what_it_was(monkeypatch, spec, plain, without):
    reply = chat_completion({"content": "hello"}, finish="stop", model=spec.model)
    client = use(monkeypatch, spec.provider, FakeChat(reply))
    out = complete(spec, QUESTION, role="solver", system=GUIDE, **without)
    assert client.calls == [plain]
    assert out.text == "hello" and out.tool_calls == [] and out.stop_reason == "stop"


# ── the pieces a loop uses ────────────────────────────────────────────────────────────────────────

CALLS = [
    (ToolCall(id="a", name="search_evidence", arguments={}), FOUND),
    (ToolCall(id="b", name="x", arguments={}), NOTHING),
]


def test_tool_results_in_each_providers_shape():
    assert tool_results(SONNET, CALLS, failed=["b"]) == [
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": FOUND},
                {"type": "tool_result", "tool_use_id": "b", "content": NOTHING, "is_error": True},
            ],
        }
    ]
    assert tool_results(GPT, CALLS, failed=["b"]) == [
        {"type": "function_call_output", "call_id": "a", "output": FOUND},
        {"type": "function_call_output", "call_id": "b", "output": NOTHING},
    ]
    for spec in (GEMINI, QWEN):
        assert tool_results(spec, CALLS, failed=["b"]) == [
            {"role": "tool", "tool_call_id": "a", "content": FOUND},
            {"role": "tool", "tool_call_id": "b", "content": NOTHING},
        ]
    for spec in (SONNET, GPT, GEMINI, QWEN):
        assert tool_results(spec, []) == []  # an empty user turn would be refused


def test_user_message_is_valid_in_every_format():
    message = user_message(SONNET, QUESTION)
    assert message == user_message(GPT, QUESTION) == user_message(QWEN, QUESTION)
    assert message == {"role": "user", "content": QUESTION}
    TypeAdapter(MessageParam).validate_python(message)
    conforms(message, EasyInputMessageParam)
    conforms(message, ChatCompletionUserMessageParam)


def completion(**fields) -> Completion:
    base = dict(
        text="Marker M3 goes down.",
        parsed=None,
        refusal=False,
        refusal_category=None,
        model="m",
        fallback_used=False,
        stop_reason="stop",
        input_tokens=1,
        output_tokens=1,
        cost_usd=None,
        latency_s=0.0,
    )
    return Completion(**base | fields)


def test_assistant_history_of_a_completion_that_carries_no_turn():
    # A Completion made by hand (a scripted fake) has only its text.
    for spec in (SONNET, GPT, GEMINI):
        assert assistant_history(spec, completion()) == [
            {"role": "assistant", "content": "Marker M3 goes down."}
        ]
        assert assistant_history(spec, completion(text="")) == []
    held = completion(assistant_turn=[{"role": "assistant", "content": "x"}])
    assert assistant_history(SONNET, held) == held.assistant_turn
    assert assistant_history(SONNET, held) is not held.assistant_turn  # the caller may extend its copy


def test_the_records_written_from_a_completion_do_not_change(monkeypatch):
    reply = anthropic_message(ANTHROPIC_CALLS, cached=(40000, 3000))
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert out.tool_calls and out.assistant_turn
    assert out.cache_read_input_tokens == 40000 and out.cache_creation_input_tokens == 3000
    # The three places that dump a Completion (evaluate.solve, harbor_agent.record_completion and
    # trajectory_of) get the keys they got before tool calling.
    before = {
        "text",
        "parsed",
        "refusal",
        "refusal_category",
        "model",
        "served_by",
        "fallback_used",
        "stop_reason",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "latency_s",
    }
    assert set(out.model_dump()) == before
    assert set(out.model_dump(exclude={"text", "parsed"})) == before - {"text", "parsed"}
    assert "tool_calls" not in out.model_dump_json() and "sig-7f3a" not in out.model_dump_json()
    assert "cache" not in out.model_dump_json()


def test_was_cut_off_knows_every_providers_word():
    for reason in ("max_tokens", "model_context_window_exceeded", "max_output_tokens", "length"):
        assert was_cut_off(completion(stop_reason=reason))
    for reason in ("end_turn", "tool_use", "completed", "stop", "tool_calls", "refusal", "pause_turn", None):
        assert not was_cut_off(completion(stop_reason=reason))


def test_an_unknown_tool_choice_is_refused_before_any_call(monkeypatch):
    client = use(monkeypatch, "anthropic", FakeAnthropic())
    with pytest.raises(ValueError, match="tool_choice must be 'auto' or 'none'"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS, tool_choice="required")
    assert not client.messages.calls


def test_tool_spec_is_frozen_and_a_look_alike_is_accepted(monkeypatch):
    with pytest.raises(ValidationError):
        SEARCH.name = "other"
    with pytest.raises(ValidationError):
        ToolSpec(name="x", description="y", parameters={}, strict=True)

    @dataclasses.dataclass(frozen=True)
    class LocalSpec:  # what a module written before ToolSpec existed defines for itself
        name: str
        description: str
        parameters: dict

    twins = [LocalSpec(tool.name, tool.description, tool.parameters) for tool in TOOLS]
    client = use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS)))
    complete(SONNET, QUESTION, role="solver", tools=twins)
    assert client.messages.calls[0]["tools"] == ANTHROPIC_TOOLS


def test_a_tool_call_turn_is_recorded_in_the_ledger_like_any_call(monkeypatch, tmp_path):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS)))
    ledger = Ledger(tmp_path / "calls.jsonl")
    complete(SONNET, QUESTION, role="solver", tools=TOOLS, ledger=ledger, tag="turn-1")
    raw = (tmp_path / "calls.jsonl").read_text()
    record = CallRecord.model_validate_json(raw)
    assert (record.stop_reason, record.tag, record.error) == ("tool_use", "turn-1", None)
    assert record.cost_usd == pytest.approx(0.007) and "ZX-17" not in raw  # metadata only, as before


# ── wire: the real SDK clients over a fake transport ──────────────────────────────────────────────


class Wire:
    """An HTTP transport that answers from a queue and keeps the JSON body of every request."""

    def __init__(self, *replies: httpx2.Response):
        self.replies, self.bodies, self.paths = list(replies), [], []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        self.paths.append(request.url.path)
        return self.replies.pop(0)

    def http(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self))


def sse(*events: dict) -> httpx2.Response:
    text = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=text.encode())


def anthropic_events(
    *blocks: tuple[dict, list[dict]], stop_reason: str, cached: tuple[int, int] | None = None
) -> list[dict]:
    """The events of a streamed Messages reply: each block is its `content_block_start` form and the deltas
    after it. `cached` is (read, written), reported at the start and again at the end as the API does."""
    usage = {"input_tokens": 50, "output_tokens": 1}
    if cached is not None:
        usage |= {"cache_read_input_tokens": cached[0], "cache_creation_input_tokens": cached[1]}
    start = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    events: list[dict] = [{"type": "message_start", "message": start}]
    for index, (block, deltas) in enumerate(blocks):
        events.append({"type": "content_block_start", "index": index, "content_block": block})
        events += [{"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": index})
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    events.append({"type": "message_delta", "delta": delta, "usage": usage | {"output_tokens": 30}})
    events.append({"type": "message_stop"})
    return events


def anthropic_stream(*blocks: tuple[dict, list[dict]], stop_reason: str, **more) -> httpx2.Response:
    return sse(*anthropic_events(*blocks, stop_reason=stop_reason, **more))


def test_wire_anthropic_two_turns_through_the_real_sdk(monkeypatch):
    first = anthropic_stream(
        (
            {"type": "thinking", "thinking": "", "signature": ""},
            [{"type": "signature_delta", "signature": "sig-7f3a"}],
        ),
        (
            {"type": "tool_use", "id": "toolu_1", "name": "search_evidence", "input": {}},
            [
                {"type": "input_json_delta", "partial_json": '{"query": "ZX-17 AL'},
                {"type": "input_json_delta", "partial_json": 'PHA-1", "limit": 3}'},
            ],
        ),
        stop_reason="tool_use",
    )
    second = anthropic_stream(
        ({"type": "text", "text": ""}, [{"type": "text_delta", "text": "Marker M3 goes down."}]),
        stop_reason="end_turn",
    )
    wire = Wire(first, second)
    client = anthropic.Anthropic(
        api_key="test-placeholder",
        base_url="https://anthropic.invalid",
        max_retries=0,
        http_client=wire.http(),
    )
    use(monkeypatch, "anthropic", client)

    history = [user_message(SONNET, QUESTION)]
    reply = complete(SONNET, history, role="solver", system=GUIDE, tools=TOOLS)
    (call,) = reply.tool_calls
    assert call == ToolCall(
        id="toolu_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}
    )
    assert reply.stop_reason == "tool_use" and (reply.input_tokens, reply.output_tokens) == (50, 30)
    history += assistant_history(SONNET, reply) + tool_results(SONNET, [(call, FOUND)])
    history.append(user_message(SONNET, NOTE))
    final = complete(SONNET, history, role="solver", system=GUIDE, tools=TOOLS, tool_choice="none")
    assert final.text == "Marker M3 goes down." and final.tool_calls == []

    one, two = wire.bodies
    assert wire.paths == ["/v1/messages", "/v1/messages"]
    assert one == ANTHROPIC_LOOP | {"stream": True}
    # The tool-free turn asks for no cache (test_anthropic_asks_for_the_prompt_cache_on_a_turn_that_may_call).
    assert two == {key: value for key, value in one.items() if key != "cache_control"} | {
        "tool_choice": {"type": "none"},
        "messages": [
            {"role": "user", "content": QUESTION},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "sig-7f3a"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "search_evidence",
                        "input": {"query": "ZX-17 ALPHA-1", "limit": 3},
                    },
                ],
            },
            {  # the results and the note after them, as one user turn
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": FOUND},
                    {"type": "text", "text": NOTE},
                ],
            },
        ],
    }
    anthropic_history_conforms(two["messages"])


def test_wire_openai_two_turns_through_the_real_sdk(monkeypatch):
    def body(output):
        return httpx2.Response(200, json=openai_response(output).model_dump(mode="json", exclude_unset=True))

    calls = [REASONING, function_call("call_1", "search_evidence", SEARCH_ARGS)]
    wire = Wire(body(calls), body([output_message("Marker M3 goes down.")]))
    client = openai.OpenAI(
        api_key="test-placeholder",
        base_url="https://openai.invalid/v1",
        max_retries=0,
        http_client=wire.http(),
    )
    use(monkeypatch, "openai", client)

    history = [user_message(GPT, QUESTION)]
    reply = complete(GPT, history, role="solver", system=GUIDE, tools=TOOLS)
    (call,) = reply.tool_calls
    assert call == ToolCall(
        id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}
    )
    history += assistant_history(GPT, reply) + tool_results(GPT, [(call, FOUND)])
    history.append(user_message(GPT, NOTE))
    final = complete(GPT, history, role="solver", system=GUIDE, tools=TOOLS, tool_choice="none")
    assert final.text == "Marker M3 goes down." and final.tool_calls == []

    one, two = wire.bodies
    assert wire.paths == ["/v1/responses", "/v1/responses"]
    assert one == OPENAI_PLAIN | {"input": [{"role": "user", "content": QUESTION}], "tools": OPENAI_TOOLS}
    assert two == one | {
        "tool_choice": "none",
        "input": [
            {"role": "user", "content": QUESTION},
            *calls,
            {"type": "function_call_output", "call_id": "call_1", "output": FOUND},
            {"role": "user", "content": NOTE},
        ],
    }
    responses_history_conforms(two["input"])


@pytest.mark.parametrize(
    ("spec", "plain", "on_message", "on_call"),
    [
        (GEMINI, GOOGLE_PLAIN, {}, {"extra_content": SIGNATURE}),
        (QWEN, OPENROUTER_PLAIN, {"reasoning_details": [{"type": "reasoning.text", "text": "t"}]}, {}),
    ],
)
def test_wire_chat_two_turns_through_the_real_sdk(monkeypatch, spec, plain, on_message, on_call):
    def body(message, finish):
        reply = chat_completion(message, finish=finish, model=spec.model)
        return httpx2.Response(200, json=reply.model_dump(mode="json", exclude_unset=True))

    calls = [chat_call("call_1", "search_evidence", SEARCH_ARGS, **on_call)]
    wire = Wire(
        body({"content": None, "tool_calls": calls, **on_message}, "tool_calls"),
        body({"content": "Marker M3 goes down."}, "stop"),
    )
    client = openai.OpenAI(
        api_key="test-placeholder", base_url="https://chat.invalid/v1", max_retries=0, http_client=wire.http()
    )
    use(monkeypatch, spec.provider, client)

    history = [user_message(spec, QUESTION)]
    reply = complete(spec, history, role="solver", system=GUIDE, tools=TOOLS)
    (call,) = reply.tool_calls
    assert call == ToolCall(
        id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}
    )
    history += assistant_history(spec, reply) + tool_results(spec, [(call, FOUND)])
    history.append(user_message(spec, NOTE))
    final = complete(spec, history, role="solver", system=GUIDE, tools=TOOLS, tool_choice="none")
    assert final.text == "Marker M3 goes down." and final.tool_calls == []

    # The SDK lifts `extra_body` into the body itself, which is where OpenRouter reads its own fields.
    sent = {key: value for key, value in plain.items() if key != "extra_body"} | plain.get("extra_body", {})
    one, two = wire.bodies
    assert wire.paths == ["/v1/chat/completions", "/v1/chat/completions"]
    assert one == sent | {"tools": CHAT_TOOLS}
    assert two == one | {
        "tool_choice": "none",
        "messages": [
            {"role": "system", "content": GUIDE},
            {"role": "user", "content": QUESTION},
            # What the provider added, on the message or on the call, is back where it was.
            {"role": "assistant", "content": None, "tool_calls": calls, **on_message},
            {"role": "tool", "tool_call_id": "call_1", "content": FOUND},
            {"role": "user", "content": NOTE},
        ],
    }
    chat_history_conforms(two["messages"], provider_fields=("extra_content", "reasoning_details"))


def test_wire_chat_calls_that_are_not_whole_function_calls(monkeypatch):
    # What a host can send: a call with no `type`, a call with no name, and a call of a kind this client
    # never offered. The SDK builds its reply objects without checking them, so all three arrive.
    reply = chat_completion({"content": None, "tool_calls": []}, model=QWEN.model)
    body = reply.model_dump(mode="json", exclude_unset=True)
    body["choices"][0]["message"]["tool_calls"] = [
        {"id": "call_1", "function": {"name": "search_evidence", "arguments": SEARCH_ARGS}},
        {"id": "call_2", "type": "function", "function": {"name": None, "arguments": "{}"}},
        {"id": "call_3", "type": "custom", "custom": {"name": "search_evidence", "input": "ZX-17"}},
    ]
    client = openai.OpenAI(
        api_key="test-placeholder",
        base_url="https://chat.invalid/v1",
        max_retries=0,
        http_client=Wire(httpx2.Response(200, json=body)).http(),
    )
    use(monkeypatch, "openrouter", client)
    out = complete(QWEN, QUESTION, role="solver", tools=TOOLS)

    typeless, nameless = out.tool_calls  # the third is not a function call: no tool of ours
    assert typeless == ToolCall(
        id="call_1", name="search_evidence", arguments={"query": "ZX-17 ALPHA-1", "limit": 3}
    )
    assert nameless == ToolCall(id="call_2", name="", arguments={})  # for the caller to answer as unknown
    echoed = out.assistant_turn[0]["tool_calls"]
    assert [(call["id"], call["type"]) for call in echoed] == [("call_1", "function"), ("call_2", "function")]


# ── anthropic: the prompt cache ───────────────────────────────────────────────────────────────────


def test_anthropic_asks_for_the_prompt_cache_on_a_turn_that_may_call(monkeypatch):
    replies = [anthropic_message(ANTHROPIC_CALLS), anthropic_message([{"type": "text", "text": "final"}])]
    client = use(monkeypatch, "anthropic", FakeAnthropic(*replies))
    complete(SONNET, QUESTION, role="solver", system=GUIDE, tools=TOOLS)
    complete(SONNET, QUESTION, role="solver", system=GUIDE, tools=TOOLS, tool_choice="none")

    acting, final = client.messages.calls
    # The field sits on the request, not on a block: the API moves the breakpoint as the history grows.
    assert acting["cache_control"] == {"type": "ephemeral"}
    conforms(acting["cache_control"], CacheControlEphemeralParam)
    assert "cache_control" not in json.dumps([acting["system"], acting["tools"], acting["messages"]])
    # The tool-free turn cannot read what the turns before it cached (its `tool_choice` differs) and
    # nothing reads what it would write, so it asks for nothing. A request without tools never does:
    # the `without_tools_the_request_is_what_it_was` tests compare the whole request.
    assert "cache_control" not in final and final == {
        key: value for key, value in acting.items() if key != "cache_control"
    } | {"tool_choice": {"type": "none"}}


def test_anthropic_cached_tokens_count_as_input_and_are_priced_apart(monkeypatch, tmp_path):
    # 43012 prompt tokens: 40000 read from the cache, 3000 written to it, 12 neither.
    reply = anthropic_message(ANTHROPIC_CALLS, usage=(12, 500), cached=(40000, 3000))
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    ledger = Ledger(tmp_path / "calls.jsonl")
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS, ledger=ledger)

    assert (out.input_tokens, out.output_tokens) == (43012, 500)
    assert (out.cache_read_input_tokens, out.cache_creation_input_tokens) == (40000, 3000)
    # No cache rates in the price: a read is a tenth of the input price, a write a quarter more.
    expected = (12 * 2.0 + 40000 * 0.2 + 3000 * 2.5 + 500 * 10.0) / 1e6
    assert out.cost_usd == pytest.approx(expected)
    record = CallRecord.model_validate_json((tmp_path / "calls.jsonl").read_text())
    assert record.input_tokens == 43012 and record.cost_usd == pytest.approx(expected)

    priced = SONNET.model_copy(
        update={"price_per_mtok": Price(input=2.0, output=10.0, cache_read=0.1, cache_write=4.0)}
    )
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(priced, QUESTION, role="solver", tools=TOOLS)
    assert out.cost_usd == pytest.approx((12 * 2.0 + 40000 * 0.1 + 3000 * 4.0 + 500 * 10.0) / 1e6)


def test_anthropic_cache_counts_are_summed_over_the_resumes_of_a_paused_turn(monkeypatch):
    paused = anthropic_message(
        [{"type": "text", "text": "a"}], stop_reason="pause_turn", usage=(10, 100), cached=(1000, 200)
    )
    silent = anthropic_message([{"type": "text", "text": "b"}], stop_reason="pause_turn", usage=(5, 10))
    done = anthropic_message(
        [{"type": "text", "text": "c"}], stop_reason="end_turn", usage=(20, 50), cached=(1200, 0)
    )
    use(monkeypatch, "anthropic", FakeAnthropic(paused, silent, done))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert (out.cache_read_input_tokens, out.cache_creation_input_tokens) == (2200, 200)
    assert (out.input_tokens, out.output_tokens) == (35 + 2200 + 200, 160)
    assert out.cost_usd == pytest.approx((35 * 2.0 + 2200 * 0.2 + 200 * 2.5 + 160 * 10.0) / 1e6)


def test_a_reply_that_reports_no_cache_counts_has_none(monkeypatch):
    use(monkeypatch, "anthropic", FakeAnthropic(anthropic_message(ANTHROPIC_CALLS)))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert out.cache_read_input_tokens is None and out.cache_creation_input_tokens is None
    assert out.input_tokens == 1000 and out.cost_usd == pytest.approx(0.007)

    use(monkeypatch, "openai", FakeOpenAI(openai_response(OPENAI_CALLS)))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    assert out.cache_read_input_tokens is None and out.cache_creation_input_tokens is None
    use(monkeypatch, "google", FakeChat(chat_completion({"content": None, "tool_calls": GEMINI_CALLS})))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)
    assert out.cache_read_input_tokens is None and out.cache_creation_input_tokens is None


TEXT_REPLY = ({"type": "text", "text": ""}, [{"type": "text_delta", "text": "Marker M3 goes down."}])


def test_wire_anthropic_cache_counts_come_through_the_real_stream(monkeypatch):
    wire = Wire(anthropic_stream(TEXT_REPLY, stop_reason="end_turn", cached=(40000, 3000)))
    client = anthropic.Anthropic(
        api_key="test-placeholder",
        base_url="https://anthropic.invalid",
        max_retries=0,
        http_client=wire.http(),
    )
    use(monkeypatch, "anthropic", client)
    out = complete(SONNET, QUESTION, role="solver", system=GUIDE, tools=TOOLS)

    assert wire.bodies == [ANTHROPIC_LOOP | {"stream": True}]  # the SDK sends the field as it is
    assert (out.input_tokens, out.output_tokens) == (50 + 40000 + 3000, 30)
    assert (out.cache_read_input_tokens, out.cache_creation_input_tokens) == (40000, 3000)


# ── a clock the tests move, and real SDK clients built the way `get_client` builds them ───────────


class Clock:
    """Stands in for the `time` module inside llm.py. A sleep moves it and is kept; a fake reply moves it
    by what that reply is said to take. Nothing waits: the SDKs' own sleeps (their retries, which no test
    here expects to happen) land on it too and show up in `slept`."""

    def __init__(self):
        self.start = self.now = 5000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    @property
    def elapsed(self) -> float:
        return self.now - self.start


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(llm, "time", clock)
    monkeypatch.setattr(time, "sleep", clock.sleep)
    return clock


class Server:
    """A transport that answers each request with the next handler (the last one answers all later
    requests) and keeps each request's body and how long it was allowed to wait."""

    def __init__(self, *handlers):
        self.handlers, self.waits, self.bodies = list(handlers), [], []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.waits.append(request.extensions["timeout"])
        self.bodies.append(json.loads(request.content))
        handler = self.handlers.pop(0) if len(self.handlers) > 1 else self.handlers[0]
        return handler(request)


def real_client(monkeypatch, spec: RoleSpec, server: Server):
    """`spec`'s SDK client with `get_client`'s retries and timeout, over `server` in place of the network."""
    kind = anthropic.Anthropic if spec.provider == "anthropic" else openai.OpenAI
    client = kind(
        api_key="test-placeholder",
        base_url=f"https://{spec.provider}.invalid/v1",
        max_retries=llm.MAX_RETRIES,
        timeout=llm.TIMEOUT_S,
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )
    return use(monkeypatch, spec.provider, client)


class Body(httpx2.SyncByteStream):
    """A streamed body that arrives event by event, each taking `seconds` of the clock, and can break
    (`then`) after the last one."""

    def __init__(self, clock: Clock, events: list[dict], *, seconds: float = 0.0, then=None):
        self.clock, self.events, self.seconds, self.then = clock, events, seconds, then
        self.closed = False

    def __iter__(self):
        for event in self.events:
            self.clock.now += self.seconds
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        if self.then is not None:
            raise self.then

    def close(self) -> None:
        self.closed = True


def streamed(body: Body) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)


def answers(spec: RoleSpec):
    """A handler that sends `spec`'s provider's whole reply, the text 'Marker M3 goes down.'."""
    if spec.provider == "anthropic":
        return lambda request: anthropic_stream(TEXT_REPLY, stop_reason="end_turn")
    if spec.provider == "openai":
        reply = openai_response([output_message("Marker M3 goes down.")])
    else:
        reply = chat_completion({"content": "Marker M3 goes down."}, finish="stop", model=spec.model)
    return lambda request: httpx2.Response(200, json=reply.model_dump(mode="json", exclude_unset=True))


def status(code: int, **headers: str):
    """A handler that answers with an error status in a shape both SDKs read."""
    body = {"type": "error", "error": {"type": "api_error", "message": "not now"}}
    return lambda request: httpx2.Response(code, headers=headers, json=body)


EVERY_ROUTE = [SONNET, GPT, GEMINI, QWEN]
ANTHROPIC_START = anthropic_events(TEXT_REPLY, stop_reason="end_turn")[:3]  # up to the first text delta
OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}


# ── a streamed reply that breaks on its way ───────────────────────────────────────────────────────


def test_wire_anthropic_a_body_that_ends_early_is_not_a_reply(monkeypatch, clock):
    # The body stops, cleanly, inside a tool input. Read leniently that half is a whole object, and the
    # message has no stop reason: it must not come back as a call to run.
    half_a_call = anthropic_events(
        (
            {"type": "tool_use", "id": "toolu_1", "name": "reveal_outcome", "input": {}},
            [{"type": "input_json_delta", "partial_json": '{"records": ["R1", "R2"'}],
        ),
        stop_reason="tool_use",
    )[:3]
    server = Server(lambda request: sse(*half_a_call))
    real_client(monkeypatch, SONNET, server)
    with pytest.raises(LLMError, match="IncompleteStream: the stream ended before the message was complete"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert len(server.waits) == 1 + llm.STREAM_RETRIES  # asked for again, like any reply that broke

    # Half a text is not an answer either, with or without tools; without them nothing is sent twice.
    server = Server(lambda request: sse(*ANTHROPIC_START))
    real_client(monkeypatch, SONNET, server)
    with pytest.raises(LLMError, match="IncompleteStream"):
        complete(SONNET, QUESTION, role="solver")
    assert len(server.waits) == 1


@pytest.mark.parametrize("beta", [False, True])
def test_anthropic_a_message_with_no_stop_reason_is_a_failed_call(monkeypatch, clock, beta):
    unfinished = anthropic_message([{"type": "text", "text": "Marker M3 goes"}], stop_reason=None, beta=beta)
    whole = anthropic_message([{"type": "text", "text": "Marker M3 goes down."}], beta=beta)
    client = use(monkeypatch, "anthropic", FakeAnthropic(unfinished, whole))
    out = complete(SONNET, QUESTION, role="generator", tools=TOOLS, allow_fallback=beta)
    assert out.text == "Marker M3 goes down."
    assert len((client.beta.messages if beta else client.messages).calls) == 2


def test_wire_anthropic_an_error_event_midway_is_asked_for_again(monkeypatch, clock, tmp_path):
    # The SDK retries a 529 that arrives instead of a reply. One that arrives inside the reply is ours.
    server = Server(lambda request: sse(*ANTHROPIC_START, OVERLOADED), answers(SONNET))
    real_client(monkeypatch, SONNET, server)
    ledger = Ledger(tmp_path / "calls.jsonl")
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS, ledger=ledger)

    assert out.text == "Marker M3 goes down." and len(server.waits) == 2
    (pause,) = clock.slept
    assert 0 < pause <= llm.RETRY_PAUSE_S[0]
    (record,) = (tmp_path / "calls.jsonl").read_text().splitlines()  # one call, however many requests
    assert CallRecord.model_validate_json(record).error is None


def test_wire_anthropic_a_connection_dropped_midway_is_asked_for_again(monkeypatch, clock):
    dropped = httpx2.RemoteProtocolError("peer closed connection without sending complete message body")
    server = Server(lambda request: streamed(Body(clock, ANTHROPIC_START, then=dropped)), answers(SONNET))
    real_client(monkeypatch, SONNET, server)
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert out.text == "Marker M3 goes down." and len(server.waits) == 2


def test_wire_anthropic_a_broken_reply_is_asked_for_a_few_times_and_only_in_a_tool_loop(monkeypatch, clock):
    server = Server(lambda request: sse(*ANTHROPIC_START, OVERLOADED))
    real_client(monkeypatch, SONNET, server)
    with pytest.raises(LLMError, match="overloaded_error") as failed:
        complete(SONNET, QUESTION, role="solver", tools=TOOLS)
    assert not isinstance(failed.value, LLMTimeout)
    assert len(server.waits) == 1 + llm.STREAM_RETRIES and len(clock.slept) == llm.STREAM_RETRIES

    # A call without tools (every caller that existed before the loop) fails as it always did.
    server = Server(lambda request: sse(*ANTHROPIC_START, OVERLOADED))
    real_client(monkeypatch, SONNET, server)
    with pytest.raises(LLMError, match="overloaded_error"):
        complete(SONNET, QUESTION, role="solver")
    assert len(server.waits) == 1 and len(clock.slept) == llm.STREAM_RETRIES  # no new sleep


def test_wire_anthropic_an_error_event_that_would_come_again_is_not_asked_for_again(monkeypatch, clock):
    invalid = {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long"}}
    for timeout_s in (None, 600):
        server = Server(lambda request: sse(*ANTHROPIC_START, invalid))
        real_client(monkeypatch, SONNET, server)
        with pytest.raises(LLMError, match="prompt is too long"):
            complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=timeout_s)
        assert len(server.waits) == 1 and clock.slept == []


# ── timeout_s ─────────────────────────────────────────────────────────────────────────────────────


def out_of_time(clock: Clock):
    """A handler that waits as long as its request allows and then gives up, as the network would."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        clock.now += request.extensions["timeout"]["read"]
        raise httpx2.ReadTimeout("timed out", request=request)

    return handler


def taking(clock: Clock, seconds: float, handler):
    def slow(request: httpx2.Request) -> httpx2.Response:
        clock.now += seconds
        return handler(request)

    return slow


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_a_call_with_a_timeout_ends_in_that_time(monkeypatch, clock, tmp_path, spec):
    server = Server(out_of_time(clock))
    client = real_client(monkeypatch, spec, server)
    ledger = Ledger(tmp_path / "calls.jsonl")
    with pytest.raises(LLMTimeout, match="no reply within timeout_s=100") as failed:
        complete(spec, QUESTION, role="solver", tools=TOOLS, ledger=ledger, timeout_s=100)

    # One attempt, allowed to wait for what was left and no longer; the SDK's own retries (five
    # attempts of 900 s each on the shared client) are off.
    assert server.waits == [{"connect": 10.0, "read": 100.0, "write": 100.0, "pool": 100.0}]
    assert clock.elapsed == 100.0 and clock.slept == []
    assert isinstance(failed.value, LLMError)  # a caller that knows only LLMError still catches it
    (record,) = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert "no reply within timeout_s=100" in CallRecord.model_validate_json(record).error
    # The shared client is as it was, for the callers that set no timeout.
    assert client.max_retries == llm.MAX_RETRIES and client.timeout == llm.TIMEOUT_S


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_without_a_timeout_the_request_waits_as_it_always_did(monkeypatch, clock, spec):
    server = Server(answers(spec))
    real_client(monkeypatch, spec, server)
    assert complete(spec, QUESTION, role="solver", tools=TOOLS).text == "Marker M3 goes down."
    assert server.waits == [dict.fromkeys(("connect", "read", "write", "pool"), llm.TIMEOUT_S)]


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_a_failed_attempt_is_tried_again_with_the_time_that_is_left(monkeypatch, clock, spec):
    server = Server(taking(clock, 30.0, status(503)), answers(spec))
    client = real_client(monkeypatch, spec, server)
    out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=100)

    assert out.text == "Marker M3 goes down."
    (pause,) = clock.slept
    assert 0 < pause <= llm.RETRY_PAUSE_S[0]
    first, second = server.waits
    assert first["read"] == 100.0 and second["read"] == pytest.approx(100.0 - 30.0 - pause)
    # A second bounded call works too: the per-attempt clients share the pool and do not close it.
    del out
    gc.collect()
    assert complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=50).text == "Marker M3 goes down."
    assert not client.is_closed()


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_a_call_that_keeps_failing_stops_where_the_sdk_would(monkeypatch, clock, spec):
    server = Server(status(503))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMError, match="503") as failed:
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=1000)
    assert not isinstance(failed.value, LLMTimeout)  # the provider failed; the time did not run out
    assert len(server.waits) == 1 + llm.MAX_RETRIES
    assert len(clock.slept) == llm.MAX_RETRIES and max(clock.slept) <= llm.RETRY_PAUSE_S[1]
    assert clock.slept == sorted(clock.slept) and clock.slept[0] <= llm.RETRY_PAUSE_S[0] < clock.slept[-1]


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_a_refused_request_is_not_tried_again_under_a_timeout(monkeypatch, clock, spec):
    server = Server(status(400))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMError, match="400") as failed:
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=1000)
    assert not isinstance(failed.value, LLMTimeout) and len(server.waits) == 1 and clock.slept == []


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_the_wait_a_provider_asks_for_is_kept_if_it_fits_the_time(monkeypatch, clock, spec):
    server = Server(status(429, **{"retry-after": "90"}), answers(spec))
    real_client(monkeypatch, spec, server)
    out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=600)
    assert out.text == "Marker M3 goes down." and clock.slept == [90.0]
    assert server.waits[1]["read"] == 510.0


@pytest.mark.parametrize("spec", EVERY_ROUTE)
@pytest.mark.parametrize("code", [429, 503])
@pytest.mark.parametrize(
    "asked", [{"retry-after": "1800"}, {"retry-after-ms": "1800000", "retry-after": "5"}]
)
def test_wire_a_wait_the_provider_asks_for_that_does_not_fit_is_not_a_timeout(
    monkeypatch, clock, tmp_path, spec, code, asked
):
    # The provider is turning requests away for half an hour. No time of the call was used up, and the
    # same request sent again would hear the same: this is the provider failing, not the clock.
    server = Server(status(code, **asked), answers(spec))
    real_client(monkeypatch, spec, server)
    ledger = Ledger(tmp_path / "calls.jsonl")
    with pytest.raises(RetryAfterTooLong, match="asked for a wait of 1800 s .* with 600 s left") as failed:
        complete(spec, QUESTION, role="solver", tools=TOOLS, ledger=ledger, timeout_s=600)

    assert isinstance(failed.value, LLMError) and not isinstance(failed.value, LLMTimeout)
    assert (failed.value.retry_after_s, failed.value.left_s) == (1800.0, 600.0)
    assert str(code) in str(failed.value)  # what the provider said is kept
    # It ends at once, not at the deadline: one request, no pause, no time gone.
    assert len(server.waits) == 1 and clock.slept == [] and clock.elapsed == 0.0
    (record,) = (tmp_path / "calls.jsonl").read_text().splitlines()
    error = CallRecord.model_validate_json(record).error
    assert "asked for a wait of 1800 s" in error and "no reply within" not in error


def test_retry_after_too_long_is_an_llm_error_and_not_a_timeout():
    assert issubclass(RetryAfterTooLong, LLMError)
    assert not issubclass(RetryAfterTooLong, LLMTimeout) and not issubclass(LLMTimeout, RetryAfterTooLong)
    made = RetryAfterTooLong("openai gpt-6.1-sol call failed")  # a message is enough to make one
    assert str(made) == "openai gpt-6.1-sol call failed" and (made.retry_after_s, made.left_s) == (None, None)


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_this_modules_own_pause_not_fitting_is_still_a_timeout(monkeypatch, clock, spec):
    # Nobody asked for this wait: it is the pause this module takes of its own accord, and the call's
    # time is what stops it.
    server = Server(status(503), answers(spec))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMTimeout, match=r"a retry was due in 0\.\d s with 0\.3 s left") as failed:
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=0.3)
    assert not isinstance(failed.value, RetryAfterTooLong)
    assert len(server.waits) == 1 and clock.slept == []


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_the_servers_own_word_on_retrying_is_followed_as_the_sdk_follows_it(monkeypatch, clock, spec):
    # `x-should-retry` overrides the status either way, and `retry-after-ms` is the finer wait.
    server = Server(status(503, **{"x-should-retry": "false"}), answers(spec))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMError, match="503"):
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=600)
    assert len(server.waits) == 1 and clock.slept == []

    hint = {"x-should-retry": "true", "retry-after-ms": "2500", "retry-after": "40"}
    server = Server(status(400, **hint), answers(spec))
    real_client(monkeypatch, spec, server)
    out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=600)
    assert out.text == "Marker M3 goes down." and clock.slept == [2.5]


def test_wire_anthropic_a_reply_still_arriving_when_the_time_is_up_is_given_up(monkeypatch, clock):
    # Every wait between two events is short, so no read ever times out: only the clock ends this.
    body = Body(clock, anthropic_events(TEXT_REPLY, stop_reason="end_turn"), seconds=40.0)
    server = Server(lambda request: streamed(body))
    real_client(monkeypatch, SONNET, server)
    with pytest.raises(LLMTimeout, match="the reply was still arriving"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=100)
    assert clock.elapsed == 120.0  # seen on the first event after the deadline
    assert body.closed and len(server.waits) == 1  # the connection is let go, and nothing is sent again


def test_wire_anthropic_keep_alive_pings_do_not_hide_the_deadline(monkeypatch, clock):
    # A model that thinks without showing it: the block opens, then nothing but pings for ten minutes.
    # The SDK hands no ping to its caller, and each one restarts the read timeout.
    events = anthropic_events(
        ({"type": "thinking", "thinking": "", "signature": ""}, []), TEXT_REPLY, stop_reason="end_turn"
    )
    thinking = [*events[:2], *[{"type": "ping"}] * 60, *events[2:]]
    body = Body(clock, thinking, seconds=10.0)
    real_client(monkeypatch, SONNET, Server(lambda request: streamed(body)))
    with pytest.raises(LLMTimeout, match="the reply was still arriving"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=120)
    assert clock.elapsed == 120.0 and body.closed

    # With no timeout the same reply is read to its end.
    patient = Body(clock, thinking, seconds=10.0)
    real_client(monkeypatch, SONNET, Server(lambda request: streamed(patient)))
    assert complete(SONNET, QUESTION, role="solver", tools=TOOLS).text == "Marker M3 goes down."


class Ticking(FakeStream):
    """A stream stand-in for the path that reads event by event: three events, `seconds` in all."""

    def __init__(self, reply, clock: Clock, seconds: float):
        super().__init__(reply)
        self.clock, self.seconds = clock, seconds

    def __iter__(self):
        for _ in range(3):
            self.clock.now += self.seconds / 3
            yield None


class TimedAnthropic:
    """An Anthropic client stand-in that keeps the options of every attempt; each reply takes `seconds`."""

    def __init__(self, clock: Clock, seconds: float, *replies):
        self.clock, self.seconds, self.replies = clock, seconds, list(replies)
        self.options, self.calls = [], []
        self.messages = self

    def with_options(self, **options):
        self.options.append(options)
        return self

    def stream(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return Ticking(self.replies.pop(0), self.clock, self.seconds)


def test_anthropic_the_resumes_of_a_paused_turn_share_the_one_timeout(monkeypatch, clock):
    paused = anthropic_message([{"type": "text", "text": "."}], stop_reason="pause_turn")
    client = use(monkeypatch, "anthropic", TimedAnthropic(clock, 51.0, paused, paused, paused, paused))
    with pytest.raises(LLMTimeout, match="the reply was still arriving"):
        complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=120)

    # 51 s a reply: the third is still arriving at 120 s (seen on its next event, at 136 s), and a
    # fourth request is never sent.
    assert len(client.calls) == 3 and clock.elapsed == pytest.approx(136.0)
    assert [options["max_retries"] for options in client.options] == [0, 0, 0]
    waits = [options["timeout"] for options in client.options]
    assert [wait.read for wait in waits] == pytest.approx([120.0, 69.0, 18.0])
    assert [wait.connect for wait in waits] == [10.0, 10.0, 10.0]


def test_anthropic_the_request_sent_again_after_unreadable_input_shares_the_timeout(monkeypatch, clock):
    unreadable = ValueError("Unable to parse tool parameter JSON from model.")
    client = use(
        monkeypatch, "anthropic", TimedAnthropic(clock, 45.0, unreadable, anthropic_message(ANTHROPIC_CALLS))
    )
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=120)
    assert len(out.tool_calls) == 2 and clock.slept == []
    assert [options["timeout"].read for options in client.options] == pytest.approx([120.0, 75.0])

    client = use(monkeypatch, "anthropic", TimedAnthropic(clock, 75.0, unreadable, unreadable))
    with pytest.raises(LLMTimeout):  # the second attempt runs out of time before it can fail again
        complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=120)
    assert len(client.calls) == 2


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_with_no_time_left_nothing_is_sent(monkeypatch, clock, spec):
    server = Server(answers(spec))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMTimeout, match="no time was left"):
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=0)
    assert server.waits == []


@pytest.mark.parametrize("spec", EVERY_ROUTE)
@pytest.mark.parametrize("tools", [None, TOOLS])
def test_wire_a_timeout_adds_nothing_to_the_request(monkeypatch, clock, spec, tools):
    sent = []
    for timeout_s in (None, 300):
        server = Server(answers(spec))
        real_client(monkeypatch, spec, server)
        complete(spec, QUESTION, role="solver", system=GUIDE, tools=tools, timeout_s=timeout_s)
        sent.append(server.bodies)
    assert sent[0] == sent[1] and len(sent[0]) == 1
    if spec is SONNET:
        assert sent[0] == [(ANTHROPIC_LOOP if tools else ANTHROPIC_PLAIN) | {"stream": True}]


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_one_attempt_may_wait_as_long_as_the_call_has_left(monkeypatch, clock, spec):
    # The loop's last call has 1170 s. A provider that sends nothing until its reply is ready must be
    # allowed all of it: the shared client's 900 s is not a second limit under the call's own.
    server = Server(out_of_time(clock))
    real_client(monkeypatch, spec, server)
    with pytest.raises(LLMTimeout, match="no reply within timeout_s=1170"):
        complete(spec, QUESTION, role="solver", tools=TOOLS, tool_choice="none", timeout_s=1170)
    assert server.waits == [{"connect": 10.0, "read": 1170.0, "write": 1170.0, "pool": 1170.0}]
    assert clock.elapsed == 1170.0


@pytest.mark.parametrize("spec", [SONNET, GPT])
def test_wire_a_timeout_without_end_is_still_a_time_a_wait_can_take(monkeypatch, clock, spec):
    # No socket and no lock takes inf for a timeout; the attempt may wait for the whole time left.
    server = Server(answers(spec))
    real_client(monkeypatch, spec, server)
    out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=float("inf"))
    assert out.text == "Marker M3 goes down."
    assert server.waits[0]["read"] == 366 * 86400.0


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_wire_a_call_without_a_timeout_starts_no_thread_and_hooks_nothing(monkeypatch, clock, spec):
    client = real_client(monkeypatch, spec, Server(answers(spec)))
    monkeypatch.setattr(llm, "_in_time", lambda *args: pytest.fail("a thread for a call with no timeout"))
    assert complete(spec, QUESTION, role="solver", tools=TOOLS).text == "Marker M3 goes down."
    assert client._client.event_hooks == {"request": [], "response": []}

    # A call with one puts the hooks on the HTTP client, once however many calls follow ...
    monkeypatch.undo()
    real_client(monkeypatch, spec, Server(answers(spec)))
    use(monkeypatch, spec.provider, client)
    for _ in range(3):
        assert complete(spec, QUESTION, role="solver", timeout_s=50).text == "Marker M3 goes down."
    assert client._client.event_hooks == {"request": [llm._request_leaving], "response": [llm._reply_began]}
    # ... where they do nothing to a request or a reply that is no attempt of such a call.
    request = httpx2.Request("POST", "https://provider.invalid/v1")
    extensions = dict(request.extensions)
    llm._request_leaving(request)
    assert request.extensions == extensions and "trace" not in extensions
    reply = httpx2.Response(200, content=b"{}")
    body = reply.stream
    llm._reply_began(reply)
    assert reply.stream is body
    assert complete(spec, QUESTION, role="solver", tools=TOOLS).text == "Marker M3 goes down."


# ── timeout_s against a socket: what only wall time shows ─────────────────────────────────────────

# The limits of the HTTP library are per step: connecting, each read. A reply that keeps a little
# arriving restarts the read limit with every byte, so no limit of that kind ends it. These tests wait
# for real, a second or two each, against a server on 127.0.0.1.


class Loopback:
    """A server on 127.0.0.1 whose replies are scripted. Each request is answered by the next script (the
    last one answers all later requests); a script gets the connection and says whether it may carry
    another request, or raises OSError when it finds the client gone. `gone` holds, for each reply the
    client walked away from, how many seconds after its request the server saw that."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.requests = self.connections = 0
        self.gone: list[float] = []
        self.live: list[socket.socket] = []
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self) -> None:
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            self.connections += 1
            self.live.append(connection)
            threading.Thread(target=self.serve, args=(connection,), daemon=True).start()

    def serve(self, connection: socket.socket) -> None:
        with contextlib.suppress(OSError), connection:
            while self.read_request(connection):
                self.requests += 1
                script = self.scripts.pop(0) if len(self.scripts) > 1 else self.scripts[0]
                asked = time.monotonic()
                try:
                    if not script(connection):
                        return
                except OSError:
                    self.gone.append(time.monotonic() - asked)
                    return

    @staticmethod
    def read_request(connection: socket.socket) -> bool:
        data = b""
        while b"\r\n\r\n" not in data:
            piece = connection.recv(65536)
            if not piece:
                return False
            data += piece
        head, _, body = data.partition(b"\r\n\r\n")
        length = int(re.search(rb"content-length: (\d+)", head.lower()).group(1))
        while len(body) < length:
            body += connection.recv(65536)
        return True

    def close(self) -> None:
        self.listener.close()
        for connection in self.live:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)


@pytest.fixture
def loopback():
    servers: list[Loopback] = []

    def serve(*scripts) -> Loopback:
        servers.append(Loopback(*scripts))
        return servers[-1]

    yield serve
    for server in servers:
        server.close()


def socket_client(monkeypatch, spec: RoleSpec, server: Loopback):
    """`spec`'s SDK client as `get_client` builds it, talking to `server` over a real connection."""
    kind = anthropic.Anthropic if spec.provider == "anthropic" else openai.OpenAI
    client = kind(
        api_key="test-placeholder",
        base_url=f"http://127.0.0.1:{server.port}/v1",
        max_retries=llm.MAX_RETRIES,
        timeout=llm.TIMEOUT_S,
        http_client=httpx2.Client(trust_env=False),
    )
    return use(monkeypatch, spec.provider, client)


def pause(seconds: float) -> None:
    """Wait on a server thread. Not `time.sleep`: the `clock` fixture of another test replaces that, and
    a server thread that outlived its own test by a moment would move that test's clock."""
    threading.Event().wait(seconds)


def head(content_type: str) -> bytes:
    return f"HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ntransfer-encoding: chunked\r\n\r\n".encode()


def chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


LAST_CHUNK = b"0\r\n\r\n"


def event_bytes(*events: dict) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def reply_of(spec: RoleSpec) -> tuple[str, bytes]:
    """The content type and body of `spec`'s provider's whole reply, the text 'Marker M3 goes down.'."""
    if spec.provider == "anthropic":
        return "text/event-stream", event_bytes(*anthropic_events(TEXT_REPLY, stop_reason="end_turn"))
    if spec.provider == "openai":
        reply = openai_response([output_message("Marker M3 goes down.")])
    else:
        reply = chat_completion({"content": "Marker M3 goes down."}, finish="stop", model=spec.model)
    return "application/json", json.dumps(reply.model_dump(mode="json", exclude_unset=True)).encode()


def at_once(spec: RoleSpec):
    """The whole reply, on a connection that stays open for the next request."""
    content_type, body = reply_of(spec)

    def script(connection: socket.socket) -> bool:
        connection.sendall(head(content_type) + chunk(body) + LAST_CHUNK)
        return True

    return script


def blanks_then_the_reply(spec: RoleSpec, *, seconds: float):
    """The headers at once, then a blank every 50 ms for `seconds`, then the reply: a host keeping the
    connection alive while the model writes. (Blanks before a JSON body are still that JSON body.)"""
    content_type, body = reply_of(spec)

    def script(connection: socket.socket) -> bool:
        connection.sendall(head(content_type))
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            connection.sendall(chunk(b" "))
            pause(0.05)
        connection.sendall(chunk(body) + LAST_CHUNK)
        return True

    return script


def silence(connection: socket.socket, seconds: float) -> None:
    """Send nothing for `seconds`; OSError as soon as the client is seen to have gone."""
    connection.settimeout(seconds)
    try:
        if connection.recv(1) == b"":
            raise ConnectionResetError("the client went away")
    except TimeoutError:
        pass


def a_stream_that_goes_silent(events: list[dict], *, pings_for: float, silent_for: float):
    """The start of a Messages stream, pings every 50 ms for `pings_for` s, then nothing at all."""

    def script(connection: socket.socket) -> bool:
        connection.sendall(head("text/event-stream") + chunk(event_bytes(*events)))
        until = time.monotonic() + pings_for
        while time.monotonic() < until:
            connection.sendall(chunk(event_bytes({"type": "ping"})))
            pause(0.05)
        silence(connection, silent_for)
        return False

    return script


def headers_that_trickle(spec: RoleSpec, *, seconds: float):
    """The status line at once, then one byte of a header every 50 ms for `seconds`, then the reply."""
    content_type, body = reply_of(spec)

    def script(connection: socket.socket) -> bool:
        connection.sendall(b"HTTP/1.1 200 OK\r\nx-padding: ")
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            connection.sendall(b"a")
            pause(0.05)
        connection.sendall(
            b"\r\n" + head(content_type)[len(b"HTTP/1.1 200 OK\r\n") :] + chunk(body) + LAST_CHUNK
        )
        return True

    return script


def attempt_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "llm-attempt"]


def soon(condition, *, within: float = 2.0) -> bool:
    """Whether `condition()` comes true within `within` seconds."""
    until = time.monotonic() + within
    while not condition() and time.monotonic() < until:
        time.sleep(0.01)
    return bool(condition())


def timed_out_after(spec: RoleSpec, timeout_s: float, match: str) -> float:
    """Make a call that must end in `LLMTimeout`; the seconds it took."""
    began = time.monotonic()
    with pytest.raises(LLMTimeout, match=match):
        complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=timeout_s)
    return time.monotonic() - began


@pytest.mark.parametrize("spec", [GPT, GEMINI, QWEN])
def test_socket_a_reply_that_trickles_is_given_up_when_the_time_is_up(monkeypatch, loopback, spec):
    # Not streamed: the SDK reads the whole body before it returns, and every blank restarts the wait.
    server = loopback(blanks_then_the_reply(spec, seconds=5.0), at_once(spec))
    socket_client(monkeypatch, spec, server)
    took = timed_out_after(spec, 0.5, "no reply within timeout_s=0.5: the reply was still arriving")
    assert 0.5 <= took < 1.5  # not the 5 s the reply takes

    # Nothing is left behind: the connection is closed (the server sees it within a blank or two) and
    # the thread that was reading from it has ended.
    assert soon(lambda: server.gone and not attempt_threads())
    assert server.gone[0] < 1.5
    # The shared client is whole: the next calls go through, the second on the first one's connection.
    for _ in range(2):
        out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=30)
        assert out.text == "Marker M3 goes down."
    assert (server.requests, server.connections) == (3, 2)


def test_socket_anthropic_a_stream_that_goes_silent_is_given_up_when_the_time_is_up(monkeypatch, loopback):
    # Bytes for 1.2 s, then none. A read limit set when the attempt began (1.5 s) would only run out
    # 1.5 s after the last byte, at 2.7 s.
    silent = a_stream_that_goes_silent(ANTHROPIC_START, pings_for=1.2, silent_for=8.0)
    server = loopback(silent, at_once(SONNET))
    socket_client(monkeypatch, SONNET, server)
    took = timed_out_after(SONNET, 1.5, "the reply was still arriving")
    assert 1.5 <= took < 2.2

    assert soon(lambda: server.gone and not attempt_threads())
    assert server.gone[0] < 2.2
    assert complete(SONNET, QUESTION, role="solver", tools=TOOLS, timeout_s=30).text == "Marker M3 goes down."


def test_socket_a_server_that_is_slow_before_any_reply_is_left_when_the_time_is_up(monkeypatch, loopback):
    # The headers themselves trickle: there is no reply yet to watch or to close, and each byte is in
    # time for the read limit. The caller is let go all the same.
    server = loopback(headers_that_trickle(GPT, seconds=5.0), at_once(GPT))
    socket_client(monkeypatch, GPT, server)
    took = timed_out_after(GPT, 0.5, "no reply within timeout_s=0.5: no reply had begun")
    assert 0.5 <= took < 1.5
    assert complete(GPT, QUESTION, role="solver", tools=TOOLS, timeout_s=30).text == "Marker M3 goes down."
    # The attempt that was left ends when its server does (here: when the test closes it).
    server.close()
    assert soon(lambda: not attempt_threads())


class Stuck(FakeOpenAI):
    """A client stand-in whose request does not come back until `release` is set."""

    def __init__(self, *replies):
        super().__init__(*replies)
        self.release = threading.Event()

    def with_options(self, **options):
        return self

    def create(self, **kwargs):
        self.release.wait(10.0)
        return super().create(**kwargs)


def test_a_request_that_does_not_come_back_is_left_when_the_time_is_up(monkeypatch):
    # Whatever the request is stuck in (a name lookup, a slow handshake): the call ends on time.
    client = use(monkeypatch, "openai", Stuck(openai_response([output_message("too late")])))
    try:
        took = timed_out_after(GPT, 0.3, "no reply within timeout_s=0.3: no reply had begun")
        assert 0.3 <= took < 1.3
    finally:
        client.release.set()
    assert soon(lambda: not attempt_threads())


@pytest.mark.parametrize("spec", EVERY_ROUTE)
def test_socket_an_attempt_out_of_time_before_its_request_is_written_sends_nothing(
    monkeypatch, loopback, spec
):
    # The name lookup takes 0.7 s of a call that has 0.3 s. Once the connection is there nobody is
    # waiting for the reply: a request written then would have a provider generate, and bill, a whole
    # reply (the three routes that are not streamed would even wait for all of it).
    server = loopback(at_once(spec))
    socket_client(monkeypatch, spec, server)
    lookup = socket.getaddrinfo

    def slow_lookup(*args, **kwargs):
        pause(0.7)
        return lookup(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", slow_lookup)
        took = timed_out_after(spec, 0.3, "no reply within timeout_s=0.3: no reply had begun")
        assert 0.3 <= took < 0.7
        assert soon(lambda: not attempt_threads())  # it ends when the lookup does, not a reply later
    pause(0.1)
    assert server.requests == 0
    # The shared client is whole: the next call is the first request the server sees.
    assert complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=30).text == "Marker M3 goes down."
    assert server.requests == 1


def test_an_attempt_checks_the_clock_before_a_connection_is_taken_and_before_the_first_byte(monkeypatch):
    def request_of(attempt: llm._Attempt, **extensions) -> httpx2.Request:
        monkeypatch.setattr(llm._THREAD, "attempt", attempt, raising=False)
        request = httpx2.Request("POST", "https://provider.invalid/v1", extensions=extensions)
        llm._request_leaving(request)
        return request

    # Out of time before the request reaches the HTTP library (the first use of an SDK resource can
    # take seconds to import): stopped before a connection is asked for.
    for late in (llm._Attempt(time.monotonic() - 1), llm._Attempt(time.monotonic() + 60)):
        late.given_up = late.deadline > time.monotonic()
        with pytest.raises(llm._TimeIsUp, match="the request had not been sent"):
            request_of(late)

    # In time there: it is asked again when the connection is ready and the request is about to go.
    seen = []
    attempt = llm._Attempt(time.monotonic() + 60)
    trace = request_of(attempt, trace=lambda event, info: seen.append(event)).extensions["trace"]
    trace("connection.connect_tcp.started", {})
    trace("http11.send_request_headers.started", {})
    attempt.given_up = True
    for event in ("http11.send_request_headers.started", "http2.send_request_headers.started"):
        with pytest.raises(llm._TimeIsUp, match="the request had not been sent"):
            trace(event, {})
    # Only there: what the HTTP library reports while it puts the connection away must not raise, and
    # a trace the request came with still hears everything that is not stopped.
    trace("http11.response_closed.started", {})
    assert seen == [
        "connection.connect_tcp.started",
        "http11.send_request_headers.started",
        "http11.response_closed.started",
    ]


def test_socket_a_reply_in_time_comes_back_and_its_connection_is_kept(monkeypatch, loopback):
    for spec in EVERY_ROUTE:
        server = loopback(at_once(spec))
        socket_client(monkeypatch, spec, server)
        for _ in range(3):
            out = complete(spec, QUESTION, role="solver", tools=TOOLS, timeout_s=30)
            assert out.text == "Marker M3 goes down."
        assert (server.requests, server.connections) == (3, 1) and server.gone == []
    assert soon(lambda: not attempt_threads())


def test_an_attempt_that_is_given_up_closes_only_a_connection_that_is_still_its_own():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        ours.settimeout(5.0)  # a read that should see the end must not wait for ever if it does not
        # The reply was read to its end: the connection is back in the pool, perhaps in another call's
        # hands by now. Giving the attempt up must not touch it.
        done = llm._Attempt(time.monotonic() + 60)
        done.reply_began(ours)
        done.let_go()
        done.give_up()
        theirs.sendall(b"x")
        assert ours.recv(1) == b"x"

        # A reply still arriving: the connection is shut down, which a waiting reader sees as its end.
        waiting = llm._Attempt(time.monotonic() + 60)
        waiting.reply_began(ours)
        waiting.give_up()
        assert ours.recv(1) == b""
        # A reply whose headers come after that is not read at all.
        with pytest.raises(llm._TimeIsUp):
            waiting.reply_began(ours)
        with pytest.raises(llm._TimeIsUp):
            llm._Attempt(time.monotonic() - 1).reply_began(None)


def test_a_watched_body_lets_go_of_the_connection_before_it_is_handed_back():
    ours, theirs = socket.socketpair()
    with ours, theirs:
        attempt = llm._Attempt(time.monotonic() + 60)
        held_at_close = []

        class Reply(httpx2.SyncByteStream):
            def __iter__(self):
                yield b"a"
                attempt.given_up = True
                yield b"b"

            def close(self):  # this is where the HTTP library returns the connection to its pool
                held_at_close.append(attempt.sock)

        watched = llm._Watched(Reply(), attempt)
        attempt.reply_began(ours)
        pieces = iter(watched)
        assert next(pieces) == b"a"
        with pytest.raises(llm._TimeIsUp):  # each piece is a look at the clock
            next(pieces)
        watched.close()
        assert held_at_close == [None]


# ── arguments that hold a character no file can ───────────────────────────────────────────────────

# `\ud800` in JSON is half of a pair. Python's parser makes a lone surrogate of it, which cannot be written
# as UTF-8: not to the action log, not to the trajectory, not into the next request.
LONE = r'{"query": "ZX-17 \ud800", "filters": {"cell\udfff": ["a\ud83d", 3, null]}}'
CLEANED = {"query": "ZX-17 ?", "filters": {"cell?": ["a?", 3, None]}}
# What must stay as it is: a whole pair (one astral character, written by `json.dumps` as two escapes),
# and anything else that is not ASCII.
WHOLE_VALUE = {"query": "ZX-17 " + chr(0x1F600) + " β-catenin 細胞"}
WHOLE = json.dumps(WHOLE_VALUE)


def writable(call: ToolCall) -> bool:
    json.dumps(call.model_dump(), ensure_ascii=False).encode("utf-8")
    return True


def test_openai_a_lone_surrogate_in_the_arguments_is_replaced(monkeypatch):
    assert WHOLE.count("ud83d") == 1 and chr(0x1F600) not in WHOLE  # the pair is two escapes in the text
    lone_in_name = "search" + chr(0xDFFF)
    output = [
        function_call("call_1", "search_evidence", LONE),
        function_call("call_2", "x", WHOLE),
        function_call("call_3", lone_in_name, "{}"),
    ]
    use(monkeypatch, "openai", FakeOpenAI(openai_response(output)))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)

    broken, whole, misnamed = out.tool_calls
    assert broken.arguments == CLEANED and broken.arguments_error is None and writable(broken)
    assert whole.arguments == WHOLE_VALUE and writable(whole)
    assert misnamed.name == "search?" and writable(misnamed)
    # What goes back to the provider is the text it sent, where the escape is six plain characters.
    assert [item["arguments"] for item in out.assistant_turn] == [LONE, WHOLE, "{}"]
    assert out.assistant_turn[:2] == output[:2]
    json.dumps(out.assistant_turn, ensure_ascii=False).encode("utf-8")  # the next request can be written


def test_chat_a_lone_surrogate_in_the_arguments_or_the_name_is_replaced(monkeypatch):
    # Here the host wrote the character itself into the argument text, and into the name.
    raw = json.loads(json.dumps(LONE).replace("\\\\u", "\\u"))
    assert "\ud800" in raw
    calls = [chat_call("call_1", "search\ud800", raw), chat_call("call_2", "x", '["\ud800"]')]
    use(monkeypatch, "openrouter", FakeChat(chat_completion({"content": None, "tool_calls": calls})))
    out = complete(QWEN, QUESTION, role="solver", tools=TOOLS)

    broken, not_an_object = out.tool_calls
    assert broken.name == "search?" and broken.arguments == CLEANED and writable(broken)
    assert not_an_object.arguments_error == 'the arguments are not a JSON object: ["?"]'
    assert writable(not_an_object)
    json.dumps(out.assistant_turn, ensure_ascii=False).encode("utf-8")  # the next request can be written
    assert json.loads(out.assistant_turn[0]["tool_calls"][0]["function"]["arguments"]) == CLEANED


def test_anthropic_a_lone_surrogate_in_a_tool_input_is_replaced(monkeypatch):
    reply = anthropic_message([THINKING, tool_use("toolu_1", "search_evidence", {})])
    reply.content[1] = ToolUseBlock.model_construct(
        id="toolu_1", name="search_evidence", input=json.loads(LONE), type="tool_use"
    )
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)

    (call,) = out.tool_calls
    assert call.arguments == CLEANED and writable(call)
    assert out.assistant_turn == [
        {"role": "assistant", "content": [THINKING, tool_use("toolu_1", "search_evidence", CLEANED)]}
    ]


def test_encodable_leaves_what_can_be_written_alone():
    nested = {"a": [WHOLE_VALUE, "x", 1, 2.5, None, True], "β": {"細胞": chr(0x1F600)}}
    assert llm._encodable(nested) == nested
    text = WHOLE_VALUE["query"]
    assert llm._encodable(text) is text
    assert llm._encodable({"k\ud800": ["\udfff", {"n": "a\ud83d"}]}) == {"k?": ["?", {"n": "a?"}]}


# ── arguments that nest without end ───────────────────────────────────────────────────────────────

TOO_DEEP = "the arguments are nested too deep (more than 64 levels)"


def nested_text(levels: int) -> str:
    """Arguments as JSON text, `levels` deep: the object, and lists inside lists under `filters`."""
    return '{"query": "cells", "filters": ' + "[" * (levels - 1) + "]" * (levels - 1) + "}"


def nested_value(levels: int, *, of=list) -> dict:
    """The same as a parsed value (built without recursion), of lists or of objects."""
    value: list | dict = of()
    for _ in range(levels - 2):
        value = [value] if of is list else {"in": value}
    return {"query": "cells", "filters": value}


def test_arguments_at_the_nesting_limit_are_a_call():
    assert llm.MAX_NESTING == 64
    call = llm._tool_call("call_1", "search_evidence", nested_text(64))
    assert call.arguments_error is None and call.arguments == nested_value(64)
    assert llm._tool_call("call_1", "search_evidence", nested_value(64, of=dict)).arguments_error is None


@pytest.mark.parametrize("levels", [65, 1500, 200_000])
def test_arguments_nested_too_deep_are_reported_not_raised(levels):
    # 1500 levels is JSON that Python's parser reads and nothing after it can walk; 200,000 is JSON
    # the parser itself gives up on. Neither may end the trial with RecursionError.
    call = llm._tool_call("call_1", "search_evidence", nested_text(levels))
    assert (call.arguments, call.arguments_error) == ({}, TOO_DEEP) and writable(call)
    assert llm._echo_arguments(nested_text(levels)) == "{}"


@pytest.mark.parametrize("of", [list, dict])
def test_parsed_input_nested_too_deep_is_reported_not_raised(of):
    for levels in (65, 1500):
        call = llm._tool_call("toolu_1", "search_evidence", nested_value(levels, of=of))
        assert (call.arguments, call.arguments_error) == ({}, TOO_DEEP)
    with pytest.raises(llm._TooDeep):
        llm._encodable(nested_value(65, of=of))


def test_parsed_input_that_is_too_deep_and_not_an_object_is_reported_too():
    call = llm._tool_call("toolu_1", "search_evidence", [nested_value(1500)])
    assert (call.arguments, call.arguments_error) == ({}, TOO_DEEP)


def test_openai_and_chat_a_call_nested_too_deep_is_answerable_and_goes_back_empty(monkeypatch):
    deep = nested_text(1500)
    output = [function_call("call_1", "search_evidence", deep), function_call("call_2", "x", SEARCH_ARGS)]
    use(monkeypatch, "openai", FakeOpenAI(openai_response(output)))
    out = complete(GPT, QUESTION, role="solver", tools=TOOLS)
    bad, good = out.tool_calls
    assert (bad.id, bad.arguments, bad.arguments_error) == ("call_1", {}, TOO_DEEP)
    assert good.arguments == {"query": "ZX-17 ALPHA-1", "limit": 3} and good.arguments_error is None
    assert [item["arguments"] for item in out.assistant_turn] == ["{}", SEARCH_ARGS]
    history = [user_message(GPT, QUESTION), *assistant_history(GPT, out)]
    history += tool_results(GPT, [(bad, "error: nested too deep"), (good, FOUND)])
    responses_history_conforms(history)

    calls = [chat_call("call_1", "search_evidence", deep)]
    use(monkeypatch, "google", FakeChat(chat_completion({"content": None, "tool_calls": calls})))
    out = complete(GEMINI, QUESTION, role="solver", tools=TOOLS)
    (bad,) = out.tool_calls
    assert (bad.arguments, bad.arguments_error) == ({}, TOO_DEEP)
    assert out.assistant_turn[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_anthropic_an_input_nested_too_deep_is_answerable_and_goes_back_empty(monkeypatch):
    reply = anthropic_message([THINKING, tool_use("toolu_1", "search_evidence", {})])
    reply.content[1] = ToolUseBlock.model_construct(
        id="toolu_1", name="search_evidence", input=nested_value(1500), type="tool_use"
    )
    use(monkeypatch, "anthropic", FakeAnthropic(reply))
    out = complete(SONNET, QUESTION, role="solver", tools=TOOLS)

    (call,) = out.tool_calls
    assert (call.id, call.arguments, call.arguments_error) == ("toolu_1", {}, TOO_DEEP)
    turn = {"role": "assistant", "content": [THINKING, tool_use("toolu_1", "search_evidence", {})]}
    assert out.assistant_turn == [turn]
    history = [user_message(SONNET, QUESTION), *assistant_history(SONNET, out)]
    history += tool_results(SONNET, [(call, "error: nested too deep")], failed={"toolu_1"})
    anthropic_history_conforms(history)


def test_one_models_requests_are_spaced_out_when_the_environment_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm, "_PACED", {})
    monkeypatch.delenv("P2C_REQUESTS_PER_MINUTE", raising=False)
    slept: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    monkeypatch.setattr(llm.time, "monotonic", lambda: 100.0)
    for _ in range(3):
        llm._pace("qwen/qwen4-max", None)
    assert slept == [] and llm._PACED == {}  # off by default
    monkeypatch.setenv("P2C_REQUESTS_PER_MINUTE", "qwen/qwen4-max=15,other=60")
    for _ in range(3):
        llm._pace("qwen/qwen4-max", None)
    llm._pace("another/model", None)
    assert slept == [0.0, 4.0, 8.0]
    llm._pace("qwen/qwen4-max", 111.0)  # its slot is at 112 s: past the call's time, so it is not waited for
    assert slept == [0.0, 4.0, 8.0]
