"""Test requests against a ready server: what the benchmark relies on, and how fast it is."""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import openai

EFFORTS = ("low", "medium", "xhigh")  # the model's own levels; its chat template refuses any other
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up the code of a sample in the freezer list.",
        "parameters": {
            "type": "object",
            "properties": {"sample": {"type": "string"}},
            "required": ["sample"],
            "additionalProperties": False,
        },
    },
}
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def client(endpoint: dict, timeout: float = 900.0) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=endpoint["base_url"], api_key=endpoint["api_key"], timeout=timeout, max_retries=0
    )


def ask(api: openai.OpenAI, model: str, messages: str | list[dict], **options: Any):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return api.chat.completions.create(model=model, messages=messages, **options)


def reasoning_of(message: Any) -> str:
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


def checks(endpoint: dict) -> list[tuple[str, Any]]:
    """(name, function) of every check; a function returns a line to print or raises AssertionError."""
    api, model = client(endpoint), endpoint["model"]
    question = "What is 17 * 23? Give the number only."

    def lists_the_model() -> str:
        found = api.models.list().data[0]
        assert found.id == model, found.id
        return f"max_model_len {getattr(found, 'max_model_len', None)}"

    def refuses_a_wrong_key() -> str:
        try:
            client({**endpoint, "api_key": "wrong"}).models.list()
        except openai.AuthenticationError:
            return "401"
        raise AssertionError("a wrong key was accepted")

    def answers_nothing_without_the_key() -> str:
        root, found = endpoint["base_url"].removesuffix("/v1"), {}
        body = {"model": model, "messages": [{"role": "user", "content": "x"}], "max_tokens": 1}
        for path in (
            "/v1/chat/completions",
            "/invocations",
            "/tokenize",
            "/detokenize",
            "/generative_scoring",
        ):
            found[path] = httpx.post(root + path, json=body, timeout=30).status_code
        for path in ("/docs", "/openapi.json", "/version", "/ping"):
            found[path] = httpx.get(root + path, timeout=30).status_code
        assert set(found.values()) == {401}, found
        keyed = {"Authorization": f"Bearer {endpoint['api_key']}"}
        hidden = httpx.post(root + "/invocations", json=body, headers=keyed, timeout=30).status_code
        assert hidden == 404, hidden
        return f"{len(found)} paths give 401"

    def keeps_thinking_apart() -> str:
        choice = ask(api, model, question, max_tokens=4096).choices[0]
        content, thought = choice.message.content or "", reasoning_of(choice.message)
        assert choice.finish_reason == "stop" and "391" in content, (choice.finish_reason, content)
        assert thought and "<think>" not in content and "</think>" not in content, (content, thought[:80])
        return f"{len(thought)} characters of reasoning, answer {content.strip()!r}"

    def takes_every_effort() -> str:
        prompts = {}
        for effort in (*EFFORTS, None):
            options = {"reasoning_effort": effort} if effort else {}
            reply = ask(api, model, question, max_tokens=8192, **options)
            assert "391" in (reply.choices[0].message.content or ""), (effort, reply.choices[0])
            prompts[effort] = reply.usage.prompt_tokens
        # The level is a sentence in the prompt: none for medium, a short one for low, a long one for xhigh.
        assert prompts["medium"] < prompts["low"] < prompts["xhigh"] == prompts[None], prompts
        sizes = ", ".join(f"{effort} {prompts[effort]}" for effort in EFFORTS)
        return f"prompt tokens: {sizes}; none given is xhigh"

    def refuses_an_unknown_effort() -> str:
        try:
            ask(api, model, question, max_tokens=16, reasoning_effort="high")
        except openai.BadRequestError as error:
            assert "reasoning effort" in str(error).lower(), error
            return f"high: {error.status_code}"
        raise AssertionError("reasoning_effort high was accepted: which level did the model get?")

    def can_skip_thinking() -> str:
        options = {"chat_template_kwargs": {"enable_thinking": False}}
        reply = ask(api, model, question, max_tokens=256, extra_body=options)
        message = reply.choices[0].message
        assert (message.content or "").strip() == "391" and not reasoning_of(message), message
        assert reply.usage.completion_tokens < 12, reply.usage  # thinking would also end up in the content
        return f"{reply.usage.completion_tokens} tokens"

    def calls_a_tool_and_uses_its_result() -> str:
        request = "Look up the code of sample BX-31, then tell me the code."
        history = [{"role": "user", "content": request}]
        first = ask(api, model, history, max_tokens=4096, tools=[TOOL]).choices[0]
        calls = first.message.tool_calls or []
        assert first.finish_reason == "tool_calls" and len(calls) == 1, first
        assert calls[0].function.name == "lookup", calls[0]
        arguments = json.loads(calls[0].function.arguments)
        assert arguments == {"sample": "BX-31"}, arguments
        turn = {"role": "assistant", "content": first.message.content or ""}
        turn |= {"tool_calls": [call.model_dump() for call in calls]}
        turn["reasoning"] = reasoning_of(first.message)
        history += [turn, {"role": "tool", "tool_call_id": calls[0].id, "content": "QK-4752"}]
        reply = ask(api, model, history, max_tokens=4096, tools=[TOOL])
        # The template puts earlier reasoning back (preserve_thinking): the prompt is shorter without it.
        without = [history[0], {**turn, "reasoning": ""}, history[2]]
        shorter = ask(api, model, without, max_tokens=1, tools=[TOOL]).usage.prompt_tokens
        assert not turn["reasoning"] or shorter < reply.usage.prompt_tokens, "earlier reasoning was dropped"
        last = reply.choices[0]
        assert "QK-4752" in (last.message.content or ""), last
        return f"called with {arguments}, read the result"

    def answers_in_a_schema() -> str:
        wanted = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA, "strict": True}}
        message = ask(api, model, question, max_tokens=4096, response_format=wanted).choices[0].message
        assert json.loads(message.content) == {"answer": 391}, message.content
        assert reasoning_of(message), "the schema switched the thinking off"
        return " ".join(message.content.split())

    def samples_differ() -> str:
        prompt = "Write one sentence about a randomly chosen animal."
        reply = ask(api, model, prompt, max_tokens=2048, n=4, reasoning_effort="low")
        texts = {choice.message.content for choice in reply.choices}
        assert all(choice.finish_reason == "stop" for choice in reply.choices), reply
        assert len(reply.choices) == 4 == len(texts) and None not in texts, texts
        return f"{len(texts)} different answers of 4 (n=4)"

    def separate_requests_differ() -> str:
        # Rollouts are separate requests without a seed: the server's fixed seed must not make them one.
        prompt = "Write one sentence about a randomly chosen animal."
        choices = [
            ask(api, model, prompt, max_tokens=2048, reasoning_effort="low").choices[0] for _ in range(4)
        ]
        assert all(choice.finish_reason == "stop" for choice in choices), choices
        texts = {choice.message.content for choice in choices}
        assert len(texts) == 4 and None not in texts, texts
        return f"{len(texts)} different answers of 4 requests"

    def stops_at_the_cap() -> str:
        choice = ask(api, model, question, max_tokens=8).choices[0]
        assert choice.finish_reason == "length", choice.finish_reason
        return "finish_reason length"

    return [
        (function.__name__.replace("_", " "), function)
        for function in (
            lists_the_model,
            refuses_a_wrong_key,
            answers_nothing_without_the_key,
            keeps_thinking_apart,
            takes_every_effort,
            refuses_an_unknown_effort,
            can_skip_thinking,
            calls_a_tool_and_uses_its_result,
            answers_in_a_schema,
            samples_differ,
            separate_requests_differ,
            stops_at_the_cap,
        )
    ]


def check(endpoint: dict) -> int:
    failed = 0
    for name, function in checks(endpoint):
        try:
            print(f"ok    {name}: {function()}", flush=True)
        except (AssertionError, openai.OpenAIError, ValueError, TypeError) as error:
            failed += 1
            print(f"FAIL  {name}: {type(error).__name__}: {error}", flush=True)
    return 1 if failed else 0


def bench(endpoint: dict, concurrency: int, requests: int, max_tokens: int) -> dict:
    """`requests` generations of exactly `max_tokens` tokens, at most `concurrency` at once. Each prompt
    starts differently, so that the prefix cache does not flatter the numbers."""
    api, model = client(endpoint, timeout=3600), endpoint["model"]

    def one(i: int) -> tuple[float, float, int]:
        started, first, tokens = time.monotonic(), None, 0
        stream = ask(
            api,
            model,
            f"Request {i}. Write a long, detailed history of an invented city.",
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"ignore_eos": True},
        )
        for chunk in stream:
            if first is None and chunk.choices:
                first = time.monotonic() - started
            if chunk.usage:
                tokens = chunk.usage.completion_tokens
        return first or 0.0, time.monotonic() - started, tokens

    began = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        done = list(pool.map(one, range(requests)))
    seconds = time.monotonic() - began
    generated = sum(tokens for _, _, tokens in done)
    if any(tokens != max_tokens for _, _, tokens in done):
        print("warning: not every request gave max_tokens tokens", file=sys.stderr)
    return {
        "concurrency": concurrency,
        "requests": requests,
        "output_tokens": generated,
        "seconds": round(seconds, 1),
        "output_tokens_per_s": round(generated / seconds, 1),
        "per_request_tokens_per_s": round(statistics.median(t / s for _, s, t in done), 1),
        "median_time_to_first_token_s": round(statistics.median(f for f, _, _ in done), 2),
    }
