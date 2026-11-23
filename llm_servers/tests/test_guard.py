from __future__ import annotations

import asyncio

import pytest

from p2c_llm_servers.guard import Guard


def call(path: str, key: str | None, method: str = "GET", kind: str = "http"):
    """What a client gets: the app's answer "app", or the guard's status (or close code)."""
    sent = []

    async def app(scope, receive, send):
        sent.append("app")

    async def send(message):
        sent.append(message.get("status") or message.get("code"))

    headers = [(b"authorization", key.encode())] if key else []
    scope = {"type": kind, "path": path, "headers": headers}
    if kind == "http":
        scope["method"] = method
    asyncio.run(Guard(app)(scope, None, send))
    return sent[0]


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "secret")


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_reports_are_open(path):
    assert call(path, None) == "app"
    assert call(path, None, method="POST") == 401


EVERY = [
    "/v1/chat/completions",
    "/v1/models",
    "/tokenize",
    "/detokenize",
    "/version",
    "/invocations",
    "/docs",
    "/",
    "/healthz",
    "/metrics/x",
]


@pytest.mark.parametrize("path", EVERY)
@pytest.mark.parametrize("method", ["GET", "POST", "OPTIONS"])
@pytest.mark.parametrize(
    "given", [None, "secret", "Bearer wrong", "Bearer secret2", "bearer secret", "Bearer "]
)
def test_everything_else_wants_the_key(path, method, given):
    assert call(path, given, method) == 401


@pytest.mark.parametrize(
    ("path", "want"),
    [
        *((path, "app") for path in EVERY[:5]),
        *((path, 404) for path in ("/invocations", "/docs", "/", "/v1", "/v2/x", "/sleep", "/tokenize/x")),
        ("/generative_scoring", 404),
    ],
)
def test_with_the_key_only_the_routes_a_client_needs_exist(path, want):
    assert call(path, "Bearer secret", "POST") == want


def test_a_websocket_is_closed_and_the_start_of_the_app_passes():
    assert call("/v1/realtime", "Bearer secret", kind="websocket") == 1008
    assert call("/v1/realtime", None, kind="websocket") == 1008
    assert call("", None, kind="lifespan") == "app"
