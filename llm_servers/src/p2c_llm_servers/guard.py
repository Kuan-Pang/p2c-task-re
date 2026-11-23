"""The server's key check (`vllm serve --middleware p2c_llm_servers.guard.Guard`).

vLLM asks for the key on paths under /v1, /v2, /inference and /cohere only. Its other routes answer anybody
who can reach the port, and some generate (`/invocations` takes a whole chat request). The port is open to the
cluster, so this puts every path behind the key but the two that only report (`OPEN`), and has no other route
than the ones a client needs (`KEYED`).
"""

from __future__ import annotations

import json
import os
import secrets
from typing import Any

OPEN = frozenset({"/health", "/metrics"})
KEYED = ("/v1/", "/tokenize", "/detokenize", "/version")


class Guard:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.expected = f"Bearer {os.environ['VLLM_API_KEY']}".encode()

    def refusal(self, scope: dict) -> tuple[int, str] | None:
        path = scope["path"]
        if path in OPEN and scope["type"] == "http" and scope["method"] in ("GET", "HEAD"):
            return None
        given = next((value for name, value in scope["headers"] if name == b"authorization"), b"")
        if not secrets.compare_digest(given, self.expected):
            return 401, "Unauthorized"
        known = scope["type"] == "http" and (path.startswith(KEYED[0]) or path in KEYED[1:])
        return None if known else (404, "Not Found")

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket") or (refused := self.refusal(scope)) is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        status, reason = refused
        headers = [(b"content-type", b"application/json")]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": json.dumps({"error": reason}).encode()})
