"""An OpenAI-compatible Chat Completions server for one model on Tinker: base weights or a trained sampler.

Harbor's single-shot agent reaches it as the `tinker` provider (src/p2c_task_re/llm.py), the way it reaches a
vLLM server of ours as `vllm`, so a base model and its RL-trained weights run through the same benchmark job
as any other solver (rl_tinker/scripts/harbor_eval.sbatch starts one server per job, on the job's node).

    p2c-tinker-server --base-model Qwen/Qwen3.8-27B --served-name Qwen/Qwen3.8-27B --port 8000
    p2c-tinker-server --base-model Qwen/Qwen3.8-27B --served-name Qwen/Qwen3.8-27B+<run> \\
        --model-path tinker://<id>/sampler_weights/final --port 8000

The key a request must bring (`Authorization: Bearer <key>`) is read from $P2C_TINKER_API_KEY.

A request is answered exactly as the RL environment samples and parses a rollout (env.py), so a Harbor score
and a training-time evaluation of the same weights measure the same thing:

- **Prompt.** The messages rendered by the model's cookbook renderer for the request's `reasoning_effort`
  (`RENDERERS`; a model's own default when none is given), the renderer the training run used at that effort.
  An effort the model has no renderer for is refused with 400, as Qwen3.8's chat template refuses one on vLLM.
- **Sampling.** Temperature 1.0, top_p 1, no top_k (Tinker's defaults, what training sampled with) unless the
  request names its own; the renderer's stop tokens plus the model's end tokens; `max_tokens` as asked, at
  most `--max-tokens`.
- **Reply.** `message.content` is `env.answer_text` (what vLLM's reasoning parser returns as content: the text
  after the first `</think>`, empty when there is none) and `message.reasoning` the text before it, as vLLM
  returns them. `finish_reason` is "length" for a reply cut at `max_tokens`, else "stop". `usage` counts the
  rendered prompt's tokens and the sampled ones.

Refused with 400: tools, `response_format`, `n` other than 1 (the single-shot agent sends none of them).
A model name other than `--served-name` is a 404. A Tinker error is a 502, which the OpenAI client retries.
`GET /health` answers once the sampling client is made; `GET /v1/models` lists the one model.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import sys
import time
import uuid
from typing import Any

import tinker
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from p2c_rl_tinker.env import THINK_END, _renderer, _stop_tokens, answer_text

KEY_ENV = "P2C_TINKER_API_KEY"
# A model family's renderer for each reasoning effort, and the effort used when a request names none (the
# chat template's own default). Matched on the start of the Tinker model id.
RENDERERS: dict[str, tuple[dict[str, str], str]] = {
    "Qwen/Qwen3.8-": (
        {
            "low": "qwen3_8_low_reasoning",
            "medium": "qwen3_8_medium_reasoning",
            "xhigh": "qwen3_8_xhigh_reasoning",
        },
        "xhigh",
    ),
    "zai-org/GLM-5.3": (
        {"low": "glm5_3_low_reasoning", "high": "glm5_3_high_reasoning", "max": "glm5_3_max_reasoning"},
        "max",
    ),
}
ROLES = frozenset({"system", "user", "assistant"})
# Requests sampled at once; more wait their turn here (Tinker queues them anyway).
MAX_IN_FLIGHT = 512


class Refused(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status, self.message, self.kind = status, message, kind


def renderers_for(base_model: str) -> tuple[dict[str, str], str]:
    for prefix, table in RENDERERS.items():
        if base_model.startswith(prefix):
            return table
    raise SystemExit(f"no renderers are listed for {base_model!r} (server.RENDERERS)")


def split_reply(tokenizer: Any, tokens: list[int]) -> tuple[str, str]:
    """(reasoning, content) of a sampled reply, as vLLM's reasoning parser splits it."""
    content = answer_text(tokenizer, tokens)
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    reasoning = text.split(THINK_END, 1)[0] if THINK_END in text else text
    for special in getattr(tokenizer, "all_special_tokens", None) or ():
        if special:
            reasoning = reasoning.replace(special, "")
    return reasoning.removeprefix("<think>").strip(), content


def messages_of(body: dict) -> list[dict]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise Refused(400, "messages must be a non-empty list")
    out = []
    for message in messages:
        if not isinstance(message, dict):
            raise Refused(400, "each message must be an object")
        role, content = message.get("role"), message.get("content")
        if role not in ROLES:
            raise Refused(400, f"role {role!r} is not supported (system, user, assistant)")
        if isinstance(content, list):  # OpenAI's content parts: text only
            if any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                raise Refused(400, "only text content is supported")
            content = "".join(part.get("text", "") for part in content)
        if not isinstance(content, str):
            raise Refused(400, f"a {role} message needs text content")
        out.append({"role": role, "content": content})
    return out


class TinkerServer:
    def __init__(self, base_model: str, served_name: str, model_path: str | None, max_tokens: int) -> None:
        self.base_model, self.served_name, self.model_path = base_model, served_name, model_path
        self.max_tokens = max_tokens
        self.efforts, self.default_effort = renderers_for(base_model)
        self.sampling: Any = None
        self.limit = asyncio.Semaphore(MAX_IN_FLIGHT)
        self.served = 0

    async def start(self) -> None:
        for name in self.efforts.values():  # load the tokenizer and every renderer before the first request
            _renderer(name, self.base_model)
        project = os.environ.get("TINKER_PROJECT_ID") or None
        service = tinker.ServiceClient(project_id=project, display_name=f"p2c-serve-{self.served_name}"[:120])
        if self.model_path:
            self.sampling = await service.create_sampling_client(model_path=self.model_path)
        else:
            self.sampling = await service.create_sampling_client(base_model=self.base_model)

    def params(self, body: dict) -> tuple[str, tinker.SamplingParams, int]:
        if body.get("tools") or body.get("functions"):
            raise Refused(400, "tools are not supported by this server")
        if body.get("response_format") not in (None, {"type": "text"}):
            raise Refused(400, "response_format is not supported by this server")
        if body.get("n", 1) != 1:
            raise Refused(400, "n must be 1")
        effort = body.get("reasoning_effort") or self.default_effort
        if effort not in self.efforts:
            raise Refused(
                400, f"{self.served_name} takes reasoning_effort {', '.join(self.efforts)}, not {effort!r}"
            )
        renderer = self.efforts[effort]
        asked = body.get("max_completion_tokens") or body.get("max_tokens") or self.max_tokens
        if not isinstance(asked, int) or asked < 1:
            raise Refused(400, f"max_tokens must be a positive integer, not {asked!r}")
        try:
            sampling = tinker.SamplingParams(
                max_tokens=min(asked, self.max_tokens),
                temperature=float(body["temperature"]) if body.get("temperature") is not None else 1.0,
                top_p=float(body["top_p"]) if body.get("top_p") is not None else 1.0,
                top_k=int(body["top_k"]) if body.get("top_k") is not None else -1,
                stop=list(_stop_tokens(renderer, self.base_model)),
                seed=body.get("seed"),
            )
        except (TypeError, ValueError) as exc:  # pydantic's ValidationError is a ValueError
            raise Refused(400, f"bad sampling parameters: {exc}") from exc
        return renderer, sampling, min(asked, self.max_tokens)

    async def complete(self, body: dict) -> dict:
        if body.get("model") != self.served_name:
            raise Refused(
                404, f"this server serves {self.served_name!r}, not {body.get('model')!r}", "not_found"
            )
        if body.get("stream"):
            raise Refused(400, "stream is not supported by this server")
        messages = messages_of(body)
        renderer_name, params, _ = self.params(body)
        renderer = _renderer(renderer_name, self.base_model)
        prompt = renderer.build_generation_prompt(messages)
        started = time.monotonic()
        async with self.limit:
            try:
                result = await self.sampling.sample(prompt=prompt, num_samples=1, sampling_params=params)
            except Exception as exc:  # Tinker's own errors: worth another try by the client
                raise Refused(
                    502, f"tinker sampling failed: {type(exc).__name__}: {exc}", "server_error"
                ) from exc
        sequence = result.sequences[0]
        tokens = list(sequence.tokens)
        reasoning, content = split_reply(renderer.tokenizer, tokens)
        finish = "length" if sequence.stop_reason == "length" else "stop"
        self.served += 1
        print(
            json.dumps(
                {
                    "served": self.served,
                    "effort": body.get("reasoning_effort") or self.default_effort,
                    "prompt_tokens": prompt.length,
                    "completion_tokens": len(tokens),
                    "finish_reason": finish,
                    "seconds": round(time.monotonic() - started, 1),
                }
            ),
            flush=True,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.served_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content, "reasoning": reasoning},
                    "finish_reason": finish,
                }
            ],
            "usage": {
                "prompt_tokens": prompt.length,
                "completion_tokens": len(tokens),
                "total_tokens": prompt.length + len(tokens),
            },
        }


def error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def make_app(server: TinkerServer, key: str) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        await server.start()
        yield

    app = FastAPI(lifespan=lifespan)

    def authorized(request: Request) -> bool:
        given = request.headers.get("authorization", "")
        return secrets.compare_digest(given, f"Bearer {key}")

    @app.get("/health")
    async def health() -> JSONResponse:
        if server.sampling is None:
            return error(503, "starting", "server_error")
        return JSONResponse({"ok": True, "model": server.served_name, "served": server.served})

    @app.get("/v1/models")
    async def models(request: Request) -> JSONResponse:
        if not authorized(request):
            return error(401, "wrong or missing API key", "authentication_error")
        entry = {"id": server.served_name, "object": "model", "owned_by": "tinker", "root": server.base_model}
        return JSONResponse({"object": "list", "data": [entry]})

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        if not authorized(request):
            return error(401, "wrong or missing API key", "authentication_error")
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise Refused(400, "the body must be a JSON object")
            return JSONResponse(await server.complete(body))
        except Refused as refused:
            return error(refused.status, refused.message, refused.kind)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error(400, "the body is not JSON", "invalid_request_error")
        except Exception as exc:  # a bug of ours: an OpenAI-shaped 500, logged
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return error(500, f"{type(exc).__name__}: {exc}", "server_error")

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-model", required=True, help="the Tinker model id, e.g. Qwen/Qwen3.8-27B")
    parser.add_argument("--served-name", required=True, help="the model name requests must give")
    parser.add_argument(
        "--model-path", help="a tinker://.../sampler_weights/... path; default: the base weights"
    )
    parser.add_argument("--max-tokens", type=int, default=32000, help="the largest output cap a request gets")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    key = os.environ.get(KEY_ENV)
    if not key:
        print(f"{KEY_ENV} must hold the key requests will bring", file=sys.stderr)
        return 2
    if not os.environ.get("TINKER_API_KEY"):
        print("TINKER_API_KEY is missing", file=sys.stderr)
        return 2
    server = TinkerServer(args.base_model, args.served_name, args.model_path, args.max_tokens)
    uvicorn.run(make_app(server, key), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
