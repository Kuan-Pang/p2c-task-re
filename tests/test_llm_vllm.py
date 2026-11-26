"""Offline tests for the `vllm` provider: a vLLM server of ours (llm_servers/), called like the other Chat
Completions providers (llm.py), and named `vllm/<served name>` to the Harbor agents (harbor_agent.py).

The fakes return real SDK response objects, as in test_llm.py.
"""

from pathlib import Path

import httpx2
import pytest
from openai.types.chat import ChatCompletion
from pydantic import ValidationError
from test_llm import FakeChat, chat_completion, use

from p2c_task_re import harbor_agent, harbor_job, llm
from p2c_task_re.llm import Price, RoleSpec, ToolSpec, complete

REPO = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.8-27B"
LOCAL = RoleSpec(provider="vllm", model=MODEL, effort="xhigh", price_per_mtok=Price(input=0.0, output=0.0))
TOOL = ToolSpec(
    name="lookup",
    description="Look a sample up.",
    parameters={"type": "object", "properties": {"sample": {"type": "string"}}, "required": ["sample"]},
)


def local_reply(content, *, reasoning=None, finish="stop", tool_calls=None) -> ChatCompletion:
    """A reply as vLLM 0.34 sends it: the thinking in `message.reasoning`, beside the standard fields."""
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        }
    )


# ── requests ──────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("effort", ["low", "medium", "xhigh"])
def test_a_thinking_effort_goes_to_the_chat_template_as_it_is(monkeypatch, effort):
    client = use(monkeypatch, "vllm", FakeChat(local_reply("391", reasoning="17 * 23 ...")))
    spec = LOCAL.model_copy(update={"effort": effort})
    out = complete(spec, "What is 17 * 23?", role="solver", system="be brief")

    (kwargs,) = client.calls
    assert kwargs == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "What is 17 * 23?"},
        ],
        "max_tokens": 32000,
        "reasoning_effort": effort,
    }  # no sampling: the server applies the model's generation_config.json
    assert out.text == "391" and out.model == MODEL and out.stop_reason == "stop" and not out.refusal
    assert (out.input_tokens, out.output_tokens) == (100, 40)
    assert out.cost_usd == 0.0 and out.served_by is None


def test_effort_none_turns_thinking_off_with_the_model_cards_sampling(monkeypatch):
    client = use(monkeypatch, "vllm", FakeChat(local_reply("391")))
    complete(LOCAL.model_copy(update={"effort": "none"}), "What is 17 * 23?", role="solver")

    (kwargs,) = client.calls
    assert kwargs == {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is 17 * 23?"}],
        "max_tokens": 32000,
        "temperature": 0.7,
        "top_p": 0.8,
        "presence_penalty": 1.5,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert "reasoning_effort" not in kwargs  # the template ignores it with thinking off; none is sent


def test_a_schema_is_asked_for_as_on_the_other_chat_providers(monkeypatch):
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    client = use(monkeypatch, "vllm", FakeChat(local_reply('{"answer": "x"}', reasoning="...")))
    out = complete(LOCAL, "hi", role="solver", schema=schema)
    assert client.calls[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": schema, "strict": True},
    }
    assert out.parsed == {"answer": "x"}


# ── replies ───────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("content", ["", None])
def test_an_empty_reply_is_the_models_answer_and_not_a_failed_call(monkeypatch, content):
    # All of it thinking: from our own server that is what the model wrote, not a cold host to try again.
    use(monkeypatch, "vllm", FakeChat(local_reply(content, reasoning="a long thought that never ended")))
    out = complete(LOCAL, "hi", role="solver")
    assert out.text == "" and out.stop_reason == "stop" and not out.refusal


def test_the_same_empty_reply_from_openrouter_is_still_a_failed_call(monkeypatch):
    qwen = RoleSpec(provider="openrouter", model="qwen/qwen3.8-27b")
    use(monkeypatch, "openrouter", FakeChat(chat_completion("", model="qwen/qwen3.8-27b")))
    with pytest.raises(llm.LLMError, match="empty reply with finish_reason 'stop'"):
        complete(qwen, "hi", role="solver")


def test_a_tool_loop_sends_the_reasoning_back_and_the_results_as_tool_messages(monkeypatch):
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"sample": "BX-31"}'},
    }
    reply = local_reply(None, reasoning="I should look BX-31 up.", finish="tool_calls", tool_calls=[call])
    client = use(monkeypatch, "vllm", FakeChat(reply))
    history = [llm.user_message(LOCAL, "What is BX-31's code?")]
    out = complete(LOCAL, history, role="solver", tools=[TOOL])

    assert client.calls[0]["tools"] == [
        {
            "type": "function",
            "function": {"name": "lookup", "description": TOOL.description, "parameters": TOOL.parameters},
        }
    ]
    (parsed,) = out.tool_calls
    assert (parsed.id, parsed.name, parsed.arguments) == ("call_1", "lookup", {"sample": "BX-31"})
    (turn,) = llm.assistant_history(LOCAL, out)
    # Qwen3.8's template keeps the earlier thinking in the prompt (preserve_thinking) when it comes back.
    assert turn["reasoning"] == "I should look BX-31 up."
    assert turn["tool_calls"][0]["id"] == "call_1" and turn["content"] is None
    assert llm.tool_results(LOCAL, [(parsed, "QK-4752")]) == [
        {"role": "tool", "tool_call_id": "call_1", "content": "QK-4752"}
    ]


def test_a_request_the_server_stopped_is_a_failed_call(monkeypatch):
    # vLLM ends the requests still running with finish_reason "abort" when it is shut down (SIGTERM).
    reply = local_reply(None, reasoning="halfway through")
    reply.choices[0].finish_reason = "abort"  # the live client does not validate finish_reason
    use(monkeypatch, "vllm", FakeChat(reply))
    with pytest.raises(llm.LLMError, match="finish_reason abort"):
        complete(LOCAL, "hi", role="solver")


def test_a_tool_free_turn_sends_no_tools_to_the_local_model_only(monkeypatch):
    history = [{"role": "user", "content": "hi"}]
    client = use(monkeypatch, "vllm", FakeChat(local_reply("the answer", reasoning="...")))
    out = complete(LOCAL, history, role="solver", tools=[TOOL], tool_choice="none")
    assert (
        "tools" not in client.calls[0] and "tool_choice" not in client.calls[0] and out.text == "the answer"
    )
    complete(LOCAL, history, role="solver", tools=[TOOL])
    assert client.calls[1]["tools"][0]["function"]["name"] == "lookup"  # an acting turn still offers them

    qwen = RoleSpec(provider="openrouter", model="qwen/qwen3.8-27b")
    routed = use(monkeypatch, "openrouter", FakeChat(chat_completion("ok", model=qwen.model)))
    complete(qwen, history, role="solver", tools=[TOOL], tool_choice="none")
    assert routed.calls[0]["tool_choice"] == "none" and routed.calls[0]["tools"]  # OpenRouter as before


# ── efforts ───────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("effort", ["high", "max"])
def test_an_effort_the_template_refuses_is_refused_before_any_call(effort):
    with pytest.raises(ValidationError, match="vllm provider takes effort low, medium, none, xhigh"):
        RoleSpec(provider="vllm", model=MODEL, effort=effort)
    with pytest.raises(ValidationError, match="not 'high'"):
        RoleSpec(provider="vllm", model=MODEL)  # the default effort, high, is not one of them


@pytest.mark.parametrize("provider", ["anthropic", "openai", "google", "openrouter"])
def test_effort_none_is_the_vllm_providers_only(provider):
    with pytest.raises(ValidationError, match=f"effort 'none' is the vllm provider's only, not {provider}'s"):
        RoleSpec(provider=provider, model="m", effort="none")


def test_the_judges_effort_setting_did_not_gain_none():
    assert "none" not in llm.Effort.__args__ and "none" in llm.SolverEffort.__args__


# ── client ────────────────────────────────────────────────────────────────────────────────────────


def test_the_client_reads_the_servers_address_and_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("P2C_VLLM_BASE_URL", "http://ampere7.stanford.edu:30511/v1")
    monkeypatch.setenv("P2C_VLLM_API_KEY", "test-placeholder")
    llm.get_client.cache_clear()
    try:
        client = llm.get_client("vllm")
        assert str(client.base_url).rstrip("/") == "http://ampere7.stanford.edu:30511/v1"
        assert client.api_key == "test-placeholder" and client.max_retries == llm.MAX_RETRIES
        assert isinstance(client.timeout, httpx2.Timeout)
        assert (client.timeout.read, client.timeout.connect) == (llm.VLLM_TIMEOUT_S, llm.CONNECT_TIMEOUT_S)
        assert llm.VLLM_TIMEOUT_S >= 4 * 3600  # 128,000 tokens at 23 tokens a second, and a queue
        for unset in ("P2C_VLLM_BASE_URL", "P2C_VLLM_API_KEY"):
            with monkeypatch.context() as scoped:
                scoped.delenv(unset)
                llm.get_client.cache_clear()
                with pytest.raises(RuntimeError, match="P2C_VLLM_BASE_URL and P2C_VLLM_API_KEY must both"):
                    llm.get_client("vllm")
    finally:
        llm.get_client.cache_clear()


# ── Harbor ────────────────────────────────────────────────────────────────────────────────────────


def test_harbor_names_the_local_model_apart_from_openrouters():
    local = harbor_agent.solver_spec(f"vllm/{MODEL}")
    assert local == RoleSpec(
        provider="vllm",
        model=MODEL,
        effort="xhigh",
        max_tokens=128000,
        price_per_mtok=Price(input=0.425, output=2.55),
    )  # configs/models/bench_local.yaml: the market rate, bench.yaml's
    assert harbor_agent.harbor_name(local) == f"vllm/{MODEL}"
    routed = harbor_agent.solver_spec("openrouter/qwen/qwen3.8-27b")
    assert (routed.provider, routed.model, routed.effort) == ("openrouter", "qwen/qwen3.8-27b", "high")
    assert routed.price_per_mtok == Price(input=0.425, output=2.55)  # bench.yaml, untouched
    with pytest.raises(ValueError, match="serves Qwen/Qwen3.8-27B through vllm, not openrouter"):
        harbor_agent.solver_spec(f"openrouter/{MODEL}")


def test_the_agents_effort_is_checked_when_the_agent_is_made():
    assert harbor_agent.solver_spec(f"vllm/{MODEL}", "none").effort == "none"
    assert harbor_agent.solver_spec(f"vllm/{MODEL}", "low", 8000).max_tokens == 8000
    with pytest.raises(ValidationError, match="not 'high'"):
        harbor_agent.solver_spec(f"vllm/{MODEL}", "high")
    with pytest.raises(ValidationError, match="not 'high'"):
        harbor_agent.solver_spec("vllm/some-model-no-roster-lists")  # the RoleSpec default, high
    assert harbor_agent.solver_spec("vllm/some-model-no-roster-lists", "low").price_per_mtok == Price()
    with pytest.raises(ValidationError, match="effort 'none' is the vllm provider's only"):
        harbor_agent.solver_spec("openrouter/qwen/qwen3.8-27b", "none")


def test_a_job_on_the_local_roster_takes_the_templates_efforts_only(tmp_path):
    pytest.importorskip("harbor")
    (spec,) = harbor_job.roster(REPO / "configs" / "models" / "bench_local.yaml")
    data = tmp_path / "data"
    data.mkdir()
    limit = harbor_job.local_time_limit(128000)
    assert limit == round(128000 / 12 + 1800)  # 3.5 hours
    (agent,) = harbor_job.job_config(data, [spec], job_name="local")["agents"]
    assert agent["model_name"] == f"vllm/{MODEL}"
    assert agent["kwargs"] == {"reasoning_effort": "xhigh", "timeout_sec": limit}
    assert agent["override_timeout_sec"] == limit + harbor_job.ATLAS_TIMEOUT_MARGIN_SEC  # Harbor's is longer
    for effort in ("none", "low", "medium"):
        (agent,) = harbor_job.job_config(data, [spec], job_name=f"local-{effort}", effort=effort)["agents"]
        assert agent["kwargs"]["reasoning_effort"] == effort
    with pytest.raises(ValueError, match="not 'high'"):
        harbor_job.job_config(data, [spec], job_name="local-high", effort="high")
    routed = [
        s
        for s in harbor_job.roster(REPO / "configs" / "models" / "bench.yaml")
        if s.model == "qwen/qwen3.8-27b"
    ]
    with pytest.raises(ValueError, match="effort 'none' is the vllm provider's only, not openrouter's"):
        harbor_job.job_config(data, routed, job_name="a", effort="none")


def test_the_local_models_limit_follows_the_cap_and_only_it_gets_one(tmp_path):
    pytest.importorskip("harbor")
    (spec,) = harbor_job.roster(REPO / "configs" / "models" / "bench_local.yaml")
    routed = [
        s
        for s in harbor_job.roster(REPO / "configs" / "models" / "bench.yaml")
        if s.model == "qwen/qwen3.8-27b"
    ]
    data = tmp_path / "data"
    data.mkdir()
    config = harbor_job.job_config(data, [spec, *routed], job_name="both", max_tokens=32000)
    local, remote = config["agents"]
    assert local["kwargs"] == {"reasoning_effort": "xhigh", "max_tokens": 32000, "timeout_sec": 4467}
    assert remote == {
        "name": "p2c-single-shot",
        "import_path": harbor_job.AGENT,
        "model_name": "openrouter/qwen/qwen3.8-27b",
        "kwargs": {"reasoning_effort": "high", "max_tokens": 32000},
    }  # as before: no limit of ours, the task's timeout
    assert config["override_error_policy"]["SolverTimeLimit"] == harbor_job.NOT_A_SCORE
    remote_only = harbor_job.job_config(data, routed, job_name="remote")
    assert "SolverTimeLimit" not in remote_only["override_error_policy"]


def test_a_single_shot_job_runs_no_more_trials_than_the_agent_has_threads(tmp_path):
    pytest.importorskip("harbor")
    (spec,) = harbor_job.roster(REPO / "configs" / "models" / "bench_local.yaml")
    data = tmp_path / "data"
    data.mkdir()
    most = harbor_agent.SOLVER_THREADS
    assert harbor_job.job_config(data, [spec], job_name="a", n_concurrent=most)["n_concurrent_trials"] == most
    with pytest.raises(ValueError, match=f"use -n {most} or less"):
        harbor_job.job_config(data, [spec], job_name="a", n_concurrent=most + 1)


def test_a_controls_only_job_has_no_single_shot_limit_and_the_pool_keeps_spares(tmp_path):
    pytest.importorskip("harbor")
    data = tmp_path / "data"
    data.mkdir()
    config = harbor_job.job_config(data, [], job_name="c", controls=["oracle", "nop"], n_concurrent=300)
    assert config["n_concurrent_trials"] == 300  # no SingleShotAgent in it, as before
    workers = harbor_agent.SOLVER_POOL._max_workers
    assert workers == harbor_agent.SOLVER_THREADS + harbor_agent.SPARE_THREADS > harbor_agent.SOLVER_THREADS


def test_an_unlisted_local_model_is_reported_as_off_the_agents_rosters(tmp_path):
    pytest.importorskip("harbor")
    data = tmp_path / "data"
    data.mkdir()
    other = RoleSpec(provider="vllm", model="Qwen/Qwen3.8-32B", effort="xhigh", max_tokens=128000)
    with pytest.raises(ValueError, match="differs from what the agent will run"):
        harbor_job.job_config(data, [other], job_name="a")


def test_the_cli_writes_a_job_at_effort_none(tmp_path):
    pytest.importorskip("harbor")
    import yaml

    data = tmp_path / "data"
    data.mkdir()
    out = tmp_path / "job.yaml"
    roster = REPO / "configs" / "models" / "bench_local.yaml"
    argv = [
        str(out),
        "--dataset",
        str(data),
        "--roster",
        str(roster),
        "--effort",
        "none",
        "--job-name",
        "q-none",
    ]
    assert harbor_job.main(argv) == 0
    (agent,) = yaml.safe_load(out.read_text(encoding="utf-8"))["agents"]
    assert agent["kwargs"]["reasoning_effort"] == "none"


def test_the_local_roster_is_a_models_config_the_pipeline_takes():
    from test_config import compose_config

    cfg = compose_config("+experiment=eval", "models=bench_local", "eval.agents=[bench]")
    (spec,) = cfg.models.roles.bench
    assert (spec.provider, spec.model, spec.effort, spec.max_tokens) == ("vllm", MODEL, "xhigh", 128000)
    assert cfg.models.roles.judge.provider != "vllm"  # only the solver is local: the judges are as they were


# ── the agents ────────────────────────────────────────────────────────────────────────────────────


class Environment:
    def __init__(self):
        self.uploads = {}

    async def upload_file(self, source, target):
        self.uploads[target] = Path(source).read_text(encoding="utf-8")


def completion(text="{}"):
    return llm.Completion(
        text=text,
        parsed=None,
        refusal=False,
        refusal_category=None,
        model=MODEL,
        fallback_used=False,
        stop_reason="stop",
        input_tokens=100,
        output_tokens=40,
        cost_usd=0.0,
        latency_s=1.0,
    )


def test_the_single_shot_agent_bounds_the_call_and_runs_it_on_its_own_pool(tmp_path, monkeypatch):
    import asyncio
    import threading

    from harbor.models.agent.context import AgentContext

    seen = {}

    def fake_complete(spec, messages, **kwargs):
        seen.update(kwargs, thread=threading.current_thread().name, effort=spec.effort)
        return completion("the answer")

    monkeypatch.setattr(llm, "complete", fake_complete)
    agent = harbor_agent.SingleShotAgent(
        logs_dir=tmp_path, model_name=f"vllm/{MODEL}", reasoning_effort="none", timeout_sec=600
    )
    environment = Environment()
    asyncio.run(agent.run("the instruction", environment, AgentContext()))
    assert seen["timeout_s"] == 600 and seen["effort"] == "none" and seen["role"] == "solver"
    assert seen["thread"].startswith("single-shot")
    assert environment.uploads == {harbor_agent.ANSWER_PATH: "the answer"}

    seen.clear()
    unbounded = harbor_agent.SingleShotAgent(logs_dir=tmp_path, model_name=f"vllm/{MODEL}")
    asyncio.run(unbounded.run("the instruction", Environment(), AgentContext()))
    assert "timeout_s" not in seen  # unset: the call is what it always was


def test_a_call_past_its_limit_is_a_solver_time_limit_and_not_an_api_error(tmp_path, monkeypatch):
    import asyncio

    from harbor.agents.installed.base import ApiError
    from harbor.models.agent.context import AgentContext

    def timed_out(spec, messages, **kwargs):
        raise llm.LLMTimeout(
            "vllm Qwen/Qwen3.8-27B call for role 'solver' failed: no reply within timeout_s=600"
        )

    monkeypatch.setattr(llm, "complete", timed_out)
    agent = harbor_agent.SingleShotAgent(logs_dir=tmp_path, model_name=f"vllm/{MODEL}", timeout_sec=600)
    environment = Environment()
    with pytest.raises(harbor_agent.SolverTimeLimit, match="timeout_s=600") as raised:
        asyncio.run(agent.run("the instruction", environment, AgentContext()))
    assert not isinstance(raised.value, ApiError) and environment.uploads == {}


@pytest.mark.parametrize("effort", ["none", "low", "medium", "xhigh"])
def test_both_agents_take_every_local_effort_and_refuse_high(tmp_path, effort):
    from p2c_task_re.harbor_atlas_agent import AtlasOptions

    built = harbor_agent.SingleShotAgent(
        logs_dir=tmp_path, model_name=f"vllm/{MODEL}", reasoning_effort=effort
    )
    assert built.spec.effort == effort
    assert AtlasOptions.model_fields["reasoning_effort"].annotation == llm.SolverEffort | None
    with pytest.raises(ValueError, match="not 'high'"):
        harbor_agent.SingleShotAgent(logs_dir=tmp_path, model_name=f"vllm/{MODEL}", reasoning_effort="high")
