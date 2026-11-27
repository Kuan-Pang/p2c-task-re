"""Offline tests for the `tinker` provider: a Tinker-backed server of ours (rl_tinker/.../server.py), called
like the `vllm` provider (llm.py) and named `tinker/<served name>` to the Harbor agents (harbor_agent.py).
"""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from test_llm import FakeChat, use
from test_llm_vllm import local_reply

from p2c_task_re import harbor_agent, harbor_job, llm
from p2c_task_re.llm import Price, RoleSpec, complete

REPO = Path(__file__).resolve().parents[1]
QWEN = "Qwen/Qwen3.8-27B"
GLM = "zai-org/GLM-5.3-Flash"
RUN = "rr106-b1cutfull-qwen38-27b-med-lr1e-4-r32-g16x8-e3-20261126-215810"
TINKER = RoleSpec(provider="tinker", model=QWEN, effort="medium", price_per_mtok=Price(input=0.0, output=0.0))
MARKET = Price(input=0.425, output=2.55)


def test_the_effort_and_cap_go_to_the_server_as_they_are(monkeypatch):
    client = use(monkeypatch, "tinker", FakeChat(local_reply('{"answer": 1}', reasoning="thinking")))
    out = complete(TINKER, "Which arm?", role="solver")
    (kwargs,) = client.calls
    assert kwargs == {
        "model": QWEN,
        "messages": [{"role": "user", "content": "Which arm?"}],
        "max_tokens": 32000,
        "reasoning_effort": "medium",
    }  # no sampling parameters: the server samples as training did
    assert out.text == '{"answer": 1}' and out.input_tokens == 100 and out.output_tokens == 40


def test_an_empty_reply_is_the_models_answer_and_an_abort_is_a_failed_call(monkeypatch):
    use(monkeypatch, "tinker", FakeChat(local_reply("", reasoning="all of it thinking")))
    assert complete(TINKER, "hi", role="solver").text == ""
    reply = local_reply(None, reasoning="halfway")
    reply.choices[0].finish_reason = "abort"
    use(monkeypatch, "tinker", FakeChat(reply))
    with pytest.raises(llm.LLMError, match="finish_reason abort"):
        complete(TINKER, "hi", role="solver")


def test_a_tinker_model_takes_its_renderers_efforts_and_trained_weights_their_bases():
    for model, takes in llm.TINKER_EFFORTS.items():
        for effort in ("low", "medium", "high", "xhigh", "max"):
            for name in (model, f"{model}+{RUN}"):
                if effort in takes:
                    RoleSpec(provider="tinker", model=name, effort=effort)
                else:
                    with pytest.raises(ValidationError, match=f"takes effort .*not '{effort}'"):
                        RoleSpec(provider="tinker", model=name, effort=effort)
    assert llm.TINKER_EFFORTS[QWEN] == {"low", "medium", "xhigh"} and llm.TINKER_EFFORTS[GLM] == {
        "low",
        "high",
        "max",
    }
    RoleSpec(provider="tinker", model="other/model", effort="high")  # unlisted: left to its server
    with pytest.raises(ValidationError, match="effort 'none' is the vllm provider's only"):
        RoleSpec(provider="tinker", model="other/model", effort="none")


def test_the_client_reads_the_tinker_servers_address_and_key(monkeypatch):
    monkeypatch.setenv("P2C_TINKER_BASE_URL", "http://127.0.0.1:40001/v1")
    monkeypatch.setenv("P2C_TINKER_API_KEY", "test-placeholder")
    llm.get_client.cache_clear()
    try:
        client = llm.get_client("tinker")
        assert str(client.base_url).rstrip("/") == "http://127.0.0.1:40001/v1"
        assert client.timeout.read == llm.VLLM_TIMEOUT_S
        monkeypatch.delenv("P2C_TINKER_API_KEY")
        llm.get_client.cache_clear()
        with pytest.raises(RuntimeError, match="P2C_TINKER_BASE_URL and P2C_TINKER_API_KEY must both"):
            llm.get_client("tinker")
    finally:
        llm.get_client.cache_clear()


# ── Harbor ────────────────────────────────────────────────────────────────────────────────────────


def test_the_provider_prefix_picks_between_two_rosters_listing_one_model_id():
    tinker = harbor_agent.solver_spec(f"tinker/{QWEN}")
    assert tinker == RoleSpec(provider="tinker", model=QWEN, effort="medium", price_per_mtok=MARKET)
    assert harbor_agent.solver_spec(f"vllm/{QWEN}").provider == "vllm"  # bench_local.yaml, untouched
    assert harbor_agent.solver_spec(QWEN).provider == "vllm"  # no prefix: the first listing, as before
    assert harbor_agent.harbor_name(tinker) == f"tinker/{QWEN}"
    with pytest.raises(ValueError, match="serves Qwen/Qwen3.8-27B through vllm, not openrouter"):
        harbor_agent.solver_spec(f"openrouter/{QWEN}")


def test_trained_weights_take_their_base_entry():
    trained = harbor_agent.solver_spec(f"tinker/{QWEN}+{RUN}")
    assert trained == RoleSpec(
        provider="tinker", model=f"{QWEN}+{RUN}", effort="medium", price_per_mtok=MARKET
    )
    glm = harbor_agent.solver_spec(f"tinker/{GLM}+some-run", max_tokens=8000)
    assert (glm.effort, glm.max_tokens, glm.model) == ("high", 8000, f"{GLM}+some-run")
    # No base entry: the name alone, with no price, as for any unlisted model.
    unlisted = harbor_agent.solver_spec("tinker/other/model+run", "low")
    assert unlisted.price_per_mtok == Price() and unlisted.provider == "tinker"
    # The suffix means trained weights only under the tinker provider: elsewhere it is just an unlisted id.
    assert harbor_agent.solver_spec(f"vllm/{QWEN}+{RUN}", "low").price_per_mtok == Price()


def test_a_job_of_trained_weights_gets_a_local_time_limit_and_matches_the_agent(tmp_path):
    pytest.importorskip("harbor")
    data = tmp_path / "data"
    data.mkdir()
    entry = harbor_agent.solver_spec(f"tinker/{QWEN}+{RUN}").model_dump(mode="json")
    roster = tmp_path / "roster.yaml"
    roster.write_text(yaml.safe_dump({"roles": {"bench": [entry]}}))
    (spec,) = harbor_job.roster(roster)
    config = harbor_job.job_config(data, [spec], job_name="trained", effort="medium")
    (agent,) = config["agents"]
    limit = harbor_job.local_time_limit(32000)
    assert agent["model_name"] == f"tinker/{QWEN}+{RUN}"
    assert agent["kwargs"] == {"reasoning_effort": "medium", "timeout_sec": limit}
    assert agent["override_timeout_sec"] == limit + harbor_job.ATLAS_TIMEOUT_MARGIN_SEC
    assert config["override_error_policy"]["SolverTimeLimit"] == harbor_job.NOT_A_SCORE
    # An entry that disagrees with the base's (another price) is refused, as for any roster.
    entry["price_per_mtok"] = {"input": 1.0, "output": 1.0}
    roster.write_text(yaml.safe_dump({"roles": {"bench": [entry]}}))
    with pytest.raises(ValueError, match="differs from what the agent will run"):
        harbor_job.job_config(data, harbor_job.roster(roster), job_name="trained")


def test_the_tinker_roster_lists_the_two_base_models_at_the_runs_settings():
    specs = harbor_job.roster(REPO / "configs" / "models" / "bench_tinker.yaml")
    assert [(s.provider, s.model, s.effort, s.max_tokens) for s in specs] == [
        ("tinker", QWEN, "medium", 32000),
        ("tinker", GLM, "high", 32000),
    ]


def test_a_job_refuses_an_effort_the_tinker_model_lacks_and_tool_agents(tmp_path):
    pytest.importorskip("harbor")
    data = tmp_path / "data"
    data.mkdir()
    specs = harbor_job.roster(REPO / "configs" / "models" / "bench_tinker.yaml")
    with pytest.raises(ValidationError, match="takes effort low, medium, xhigh, not 'high'"):
        harbor_job.job_config(data, specs, job_name="x", effort="high")
    with pytest.raises(ValueError, match="takes no tools"):
        harbor_job.job_config(data, specs, job_name="x", atlas=object())


def test_the_local_vllm_and_tinker_qwen_are_two_models_of_one_job(tmp_path):
    pytest.importorskip("harbor")
    data = tmp_path / "data"
    data.mkdir()
    specs = [
        *harbor_job.roster(REPO / "configs" / "models" / "bench_local.yaml"),
        *harbor_job.roster(REPO / "configs" / "models" / "bench_tinker.yaml")[:1],
    ]
    names = [agent["model_name"] for agent in harbor_job.job_config(data, specs, job_name="both")["agents"]]
    assert names == [f"vllm/{QWEN}", f"tinker/{QWEN}"]
