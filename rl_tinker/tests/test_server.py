"""server.py and harbor_eval.py with a stand-in sampler: no Tinker call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from conftest import MODEL, tokenizer
from fastapi.testclient import TestClient

from p2c_rl_tinker import env as env_module
from p2c_rl_tinker import harbor_eval, server

KEY = "test-key"


class FakeSampling:
    """Returns `reply` (text, tokenized with the model's tokenizer) and records each request."""

    def __init__(self, reply: str, stop_reason: str = "stop"):
        self.reply, self.stop_reason, self.calls = reply, stop_reason, []

    async def sample(self, *, prompt, num_samples, sampling_params):
        self.calls.append((prompt, num_samples, sampling_params))
        tokens = tokenizer().encode(self.reply, add_special_tokens=False)
        return SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens, stop_reason=self.stop_reason)])


def client_with(sampling: FakeSampling, served: str = MODEL) -> tuple[TestClient, server.TinkerServer]:
    tokenizer()  # skips the test when the tokenizer cannot be loaded
    srv = server.TinkerServer(MODEL, served, None, 32000)

    async def start():
        srv.sampling = sampling

    srv.start = start
    return TestClient(server.make_app(srv, KEY)), srv


def ask(client: TestClient, body: dict, key: str = KEY):
    return client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})


def test_a_reply_is_split_and_counted_as_the_rl_environment_reads_it():
    sampling = FakeSampling('weigh the arms</think>\n\n{"answer": {"x": 1}}<|im_end|>')
    client, _ = client_with(sampling)
    with client:
        reply = ask(
            client,
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Q?"}],
                "reasoning_effort": "medium",
                "max_tokens": 900,
            },
        ).json()
    message = reply["choices"][0]["message"]
    tokens = tokenizer().encode(
        'weigh the arms</think>\n\n{"answer": {"x": 1}}<|im_end|>', add_special_tokens=False
    )
    assert message["content"] == env_module.answer_text(tokenizer(), tokens)  # what training graded
    assert json.loads(message["content"]) == {"answer": {"x": 1}}
    assert message["reasoning"] == "weigh the arms"
    assert reply["choices"][0]["finish_reason"] == "stop"
    ((prompt, n, params),) = sampling.calls
    renderer = env_module._renderer("qwen3_8_medium_reasoning", MODEL)
    expected = renderer.build_generation_prompt([{"role": "user", "content": "Q?"}])
    assert prompt.to_ints() == expected.to_ints()  # the renderer the run trained with at that effort
    assert reply["usage"] == {
        "prompt_tokens": expected.length,
        "completion_tokens": len(tokens),
        "total_tokens": expected.length + len(tokens),
    }
    assert n == 1 and params.max_tokens == 900 and params.temperature == 1.0
    assert (params.top_p, params.top_k) == (1.0, -1)  # Tinker's defaults, as training sampled
    assert list(params.stop) == list(env_module._stop_tokens("qwen3_8_medium_reasoning", MODEL))


def test_a_reply_without_the_end_of_thinking_is_all_reasoning_and_cut_off_says_length():
    client, _ = client_with(FakeSampling("still thinking about the arms", stop_reason="length"))
    with client:
        reply = ask(
            client,
            {"model": MODEL, "messages": [{"role": "user", "content": "Q?"}], "reasoning_effort": "low"},
        ).json()
    choice = reply["choices"][0]
    assert choice["message"]["content"] == "" and choice["finish_reason"] == "length"
    assert choice["message"]["reasoning"] == "still thinking about the arms"


def test_no_effort_is_the_models_default_and_the_cap_is_the_servers():
    sampling = FakeSampling("t</think>a<|im_end|>")
    client, _ = client_with(sampling)
    with client:
        ask(client, {"model": MODEL, "messages": [{"role": "user", "content": "Q?"}], "max_tokens": 10**6})
    ((prompt, _, params),) = sampling.calls
    xhigh = env_module._renderer("qwen3_8_xhigh_reasoning", MODEL)
    assert prompt.to_ints() == xhigh.build_generation_prompt([{"role": "user", "content": "Q?"}]).to_ints()
    assert params.max_tokens == 32000


@pytest.mark.parametrize(
    ("body", "status", "match"),
    [
        ({"reasoning_effort": "high"}, 400, "takes reasoning_effort low, medium, xhigh, not 'high'"),
        ({"tools": [{"type": "function"}]}, 400, "tools are not supported"),
        ({"response_format": {"type": "json_schema"}}, 400, "response_format"),
        ({"n": 2}, 400, "n must be 1"),
        ({"stream": True}, 400, "stream"),
        ({"model": "other/model"}, 404, "serves 'Qwen/Qwen3.8-27B', not 'other/model'"),
        ({"messages": [{"role": "tool", "content": "x"}]}, 400, "role 'tool'"),
        ({"messages": ["hi"]}, 400, "each message must be an object"),
        ({"messages": [{"role": "user", "content": ["hi"]}]}, 400, "only text content"),
        ({"temperature": "hot"}, 400, "bad sampling parameters"),
        ({"top_k": "many"}, 400, "bad sampling parameters"),
    ],
)
def test_what_the_server_does_not_do_is_refused_before_any_sampling(body, status, match):
    sampling = FakeSampling("t</think>a")
    client, _ = client_with(sampling)
    with client:
        response = ask(client, {"model": MODEL, "messages": [{"role": "user", "content": "Q?"}]} | body)
    assert response.status_code == status and match in response.json()["error"]["message"]
    assert sampling.calls == []


def test_a_wrong_key_is_refused_and_health_needs_none():
    client, _ = client_with(FakeSampling("t</think>a"))
    with client:
        assert (
            ask(
                client, {"model": MODEL, "messages": [{"role": "user", "content": "Q?"}]}, key="no"
            ).status_code
            == 401
        )
        assert client.get("/health").json() == {"ok": True, "model": MODEL, "served": 0}
        assert client.get("/v1/models").status_code == 401


def test_a_tinker_error_is_a_502_the_client_retries():
    class Broken(FakeSampling):
        async def sample(self, **kwargs):
            raise RuntimeError("sampler gone")

    client, _ = client_with(Broken(""))
    with client:
        response = ask(client, {"model": MODEL, "messages": [{"role": "user", "content": "Q?"}]})
    assert response.status_code == 502 and "sampler gone" in response.json()["error"]["message"]


def test_only_models_with_renderers_are_served():
    assert server.renderers_for("zai-org/GLM-5.3-Flash:peft:262144")[1] == "max"
    with pytest.raises(SystemExit, match="no renderers"):
        server.renderers_for("meta-llama/Llama-3.1-8B")


# ── harbor_eval ───────────────────────────────────────────────────────────────────────────────────


def make_run(root, name, model="Qwen/Qwen3.8-27B", renderer="qwen3_8_medium_reasoning", project="proj-1"):
    folder = root / name
    folder.mkdir(parents=True)
    cli = {"model_name": model, "renderer_name": renderer, "tinker_project_id": project}
    (folder / "p2c_config.json").write_text(json.dumps({"cli": cli}))
    rows = [
        {"name": "000009", "sampler_path": "tinker://x/sampler_weights/000009"},
        {"name": "000010", "state_path": "tinker://x/weights/000010"},
        {"name": "final", "sampler_path": "tinker://x/sampler_weights/final"},
    ]
    (folder / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_a_runs_weights_name_model_effort_and_project_come_from_its_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor_eval, "RUNS", tmp_path)
    make_run(tmp_path, "run-a")
    make_run(tmp_path, "run-g", "zai-org/GLM-5.3-Flash:peft:262144", "glm5_3_high_reasoning", None)
    data = "outputs/datasets/m1_bench_defs_rewardkit_b1_cut_full"
    assert harbor_eval.resolve(data, 16, run="run-a") == {
        "TINKER_MODEL": "Qwen/Qwen3.8-27B",
        "SERVED_NAME": "Qwen/Qwen3.8-27B+run-a",
        "MODEL_PATH": "tinker://x/sampler_weights/final",
        "TINKER_PROJECT_ID": "proj-1",
        "EFFORT": "medium",
        "JOB_NAME": "m1-bench-defs-b1-cut-full-tinker-run-a-k16",
    }
    glm = harbor_eval.resolve(data, 4, run="run-g", checkpoint="000009")
    assert glm["SERVED_NAME"] == "zai-org/GLM-5.3-Flash+run-g-000009" and glm["EFFORT"] == "high"
    assert glm["TINKER_PROJECT_ID"] == ""  # the run named none: the organization's default project
    with pytest.raises(SystemExit, match="no sampler weights named '000010'"):
        harbor_eval.resolve(data, 16, run="run-a", checkpoint="000010")  # a state-only checkpoint
    with pytest.raises(SystemExit, match="--effort is for base weights"):
        harbor_eval.resolve(data, 16, run="run-a", effort="low")


def test_base_weights_have_one_job_per_model_effort_dataset_and_k():
    base = harbor_eval.resolve(
        "outputs/datasets/m1_bench_defs_rewardkit_b1_cut_full", 16, model="zai-org/GLM-5.3-Flash"
    )
    assert base["TINKER_MODEL"] == "zai-org/GLM-5.3-Flash:peft:262144"
    assert base["SERVED_NAME"] == "zai-org/GLM-5.3-Flash" and base["MODEL_PATH"] == ""
    assert base["JOB_NAME"] == "m1-bench-defs-b1-cut-full-tinker-glm53flash-high-base-k16"
    low = harbor_eval.resolve("x/m1_bench_defs_rewardkit_b1", 4, model="Qwen/Qwen3.8-27B", effort="low")
    assert low["JOB_NAME"] == "m1-bench-defs-b1-tinker-qwen38-27b-low-base-k4"
    with pytest.raises(SystemExit, match="exactly one of"):
        harbor_eval.resolve("x", 1)


def test_base_of_a_run_is_the_base_job_it_compares_with(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(harbor_eval, "RUNS", tmp_path)
    make_run(tmp_path, "run-l", renderer="qwen3_8_low_reasoning")
    assert (
        harbor_eval.main(["--dataset", "d/m1_bench_defs_rewardkit_b1", "-k", "16", "--base-of", "run-l"]) == 0
    )
    printed = capsys.readouterr().out
    assert "JOB_NAME=m1-bench-defs-b1-tinker-qwen38-27b-low-base-k16" in printed and "EFFORT=low" in printed
