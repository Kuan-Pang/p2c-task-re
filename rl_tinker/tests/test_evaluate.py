"""evaluate.py end to end with a stand-in sampler and grader: no Tinker call, no judge call."""

from __future__ import annotations

import json

import chz
import pytest
from conftest import HELD_OUT, MODEL, needs, tokenizer
from tinker_cookbook.completers import TokensWithLogprobs

from p2c_rl_tinker import env as env_module
from p2c_rl_tinker import evaluate
from p2c_rl_tinker.grader import Grade, GradeFailed

pytestmark = needs(HELD_OUT)


class FakeService:
    def __init__(self, **kwargs):
        FakeService.init_kwargs = kwargs

    async def create_sampling_client(self, **kwargs):
        FakeService.kwargs = kwargs
        return object()


class FakeCompleter:
    def __init__(self, sampling, max_tokens, temperature):
        self.max_tokens = max_tokens

    async def __call__(self, model_input, stop, *, max_tokens=None):
        toks = tokenizer().encode('t</think>{"answer": {}}<|im_end|>', add_special_tokens=False)
        return TokensWithLogprobs(tokens=toks, maybe_logprobs=[0.0] * len(toks))


class FakeGrader:
    """Task i gets reward i/100 on every rollout; the first task's grades all fail, one rollout of the second
    task fails."""

    def __init__(self):
        self.calls: dict[str, int] = {}
        self.spent_usd, self.unrecorded = 0.0, 0

    async def grade(self, task, answer):
        n = self.calls[task.name] = self.calls.get(task.name, 0) + 1
        names = sorted(t.name for t in FakeGrader.tasks)
        i = names.index(task.name)
        if i == 0 or (i == 1 and n == 1):
            raise GradeFailed("judge down")
        self.spent_usd += 0.1
        return Grade(i / 100, 1.0, 0.5, 1.0, 0.0, False, 0.1, 1.0, 1, 0.1, "/tmp/x")


async def test_the_eval_writes_rollouts_and_a_summary(tmp_path, monkeypatch):
    from p2c_rl_tinker.tasks import load_tasks

    FakeGrader.tasks = load_tasks(HELD_OUT)
    grader = FakeGrader()
    monkeypatch.setattr(evaluate.tinker, "ServiceClient", FakeService)
    monkeypatch.setattr(evaluate, "TinkerTokenCompleter", FakeCompleter)
    monkeypatch.setattr(env_module, "get_grader", lambda config: grader)
    monkeypatch.setattr(evaluate, "get_grader", lambda config: grader)
    monkeypatch.setattr(evaluate, "REPO", tmp_path)
    cfg = (
        chz.Blueprint(evaluate.EvalConfig)
        .apply(
            {
                "out": "t",
                "samples": 3,
                "model_path": "tinker://x/sampler_weights/final",
                "dataset": str(HELD_OUT),
            }
        )
        .make()
    )
    summary = await evaluate.evaluate(cfg)
    assert FakeService.kwargs == {"model_path": "tinker://x/sampler_weights/final"}
    # the session is made in the training runs' project, or Tinker refuses their checkpoints
    assert FakeService.init_kwargs["project_id"] == evaluate.TINKER_PROJECT
    assert summary["tasks"] == 34 and len(summary["groups_skipped"]) == 1  # the all-failed task is skipped
    assert summary["rollouts_graded"] == 34 * 3 - 1 and summary["rollouts_ungraded"] == 1
    expected = sum(i / 100 for i in range(1, 35)) / 34
    assert summary["reward"] == pytest.approx(
        expected
    )  # the failed rollout neither counts nor shifts its task
    out = tmp_path / "outputs" / "rl" / "evals" / "t"
    rows = [json.loads(line) for line in (out / "rollouts.jsonl").read_text().splitlines()]
    assert len(rows) == 34 * 3 and all(r["sampled_tokens"] > 0 for r in rows)
    assert json.loads((out / "summary.json").read_text())["samples"] == 3
    with pytest.raises(SystemExit, match="already holds"):
        await evaluate.evaluate(cfg)


def test_the_base_model_is_the_default():
    cfg = chz.Blueprint(evaluate.EvalConfig).apply({"out": "b"}).make()
    assert cfg.model_path is None and cfg.samples == 16 and cfg.model_name == MODEL
    assert cfg.renderer_name == "qwen3_8_medium_reasoning" and cfg.max_tokens == 32000


@pytest.mark.parametrize(
    ("prefix", "expected"), [(None, "final_eval/k16"), ("eval_step9/k16", "eval_step9/k16")]
)
@pytest.mark.parametrize("checkpoint_step", [None, 9])
def test_the_summary_goes_to_the_training_runs_wandb_run(
    tmp_path, monkeypatch, prefix, expected, checkpoint_step
):
    import sys
    import types

    folder = tmp_path / "outputs" / "rl" / "run"
    folder.mkdir(parents=True)
    (folder / "p2c_wandb_run.json").write_text(json.dumps({"project": "p", "entity": "e", "id": "abc"}))
    logged = {}
    history = []

    class Run:
        url = "https://wandb/run/abc"
        summary = types.SimpleNamespace(update=lambda d: logged.update(d))

        def define_metric(self, name, **kwargs):
            pass

        def log(self, values):
            history.append(values)

        def finish(self):
            logged["finished"] = True

    def init(**kwargs):
        logged["init"] = kwargs
        return Run()

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init))
    monkeypatch.setattr(evaluate, "REPO", tmp_path)
    summary = {
        "samples": 16,
        "reward": 0.4,
        "core": 0.6,
        "rationale": 0.2,
        "passed": 0.1,
        "tasks": 35,
        "rollouts_graded": 560,
        "judge_usd": 90.0,
        "model_path": "tinker://x",
        "dataset": "d",
    }
    assert evaluate.log_to_wandb("run", summary, prefix, checkpoint_step=checkpoint_step) == Run.url
    assert logged["init"] == {"project": "p", "entity": "e", "id": "abc", "resume": "must"}
    assert logged[f"{expected}/reward"] == 0.4 and logged[f"{expected}/model_path"] == "tinker://x"
    assert all(k.startswith(expected) for k in logged if k not in ("init", "finished")) and logged["finished"]
    if checkpoint_step is None:
        assert history == []
    else:
        assert history[0]["checkpoint_step"] == 9
        assert history[0][f"{prefix or 'standalone_k16'}/reward"] == 0.4
