"""env.py: the prompt the renderer builds, the answer taken from a sampled reply, the reward of a group with a
failed grade, and the epoch layout. No Tinker call, no judge call."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from conftest import HELD_OUT, MODEL, TRAIN, needs, tokenizer
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.data_processing import compute_advantages
from tinker_cookbook.rl.types import PARSE_ERROR_MASKED_METRIC_KEY, TrajectoryGroup
from tinker_cookbook.utils.misc_utils import all_same

from p2c_rl_tinker.env import P2CDatasetBuilder, P2CEnv, P2CGroupBuilder, _renderer, answer_text, epoch_order
from p2c_rl_tinker.grader import Grade, GradeFailed, GraderConfig
from p2c_rl_tinker.tasks import Task, load_tasks


def enc(text: str) -> list[int]:
    return tokenizer().encode(text, add_special_tokens=False)


# ---- the answer: vLLM's qwen3 `content`


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ('thinking\n</think>\n\n{"answer": {"x": 1}}<|im_end|>', '\n\n{"answer": {"x": 1}}'),
        ('t\n</think>\n\n```json\n{"answer": {}}\n```<|im_end|>', '\n\n```json\n{"answer": {}}\n```'),
        ("still thinking when the cap came", ""),  # cut off in its thinking: no answer
        ('{"answer": {"x": 1}}<|im_end|>', ""),  # no </think>: all of it is reasoning to the parser
        ('t</think>\n</think>{"answer": {}}<|im_end|>', '\n{"answer": {}}'),  # a repeated </think> is dropped
        ('t</think>{"answer": {"x": 1}, "rati', '{"answer": {"x": 1}, "rati'),  # cut off in the answer
        ('t</think>\n{"answer": {}}\n</think><|im_end|>', '\n{"answer": {}}\n'),  # a later </think> too
        ('t</think>{"answer": {}}<|im_start|>', '{"answer": {}}'),  # special tokens' text is removed
        ('t</think>{"answer": {}}<|endoftext|>more text', '{"answer": {}}'),  # the server stops at either end
        (
            't <tool_call> x </think>{"answer": {}}<|im_end|>',
            "",
        ),  # a tool call ends the reasoning: no content
        ('t</think>{"answer": {"a": "<function=f>"}}<|im_end|>', '{"answer": {"a": "'),  # cut at tool markup
    ],
)
def test_the_answer_is_what_follows_the_first_think_end(reply, answer):
    assert answer_text(tokenizer(), enc(reply)) == answer


# ---- the prompt: the server's chat template, token for token


@needs(HELD_OUT)
@pytest.mark.parametrize("effort", ["low", "medium", "xhigh"])
def test_the_rendered_prompt_is_the_chat_templates(effort):
    renderer = _renderer(f"qwen3_8_{effort}_reasoning", MODEL)
    tok = renderer.tokenizer
    for task in load_tasks(HELD_OUT)[:8]:
        messages = [{"role": "user", "content": task.prompt}]
        ours = renderer.build_generation_prompt(messages).to_ints()
        templated = tok.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, reasoning_effort=effort
        )
        assert ours == tok.encode(templated, add_special_tokens=False), task.name


# ---- the env and the group, with a stand-in grader


class StubGrader:
    def __init__(self, rewards):
        self.rewards = list(rewards)
        self.answers: list[str] = []
        self.spent_usd = 0.0

    async def grade(self, task, answer):
        self.answers.append(answer)
        reward = self.rewards.pop(0)
        if reward is None:
            raise GradeFailed("judge down")
        return Grade(reward, 1.0, reward, 1.0, 0.0, False, 0.1, 1.0, 1, 0.5, "/tmp/x")


TASK = Task(name="t-f2-01", folder=Path("/nowhere"), family="F2", paper_id="p", prompt="Question?")


async def run_group(rewards):
    renderer = _renderer("qwen3_8_medium_reasoning", MODEL)
    grader = StubGrader(rewards)
    envs = [P2CEnv(TASK, renderer, grader) for _ in rewards]
    results = []
    for env in envs:
        prompt, stop = await env.initial_observation()
        assert stop == renderer.get_stop_sequences()
        results.append(
            await env.step(enc('t</think>{"answer": {}}<|im_end|>'), extra={"stop_reason": "stop"})
        )
    builder = P2CGroupBuilder(TASK, len(rewards), MODEL, "qwen3_8_medium_reasoning", GraderConfig("/tmp/w"))
    finals = await builder.compute_group_rewards([None] * len(envs), envs)
    return envs, results, finals, grader


async def test_the_env_grades_the_answer_and_reports_its_parts():
    envs, results, finals, grader = await run_group([0.25, 0.75])
    assert grader.answers == ['{"answer": {}}'] * 2
    assert [r.reward for r in results] == [0.25, 0.75] and all(r.episode_done for r in results)
    assert results[0].metrics["rationale"] == 0.25 and results[0].metrics["grade_failed"] == 0.0
    assert results[0].metrics["stop/completed"] == 1.0
    assert finals == [(0.0, {}), (0.0, {})]


async def test_a_failed_grade_is_left_out_of_its_group():
    envs, results, finals, _ = await run_group([0.2, None, 0.6])
    failed = results[1]
    assert failed.reward == 0.0 and failed.metrics["grade_failed"] == 1.0
    assert failed.metrics[PARSE_ERROR_MASKED_METRIC_KEY] == 1.0  # its tokens get no loss
    totals = [r.reward + f for r, (f, _) in zip(results, finals, strict=True)]
    assert totals == pytest.approx([0.2, 0.4, 0.6])  # the failed one gets the graded mean
    # so the graded rollouts' advantages are what they would be without it
    group = TrajectoryGroup(trajectories_G=[], final_rewards_G=[], metrics_G=[])
    group.get_total_rewards = lambda: totals  # type: ignore[method-assign]
    (adv,) = compute_advantages([group])
    assert adv.tolist() == pytest.approx([-0.2, 0.0, 0.2])


async def test_a_group_whose_every_grade_failed_is_skipped_not_scored_zero():
    with pytest.raises(AllTrajectoriesFailedError):
        await run_group([None, None])


async def test_the_fill_is_exactly_the_shared_reward_so_the_group_stays_constant():
    for value, n in [(0.1, 3), (0.73, 7)]:  # sum/n is off by one ulp for these
        _, results, finals, _ = await run_group([value] * n + [None])
        totals = [r.reward + f for r, (f, _) in zip(results, finals, strict=True)]
        assert all_same(totals), (value, n)


async def test_the_env_stops_on_both_end_tokens_and_bounds_sampling_only():
    renderer = _renderer("qwen3_8_medium_reasoning", MODEL)
    builder = P2CGroupBuilder(TASK, 2, MODEL, "qwen3_8_medium_reasoning", GraderConfig("/tmp/w"))
    envs = await builder.make_envs()
    _, stop = await envs[0].initial_observation()
    tok = renderer.tokenizer
    assert stop == [
        tok.encode("<|im_end|>", add_special_tokens=False)[0],
        tok.encode("<|endoftext|>", add_special_tokens=False)[0],
    ]
    assert envs[0].rollout_limits.sampling_turn_timeout_seconds == 3600.0
    assert envs[0].rollout_limits.max_sampled_tokens is None and envs[0].rollout_limits.max_turns is None


async def test_a_cut_off_reply_is_marked():
    renderer = _renderer("qwen3_8_medium_reasoning", MODEL)
    grader = StubGrader([0.0])
    env = P2CEnv(TASK, renderer, grader)
    result = await env.step(enc("thinking that never ends"), extra={"stop_reason": "length"})
    assert grader.answers == [""] and result.metrics["cut_off"] == 1.0 and result.metrics["no_answer"] == 1.0
    assert result.metrics["stop/max_tokens"] == 1.0


# ---- the epochs


def fake_tasks(n: int) -> list[Task]:
    return [Task(f"t{i}", Path("/x"), "F1", f"p{i}", "q") for i in range(n)]


@pytest.mark.parametrize(("n", "batch", "epochs"), [(106, 8, 2), (106, 16, 2), (10, 4, 3), (35, 8, 1)])
def test_each_pass_is_a_permutation_and_no_batch_repeats_a_task(n, batch, epochs):
    tasks = fake_tasks(n)
    order = epoch_order(tasks, epochs, seed=0, batch_size=batch)
    assert len(order) == n * epochs
    for e in range(epochs):
        assert sorted(t.name for t in order[e * n : (e + 1) * n]) == sorted(t.name for t in tasks)
    for start in range(0, len(order), batch):
        names = [t.name for t in order[start : start + batch]]
        assert len(names) == len(set(names))
    assert order == epoch_order(tasks, epochs, seed=0, batch_size=batch)  # deterministic
    if epochs > 1:
        assert order[:n] != order[n : 2 * n]  # each pass its own shuffle


@needs(TRAIN)
@needs(HELD_OUT)
async def test_the_builder_lays_out_27_steps_and_the_held_out_set(tmp_path):
    builder = P2CDatasetBuilder(dataset=str(TRAIN), work_dir=str(tmp_path), test_dataset=str(HELD_OUT))
    train, test = await builder()
    assert len(train) == 27 and len(train.get_batch(26)) == 4
    groups = [b for i in range(len(train)) for b in train.get_batch(i)]
    assert Counter(b.task.name for b in groups) == Counter({t.name: 2 for t in load_tasks(TRAIN)})
    assert all(b.group_size == 8 for b in groups)
    held = [b for i in range(len(test)) for b in test.get_batch(i)]
    assert len(held) == 35 and all(b.group_size == 4 for b in held)


@needs(TRAIN)
async def test_a_test_set_that_overlaps_the_training_set_is_refused(tmp_path):
    builder = P2CDatasetBuilder(dataset=str(TRAIN), work_dir=str(tmp_path), test_dataset=str(TRAIN))
    with pytest.raises(ValueError, match="shares"):
        await builder()


def test_the_group_builder_pickles():
    import pickle

    builder = P2CGroupBuilder(TASK, 8, MODEL, "qwen3_8_medium_reasoning", GraderConfig("/tmp/w"))
    assert pickle.loads(pickle.dumps(builder)) == builder
