"""The single-turn RL environment: one task's prompt, one sampled reply, the reply graded by test.sh.

    builder = P2CDatasetBuilder(dataset="outputs/datasets/m1_atlas_rr106_defs_rewardkit", work_dir=...)
    train, test = await builder()          # RLDatasets of P2CGroupBuilder, one group (8 rollouts) per task

What the model is shown and what is graded match an evaluation by the single-shot agent on our vLLM server:

- **Prompt:** the instruction without its canary line, the only user message, rendered by the Qwen3.8
  renderer (`qwen3_8_medium_reasoning` adds no system sentence, as the server's chat template does at effort
  medium).
- **Answer:** what the server would return as `content`. vLLM's qwen3 reasoning parser starts in reasoning
  and switches to content at the first `</think>`, so `answer_text` keeps what follows the first `</think>`,
  and nothing when there is none (a reply cut off in its thinking). That text is written verbatim as
  answer.json, as the agent does with `content`.
- **Reward:** the grader's `reward` (grader.py). A rollout whose grading failed after every retry is left out
  of its group: its tokens are masked from the loss, and its reward is set to the mean of the group's graded
  rewards, so the others' advantages are what they would be without it.

Epochs: `P2CDatasetBuilder` lays out `epochs` passes over the tasks, each shuffled with its own seed, as one
sequence of batches (run it with the trainer's num_epochs=1); the cookbook's num_epochs replays one order.
"""

from __future__ import annotations

import functools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.rollout_limits import RolloutLimits
from tinker_cookbook.rl.types import (
    PARSE_ERROR_MASKED_METRIC_KEY,
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    Trajectory,
)
from tinker_cookbook.tokenizer_utils import Tokenizer, get_tokenizer

from p2c_rl_tinker.grader import GradeFailed, Grader, GraderConfig, VerifierBackend
from p2c_rl_tinker.tasks import Task, load_tasks

THINK_END = "</think>"
# Tokens that end a reply (generation_config.json's eos_token_id, which the vLLM server stops on).
END_TOKENS = ("<|im_end|>", "<|endoftext|>")
# Tool-call markup: vLLM's qwen3 parser (with the server's qwen3_coder tool parser) ends the reasoning at a
# <tool_call> and cuts the content at either, even when the request has no tools.
TOOL_MARKUP = ("<tool_call>", "<function=")


def answer_text(tokenizer: Tokenizer, action: Sequence[int]) -> str:
    """What vLLM's qwen3 parser returns as `content` for the sampled reply, which is what the single-shot
    agent saves as answer.json:

    - the text after the first `</think>`, or "" when there is none (all of it is reasoning) or when a
      `<tool_call>` comes before it;
    - cut at the first end token (the server stops there) and at the first tool-call markup;
    - with every later `</think>` and every special token's text removed.
    """
    text = tokenizer.decode(list(action), skip_special_tokens=False)
    if THINK_END not in text:
        return ""
    reasoning, content = text.split(THINK_END, 1)
    if "<tool_call>" in reasoning:
        return ""
    for end in (*END_TOKENS, *TOOL_MARKUP):
        content = content.split(end, 1)[0]
    content = content.replace(THINK_END, "")
    for special in getattr(tokenizer, "all_special_tokens", None) or ():
        if special:
            content = content.replace(special, "")
    return content


def has_tool_markup(tokenizer: Tokenizer, action: Sequence[int]) -> bool:
    text = tokenizer.decode(list(action), skip_special_tokens=False)
    return any(markup in text for markup in TOOL_MARKUP)


@functools.cache
def _tokenizer(model_name: str) -> Tokenizer:
    return get_tokenizer(model_name)


@functools.cache
def _renderer(renderer_name: str, model_name: str) -> renderers.Renderer:
    return renderers.get_renderer(renderer_name, _tokenizer(model_name))


@functools.cache
def _stop_tokens(renderer_name: str, model_name: str) -> tuple[int | str, ...]:
    """The renderer's stop sequences plus every end token the server stops on (Tinker's sampler stops only
    on the list it is given)."""
    renderer = _renderer(renderer_name, model_name)
    stops = list(renderer.get_stop_sequences())
    if all(isinstance(s, int) for s in stops):
        for end in END_TOKENS:
            ids = renderer.tokenizer.encode(end, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in stops:
                stops.append(ids[0])
    return tuple(stops)


_GRADERS: dict[GraderConfig, Grader] = {}


def get_grader(config: GraderConfig) -> Grader:
    """One Grader per config in the process, so that its semaphore bounds every rollout's grading."""
    if config not in _GRADERS:
        _GRADERS[config] = Grader(config)
    return _GRADERS[config]


class P2CEnv(Env):
    """One rollout of one task."""

    def __init__(
        self,
        task: Task,
        renderer: renderers.Renderer,
        grader: Grader,
        stop: Sequence[int | str] | None = None,
        sampling_timeout_s: float | None = 3600.0,
    ):
        self.task = task
        self.renderer = renderer
        self.grader = grader
        self.stop = list(stop) if stop is not None else list(renderer.get_stop_sequences())
        # Bounds the sampling call only (it raises, and RetryOnFailure samples again); grading has its own
        # bounds (grader attempts x timeout), and a whole-rollout timeout would also count the wait for a
        # grading slot.
        self.rollout_limits = RolloutLimits(sampling_turn_timeout_seconds=sampling_timeout_s)
        self.graded = False  # set by step(); False when grading failed (the rollout is left out)
        self.reward = 0.0

    @property
    def stop_condition(self) -> StopCondition:
        return list(self.stop)

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        prompt = self.renderer.build_generation_prompt([{"role": "user", "content": self.task.prompt}])
        return prompt, self.stop_condition

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        cut_off = (extra or {}).get("stop_reason") == "length"
        answer = answer_text(self.renderer.tokenizer, action)
        metrics: Metrics = {
            "sampled_tokens": len(action),
            "cut_off": float(cut_off),
            "no_answer": float(not answer.strip()),
            "answer_words": len(answer.split()),
            "tool_markup": float(has_tool_markup(self.renderer.tokenizer, action)),
            ("stop/max_tokens" if cut_off else "stop/completed"): 1.0,
        }
        logs: dict[str, str | int | float] = {"task": self.task.name}
        try:
            grade = await self.grader.grade(self.task, answer)
        except GradeFailed as exc:
            metrics |= {"grade_failed": 1.0, PARSE_ERROR_MASKED_METRIC_KEY: 1.0}
            logs["grade_error"] = str(exc)[-500:]
            return self._done(0.0, metrics, logs)
        self.graded, self.reward = True, grade.reward
        metrics |= {
            "grade_failed": 0.0,
            "core": grade.core,
            "rationale": grade.rationale,
            "valid_answer": grade.valid_answer,
            "passed": grade.passed,
            "gated": float(grade.gated),
            "judge_usd": grade.judge_usd,
            "grade_s": grade.seconds,
            "grade_attempts": grade.attempts,
            "judge_total_usd": self.grader.spent_usd,  # the judge spend so far (~ at the step end)
        }
        if grade.within_word_cap is not None:
            metrics["within_word_cap"] = grade.within_word_cap
        logs["grade_folder"] = grade.folder
        return self._done(grade.reward, metrics, logs)

    def _done(self, reward: float, metrics: Metrics, logs: dict) -> StepResult:
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
            logs=logs,
        )


@dataclass(frozen=True)
class P2CGroupBuilder(EnvGroupBuilder):
    """`group_size` rollouts of one task. Picklable: the renderer and grader are made in make_envs."""

    task: Task
    group_size: int
    model_name: str
    renderer_name: str
    grader: GraderConfig

    async def make_envs(self) -> Sequence[Env]:
        renderer = _renderer(self.renderer_name, self.model_name)
        grader = get_grader(self.grader)
        stop = _stop_tokens(self.renderer_name, self.model_name)
        return [P2CEnv(self.task, renderer, grader, stop) for _ in range(self.group_size)]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        """0 for a graded rollout (its reward came from step); for one whose grading failed, the mean of the
        graded rewards, so that it moves neither the group mean nor anyone's advantage (exactly the shared
        value when they are all equal, so that the constant-group filter still drops the group). A group with
        no graded rollout raises: the trainer and the evaluator then skip it rather than score it 0."""
        graded = [env.reward for env in env_group if isinstance(env, P2CEnv) and env.graded]
        if not graded:
            raise AllTrajectoriesFailedError(f"{self.task.name}: no rollout of {len(env_group)} was graded")
        fill = graded[0] if all(r == graded[0] for r in graded) else math.fsum(graded) / len(graded)
        return [
            (0.0, {}) if isinstance(env, P2CEnv) and env.graded else (fill, {"group_fill": 1.0})
            for env in env_group
        ]

    def logging_tags(self) -> list[str]:
        return ["p2c", self.task.family]


class P2CDataset(RLDataset):
    """Batches of group builders, in order; the last batch may be short."""

    def __init__(self, builders: Sequence[P2CGroupBuilder], batch_size: int):
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, not {batch_size}")
        self.builders = list(builders)
        self.batch_size = batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        if not 0 <= index < len(self):
            raise IndexError(f"batch {index} of {len(self)}")
        return self.builders[index * self.batch_size : (index + 1) * self.batch_size]

    def __len__(self) -> int:
        return math.ceil(len(self.builders) / self.batch_size)


def epoch_order(tasks: Sequence[Task], epochs: int, seed: int, batch_size: int) -> list[Task]:
    """`epochs` passes over `tasks`, each its own shuffle (seed `seed`, pass e uses seed*1000+e). A task
    appears at most once per batch: where a pass starts inside a batch that already holds some of its first
    tasks, that pass is shuffled again with the next seed."""
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, not {epochs}")
    if len({t.name for t in tasks}) < batch_size and epochs > 1:
        raise ValueError(f"{len(tasks)} tasks cannot fill a batch of {batch_size} without repeats")
    order: list[Task] = []
    for epoch in range(epochs):
        tail = len(order) % batch_size  # tasks of the previous pass in the batch this pass starts in
        open_batch = {t.name for t in order[len(order) - tail :]} if tail else set()
        for attempt in range(1000):
            passage = list(tasks)
            random.Random(seed * 1000 + epoch + attempt * 7919).shuffle(passage)
            if not open_batch & {t.name for t in passage[: batch_size - tail]}:
                break
        else:
            raise RuntimeError("could not lay out the epochs without a repeat in a batch")
        order += passage
    return order


@chz.chz
class P2CDatasetBuilder(RLDatasetBuilder):
    """The training set (`epochs` shuffled passes) and the held-out test set (each task once)."""

    dataset: str
    work_dir: str  # the grader's scratch folders and judge_spend.json
    model_name: str = "Qwen/Qwen3.8-27B"
    renderer_name: str = "qwen3_8_medium_reasoning"
    group_size: int = 8
    groups_per_batch: int = 8
    epochs: int = 2
    seed: int = 0
    test_dataset: str | None = None
    test_group_size: int = 4
    grader_parallel: int = 6  # each grading starts rewardkit, ~4 CPU-s: 6 fits a 4-CPU allocation
    grader_attempts: int = 3
    grader_timeout_s: float = 900.0
    verifier_backend: VerifierBackend = "local"
    judge: str | None = None  # the training reward's judge (GraderConfig.judge); None: each task's own
    test_judge: str | None = None  # the held-out set's judge; None: each task's own (the benchmark's)

    def grader_config(self, held_out: bool = False) -> GraderConfig:
        """The training set's grader, or the held-out set's. When their judges differ, the held-out grades
        and their spend go to their own folder (<work_dir>_heldout)."""
        judge = self.test_judge if held_out else self.judge
        work_dir = self.work_dir
        if held_out and self.test_judge != self.judge:
            work_dir = str(Path(self.work_dir).with_name(Path(self.work_dir).name + "_heldout"))
        return GraderConfig(
            work_dir=work_dir,
            max_parallel=self.grader_parallel,
            attempts=self.grader_attempts,
            timeout_s=self.grader_timeout_s,
            verifier_backend=self.verifier_backend,
            judge=judge,
        )

    def _builders(
        self, tasks: Sequence[Task], group_size: int, held_out: bool = False
    ) -> list[P2CGroupBuilder]:
        grader = self.grader_config(held_out)
        return [
            P2CGroupBuilder(
                task=t,
                group_size=group_size,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                grader=grader,
            )
            for t in tasks
        ]

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        tasks = load_tasks(self.dataset)
        order = epoch_order(tasks, self.epochs, self.seed, self.groups_per_batch)
        train = P2CDataset(self._builders(order, self.group_size), self.groups_per_batch)
        test = None
        if self.test_dataset is not None:
            held_out = load_tasks(self.test_dataset)
            if overlap := {t.name for t in tasks} & {t.name for t in held_out}:
                raise ValueError(f"the test set shares {len(overlap)} tasks with the training set")
            papers = {t.paper_id for t in tasks if t.paper_id} & {t.paper_id for t in held_out if t.paper_id}
            if papers:
                raise ValueError(f"the test set shares {len(papers)} papers with the training set")
            test = P2CDataset(
                self._builders(held_out, self.test_group_size, held_out=True), self.groups_per_batch
            )
        return train, test
