"""Evaluate a Tinker checkpoint (or the base model) on a rewardkit dataset: `samples` rollouts per task,
graded by the same env and grader as training, so the scores compare with the run's own `test/` evaluations.

    set -a; source ~/.api_keys >/dev/null 2>&1; set +a
    cd rl_tinker && uv run p2c-rl-eval out=rr106-medium-final samples=16 \\
        model_path=tinker://<run>/sampler_weights/final                 # model_path=None: the base model

Arguments are chz `key=value` pairs (EvalConfig). Writes outputs/rl/evals/<out>/: rollouts.jsonl (one record
per rollout: task, family, reward and its parts), summary.json (the mean reward over tasks, each task's mean,
and the spend), p2c_eval_config.json, and grades/ (one folder per graded rollout and judge_spend.json). A
group whose every grade failed is skipped and counted in summary.json, not scored 0.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import statistics
import sys
from pathlib import Path

import chz
import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure
from tinker_cookbook.rl.rollouts import do_group_rollout

from p2c_rl_tinker.env import P2CDatasetBuilder, get_grader
from p2c_rl_tinker.grader import REPO
from p2c_rl_tinker.train import TINKER_PROJECT


@chz.chz
class EvalConfig:
    out: str  # outputs/rl/evals/<out>
    model_path: str | None = None  # a tinker://.../sampler_weights/... path; None evaluates the base model
    dataset: str = "outputs/datasets/m1_bench_defs_rewardkit_b1"  # _b1: batched judge, 1 vote
    samples: int = 16
    model_name: str = "Qwen/Qwen3.8-27B"
    renderer_name: str = "qwen3_8_medium_reasoning"
    max_tokens: int = 32000
    grader_parallel: int = 6  # each grading starts rewardkit, ~4 CPU-s: 6 fits a 4-CPU allocation
    grader_attempts: int = 3
    grader_timeout_s: float = 900.0
    max_groups_in_flight: int = 35  # every task at once, as the trainer's evaluator does
    # The training run (outputs/rl/<train_run>) whose W&B run gets this evaluation's summary, as
    # <wandb_prefix>/*; None logs nothing to W&B.
    train_run: str | None = None
    # The summary keys' prefix in that W&B run; None: final_eval/k<samples>. Give an evaluation of an earlier
    # checkpoint its own (e.g. eval_step9/k16), or it overwrites the final checkpoint's.
    wandb_prefix: str | None = None
    judge: str | None = None  # None: each task's own judge (anthropic/claude-sonnet-5-5, the benchmark's)
    # The Tinker project the sampling session is created in. It must be the checkpoint's: Tinker refuses a
    # checkpoint from another project (403). The default is the training runs' p2c-post-train; None:
    # TINKER_PROJECT_ID if set, else the organization's default project.
    tinker_project_id: str | None = TINKER_PROJECT


def in_repo(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else REPO / path


async def evaluate(cfg: EvalConfig) -> dict:
    out = REPO / "outputs" / "rl" / "evals" / cfg.out
    if (out / "summary.json").exists():
        raise SystemExit(f"error: {out} already holds an evaluation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "p2c_eval_config.json").write_text(json.dumps(chz.asdict(cfg), indent=1, default=str) + "\n")
    builder = P2CDatasetBuilder(
        dataset=str(in_repo(cfg.dataset)),  # the builder's train split; laid out once, groups of `samples`
        work_dir=str(out / "grades"),
        model_name=cfg.model_name,
        renderer_name=cfg.renderer_name,
        group_size=cfg.samples,
        groups_per_batch=1,
        epochs=1,
        grader_parallel=cfg.grader_parallel,
        grader_attempts=cfg.grader_attempts,
        grader_timeout_s=cfg.grader_timeout_s,
        judge=cfg.judge,
    )
    dataset, _ = await builder()
    groups = [g for i in range(len(dataset)) for g in dataset.get_batch(i)]
    project = cfg.tinker_project_id or os.environ.get("TINKER_PROJECT_ID") or None
    service = tinker.ServiceClient(project_id=project, display_name=f"p2c-eval-{cfg.out}")
    if cfg.model_path:
        sampling = await service.create_sampling_client(model_path=cfg.model_path)
    else:
        sampling = await service.create_sampling_client(base_model=cfg.model_name)
    policy = TinkerTokenCompleter(sampling, max_tokens=cfg.max_tokens, temperature=1.0)
    strategy = RetryOnFailure(max_retries=2)
    limit = asyncio.Semaphore(cfg.max_groups_in_flight)
    records: list[dict] = []
    skipped: list[str] = []
    rollouts_path = out / "rollouts.jsonl"

    async def run(group) -> None:
        async with limit:
            try:
                result = await do_group_rollout(group, policy, strategy=strategy)
            except AllTrajectoriesFailedError as exc:
                skipped.append(f"{group.task.name}: {exc}")
                return
            except Exception as exc:  # a group the strategy gave up on
                skipped.append(f"{group.task.name}: {type(exc).__name__}: {exc}")
                return
        totals = result.get_total_rewards()
        for trajectory, total in zip(result.trajectories_G, totals, strict=True):
            step = trajectory.transitions[-1]
            record = {
                "task": group.task.name,
                "family": group.task.family,
                "reward": total,
                "graded": step.metrics.get("grade_failed", 0.0) == 0.0,
                "sampled_tokens": len(step.ac.tokens),
                **{k: v for k, v in step.metrics.items() if not k.startswith("stop/")},
                "grade_folder": step.logs.get("grade_folder"),
            }
            records.append(record)
            with rollouts_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
        print(
            f"{group.task.name}: {statistics.mean(totals):.3f} ({len(records)} rollouts so far)", flush=True
        )

    await asyncio.gather(*(run(g) for g in groups))
    graded = [r for r in records if r["graded"]]
    by_task: dict[str, list[float]] = {}
    for r in graded:
        by_task.setdefault(r["task"], []).append(r["reward"])
    grader = get_grader(builder.grader_config())
    summary = {
        "model_path": cfg.model_path,
        "dataset": cfg.dataset,
        "samples": cfg.samples,
        "tasks": len(by_task),
        "rollouts_graded": len(graded),
        "rollouts_ungraded": len(records) - len(graded),
        "groups_skipped": skipped,
        "reward": statistics.mean(statistics.mean(v) for v in by_task.values()) if by_task else None,
        "core": statistics.mean(r["core"] for r in graded) if graded else None,
        "rationale": statistics.mean(r["rationale"] for r in graded) if graded else None,
        "passed": statistics.mean(r["passed"] for r in graded) if graded else None,
        "by_task": {t: statistics.mean(v) for t, v in sorted(by_task.items())},
        "judge_usd": round(grader.spent_usd, 4),
        "unrecorded_judge_attempts": grader.unrecorded,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def log_to_wandb(train_run: str, summary: dict, prefix: str | None = None) -> str | None:
    """Add the evaluation's summary to the training run's W&B run (p2c_wandb_run.json in its log folder)."""
    folder = REPO / "outputs" / "rl" / train_run
    identity_path = next(
        (folder / name for name in ("p2c_wandb_run.json", "wandb_run.json") if (folder / name).is_file()),
        folder / "p2c_wandb_run.json",
    )
    if not identity_path.is_file():
        print(f"no W&B run to log to: {identity_path} is missing", file=sys.stderr)
        return None
    import wandb  # noqa: PLC0415

    identity = json.loads(identity_path.read_text())
    run = wandb.init(project=identity["project"], entity=identity["entity"], id=identity["id"], resume="must")
    prefix = prefix or f"final_eval/k{summary['samples']}"
    run.summary.update(
        {
            f"{prefix}/{key}": summary[key]
            for key in ("reward", "core", "rationale", "passed", "tasks", "rollouts_graded", "judge_usd")
        }
        | {f"{prefix}/model_path": summary["model_path"], f"{prefix}/dataset": summary["dataset"]}
    )
    url = run.url
    run.finish()
    return url


async def cli_main(cfg: EvalConfig) -> int:
    for key in ("TINKER_API_KEY", "ANTHROPIC_API_KEY"):
        if not os.environ.get(key):
            print(f"error: {key} is not set (source ~/.api_keys in the same command)", file=sys.stderr)
            return 2
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, task.cancel)
    summary = await evaluate(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_task"}, indent=1))
    if cfg.train_run:
        print("W&B:", log_to_wandb(cfg.train_run, summary, cfg.wandb_prefix))
    return 0


def main() -> None:
    sys.exit(asyncio.run(cli_main(chz.entrypoint(EvalConfig))))


if __name__ == "__main__":
    main()
