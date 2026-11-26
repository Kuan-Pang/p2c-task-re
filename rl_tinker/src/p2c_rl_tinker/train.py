"""Train a LoRA of Qwen3.8-27B with RL on a rewardkit dataset, on the Tinker API (docs/tinker_rl_plan.md).

    set -a; source ~/.api_keys >/dev/null 2>&1; set +a          # TINKER_API_KEY and ANTHROPIC_API_KEY
    cd rl_tinker && uv run p2c-rl-train run_name=rr106-medium dry_run=True     # no Tinker call, no judge
    cd rl_tinker && uv run p2c-rl-train run_name=rr106-medium                 # the run

Arguments are chz `key=value` pairs (the fields of CLIConfig). Sampling and training run on Tinker; the
environment (prompt rendering, answer parsing, grading with each task's test.sh and the Claude judge) runs
here. The defaults are the plan's: 8 rollouts per task, 8 tasks per step, 2 shuffled passes over rr106 (27
steps), LoRA rank 32, Adam (weight decay 0) at lr 1e-5, a 32,000-token output cap, effort medium, and the
held-out m1_bench_defs set (35 tasks x 4 samples) evaluated at steps 0, 9, 18 and 27.

The run's folder (`log_path`, default outputs/rl/<run_name>) holds the cookbook's metrics.jsonl,
checkpoints.jsonl and rollout logs, our p2c_config.json, and grades/: one folder per graded rollout and
judge_spend.json. A run started again with `behavior_if_log_dir_exists=resume` continues from its last
checkpoint.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import json
import os
import shutil
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

import chz
import tinker
from tinker_cookbook import cli_utils
from tinker_cookbook.hyperparam_utils import get_lr
from tinker_cookbook.rl.rollout_strategy import RetryOnFailure
from tinker_cookbook.rl.train import Config
from tinker_cookbook.rl.train import main as train_main

from p2c_rl_tinker.env import P2CDatasetBuilder, _renderer
from p2c_rl_tinker.grader import OWN_VENV_BIN, REPO, REPO_VENV_BIN

RECIPE = "p2c_rl_tinker"


WANDB_PROJECT = "p2c-post-train"
TINKER_PROJECT = "6a7056d4-646e-4076-8e7b-7f09efc24a3f"  # p2c-post-train in the Tinker console
# The cookbook's starting point for RL (skills/research/references/hyperparams.md): its calibrated AdamW LoRA
# SFT rate for the model (hyperparam_utils.get_lr) times an objective multiplier of about 0.1 for RL.
RL_OBJECTIVE_MULTIPLIER = 0.1


def recommended_rl_lr(model_name: str) -> float:
    return float(f"{get_lr(model_name) * RL_OBJECTIVE_MULTIPLIER:.4g}")


EFFORTS = {
    "qwen3_8_low_reasoning": "low",
    "qwen3_8_medium_reasoning": "med",
    "qwen3_8_xhigh_reasoning": "xhigh",
}


def default_run_name(cli: CLIConfig, lr: float, now: datetime) -> str:
    """<dataset>-<model>-<effort>-lr<lr>-r<rank>-g<group>x<batch>-e<epochs>-<UTC time>, e.g.
    rr106-qwen38-27b-med-lr4.275e-05-r32-g8x8-e2-20261126-0700."""
    data = Path(cli.dataset).name.replace("m1_atlas_", "").replace("_defs_rewardkit", "").replace("_", "-")
    model = cli.model_name.split("/")[-1].lower().replace("qwen3.8", "qwen38").replace(".", "")
    effort = EFFORTS.get(cli.renderer_name, cli.renderer_name)
    judge = f"-j{cli.judge.split('/')[-1].replace('gpt-6.1-', 'gpt61').replace('.', '')}" if cli.judge else ""
    return (
        f"{data}-{model}-{effort}-lr{lr:.4g}-r{cli.lora_rank}-g{cli.group_size}x{cli.groups_per_batch}"
        f"-e{cli.epochs}{judge}-{now:%Y%m%d-%H%M}"
    )


@chz.chz
class CLIConfig:
    run_name: str | None = None  # default: default_run_name(), which spells out the settings and the time
    # relative to the repo root; _b1: the batched single-sample judge (see outputs/rl/judge_checks)
    dataset: str = "outputs/datasets/m1_atlas_rr106_defs_rewardkit_b1"
    test_dataset: str | None = "outputs/datasets/m1_bench_defs_rewardkit_b1"
    log_path: str | None = None  # default outputs/rl/<run_name>
    model_name: str = "Qwen/Qwen3.8-27B"
    renderer_name: str = "qwen3_8_medium_reasoning"
    lora_rank: int = 32
    learning_rate: float | None = None  # default: recommended_rl_lr(model_name), 4.275e-05 for Qwen3.8-27B
    max_tokens: int = 32000
    group_size: int = 8
    groups_per_batch: int = 8
    epochs: int = 2
    seed: int = 0
    test_group_size: int = 4
    eval_every: int = 9
    save_every: int = 9
    max_steps: int | None = None
    grader_parallel: int = 6  # each grading starts rewardkit, ~4 CPU-s: 6 fits a 4-CPU allocation
    grader_attempts: int = 3
    grader_timeout_s: float = 900.0
    wandb_project: str | None = WANDB_PROJECT  # None turns W&B off
    # The Tinker project the session goes in: an id from the Tinker console (projects cannot be created
    # through the API). The default is p2c-post-train; None: TINKER_PROJECT_ID if set, else the organization's
    # default project.
    tinker_project_id: str | None = TINKER_PROJECT
    # The training reward's judge, a litellm model name (e.g. openai/gpt-6.1-terra); None: each task's own
    # (anthropic/claude-sonnet-5-5). The held-out set keeps the benchmark's judge unless test_judge is set,
    # so its scores compare with every earlier evaluation.
    judge: str | None = None
    test_judge: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "raise"
    dry_run: bool = False


def resolve(cli: CLIConfig, now: datetime | None = None) -> CLIConfig:
    """The CLI config with the learning rate and run name filled in."""
    lr = cli.learning_rate if cli.learning_rate is not None else recommended_rl_lr(cli.model_name)
    name = cli.run_name or default_run_name(cli, lr, now or datetime.now(UTC))
    return chz.replace(cli, learning_rate=lr, run_name=name)


def in_repo(path: str) -> str:
    return str(Path(path) if Path(path).is_absolute() else REPO / path)


def build_config(cli: CLIConfig) -> Config:
    if cli.run_name is None or cli.learning_rate is None:
        raise ValueError("build_config takes a resolved CLIConfig (resolve())")
    log_path = in_repo(cli.log_path) if cli.log_path else str(REPO / "outputs" / "rl" / cli.run_name)
    builder = P2CDatasetBuilder(
        dataset=in_repo(cli.dataset),
        work_dir=str(Path(log_path) / "grades"),
        model_name=cli.model_name,
        renderer_name=cli.renderer_name,
        group_size=cli.group_size,
        groups_per_batch=cli.groups_per_batch,
        epochs=cli.epochs,
        seed=cli.seed,
        test_dataset=in_repo(cli.test_dataset) if cli.test_dataset else None,
        test_group_size=cli.test_group_size,
        grader_parallel=cli.grader_parallel,
        grader_attempts=cli.grader_attempts,
        grader_timeout_s=cli.grader_timeout_s,
        judge=cli.judge,
        test_judge=cli.test_judge,
    )
    # A rollout that raises (a sampling error, or a sampling call past the env's hour: env.P2CEnv's
    # rollout_limits) is sampled again, twice at most per group. A failed grade does not raise (the env
    # leaves the rollout out), and there is no whole-rollout timeout: it would count the wait for a grader.
    return Config(
        learning_rate=cli.learning_rate,
        dataset_builder=builder,
        model_name=cli.model_name,
        recipe_name=RECIPE,
        max_tokens=cli.max_tokens,
        log_path=log_path,
        eval_every=cli.eval_every,
        save_every=cli.save_every,
        renderer_name=cli.renderer_name,
        wandb_project=cli.wandb_project,
        wandb_name=cli.run_name if cli.wandb_project else None,
        session_name=cli.run_name,
        loss_fn="importance_sampling",
        lora_rank=cli.lora_rank,
        temperature=1.0,
        remove_constant_reward_groups=True,
        rollout_error_tolerance=RetryOnFailure(max_retries=2),
        # A state-only checkpoint every step (the previous one is deleted), kept a week, so that a resume
        # repeats at most the step in flight; the periodic ones (save_every) also export sampler weights.
        rolling_save_every=1,
        rolling_ttl_seconds=7 * 24 * 3600,
        num_epochs=1,  # the builder lays out the epochs, each shuffled (env.epoch_order)
        max_steps=cli.max_steps,
    )


def preflight(cli: CLIConfig) -> list[str]:
    """What would stop the run, before anything is billed."""
    problems = []
    for key in ("TINKER_API_KEY", "ANTHROPIC_API_KEY"):
        if not os.environ.get(key):
            problems.append(f"{key} is not set (source ~/.api_keys in the same command)")
    if not (REPO_VENV_BIN / "python3").exists():
        problems.append(f"{REPO_VENV_BIN}/python3 is missing: run `uv sync` in {REPO}")
    if not (OWN_VENV_BIN / "rewardkit").exists():
        problems.append(f"{OWN_VENV_BIN}/rewardkit is missing: run `uv sync` in {REPO / 'rl_tinker'}")
    for judge in {cli.judge, cli.test_judge} - {None}:
        if judge.startswith("openai/") and not os.environ.get("OPENAI_API_KEY"):
            problems.append(f"OPENAI_API_KEY is not set, and the judge is {judge}")
    if shutil.which("bash") is None:
        problems.append("bash is not on PATH")
    if cli.wandb_project:
        if importlib.util.find_spec("wandb") is None:
            problems.append("wandb_project is set but wandb is not installed (`uv add wandb` in rl_tinker)")
        elif os.environ.get("WANDB_MODE") != "offline" and not wandb_credentials():
            problems.append(
                "W&B has no credentials: add WANDB_API_KEY to ~/.api_keys (or run `wandb login`), "
                "or pass wandb_project=None"
            )
    return problems


def wandb_credentials() -> bool:
    """Whether wandb finds an API key (WANDB_API_KEY, or what `wandb login` stored); the key is not shown."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        import wandb  # noqa: PLC0415

        return bool(wandb.Api(timeout=20).api_key)
    except Exception:
        return False


async def check_tinker_project(project_id: str) -> str | None:
    """None when the Tinker project exists (a sampler is created in it, which bills nothing), else why not."""
    try:
        service = tinker.ServiceClient(project_id=project_id, display_name="p2c-project-check")
        await service.create_sampling_client(base_model="Qwen/Qwen3.8-27B")
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
        return f"Tinker project {project_id!r}: {why} (create it in the Tinker console)"
    return None


async def report_spend(log_path: Path, record: dict) -> None:
    """Every minute: the judge's running spend (grades/judge_spend.json) into the W&B run's summary, and the
    run's p2c record (layout, versions) into its config once."""
    pushed = False
    while True:
        await asyncio.sleep(60)
        try:
            import wandb  # noqa: PLC0415

            run = wandb.run
            if run is None:
                continue
            if not pushed:
                run.config.update({"p2c": record}, allow_val_change=True)
                identity = {"id": run.id, "project": run.project, "entity": run.entity, "url": run.url}
                (log_path / "p2c_wandb_run.json").write_text(json.dumps(identity) + "\n")  # for p2c-rl-eval
                pushed = True
            for folder, prefix in (("grades", "judge"), ("grades_heldout", "judge_heldout")):
                spend_path = log_path / folder / "judge_spend.json"
                if spend_path.is_file():
                    spend = json.loads(spend_path.read_text())
                    run.summary.update({f"{prefix}/{k}": v for k, v in spend.items()})
        except Exception as exc:  # logging must never stop the run
            print(f"report_spend: {type(exc).__name__}: {exc}", file=sys.stderr)


# What must not change when a run is resumed: the batch order and what is trained.
LAYOUT_FIELDS = (
    "dataset",
    "test_dataset",
    "model_name",
    "renderer_name",
    "lora_rank",
    "max_tokens",
    "group_size",
    "groups_per_batch",
    "epochs",
    "seed",
    "test_group_size",
    "judge",
    "test_judge",
)


def versions() -> dict:
    """The training and grading stack this run used."""
    found = {
        name: importlib.metadata.version(name)
        for name in ("tinker", "tinker-cookbook", "harbor-rewardkit", "litellm")
    }
    found["rewardkit_bin"] = str(OWN_VENV_BIN / "rewardkit")
    return found


def record_config(log_path: Path, cli: CLIConfig, layout: dict) -> dict:
    """Write p2c_config.json on a first start. On a resume, refuse changed layout fields, log the restart."""
    record = {"cli": chz.asdict(cli), "layout": layout, "versions": versions()}
    path = log_path / "p2c_config.json"
    if path.is_file():
        first = json.loads(path.read_text())["cli"]
        changed = {
            k: (first.get(k), record["cli"][k]) for k in LAYOUT_FIELDS if first.get(k) != record["cli"][k]
        }
        if changed:
            raise SystemExit(f"error: resuming {log_path} with changed settings (was, now): {changed}")
        with (log_path / "p2c_resumes.jsonl").open("a") as resumes:
            resumes.write(json.dumps(record, default=str) + "\n")
        return record
    path.write_text(json.dumps(record, indent=1, default=str) + "\n")
    return record


async def describe(config: Config) -> dict:
    """The run's layout, from the dataset builder alone (no Tinker call)."""
    train, test = await config.dataset_builder()
    builders = [b for i in range(len(train)) for b in train.get_batch(i)]
    first = builders[0]
    renderer = _renderer(first.renderer_name, first.model_name)
    prompt = renderer.build_generation_prompt([{"role": "user", "content": first.task.prompt}])
    steps = len(train) if config.max_steps is None else min(config.max_steps, len(train))
    return {
        "steps": steps,
        "groups": len(builders),
        "distinct_tasks": len({b.task.name for b in builders}),
        "rollouts": sum(b.group_size for b in builders[: steps * config.dataset_builder.groups_per_batch]),
        "last_batch": len(train.get_batch(len(train) - 1)),
        "test_tasks": 0 if test is None else sum(len(test.get_batch(i)) for i in range(len(test))),
        "first_task": first.task.name,
        "first_prompt_tokens": prompt.length,
        "families": sorted({b.task.family for b in builders}),
    }


async def cli_main(cli: CLIConfig) -> int:
    cli = resolve(cli)
    if cli.tinker_project_id:
        os.environ["TINKER_PROJECT_ID"] = cli.tinker_project_id  # the cookbook's ServiceClient reads it
    config = build_config(cli)
    layout = await describe(config)
    project = os.environ.get("TINKER_PROJECT_ID") or None
    print(
        json.dumps(
            {
                "run_name": cli.run_name,
                "learning_rate": cli.learning_rate,
                "wandb_project": cli.wandb_project,
                "tinker_project_id": project,
                "log_path": config.log_path,
                **layout,
            },
            indent=1,
        )
    )
    problems = preflight(cli)
    if project and not cli.dry_run and not problems and (why := await check_tinker_project(project)):
        problems.append(why)
    if cli.dry_run:
        for problem in problems:
            print("would stop the run:", problem, file=sys.stderr)
        return 0
    if problems:
        for problem in problems:
            print("error:", problem, file=sys.stderr)
        return 2
    cli_utils.check_log_dir(config.log_path, behavior_if_exists=cli.behavior_if_log_dir_exists)
    Path(config.log_path).mkdir(parents=True, exist_ok=True)
    record = record_config(Path(config.log_path), cli, layout)
    spend_task = (
        asyncio.create_task(report_spend(Path(config.log_path), record)) if cli.wandb_project else None
    )
    # SIGTERM / SIGHUP (kill, scancel) cancel the run like Ctrl-C does, so that the graders' test.sh process
    # groups are killed (grader.Grader._run) instead of running on and billing the judge.
    loop, run = asyncio.get_running_loop(), asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, run.cancel)
    try:
        await train_main(config)
    except asyncio.CancelledError:
        print(
            f"stopped by a signal; resume with run_name={cli.run_name} behavior_if_log_dir_exists=resume",
            file=sys.stderr,
        )
        return 143
    finally:
        if spend_task is not None:
            spend_task.cancel()
    return 0


def main() -> None:
    cli = chz.entrypoint(CLIConfig)
    sys.exit(asyncio.run(cli_main(cli)))


if __name__ == "__main__":
    main()
