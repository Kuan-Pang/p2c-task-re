"""Write a Harbor job config that runs a model roster over a dataset (docs/harbor_native.md).

`harbor run -c <file>` then does what the in-process `evaluate` stage did: every model of the roster answers
every task once through SingleShotAgent, in one job, and `harbor view jobs` shows the result.

    uv run python -m p2c_task_re.harbor_job configs/harbor/bench_m1_defs.yaml \\
        --dataset outputs/datasets/m1_bench_defs_rewardkit --roster configs/models/bench.yaml \\
        --job-name bench-m1-defs -n 8
    uv run harbor run -c configs/harbor/bench_m1_defs.yaml -y
    uv run harbor view jobs

A model is named `<LiteLLM provider>/<model id>` (`harbor_agent.harbor_name`), which is how Harbor and its
viewer group results. A model listed in several rosters appears once; an entry that differs from what the
agent's own rosters give that model is refused, because the job carries only the name and the effort. The
file is plain Harbor JobConfig YAML and can be edited by hand; `harbor run` flags
given beside `-c` override it (`-n`, `-k`, `--job-name`, `--ve KEY=VALUE` for the judge settings).

What the config sets beyond the roster:

    environment            p2c_task_re.harbor_env:LocalEnvironment, the no-container runner
    n_concurrent_trials    `-n`: whole trials in flight, judging included
    retry                  twice, for a model call that failed (ApiError) and for a trial whose judging
                           failed or timed out (RewardFileNotFoundError); the whole trial is run again
    override_error_policy  a trial whose model call failed is not sent to the judge

`--effort LEVEL` runs every model at that reasoning effort instead of its roster level. Harbor groups a job's
results by model and not by effort, so sweep effort with one job per level and put the level in the job name.
`--also oracle,nop` adds Harbor's reference-answer and empty-answer agents as controls. Keep `__` out of the
job name and the dataset folder name: Harbor splits its result keys on it.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from p2c_task_re.harbor_agent import SingleShotAgent, harbor_name, solver_spec
from p2c_task_re.llm import Effort, RoleSpec

AGENT = "p2c_task_re.harbor_agent:SingleShotAgent"
AGENT_NAME = SingleShotAgent.name()  # what Harbor's viewer lists the agent as
ENVIRONMENT = "p2c_task_re.harbor_env:LocalEnvironment"
CONTROLS = ("oracle", "nop")
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")


def roster(path: Path | str) -> list[RoleSpec]:
    """The `roles.bench` list of a models config (configs/models/bench*.yaml)."""
    try:
        loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        entries = loaded["roles"]["bench"]
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError(f"{path} has no roles.bench list ({exc!r})") from None
    if not isinstance(entries, list):
        raise ValueError(f"{path}: roles.bench is not a list")
    return [RoleSpec.model_validate(entry) for entry in entries]


def unique(specs: Sequence[RoleSpec]) -> list[RoleSpec]:
    """`specs` without repeats; rosters that list one model with different settings are refused."""
    seen: dict[str, RoleSpec] = {}
    for spec in specs:
        if seen.setdefault(spec.model, spec) != spec:
            raise ValueError(f"{spec.model} is listed twice with different settings")
    return list(seen.values())


def job_config(
    dataset: Path | str,
    specs: Sequence[RoleSpec],
    *,
    job_name: str,
    n_concurrent: int = 8,
    n_attempts: int = 1,
    effort: Effort | None = None,
    controls: Sequence[str] = (),
    jobs_dir: str = "jobs",
) -> dict:
    """The JobConfig as a plain dict: one agent entry per model, then the control agents."""
    dataset = Path(dataset)
    if not dataset.is_dir():
        raise ValueError(f"the dataset folder {dataset} does not exist")
    for label, value in (("job name", job_name), ("dataset folder name", dataset.name)):
        if "__" in value:
            raise ValueError(f"the {label} {value!r} holds '__', which Harbor splits its result keys on")
    if unknown := [c for c in controls if c not in CONTROLS]:
        raise ValueError(f"control agents are {CONTROLS}, not {unknown}")
    agents: list[dict] = []
    for spec in unique(specs):
        # The job carries only the model's name and effort; the agent reads output cap and price from its
        # own rosters (harbor_agent.roster_specs), so a roster that disagrees with them would be ignored.
        resolved = solver_spec(harbor_name(spec))
        if resolved.model_copy(update={"effort": spec.effort}) != spec:
            raise ValueError(
                f"{spec.model}: this roster entry ({spec.model_dump()}) differs from what the agent will run "
                f"({resolved.model_dump()}): the agent reads provider, output cap and price from "
                "configs/models/default.yaml and bench*.yaml, so change the entry there"
            )
        agents.append(
            {
                "name": AGENT_NAME,
                "import_path": AGENT,
                "model_name": harbor_name(spec),
                "kwargs": {"reasoning_effort": effort or spec.effort},
            }
        )
    agents += [{"name": control} for control in controls]
    return {
        "job_name": job_name,
        "jobs_dir": jobs_dir,
        "n_attempts": n_attempts,
        "n_concurrent_trials": n_concurrent,
        "retry": {
            "max_retries": 2,
            "include_exceptions": ["ApiError", "RewardFileNotFoundError"],
            "wait_multiplier": 2.0,
            "min_wait_sec": 5.0,
            "max_wait_sec": 60.0,
        },
        "override_error_policy": {
            "ApiError": {"should_grade": False},
            "RewardFileNotFoundError": {"should_retry": True},
        },
        "environment": {"import_path": ENVIRONMENT},
        "agents": agents,
        "datasets": [{"path": str(dataset)}],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="the YAML file to write")
    parser.add_argument("--dataset", type=Path, required=True, help="a dataset folder of Harbor tasks")
    parser.add_argument("--roster", type=Path, action="append", default=[], help="models config; repeatable")
    parser.add_argument("--models", default="", help="keep only these model ids of the rosters (comma list)")
    parser.add_argument("--effort", choices=EFFORTS, help="one reasoning effort for every model")
    parser.add_argument("--also", default="", help="control agents to add: oracle, nop (comma list)")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--jobs-dir", default="jobs")
    parser.add_argument("-n", "--n-concurrent", type=int, default=8)
    parser.add_argument("-k", "--n-attempts", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        specs = [spec for path in args.roster for spec in roster(path)]
        if keep := [m for m in args.models.split(",") if m]:
            missing = sorted(set(keep) - {spec.model for spec in specs})
            if missing:
                raise ValueError(f"not in the rosters: {missing}")
            specs = [spec for spec in specs if spec.model in keep]
        controls = [c for c in args.also.split(",") if c]
        if not specs and not controls:
            raise ValueError("no agents: give --roster or --also")
        config = job_config(
            args.dataset,
            specs,
            job_name=args.job_name,
            n_concurrent=args.n_concurrent,
            n_attempts=args.n_attempts,
            effort=args.effort,
            controls=controls,
            jobs_dir=args.jobs_dir,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Harbor job config written by `python -m p2c_task_re.harbor_job` (docs/harbor_native.md).\n"
        f"#   uv run harbor run -c {args.out} -y\n"
    )
    args.out.write_text(header + yaml.safe_dump(config, sort_keys=False, width=110), encoding="utf-8")
    print(f"{len(config['agents'])} agents x {args.dataset} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
