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

`--agent atlas --atlas-profile configs/atlas/<file>.yaml` runs the roster through AtlasAgent
(harbor_atlas_agent.py) instead: the same models and efforts, each agent entry named `p2c-atlas` and carrying
the whole resolved profile in its kwargs (absolute paths, `index_id` read from the index's manifest), so a
trial's config.json records what it ran under and a profile file edited later changes nothing. A profile
whose index folder is missing is refused. The agent's Harbor timeout is the profile's `deadline_sec` plus
300 seconds; the agent keeps its own time inside that (harbor_atlas_agent.py) and raises `AtlasTimeLimit`
when a trial has not handed in its answer by then. Such a trial, and one the harness itself failed
(`AtlasHarnessError`), is not retried, not graded and has no valid reward, so it is left out of a model's
mean instead of counting as a zero (scripts/atlas_job_report.py counts them). One job takes one profile:
Harbor groups results by agent name and model, so two profiles in one job would merge.

Every running atlas trial holds one thread of the agent's own pool (`harbor_atlas_agent.EPISODE_THREADS`)
until it ends, its time runs while it waits for one, and a model call that outlives its trial keeps its
thread. `-n` above `max_atlas_trials()` (the pool less `SPARE_THREADS`) is therefore refused for an atlas job.
`harbor run -n` given beside `-c` is not checked.

`--agent exp-oracle --oracle-profile configs/exp_oracle/<file>.yaml` runs the roster through the experiment
oracle's OracleAgent (exp_oracle/agent.py), a separate harness: each agent entry is named `p2c-exp-oracle`
and carries the resolved oracle profile in its kwargs, the same way. Its Harbor timeout is the profile's
`deadline_sec` plus 300 seconds; `OracleTimeLimit` and `OracleHarnessError` are not retried and not graded;
`-n` above `max_oracle_trials()` (the oracle agent's own pool less `SPARE_THREADS`) is refused. An atlas
profile and an oracle profile do not go in one job.

A model of the `vllm` or `tinker` provider (a server of ours, configs/models/bench_local.yaml and
bench_tinker.yaml) answers slower than an API, so its single-shot entry also gets a time limit sized from
its output cap:
`local_time_limit()`, the cap at `LOCAL_TOKENS_PER_SEC` plus `LOCAL_QUEUE_SEC`, written as the agent's
`timeout_sec` and, `ATLAS_TIMEOUT_MARGIN_SEC` longer, as Harbor's `override_timeout_sec`. A call that runs
past it ends the trial with `SolverTimeLimit`, which is not retried, not graded and has no valid reward, and
closes its connection, which ends the request on the server. `-n` above `harbor_agent.SOLVER_THREADS` is
refused for a single-shot job.

`--max-tokens N` runs every model with that output cap instead of its roster's, so that a run can be compared
with one made under another cap. It is written into the job, and one above a model's roster cap is refused.

    uv run python -m p2c_task_re.harbor_job configs/harbor/atlas_poc_none.yaml --agent atlas \\
        --atlas-profile configs/atlas/poc_none.yaml --dataset outputs/datasets/m1_bench_defs_rewardkit \\
        --roster configs/models/bench.yaml --job-name atlas-poc-none -n 6
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from p2c_task_re.atlas.config import AtlasProfile, load_profile, resolve_profile
from p2c_task_re.exp_oracle import config as oracle_config
from p2c_task_re.exp_oracle.agent import EPISODE_THREADS as ORACLE_EPISODE_THREADS
from p2c_task_re.exp_oracle.agent import OracleAgent
from p2c_task_re.exp_oracle.config import OracleProfile
from p2c_task_re.harbor_agent import SOLVER_THREADS, SingleShotAgent, harbor_name, solver_spec
from p2c_task_re.harbor_atlas_agent import EPISODE_THREADS, AtlasAgent
from p2c_task_re.llm import LOCAL_PROVIDERS, RoleSpec, SolverEffort
from p2c_task_re.stages.package import strip_canary

AGENT = "p2c_task_re.harbor_agent:SingleShotAgent"
AGENT_NAME = SingleShotAgent.name()  # what Harbor's viewer lists the agent as
ATLAS_AGENT = "p2c_task_re.harbor_atlas_agent:AtlasAgent"
ATLAS_AGENT_NAME = AtlasAgent.name()
ORACLE_AGENT = "p2c_task_re.exp_oracle.agent:OracleAgent"
ORACLE_AGENT_NAME = OracleAgent.name()
AGENTS = ("single-shot", "atlas", "exp-oracle")  # what `--agent` takes
# Harbor's timeout for an atlas trial: the episode's own deadline, plus this much. The agent's own limits
# lie inside it (episode.FINAL_MARGIN_SEC for the last model call, then harbor_atlas_agent.RUN_MARGIN_SEC).
ATLAS_TIMEOUT_MARGIN_SEC = 300
# Threads of the episode pool an atlas job leaves free, to stand in for threads held by model calls that
# outlived their trial (a trial that was given up, or that Harbor cancelled).
SPARE_THREADS = 32
# A `vllm` model's time limit (`local_time_limit`): its output cap at this rate, plus this long in its queue.
# The rate is a margin below the slowest rate llm_servers/README.md gives for the 27B server: 15 tokens/s, an
# estimate for 128 long requests at once (23 is the slowest it measured).
LOCAL_TOKENS_PER_SEC = 12.0
LOCAL_QUEUE_SEC = 1800.0
# The policy for a trial that ended without an answer and must not count as a zero: left out of the scores.
NOT_A_SCORE = {"should_retry": False, "should_grade": False, "has_valid_reward": False}
ENVIRONMENT = "p2c_task_re.harbor_env:LocalEnvironment"
CONTROLS = ("oracle", "nop")
EFFORTS: tuple[SolverEffort, ...] = ("none", "low", "medium", "high", "xhigh", "max")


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


def local_time_limit(max_tokens: int) -> float:
    """Seconds a single-shot call of a `vllm` model with this output cap may take (module docstring)."""
    return round(max_tokens / LOCAL_TOKENS_PER_SEC + LOCAL_QUEUE_SEC)


def unique(specs: Sequence[RoleSpec]) -> list[RoleSpec]:
    """`specs` without repeats; rosters that list one model with different settings are refused."""
    seen: dict[str, RoleSpec] = {}
    for spec in specs:  # by Harbor's name: one model id under two providers is two models (vllm, tinker)
        if seen.setdefault(harbor_name(spec), spec) != spec:
            raise ValueError(f"{harbor_name(spec)} is listed twice with different settings")
    return list(seen.values())


def judge_question_mismatches(dataset: Path | str) -> list[str]:
    """Tasks of `dataset` whose judge would see a question other than the solver's.

    The judge's question is tests/question.md (the legacy grader reads it at grading time) and, in a
    rewardkit dataset, the copy set into tests/{core,rationale}/judge_prompt.md when it was repackaged. Both
    must be instruction.md without its canary line; a variant that cut instruction.md and kept the shipped
    tests/ would show the judge the premises the solver was not given."""
    bad = []
    for tests in sorted(Path(dataset).glob("*/tests")):
        task = tests.parent
        if not (task / "instruction.md").is_file() or not (tests / "question.md").is_file():
            continue
        solver = strip_canary((task / "instruction.md").read_text(encoding="utf-8"))
        prompts = [p.read_text(encoding="utf-8") for p in tests.glob("*/judge_prompt.md")]
        if (tests / "question.md").read_text(encoding="utf-8") != solver or any(
            f"<question>\n{solver.strip()}\n</question>" not in p for p in prompts
        ):
            bad.append(task.name)
    return bad


def max_atlas_trials() -> int:
    """The most atlas trials an atlas job may run at once (`-n`): the episode pool less `SPARE_THREADS`."""
    return EPISODE_THREADS - SPARE_THREADS


def max_oracle_trials() -> int:
    """The most oracle trials an oracle job may run at once (`-n`): its episode pool less `SPARE_THREADS`."""
    return ORACLE_EPISODE_THREADS - SPARE_THREADS


def job_config(
    dataset: Path | str,
    specs: Sequence[RoleSpec],
    *,
    job_name: str,
    n_concurrent: int = 8,
    n_attempts: int = 1,
    effort: SolverEffort | None = None,
    controls: Sequence[str] = (),
    jobs_dir: str = "jobs",
    atlas: AtlasProfile | None = None,
    max_tokens: int | None = None,
    oracle: OracleProfile | None = None,
) -> dict:
    """The JobConfig as a plain dict: one agent entry per model, then the control agents.

    With `atlas` (a profile) the models run through AtlasAgent and every entry carries the resolved profile;
    a profile whose index is missing, or is not the one it pins, raises ValueError, and so does an
    `n_concurrent` above `max_atlas_trials()`. `max_tokens` is every model's output cap, in place of its
    roster's; one above a model's roster cap raises ValueError.

    With `oracle` (an oracle profile) the models run through OracleAgent instead, in the same way; it does
    not go with `atlas`, and an `n_concurrent` above `max_oracle_trials()` raises ValueError."""
    dataset = Path(dataset)
    if not dataset.is_dir():
        raise ValueError(f"the dataset folder {dataset} does not exist")
    if mismatched := judge_question_mismatches(dataset):
        raise ValueError(
            f"{len(mismatched)} task(s) of {dataset} would show the judge a question other than the solver's "
            f"instruction.md (e.g. {', '.join(mismatched[:3])}): tests/question.md and any baked "
            "judge_prompt.md must be instruction.md without its canary line; rebuild the dataset"
        )
    for label, value in (("job name", job_name), ("dataset folder name", dataset.name)):
        if "__" in value:
            raise ValueError(f"the {label} {value!r} holds '__', which Harbor splits its result keys on")
    if unknown := [c for c in controls if c not in CONTROLS]:
        raise ValueError(f"control agents are {CONTROLS}, not {unknown}")
    if atlas is not None and oracle is not None:
        raise ValueError("an atlas profile and an oracle profile do not go in one job: give one of them")
    if (atlas is not None or oracle is not None) and (
        tinkered := [spec.model for spec in specs if spec.provider == "tinker"]
    ):
        raise ValueError(
            f"{', '.join(tinkered)}: the tinker server takes no tools, so it runs only the single-shot agent"
        )
    if oracle is not None:
        if n_concurrent > (most := max_oracle_trials()):
            raise ValueError(
                f"-n {n_concurrent} is more oracle trials at once than the agent has threads for: the "
                f"pool has {ORACLE_EPISODE_THREADS}, every trial holds one, and {SPARE_THREADS} are kept "
                f"spare for model calls that outlive their trial; use -n {most} or less"
            )
        oracle = oracle_config.resolve_profile(oracle)
    elif atlas is not None:
        if n_concurrent > (most := max_atlas_trials()):
            raise ValueError(
                f"-n {n_concurrent} is more atlas trials at once than the agent has threads for: the pool "
                f"has {EPISODE_THREADS}, every trial holds one, and {SPARE_THREADS} are kept spare for model "
                "calls that outlive their trial (a trial that waits for a thread loses that time from its "
                f"deadline); use -n {most} or less"
            )
        atlas = resolve_profile(atlas)
    elif specs and n_concurrent > SOLVER_THREADS:
        raise ValueError(
            f"-n {n_concurrent} is more single-shot trials at once than the agent's pool is sized for "
            f"({SOLVER_THREADS}, one per trial, besides its spare threads); use -n {SOLVER_THREADS} or less"
        )
    agents: list[dict] = []
    for spec in unique(specs):
        # The job carries the model's name and effort (and a cap given for the whole job); the agent reads the
        # rest from its own rosters (harbor_agent.roster_specs), so one that disagrees would be ignored.
        resolved = solver_spec(harbor_name(spec), spec.effort)
        if resolved.model_copy(update={"effort": spec.effort}) != spec:
            raise ValueError(
                f"{spec.model}: this roster entry ({spec.model_dump()}) differs from what the agent will run "
                f"({resolved.model_dump()}): the agent reads provider, output cap and price from "
                "configs/models/default.yaml and bench*.yaml, so change the entry there"
            )
        solver_spec(harbor_name(spec), effort or spec.effort)  # refuses an effort the provider does not take
        entry = {
            "name": AGENT_NAME,
            "import_path": AGENT,
            "model_name": harbor_name(spec),
            "kwargs": {"reasoning_effort": effort or spec.effort},
        }
        if max_tokens is not None:
            if not 0 < max_tokens <= spec.max_tokens:
                raise ValueError(
                    f"--max-tokens {max_tokens} is not between 1 and the roster's cap for {spec.model}, "
                    f"{spec.max_tokens}"
                )
            entry["kwargs"]["max_tokens"] = max_tokens
        if atlas is not None:
            entry |= {
                "name": ATLAS_AGENT_NAME,
                "import_path": ATLAS_AGENT,
                "override_timeout_sec": atlas.budgets.deadline_sec + ATLAS_TIMEOUT_MARGIN_SEC,
            }
            entry["kwargs"] = entry["kwargs"] | {"atlas": atlas.model_dump(mode="json")}
        elif oracle is not None:
            entry |= {
                "name": ORACLE_AGENT_NAME,
                "import_path": ORACLE_AGENT,
                "override_timeout_sec": oracle.budgets.deadline_sec + ATLAS_TIMEOUT_MARGIN_SEC,
            }
            entry["kwargs"] = entry["kwargs"] | {"oracle": oracle.model_dump(mode="json")}
        elif spec.provider in LOCAL_PROVIDERS:
            limit = local_time_limit(max_tokens or spec.max_tokens)
            entry["kwargs"]["timeout_sec"] = limit
            entry["override_timeout_sec"] = limit + ATLAS_TIMEOUT_MARGIN_SEC
        agents.append(entry)
    agents += [{"name": control} for control in controls]
    error_policy = {
        "ApiError": {"should_grade": False},
        "RewardFileNotFoundError": {"should_retry": True},
    }
    if atlas is not None:
        # The harness failed, or the trial's time was over before it had an answer. No answer was written,
        # and grading it would record a zero for a question the model did not get to answer (as Harbor's
        # own timeout does).
        error_policy["AtlasHarnessError"] = dict(NOT_A_SCORE)
        error_policy["AtlasTimeLimit"] = dict(NOT_A_SCORE)
    elif oracle is not None:
        # The same for the oracle harness: no answer, so not a model's zero.
        error_policy["OracleHarnessError"] = dict(NOT_A_SCORE)
        error_policy["OracleTimeLimit"] = dict(NOT_A_SCORE)
    elif any("timeout_sec" in agent.get("kwargs", {}) for agent in agents):
        error_policy["SolverTimeLimit"] = dict(NOT_A_SCORE)  # a local model's call ran past its limit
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
        "override_error_policy": error_policy,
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
    parser.add_argument("--max-tokens", type=int, help="one output cap for every model")
    parser.add_argument("--also", default="", help="control agents to add: oracle, nop (comma list)")
    parser.add_argument("--agent", choices=AGENTS, default=AGENTS[0], help="the agent the models run through")
    parser.add_argument("--atlas-profile", type=Path, help="with --agent atlas: a configs/atlas/*.yaml")
    parser.add_argument(
        "--oracle-profile", type=Path, help="with --agent exp-oracle: a configs/exp_oracle/*.yaml"
    )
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
        if (args.agent == "atlas") != (args.atlas_profile is not None):
            raise ValueError("--agent atlas and --atlas-profile go together: give both or neither")
        if (args.agent == "exp-oracle") != (args.oracle_profile is not None):
            raise ValueError("--agent exp-oracle and --oracle-profile go together: give both or neither")
        atlas = load_profile(args.atlas_profile) if args.atlas_profile else None
        oracle = oracle_config.load_profile(args.oracle_profile) if args.oracle_profile else None
        config = job_config(
            args.dataset,
            specs,
            job_name=args.job_name,
            n_concurrent=args.n_concurrent,
            n_attempts=args.n_attempts,
            effort=args.effort,
            controls=controls,
            jobs_dir=args.jobs_dir,
            atlas=atlas,
            max_tokens=args.max_tokens,
            oracle=oracle,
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
