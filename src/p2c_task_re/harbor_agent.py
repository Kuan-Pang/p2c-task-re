"""SingleShotAgent: the v1 solver as a Harbor agent, one model call made on the Harbor host (PLAN §9).

Harbor hands the agent the instruction (instruction.md minus its canary line). The agent sends it once, as
the only user message, through `p2c_task_re.llm.complete` (no system prompt, no tools, no schema, exactly
as the in-process runner's model agent does) and uploads the completion text verbatim to
/app/output/answer.json with `environment.upload_file`. It uploads on a refusal and on empty output too,
so those grade as a valid 0 instead of dropping out (PLAN §3). A call that still fails after the SDK's own
retries raises Harbor's `ApiError`, which `harbor run -r N` retries and which otherwise leaves the trial
without a valid reward.

Model: `-m` takes Harbor's LiteLLM-style names, `<provider>/<model id>` with the provider one of
`anthropic`, `openai`, `gemini` (Google), `openrouter`, `vllm` (a server of ours, llm_servers/) or `tinker`
(a server of ours that samples on Tinker, rl_tinker/scripts/harbor_eval.sbatch), e.g.
`anthropic/claude-opus-5`, `gemini/gemini-4-neon`, `openrouter/qwen/qwen4-max`, `vllm/Qwen/Qwen3.8-27B`,
`tinker/Qwen/Qwen3.8-27B`. The trained weights of a Tinker model are `tinker/<base id>+<training run>`, and
take the base entry's effort, output cap and price (configs/models/bench_tinker.yaml) unless a roster lists
them. When two providers list one model id, the provider prefix picks the entry.
A bare model id works too when a roster lists it or its name starts `claude-` / `gpt-` / `o<digit>`. The
rosters are configs/models/default.yaml (its `panel` entry first) and the `roles.bench` list of every
configs/models/bench*.yaml: when one lists the model, that entry's provider, effort, max_tokens and price are
used; otherwise the RoleSpec defaults with no price. The roster files must exist (run from the source
checkout), so a run never silently records no cost. `--effort LEVEL` (the same as
`--ak reasoning_effort=LEVEL`) overrides the effort, `--ak max_tokens=N` the output cap.

`--ak timeout_sec=S` bounds the model call: past S seconds it is given up, its connection closed (which ends
the request on a vLLM server too), and the trial raises `SolverTimeLimit`. harbor_job sets it, with Harbor's
own timeout a little longer, for a model of the `vllm` provider, and only then writes the error policy that
leaves a `SolverTimeLimit` ungraded and unretried; given by hand to another job, it is graded as a zero, and
the task's own timeout still applies. Unset, the call is unbounded, as it always was. The calls run on a pool
of the agent's own (`SOLVER_THREADS` plus `SPARE_THREADS`), so that more trials than asyncio's default pool
holds (32 threads on most hosts) are in flight at once. harbor_job allows `SOLVER_THREADS` trials at once;
the spare threads stand in for calls that outlived a trial Harbor stopped (a call without `timeout_sec`
keeps its thread until the provider answers).

The agent context (result.json `agent_result`) records the tokens, the cost, the usage per answering model,
and as metadata the record the in-process runner writes as solver.json: the model that answered, refusal,
refusal_category, fallback_used, stop_reason, tokens, cost, latency. The text itself is in the trial's
agent/answer.json and artifacts/app/output/answer.json. The agent also writes agent/trajectory.json, an ATIF
trajectory of two steps (the instruction, the reply with its tokens and cost), which is what `harbor view`
shows on a trial's page.

    uv run harbor run -p examples/tasks -e p2c_task_re.harbor_env:LocalEnvironment \\
        -a p2c_task_re.harbor_agent:SingleShotAgent -m claude-sonnet-5-5 -k 1 -y
"""

from __future__ import annotations

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import ApiError
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.trajectories import Agent, FinalMetrics, Metrics, Step, Trajectory
from omegaconf import OmegaConf
from pydantic import Field

from p2c_task_re import __version__, llm
from p2c_task_re.evaluate import SOLVER_ROLE
from p2c_task_re.grading.grade import provider_of
from p2c_task_re.llm import Completion, Provider, RoleSpec, SolverEffort

__all__ = [
    "SOLVER_THREADS",
    "SingleShotAgent",
    "SingleShotOptions",
    "SolverTimeLimit",
    "harbor_name",
    "roster_specs",
    "solver_spec",
    "trajectory_of",
]

ANSWER_PATH = "/app/output/answer.json"  # where instruction.md promises the reply is saved
# Every running trial holds one thread of this pool while its model call is out (harbor_job refuses an `-n`
# above it). Threads are started as they are needed.
SOLVER_THREADS = 256
SPARE_THREADS = 32
SOLVER_POOL = ThreadPoolExecutor(SOLVER_THREADS + SPARE_THREADS, thread_name_prefix="single-shot")
ROSTERS = Path(__file__).resolve().parents[2] / "configs" / "models"
ROSTER = ROSTERS / "default.yaml"
# Harbor names a model `<LiteLLM provider>/<model id>`; these are the providers llm.complete can call.
PROVIDERS: dict[str, Provider] = {
    "anthropic": "anthropic",
    "openai": "openai",
    "gemini": "google",
    "google": "google",
    "openrouter": "openrouter",
    "vllm": "vllm",
    "tinker": "tinker",
}


# What separates a Tinker base model's id from the training run whose weights a server serves:
# `tinker/Qwen/Qwen3.8-27B+<run>` (rl_tinker/scripts/harbor_eval.sbatch).
TRAINED = "+"


class SolverTimeLimit(RuntimeError):
    """The model call did not end within `timeout_sec`: no answer, and not a zero (harbor_job's error policy
    leaves the trial ungraded and unretried; a rerun would favour the rollouts that come out shorter)."""


class SingleShotOptions(AgentOptions):
    """The `--ak` options of SingleShotAgent."""

    reasoning_effort: SolverEffort | None = Field(
        default=None, description="Override the model's effort (default: the roster's, else high)."
    )
    max_tokens: int | None = Field(
        default=None, gt=0, description="Override the model's output cap (default: the roster's)."
    )
    timeout_sec: float | None = Field(
        default=None, gt=0, description="Give the model call up after this long (default: no limit)."
    )


class SingleShotAgent(BaseAgent):
    """Send the instruction once, upload the reply as the answer. No tools, no turns."""

    capabilities = AgentCapabilities(reasoning_effort=True, atif=True)
    options_model = SingleShotOptions
    options: SingleShotOptions

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        self.spec = solver_spec(model_name, self.options.reasoning_effort, self.options.max_tokens)

    @staticmethod
    def name() -> str:
        return "p2c-single-shot"

    def version(self) -> str:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: inference runs on the Harbor host."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        asked = datetime.now(UTC)
        bounded = {} if self.options.timeout_sec is None else {"timeout_s": self.options.timeout_sec}
        call = functools.partial(llm.complete, self.spec, instruction, role=SOLVER_ROLE, **bounded)
        try:
            completion = await asyncio.get_running_loop().run_in_executor(SOLVER_POOL, call)
        except llm.LLMTimeout as exc:
            raise SolverTimeLimit(str(exc)) from exc
        except llm.LLMError as exc:
            raise ApiError(str(exc)) from exc
        record_completion(context, completion)
        answer = self.logs_dir / "answer.json"
        answer.write_text(completion.text, encoding="utf-8")
        trajectory = trajectory_of(
            instruction,
            completion,
            self.spec,
            asked=asked,
            agent=self.name(),
            version=self.version(),
            model_name=self.model_name,
        )
        (self.logs_dir / "trajectory.json").write_text(
            trajectory.model_dump_json(indent=2, exclude_none=True), encoding="utf-8"
        )
        await environment.upload_file(answer, ANSWER_PATH)


def record_completion(context: AgentContext, completion: Completion) -> None:
    """Tokens, cost and the answering model into Harbor's agent context."""
    context.n_input_tokens = completion.input_tokens
    context.n_cache_tokens = 0  # no prompt cache is used; left unset, Harbor's viewer totals no tokens
    context.n_output_tokens = completion.output_tokens
    context.cost_usd = completion.cost_usd
    context.model_usage = {
        completion.model: ModelUsage(
            n_input_tokens=completion.input_tokens,
            n_output_tokens=completion.output_tokens,
            cost_usd=completion.cost_usd,
        )
    }
    context.metadata = completion.model_dump(exclude={"text", "parsed"})


def trajectory_of(
    instruction: str,
    completion: Completion,
    spec: RoleSpec,
    *,
    asked: datetime,
    agent: str,
    version: str,
    model_name: str | None,
) -> Trajectory:
    """The single exchange as an ATIF trajectory: the instruction, then the reply with its tokens and cost.

    `model_name` is the name Harbor was given (`-m`), which is the one its viewer can price; the model that
    answered, the refusal and stop reason are under the reply step's `extra`.
    """
    metrics = Metrics(
        prompt_tokens=completion.input_tokens,
        completion_tokens=completion.output_tokens,
        cost_usd=completion.cost_usd,
    )
    reply = Step(
        step_id=2,
        timestamp=datetime.now(UTC).isoformat(),
        source="agent",
        model_name=model_name,
        reasoning_effort=spec.effort,
        message=completion.text,
        metrics=metrics,
        llm_call_count=1,
        extra=completion.model_dump(exclude={"text", "parsed", "input_tokens", "output_tokens", "cost_usd"}),
    )
    return Trajectory(
        agent=Agent(name=agent, version=version, model_name=model_name),
        steps=[Step(step_id=1, timestamp=asked.isoformat(), source="user", message=instruction), reply],
        final_metrics=FinalMetrics(
            total_prompt_tokens=completion.input_tokens,
            total_completion_tokens=completion.output_tokens,
            total_cost_usd=completion.cost_usd,
            total_steps=2,
        ),
    )


def solver_spec(
    model_name: str | None, effort: SolverEffort | None = None, max_tokens: int | None = None
) -> RoleSpec:
    """The RoleSpec for Harbor's `-m`: a roster's entry for that model, else one from the name alone."""
    if not model_name:
        raise ValueError("SingleShotAgent needs a model, e.g. -m anthropic/claude-sonnet-5-5")
    rosters = roster_specs()
    prefix, _, rest = model_name.partition("/")
    if model_name in rosters:  # a roster id as written, e.g. qwen/qwen4-max: no provider prefix to read
        if rest and prefix in PROVIDERS and rest in rosters:
            raise ValueError(
                f"{model_name!r} is both a roster id and {prefix}'s name for the roster id {rest!r}; "
                "rename one of the two roster entries"
            )
        provider, model = None, model_name
    elif rest and prefix in PROVIDERS:
        provider, model = PROVIDERS[prefix], rest
    elif rest:
        raise ValueError(
            f"{model_name!r}: {prefix!r} is neither a provider ({', '.join(PROVIDERS)}) nor the start of a "
            f"model id listed in a roster under {ROSTERS}"
        )
    else:
        provider, model = None, model_name
    spec = rosters.get(model)
    if spec is not None and provider not in (None, spec.provider):
        # One model id listed under two providers (vllm and tinker both serve Qwen/Qwen3.8-27B): the prefix
        # picks the entry. Without the prefix, the first listing wins (`roster_specs`).
        spec = provider_specs().get((cast(Provider, provider), model))
        if spec is None:
            served = rosters[model]
            raise ValueError(
                f"{model_name!r}: the roster serves {served.model} through {served.provider}, not {provider}"
            )
    if spec is None and provider == "tinker" and TRAINED in model:
        # Trained weights of a Tinker model, `<base id>+<run>`: the base entry's effort, cap and price.
        base = provider_specs().get(("tinker", model.split(TRAINED, 1)[0]))
        if base is not None:
            spec = base.model_copy(update={"model": model})
    if spec is None:
        named = provider or provider_of(model)
        if named is None:
            raise ValueError(
                f"cannot tell which provider serves {model_name!r}: name it <provider>/<model> with the "
                f"provider one of {', '.join(PROVIDERS)}, or list it in a roster under {ROSTERS}"
            )
        spec = RoleSpec.model_construct(provider=cast(Provider, named), model=model)
    given = {"effort": effort, "max_tokens": max_tokens}
    # Validated as a whole, so that an effort the provider does not take (`RoleSpec`) is refused here, when
    # the agent is made, and not by the provider on every call.
    return RoleSpec.model_validate(spec.model_dump() | {key: value for key, value in given.items() if value})


def harbor_name(spec: RoleSpec) -> str:
    """The `<LiteLLM provider>/<model id>` name Harbor and its viewer group a model by."""
    prefix = "gemini" if spec.provider == "google" else spec.provider
    return f"{prefix}/{spec.model}"


def roster_entries(path: Path = ROSTER) -> list[RoleSpec]:
    """Every entry of the rosters in order: the default roster (its `panel` entry first), then the
    `roles.bench` list of each bench*.yaml beside it."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: SingleShotAgent reads its models and prices there")
    roster = llm.load_roster(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    entries: list[RoleSpec] = []
    for role in ("panel", *roster):
        value = roster.get(role)
        entries += [spec for spec in (value if isinstance(value, list) else [value]) if spec is not None]
    for bench in sorted(path.parent.glob("bench*.yaml")):
        roles = (OmegaConf.to_container(OmegaConf.load(bench), resolve=True) or {}).get("roles") or {}
        entries += [RoleSpec.model_validate(entry) for entry in roles.get("bench") or []]
    return entries


def roster_specs(path: Path = ROSTER) -> dict[str, RoleSpec]:
    """Every model the rosters name, by model id; the first entry for an id wins (`roster_entries`)."""
    specs: dict[str, RoleSpec] = {}
    for spec in roster_entries(path):
        specs.setdefault(spec.model, spec)
    return specs


def provider_specs(path: Path = ROSTER) -> dict[tuple[Provider, str], RoleSpec]:
    """Every model the rosters name, by provider and model id; the first entry for a pair wins."""
    specs: dict[tuple[Provider, str], RoleSpec] = {}
    for spec in roster_entries(path):
        specs.setdefault((spec.provider, spec.model), spec)
    return specs
