"""AtlasAgent: a solver that may query the p2c atlas before it answers, as a Harbor agent on the host.

Harbor hands the agent the instruction. The agent runs the loop of `p2c_task_re.atlas.episode`: the model
is sent the instruction verbatim with the atlas tool guide as the system message, each tool call it makes
is one of the fixed read-only queries of `p2c_task_re.atlas.tools` (no call takes a path or runs anything
the model wrote), and the reply that makes no tool call is uploaded verbatim to /app/output/answer.json,
exactly as SingleShotAgent uploads its one reply: no repair, no validation, on a refusal and on empty
output too. A model call that still fails after its retries raises Harbor's `ApiError`: Harbor retries
the trial, and nothing is answered in its place. So does a call the provider turned away with a wait
(`llm.RetryAfterTooLong`, a rate limit or a used-up quota), with one exception. On an acting turn, a wait
of at most `final_answer_reserve_sec` that the last call can sit out with a turn's time left to answer
in ends the acting time instead: the turn is dropped and the trial still answers. Any longer wait, a
wait on the last call or on the control's one call, and a refusal that names no wait, is an `ApiError`
(atlas/episode.py has the rule).

Options (`agents[].kwargs` of a job config; unknown keys are refused before any trial starts):

    reasoning_effort   override the model's effort (default: the roster's, else high)
    atlas              the atlas profile as a mapping (configs/atlas/*.yaml, resolved): which index, what
                       is hidden from the question, which actions are on, the budgets

`python -m p2c_task_re.harbor_job --agent atlas --atlas-profile configs/atlas/<file>.yaml` writes both
into a job config, so a trial's config.json records the profile it ran under. The model is named as for
SingleShotAgent (`harbor_agent.solver_spec`).

The question's identity (for the profile's leakage rules and the own-paper audit) is read from the task's
task.toml: the task's short name and `[metadata].paper_id`. Only those two strings reach the atlas code.

A trial's agent/ folder holds:

    trajectory.json      ATIF, rewritten after every turn: step 1 the tool guide (system) plus one line on
                         the profile that the model was not sent, step 2 the instruction, then one agent
                         step per model call with its tool calls and their observations; the note that
                         precedes a forced last call is a user step of its own
    atlas_actions.jsonl  one line per action the Toolbox ran: arguments, handles returned with their atlas
                         row_ids, what was charged and left, the own-paper audit counters of that result
    calls.jsonl          one line per model call (the spend ledger's record: tokens, cost, stop reason)
    answer.json          the final reply as written

The agent context (result.json `agent_result`) is updated after every turn, so a trial that times out
still reports what it spent: tokens and cost summed over the turns (`n_cache_tokens` is the part of the
input that was read from Anthropic's prompt cache), usage per answering model, and as metadata the last
model call's `model`, `refusal`, `refusal_category`, `stop_reason` (the keys the job reports read), the
trial's total `input_tokens`, `output_tokens`, `cost_usd`, `latency_s`, and

    atlas: {profile, index, index_id, schema_version, task_id, paper_id, own_papers, leakage_rules,
            hidden_records, hidden_end_state_experiments, notes, first_call_wait_s, stop, forced_by,
            turns, timed_out_turns, turned_away_turns, lost_call_turns, calls, actions, reveals,
            hypotheses, errors, calls_not_run, own_paper_records, own_paper_outcomes, own_paper_experiments,
            own_paper_end_states, own_paper_end_states_named, cache_read_input_tokens,
            cache_creation_input_tokens}

`index` is the name of the index's folder and `schema_version` the version of its tables: two builds from
the same source files share their `index_id`, and these two tell them apart. `notes` is what the leakage
view said about its rules on this task (`View.notes`: a rule that hid nothing, experiments hidden with a
blocked record). `first_call_wait_s` is how long after the trial started the loop began: mostly the wait
for a thread of asyncio's default pool, which every running trial holds one of (`harbor_job` refuses more
trials at once than the pool has threads, less a few kept spare). The five `own_paper_*` numbers are the
Toolbox's audit of contact with the question's own paper; a trial touched it when `own_paper_records` or
`own_paper_experiments` is above 0. `own_paper_end_states` counts the experiments of that paper read in
full that one of its records ends in (an outcome shown as a setup, at no reveal) and is a lower bound of
what was readable; `own_paper_end_states_named` counts such experiments wherever a result named them (a
record card and a sibling list show the end state's name beside the handle), the ones read in full
included. The two cache counts are null when the provider reports none.
`timed_out_turns` counts acting turns that ran out of time: what they were billed is in no total.
`turned_away_turns` counts acting turns the provider turned away with a short wait, after which the last
call was forced (atlas/episode.py): no reply was begun, so they were billed nothing.

Time (atlas/episode.py has the loop's side). With D the profile's `deadline_sec` and R its
`final_answer_reserve_sec`, both counted from the start of `run`: the model acts until D - R, the last call
may take until D + 270 s, `run` gives up at D + 285 s, and Harbor's own timeout for the agent, which
`harbor_job` writes, is D + 300 s. A trial that has no answer when its time is over raises
`AtlasTimeLimit`, and so does one whose answer is written but not yet uploaded by D + 285 s: the upload is
inside the same limit (it needs a thread of the pool too, and can wait for one). A failure of the harness
itself (a profile the index does not fit, a leakage rule that cannot be applied to the task, an error
inside the loop, an answer that could not be written or uploaded, whatever the environment's copy raised:
a `TimeoutError` of its own, an `OSError`) raises `AtlasHarnessError`. A fault inside an action does not:
the Toolbox answers it `bad_argument` and the trial goes on. `harbor_job` writes
an error policy for both: not retried, not graded, no valid reward, so neither is counted as a model's
zero (Harbor's own timeout would be). scripts/atlas_job_report.py counts the `AtlasTimeLimit` trials per
model beside the means they are left out of.

    uv run python -m p2c_task_re.harbor_job configs/harbor/atlas_poc.yaml --agent atlas \\
        --atlas-profile configs/atlas/poc_none.yaml --dataset outputs/datasets/m1_bench_defs_rewardkit \\
        --roster configs/models/bench.yaml --job-name atlas-poc-none -n 6
    uv run harbor run -c configs/harbor/atlas_poc.yaml -y
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import ApiError
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    ToolCall,
    Trajectory,
)
from harbor.models.trajectories import Step as AtifStep
from pydantic import Field

from p2c_task_re import __version__, llm
from p2c_task_re.atlas.config import AtlasProfile, manifest_index_id
from p2c_task_re.atlas.episode import Episode, EpisodeCancelled, Step, cache_tokens, run_episode
from p2c_task_re.atlas.store import AtlasStore
from p2c_task_re.atlas.tools import Toolbox, open_toolbox
from p2c_task_re.atlas.view import TaskRef
from p2c_task_re.harbor_agent import ANSWER_PATH, solver_spec
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import RoleSpec, SolverEffort, ToolSpec

__all__ = [
    "AtlasAgent",
    "AtlasHarnessError",
    "AtlasOptions",
    "AtlasTimeLimit",
    "RUN_MARGIN_SEC",
    "atlas_summary",
    "task_ref",
    "trajectory_of",
]

TRAJECTORY = "trajectory.json"
ACTIONS_LOG = "atlas_actions.jsonl"
CALLS_LOG = "calls.jsonl"
ANSWER = "answer.json"
NOT_SENT = "[not sent to the model]"  # marks the profile line of the trajectory's first step
# `run` gives up this long after the profile's deadline: after the loop's last call must have ended
# (episode.FINAL_MARGIN_SEC) and before Harbor's own timeout (harbor_job.ATLAS_TIMEOUT_MARGIN_SEC), which
# would grade the missing answer as a zero.
RUN_MARGIN_SEC = 285.0
# Every running trial holds one thread from its first model call to its last, nearly all of it waiting for a
# provider. The episodes have a pool of their own, so that how many trials run at once is not bound by
# asyncio's default pool (32 threads at most), and the copies of an environment, which use that pool, never
# wait behind an episode. Threads are started as they are needed.
EPISODE_THREADS = 288
EPISODE_POOL = ThreadPoolExecutor(EPISODE_THREADS, thread_name_prefix="atlas-episode")


class AtlasHarnessError(RuntimeError):
    """The harness failed, not the model: the trial has no answer and must not count as a zero."""


class AtlasTimeLimit(RuntimeError):
    """The trial's time was over before its answer was handed in: the last model call did not end in the
    time it had, the whole episode outran the profile's deadline, or the upload of the answer was not
    done by then. Not a model's zero and not worth a rerun (harbor_job's error policy: no retry, not
    graded, no valid reward); the job report counts them."""


class AtlasOptions(AgentOptions):
    """The `kwargs` of AtlasAgent."""

    reasoning_effort: SolverEffort | None = Field(
        default=None, description="Override the model's effort (default: the roster's, else high)."
    )
    max_tokens: int | None = Field(
        default=None, gt=0, description="Override the model's output cap (default: the roster's)."
    )
    atlas: AtlasProfile = Field(
        description="The atlas profile (configs/atlas/*.yaml, resolved) as a mapping; harbor_job writes it."
    )


class AtlasAgent(BaseAgent):
    """Answer after a loop of read-only atlas queries. Executes nothing a model wrote."""

    capabilities = AgentCapabilities(reasoning_effort=True, atif=True)
    options_model = AtlasOptions
    options: AtlasOptions

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        self.spec = solver_spec(model_name, self.options.reasoning_effort, self.options.max_tokens)
        self.profile = self.options.atlas

    @staticmethod
    def name() -> str:
        return "p2c-atlas"

    def version(self) -> str:
        return __version__

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None, env: Mapping[str, str] | None = None) -> None:
        """Refuse unknown options, and a profile whose index is missing or is not the one it pins."""
        options = cls.parse_options(kwargs, env)
        assert isinstance(options, AtlasOptions)
        manifest_index_id(options.atlas)

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: inference and the atlas queries run on the Harbor host."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        task = task_ref(environment)
        gave_up = threading.Event()
        # Harbor's timeout counts from here, so the trial's time does too: a trial that waits for a thread
        # of the pool has that much less of it.
        started = time.monotonic()
        limit = self.profile.budgets.deadline_sec + RUN_MARGIN_SEC
        try:
            worker = asyncio.get_running_loop().run_in_executor(
                EPISODE_POOL,
                contextvars.copy_context().run,
                lambda: self._episode(instruction, task, context, started, gave_up.is_set),
            )
        except RuntimeError as exc:  # no thread can be started: the host's failure, not a model's zero
            raise AtlasHarnessError(f"the episode could not be started: {exc}") from exc
        try:
            episode = await asyncio.wait_for(worker, limit)
        except TimeoutError as exc:
            raise AtlasTimeLimit(f"no answer {limit:g} s after the trial started") from exc
        except llm.RetryAfterTooLong as exc:
            # The provider turned a call away for longer than the call had: its failure, not the trial's
            # time running out. An ApiError like any failed call, so Harbor runs the trial again.
            raise ApiError(str(exc)) from exc
        except llm.LLMTimeout as exc:  # the last call's: the loop handles an acting turn's own
            raise AtlasTimeLimit(str(exc)) from exc
        except llm.LLMError as exc:
            raise ApiError(str(exc)) from exc
        finally:
            gave_up.set()  # after a timeout, ours or Harbor's, the worker thread makes no further model call
        # The model has answered. Whatever keeps the answer from being handed in from here on is the
        # host's failure: left as it is, Harbor would grade the missing answer as a zero (it takes any
        # TimeoutError of `run` for its own agent timeout, and grades a plain failure by default).
        answer = self.logs_dir / ANSWER
        try:
            answer.write_text(episode.answer_text, encoding="utf-8")
        except Exception as exc:
            raise AtlasHarnessError(
                f"the answer could not be written to {answer.name} of the agent's folder: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        # The upload is inside the trial's time too. It can wait for a thread of the pool (an environment
        # copies in one), and a wait that ran into Harbor's timeout would grade a missing answer as a zero.
        in_time = asyncio.timeout(started + limit - time.monotonic())
        try:
            async with in_time:
                await environment.upload_file(answer, ANSWER_PATH)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and in_time.expired():
                raise AtlasTimeLimit(
                    f"the answer was not uploaded {limit:g} s after the trial started (it is in "
                    f"{answer.name} of the agent's folder)"
                ) from exc
            # The environment's own error, a timeout of its own included: not the trial's time limit.
            raise AtlasHarnessError(
                f"the answer could not be uploaded (it is in {answer.name} of the agent's folder): "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _episode(
        self,
        instruction: str,
        task: TaskRef,
        context: AgentContext,
        started: float,
        cancelled: Callable[[], bool],
    ) -> Episode:
        """The whole episode, in a worker thread: open the atlas for this task, loop, record each turn.
        `started` is the `time.monotonic()` reading at which `run` began."""
        try:
            toolbox = open_toolbox(self.profile, task)
            recorder = _Recorder(self, instruction, toolbox, context, wait_s=time.monotonic() - started)
            episode = run_episode(
                self.spec,
                instruction,
                toolbox,
                self.profile,
                ledger=Ledger(self.logs_dir / CALLS_LOG),
                deadline=started + self.profile.budgets.deadline_sec,
                on_step=recorder.step,
                cancelled=cancelled,
            )
            recorder.finish(episode)
        except (llm.LLMError, EpisodeCancelled):
            raise
        except Exception as exc:
            raise AtlasHarnessError(f"{type(exc).__name__}: {exc}") from exc
        return episode


def task_ref(environment: BaseEnvironment) -> TaskRef:
    """The question a trial is answering: the task's short name and the `paper_id` of its task.toml.

    Harbor gives an environment the task's `environment/` folder; task.toml is beside it. A task without
    a `paper_id` gives `paper_id=None`, which a leakage rule that needs it refuses (atlas/view.py).
    """
    task_dir = Path(environment.environment_dir).parent
    task_id = environment.environment_name or task_dir.name
    path = task_dir / "task.toml"
    if not path.is_file():
        return TaskRef(task_id=task_id)
    try:
        metadata = tomllib.loads(path.read_text(encoding="utf-8")).get("metadata") or {}
    except (OSError, ValueError) as exc:
        raise AtlasHarnessError(f"cannot read {path}: {exc}") from exc
    paper_id = metadata.get("paper_id")
    return TaskRef(task_id=task_id, paper_id=paper_id if isinstance(paper_id, str) and paper_id else None)


def atlas_summary(
    profile: AtlasProfile,
    toolbox: Toolbox,
    steps: Sequence[Step],
    *,
    stop: str | None = None,
    forced_by: str | None = None,
    wait_s: float | None = None,
) -> dict[str, Any]:
    """The `atlas` block of the agent metadata: what the trial ran under and what it used so far.
    `wait_s` is how long after the trial's start the loop began (None: not measured)."""
    described = toolbox.view.describe()
    counters = toolbox.counters()
    replies = [step.completion for step in steps]
    store = AtlasStore.open(profile.index)  # opened once per process: the one the toolbox reads
    return {
        "profile": profile.name,
        # Which index: two builds from the same source files share `index_id`, so the folder's name (not
        # its path) and the version of the tables are recorded beside it.
        "index": store.path.parent.name,
        "index_id": profile.index_id,
        "schema_version": store.meta().get("schema_version"),
        "task_id": described["task_id"],
        "paper_id": described["paper_id"],
        "own_papers": described["own_papers"],  # atlas papers that are the question's own (0: not in it)
        "leakage_rules": described["rules"],
        "hidden_records": described["hidden_records"],
        "hidden_end_state_experiments": described["hidden_end_state_experiments"],
        "notes": described["notes"],  # what the leakage view said about its rules on this task
        "first_call_wait_s": None if wait_s is None else round(wait_s, 3),
        "stop": stop,
        "forced_by": forced_by,
        "turns": len(steps),
        "timed_out_turns": sum(step.timed_out for step in steps),  # ran out of time: billed, in no total
        "turned_away_turns": sum(step.turned_away for step in steps),  # told to wait: billed nothing
        "lost_call_turns": sum(step.lost_call for step in steps),  # the announced call did not arrive
        "calls": counters["calls"],
        "actions": counters["actions"],
        "reveals": counters["reveals"],
        "hypotheses": counters["hypotheses"],
        "errors": counters["errors"],
        "calls_not_run": sum(not action.ran for step in steps for action in step.actions),
        "own_paper_records": counters["own_paper_records"],
        "own_paper_outcomes": counters["own_paper_outcomes"],
        "own_paper_experiments": counters["own_paper_experiments"],
        "own_paper_end_states": counters["own_paper_end_states"],  # read in full: a lower bound
        "own_paper_end_states_named": counters["own_paper_end_states_named"],  # named anywhere in a result
        # Parts of the input tokens, as Anthropic's prompt cache counts them; None: no call reported any.
        "cache_read_input_tokens": cache_tokens(replies, "cache_read_input_tokens"),
        "cache_creation_input_tokens": cache_tokens(replies, "cache_creation_input_tokens"),
    }


def total_cost(steps: Sequence[Step]) -> float | None:
    """The cost of the turns, or None when any of them has no known price (a part is not the total)."""
    costs = [step.cost_usd for step in steps]
    return None if None in costs else sum(cost for cost in costs if cost is not None)


def trajectory_of(
    instruction: str,
    steps: Sequence[Step],
    spec: RoleSpec,
    *,
    guide: str,
    profile_line: str,
    tools: Sequence[ToolSpec],
    started: str,
    agent: str,
    version: str,
    model_name: str | None,
    summary: dict[str, Any] | None = None,
) -> Trajectory:
    """The episode so far as an ATIF trajectory.

    Step 1 is the system message the model was sent (`guide`; none when no action is offered) followed by
    `profile_line`, which it was not sent; step 2 is the instruction. Each model call is one agent step
    whose tool calls carry their observations; the note before a forced last call is a user step. A call
    that ran out of time is a step too, empty, with `timed_out` under its `extra`, and so is one the
    provider told to wait (`turned_away`). `model_name` is the name Harbor was given, which is the one
    its viewer can price; the model that answered is under each step's `extra`.
    """
    first = f"{guide}\n\n{profile_line}" if guide else profile_line
    cached = cache_tokens([step.completion for step in steps], "cache_read_input_tokens")
    atif = [
        AtifStep(step_id=1, timestamp=started, source="system", message=first),
        AtifStep(step_id=2, timestamp=started, source="user", message=instruction),
    ]
    for step in steps:
        if step.note is not None:
            atif.append(
                AtifStep(
                    step_id=len(atif) + 1,
                    timestamp=step.asked_at,
                    source="user",
                    message=step.note,
                    extra={"harness_note": True, "forced_by": step.forced_by},
                )
            )
        why_not = "the reply was cut off" if not step.kept else "this reply ended the episode"
        results = [
            ObservationResult(
                source_call_id=action.call_id,
                content=action.observation if action.ran or action.observation else f"[not run: {why_not}]",
                extra={
                    "ran": action.ran,
                    "error": action.error,
                    "seq": action.log["seq"] if action.log else None,
                    "charged": action.log["charged"] if action.log else None,
                },
            )
            for action in step.actions
        ]
        atif.append(
            AtifStep(
                step_id=len(atif) + 1,
                timestamp=step.answered_at,
                source="agent",
                model_name=model_name,
                reasoning_effort=spec.effort,
                message=step.text,
                tool_calls=[
                    ToolCall(
                        tool_call_id=action.call_id, function_name=action.name, arguments=action.arguments
                    )
                    for action in step.actions
                ]
                or None,
                observation=Observation(results=results) if results else None,
                metrics=Metrics(
                    prompt_tokens=step.input_tokens,
                    completion_tokens=step.output_tokens,
                    cached_tokens=step.completion.cache_read_input_tokens,
                    cost_usd=step.cost_usd,
                    extra=_cache_written(step),
                ),
                llm_call_count=1,
                extra={
                    "turn": step.turn,
                    "forced_by": step.forced_by,
                    "kept_in_history": step.kept,
                    "timed_out": step.timed_out,
                    "turned_away": step.turned_away,
                    "lost_call": step.lost_call,
                    **step.completion.model_dump(
                        exclude={"text", "parsed", "input_tokens", "output_tokens", "cost_usd"}
                    ),
                },
            )
        )
    return Trajectory(
        agent=Agent(
            name=agent,
            version=version,
            model_name=model_name,
            tool_definitions=[
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
            or None,
        ),
        steps=atif,
        final_metrics=FinalMetrics(
            total_prompt_tokens=sum(step.input_tokens for step in steps),
            total_completion_tokens=sum(step.output_tokens for step in steps),
            total_cached_tokens=cached,
            total_cost_usd=total_cost(steps) if steps else None,
            total_steps=len(atif),
            extra={"atlas": summary} if summary is not None else None,
        ),
    )


def _cache_written(step: Step) -> dict[str, int] | None:
    """The tokens a call wrote to the prompt cache, for the `extra` of its step's metrics (ATIF has a
    field for the tokens read from it only)."""
    written = step.completion.cache_creation_input_tokens
    return None if written is None else {"cache_creation_input_tokens": written}


class _Recorder:
    """Writes one trial's files and keeps Harbor's agent context current, turn by turn."""

    def __init__(
        self,
        agent: AtlasAgent,
        instruction: str,
        toolbox: Toolbox,
        context: AgentContext,
        *,
        wait_s: float | None = None,
    ) -> None:
        self.agent = agent
        self.instruction = instruction
        self.toolbox = toolbox
        self.context = context
        self.wait_s = wait_s
        self.steps: list[Step] = []
        self.started = datetime.now(UTC).isoformat()
        self.guide = toolbox.guide()
        self.tools = toolbox.specs()
        # The profile as the trial uses it: an unpinned profile gets the id of the index that was opened.
        index_id = agent.profile.index_id or AtlasStore.open(agent.profile.index).index_id
        self.profile = agent.profile.model_copy(update={"index_id": index_id})
        self.profile_line = f"{NOT_SENT} {self.profile.summary()}"
        (agent.logs_dir / ACTIONS_LOG).write_text("", encoding="utf-8")
        self._write()

    def step(self, step: Step) -> None:
        """`run_episode`'s `on_step`: one more turn is over."""
        self.steps.append(step)
        with (self.agent.logs_dir / ACTIONS_LOG).open("a", encoding="utf-8") as log:
            for action in step.actions:
                if action.log is not None:
                    line = {"turn": step.turn, "call_id": action.call_id, **action.log}
                    log.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._write()

    def finish(self, episode: Episode) -> None:
        self._write(stop=episode.stop, forced_by=episode.forced_by)

    def _write(self, *, stop: str | None = None, forced_by: str | None = None) -> None:
        summary = atlas_summary(
            self.profile, self.toolbox, self.steps, stop=stop, forced_by=forced_by, wait_s=self.wait_s
        )
        self._record(summary)
        trajectory = trajectory_of(
            self.instruction,
            self.steps,
            self.agent.spec,
            guide=self.guide,
            profile_line=self.profile_line,
            tools=self.tools,
            started=self.started,
            agent=self.agent.name(),
            version=self.agent.version(),
            model_name=self.agent.model_name,
            summary=summary,
        )
        # Written beside the file and moved over it, so a viewer never reads half a trajectory.
        path = self.agent.logs_dir / TRAJECTORY
        partial = path.with_suffix(".tmp")
        partial.write_text(trajectory.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        partial.replace(path)

    def _record(self, summary: dict[str, Any]) -> None:
        """Tokens, cost, the answering models and the atlas summary into Harbor's agent context."""
        steps, context = self.steps, self.context
        context.n_input_tokens = sum(step.input_tokens for step in steps)
        # The part of the input that was read from the prompt cache (Anthropic with tools; 0 where no
        # provider reports one). Left unset, Harbor's viewer totals no tokens.
        context.n_cache_tokens = sum(step.completion.cache_read_input_tokens or 0 for step in steps)
        context.n_output_tokens = sum(step.output_tokens for step in steps)
        context.cost_usd = total_cost(steps)
        usage: dict[str, ModelUsage] = {}
        unpriced: set[str] = set()
        for step in steps:
            model = usage.setdefault(step.completion.model, ModelUsage(cost_usd=0.0))
            model.n_input_tokens += step.input_tokens
            model.n_cache_tokens += step.completion.cache_read_input_tokens or 0
            model.n_output_tokens += step.output_tokens
            if step.cost_usd is None:
                unpriced.add(step.completion.model)
            else:
                model.cost_usd = (model.cost_usd or 0.0) + step.cost_usd
        for name in unpriced:
            usage[name].cost_usd = None
        context.model_usage = usage
        last = steps[-1].completion.model_dump(exclude={"text", "parsed"}) if steps else {}
        context.metadata = {
            **last,
            "input_tokens": context.n_input_tokens,
            "output_tokens": context.n_output_tokens,
            "cost_usd": context.cost_usd,
            "latency_s": round(sum(step.latency_s for step in steps), 3),
            "atlas": summary,
        }
