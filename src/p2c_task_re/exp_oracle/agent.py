"""OracleAgent: a solver that may run experiments through the experiment oracle before it answers, as a
Harbor agent on the host (`p2c-exp-oracle`).

It is the atlas agent (`harbor_atlas_agent.AtlasAgent`, which this module reads from and does not change)
with the oracle's toolbox and loop: the model is sent the instruction verbatim with the oracle guide as the
system message, each tool call it makes is one of the three fixed read-only oracle tools of
`exp_oracle.tools` (`query_experiment`, `open_experiment`, `submit_answer`), and the answer envelope the
loop ends with (`exp_oracle.episode`) is uploaded to /app/output/answer.json. Nothing a model wrote is run.

Options (`agents[].kwargs` of a job config; unknown keys are refused before any trial starts):

    reasoning_effort   override the model's effort (default: the roster's, else high)
    max_tokens         override the model's output cap (default: the roster's)
    oracle             the oracle profile as a mapping (configs/exp_oracle/*.yaml, resolved)

`python -m p2c_task_re.harbor_job --agent exp-oracle --oracle-profile configs/exp_oracle/<file>.yaml` writes
them into a job config.

The question is read from the task's task.toml: the task's short name, `[metadata].paper_id` (for the
leakage rules and the own-paper audit) and `[metadata].answer_schema` (the JSON schema of the `answer`
object, as a JSON string or a TOML table; without it any object is an answer). The agent never reads the
task's tests/.

A trial's agent/ folder holds:

    trajectory.json       ATIF, rewritten after every turn (`harbor_atlas_agent.trajectory_of`): step 1 the
                          oracle guide plus one line on the profile the model was not sent, step 2 the
                          instruction, then one agent step per model call; harness notes (a nudge, the
                          note before the forced last call) are user steps. `final_metrics.extra.oracle`
                          is the metadata block below.
    oracle_actions.jsonl  one line per tool call the toolbox ran (its log line) with turn and call id
    calls.jsonl           one line per model call (the spend ledger)
    answer.json           the episode's `answer_text`: the envelope as JSON, or the raw last reply

The agent context holds tokens, cost and usage per answering model as AtlasAgent's does, and as metadata
the last call's fields, the totals and

    oracle: {profile, index, index_id, schema_version, task_id, paper_id, own_papers, leakage_rules,
             hidden_papers, hidden_records, hidden_end_state_experiments, notes, answer_schema,
             first_call_wait_s, stop, forced_by, answer_source, turns, timed_out_turns, turned_away_turns,
             lost_call_turns, calls, charged, queries, opens, labels, relaxed, invalid_answers, nudges,
             errors, calls_not_run, own_paper_*, blocklist_rows, cache_read_input_tokens,
             cache_creation_input_tokens}

(`answer_schema` is whether the task carried one.) Errors map as AtlasAgent's do: a failed model call is
Harbor's `ApiError` (retried); the last call out of time, or no answer by D + RUN_MARGIN_SEC, is
`OracleTimeLimit`; a fault of the harness (the profile, the index, a leakage rule, the own-paper audit, the
answer's write or upload) is `OracleHarnessError`. harbor_job's error policy neither retries nor grades
the two.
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
from typing import TYPE_CHECKING, Any

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import ApiError
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext, ModelUsage
from pydantic import Field

from p2c_task_re import __version__, llm
from p2c_task_re.atlas.config import manifest_index_id
from p2c_task_re.atlas.episode import EpisodeCancelled, Step, cache_tokens
from p2c_task_re.atlas.store import AtlasStore
from p2c_task_re.atlas.view import TaskRef
from p2c_task_re.exp_oracle.config import OracleProfile, as_atlas_profile
from p2c_task_re.exp_oracle.episode import NUDGE, OracleEpisode, run_oracle_episode
from p2c_task_re.exp_oracle.errors import OracleHarnessError, OracleTimeLimit
from p2c_task_re.harbor_agent import ANSWER_PATH, solver_spec
from p2c_task_re.harbor_atlas_agent import NOT_SENT, total_cost, trajectory_of
from p2c_task_re.ledger import Ledger
from p2c_task_re.llm import SolverEffort

if TYPE_CHECKING:
    from p2c_task_re.exp_oracle.tools import OracleToolbox

__all__ = [
    "AGENT_NAME",
    "EPISODE_POOL",
    "EPISODE_THREADS",
    "OracleAgent",
    "OracleOptions",
    "RUN_MARGIN_SEC",
    "oracle_summary",
    "oracle_task",
]

AGENT_NAME = "p2c-exp-oracle"
TRAJECTORY = "trajectory.json"
ACTIONS_LOG = "oracle_actions.jsonl"
CALLS_LOG = "calls.jsonl"
ANSWER = "answer.json"
# `run` gives up this long after the profile's deadline: after the loop's last call must have ended
# (atlas.episode.FINAL_MARGIN_SEC, plus the retry without a schema, which only runs in what is left of it)
# and before Harbor's own timeout (harbor_job.ATLAS_TIMEOUT_MARGIN_SEC).
RUN_MARGIN_SEC = 285.0
# The episodes' own pool, as the atlas agent's (harbor_atlas_agent.EPISODE_THREADS): every running trial
# holds one thread from its first model call to its last. harbor_job refuses an `-n` above it less its spare.
EPISODE_THREADS = 288
EPISODE_POOL = ThreadPoolExecutor(EPISODE_THREADS, thread_name_prefix="oracle-episode")


def open_toolbox(profile: OracleProfile, task: TaskRef, answer_schema: dict | None) -> OracleToolbox:
    """`exp_oracle.tools.open_toolbox`, imported when a trial starts (tests put a stand-in here)."""
    from p2c_task_re.exp_oracle.tools import open_toolbox as opened

    return opened(profile, task, answer_schema)


class OracleOptions(AgentOptions):
    """The `kwargs` of OracleAgent."""

    reasoning_effort: SolverEffort | None = Field(
        default=None, description="Override the model's effort (default: the roster's, else high)."
    )
    max_tokens: int | None = Field(
        default=None, gt=0, description="Override the model's output cap (default: the roster's)."
    )
    oracle: OracleProfile = Field(
        description=(
            "The oracle profile (configs/exp_oracle/*.yaml, resolved) as a mapping; harbor_job writes it."
        )
    )


class OracleAgent(BaseAgent):
    """Answer after a loop of read-only experiment-oracle queries. Executes nothing a model wrote."""

    capabilities = AgentCapabilities(reasoning_effort=True, atif=True)
    options_model = OracleOptions
    options: OracleOptions

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        self.spec = solver_spec(model_name, self.options.reasoning_effort, self.options.max_tokens)
        self.profile = self.options.oracle

    @staticmethod
    def name() -> str:
        return AGENT_NAME

    def version(self) -> str:
        return __version__

    @classmethod
    def preflight(cls, kwargs: dict[str, Any] | None = None, env: Mapping[str, str] | None = None) -> None:
        """Refuse unknown options, and a profile whose index is missing or is not the one it pins."""
        options = cls.parse_options(kwargs, env)
        assert isinstance(options, OracleOptions)
        manifest_index_id(as_atlas_profile(options.oracle))

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: inference and the oracle run on the Harbor host."""

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        task, answer_schema = oracle_task(environment)
        gave_up = threading.Event()
        started = time.monotonic()  # Harbor's timeout counts from here, so the trial's time does too
        limit = self.profile.budgets.deadline_sec + RUN_MARGIN_SEC
        try:
            worker = asyncio.get_running_loop().run_in_executor(
                EPISODE_POOL,
                contextvars.copy_context().run,
                lambda: self._episode(instruction, task, answer_schema, context, started, gave_up.is_set),
            )
        except RuntimeError as exc:
            raise OracleHarnessError(f"the episode could not be started: {exc}") from exc
        try:
            episode = await asyncio.wait_for(worker, limit)
        except TimeoutError as exc:
            raise OracleTimeLimit(f"no answer {limit:g} s after the trial started") from exc
        except llm.RetryAfterTooLong as exc:
            raise ApiError(str(exc)) from exc
        except llm.LLMTimeout as exc:  # the last call's: the loop handles an acting turn's own
            raise OracleTimeLimit(str(exc)) from exc
        except llm.LLMError as exc:
            raise ApiError(str(exc)) from exc
        finally:
            gave_up.set()  # after a timeout, ours or Harbor's, the worker makes no further model call
        answer = self.logs_dir / ANSWER
        try:
            answer.write_text(episode.answer_text, encoding="utf-8")
        except Exception as exc:
            raise OracleHarnessError(
                f"the answer could not be written to {answer.name} of the agent's folder: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        in_time = asyncio.timeout(started + limit - time.monotonic())
        try:
            async with in_time:
                await environment.upload_file(answer, ANSWER_PATH)
        except Exception as exc:
            if isinstance(exc, TimeoutError) and in_time.expired():
                raise OracleTimeLimit(
                    f"the answer was not uploaded {limit:g} s after the trial started (it is in "
                    f"{answer.name} of the agent's folder)"
                ) from exc
            raise OracleHarnessError(
                f"the answer could not be uploaded (it is in {answer.name} of the agent's folder): "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _episode(
        self,
        instruction: str,
        task: TaskRef,
        answer_schema: dict | None,
        context: AgentContext,
        started: float,
        cancelled: Callable[[], bool],
    ) -> OracleEpisode:
        """The whole episode, in a worker thread: open the oracle for this task, loop, record each turn."""
        try:
            toolbox = open_toolbox(self.profile, task, answer_schema)
            recorder = _Recorder(self, instruction, toolbox, context, wait_s=time.monotonic() - started)
            episode = run_oracle_episode(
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
        except (llm.LLMError, EpisodeCancelled, OracleHarnessError):
            raise
        except Exception as exc:
            raise OracleHarnessError(f"{type(exc).__name__}: {exc}") from exc
        return episode


def oracle_task(environment: BaseEnvironment) -> tuple[TaskRef, dict | None]:
    """The question a trial answers and the schema of its answer object, from the task's task.toml: the
    task's short name, `[metadata].paper_id`, and `[metadata].answer_schema` (a JSON string or a table;
    None when the task has none). A task.toml that cannot be read, or a schema that is not a JSON object,
    is a harness error."""
    task_dir = Path(environment.environment_dir).parent
    task_id = environment.environment_name or task_dir.name
    path = task_dir / "task.toml"
    if not path.is_file():
        return TaskRef(task_id=task_id), None
    try:
        metadata = tomllib.loads(path.read_text(encoding="utf-8")).get("metadata") or {}
    except (OSError, ValueError) as exc:
        raise OracleHarnessError(f"cannot read {path}: {exc}") from exc
    paper_id = metadata.get("paper_id")
    task = TaskRef(task_id=task_id, paper_id=paper_id if isinstance(paper_id, str) and paper_id else None)
    schema = metadata.get("answer_schema")
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError as exc:
            raise OracleHarnessError(f"{path}: metadata.answer_schema is not JSON: {exc}") from exc
    if schema is not None and not isinstance(schema, dict):
        raise OracleHarnessError(f"{path}: metadata.answer_schema is not a JSON object")
    return task, schema


def oracle_summary(
    profile: OracleProfile,
    toolbox: OracleToolbox,
    steps: Sequence[Step],
    *,
    episode: OracleEpisode | None = None,
    wait_s: float | None = None,
) -> dict[str, Any]:
    """The `oracle` block of the agent metadata: what the trial ran under and what it used so far.
    `episode` is the finished episode (None while it runs); `wait_s` how long after the trial's start the
    loop began."""
    described = toolbox.view.describe()
    counters = toolbox.counters()
    replies = [step.completion for step in steps]
    store = AtlasStore.open(profile.index)  # opened once per process: the one the toolbox reads
    return {
        "profile": profile.name,
        "index": store.path.parent.name,
        "index_id": profile.index_id,
        "schema_version": store.meta().get("schema_version"),
        "task_id": described["task_id"],
        "paper_id": described["paper_id"],
        "own_papers": described["own_papers"],
        "leakage_rules": described["rules"],
        "hidden_papers": described.get("hidden_papers"),
        "hidden_records": described["hidden_records"],
        "hidden_end_state_experiments": described["hidden_end_state_experiments"],
        "notes": described["notes"],
        "answer_schema": toolbox.answer_schema is not None,
        "first_call_wait_s": None if wait_s is None else round(wait_s, 3),
        "stop": episode.stop if episode else None,
        "forced_by": episode.forced_by if episode else None,
        "answer_source": episode.answer_source if episode else None,
        "turns": len(steps),
        "timed_out_turns": sum(step.timed_out for step in steps),
        "turned_away_turns": sum(step.turned_away for step in steps),
        "lost_call_turns": sum(step.lost_call for step in steps),
        "calls": counters.get("calls"),
        "charged": counters.get("charged"),
        "queries": counters.get("queries"),
        "opens": counters.get("opens"),
        "labels": counters.get("labels"),
        "relaxed": counters.get("relaxed"),
        "invalid_answers": counters.get("invalid_answers"),
        "nudges": sum(step.note == NUDGE for step in steps),
        "errors": counters.get("errors"),
        "calls_not_run": sum(not action.ran for step in steps for action in step.actions),
        **{
            key: value
            for key, value in counters.items()
            if key.startswith("own_paper_") or key == "blocklist_rows"
        },
        "cache_read_input_tokens": cache_tokens(replies, "cache_read_input_tokens"),
        "cache_creation_input_tokens": cache_tokens(replies, "cache_creation_input_tokens"),
    }


class _Recorder:
    """Writes one trial's files and keeps Harbor's agent context current, turn by turn."""

    def __init__(
        self,
        agent: OracleAgent,
        instruction: str,
        toolbox: OracleToolbox,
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
        """`run_oracle_episode`'s `on_step`: one more turn is over."""
        self.steps.append(step)
        with (self.agent.logs_dir / ACTIONS_LOG).open("a", encoding="utf-8") as log:
            for action in step.actions:
                if action.log is not None:
                    line = {"turn": step.turn, "call_id": action.call_id, **action.log}
                    log.write(json.dumps(line, ensure_ascii=False) + "\n")
        self._write()

    def finish(self, episode: OracleEpisode) -> None:
        self._write(episode)

    def _write(self, episode: OracleEpisode | None = None) -> None:
        summary = oracle_summary(self.profile, self.toolbox, self.steps, episode=episode, wait_s=self.wait_s)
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
        )
        # trajectory_of files a summary under "atlas"; this harness's goes under its own name.
        trajectory.final_metrics.extra = {"oracle": summary}
        path = self.agent.logs_dir / TRAJECTORY
        partial = path.with_suffix(".tmp")
        partial.write_text(trajectory.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        partial.replace(path)

    def _record(self, summary: dict[str, Any]) -> None:
        """Tokens, cost, the answering models and the oracle summary into Harbor's agent context."""
        steps, context = self.steps, self.context
        context.n_input_tokens = sum(step.input_tokens for step in steps)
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
            "oracle": summary,
        }
