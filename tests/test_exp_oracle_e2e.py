"""The experiment-oracle harness end to end, offline: a job config written by harbor_job for
`--agent exp-oracle`, the agent Harbor would build from it, and one whole trial of that agent with the
real toolbox on the mini atlas.

Run with `uv run pytest tests/test_exp_oracle_e2e.py -q`.

Only the model and Harbor's environment are stand-ins: `llm.complete` answers from a script (query, open,
submit) and the environment is a task folder in tmp_path that records the upload. The task's task.toml is
written by `exp_oracle.dataset.with_metadata`, as the M1 oracle dataset's are, and the profile hides the
question's own paper and one blocklisted record, as the M1 profiles do. The last tests read real task
folders of the two new datasets when they exist.
"""

from __future__ import annotations

import asyncio
import copy
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("harbor")

import yaml  # noqa: E402
from atlas_fixtures import PAPER_SUFFIX, mini_index, mini_store  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.job.config import JobConfig  # noqa: E402
from harbor.models.trajectories import Trajectory  # noqa: E402
from harbor.utils.trajectory_validator import validate_trajectory  # noqa: E402
from test_exp_oracle_episode import call, reply  # noqa: E402

from p2c_task_re import harbor_job, llm  # noqa: E402
from p2c_task_re.atlas.view import TaskRef  # noqa: E402
from p2c_task_re.exp_oracle import episode as oracle_episode  # noqa: E402
from p2c_task_re.exp_oracle import tools as oracle_tools  # noqa: E402
from p2c_task_re.exp_oracle.agent import OracleAgent, OracleOptions, oracle_task  # noqa: E402
from p2c_task_re.exp_oracle.config import OracleProfile, resolve_profile  # noqa: E402
from p2c_task_re.exp_oracle.dataset import with_metadata  # noqa: E402
from p2c_task_re.families import answer_fields_schema  # noqa: E402
from p2c_task_re.harbor_agent import ANSWER_PATH  # noqa: E402
from p2c_task_re.harbor_env import SAFE_AGENTS  # noqa: E402
from p2c_task_re.llm import Completion  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OWN_PAPER = PAPER_SUFFIX[1]
TASK_NAME = f"{OWN_PAPER}-f1-fwd-01"
INSTRUCTION = "## Question\n\nWhat does ZX-17 do to marker M3?\n\n## Answer format\n\nOne JSON.\n"
SCHEMA = answer_fields_schema("F1", {"markers": ["M3"], "classes": ["up", "down", "unchanged"]})
ENVELOPE = {"answer": {"markers": {"M3": "down"}}, "rationale": "R13 shows M3 down 25%."}
QUERY = {"agents": ["ZX-17"], "readouts": ["M3"]}
BLOCKED = "R34"  # a ZX-17 record of another paper that an unblocked query shows; the blocklist hides it
EXPERIMENT = "E5"  # the experiment of the first match once R34 is hidden
# calls.jsonl is written by the real llm.complete (the ledger), which the script stands in for.
FILES = ["answer.json", "oracle_actions.jsonl", "trajectory.json"]


def row_id_of(handle: str) -> str:
    """The row_id behind an R handle that the unblocked query shows (from the toolbox's log line)."""
    profile = resolve_profile(
        OracleProfile.model_validate(
            {"name": "probe", "index": str(mini_index()), "leakage": {"rules": ["source_paper"]}}
        )
    )
    toolbox = oracle_tools.open_toolbox(profile, TaskRef(TASK_NAME, OWN_PAPER), SCHEMA)
    return toolbox.call("query_experiment", QUERY).log["returned"]["records"][handle]


def make_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """A dataset folder of one task, its task.toml written as the M1 oracle variant writes one, and the
    oracle profile file beside it (source_paper plus a blocklist of one record)."""
    task = tmp_path / "dataset" / TASK_NAME
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "tests" / "gold.json").write_text('{"answer": "GOLD-SENTINEL"}', encoding="utf-8")
    source = f'[task]\nname = "p2c/{TASK_NAME}"\n\n[metadata]\n"family" = "F1"\n"paper_id" = "{OWN_PAPER}"\n'
    added = {"answer_schema": json.dumps(SCHEMA), "answer_word_cap": 250}
    (task / "task.toml").write_text(with_metadata(source, added), encoding="utf-8")
    blocklist = tmp_path / "companions.json"
    blocklist.write_text(json.dumps({TASK_NAME: [row_id_of(BLOCKED)]}), encoding="utf-8")
    profile = tmp_path / "oracle.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "name": "oracle-e2e",
                "index": str(mini_index()),
                "leakage": {"rules": ["source_paper", "blocklist"], "blocklist_path": str(blocklist)},
                "budgets": {"max_calls": 4, "max_turns": 6},
            }
        ),
        encoding="utf-8",
    )
    return task.parent, profile


def write_job(tmp_path: Path, dataset: Path, profile: Path) -> dict:
    """The job file `harbor_job --agent exp-oracle` writes, read back."""
    out = tmp_path / "job.yaml"
    argv = [str(out), "--dataset", str(dataset), "--job-name", "oracle-e2e", "--jobs-dir", str(tmp_path)]
    argv += ["--roster", str(REPO / "configs" / "models" / "bench.yaml"), "--effort", "low", "-n", "2"]
    argv += ["--agent", "exp-oracle", "--oracle-profile", str(profile)]
    assert harbor_job.main(argv) == 0
    return yaml.safe_load(out.read_text(encoding="utf-8"))


class FakeEnvironment:
    def __init__(self, task_dir: Path) -> None:
        self.environment_dir = task_dir / "environment"
        self.environment_name = task_dir.name
        self.uploads: dict[str, str] = {}

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")


class Script:
    def __init__(self, *replies: Completion) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def complete(self, spec: llm.RoleSpec, messages: str | list[dict], **kwargs: Any) -> Completion:
        self.requests.append({"spec": spec, "messages": copy.deepcopy(messages), **kwargs})
        assert self.replies, "the loop asked for more replies than the script holds"
        return self.replies.pop(0)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    fake = Script(
        reply("Looking for ZX-17.", (call("query_experiment", QUERY, "c1"),)),
        reply("Opening it.", (call("open_experiment", {"experiment": EXPERIMENT}, "c2"),)),
        reply("", (call("submit_answer", ENVELOPE, "c3"),)),
    )
    monkeypatch.setattr(llm, "complete", fake.complete)
    return fake


def test_a_job_file_for_the_oracle_agent_builds_an_agent_that_answers_a_task_end_to_end(
    tmp_path: Path, script: Script
) -> None:
    dataset, profile = make_dataset(tmp_path)
    config = write_job(tmp_path, dataset, profile)

    # The job file: every model runs through the oracle agent with the resolved profile.
    entries = [entry for entry in config["agents"] if entry.get("import_path")]
    assert entries and all(entry["import_path"] in SAFE_AGENTS for entry in entries)
    entry = entries[0]
    assert (entry["name"], entry["import_path"]) == (
        "p2c-exp-oracle",
        "p2c_task_re.exp_oracle.agent:OracleAgent",
    )
    options = OracleOptions.model_validate(entry["kwargs"])
    assert options.reasoning_effort == "low" and options.oracle.name == "oracle-e2e"
    assert options.oracle.index == mini_index().resolve() and options.oracle.index_id == mini_store().index_id
    assert entry["override_timeout_sec"] == options.oracle.budgets.deadline_sec + 300
    assert {"OracleHarnessError", "OracleTimeLimit"} <= set(config["override_error_policy"])
    OracleAgent.preflight(entry["kwargs"])
    parsed = JobConfig.model_validate(config)

    # The agent Harbor builds from that entry runs one whole trial.
    logs = tmp_path / "trial" / "agent"
    logs.mkdir(parents=True)
    agent = AgentFactory.create_agent_from_config(parsed.agents[0], logs_dir=logs)
    assert isinstance(agent, OracleAgent)
    environment, context = FakeEnvironment(dataset / TASK_NAME), AgentContext()
    asyncio.run(agent.run(INSTRUCTION, environment, context))

    assert sorted(path.name for path in logs.iterdir()) == FILES
    answer = (logs / "answer.json").read_text(encoding="utf-8")
    assert json.loads(answer) == ENVELOPE and environment.uploads == {ANSWER_PATH: answer}

    # The model was sent the guide, the instruction verbatim and the three tools, with the task's schema.
    first = script.requests[0]
    assert first["messages"] == [{"role": "user", "content": INSTRUCTION}]
    assert first["system"].startswith("You can run experiments")
    assert [spec.name for spec in first["tools"]] == ["query_experiment", "open_experiment", "submit_answer"]
    assert first["tools"][2].parameters["properties"]["answer"]["properties"]["markers"]["required"] == ["M3"]
    assert not script.replies

    # oracle_actions.jsonl: one line per call, with the turn and call id, nothing of the own paper or R34.
    actions = [json.loads(line) for line in (logs / "oracle_actions.jsonl").read_text().splitlines()]
    assert [(a["turn"], a["call_id"], a["tool"], a["seq"]) for a in actions] == [
        (1, "c1", "query_experiment", 1),
        (2, "c2", "open_experiment", 2),
        (3, "c3", "submit_answer", 3),
    ]
    assert [a["charged"] for a in actions] == [1, 1, 0] and all(a["error"] is None for a in actions)
    shown = actions[0]["returned"]["records"]
    assert shown and BLOCKED not in shown and EXPERIMENT in actions[0]["returned"]["experiments"]
    assert all(a[key] == 0 for a in actions for key in a if key.startswith("own_paper_"))
    assert "GOLD-SENTINEL" not in "".join(path.read_text() for path in logs.iterdir())

    # trajectory.json: valid ATIF, one agent step per model call, the oracle block under final_metrics.
    raw = json.loads((logs / "trajectory.json").read_text(encoding="utf-8"))
    assert validate_trajectory(raw)
    trajectory = Trajectory.model_validate(raw)
    assert trajectory.agent.name == "p2c-exp-oracle"
    agent_steps = [step for step in trajectory.steps if step.source == "agent"]
    assert [[c.function_name for c in step.tool_calls or []] for step in agent_steps] == [
        ["query_experiment"],
        ["open_experiment"],
        ["submit_answer"],
    ]
    observation = json.loads(agent_steps[0].observation.results[0].content)
    assert observation["budget"] == {"calls_left": 3, "replies_left": 5}
    assert BLOCKED not in json.dumps(observation)

    # The oracle metadata block, the same in the agent context and the trajectory.
    oracle = context.metadata["oracle"]
    assert trajectory.final_metrics.extra == {"oracle": oracle}
    assert (oracle["profile"], oracle["task_id"], oracle["paper_id"]) == ("oracle-e2e", TASK_NAME, OWN_PAPER)
    assert oracle["index"] == mini_index().name and oracle["index_id"] == mini_store().index_id
    assert oracle["leakage_rules"] == ["source_paper", "blocklist"] and oracle["answer_schema"] is True
    assert (oracle["stop"], oracle["forced_by"], oracle["answer_source"]) == (
        "submitted",
        None,
        "submit_answer",
    )
    assert (oracle["turns"], oracle["calls"], oracle["charged"], oracle["queries"], oracle["opens"]) == (
        3,
        3,
        2,
        1,
        1,
    )
    assert (oracle["invalid_answers"], oracle["nudges"], oracle["errors"], oracle["calls_not_run"]) == (
        0,
        0,
        {},
        0,
    )
    assert sum(oracle["labels"].values()) == len(shown)
    own = {key: value for key, value in oracle.items() if key.startswith("own_paper_")}
    assert own and set(own.values()) == {0}
    # The audit's own read of the blocklist (R34) and the own paper held nothing back.
    assert oracle["blocklist_rows"] == 0 and not any("blocklist_rows" in a for a in actions)
    assert context.n_input_tokens == 3000 and context.cost_usd == pytest.approx(0.009)


@pytest.mark.parametrize(
    ("family", "core"),
    [
        ("F1", {"markers": ["BRD2", "MYC"], "classes": ["up", "down", "unchanged"]}),
        ("F2", {"arms": ["arm_a", "arm_b"], "values": ["G1", "S"]}),
        ("F3", {"arms": ["A", "B", "C"]}),
        ("F4", {"options": ["A", "B", "C", "D"]}),
        ("F5", {}),
        ("F7", {}),
    ],
)
def test_the_loop_and_the_toolbox_take_the_same_answers(family: str, core: dict) -> None:
    """An answer found in a reply's text (episode.py) and one handed to submit_answer (tools.py) are
    checked by two small validators; they must accept and refuse the same values."""
    schema = answer_fields_schema(family, core)
    values: list[Any] = [{}, [], "A", None, {"x": 1}]
    for key, spec in (schema.get("properties") or {}).items():
        values += [
            {key: probe} for probe in (None, "A", "up", [], [["A"]], [["Z"]], [[]], ["A"], {}, 3, True)
        ]
        if spec.get("type") == "object":
            for inner in spec.get("properties") or {}:
                values += [{key: {inner: probe}} for probe in ("up", "down", "G1", "nope", 1)]
    for value in values:
        loop = not oracle_episode.answer_problems(value, schema)
        toolbox = not oracle_tools.answer_problems(schema, value)
        assert loop == toolbox, (family, value)


DATASETS = REPO / "outputs" / "datasets"


@pytest.mark.parametrize("dataset", ["m1_bench_defs_oracle", "atlas_native_v1"])
def test_the_agent_reads_the_new_datasets_task_files(dataset: str) -> None:
    """Every task.toml of the two new datasets gives the agent a paper_id and an answer schema; for M1 the
    schema is the one the task's rubric gives (read here only to check; the agent never reads tests/)."""
    root = DATASETS / dataset
    if not root.is_dir():
        pytest.skip(f"{root} is not built")
    tasks = sorted(path.parent for path in root.glob("*/task.toml"))
    if dataset == "atlas_native_v1":
        tasks = tasks[:: max(1, len(tasks) // 200)]  # a spread sample of the 4,637
    assert tasks
    for task in tasks:
        ref, schema = oracle_task(FakeEnvironment(task))
        metadata = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))["metadata"]
        assert ref == TaskRef(task.name, metadata["paper_id"]) and isinstance(schema, dict)
        if dataset == "m1_bench_defs_oracle":
            rubric = json.loads((task / "tests" / "rubric.json").read_text(encoding="utf-8"))
            assert schema == answer_fields_schema(rubric["family"], rubric["core"])
        else:
            assert schema["properties"]["choice"]["enum"][0] == "A"
