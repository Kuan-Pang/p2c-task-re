"""The oracle's three tools: their schemas, what they return and what they cost.

    toolbox = open_toolbox(profile, TaskRef(task_id, paper_id), answer_schema)   # one per trial
    system = toolbox.guide()                 # the system prompt (docs/experiment_oracle_plan.md, section 3)
    reply = llm.complete(spec, history, role="solver", system=system, tools=toolbox.specs())
    toolbox.replies_left = replies_left      # the episode sets it before every turn
    for call in reply.tool_calls:
        result = toolbox.call(call.name, call.arguments)
        result.text                          # the observation as JSON text, what the model is sent
        result.log                           # one line for oracle_actions.jsonl (never for the model)
        result.submitted                     # the answer envelope, when this call handed it in

Try a tool by hand on an index (reads only; prints the observation, and the log line on stderr):

    uv run python -m p2c_task_re.exp_oracle.tools configs/exp_oracle/native_eval.yaml query_experiment \\
        '{"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"]}' by-hand 2025.08.30.673282

By hand, open_experiment takes any visible E handle (in an episode, only one shown earlier).

    query_experiment   a proposed experiment -> up to k matched records (one per paper)   1 call
    open_experiment    an experiment shown earlier -> its arms with their outcomes         1 call
    submit_answer      the answer envelope; validated against the task's answer schema      free

Every observation is a JSON object whose last key is `budget: {calls_left, replies_left}`. A refused call
is `{error: {code, message}, budget}` and costs nothing; `call` never raises, whatever a model wrote, with
one exception: with `audit_fault`, an observation that would show a record or an experiment of the
question's own paper, or any other the View hides from the question (a blocklisted companion, a paper a
dated rule hides), is never sent: the call raises OracleHarnessError (the trial is not graded). No
observation shows a paper's title, DOI or handle, an end-state description, the experiment an outcome
leads to, or a paper's other experiments.

The audit does not rest on the View alone. `audit_rows` reads, from the store and the blocklist file and
not through the View, the records and experiments no observation may show: the task's blocklist rows
(whenever the profile names `leakage.blocklist_path`, whether or not its `blocklist` rule is on), the
experiments all of whose records they are, the experiments they end in with all their records, and every
record and experiment of the question's own paper (found by its pid). A handle of that set in an
observation is logged as `blocklist_rows` and, with `audit_fault`, raises OracleHarnessError. A blocklist
without an entry for the task is an OracleHarnessError when the toolbox is opened.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p2c_task_re.atlas.config import ProfileError
from p2c_task_re.atlas.store import AtlasStore, Experiment, Outcome, Record
from p2c_task_re.atlas.tools import _handles_in as handles_in
from p2c_task_re.atlas.tools import (
    _object,
    _Refused,
    _string,
    check_arguments,
    clean,
    cut,
    encode,
    handle,
    wire_schema,
)
from p2c_task_re.atlas.view import LeakageError, TaskRef, View, paper_key
from p2c_task_re.exp_oracle.config import OracleProfile, load_profile, resolve_profile
from p2c_task_re.exp_oracle.errors import OracleHarnessError
from p2c_task_re.exp_oracle.matcher import LABELS, Match, Matcher, Proposal
from p2c_task_re.exp_oracle.split import open_view
from p2c_task_re.llm import ToolSpec

__all__ = [
    "ERROR_CODES",
    "GUIDE",
    "TOOLS",
    "AuditRows",
    "OracleResult",
    "OracleToolbox",
    "answer_problems",
    "audit_rows",
    "open_toolbox",
]

logger = logging.getLogger(__name__)

TOOLS = ("query_experiment", "open_experiment", "submit_answer")
COSTS = {"query_experiment": 1, "open_experiment": 1, "submit_answer": 0}
ERROR_CODES = ("bad_argument", "budget_exhausted", "action_disabled", "unknown_handle", "invalid_answer")
# Names a model gives a tool or an argument that are taken as the right one (echoed in `notes`).
TOOL_ALIASES = {"final_answer": "submit_answer", "answer": "submit_answer"}
ARGUMENT_ALIASES = {
    "query_experiment": {
        "cell_line": "cell",
        "cell_type": "cell",
        "compounds": "agents",
        "perturbations": "agents",
        "knockout": "knockdown",
        "loss_of_function": "knockdown",
        "gain_of_function": "overexpress",
    },
    "open_experiment": {"experiment_id": "experiment", "handle": "experiment", "id": "experiment"},
}
_LIST_ARGUMENTS = ("agents", "knockdown", "overexpress", "mutate", "background", "readouts")
_PERTURBATION_ARGUMENTS = ("agents", "knockdown", "overexpress", "mutate", "readouts")
MAX_ARMS = 12  # arms open_experiment lists
_HANDLE = re.compile(r"\s*([A-Za-z])\s*(\d{1,12})\s*")
# Characters of each text an observation shows, and the shorter limits it is cut to when too long.
_CUTS = {
    "state": 160,
    "perturbation": 400,
    "context": 200,
    "change": 600,
    "end_state": 200,
    "description": 600,
}
_RELIEF = (400, 240, 120)
_MAX_PROBLEMS = 6  # problems an invalid_answer message names

GUIDE = """You can run experiments through an experiment oracle before you answer.

The oracle holds {n_experiments} real experiments from {n_papers} biology preprints, mostly human and mouse.
A record is one finding: a starting cell state, a perturbation, and the outcome its paper reported. The
oracle does not simulate anything: it returns the closest experiments that were really done and what their
papers reported. The study this question comes from, and preprints reporting the same work, are not in it,
so you will not find the answer itself: you find related experiments and decide whether their results
transfer.

Tools
- query_experiment: describe the experiment you would run: agents added, genes knocked down, overexpressed
  or mutated, the cell, the setting, the readouts you care about, and what you expect. You get up to {k}
  records from different papers, each with its setup, its outcome and a match report. Leave out the
  perturbation and name readouts to ask what changes those readouts in that cell.
- open_experiment: all arms of an experiment (E...) shown in an earlier result, each with its outcome: its
  controls and its other conditions.
- submit_answer: your final answer, the object the instruction's Answer format shows, and your rationale.
  It ends the question. If it does not fit the format you are told why and can send it again.

Reading a match
- perturbation: same | contains (the record adds agents, listed in extra) | partial (it shares some of
  yours; missing lists the rest) | same_target (the same gene or protein hit another way; direction says
  whether its effect should point the same way as yours or the opposite way).
- cell: same_line | named_in_text | same_cell_type | same_lineage (and the same cancer status) |
  same_species | other. Read the record's starting state too: a resistant, knockout, infected or surviving
  population is not a naive one.
- readouts: for each readout you named, reported or not_reported. not_reported means the paper did not
  describe it, not that it did not change.
- overall: close | related | distant, and matches come in that order. When nothing close exists, relaxed
  says what had to give.
- Dose, time and route are never matched. They are in the record's perturbation text: compare them before
  you transfer a result.

Budget
- {max_calls} oracle calls (query_experiment and open_experiment cost 1 each, a call that returns an error
  costs nothing, submit_answer is free) and {max_turns} replies. Every result ends with what is left.
- Put calls that do not depend on each other in one reply.
- When the calls run out, call submit_answer. Your last reply has no tools: if you get there, write only
  the answer object.

Records were extracted automatically and can be wrong. A distant match is weak evidence and an empty result
is no evidence: then answer from what you know. In your rationale, say which records you used and how they
differ from the question."""

DESCRIPTIONS = {
    "query_experiment": (
        "Describe an experiment you would run; get up to {k} real experiments from different papers, "
        "each with its setup, its outcome and a match report. Give at least one of agents, knockdown, "
        "overexpress, mutate or readouts. Costs 1 oracle call."
    ),
    "open_experiment": (
        "All arms of an experiment (an E handle shown in an earlier result), each with its outcome: its "
        "controls and its other conditions. Costs 1 oracle call."
    ),
    "submit_answer": (
        "Your final answer: the object the instruction's Answer format shows, and your rationale. Free; it "
        "ends the question. An answer that does not fit the format is returned with the reason."
    ),
}


def _names(description: str, most: int, longest: int) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "string", "minLength": 1, "maxLength": longest},
        "minItems": 0,
        "maxItems": most,
        "description": description,
    }


def _note(description: str, longest: int) -> dict[str, Any]:
    """A free-text field that is logged and never matched: it may be empty (plan section 4.1 gives it only a
    maxLength). `minLength: 0` is there for `check_arguments`, which reads it; `specs` leaves it out."""
    return {"type": "string", "minLength": 0, "maxLength": longest, "description": description}


def _wire(schema: dict[str, Any]) -> dict[str, Any]:
    """`atlas.tools.wire_schema`, without a `minLength` of 0 (it says nothing)."""
    sent = wire_schema(schema)
    for sub in sent.get("properties", {}).values():
        if sub.get("minLength") == 0:
            del sub["minLength"]
    return sent


def argument_schemas(answer_schema: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """The three tools' argument schemas, in the form `atlas.tools.check_arguments` reads (submit_answer's
    `answer` is checked by `answer_problems` instead)."""
    query = _object(
        {
            "agents": _names(
                "compounds, proteins, pathogens, microbial products or conditions applied, e.g. 'JQ1', "
                "'TNF-alpha', 'LPS', 'hypoxia'",
                4,
                80,
            ),
            "knockdown": _names("genes lost: knockout, knockdown, deletion", 3, 40),
            "overexpress": _names("genes overexpressed", 3, 40),
            "mutate": _names("genes carrying a mutation, e.g. 'KRAS G12D'", 3, 40),
            "background": _names(
                "agents present in every arm (e.g. anti-CD3/CD28): not counted when matching", 3, 80
            ),
            "cell": _string("a cell line or a cell type", limit=80),
            "species": _string("Optional.", enum=["human", "mouse", "other"]),
            "setting": _string("Optional.", enum=["in_vitro", "ex_vivo", "organoid", "in_vivo"]),
            "readouts": _names("what you would measure, e.g. 'IL-6', 'pERK', 'apoptosis'", 5, 40),
            "conditions": _note("dose, time, comparator: logged, never matched", 200),
            "expect": _note("what you expect, before you see it: logged, never checked", 300),
        }
    )
    opened = _object({"experiment": _string("an E handle from an earlier result", limit=20)}, ("experiment",))
    submit = {
        "type": "object",
        "properties": {
            "answer": answer_schema if answer_schema is not None else {"type": "object"},
            "rationale": {"type": "string", "description": "which records you used and how they differ"},
        },
        "required": ["answer", "rationale"],
        "additionalProperties": False,
    }
    return {"query_experiment": query, "open_experiment": opened, "submit_answer": submit}


# ------------------------------------------------------------------------------- the answer check


_JSON_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
    "null": type(None),
}


def _is(kind: str, value: Any) -> bool:
    if kind in ("integer", "number") and isinstance(value, bool):
        return False
    if kind == "integer" and isinstance(value, float):
        return value.is_integer()
    return isinstance(value, _JSON_TYPES.get(kind, object))


def _show(value: Any) -> str:
    return cut(json.dumps(value, ensure_ascii=False), 40)


def _check_answer(schema: dict[str, Any], value: Any, where: str, problems: list[str]) -> None:
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
    if kinds and not any(_is(kind, value) for kind in kinds):
        problems.append(f"{where} must be {' or '.join(kinds)}, not {_show(value)}")
        return
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where} must be one of: {', '.join(map(str, schema['enum']))} (not {_show(value)})")
        return
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{where} is missing {key}")
        extra = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in properties:
                _check_answer(properties[key], item, f"{where}.{key}", problems)
            elif extra is False:
                keys = ", ".join(properties) or "none"
                problems.append(
                    f"{where} has a key the format does not: {cut(str(key), 40)} (the keys are {keys})"
                )
            elif isinstance(extra, dict):
                _check_answer(extra, item, f"{where}.{key}", problems)
    elif isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{where} must hold at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{where} must hold at most {schema['maxItems']} items")
        if "items" in schema:
            for place, item in enumerate(value):
                _check_answer(schema["items"], item, f"{where}[{place}]", problems)
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            problems.append(f"{where} must be at least {schema['minLength']} characters long")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(f"{where} must be at most {schema['maxLength']} characters long")


def answer_problems(schema: dict[str, Any] | None, value: Any, where: str = "answer") -> list[str]:
    """What is wrong with an answer object against its schema ([] when it fits). The schema is the subset
    `families.answer_fields_schema` writes: object (properties, required, additionalProperties), string,
    enum, array (items, minItems), and the other JSON types by name."""
    problems: list[str] = []
    _check_answer(schema if schema is not None else {"type": "object"}, value, where, problems)
    return problems


def _as_object(value: Any) -> Any:
    """An answer the model sent as JSON text, decoded (a fenced block too); anything else as it is."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced is not None:
        text = fenced.group(1)
    try:
        decoded = json.loads(text)
    except ValueError:
        return value
    return decoded if isinstance(decoded, dict) else value


# ---------------------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class OracleResult:
    """What one call gave: the observation for the model (`text` is its JSON encoding), the log line for
    the run, and the answer envelope `{"answer": ..., "rationale": ...}` when this call handed it in (a
    valid submit_answer, or an invalid one taken as it is after `answer.max_invalid` refusals)."""

    observation: dict[str, Any]
    text: str
    log: dict[str, Any]
    submitted: dict[str, Any] | None = None


@dataclass(slots=True)
class _Answer:
    body: dict[str, Any]
    fit: str | None = None  # the list key that loses items when the observation is too long
    eids: tuple[int, ...] = ()  # experiments whose state is shown in full
    labels: tuple[str, ...] = ()
    relaxed: tuple[str, ...] = ()
    pool: dict[str, Any] | None = None
    asked: dict[str, Any] | None = None
    submitted: dict[str, Any] | None = None
    valid_answer: bool | None = None


# ------------------------------------------------------------------------------------------ audit


@dataclass(frozen=True, slots=True)
class AuditRows:
    """What no observation of one task may show, as the audit reads it (from the store and the blocklist
    file, not through the View): record ids and experiment ids."""

    rids: frozenset[int]
    eids: frozenset[int]
    blocklist: Path | None = None  # the file the blocklisted ones were read from, for the messages


def _blocklisted_row_ids(profile: OracleProfile, task: TaskRef, path: Path) -> list[str]:
    """The task's entry of the blocklist file, or OracleHarnessError naming the profile, the task and the
    file."""
    where = f"oracle profile {profile.name}, task {task.task_id}: the blocklist {path}"
    try:
        listed = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise OracleHarnessError(
            f"oracle profile {profile.name}, task {task.task_id}: cannot read the blocklist {path}: {error}"
        ) from error
    if not isinstance(listed, dict) or task.task_id not in listed:
        raise OracleHarnessError(
            f"{where} has no entry for the task (an empty list says nothing is blocked). A blocklist is "
            "keyed by the task ids of the dataset it was made for: a rebuilt dataset needs its blocklist "
            "made again (python -m p2c_task_re.exp_oracle.companions)"
        )
    row_ids = listed[task.task_id]
    if not isinstance(row_ids, list) or not all(isinstance(row_id, str) for row_id in row_ids):
        raise OracleHarnessError(f"{where}: the entry of the task must be a list of row_ids")
    return row_ids


def audit_rows(profile: OracleProfile, task: TaskRef) -> AuditRows:
    """The records and experiments the audit faults on for this task, read from the profile's store:

    - the task's rows in `leakage.blocklist_path`, when it is set (whether or not the blocklist rule is
      on), the experiments all of whose records are among them, and the experiments they end in
      (`end_links`) with all their records, as the blocklist rule hides them;
    - every record and experiment of the question's own paper (the papers whose DOI suffix is the task's
      paper_id), whatever the rules.

    An experiment that keeps records off the blocklist is left out: the View shows it, rightly. Raises
    OracleHarnessError for a blocklist that cannot be read, has no entry for the task, or names row_ids
    the index does not have."""
    store = AtlasStore.open(profile.index)
    rids: set[int] = set()
    eids: set[int] = set()
    path = profile.leakage.blocklist_path
    if path is not None:
        row_ids = _blocklisted_row_ids(profile, task, Path(path))
        found = store.rids_of_row_ids(row_ids)
        unknown = sorted(set(row_ids) - set(found))
        if unknown:
            raise OracleHarnessError(
                f"oracle profile {profile.name}, task {task.task_id}: the blocklist {path} names "
                f"{len(unknown)} row_ids the index does not have (first: {unknown[0]}); it was written for "
                "another index"
            )
        blocked = sorted(set(found.values()))
        rids.update(blocked)
        in_eid = Counter(ref.eid for ref in store.refs(blocked))
        eids.update(
            experiment.eid
            for experiment in store.experiments(sorted(in_eid))
            if in_eid[experiment.eid] >= experiment.n_records
        )
        ended_in = set(store.end_links(blocked).values())
        eids.update(ended_in)
        rids.update(ref.rid for eid in sorted(ended_in) for ref in store.refs_of_experiment(eid))
    if task.paper_id is not None:
        own = paper_key(task.paper_id)
        pids = sorted(paper.pid for paper in store.papers() if paper_key(paper.doi_suffix) == own)
        for pid in pids:
            eids.update(experiment.eid for experiment in store.experiments_of_paper(pid))
        rids.update(ref.rid for ref in store.refs_of_papers(pids))
    return AuditRows(frozenset(rids), frozenset(eids), None if path is None else Path(path))


class OracleToolbox:
    """The tools of one trial: the budget, what was shown, the answer, and the action log."""

    def __init__(
        self,
        view: View,
        profile: OracleProfile,
        answer_schema: dict[str, Any] | None,
        audit: AuditRows | None = None,
    ) -> None:
        """`audit` is what `audit_rows(profile, view.task)` gives; it is read here when not given."""
        self._view = view
        self._profile = profile
        self._audit = audit if audit is not None else audit_rows(profile, view.task)
        self._blocklist_rows: set[str] = set()
        self.answer_schema = answer_schema
        self._schemas = argument_schemas(answer_schema)
        self._matcher = Matcher(view, AtlasStore.open(profile.index), profile.oracle)
        self._max_chars = profile.budgets.max_result_chars
        self._charged = 0
        self.replies_left = profile.budgets.max_turns
        self.shown_eids: set[int] = set()
        self.shown_rids: set[int] = set()
        self._shown_in: dict[int, list[int]] = {}  # eid -> its records shown, in the order shown
        self.submitted: dict[str, Any] | None = None
        self._invalid = 0
        self._errors: Counter[str] = Counter()
        self._labels: Counter[str] = Counter()
        self._relaxed = 0
        self._queries = 0
        self._opens = 0
        self._own: dict[str, set[int]] = {
            "own_paper_records": set(),
            "own_paper_outcomes": set(),
            "own_paper_experiments": set(),
            "own_paper_end_states": set(),
            "own_paper_end_states_named": set(),
        }
        self._counts: tuple[int, int] | None = None
        self.log: list[dict[str, Any]] = []

    # --- what the episode reads -------------------------------------------------------------------

    @property
    def view(self) -> View:
        return self._view

    @property
    def calls_left(self) -> int:
        return self._profile.budgets.max_calls - self._charged

    def counters(self) -> dict[str, Any]:
        """Totals of the trial so far: calls, the calls charged, errors by code, invalid answers, the labels
        of the matches shown, the queries whose result said what had to give (`relaxed`), the
        `own_paper_*` counts of View.audit (distinct things of the question's own paper), and
        `blocklist_rows`, the distinct handles of `audit_rows` that observations would have shown."""
        return {
            "calls": len(self.log),
            "charged": self._charged,
            "calls_left": self.calls_left,
            "queries": self._queries,
            "opens": self._opens,
            "errors": dict(sorted(self._errors.items())),
            "invalid_answers": self._invalid,
            "labels": {label: self._labels[label] for label in LABELS},
            "relaxed": self._relaxed,
            "submitted": self.submitted is not None,
            **{name: len(found) for name, found in self._own.items()},
            "blocklist_rows": len(self._blocklist_rows),
        }

    def specs(self) -> list[ToolSpec]:
        """The three tools as tool definitions, in a fixed order."""
        return [
            ToolSpec(
                name=name,
                description=DESCRIPTIONS[name].format(k=self._profile.oracle.k),
                parameters=_wire(self._schemas[name]),
            )
            for name in TOOLS
        ]

    def visible_counts(self) -> tuple[int, int]:
        """(experiments, papers) the question may see, as the View counts them."""
        if self._counts is None:
            store = AtlasStore.open(self._profile.index)
            papers = self._view.papers([paper.pid for paper in store.papers()])
            self._counts = (sum(self._view.n_experiments(paper) for paper in papers), len(papers))
        return self._counts

    def guide(self) -> str:
        """The system prompt: the plan's section 3 text with the visible counts and the budgets filled in."""
        experiments, papers = self.visible_counts()
        budgets = self._profile.budgets
        return GUIDE.format(
            n_experiments=_about(experiments),
            n_papers=_about(papers),
            k=self._profile.oracle.k,
            max_calls=budgets.max_calls,
            max_turns=budgets.max_turns,
        )

    # --- one call ---------------------------------------------------------------------------------

    def call(self, name: str, arguments: dict[str, Any]) -> OracleResult:
        """Run one tool. Never raises, except OracleHarnessError when the observation would show a row of
        the question's own paper, any record or experiment the View hides from the question, or any of
        `audit_rows` (the blocklist read on its own, and the own paper), and the profile has `audit_fault`
        (the observation is then not sent, and the call not charged)."""
        started = time.perf_counter()
        given_name, tool, args = name, "?", {}
        notes: list[str] = []
        error: str | None = None
        cost = 0
        answer: _Answer | None = None
        try:
            tool, args = clean(name), clean(arguments)
            if isinstance(tool, str) and tool in TOOL_ALIASES:
                notes.append(f"{tool} taken as {TOOL_ALIASES[tool]}")
                tool = TOOL_ALIASES[tool]
            answer, cost = self._run(tool, args, notes)
            observation, text = self._fit(answer, cost, notes)
        except _Refused as refusal:
            error = refusal.code
            observation, text = self._refusal(refusal.code, refusal.message, notes)
        except OracleHarnessError:
            raise
        except Exception:
            logger.exception("task %s: %s raised; answered as bad_argument", self._view.task.task_id, tool)
            error = "bad_argument"
            observation, text = self._refusal(error, "the call could not be run; try other arguments", notes)
        if error is not None:
            self._errors[error] += 1
            cost, answer = 0, None

        returned = handles_in(observation)
        rids, eids = returned["R"], returned["E"]
        states = list(answer.eids) if answer is not None else []
        revealed = rids if answer is not None else []
        audit = self._view.audit(rids, revealed, returned_eids=eids, state_eids=states)
        row_ids = self._view.row_ids(rids)
        entry: dict[str, Any] = {
            "seq": len(self.log) + 1,
            "tool": tool,
            "arguments": args,
            "error": error,
            "returned": {
                "records": {handle("R", rid): row_ids.get(rid) for rid in rids},
                "experiments": [handle("E", eid) for eid in eids],
            },
            "charged": cost,
            "calls_left": self.calls_left - cost,
            "replies_left": self.replies_left,
            "chars": len(text),
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
        if given_name != tool:
            entry["given_tool"] = cut(str(given_name), 60)
        if notes:
            entry["notes"] = list(notes)
        if answer is not None:
            if answer.asked is not None:
                entry |= {"asked": answer.asked, "pool": answer.pool, "relaxed": list(answer.relaxed)}
                entry["labels"] = list(answer.labels)
            if answer.valid_answer is not None:
                entry["valid_answer"] = answer.valid_answer
        entry |= {key: audit[key] for key in self._own}
        own = audit["own_paper_records"] + audit["own_paper_experiments"] + audit["own_paper_outcomes"]
        if own:
            entry["own_paper_handles"] = [handle("R", rid) for rid in audit["own_paper_rids"]] + [
                handle("E", eid) for eid in audit["own_paper_eids"]
            ]
            logger.warning(
                "task %s: %s would show %d records and %d experiments of the question's own paper",
                self._view.task.task_id,
                tool,
                audit["own_paper_records"],
                audit["own_paper_experiments"],
            )
        self._own["own_paper_records"].update(audit["own_paper_rids"])
        self._own["own_paper_outcomes"].update(audit["own_paper_outcome_rids"])
        self._own["own_paper_experiments"].update(audit["own_paper_eids"])
        self._own["own_paper_end_states"].update(audit["own_paper_end_state_eids"])
        self._own["own_paper_end_states_named"].update(audit["own_paper_end_state_named_eids"])
        # The backstop of the View: a handle it does not let this question see (its own paper, a blocklisted
        # companion, a paper the dated rule hides) must never be in an observation.
        hidden = self._hidden_handles(rids, eids)
        if hidden:
            entry["hidden_handles"] = hidden
            logger.warning(
                "task %s: %s would show handles the View hides: %s",
                self._view.task.task_id,
                tool,
                ", ".join(hidden),
            )
        # And the audit's own set, read without the View: a profile that leaves the blocklist rule out, a
        # blocklist the View reads wrong, or a View that misses a row is caught here.
        listed = [handle("R", rid) for rid in rids if rid in self._audit.rids]
        listed += [handle("E", eid) for eid in eids if eid in self._audit.eids]
        if listed:
            entry["blocklist_rows"] = listed
            self._blocklist_rows.update(listed)
            logger.warning(
                "task %s: %s would show handles of the blocklist or the own paper: %s",
                self._view.task.task_id,
                tool,
                ", ".join(listed),
            )
        if own and self._profile.audit_fault:
            entry["audit_fault"] = True
            self.log.append(entry)
            raise OracleHarnessError(
                f"task {self._view.task.task_id}: {tool} would have shown "
                f"{', '.join(entry['own_paper_handles'])} of the question's own paper; the observation was "
                "not sent"
            )
        if hidden and self._profile.audit_fault:
            entry["audit_fault"] = True
            self.log.append(entry)
            raise OracleHarnessError(
                f"task {self._view.task.task_id}: {tool} would have shown {', '.join(hidden)}, which the "
                "leakage rules hide from this question; the observation was not sent"
            )
        if listed and self._profile.audit_fault:
            entry["audit_fault"] = True
            self.log.append(entry)
            source = f"the blocklist {self._audit.blocklist}" if self._audit.blocklist else "no blocklist"
            raise OracleHarnessError(
                f"task {self._view.task.task_id}: {tool} would have shown {', '.join(listed)}, which the "
                f"audit holds back (the task's rows in {source}, or the question's own paper); the "
                "observation was not sent"
            )

        # Only now is the call paid for and what it showed remembered.
        self._charged += cost
        if answer is not None:
            for rid, eid in self._pairs(observation):
                self.shown_rids.add(rid)
                self._shown_in.setdefault(eid, [])
                if rid not in self._shown_in[eid]:
                    self._shown_in[eid].append(rid)
            self.shown_eids.update(eids)
            self._labels.update(answer.labels)
            if answer.asked is not None:
                self._queries += 1
                self._relaxed += bool(answer.relaxed)
            elif tool == "open_experiment":
                self._opens += 1
            if answer.submitted is not None:
                self.submitted = answer.submitted
        self.log.append(entry)
        return OracleResult(
            observation=observation, text=text, log=entry, submitted=answer.submitted if answer else None
        )

    def _hidden_handles(self, rids: list[int], eids: list[int]) -> list[str]:
        """The R and E handles among these that the View does not let the question see, R first."""
        seen_r = {record.rid for record in self._view.records(rids)} if rids else set()
        seen_e = {experiment.eid for experiment in self._view.experiments(eids)} if eids else set()
        return [handle("R", rid) for rid in rids if rid not in seen_r] + [
            handle("E", eid) for eid in eids if eid not in seen_e
        ]

    @staticmethod
    def _pairs(observation: dict[str, Any]) -> list[tuple[int, int]]:
        """(rid, eid) of every record an observation shows."""
        pairs = []
        for match in observation.get("matches", []):
            pairs.append((int(match["record"][1:]), int(match["experiment"][1:])))
        if "arms" in observation and "experiment" in observation:
            eid = int(observation["experiment"][1:])
            pairs += [(int(arm["record"][1:]), eid) for arm in observation["arms"]]
        return pairs

    def _budget(self, cost: int = 0) -> dict[str, int]:
        return {"calls_left": self.calls_left - cost, "replies_left": self.replies_left}

    def _refusal(self, code: str, message: str, notes: list[str]) -> tuple[dict[str, Any], str]:
        observation: dict[str, Any] = {"error": {"code": code, "message": message}}
        if notes:
            observation["notes"] = list(notes)
        observation["budget"] = self._budget()
        text = encode(observation)
        if len(text) > self._max_chars:
            observation["error"]["message"] = cut(
                message, max(40, len(message) - (len(text) - self._max_chars))
            )
            observation.pop("notes", None)
            text = encode(observation)
        return observation, text

    def _fit(self, answer: _Answer, cost: int, notes: list[str]) -> tuple[dict[str, Any], str]:
        """The observation of an answer, at most max_result_chars long: items dropped from the end of its
        list (to one), then every text shortened."""
        body = answer.body
        full = len(body[answer.fit]) if answer.fit else 0
        relief = list(_RELIEF)
        cut_texts = False
        while True:
            observation = dict(body)
            if notes:
                observation["notes"] = list(dict.fromkeys([*notes, *body.get("notes", [])]))
            if answer.fit and len(body[answer.fit]) < full:
                observation["dropped"] = {answer.fit: full - len(body[answer.fit])}
            if cut_texts:
                observation["text_cut"] = True
            observation["budget"] = self._budget(cost)
            text = encode(observation)
            if len(text) <= self._max_chars:
                if answer.fit:
                    answer.labels = tuple(
                        item.get("overall") for item in body[answer.fit] if item.get("overall")
                    )
                return observation, text
            if answer.fit and len(body[answer.fit]) > 1:
                body[answer.fit].pop()
                continue
            if not relief:
                raise _Refused("bad_argument", f"the result does not fit in {self._max_chars} characters")
            _shorten(body, relief.pop(0))
            cut_texts = True

    def _run(self, tool: Any, args: Any, notes: list[str]) -> tuple[_Answer, int]:
        if self.submitted is not None:
            raise _Refused("action_disabled", "the answer was submitted: the question is over")
        if not isinstance(tool, str) or tool not in TOOLS:
            raise _Refused(
                "action_disabled",
                f"{cut(str(tool), 60)} is not a tool of this run; there are: {', '.join(TOOLS)}",
            )
        cost = COSTS[tool]
        if cost and self.calls_left < cost:
            raise _Refused("budget_exhausted", "no oracle calls left: call submit_answer with your answer")
        if tool == "submit_answer":
            return self._submit_answer(args, notes), 0
        if not isinstance(args, dict):
            raise _Refused("bad_argument", "arguments must be an object")
        args = self._forgive(tool, args, notes)
        checked = check_arguments(self._schemas[tool], args)
        if tool == "query_experiment":
            return self._query_experiment(checked, notes), cost
        return self._open_experiment(checked, notes), cost

    @staticmethod
    def _forgive(tool: str, args: dict[str, Any], notes: list[str]) -> dict[str, Any]:
        """The arguments with the names a model often gives a key taken as the key, and one name given as
        text where a list is asked for taken as a list of it; each renaming is echoed in `notes`."""
        renamed: dict[str, Any] = {}
        aliases = ARGUMENT_ALIASES.get(tool, {})
        for key, value in args.items():
            target = aliases.get(key, key) if isinstance(key, str) else key
            if target in renamed or (target != key and target in args):
                raise _Refused("bad_argument", f"give {target} once (also given as {key})")
            if target != key:
                notes.append(f"{key} taken as {target}")
            renamed[target] = value
        for key in _LIST_ARGUMENTS:
            if isinstance(renamed.get(key), str):
                renamed[key] = [renamed[key]]
                notes.append(f"{key} taken as a list of one")
        return renamed

    # --- query_experiment -------------------------------------------------------------------------

    def _query_experiment(self, args: dict[str, Any], notes: list[str]) -> _Answer:
        # Checked on the proposal, whose names are stripped: a blank name is no name.
        proposal = Proposal.from_arguments(args)
        if not (proposal.has_perturbation or proposal.readouts):
            blank = (
                " (a blank name does not count)" if any(args.get(k) for k in _PERTURBATION_ARGUMENTS) else ""
            )
            raise _Refused(
                "bad_argument",
                f"give at least one of agents, knockdown, overexpress, mutate or readouts{blank}",
            )
        resolved = self._matcher.resolve(proposal)
        if resolved.readout_mode and not resolved.readouts and not resolved.unresolved:
            # Every name resolved, and none is left to match on: each was also given as background.
            cancelled = sorted({item.key for item in resolved.wanted if item.key in resolved.background})
            raise _Refused(
                "bad_argument",
                f"nothing is left to match on: {', '.join(cancelled) or 'every perturbation'} was also given "
                "as background, which is not matched. Give what you would add or change in agents, "
                "knockdown, overexpress or mutate, or name readouts",
            )
        said = list(resolved.notes)
        if resolved.readout_mode and proposal.has_perturbation and proposal.readouts:
            said.append("no perturbation name was found: the records are matched by their readouts only")
        result = self._matcher.match(resolved)
        years = {
            paper.pid: paper.doi_date for paper in self._view.papers(sorted({m.pid for m in result.matches}))
        }
        matches = [
            self._match_card(match, years.get(match.pid), bool(proposal.readouts)) for match in result.matches
        ]
        body = {
            "asked": resolved.asked,
            "matches": matches,
            "pool": result.pool,
            "relaxed": result.relaxed,
            "notes": list(dict.fromkeys([*said, *result.notes])),
        }
        return _Answer(
            body, fit="matches", asked=resolved.asked, pool=result.pool, relaxed=tuple(result.relaxed)
        )

    def _match_card(self, match: Match, doi_date: str | None, readouts: bool) -> dict[str, Any]:
        report: dict[str, Any] = {}
        if match.perturbation is not None:
            report |= {"perturbation": match.perturbation, "extra": match.extra, "missing": match.missing}
            if match.direction is not None:
                report["direction"] = match.direction
            if match.background:
                report["background"] = match.background
        if match.cell is not None:
            report["cell"] = match.cell
        if match.setting is not None:
            report["setting"] = match.setting
        if readouts:
            report["readouts"] = dict(match.readouts)
        if match.differs:
            report["differs"] = list(match.differs)
        return {
            "record": handle("R", match.rid),
            "experiment": handle("E", match.eid),
            "overall": match.label,
            "match": report,
            "setup": _setup(match.record, match.experiment, doi_date),
            "outcome": _outcome(match.outcome),
            "n_arms": self._view.n_arms(match.experiment),
        }

    # --- open_experiment --------------------------------------------------------------------------

    def _open_experiment(self, args: dict[str, Any], notes: list[str]) -> _Answer:
        written = args["experiment"]
        found = _HANDLE.fullmatch(written)
        if found is None or found.group(1).upper() not in ("E", "R"):
            raise _Refused(
                "bad_argument", f'"{cut(written, 20)}" is not an experiment handle; one looks like "E12"'
            )
        letter, number = found.group(1).upper(), int(found.group(2))
        if letter == "R":
            eid = next((eid for eid, rids in sorted(self._shown_in.items()) if number in rids), None)
            if eid is None:
                raise _Refused(
                    "unknown_handle",
                    f"R{number} was not shown in this question: open_experiment takes an E handle",
                )
            notes.append(f"R{number} taken as its experiment E{eid}")
            number = eid
        if number not in self.shown_eids:
            raise _Refused(
                "unknown_handle",
                f"E{number} was not shown in this question: open_experiment takes an experiment from an "
                "earlier result",
            )
        experiment = self._view.experiment(number)
        if experiment is None:
            raise _Refused("unknown_handle", f"no such handle: E{number}")
        rids = [ref.rid for ref in self._view.arms(number)]
        first = [rid for rid in self._shown_in.get(number, []) if rid in rids][:1]
        ordered = first + [rid for rid in rids if rid not in first]
        page = ordered[:MAX_ARMS]
        records = {record.rid: record for record in self._view.records(page)}
        outcomes = self._view.outcomes(page)
        paper = self._view.paper(experiment.pid)
        arms = []
        for rid in page:
            record = records.get(rid)
            if record is None:
                continue
            arm: dict[str, Any] = {"record": handle("R", rid)}
            if rid in first:
                arm["matched"] = True
            arm |= {
                "perturbation": cut(record.pert_text, _CUTS["perturbation"]),
                "keys": sorted(record.perturbagen_keys),
                "context": cut(record.context, _CUTS["context"]),
                "setting": record.setting,
                "confidence": record.experiment_confidence,
                "outcome": _outcome(outcomes.get(rid)),
            }
            arms.append(arm)
        body: dict[str, Any] = {
            "experiment": handle("E", number),
            "state": {
                "name": cut(experiment.state_name, _CUTS["state"]),
                "description": cut(experiment.state_text, _CUTS["description"]),
                "cell_type": experiment.cell_type,
                "cell_line": experiment.cell_line,
                "lineage": experiment.lineage,
                "tumor": experiment.is_cancer,
                "cancer_type": experiment.cancer_type,
                "species": experiment.species,
            },
            "year": _year(paper.doi_date if paper is not None else None),
            "n_arms": len(rids),
            "arms": arms,
        }
        if len(ordered) > MAX_ARMS:
            body["more_arms"] = len(ordered) - MAX_ARMS
        return _Answer(body, fit="arms", eids=(number,))

    # --- submit_answer ----------------------------------------------------------------------------

    def _submit_answer(self, args: Any, notes: list[str]) -> _Answer:
        problems: list[str] = []
        if not isinstance(args, dict):
            args, problems = {}, ["the arguments must be an object with answer and rationale"]
        args = dict(args)
        if "answer" not in args and args:
            rest = {key: value for key, value in args.items() if key != "rationale"}
            if rest and not answer_problems(self.answer_schema, rest):
                notes.append("the answer's keys were given at the top: taken as the answer object")
                args = {"answer": rest, **({"rationale": args["rationale"]} if "rationale" in args else {})}
        answer = _as_object(args.get("answer"))
        if answer is not args.get("answer"):
            notes.append("answer was given as JSON text: taken as the object it holds")
        rationale = args.get("rationale")
        unknown = sorted(str(key) for key in args if key not in ("answer", "rationale"))
        if unknown:
            problems.append(
                f"unknown key: {', '.join(cut(key, 40) for key in unknown[:5])}; "
                "the keys are answer, rationale"
            )
        if "answer" not in args:
            problems.append("answer is required: the object the instruction's Answer format shows")
        else:
            problems += answer_problems(self.answer_schema, answer)
        if not isinstance(rationale, str):
            problems.append(
                "rationale is required, as a string" if rationale is None else "rationale must be a string"
            )
        if not problems:
            envelope = {"answer": answer, "rationale": rationale}
            return _Answer({"submitted": True, "notes": []}, submitted=envelope, valid_answer=True)
        self._invalid += 1
        if self._invalid > self._profile.answer.max_invalid:
            envelope = {
                "answer": answer,
                "rationale": rationale if isinstance(rationale, str) else _plain(rationale),
            }
            body = {"submitted": True, "valid": False, "problems": problems[:_MAX_PROBLEMS], "notes": []}
            return _Answer(body, submitted=envelope, valid_answer=False)
        left = self._profile.answer.max_invalid - self._invalid
        named = "; ".join(problems[:_MAX_PROBLEMS])
        more = f" (and {len(problems) - _MAX_PROBLEMS} more)" if len(problems) > _MAX_PROBLEMS else ""
        after = (
            f"{left} more invalid answer{'s are' if left != 1 else ' is'} refused, then one is taken as it is"
            if left
            else "the next answer is taken as it is"
        )
        raise _Refused(
            "invalid_answer",
            f"the answer does not fit the Answer format: {named}{more}. Send it again; {after}",
        )


# ------------------------------------------------------------------------------------- the cards


def _year(doi_date: str | None) -> int | None:
    return int(doi_date[:4]) if doi_date else None


def _setup(record: Record, experiment: Experiment, doi_date: str | None) -> dict[str, Any]:
    return {
        "state": cut(experiment.state_name, _CUTS["state"]),
        "perturbation": cut(record.pert_text, _CUTS["perturbation"]),
        "keys": sorted(record.perturbagen_keys),
        "context": cut(record.context, _CUTS["context"]),
        "setting": record.setting,
        "year": _year(doi_date),
        "confidence": record.experiment_confidence,
    }


def _outcome(outcome: Outcome | None) -> dict[str, str]:
    if outcome is None:
        return {"change": "", "end_state": ""}
    return {
        "change": cut(outcome.delta, _CUTS["change"]),
        "end_state": cut(outcome.ending_cell_state, _CUTS["end_state"]),
    }


_SHORTENED = ("state", "perturbation", "context", "change", "end_state", "description")


def _shorten(node: Any, limit: int) -> None:
    """Every text of a card (the keys of _SHORTENED) cut to `limit` characters, in place."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in _SHORTENED and isinstance(value, str):
                node[key] = cut(value, limit)
            else:
                _shorten(value, limit)
    elif isinstance(node, list):
        for value in node:
            _shorten(value, limit)


def _plain(value: Any) -> str:
    return "" if value is None else json.dumps(value, ensure_ascii=False)


def _about(count: int) -> str:
    """A count as the guide says it: exact under 1,000, else "about 3,400" or "about 15,000"."""
    if count < 1000:
        return str(count)
    step = 100 if count < 10_000 else 1000
    return f"about {round(count / step) * step:,}"


def open_toolbox(
    profile: OracleProfile, task: TaskRef, answer_schema: dict[str, Any] | None
) -> OracleToolbox:
    """A toolbox over the profile's index for one task (the store is opened once per process), through the
    profile's View (`split.open_view`: with `split_before`, a SplitView). Raises OracleHarnessError for a
    blocklist without an entry for the task (or one it cannot read), whether or not its rule is on."""
    try:
        view = open_view(profile, task)
    except LeakageError:
        audit_rows(profile, task)  # a blocklist problem: say so, naming the profile, the task and the file
        raise
    return OracleToolbox(view, profile, answer_schema, audit_rows(profile, task))


def main(argv: list[str] | None = None) -> int:
    """Run one tool by hand: PROFILE TOOL ARGUMENTS_JSON [TASK_ID [PAPER_ID]]."""
    args = sys.argv[1:] if argv is None else argv
    if not 3 <= len(args) <= 5:
        print(
            "usage: python -m p2c_task_re.exp_oracle.tools PROFILE.yaml TOOL 'ARGUMENTS_JSON' "
            "[TASK_ID [PAPER_ID]]",
            file=sys.stderr,
        )
        return 2
    try:
        profile = resolve_profile(load_profile(args[0]))
        task = TaskRef(
            task_id=args[3] if len(args) > 3 else "by-hand", paper_id=args[4] if len(args) > 4 else None
        )
        toolbox = open_toolbox(profile, task, None)
        arguments = json.loads(args[2])
    except (ProfileError, LeakageError, OracleHarnessError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args[1] == "open_experiment" and isinstance(arguments, dict):
        # By hand there is no earlier result: the handle asked for counts as shown.
        found = _HANDLE.fullmatch(str(arguments.get("experiment", "")))
        if found is not None and found.group(1).upper() == "E":
            toolbox.shown_eids.add(int(found.group(2)))
    try:
        result = toolbox.call(args[1], arguments)
    except OracleHarnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result.observation, ensure_ascii=False, indent=1))
    print(json.dumps(result.log, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
