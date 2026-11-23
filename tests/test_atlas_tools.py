"""The atlas profile, the View's leakage gate and the actions, on the synthetic mini atlas (no model,
no /lfs).

Run with `uv run pytest tests/test_atlas_tools.py -q`.

The section headers follow the build contract: the profile (4.1), the View's rules and its five
invariants (4.2), then the actions and the Toolbox (4.3). `battery()` is the list of calls the
property-style tests run: every action over every record and experiment of the mini atlas, plus seeded
random argument sets. `SCENARIOS` are the ways of hiding that those tests run under.
"""

from __future__ import annotations

import ast
import csv
import dataclasses
import inspect
import json
import logging
import random
import re
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from atlas_fixtures import (  # noqa: F401  (the pytest fixture)
    CHAINS,
    MINI_COUNTS,
    MINI_DIR,
    OUTCOME_ONLY_WORDS,
    PAPER_SUFFIX,
    PID_UNDATED,
    RID_NO_PERTURBAGEN,
    RIDS_DISEASE_BACKGROUND,
    atlas_mini_store_fixture,
    mini_index,
    mini_store,
    paper_uuid,
)

from p2c_task_re.atlas import config as atlas_config
from p2c_task_re.atlas import tools, view
from p2c_task_re.atlas.build import build_index, load_sources
from p2c_task_re.atlas.config import (
    ACTIONS,
    AtlasProfile,
    ProfileError,
    load_profile,
    manifest_index_id,
    resolve_profile,
)
from p2c_task_re.atlas.store import AtlasStore, Filters, Outcome, Perturbagen, Ref, read_manifest
from p2c_task_re.atlas.tools import (
    ERROR_CODES,
    FINAL_ANSWER,
    Toolbox,
    ToolResult,
    agent_entry,
    check_arguments,
    clean,
    cut,
    encode,
)
from p2c_task_re.atlas.view import (
    ENTITY_KINDS,
    GENERIC_OUTCOME_WORDS,
    LeakageError,
    OutcomesHidden,
    QueryPiece,
    TaskRef,
    View,
    outcome_pairs,
    outcome_pieces,
    paper_key,
)
from p2c_task_re.llm import MAX_NESTING, ToolSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES = REPO_ROOT / "configs" / "atlas"
ALL_RIDS = list(range(1, MINI_COUNTS["records"] + 1))
ALL_EIDS = list(range(1, MINI_COUNTS["experiments"] + 1))
ALL_PIDS = list(range(1, MINI_COUNTS["papers"] + 1))
OUTCOME_ACTIONS = ("search_outcomes", "reveal_outcome")
# A record card; `revealed` (true) follows only when the record's outcome was shown.
RECORD_CARD_KEYS = [
    "record",
    "experiment",
    "paper",
    "state_name",
    "perturbation",
    "perturbagens",
    "context",
    "context_key",
    "species",
    "setting",
    "modality_group",
    "confidence",
]
# An arm of inspect_experiment whose context key and species are the experiment's.
ARM_KEYS = ["record", "perturbation", "perturbagens", "context", "setting", "modality_group", "confidence"]
# The store's readers of the outcome tables: what happened in a record (its text, a search of it, and how
# many outcomes of the whole index hold a word), and which experiment it ends in. The View uses the first
# two: it counts by searching, the same way whatever it hides, and never asks for the third.
OUTCOME_TEXT_READERS = {"outcomes", "search_outcome_text", "outcome_word_counts"}
VIEW_OUTCOME_READERS = {"outcomes", "search_outcome_text"}
END_LINK_READERS = {"end_links", "end_state_eids"}
TASK = TaskRef("task-1", PAPER_SUFFIX[1])  # a question written from paper P1 (R1..R12, E1..E4)


def profile_of(
    index: Path | None = None,
    *,
    rules: tuple[str, ...] = (),
    leakage: dict[str, Any] | None = None,
    actions: dict[str, Any] | None = None,
    budgets: dict[str, Any] | None = None,
) -> AtlasProfile:
    """A profile over the mini index with budgets too large to matter, unless given."""
    return AtlasProfile.model_validate(
        {
            "name": "test",
            "index": str(index or mini_index()),
            "leakage": {"rules": list(rules), **(leakage or {})},
            "actions": actions or {},
            "budgets": {"max_actions": 100_000, "max_reveals": 100_000, **(budgets or {})},
        }
    )


def tight(profile: AtlasProfile, chars: int) -> AtlasProfile:
    """The profile with observations held to `chars`, less than a profile file may ask for."""
    budgets = profile.budgets.model_copy(update={"max_result_chars": chars})
    return profile.model_copy(update={"budgets": budgets})


def toolbox(profile: AtlasProfile | None = None, task: TaskRef = TASK, store: Any = None) -> Toolbox:
    profile = profile or profile_of()
    return Toolbox(View(store or mini_store(), profile, task), profile)


def code_of(result: ToolResult) -> str | None:
    return result.observation.get("error", {}).get("code")


def rids_in(items: list[dict[str, Any]]) -> list[int]:
    return [int(item["record"][1:]) for item in items]


def handles_in(text: str) -> set[str]:
    """Every handle-shaped word in an observation's text (no synthetic name looks like a handle)."""
    return set(re.findall(r"\b[REP]\d+\b", text))


def keys_in(node: Any) -> set[str]:
    """Every object key anywhere in an observation."""
    if isinstance(node, dict):
        return set(node).union(*(keys_in(value) for value in node.values()))
    if isinstance(node, list):
        return set().union(*(keys_in(value) for value in node))
    return set()


# --- the calls the property-style tests run -----------------------------------------------------------

RESOLVE_TEXTS = [
    "GENEA",
    "genea",
    "ZX-17",
    "zx17",
    "ZX17 mesylate",
    "factor",
    "f9",
    "ALPHA-1",
    "beta2",
    "microbe K2",
    "omega",
    "ligand",
    "heat",
    "Geneb",
    "marker M3",
    "quorvex",
    "g",
]
SEARCH_QUERIES = [
    "ZX-17 in ALPHA-1 cells",
    "GENEA knockout",
    "macrophages infection",
    "cells",
    "factor F9 delta T cells",
    "marker M3 down 40%; viability unchanged",
    "quorvex plimsoll",
    "tolerance lost",
    "omega syndrome model mice diet",
    "theta neurons heat pulse",
]
FILTER_SETS: list[dict[str, Any]] = [
    {},
    {"species_group": "human"},
    {"species_group": "mouse", "setting": "in_vitro"},
    {"is_cancer": True},
    {"lineage": "epithelial", "modality_group": "chemical"},
    {"perturbagen_key": "compound|zx17"},
    {"context_key": "ALPHA1"},
    {"cell_line_key": "BETA2"},
    {"setting": "in_vivo", "is_cancer": False},
]
RELATIONS = ("same_perturbagen", "same_context", "same_both")
# Words that stand in the setup text of records and in no name of the alias table: `resolve_entity`
# finds no name for them and guesses keys from the records that hold them (when three or more do).
TEXT_ONLY_NAMES = ["knockout", "mixed culture", "implantation", "hairpin", "macrophages", "mice"]


def battery(*, outcomes: bool, seed: int = 7) -> list[tuple[str, dict[str, Any]]]:
    """Calls that cover every action over the whole mini atlas. With `outcomes=False` none of them may
    show an outcome; with `outcomes=True` the outcome actions follow, then every experiment again."""
    rng = random.Random(seed)
    calls: list[tuple[str, dict[str, Any]]] = []
    for text in RESOLVE_TEXTS:
        calls += [("resolve_entity", {"text": text})]
        calls += [
            ("resolve_entity", {"text": text, "kind": kind})
            for kind in ("gene", "compound", "biologic", "cell_line", "pathogen", "any")
        ]
    calls += [("resolve_entity", {"text": text}) for text in TEXT_ONLY_NAMES]
    for query in SEARCH_QUERIES:
        calls += [("search_evidence", {"query": query, "filters": filters}) for filters in FILTER_SETS]
        calls += [
            ("search_evidence", {"query": query, "limit": limit, "offset": offset})
            for limit, offset in ((1, 0), (12, 0), (3, 2), (12, 14), (5, 500))
        ]
    calls += [("inspect_experiment", {"experiment": f"E{eid}"}) for eid in ALL_EIDS]
    calls += [("inspect_experiment", {"record": f"R{rid}"}) for rid in ALL_RIDS]
    calls += [("inspect_experiment", {"experiment": f"E{eid}", "offset": 1}) for eid in ALL_EIDS]
    calls += [("compare_interventions", {"experiment": f"E{eid}"}) for eid in ALL_EIDS]
    groups = [[1, 13], [1, 2, 10, 55, 56], [24, 30, 31], [4, 54], [12, 1], [37, 40, 22, 49]]
    groups += [rng.sample(ALL_RIDS, rng.randint(2, 8)) for _ in range(25)]
    calls += [("compare_interventions", {"records": [f"R{rid}" for rid in group]}) for group in groups]
    for rid in ALL_RIDS:
        calls += [
            ("find_related_experiments", {"record": f"R{rid}", "relation": relation})
            for relation in RELATIONS
        ]
    calls += [
        ("find_related_experiments", {"record": f"R{rid}", "relation": rng.choice(RELATIONS), "limit": 12})
        for rid in rng.sample(ALL_RIDS, 15)
    ]
    calls += [
        ("find_related_experiments", {"record": f"R{rid}", "relation": "same_perturbagen", "offset": 3})
        for rid in rng.sample(ALL_RIDS, 10)
    ]
    for _ in range(60):
        arguments: dict[str, Any] = {
            "query": " ".join(rng.sample(" ".join(SEARCH_QUERIES).split(), rng.randint(1, 5))),
            "filters": rng.choice(FILTER_SETS),
            "limit": rng.randint(1, 12),
            "offset": rng.choice((0, 0, 1, 5, 20)),
        }
        calls.append(("search_evidence", arguments))
    calls += [
        ("record_hypothesis", {"statement": "ZX-17 lowers marker M3 in ALPHA-1 cells", "confidence": "low"}),
        ("record_hypothesis", {"statement": "GENEA loss restores sensitivity", "records": ["R13", "R44"]}),
    ]
    if outcomes:
        calls += [
            ("search_outcomes", {"query": query}) for query in SEARCH_QUERIES + list(OUTCOME_ONLY_WORDS)
        ]
        calls += [
            ("search_outcomes", {"query": "marker down", "filters": filters, "limit": 3})
            for filters in FILTER_SETS
        ]
        calls += [
            ("compare_interventions", {"experiment": f"E{eid}", "with_outcomes": True}) for eid in ALL_EIDS
        ]
        calls += [
            ("reveal_outcome", {"records": [f"R{rid}" for rid in ALL_RIDS[start : start + 5]]})
            for start in range(0, len(ALL_RIDS), 5)
        ]
        calls += [("inspect_experiment", {"experiment": f"E{eid}"}) for eid in ALL_EIDS]
        calls += [("compare_interventions", {"records": ["R1", "R13"], "with_outcomes": True})]
    return calls


def outcome_strings(hidden_eids: frozenset[int] = frozenset()) -> list[str]:
    """Every outcome text of the mini atlas that is not also setup text of an experiment or record that
    can be seen. An end state that is another experiment's starting state is that experiment's setup;
    with the experiments `hidden_eids` out of sight (they and their records), their texts are setup of
    nothing visible, so the end states of the records that end in them stay in the list."""
    store = mini_store()
    records = [record for record in store.records(ALL_RIDS) if record.eid not in hidden_eids]
    experiments = [found for found in store.experiments(ALL_EIDS) if found.eid not in hidden_eids]
    setup = "\n".join(
        [record.pert_text for record in records]
        + [record.context for record in records]
        + [experiment.state_text for experiment in experiments]
        + [experiment.state_name for experiment in experiments]
        + [experiment.starting_cell_state for experiment in experiments]
        + [paper.title for paper in store.papers()]
    )
    found = store.outcomes(ALL_RIDS)
    texts = {outcome.delta for outcome in found.values()}
    texts |= {outcome.end_text for outcome in found.values()}
    texts |= {outcome.ending_cell_state for outcome in found.values()}
    kept = sorted(text for text in texts if text and text not in setup)
    assert {outcome.delta for outcome in found.values()} <= set(kept), "a delta of the fixture is setup text"
    return kept


def chain_end_texts(rids: Any = CHAINS) -> list[str]:
    """The end state and its description of each chain record: word for word the name and the
    description of the experiment the record ends in."""
    store = mini_store()
    found = store.outcomes(rids)
    for rid, outcome in found.items():
        linked = store.experiment(CHAINS[rid])
        assert (outcome.end_text, outcome.ending_cell_state) == (linked.state_text, linked.state_name)
    return [text for outcome in found.values() for text in (outcome.end_text, outcome.ending_cell_state)]


def outcome_hits(
    every_word: str,
    term: str | None = None,
    *,
    filters: Filters | None = None,
    hidden: Any = frozenset(),
    limit: int = 3,
) -> list[int]:
    """What search_outcomes must list, worked out from the store and from what the test says the query
    means: the records that hold every word of `every_word` (the query, a name written in parts given
    as one word), best first, then those that hold `term`, the one word a record must hold to be listed
    without holding them all (None: there is none). A term with a blank in it is a phrase: its words
    next to each other in the outcome, read here from the text itself."""
    store = mini_store()
    every = [hit.rid for hit in store.search_outcome_text(every_word, filters, mode="all")]
    if term and " " in term:
        together = re.compile(r"\b" + r"\W+".join(map(re.escape, term.split())))
        some = [
            hit.rid
            for hit in store.search_outcome_text(term, filters, mode="all")
            if together.search(outcome_text(hit.rid))
        ]
    else:
        some = [hit.rid for hit in store.search_outcome_text(term, filters)] if term else []
    ranked = every + [rid for rid in some if rid not in every]
    return [rid for rid in ranked if rid not in hidden][:limit]


def outcome_text(rid: int) -> str:
    """Everything the mini atlas says happened in a record, lower-cased."""
    outcome = mini_store().outcomes([rid])[rid]
    return f"{outcome.delta} | {outcome.ending_cell_state} | {outcome.end_text}".lower()


class Traced:
    """A store that notes which of its methods run and which tables are read while each runs."""

    def __init__(self, store: AtlasStore) -> None:
        self._store = store
        self.called: list[str] = []
        self.reads: set[tuple[str, str]] = set()
        self._running = "<none>"
        store._connection().set_authorizer(self._watch)

    def _watch(self, action: int, table: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_READ and table:
            self.reads.add((self._running, table))
        return sqlite3.SQLITE_OK

    def __getattr__(self, name: str) -> Any:
        member = getattr(self._store, name)
        if not callable(member):
            return member

        def traced(*args: Any, **kwargs: Any) -> Any:
            self.called.append(name)
            before, self._running = self._running, name
            try:
                return member(*args, **kwargs)
            finally:
                self._running = before

        return traced

    def outcome_reads(self) -> set[tuple[str, str]]:
        return {(method, table) for method, table in self.reads if "outcome" in table}

    def forget(self) -> None:
        """Start over: what ran and what was read before now does not count."""
        self.called.clear()
        self.reads.clear()


# --- 4.1 the profile ----------------------------------------------------------------------------------


# The actions and the reveals are what a trial is meant to run into; the token and dollar limits are
# safety stops, and the reserve leaves the last call the time one slow reply can take.
DEFAULT_BUDGETS = {
    "max_actions": 20,
    "max_reveals": 15,
    "max_turns": 30,
    "max_result_chars": 6000,
    "max_total_tokens": 1_200_000,
    "max_usd": 5.0,
    "deadline_sec": 2400,
    "final_answer_reserve_sec": 900,
}


def test_the_three_shipped_profiles_load_and_differ_only_as_stated():
    poc = load_profile(PROFILES / "poc_none.yaml")
    control = load_profile(PROFILES / "control_no_actions.yaml")
    source = load_profile(PROFILES / "source_paper.yaml")
    assert (poc.name, control.name, source.name) == ("poc-none", "control-no-actions", "source-paper")
    assert poc.index == Path("outputs/atlas/p2c_v2_r3") and poc.index_id is None
    assert poc.leakage.model_dump() == {
        "rules": [],
        "blocklist_path": None,
        "undated": "keep",
        "outcomes": "revealable",
        "end_state_experiments": "show",
        "hide_paper_identity": False,
        "audit": True,
    }
    assert poc.actions.model_dump() == {"enabled": list(ACTIONS), "reveal_requires_hypothesis": False}
    assert poc.budgets.model_dump() == DEFAULT_BUDGETS
    same = {"name"}
    assert control.model_dump(exclude=same) == poc.model_dump(exclude=same) | {
        "actions": {"enabled": [], "reveal_requires_hypothesis": False}
    }
    assert source.model_dump(exclude=same) == poc.model_dump(exclude=same) | {
        "leakage": poc.leakage.model_dump() | {"rules": ["source_paper"]}
    }


def test_a_profile_states_only_what_it_changes():
    minimal = AtlasProfile.model_validate({"name": "m", "index": "somewhere"})
    assert minimal.model_dump(exclude={"name", "index"}) == load_profile(
        PROFILES / "poc_none.yaml"
    ).model_dump(exclude={"name", "index"})
    assert minimal.budgets.model_dump() == DEFAULT_BUDGETS


def test_the_summary_line_names_every_budget_and_what_is_hidden():
    profile = profile_of(
        rules=("source_paper",),
        leakage={"end_state_experiments": "hide"},
        budgets={"max_usd": 2.5, "deadline_sec": 1800.0, "final_answer_reserve_sec": 600},
    )
    line = profile.summary()
    assert "\n" not in line and line.startswith("atlas profile test: index_id=unpinned, ")
    # Every budget a trial can be stopped by is in the line: the loop's limits as well as the Toolbox's.
    assert set(type(profile.budgets).model_fields) == set(DEFAULT_BUDGETS)
    for name in DEFAULT_BUDGETS:
        assert f", {name}=" in line, name
    for part in ("max_total_tokens=1200000", "max_usd=2.5", "deadline_sec=1800", "max_reveals=100000"):
        assert part in line
    assert "leakage rules=['source_paper']" in line and "outcomes=revealable" in line
    assert "end_state_experiments=hide" in line and "actions=8" in line


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "red"}, "colour"),
        ({"leakage": {"rule": []}}, "leakage.rule"),
        ({"leakage": {"rules": ["same_author"]}}, "leakage.rules.0"),
        ({"leakage": {"rules": ["source_paper", "source_paper"]}}, "twice"),
        ({"leakage": {"rules": ["blocklist"]}}, "blocklist_path"),
        ({"leakage": {"outcomes": "sometimes"}}, "leakage.outcomes"),
        ({"leakage": {"end_state_experiments": "some"}}, "leakage.end_state_experiments"),
        ({"leakage": {"undated": "maybe"}}, "leakage.undated"),
        ({"actions": {"enabled": ["run_code"]}}, "actions.enabled.0"),
        ({"actions": {"enabled": ["reveal_outcome", "reveal_outcome"]}}, "twice"),
        (
            {"actions": {"enabled": ["reveal_outcome"], "reveal_requires_hypothesis": True}},
            "record_hypothesis",
        ),
        ({"budgets": {"max_actions": -1}}, "budgets.max_actions"),
        ({"budgets": {"max_turns": 0}}, "budgets.max_turns"),
        ({"budgets": {"max_result_chars": 10}}, "budgets.max_result_chars"),
        ({"budgets": {"max_tokens": 5}}, "budgets.max_tokens"),
        ({"budgets": {"deadline_sec": 100, "final_answer_reserve_sec": 100}}, "final_answer_reserve_sec"),
        ({"name": ""}, "name"),
        # A value of another type than the key's is refused, not read as something near it.
        (
            {"leakage": {"hide_paper_identity": "yes"}},
            "leakage.hide_paper_identity: Input should be a valid bool",
        ),
        ({"leakage": {"audit": 1}}, "leakage.audit"),
        ({"leakage": {"rules": "source_paper"}}, "leakage.rules"),
        ({"actions": {"reveal_requires_hypothesis": "false"}}, "actions.reveal_requires_hypothesis"),
        ({"budgets": {"max_actions": True}}, "budgets.max_actions: Input should be a valid integer"),
        ({"budgets": {"max_reveals": "15"}}, "budgets.max_reveals"),
        ({"budgets": {"max_turns": 30.0}}, "budgets.max_turns"),
        ({"budgets": {"max_usd": True}}, "budgets.max_usd"),
        ({"budgets": {"deadline_sec": "2400"}}, "budgets.deadline_sec"),
        ({"name": 7}, "name"),
        ({"index_id": 3}, "index_id"),
        # With an action enabled there has to be time to act in.
        ({"budgets": {"deadline_sec": 920}}, "budgets leave 20 s to act in"),
        ({"budgets": {"deadline_sec": 930}}, "with an action enabled at least 60 s are needed"),
        ({"budgets": {"deadline_sec": 2400, "final_answer_reserve_sec": 2371}}, "no action would ever run"),
    ],
)
def test_a_profile_with_an_unknown_or_unusable_key_is_refused(tmp_path, change, message):
    path = tmp_path / "profile.yaml"
    path.write_text(json.dumps({"name": "bad", "index": "x"} | change), encoding="utf-8")
    with pytest.raises(ProfileError, match=re.escape(message)):
        load_profile(path)


def test_a_whole_number_is_taken_for_seconds_and_dollars(tmp_path):
    path = tmp_path / "profile.yaml"
    path.write_text(
        "name: whole\nindex: x\nleakage:\n  blocklist_path: lists/block.json\n"
        "budgets:\n  max_usd: 5\n  deadline_sec: 1800\n  final_answer_reserve_sec: 600\n",
        encoding="utf-8",
    )
    profile = load_profile(path)
    budgets = profile.budgets
    assert (budgets.max_usd, budgets.deadline_sec, budgets.final_answer_reserve_sec) == (5.0, 1800.0, 600.0)
    assert all(isinstance(value, float) for value in (budgets.max_usd, budgets.deadline_sec))
    # A path is text in the file, and what a job file carries (JSON) reads back as the same profile.
    assert profile.index == Path("x") and profile.leakage.blocklist_path == Path("lists/block.json")
    carried = json.loads(json.dumps(profile.model_dump(mode="json")))
    assert AtlasProfile.model_validate(carried) == profile
    assert "max_usd=5," in profile.summary() and "deadline_sec=1800," in profile.summary()


def test_a_profile_with_actions_needs_an_acting_window_of_two_turns(monkeypatch):
    def budgets(deadline: float, reserve: float, enabled: list[str] | None = None) -> AtlasProfile:
        change: dict[str, Any] = {"budgets": {"deadline_sec": deadline, "final_answer_reserve_sec": reserve}}
        if enabled is not None:
            change["actions"] = {"enabled": enabled}
        return AtlasProfile.model_validate({"name": "window", "index": "x"} | change)

    assert atlas_config.MIN_TURN_SEC == 30.0
    # The loop asks for the final answer once less than MIN_TURN_SEC of acting time is left, and it reads
    # the clock after the trial has set up: a window of exactly that (930 - 900) is under it by then and
    # no trial ever runs an action. Twice that is the least a profile may leave.
    assert budgets(960, 900).budgets.deadline_sec == 960 and budgets(60, 0).budgets.deadline_sec == 60
    for deadline, reserve in ((920, 900), (2400, 2371), (29, 0), (930, 900), (930.5, 900), (59.5, 0)):
        with pytest.raises(ValueError, match="no action would ever run") as refused:
            budgets(deadline, reserve)
        message = str(refused.value)
        assert "deadline_sec" in message and "final_answer_reserve_sec" in message
        assert "at least 60 s are needed" in message and "less than 30 s" in message
    assert "budgets leave 59.5 s to act in (deadline_sec 59.5 - final_answer_reserve_sec 0)" in message
    with pytest.raises(ValueError, match="no action would ever run"):
        budgets(920, 900, ["record_hypothesis"])
    # The control has no action to run: it only needs the reserve to be below the deadline.
    control = budgets(920, 900, [])
    assert control.actions.enabled == [] and control.budgets.deadline_sec == 920
    with pytest.raises(ValueError, match="must be below"):
        budgets(900, 900, [])
    # One definition: the limit is read when a profile is checked.
    monkeypatch.setattr(atlas_config, "MIN_TURN_SEC", 5.0)
    assert budgets(920, 900).budgets.final_answer_reserve_sec == 900
    assert budgets(910, 900).budgets.deadline_sec == 910
    with pytest.raises(ValueError, match="at least 10 s are needed.*less than 5 s"):
        budgets(909, 900)
    # The profile files name the same number, and the three that ship leave far more.
    for name in ("poc_none", "source_paper", "control_no_actions"):
        text = (PROFILES / f"{name}.yaml").read_text(encoding="utf-8")
        assert "deadline_sec minus this must be at least 60" in text, name
        shipped = load_profile(PROFILES / f"{name}.yaml").budgets
        assert shipped.deadline_sec - shipped.final_answer_reserve_sec >= 60


def test_the_acting_window_is_printed_with_one_decimal_at_most():
    def refusal(deadline: float, reserve: float) -> str:
        budgets = {"deadline_sec": deadline, "final_answer_reserve_sec": reserve}
        with pytest.raises(ValueError, match="no action would ever run") as refused:
            AtlasProfile.model_validate({"name": "window", "index": "x", "budgets": budgets})
        return str(refused.value)

    # 959.999 - 900 is 59.999000000000024 as a float. Cut, never rounded up to the 60 that is enough.
    assert 959.999 - 900 != 59.999
    message = refusal(959.999, 900)
    assert "budgets leave 59.9 s to act in (deadline_sec 959.999 - final_answer_reserve_sec 900)" in message
    assert "59.99" not in message.replace("959.999", "")
    assert "budgets leave 59.9 s to act in" in refusal(959.99999999, 900)
    assert "budgets leave 30.5 s to act in" in refusal(930.5, 900)
    assert "budgets leave 20 s to act in" in refusal(920, 900)
    assert "budgets leave 0.3 s to act in" in refusal(900.35, 900)


@pytest.mark.parametrize("name", ["poc_none", "source_paper", "control_no_actions"])
def test_an_ext_profile_differs_from_its_base_in_name_and_index_only(name):
    base, ext = (load_profile(PROFILES / f"{stem}.yaml").model_dump() for stem in (name, f"{name}_ext"))
    assert {key for key in base if base[key] != ext[key]} == {"name", "index", "index_id"}
    assert ext["name"] == f"{base['name']}-ext" and ext["index_id"]
    assert Path(ext["index"]).name == "p2c_v2_ext_r2"


def test_a_missing_or_malformed_profile_file_is_a_profile_error(tmp_path):
    with pytest.raises(ProfileError, match="cannot read"):
        load_profile(tmp_path / "absent.yaml")
    (tmp_path / "list.yaml").write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="mapping"):
        load_profile(tmp_path / "list.yaml")
    (tmp_path / "broken.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ProfileError, match="cannot read"):
        load_profile(tmp_path / "broken.yaml")


def test_resolving_a_profile_fills_the_index_id_and_makes_paths_absolute(tmp_path):
    index = mini_index()
    relative = AtlasProfile.model_validate({"name": "r", "index": index.name})
    resolved = resolve_profile(relative, root=index.parent)
    assert resolved.index == index.resolve() and resolved.index.is_absolute()
    assert resolved.index_id == read_manifest(index)["index_id"] == mini_store().index_id
    # What a job file carries reads back as the same profile.
    carried = json.loads(json.dumps(resolved.model_dump(mode="json")))
    assert AtlasProfile.model_validate(carried) == resolved
    assert resolve_profile(resolved, root=tmp_path) == resolved
    assert "index_id=" + resolved.index_id in resolved.summary()


def test_a_profile_that_does_not_fit_its_index_is_refused(tmp_path):
    index = mini_index()
    pinned = profile_of().model_copy(update={"index_id": "0" * 16})
    with pytest.raises(ProfileError, match="pins index_id 0000000000000000"):
        resolve_profile(pinned)
    with pytest.raises(ProfileError, match="pins index_id"):
        manifest_index_id(pinned)
    with pytest.raises(ProfileError, match="pins index_id"):
        View.open(pinned, TASK)
    with pytest.raises(ProfileError, match="no index at"):
        resolve_profile(profile_of(tmp_path / "nowhere"))
    no_manifest = tmp_path / "half"
    no_manifest.mkdir()
    shutil.copy(index / "atlas.sqlite", no_manifest / "atlas.sqlite")
    with pytest.raises(ProfileError, match="manifest"):
        resolve_profile(profile_of(no_manifest))
    missing_list = profile_of(rules=("blocklist",), leakage={"blocklist_path": str(tmp_path / "no.json")})
    with pytest.raises(ProfileError, match="no blocklist file"):
        resolve_profile(missing_list)
    right = profile_of().model_copy(update={"index_id": mini_store().index_id})
    assert View.open(right, TASK).task == TASK


def test_the_profile_command_prints_the_resolved_profile_or_one_error_line(tmp_path, capsys):
    good = tmp_path / "good.yaml"
    good.write_text(json.dumps({"name": "good", "index": str(mini_index())}), encoding="utf-8")
    assert atlas_config.main([str(good)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["index_id"] == mini_store().index_id and printed["budgets"]["max_actions"] == 20
    bad = tmp_path / "bad.yaml"
    bad.write_text(json.dumps({"name": "bad", "index": str(tmp_path / "nowhere")}), encoding="utf-8")
    assert atlas_config.main([str(bad)]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert atlas_config.main([]) == 2


# --- 4.2 the rules ------------------------------------------------------------------------------------


def hidden_by(a_view: View) -> tuple[set[int], set[int], set[int]]:
    """(rids, eids, pids) the View does not show, found by asking it for everything."""
    seen_rids = {record.rid for record in a_view.records(ALL_RIDS)}
    seen_eids = {experiment.eid for experiment in a_view.experiments(ALL_EIDS)}
    seen_pids = {paper.pid for paper in a_view.papers(ALL_PIDS)}
    return set(ALL_RIDS) - seen_rids, set(ALL_EIDS) - seen_eids, set(ALL_PIDS) - seen_pids


def rids_of_papers(*pids: int) -> set[int]:
    return {ref.rid for ref in mini_store().refs_of_papers(pids)}


def test_with_no_rule_nothing_is_hidden():
    a_view = View(mini_store(), profile_of(), TASK)
    assert hidden_by(a_view) == (set(), set(), set())
    assert not a_view.hides_anything and a_view.own_pids == {1}
    assert a_view.describe() == {
        "task_id": "task-1",
        "paper_id": PAPER_SUFFIX[1],
        "rules": [],
        "own_papers": 1,
        "hidden_papers": 0,
        "hidden_end_state_experiments": 0,
        "hidden_records": 0,
        "outcomes": "revealable",
        "end_state_experiments": "show",
        "notes": [],
    }


@pytest.mark.parametrize("pid", ALL_PIDS)
def test_source_paper_hides_every_record_of_the_question_s_paper(pid):
    a_view = View(mini_store(), profile_of(rules=("source_paper",)), TaskRef("t", PAPER_SUFFIX[pid]))
    rids, eids, pids = hidden_by(a_view)
    assert rids == rids_of_papers(pid) and pids == {pid}
    assert eids == {experiment.eid for experiment in mini_store().experiments_of_paper(pid)}
    assert a_view.describe()["hidden_records"] == len(rids) and a_view.hides_anything


@pytest.mark.parametrize(
    "paper_id",
    [
        "2026.02.17.000004v1",
        "2026.02.17.000004V12",
        " 2026.02.17.000004 ",
        "10.64898/2026.02.17.000004",
        "10.64898/2026.02.17.000004v2",
        "https://doi.org/10.64898/2026.02.17.000004",
        " HTTPS://DOI.ORG/10.64898/2026.02.17.000004V3 ",
        "doi:10.64898/2026.02.17.000004",
        # What the page of a preprint server adds after the suffix.
        "2026.02.17.000004.full",
        "2026.02.17.000004v1.full",
        "2026.02.17.000004v2.abstract",
        "2026.02.17.000004v3.full.pdf",
        "https://www.biorxiv.org/content/10.64898/2026.02.17.000004v1.full",
        "https://www.medrxiv.org/content/10.64898/2026.02.17.000004v2.full.pdf",
        "https://www.biorxiv.org/content/10.64898/2026.02.17.000004V1.ABSTRACT ",
        "https://www.biorxiv.org/content/10.64898/2026.02.17.000004v4.full-text",
        "https://www.biorxiv.org/content/biorxiv/early/10.64898/2026.02.17.000004.full.pdf+html",
    ],
)
def test_the_paper_id_matches_with_a_version_or_as_a_full_doi(paper_id):
    a_view = View(mini_store(), profile_of(rules=("source_paper",)), TaskRef("t", paper_id))
    assert hidden_by(a_view)[2] == {4} and a_view.own_pids == {4}
    assert paper_key(paper_id) == "2026.02.17.000004"
    # The dated rule reads the id the same way: it finds the date, and hides the paper itself with the
    # two later ones. (Read as written, an id with a space or a link in front "carries no date".)
    dated = View(mini_store(), profile_of(rules=("dated_on_or_after_question",)), TaskRef("t", paper_id))
    assert hidden_by(dated)[2] == {4, 6, 8} and dated.own_pids == {4}
    assert not any("carries no date" in note for note in dated.notes)


def test_a_paper_id_is_cut_to_the_doi_suffix_wherever_the_prefix_stands():
    assert paper_key("10.1101/000042") == paper_key("https://doi.org/10.1101/000042") == "000042"
    assert paper_key("10.1101/abc/def") == "abc/def"  # a suffix may hold a slash
    assert paper_key("https://example.org/10.1101/abc/defV2") == "abc/def"
    assert paper_key("example/2026.02.17.000004") == "2026.02.17.000004"  # no prefix: after the first "/"
    assert paper_key("https://doi.org/10.5555/10.1101/000042") == "000042"  # the last prefix counts
    # "10.12345/" at the end of a longer number, or with too few digits, is no prefix.
    assert paper_key("example/2010.12345/7") == "2010.12345/7" and paper_key("example/10.12/7") == "10.12/7"
    assert paper_key("v2") == "v2"
    assert paper_key("000042V1") == "000042"
    # The page of a link is dropped at the end only, after the version, and never down to nothing.
    assert paper_key("000042.abstract") == paper_key("10.1101/000042v1.full") == "000042"
    assert paper_key(".full") == ".full" and paper_key("v2.full") == "v2.full"
    assert paper_key("000042.fuller") == "000042.fuller" and paper_key("full.000042") == "full.000042"
    # No paper of the mini atlas is another's once the page is dropped: the ids stay one per paper.
    assert len({paper_key(paper.doi_suffix) for paper in mini_store().papers()}) == MINI_COUNTS["papers"]
    # An old-style id has no date: the dated rule notes it and hides nothing, under either spelling.
    for paper_id in (PAPER_SUFFIX[PID_UNDATED], f"https://doi.org/10.1101/{PAPER_SUFFIX[PID_UNDATED]}"):
        a_view = View(mini_store(), profile_of(rules=("dated_on_or_after_question",)), TaskRef("t", paper_id))
        assert hidden_by(a_view) == (set(), set(), set()) and a_view.own_pids == {PID_UNDATED}
        assert any("carries no date" in note for note in a_view.notes)


def test_a_paper_id_the_atlas_does_not_have_hides_nothing_and_says_so():
    a_view = View(mini_store(), profile_of(rules=("source_paper",)), TaskRef("t", "2031.01.01.999999"))
    assert hidden_by(a_view) == (set(), set(), set()) and a_view.own_pids == set()
    assert any("no atlas paper" in note for note in a_view.notes)
    # A longer or shorter number is another paper, not a version of this one.
    assert (
        View(mini_store(), profile_of(rules=("source_paper",)), TaskRef("t", "2026.02.17.0000041")).own_pids
        == set()
    )
    assert View(mini_store(), profile_of(rules=("source_paper",)), TaskRef("t", "00004")).own_pids == set()


@pytest.mark.parametrize(
    ("pid", "undated", "expected"),
    [
        (4, "keep", {4, 6, 8}),  # dated 2026-02-17: itself and the two later papers; P3 (2026-01-20) stays
        (4, "drop", {4, 5, 6, 8}),
        (1, "keep", {1, 2, 3, 4, 6, 7, 8}),  # the earliest paper: only the undated one stays
        (1, "drop", set(ALL_PIDS)),
        (8, "keep", {8}),
    ],
)
def test_the_dated_rule_hides_papers_on_or_after_the_question_s_date(pid, undated, expected):
    profile = profile_of(rules=("dated_on_or_after_question",), leakage={"undated": undated})
    a_view = View(mini_store(), profile, TaskRef("t", PAPER_SUFFIX[pid]))
    rids, _, pids = hidden_by(a_view)
    assert pids == expected and rids == rids_of_papers(*expected)


@pytest.mark.parametrize("undated", ["keep", "drop"])
def test_the_dated_rule_hides_nothing_for_an_undated_question_and_says_so(undated):
    profile = profile_of(rules=("dated_on_or_after_question",), leakage={"undated": undated})
    a_view = View(mini_store(), profile, TaskRef("t", PAPER_SUFFIX[PID_UNDATED]))
    assert hidden_by(a_view) == (set(), set(), set())
    assert any("carries no date" in note and "hides nothing" in note for note in a_view.notes)
    assert a_view.own_pids == {PID_UNDATED}


def write_blocklist(
    tmp_path: Path, rids: list[int], task_id: str = "task-1", name: str = "blocklist.json"
) -> Path:
    path = tmp_path / name
    row_ids = [record.row_id for record in mini_store().records(rids)]
    path.write_text(json.dumps({task_id: row_ids, "another-task": []}), encoding="utf-8")
    return path


# K2 records of three papers, every record of experiment E2, every record of paper P8.
BLOCKED = [18, 22, 49, 50, 5, 6, 7, 55, 56, 57, 58, 59, 60]


def test_the_blocklist_hides_its_rows_and_what_they_empty(tmp_path):
    profile = profile_of(
        rules=("blocklist",), leakage={"blocklist_path": str(write_blocklist(tmp_path, BLOCKED))}
    )
    a_view = View(mini_store(), profile, TaskRef("task-1"))  # the blocklist needs no paper_id
    rids, eids, pids = hidden_by(a_view)
    assert rids == set(BLOCKED) and eids == {2, 19, 20} and pids == {8}
    store = mini_store()
    assert a_view.n_experiments(store.paper(1)) == 3  # E2 of P1 is gone
    assert a_view.n_arms(store.experiment(8)) == 2 and [ref.rid for ref in a_view.arms(8)] == [23, 24]
    assert a_view.n_arms(store.experiment(2)) == 0 and a_view.arms(2) == []
    assert [found.eid for found in a_view.experiments_of_paper(1)] == [1, 3, 4]
    assert a_view.describe()["hidden_records"] == len(BLOCKED)
    assert hidden_by(View(mini_store(), profile, TaskRef("another-task"))) == (set(), set(), set())


def test_a_blocklist_that_cannot_be_applied_stops_the_run(tmp_path):
    path = write_blocklist(tmp_path, BLOCKED)
    profile = profile_of(rules=("blocklist",), leakage={"blocklist_path": str(path)})
    with pytest.raises(LeakageError, match="no entry for task unlisted"):
        View(mini_store(), profile, TaskRef("unlisted"))
    path.write_text(json.dumps({"task-1": ["not-a-row-id"]}), encoding="utf-8")
    with pytest.raises(LeakageError, match="1 row_ids the index does not have"):
        View(mini_store(), profile, TASK)
    path.write_text(json.dumps({"task-1": "R1"}), encoding="utf-8")
    with pytest.raises(LeakageError, match="must be a list of row_ids"):
        View(mini_store(), profile, TASK)
    path.write_text("[1, 2", encoding="utf-8")
    with pytest.raises(LeakageError, match="cannot read the blocklist"):
        View(mini_store(), profile, TASK)
    path.unlink()
    with pytest.raises(LeakageError, match="cannot read the blocklist"):
        View(mini_store(), profile, TASK)


@pytest.mark.parametrize("rule", ["source_paper", "dated_on_or_after_question"])
def test_a_rule_that_needs_the_paper_id_fails_closed_without_one(rule):
    with pytest.raises(LeakageError, match=f"{rule} needs the task's paper_id"):
        View(mini_store(), profile_of(rules=(rule,)), TaskRef("t", None))


def test_an_unknown_rule_fails_closed():
    profile = profile_of()
    unchecked = profile.model_copy(
        update={"leakage": profile.leakage.model_copy(update={"rules": ["same_lab"]})}
    )
    with pytest.raises(LeakageError, match="unknown leakage rule 'same_lab'"):
        View(mini_store(), unchecked, TASK)
    unchecked = profile.model_copy(
        update={"leakage": profile.leakage.model_copy(update={"rules": ["blocklist"]})}
    )
    with pytest.raises(LeakageError, match="blocklist_path"):
        View(mini_store(), unchecked, TASK)


def test_rules_add_up(tmp_path):
    profile = profile_of(
        rules=("source_paper", "dated_on_or_after_question", "blocklist"),
        leakage={"blocklist_path": str(write_blocklist(tmp_path, [13, 37, 38, 39]))},
    )
    rids, eids, pids = hidden_by(View(mini_store(), profile, TaskRef("task-1", PAPER_SUFFIX[6])))
    assert pids == {6, 8} and eids == {13, 15, 16, 19, 20}
    assert rids == rids_of_papers(6, 8) | {13, 37, 38, 39}


# --- 4.2 an end state that is an experiment -----------------------------------------------------------

# R2 ends in E2 (R5, R6, R7) and R25 in E10 (R27, R28, R29); R43 ends in E16 (R46, R47, R48).
BLOCKED_CHAIN = [2, 25]


def test_the_blocklist_also_hides_the_experiments_its_records_end_in(tmp_path):
    path = write_blocklist(tmp_path, BLOCKED_CHAIN)
    profile = profile_of(rules=("blocklist",), leakage={"blocklist_path": str(path)})
    a_view = View(mini_store(), profile, TASK)
    rids, eids, pids = hidden_by(a_view)
    assert (rids, eids, pids) == ({2, 25, 5, 6, 7, 27, 28, 29}, {2, 10}, set())
    assert a_view.hides_anything and a_view.describe()["hidden_records"] == 8
    assert a_view.describe()["hidden_end_state_experiments"] == 2
    assert a_view.notes == [
        "blocklist: 2 experiments that a blocked record ends in are hidden with their 6 records"
    ]
    store = mini_store()
    # Every count follows: the papers lose an experiment each, the experiments have no arm.
    assert a_view.n_experiments(store.paper(1)) == 3 and a_view.n_experiments(store.paper(3)) == 2
    assert a_view.n_arms(store.experiment(2)) == 0 and a_view.arms(10) == []
    assert [found.eid for found in a_view.experiments_of_paper(1)] == [1, 3, 4]
    assert [ref.rid for ref in a_view.arms(1)] == [1, 3, 4]
    # One step only: E16, which a record that is not blocked ends in, stays.
    assert a_view.experiment(16) is not None and a_view.record(43) is not None

    # What the rule is for: the end state of a blocked record, which is the name and the description
    # of the experiment it ends in, is in no answer, although outcomes can be revealed.
    box = toolbox(profile, TASK)
    secrets = chain_end_texts(BLOCKED_CHAIN)
    assert len(set(secrets)) == 4
    answered = 0
    for action, arguments in battery(outcomes=True):
        result = box.call(action, arguments)
        assert not [text for text in secrets if text in result.text], (action, arguments)
        if "error" not in result.observation:
            answered += 1
            assert not handles_in(result.text) & {"R2", "R25", "E2", "E10"}, (action, arguments)
    assert answered > 300
    # Without the step the description is one inspect away.
    shown = toolbox().call("inspect_experiment", {"experiment": "E2"}).observation["state"]
    assert shown["state_text"] == store.outcomes([2])[2].end_text
    assert code_of(box.call("inspect_experiment", {"experiment": "E2"})) == "unknown_handle"

    # A blocked record that lies in such an experiment is hidden once, and counted once.
    inside = write_blocklist(tmp_path, [2, 5, 6], name="inside.json")
    overlap = View(
        mini_store(), profile_of(rules=("blocklist",), leakage={"blocklist_path": str(inside)}), TASK
    )
    assert hidden_by(overlap) == ({2, 5, 6, 7}, {2}, set())
    assert overlap.describe()["hidden_records"] == 4 and overlap.n_experiments(store.paper(1)) == 3

    # A blocked record of a paper that another rule hides whole adds nothing, and says nothing.
    both = profile_of(rules=("source_paper", "blocklist"), leakage={"blocklist_path": str(path)})
    hiding_p1 = View(mini_store(), both, TASK)
    assert hidden_by(hiding_p1) == (rids_of_papers(1) | {25, 27, 28, 29}, {1, 2, 3, 4, 10}, {1})
    assert hiding_p1.describe()["hidden_end_state_experiments"] == 1
    assert hiding_p1.describe()["hidden_records"] == 12 + 4
    assert hiding_p1.notes == [
        "blocklist: 1 experiments that a blocked record ends in are hidden with their 3 records"
    ]


def test_end_state_experiments_hide_hides_every_experiment_a_record_ends_in():
    assert set(CHAINS.values()) == mini_store().end_state_eids() == {2, 10, 16}
    for outcomes in ("revealable", "hidden"):
        profile = profile_of(leakage={"end_state_experiments": "hide", "outcomes": outcomes})
        a_view = View(mini_store(), profile, TASK)
        rids, eids, pids = hidden_by(a_view)
        assert (rids, eids, pids) == ({5, 6, 7, 27, 28, 29, 46, 47, 48}, {2, 10, 16}, set())
        described = a_view.describe()
        assert (described["end_state_experiments"], described["hidden_end_state_experiments"]) == ("hide", 3)
        assert described["hidden_records"] == 9 and a_view.hides_anything
        assert a_view.notes == [
            "end_state_experiments hide: 3 experiments that some record ends in are hidden with their "
            "9 records"
        ]
    # The records that end in them stay, with their outcome but not the link.
    box = toolbox(profile_of(leakage={"end_state_experiments": "hide"}))
    shown = box.call("reveal_outcome", {"records": ["R2", "R1"]}).observation["outcomes"]
    assert [item["record"] for item in shown] == ["R2", "R1"] and shown[0]["delta"]
    assert "leads_to_experiment" not in shown[0]
    # The default shows them, and says so.
    plain = View(mini_store(), profile_of(), TASK)
    assert plain.describe()["end_state_experiments"] == "show" and not plain.hide_end_states


def test_outcomes_hidden_alone_is_not_outcome_blind_for_a_record_that_ends_in_an_experiment():
    # The stated limit of `outcomes: hidden` (config.py, view.py): R2's end state and its description
    # are the name and the description of E2, which is setup.
    end = mini_store().outcomes([2])[2]
    hidden = toolbox(profile_of(leakage={"outcomes": "hidden"}))
    assert code_of(hidden.call("reveal_outcome", {"records": ["R2"]})) == "outcomes_hidden"
    inspected = hidden.call("inspect_experiment", {"experiment": "E2"})
    assert inspected.observation["state"]["state_text"] == end.end_text
    siblings = hidden.call("inspect_experiment", {"record": "R2"}).observation["sibling_experiments"]
    assert end.ending_cell_state in [item["state_name"] for item in siblings]
    assert inspected.log["charged"] == {"actions": 1, "reveals": 0}
    # With the experiments hidden as well, neither is anywhere.
    blind = toolbox(profile_of(leakage={"outcomes": "hidden", "end_state_experiments": "hide"}))
    assert code_of(blind.call("inspect_experiment", {"experiment": "E2"})) == "unknown_handle"
    for action, arguments in [
        ("inspect_experiment", {"record": "R2"}),
        ("search_evidence", {"query": end.end_text[:200], "limit": 12}),
        ("search_evidence", {"query": "tolerant ALPHA-1 cells that keep dividing", "limit": 12}),
        ("find_related_experiments", {"record": "R2", "relation": "same_context", "limit": 12}),
    ]:
        result = blind.call(action, arguments)
        assert code_of(result) is None
        assert end.end_text not in result.text and end.ending_cell_state not in result.text
        assert not handles_in(result.text) & {"E2", "R5", "R6", "R7"}


# --- 4.2 invariant 1: a hidden record never appears, counts are taken after hiding --------------------

SCENARIOS = (
    "source_paper",
    "dated",
    "dated_drop",
    "blocklist",
    "source_and_blocklist",
    "blocklist_chain",
    "end_states",
)


def scenario(name: str, tmp_path: Path, **leakage: Any) -> tuple[AtlasProfile, TaskRef]:
    if name == "end_states":
        return profile_of(leakage={"end_state_experiments": "hide"} | leakage), TASK
    if name == "blocklist_chain":
        path = write_blocklist(tmp_path, BLOCKED_CHAIN, name="chain.json")
        return profile_of(rules=("blocklist",), leakage={"blocklist_path": str(path)} | leakage), TASK
    blocklist = {"blocklist_path": str(write_blocklist(tmp_path, BLOCKED))}
    if name == "source_paper":
        return profile_of(rules=("source_paper",), leakage=leakage), TASK
    if name == "dated":
        return profile_of(rules=("dated_on_or_after_question",), leakage=leakage), TaskRef(
            "task-1", PAPER_SUFFIX[4]
        )
    if name == "dated_drop":
        profile = profile_of(rules=("dated_on_or_after_question",), leakage={"undated": "drop"} | leakage)
        return profile, TaskRef("task-1", PAPER_SUFFIX[4])
    if name == "blocklist":
        return profile_of(rules=("blocklist",), leakage=blocklist | leakage), TASK
    return profile_of(rules=("source_paper", "blocklist"), leakage=blocklist | leakage), TASK


def related_rids(anchor: int, relation: str, hidden: set[int]) -> set[int]:
    """What find_related_experiments must count, worked out from the raw tables."""
    store = mini_store()
    records = {record.rid: record for record in store.records(ALL_RIDS)}
    agents = store.perturbagens(ALL_RIDS)
    core = {agent.perturbagen_key for agent in agents[anchor] if agent.kind != "disease_state"}
    found = set()
    for rid, record in records.items():
        if rid == anchor or rid in hidden:
            continue
        same_agent = bool(core & {agent.perturbagen_key for agent in agents[rid]})
        same_context = record.context_key == records[anchor].context_key
        wanted = {
            "same_perturbagen": same_agent,
            "same_context": same_context,
            "same_both": same_agent and same_context,
        }
        if wanted[relation]:
            found.add(rid)
    return found


def check_counts(name: str, arguments: dict[str, Any], observation: dict[str, Any], hidden: set[int]) -> None:
    store = mini_store()
    if name == "search_evidence":
        matches = store.search_setup_text(arguments["query"], Filters(**arguments.get("filters", {})))
        expected = [hit.rid for hit in matches if hit.rid not in hidden]
        offset, limit = arguments.get("offset", 0), arguments.get("limit", 8)
        assert observation["n_matching"] == len(expected)
        page = expected[offset : offset + limit]
        dropped = observation.get("dropped", {}).get("hits", 0)
        assert rids_in(observation["hits"]) == page[: len(page) - dropped]
    elif name == "inspect_experiment":
        eid = int(observation["experiment"][1:])
        experiment = store.experiment(eid)
        arms = [ref.rid for ref in store.refs_of_experiment(eid) if ref.rid not in hidden]
        assert observation["n_arms"] == len(arms) > 0
        assert observation["offset"] == arguments.get("offset", 0)  # no experiment of the mini is long
        assert rids_in(observation["arms"]) == arms[observation["offset"] :]
        if "record" in arguments and "offset" not in arguments:
            assert arguments["record"] in [arm["record"] for arm in observation["arms"]]
        others = {
            f"E{other.eid}": len(
                [ref for ref in store.refs_of_experiment(other.eid) if ref.rid not in hidden]
            )
            for other in store.experiments_of_paper(experiment.pid)
            if other.eid != eid
        }
        others = {name: n for name, n in others.items() if n}
        assert {item["experiment"]: item["n_arms"] for item in observation["sibling_experiments"]} == others
        assert observation["paper"]["n_experiments"] == len(others) + 1
    elif name == "resolve_entity":
        for candidate in observation["candidates"]:
            refs = [
                ref
                for ref in store.refs_by_key(candidate["key_type"], candidate["key"])
                if ref.rid not in hidden
            ]
            assert candidate["n_records"] == len(refs) > 0
            assert candidate["n_papers"] == len({ref.pid for ref in refs})
    elif name == "find_related_experiments":
        expected = related_rids(int(arguments["record"][1:]), arguments["relation"], hidden)
        assert observation["n_matching"] == len(expected)
        assert set(rids_in(observation["hits"])) <= expected
        dropped = observation.get("dropped", {}).get("hits", 0)
        left = max(len(expected) - arguments.get("offset", 0), 0)
        assert len(observation["hits"]) + dropped == min(left, arguments.get("limit", 8))
        following = arguments.get("offset", 0) + len(observation["hits"])
        assert observation["next_offset"] == (following if following < len(expected) else None)


@pytest.mark.parametrize("name", SCENARIOS)
def test_a_hidden_record_never_appears_and_counts_are_taken_after_hiding(name, tmp_path):
    profile, task = scenario(name, tmp_path)
    box = toolbox(profile, task)
    store = mini_store()
    hidden_rids, hidden_eids, hidden_pids = hidden_by(box.view)
    assert hidden_rids, "the scenario hides nothing"
    forbidden = (
        {f"R{rid}" for rid in hidden_rids}
        | {f"E{eid}" for eid in hidden_eids}
        | {f"P{pid}" for pid in hidden_pids}
    )
    # Titles, DOIs and perturbation texts that only hidden rows carry.
    shown_texts = "\n".join(record.pert_text for record in store.records(sorted(set(ALL_RIDS) - hidden_rids)))
    secret = {record.pert_text for record in store.records(sorted(hidden_rids))}
    secret = {text for text in secret if text not in shown_texts}
    secret |= {text for paper in store.papers(sorted(hidden_pids)) for text in (paper.title, paper.doi)}
    secret |= {paper_uuid(pid) for pid in ALL_PIDS}
    answered = 0
    for action, arguments in battery(outcomes=True):
        result = box.call(action, arguments)
        returned = result.log["returned"]
        assert not forbidden & (
            set(returned["records"]) | set(returned["experiments"]) | set(returned["papers"])
        )
        if "error" in result.observation:
            assert code_of(result) in ("unknown_handle", "bad_argument"), (
                action,
                arguments,
                result.observation,
            )
            continue
        answered += 1
        assert not forbidden & handles_in(result.text), (action, arguments)
        assert not [text for text in secret if text in result.text], (action, arguments)
        check_counts(action, arguments, result.observation, hidden_rids)
    assert answered > 300
    assert not {f"R{rid}" for rid in box.revealed} & forbidden
    assert box.counters()["own_paper_records"] == (
        0 if "source" in name else box.counters()["own_paper_records"]
    )


def test_a_key_whose_records_are_all_hidden_is_not_a_candidate(tmp_path):
    profile, task = scenario("blocklist", tmp_path)  # hides every record with microbe K2
    assert (
        toolbox().call("resolve_entity", {"text": "microbe K2"}).observation["candidates"][0]["n_records"]
        == 4
    )
    box = toolbox(profile, task)
    for text in ("microbe K2", "microbe", "k2"):
        assert box.call("resolve_entity", {"text": text}).observation["candidates"] == []
    assert box.view.refs_by_key("perturbagen", "pathogen|microbe k2") == []
    assert box.call("search_evidence", {"query": "microbe K2 infection"}).observation["n_matching"] < 4


def test_names_of_a_key_come_from_visible_records_only():
    # GENEB is written "Geneb" in P2 (R16) and "GENEB" elsewhere.
    names = toolbox().call("resolve_entity", {"text": "geneb"}).observation["candidates"][0]["names"]
    assert set(names) == {"Geneb"} or "Geneb" in names
    hiding_p2 = toolbox(profile_of(rules=("source_paper",)), TaskRef("t", PAPER_SUFFIX[2]))
    candidate = hiding_p2.call("resolve_entity", {"text": "geneb"}).observation["candidates"][0]
    visible = [
        agent.name
        for found in mini_store().perturbagens(sorted(set(ALL_RIDS) - rids_of_papers(2))).values()
        for agent in found
        if agent.perturbagen_key == candidate["key"]
    ]
    assert set(candidate["names"]) <= set(visible) and candidate["n_records"] == len(visible)


# --- 4.2 invariant 2: hidden and unknown look the same ------------------------------------------------


@pytest.mark.parametrize(
    ("action", "arguments"),
    [
        ("inspect_experiment", {"record": "{R}"}),
        ("inspect_experiment", {"experiment": "{E}"}),
        ("compare_interventions", {"records": ["R20", "{R}"]}),
        ("compare_interventions", {"experiment": "{E}"}),
        ("compare_interventions", {"records": ["R20", "{R}"], "with_outcomes": True}),
        ("find_related_experiments", {"record": "{R}", "relation": "same_context"}),
        ("reveal_outcome", {"records": ["{R}"]}),
        ("reveal_outcome", {"records": ["R20", "{R}", "R21"]}),
    ],
)
def test_a_hidden_handle_and_an_unknown_handle_get_the_same_error(action, arguments):
    box = toolbox(profile_of(rules=("source_paper",)), TASK)  # hides R1..R12 and E1..E4
    text = json.dumps(arguments)
    hidden = box.call(action, json.loads(text.replace("{R}", "R3").replace("{E}", "E2")))
    unknown = box.call(action, json.loads(text.replace("{R}", "R7777").replace("{E}", "E7777")))
    assert code_of(hidden) == code_of(unknown) == "unknown_handle"
    assert hidden.text.replace("R3", "#").replace("E2", "#") == unknown.text.replace("R7777", "#").replace(
        "E7777", "#"
    )
    for result in (hidden, unknown):
        assert result.log["charged"] == {"actions": 0, "reveals": 0}
        assert result.log["returned"] == {"records": {}, "experiments": [], "papers": []}
    assert box.counters()["actions"] == 0 and box.revealed == [] and box.hypotheses == []
    # The same calls are answered when nothing is hidden.
    assert code_of(toolbox().call(action, json.loads(text.replace("{R}", "R3").replace("{E}", "E2")))) is None


# Every record with microbe K2, and every record in GAMMA-3 cells.
BLOCKED_KEYS = [18, 22, 49, 50, 16, 17, 40, 41, 42]


@pytest.mark.parametrize(
    ("action", "name", "key", "made_up"),
    [
        ("search_evidence", "perturbagen_key", "pathogen|microbe k2", "pathogen|microbe k9"),
        ("search_evidence", "context_key", "GAMMA3", "GAMMA9"),
        ("search_evidence", "cell_line_key", "GAMMA3", "GAMMA9"),
        ("search_outcomes", "perturbagen_key", "pathogen|microbe k2", "pathogen|microbe k9"),
        ("search_outcomes", "cell_line_key", "GAMMA3", "GAMMA9"),
    ],
)
def test_a_key_filter_no_visible_record_carries_is_refused_hidden_or_not(
    tmp_path, action, name, key, made_up
):
    path = write_blocklist(tmp_path, BLOCKED_KEYS)
    box = toolbox(profile_of(rules=("blocklist",), leakage={"blocklist_path": str(path)}), TASK)
    hidden = box.call(action, {"query": "cells marker", "filters": {name: key}})
    unknown = box.call(action, {"query": "cells marker", "filters": {name: made_up}})
    assert code_of(hidden) == code_of(unknown) == "bad_argument"
    assert hidden.text.replace(key, "#") == unknown.text.replace(made_up, "#")
    message = unknown.observation["error"]["message"]
    assert message.startswith(f'no record carries {name} "{made_up}"; ')
    assert "resolve_entity" in message  # where a key that works comes from
    for result in (hidden, unknown):
        assert result.log["charged"] == {"actions": 0, "reveals": 0}
    assert box.counters()["actions"] == 0 and box.revealed == [] and box.reveals_left == 100_000
    # With nothing hidden the key is one that records carry, and the search is run and charged.
    found = toolbox().call(action, {"query": "cells marker", "filters": {name: key}})
    assert code_of(found) is None and found.observation["hits"] and found.log["charged"]["actions"] == 1


def test_a_key_that_records_carry_but_no_text_matches_is_an_ordinary_empty_result():
    box = toolbox()
    for action in ("search_evidence", "search_outcomes"):
        result = box.call(action, {"query": "zzzz", "filters": {"perturbagen_key": "compound|zx17"}})
        assert code_of(result) is None and result.observation["hits"] == []
        assert result.log["charged"] == {"actions": 1, "reveals": 0}
    # The name where the key is asked for, or the name without its kind, is the slip this catches.
    for filters in ({"context_key": "ALPHA-1"}, {"perturbagen_key": "zx17"}, {"cell_line_key": "beta2"}):
        slip = box.call("search_evidence", {"query": "cells", "filters": filters})
        assert code_of(slip) == "bad_argument" and slip.log["charged"]["actions"] == 0
    assert box.counters()["actions"] == 2
    # A key filter that fails is refused before anything about outcomes is settled.
    spent = toolbox(profile_of(budgets={"max_reveals": 0}))
    refused = spent.call("search_outcomes", {"query": "marker", "filters": {"context_key": "nowhere"}})
    assert code_of(refused) == "bad_argument"
    assert code_of(spent.call("search_outcomes", {"query": "marker"})) == "reveals_exhausted"


def test_a_hypothesis_tells_nothing_about_the_records_it_names():
    # Looked up, the handles of a free call would map the hidden records twenty at a time.
    box = toolbox(profile_of(rules=("source_paper",)), TASK)  # hides R1..R12
    named = [f"R{rid}" for rid in range(5, 25)]
    probe = box.call("record_hypothesis", {"statement": "a guess", "records": named})
    assert probe.observation == {"recorded": 1, "budget": {"actions_left": 100_000, "reveals_left": 100_000}}
    assert box.hypotheses[0]["records"] == named  # as written, the hidden and the visible alike
    assert probe.log["returned"] == {"records": {}, "experiments": [], "papers": []}
    for records in (["R3"], ["R7777"], ["R13"]):
        result = box.call("record_hypothesis", {"statement": "a guess", "records": records})
        assert list(result.observation) == ["recorded", "budget"] and result.log["error"] is None
    assert [entry["records"] for entry in box.hypotheses[1:]] == [["R3"], ["R7777"], ["R13"]]
    # A handle is noted once, in its plain spelling.
    box.call("record_hypothesis", {"statement": "a guess", "records": [" r13 ", "R013", "R14"]})
    assert box.hypotheses[-1]["records"] == ["R13", "R14"] and len(box.hypotheses) == 5


def test_a_hypothesis_is_never_refused_for_the_handles_it_names():
    # "Noted, not checked": an experiment or paper handle (both stand on every card), or anything else
    # a model puts there, is kept and the note is recorded. Refused, the hypothesis would be lost, and
    # under reveal_requires_hypothesis the next outcome with it.
    box = toolbox(profile_of(rules=("source_paper",), actions={"reveal_requires_hypothesis": True}), TASK)
    assert code_of(box.call("reveal_outcome", {"records": ["R13"]})) == "hypothesis_required"
    named = ["R856", "E303", " p66 ", "R99999999", "the control arm", "X1", "R13 and R14", "e 3", " "]
    noted = box.call("record_hypothesis", {"statement": "marker M3 goes down", "records": named})
    assert noted.observation == {"recorded": 1, "budget": {"actions_left": 100_000, "reveals_left": 100_000}}
    assert noted.log["error"] is None and noted.log["charged"] == {"actions": 0, "reveals": 0}
    # R, E and P handles in their plain spelling, the rest as written; a blank one is nothing.
    assert box.hypotheses[0]["records"] == [
        "R856",
        "E303",
        "P66",
        "R99999999",
        "the control arm",
        "X1",
        "R13 and R14",
        "E3",
    ]
    # Nothing is looked up, whatever the form: E1 and P1 are hidden here, E5 and P2 are not.
    for records in (["E1", "P1"], ["E5", "P2"], ["E7777"]):
        result = box.call("record_hypothesis", {"statement": "a guess", "records": records})
        assert list(result.observation) == ["recorded", "budget"]
        assert result.log["returned"] == {"records": {}, "experiments": [], "papers": []}
    assert code_of(box.call("reveal_outcome", {"records": ["R13"]})) is None
    assert (
        "noted, not checked"
        in next(spec for spec in box.specs() if spec.name == "record_hypothesis").parameters["properties"][
            "records"
        ]["description"]
    )


def test_the_view_returns_nothing_for_a_hidden_thing():
    a_view = View(mini_store(), profile_of(rules=("source_paper",)), TASK)
    assert a_view.record(3) is None and a_view.record(7777) is None
    assert a_view.experiment(2) is None and a_view.experiment(7777) is None
    assert a_view.paper(1) is None and a_view.paper(7777) is None
    assert a_view.perturbagens([3, 13]) == {13: mini_store().perturbagens([13])[13]}
    assert a_view.arms(2) == [] and a_view.experiments_of_paper(1) == []
    assert a_view.row_ids([3, 13, 7777]) == {13: mini_store().record(13).row_id}
    assert a_view.record(13).rid == 13


# --- 4.2 invariant 3: outcomes leave only through the two outcome readers ------------------------------


def test_no_action_that_must_not_show_outcomes_ever_shows_one():
    box = toolbox()
    secrets = outcome_strings()
    assert len(secrets) >= MINI_COUNTS["records"]
    calls = battery(outcomes=False)
    assert {action for action, _ in calls} == set(ACTIONS) - set(OUTCOME_ACTIONS)
    answered = 0
    for action, arguments in calls:
        result = box.call(action, arguments)
        answered += "error" not in result.observation
        leaked = [text for text in secrets if text in result.text]
        assert not leaked, (action, arguments, leaked)
        assert not [word for word in OUTCOME_ONLY_WORDS if word in result.text.lower()], (action, arguments)
        assert not keys_in(result.observation) & {
            "delta",
            "end_state_description",
            "outcome_snippet",
            "snippet_of",
            "revealed",  # on a card it is there only when true
        } - ({"revealed"} if action == "inspect_experiment" else set())
        assert "leads_to_experiment" not in result.text and '"revealed":true' not in result.text
        if action == "compare_interventions" and "error" not in result.observation:
            assert all(row["outcome"] is None for row in result.observation["rows"])
        if action == "inspect_experiment" and "error" not in result.observation:
            assert result.observation["revealed"] == []
    assert answered > 400
    assert box.revealed == [] and box.counters()["reveals"] == 0


def test_only_the_two_outcome_methods_of_the_store_touch_the_outcome_tables(atlas_mini_store):
    traced = Traced(atlas_mini_store)
    profile = profile_of()
    box = Toolbox(View(traced, profile, TASK), profile)
    # Making the View reads which experiments the own paper's records end in, for the audit, through
    # the store's link reader. Nothing an action calls reads a link or an outcome text again.
    assert traced.outcome_reads() == {("end_links", "outcome")}
    traced.forget()
    for action, arguments in battery(outcomes=False):
        traced.called.clear()
        box.call(action, arguments)
        assert not (OUTCOME_TEXT_READERS | END_LINK_READERS) & set(traced.called), (action, arguments)
    assert traced.reads and traced.outcome_reads() == set()

    expected = {
        ("search_outcomes", "search_outcome_text"): {"query": "marker M3 down"},
        ("reveal_outcome", "outcomes"): {"records": ["R30", "R31"]},
        ("compare_interventions", "outcomes"): {"records": ["R40", "R41"], "with_outcomes": True},
    }
    for (action, method), arguments in expected.items():
        traced.called.clear()
        assert code_of(box.call(action, arguments)) is None
        assert method in traced.called, action
    # How many outcomes hold a word is read to choose the word a search is about, and only then: one
    # search per word of the query that can be the term, beside the two of the search itself. The
    # store's own count of the whole index is not asked for, also by a View that hides nothing.
    traced.called.clear()
    assert code_of(box.call("search_outcomes", {"query": "viability quorvex", "limit": 5})) is None
    assert traced.called.count("search_outcome_text") == 4 and "outcome_word_counts" not in traced.called
    assert {method for method, _ in traced.outcome_reads()} == VIEW_OUTCOME_READERS
    assert {table for _, table in traced.outcome_reads()} >= {"outcome", "fts_outcome"}
    # When the records that hold every word fill the list, no word is counted: there is nothing to choose.
    traced.called.clear()
    assert len(box.view.search_outcomes("viability", limit=3)) == 3
    assert traced.called.count("search_outcome_text") == 1 and "outcome_word_counts" not in traced.called
    # A revealed outcome is shown again from the trial's memory, not read again.
    for action, arguments in [
        ("reveal_outcome", {"records": ["R30"]}),
        ("inspect_experiment", {"record": "R30"}),
        ("compare_interventions", {"records": ["R40", "R41"], "with_outcomes": True}),
    ]:
        traced.called.clear()
        result = box.call(action, arguments)
        assert "marker" in result.text and result.log["charged"]["reveals"] == 0
        assert "search_outcome_text" not in traced.called


def test_the_source_reads_outcomes_in_three_view_methods_only():
    tree = ast.parse(inspect.getsource(view))
    readers: dict[str, set[str]] = {}
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef):
            for node in ast.walk(function):
                if isinstance(node, ast.Attribute) and node.attr in OUTCOME_TEXT_READERS | END_LINK_READERS:
                    owner = node.value
                    if isinstance(owner, ast.Attribute) and owner.attr == "_store":
                        readers.setdefault(function.name, set()).add(node.attr)
    assert readers == {
        "outcomes": {"outcomes"},
        "search_outcomes": {"search_outcome_text"},
        # The visible records whose outcome holds a term: a search, and for a phrase the text of what
        # it finds, read to see that the words stand next to each other. It gives back records only.
        "_holders": {"search_outcome_text", "outcomes"},
        # Which experiments are end states: read once, when the View is made, for the hidden set (the
        # blocklist's one step, `end_state_experiments: hide`) and for the own-paper audit.
        "_end_state_experiments": {"end_links", "end_state_eids"},
        "__init__": {"end_links"},
    }

    # ... which is called by the search, whose hits count as revealed, and to count how many visible
    # outcomes hold a term (`_outcomes_holding`), which nothing but `outcome_term` asks: a piece of the
    # query comes back, nothing of a record. Both come after the check that outcomes may be read.
    def callers(method: str) -> set[str]:
        return {
            function.name
            for function in ast.walk(tree)
            if isinstance(function, ast.FunctionDef)
            for node in ast.walk(function)
            if isinstance(node, ast.Attribute) and node.attr == method
        }

    # (`_written_together` is the same count for a pair of words, stopped early when it cannot matter.)
    assert callers("_holders") == {"search_outcomes", "_outcomes_holding", "_written_together"}
    assert callers("_outcomes_holding") == callers("_written_together") == {"outcome_term"}
    term_source = inspect.getsource(View.outcome_term)
    assert term_source.index("self._need_outcomes()") < term_source.index("self._outcomes_holding(")
    assert term_source.index("self._need_outcomes()") < term_source.index("self._written_together(")
    search_source = inspect.getsource(View.search_outcomes)
    assert search_source.index("self._need_outcomes()") < search_source.index("self._holders(")
    # The count of the whole index is the store's to offer; the View does not read it.
    assert "outcome_word_counts(" not in inspect.getsource(view).replace("`outcome_word_counts`", "")
    # The actions hold a View and never the store.
    source = inspect.getsource(tools)
    assert "_store" not in source and "AtlasStore" not in source and "sqlite" not in source


@pytest.mark.parametrize("name", [None, *SCENARIOS])
def test_with_outcomes_hidden_nothing_of_an_outcome_is_shown(name, tmp_path, atlas_mini_store):
    if name is None:
        profile, task = profile_of(leakage={"outcomes": "hidden"}), TASK
    else:
        profile, task = scenario(name, tmp_path, outcomes="hidden")
    traced = Traced(atlas_mini_store)
    a_view = View(traced, profile, task)
    with pytest.raises(OutcomesHidden):
        a_view.outcomes([20])
    with pytest.raises(OutcomesHidden):
        a_view.search_outcomes("marker")
    with pytest.raises(OutcomesHidden):
        a_view.outcome_term("viability quorvex")
    # Making the View read end-state links at most; no outcome text, then or later.
    assert {method for method, _ in traced.outcome_reads()} <= END_LINK_READERS
    traced.forget()
    box = Toolbox(a_view, profile)
    # What is setup of nothing visible is a secret: under `end_states` that is the end state and its
    # description of every chain record, which are the name and description of a hidden experiment.
    secrets = outcome_strings(frozenset(hidden_by(a_view)[1]))
    if name == "end_states":
        assert set(chain_end_texts()) <= set(secrets) and len(set(chain_end_texts())) == 6
    if name == "blocklist_chain":
        assert set(chain_end_texts(BLOCKED_CHAIN)) <= set(secrets)
    refused = 0
    for action, arguments in battery(outcomes=True):
        result = box.call(action, arguments)
        wants_outcome = action in OUTCOME_ACTIONS or arguments.get("with_outcomes")
        if wants_outcome:
            assert code_of(result) == "outcomes_hidden", (action, arguments)
            assert result.log["charged"] == {"actions": 0, "reveals": 0}
            refused += 1
        assert not [text for text in secrets if text in result.text], (action, arguments)
        assert "leads_to_experiment" not in result.text
    assert refused > 40 and box.revealed == []
    assert not (OUTCOME_TEXT_READERS | END_LINK_READERS) & set(traced.called)
    assert traced.outcome_reads() == set()
    assert "Outcomes are not available in this run" in box.guide()


def test_a_chain_link_is_shown_only_with_the_outcome_and_only_to_a_visible_experiment(tmp_path):
    box = toolbox()
    shown = box.call("reveal_outcome", {"records": [f"R{rid}" for rid in CHAINS] + ["R1"]}).observation[
        "outcomes"
    ]
    assert {item["record"]: item.get("leads_to_experiment") for item in shown} == {
        **{f"R{rid}": f"E{eid}" for rid, eid in CHAINS.items()},
        "R1": None,
    }
    assert "leads_to_experiment" not in shown[-1]
    # E2 (R5, R6, R7) is blocked: R2 still shows its outcome, but not where it leads.
    profile, task = scenario("blocklist", tmp_path)
    assert View(mini_store(), profile, task).outcomes([2])[2].end_eid is None
    assert mini_store().outcomes([2])[2].end_eid == 2
    item = toolbox(profile, task).call("reveal_outcome", {"records": ["R2"]}).observation["outcomes"][0]
    assert item["delta"] and "leads_to_experiment" not in item
    # The same when the experiment is hidden for being an end state.
    hiding = View(mini_store(), profile_of(leakage={"end_state_experiments": "hide"}), TASK)
    assert [outcome.end_eid for outcome in hiding.outcomes(list(CHAINS)).values()] == [None, None, None]


def test_the_view_leaves_out_outcomes_of_hidden_records():
    a_view = View(mini_store(), profile_of(rules=("source_paper",)), TASK)
    assert set(a_view.outcomes([1, 2, 13, 7777])) == {13}
    assert all(hit.pid != 1 for hit in a_view.search_outcomes("marker M3 down quorvex", limit=5))
    assert [hit.rid for hit in View(mini_store(), profile_of(), TASK).search_outcomes("quorvex")] == [
        OUTCOME_ONLY_WORDS["quorvex"]
    ]
    assert a_view.search_outcomes("quorvex") == []
    # Hidden matches do not use up the places of visible ones: not among the records that hold every
    # word (the first query) and not among those that hold the word it is about (the second: no
    # outcome says "expression", eight say "viability").
    for query, term in (("marker M3 down", None), ("viability marker M3 expression", "viability")):
        ranked = outcome_hits(query, term, limit=60)
        assert set(ranked[:5]) & rids_of_papers(1), query
        assert (
            [hit.rid for hit in a_view.search_outcomes(query, limit=5)]
            == [rid for rid in ranked if rid not in rids_of_papers(1)][:5]
            == outcome_hits(query, term, hidden=rids_of_papers(1), limit=5)
        )


def test_what_an_outcome_search_is_about_is_chosen_from_visible_outcomes_only(atlas_mini_store):
    # "tolerance" is in three outcomes, all of P1; "plimsoll" in one, of P3. Counted over the whole
    # index the query below is about "plimsoll", the rarer word, and R25 comes back; were "tolerance"
    # in no outcome at all it would be about that, and nothing would. So with P1 hidden the answer
    # would tell that hidden outcomes hold the word. Counted over visible outcomes it tells nothing.
    store = mini_store()
    assert store.outcome_word_counts(["tolerance", "plimsoll", "zzzz"]) == {
        "tolerance": 3,
        "plimsoll": 1,
        "zzzz": 0,
    }
    assert {hit.pid for hit in store.search_outcome_text("tolerance")} == {1}
    plain = View(store, profile_of(), TASK)
    assert [hit.rid for hit in plain.search_outcomes("tolerance plimsoll")] == [25]
    assert plain.outcome_term("tolerance plimsoll").joined == "plimsoll"
    traced = Traced(atlas_mini_store)
    hiding = View(traced, profile_of(rules=("source_paper",)), TASK)
    traced.forget()
    assert hiding.outcome_term("tolerance plimsoll").joined == "tolerance"
    assert hiding.search_outcomes("tolerance plimsoll") == hiding.search_outcomes("zzzz plimsoll") == []
    assert hiding.outcome_term("zzzz plimsoll").joined == "zzzz"
    assert hiding.search_outcomes("plimsoll tolerance") == hiding.search_outcomes("plimsoll zzzz") == []
    assert [hit.rid for hit in hiding.search_outcomes("plimsoll")] == [25]
    assert "outcome_word_counts" not in traced.called  # the count of the whole index is not asked for
    # What is counted is what can be seen: for every word, the visible records a search of it finds.
    hidden = rids_of_papers(1)
    words = ["viability", "marker", "tolerance", "quorvex", "k2primed", "firing", "zx17", "geneanull"]
    assert hiding._outcomes_holding(words) == {
        word: len({hit.rid for hit in store.search_outcome_text(word, mode="all")} - hidden) for word in words
    }
    # ... counted the same way by a View that hides nothing: by searching, not from the store's count.
    plain_traced = Traced(atlas_mini_store)
    counting = View(plain_traced, profile_of(), TASK)
    plain_traced.forget()
    assert counting._outcomes_holding(words) == {
        word: len(store.search_outcome_text(word, mode="all")) for word in words
    }
    assert plain_traced.called == ["search_outcome_text"] * len(words)
    assert counting.outcome_term("viability quorvex").joined == "quorvex"
    assert "outcome_word_counts" not in plain_traced.called
    # Each word is counted once per View.
    plain_traced.called.clear()
    assert counting._outcomes_holding(words) == plain._outcomes_holding(words) and not plain_traced.called
    # So a View that hides a paper the query has nothing to do with reads the query as one that hides
    # nothing does: same term, same hits.
    hiding_p8 = View(store, profile_of(rules=("source_paper",)), TaskRef("task-8", PAPER_SUFFIX[8]))
    for query in ("tolerance plimsoll", "K2-primed plimsoll", "quorvex expansion", "ZX-17 tolerance"):
        assert plain.outcome_term(query) == hiding_p8.outcome_term(query), query
        assert plain.search_outcomes(query, limit=5) == hiding_p8.search_outcomes(query, limit=5), query
    # ... and a name is a name up to one visible outcome in twenty: 48 records are visible here.
    assert hiding._outcomes_holding(["k2primed"]) == {"k2primed": 2}
    assert hiding.outcome_term("K2-primed plimsoll").joined == "k2primed"
    # "ZX-17" is in four outcomes, one of them of P4. With P4 hidden, 53 records are visible and three
    # of them hold the name: more than one in twenty of what is visible (of all sixty it would not be).
    hiding_p4 = View(store, profile_of(rules=("source_paper",)), TaskRef("task-4", PAPER_SUFFIX[4]))
    assert hiding_p4._outcomes_holding(["zx17"]) == {"zx17": 3} and 3 > 0.05 * 53
    assert hiding_p4.outcome_term("ZX-17 plimsoll").joined == "plimsoll"


# --- 4.2 invariant 4: hide_paper_identity -------------------------------------------------------------


@pytest.mark.parametrize("name", [None, "blocklist"])
def test_with_hide_paper_identity_no_result_holds_a_title_or_a_doi(name, tmp_path):
    if name is None:
        profile, task = profile_of(leakage={"hide_paper_identity": True}), TASK
    else:
        profile, task = scenario(name, tmp_path, hide_paper_identity=True)
    box = toolbox(profile, task)
    papers = mini_store().papers()
    identity = [
        text for paper in papers for text in (paper.title, paper.doi, paper.doi_suffix, paper.paper_uuid)
    ]
    cards = 0
    for action, arguments in battery(outcomes=True):
        result = box.call(action, arguments)
        assert not keys_in(result.observation) & {"title", "doi"}, (action, arguments)
        assert not [text for text in identity if text in result.text], (action, arguments)
        if action == "inspect_experiment" and "error" not in result.observation:
            assert list(result.observation["paper"]) == ["paper", "year", "n_experiments"]
            cards += 1
    assert cards >= 20
    shown = toolbox().call("inspect_experiment", {"experiment": "E13"}).observation["paper"]
    assert shown == {
        "paper": "P5",
        "title": papers[4].title,
        "doi": papers[4].doi,
        "year": None,
        "n_experiments": 2,
    }
    assert toolbox().call("inspect_experiment", {"experiment": "E1"}).observation["paper"]["year"] == 2025


# --- 4.2 invariant 5: the audit -----------------------------------------------------------------------


def test_the_audit_counts_the_question_s_own_paper_with_no_rule_on(caplog):
    box = toolbox()  # the question was written from P1 and nothing is hidden
    with caplog.at_level(logging.INFO, logger="p2c_task_re.atlas.tools"):
        search = box.call("search_evidence", {"query": "ZX-17 at 1 uM for 24 h", "limit": 12})
    own = [rid for rid in rids_in(search.observation["hits"]) if rid <= 12]
    assert own and len(own) < len(search.observation["hits"])
    assert search.log["own_paper_records"] == len(own) and search.log["own_paper_outcomes"] == 0
    assert search.log["own_paper_handles"] == [f"R{rid}" for rid in own]
    own_states = list(dict.fromkeys(f"E{mini_store().record(rid).eid}" for rid in own))
    assert search.log["own_paper_experiment_handles"] == own_states
    assert (search.log["own_paper_experiments"], search.log["own_paper_end_states"]) == (len(own_states), 0)
    assert "own paper" in caplog.text and "task-1" in caplog.text
    reveal = box.call("reveal_outcome", {"records": ["R1", "R13", "R2"]})
    assert (reveal.log["own_paper_records"], reveal.log["own_paper_outcomes"]) == (2, 2)
    # R2's outcome names the experiment it leads to: an own-paper experiment named, but not read.
    assert (reveal.log["own_paper_experiments"], reveal.log["own_paper_end_states"]) == (1, 0)
    assert reveal.log["own_paper_end_states_named"] == 1
    # ... as a card of an arm of that experiment names it (E2, with its state name).
    assert search.log["own_paper_end_states_named"] == int("E2" in own_states)
    again = box.call("reveal_outcome", {"records": ["R1", "R13"]})
    assert (again.log["own_paper_records"], again.log["own_paper_outcomes"]) == (1, 0)
    elsewhere = box.call("inspect_experiment", {"experiment": "E5"})
    assert (elsewhere.log["own_paper_records"], elsewhere.log["own_paper_outcomes"]) == (0, 0)
    assert (elsewhere.log["own_paper_experiments"], elsewhere.log["own_paper_end_states"]) == (0, 0)
    assert "own_paper_handles" not in elsewhere.log and "own_paper_experiment_handles" not in elsewhere.log
    found = box.call("search_outcomes", {"query": "quorvex", "limit": 1})
    assert (found.log["own_paper_records"], found.log["own_paper_outcomes"]) == (1, 0)  # R2: already revealed
    fresh = box.call("search_outcomes", {"query": "tolerance lost", "limit": 1})
    assert (fresh.log["own_paper_records"], fresh.log["own_paper_outcomes"]) == (1, 1)
    counters = box.counters()
    assert counters["own_paper_records"] == len(set(own) | {1, 2, 5}) and counters["own_paper_outcomes"] == 3
    assert counters["own_paper_experiments"] == len(set(own_states) | {"E1", "E2"})
    assert counters["own_paper_end_states"] == 0
    # None of it is shown to the model.
    for result in (search, reveal, fresh):
        assert "own_paper" not in result.text and list(result.observation)[-1] == "budget"


def test_the_audit_counts_own_paper_states_read_without_a_record_or_a_reveal():
    box = toolbox()  # the question was written from P1 (E1..E4); nothing is hidden
    store = mini_store()
    # Past its last arm an experiment is shown with no record on the page: its state in full, its
    # paper's title and its sibling states. The record count alone would say the paper was not touched.
    past = box.call("inspect_experiment", {"experiment": "E1", "offset": 9})
    assert past.observation["arms"] == [] and past.observation["state"]["state_text"]
    assert past.observation["paper"]["title"] == store.paper(1).title
    assert (past.log["own_paper_records"], past.log["own_paper_experiments"]) == (0, 4)
    assert past.log["own_paper_experiment_handles"] == ["E1", "E2", "E3", "E4"]
    assert "own_paper_handles" not in past.log
    # E1 lists E2 among its siblings, by name. Its description was not shown, and E1 is no end state:
    # E2 is counted as named, not as read.
    assert (past.log["own_paper_end_states"], past.log["own_paper_end_states_named"]) == (0, 1)
    # E2 is where R2 ends: reading E2 is reading R2's end state and its description, with no reveal.
    end = box.call("inspect_experiment", {"experiment": "E2"})
    assert end.observation["state"]["state_text"] == store.outcomes([2])[2].end_text
    assert end.log["charged"] == {"actions": 1, "reveals": 0}
    assert (end.log["own_paper_end_states"], end.log["own_paper_outcomes"]) == (1, 0)
    assert end.log["own_paper_end_states_named"] == 1  # what is read in full is named as well
    by_record = box.call("inspect_experiment", {"record": "R6"})
    assert by_record.log["own_paper_end_states"] == 1
    # E16 is an end state too, of a record of another paper.
    other = box.call("inspect_experiment", {"experiment": "E16"})
    assert (other.log["own_paper_experiments"], other.log["own_paper_end_states"]) == (0, 0)
    counters = box.counters()
    assert (counters["own_paper_experiments"], counters["own_paper_end_states"]) == (4, 1)  # distinct
    assert (counters["own_paper_records"], counters["own_paper_outcomes"]) == (3, 0)
    assert counters["own_paper_end_states_named"] == 1
    for result in (past, end, other):
        assert "own_paper" not in result.text and "end_state" not in result.text
    # For a question written from P6 it is E16 that counts.
    of_p6 = toolbox(task=TaskRef("task-6", PAPER_SUFFIX[6]))
    assert of_p6.call("inspect_experiment", {"record": "R46"}).log["own_paper_end_states"] == 1
    assert of_p6.call("inspect_experiment", {"experiment": "E2"}).log["own_paper_end_states"] == 0
    assert of_p6.counters()["own_paper_end_states"] == of_p6.counters()["own_paper_end_states_named"] == 1


def test_the_audit_counts_an_own_paper_end_state_wherever_a_result_names_it():
    # R2 (of P1, the question's paper) ends in the state that E2 starts from: E2's name is R2's end
    # state word for word. That name is on the card of every arm of E2 and in the sibling list of
    # every other experiment of P1, where `own_paper_end_states` (states read in full) counts nothing.
    store = mini_store()
    assert store.outcomes([2])[2].ending_cell_state == store.experiment(2).state_name
    box = toolbox()
    search = box.call("search_evidence", {"query": "GENEA knockout by guide pair", "limit": 3})
    cards = [hit for hit in search.observation["hits"] if hit["experiment"] == "E2"]
    assert cards and cards[0]["state_name"] == store.outcomes([2])[2].ending_cell_state
    assert (search.log["own_paper_end_states"], search.log["own_paper_end_states_named"]) == (0, 1)
    related = box.call("find_related_experiments", {"record": "R28", "relation": "same_perturbagen"})
    assert "E2" in {hit["experiment"] for hit in related.observation["hits"]}
    assert (related.log["own_paper_end_states"], related.log["own_paper_end_states_named"]) == (0, 1)
    siblings = box.call("inspect_experiment", {"experiment": "E3"})
    assert "E2" in {sibling["experiment"] for sibling in siblings.observation["sibling_experiments"]}
    assert (siblings.log["own_paper_end_states"], siblings.log["own_paper_end_states_named"]) == (0, 1)
    compared = box.call("compare_interventions", {"records": ["R5", "R6"]})
    assert (compared.log["own_paper_end_states"], compared.log["own_paper_end_states_named"]) == (0, 1)
    # Distinct experiments over the trial, and none of it in what the model is sent.
    counters = box.counters()
    assert (counters["own_paper_end_states"], counters["own_paper_end_states_named"]) == (0, 1)
    for result in (search, related, siblings, compared):
        assert "own_paper" not in result.text and "named" not in result.text
        assert list(result.observation)[-1] == "budget"
    # A result that names no end state of the own paper counts none: E16 is where a record of P6 ends.
    elsewhere = box.call("inspect_experiment", {"experiment": "E16"})
    assert (elsewhere.log["own_paper_end_states"], elsewhere.log["own_paper_end_states_named"]) == (0, 0)
    assert box.call("search_evidence", {"query": "heat pulse"}).log["own_paper_end_states_named"] == 0
    # With the own paper hidden its experiments are in no result, so nothing is named.
    hiding = toolbox(profile_of(rules=("source_paper",)), TASK)
    for action, arguments in battery(outcomes=False)[::9]:
        assert hiding.call(action, arguments).log["own_paper_end_states_named"] == 0
    assert hiding.counters()["own_paper_end_states_named"] == 0


def test_the_audit_is_zero_when_the_own_paper_is_hidden_or_unknown():
    for profile, task in [
        (profile_of(rules=("source_paper",)), TASK),
        (profile_of(), TaskRef("task-1", None)),
        (profile_of(), TaskRef("task-1", "2031.01.01.999999")),
    ]:
        box = toolbox(profile, task)
        for action, arguments in battery(outcomes=True)[::7]:
            log = box.call(action, arguments).log
            assert (log["own_paper_records"], log["own_paper_outcomes"]) == (0, 0)
            assert (log["own_paper_experiments"], log["own_paper_end_states"]) == (0, 0)
            assert log["own_paper_end_states_named"] == 0
            assert "own_paper_handles" not in log and "own_paper_experiment_handles" not in log
        counters = box.counters()
        assert counters["own_paper_records"] == counters["own_paper_outcomes"] == 0
        assert counters["own_paper_experiments"] == counters["own_paper_end_states"] == 0
        assert counters["own_paper_end_states_named"] == 0
    assert any("no paper_id" in note for note in View(mini_store(), profile_of(), TaskRef("t")).notes)


def test_with_audit_off_the_counters_stay_and_nothing_is_logged(caplog):
    box = toolbox(profile_of(leakage={"audit": False}))
    with caplog.at_level(logging.INFO, logger="p2c_task_re.atlas.tools"):
        log = box.call("inspect_experiment", {"experiment": "E1"}).log
    assert log["own_paper_records"] == 4 and "own_paper_handles" not in log and caplog.text == ""
    assert log["own_paper_experiments"] == 4 and "own_paper_experiment_handles" not in log
    assert box.view.audit([1, 13, 1], [13, 2]) == {
        "own_paper_records": 1,
        "own_paper_outcomes": 1,
        "own_paper_experiments": 0,
        "own_paper_end_states": 0,
        "own_paper_end_states_named": 0,
        "own_paper_rids": [1],
        "own_paper_outcome_rids": [2],
        "own_paper_eids": [],
        "own_paper_end_state_eids": [],
        "own_paper_end_state_named_eids": [],
    }
    # Experiments named; of those, the ones a record of the own paper ends in (E2); and of the ones
    # shown in full, the same.
    assert box.view.audit([], returned_eids=[2, 5, 2, 1, 7777], state_eids=[2, 16, 1]) == {
        "own_paper_records": 0,
        "own_paper_outcomes": 0,
        "own_paper_experiments": 2,
        "own_paper_end_states": 1,
        "own_paper_end_states_named": 1,
        "own_paper_rids": [],
        "own_paper_outcome_rids": [],
        "own_paper_eids": [2, 1],
        "own_paper_end_state_eids": [2],
        "own_paper_end_state_named_eids": [2],
    }
    assert box.view.audit([], returned_eids=[2, 16, 1])["own_paper_end_state_named_eids"] == [2]
    assert box.view.audit([], returned_eids=[1, 3, 4, 16], state_eids=[1])["own_paper_end_states_named"] == 0


# --- 4.3 the Toolbox: specs, guide, observations, budgets, errors -------------------------------------


def test_specs_are_tool_definitions_for_the_enabled_actions_only():
    box = toolbox()
    specs = box.specs()
    assert all(isinstance(spec, ToolSpec) for spec in specs)
    assert [spec.name for spec in specs] == list(ACTIONS) == list(box.enabled)
    for spec in specs:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", spec.name) and len(spec.description) > 80
        assert spec.parameters["type"] == "object"
        assert set(spec.parameters.get("required", ["?"])) <= set(spec.parameters["properties"]) | {"?"}
        text = json.dumps(spec.parameters)
        assert "additionalProperties" not in text and '"default"' not in text and '"required": []' not in text
        for name, schema in spec.parameters["properties"].items():
            assert schema["type"] in ("string", "integer", "boolean", "array", "object"), name
            assert schema.get("description"), (spec.name, name)
    by_name = {spec.name: spec.parameters for spec in specs}
    assert {name: parameters.get("required") for name, parameters in by_name.items()} == {
        "resolve_entity": ["text"],
        "search_evidence": ["query"],
        "search_outcomes": ["query"],
        "inspect_experiment": None,
        "compare_interventions": None,
        "find_related_experiments": ["record", "relation"],
        "reveal_outcome": ["records"],
        "record_hypothesis": ["statement"],
    }
    filters = by_name["search_evidence"]["properties"]["filters"]["properties"]
    assert filters["species_group"]["enum"] == ["human", "mouse", "other"]
    assert set(filters["setting"]["enum"]) == {"in_vitro", "in_vivo", "ex_vivo", "organoid", "observational"}
    assert filters["lineage"]["enum"] == mini_store().distinct_values("lineage")
    assert set(filters) == {field.name for field in dataclasses.fields(Filters)}
    # The largest sizes offered are sizes a result can hold (see the test of what fits further down).
    for action in ("search_evidence", "find_related_experiments"):
        assert by_name[action]["properties"]["limit"] | {"description": ""} == {
            "type": "integer",
            "minimum": 1,
            "maximum": 12,
            "description": "",
        }
        assert "Default 8" in by_name[action]["properties"]["limit"]["description"]
        assert by_name[action]["properties"]["offset"]["minimum"] == 0
    assert tools.MAX_HITS == tools.ARMS_PAGE == 12
    for action in ("search_evidence", "find_related_experiments", "inspect_experiment"):
        assert "at most 12 per" in tools.DESCRIPTIONS[action], action
    assert not [text for text in tools.DESCRIPTIONS.values() if "15" in text or "20 per page" in text]
    assert by_name["search_outcomes"]["properties"]["limit"]["maximum"] == 5
    assert "Default 3" in by_name["search_outcomes"]["properties"]["limit"]["description"]
    assert by_name["reveal_outcome"]["properties"]["records"]["maxItems"] == 5
    # The kinds a name can be are the kinds of the index, not three of them.
    assert by_name["resolve_entity"]["properties"]["kind"]["enum"] == list(ENTITY_KINDS)
    stored = {agent.kind for found in mini_store().perturbagens(ALL_RIDS).values() for agent in found}
    assert stored | {"cell_line", "any"} <= set(ENTITY_KINDS)
    assert "automatic label" in filters["lineage"]["description"]
    assert "cell_line_key" in filters["lineage"]["description"]
    assert by_name["compare_interventions"]["properties"]["records"] | {"description": ""} == {
        "type": "array",
        "items": {"type": "string", "minLength": 1, "maxLength": 20},
        "minItems": 2,
        "maxItems": 8,
        "description": "",
    }
    some = toolbox(profile_of(actions={"enabled": ["reveal_outcome", "resolve_entity"]}))
    assert [spec.name for spec in some.specs()] == ["resolve_entity", "reveal_outcome"]


def test_the_guide_says_what_the_atlas_is_what_things_cost_and_how_to_finish():
    box = toolbox(
        profile_of(budgets={"max_actions": 17, "max_reveals": 9, "max_turns": 21, "max_result_chars": 4321})
    )
    guide = box.guide()
    for words in (
        "preprints",
        "starting cell state",
        "outcome",
        "17 actions and 9 reveals",
        "at most 21 replies",
        "4321 characters",
        "budget_exhausted",
        "costs 1 reveal",
        "R<number>",
        "Answer format",
        "no tool call",
    ):
        assert words in guide, words
    assert all(f"- {name}:" in guide for name in ACTIONS)
    assert "hypothesis_required" not in guide
    partial = toolbox(profile_of(actions={"enabled": ["search_evidence", "inspect_experiment"]})).guide()
    assert "- reveal_outcome:" not in partial and "Outcomes are not available in this run" in partial
    required = toolbox(profile_of(actions={"reveal_requires_hypothesis": True})).guide()
    assert "record_hypothesis once" in required and "hypothesis_required" in required


def test_the_final_answer_is_asked_for_as_one_json_object_and_nothing_else():
    # The answer is saved as written and a parser that takes one bare object grades it, so every place
    # that asks for it says so in the same words.
    assert FINAL_ANSWER == (
        "reply with exactly the one JSON object the instruction's Answer format asks for, and nothing "
        "before or after it"
    )
    box = toolbox(profile_of(budgets={"max_actions": 0}))
    guide = box.guide()
    ending = guide[guide.index("\nFinal answer\n") :]
    assert f"When you are ready, {FINAL_ANSWER}. Send it with no tool call" in ending
    assert "plain text" not in guide
    spent = box.call("search_evidence", {"query": "ZX-17"})
    assert code_of(spent) == "budget_exhausted"
    assert spent.observation["error"]["message"] == f"no actions left; {FINAL_ANSWER}"
    assert "plain text" not in inspect.getsource(tools)


def test_the_guide_says_what_else_ends_a_run_and_what_a_reply_costs():
    guide = toolbox().guide()
    budget = guide[guide.index("\nBudget\n") : guide.index("\nActions\n")]
    assert (
        "- Every reply re-sends the whole conversation: put calls that do not depend on each other in one "
        "reply."
    ) in budget
    assert (
        "- The run also has time and size limits. When one is reached you are asked for your final" in budget
    )
    # No number for them: they differ by model, and the system message must not.
    assert not re.search(r"token|dollar|usd|\$|second|minute", budget, re.IGNORECASE)
    assert "also a search or a lookup that finds nothing" in budget
    # A paper handle is a label, and the guide says how a paper is seen.
    assert "P<number> on a card names the paper: it is a label that no action takes" in guide
    assert "inspect one of its experiments and read sibling_experiments" in guide
    # How keys are named, which is what a name has to be turned into.
    for words in ("gene|lof|SYMBOL", "official gene symbols", "kind biologic", "kind gene"):
        assert words in guide, words
    # Which outcome actions show a part only, and that the note is to ride with another call.
    assert (
        "search_outcomes and compare_interventions show the start of an outcome; reveal_outcome shows it "
        "in full"
    ) in guide
    assert "- record_hypothesis: " in guide and "Send it in the same reply as another call" in guide
    # Only the actions there are, are named.
    two = toolbox(profile_of(actions={"enabled": ["compare_interventions", "reveal_outcome"]})).guide()
    assert "- compare_interventions shows the start of an outcome; reveal_outcome shows it in full" in two
    assert "search_outcomes" not in two
    one = toolbox(profile_of(actions={"enabled": ["search_evidence", "search_outcomes"]})).guide()
    assert "the start of an outcome" not in one and "is shown only by: search_outcomes." in one
    for action in ("search_outcomes", "compare_interventions"):
        assert "reveal_outcome shows the whole outcome at no further reveal" in tools.DESCRIPTIONS[action]
    assert "A search with no hit still costs the action" in tools.DESCRIPTIONS["search_outcomes"]
    # What search_evidence searches, said truly: a state that another record ends in is setup too.
    evidence = tools.DESCRIPTIONS["search_evidence"]
    assert "(never a record's own outcome)" in evidence and "never outcomes" not in evidence
    assert "match by stem" in evidence and "ends in s" in evidence and "n_all_words" in evidence
    assert "context_key" in tools.DESCRIPTIONS["resolve_entity"]  # a cell-line key is a context key


def test_with_no_action_enabled_there_is_no_tool_and_no_guide(atlas_mini_store, monkeypatch):
    monkeypatch.setattr(view, "_VOCABULARIES", {})
    profile = load_profile(PROFILES / "control_no_actions.yaml").model_copy(update={"index": mini_index()})
    traced = Traced(atlas_mini_store)
    box = Toolbox(View(traced, profile, TASK), profile)
    assert box.specs() == [] and box.enabled == () and box.offered == ()
    # No sentence of its own: the control's request is then the single-shot request, system and all.
    assert box.guide() == ""
    assert "distinct_values" not in traced.called
    # With actions, the value lists of the filters are read once per index, not once per trial.
    for _ in range(3):
        assert len(Toolbox(View(traced, profile_of(), TASK), profile_of()).specs()) == 8
    assert traced.called.count("distinct_values") == 4
    result = box.call("search_evidence", {"query": "ZX-17"})
    assert code_of(result) == "action_disabled" and "there are: none" in result.text
    assert box.counters()["actions"] == 0 and result.log["returned"]["records"] == {}


def test_with_outcomes_hidden_the_outcome_actions_are_not_offered():
    hidden = toolbox(profile_of(leakage={"outcomes": "hidden"}))
    shown = toolbox()
    assert shown.offered == shown.enabled == ACTIONS
    assert hidden.enabled == ACTIONS  # the profile is as written
    offered = [name for name in ACTIONS if name not in OUTCOME_ACTIONS]
    assert list(hidden.offered) == [spec.name for spec in hidden.specs()] == offered
    by_name = {spec.name: spec for spec in hidden.specs()}
    compare = by_name["compare_interventions"]
    assert set(compare.parameters["properties"]) == {"records", "experiment"}
    assert "with_outcomes" not in compare.description and "outcome" not in compare.description
    full = {spec.name: spec for spec in shown.specs()}["compare_interventions"]
    assert "with_outcomes" in full.parameters["properties"] and "with_outcomes" in full.description
    for name in offered:
        if name != "compare_interventions":
            assert by_name[name] == {spec.name: spec for spec in shown.specs()}[name]
    guide = hidden.guide()
    assert "Outcomes are not available in this run" in guide
    assert [line.split(":")[0] for line in guide.splitlines() if line.startswith("- ") and "_" in line[:28]][
        -len(offered) :
    ] == [f"- {name}" for name in offered]
    for words in ("- search_outcomes:", "- reveal_outcome:", "with_outcomes", "costs 1 reveal"):
        assert words not in guide, words
    # A model that asks anyway is told why, at no cost; a made-up action gets the list of what there is.
    for action, arguments in [
        ("search_outcomes", {"query": "marker"}),
        ("reveal_outcome", {"records": ["R1"]}),
        ("compare_interventions", {"records": ["R1", "R2"], "with_outcomes": True}),
    ]:
        result = hidden.call(action, arguments)
        assert code_of(result) == "outcomes_hidden" and result.log["charged"]["actions"] == 0
    unknown = hidden.call("fly_to_the_moon", {})
    assert code_of(unknown) == "action_disabled"
    assert unknown.observation["error"]["message"].endswith(f"there are: {', '.join(offered)}")
    assert code_of(hidden.call("compare_interventions", {"records": ["R1", "R2"]})) is None
    # With only outcome actions enabled and outcomes hidden nothing is offered, as in the control.
    none = toolbox(profile_of(leakage={"outcomes": "hidden"}, actions={"enabled": ["reveal_outcome"]}))
    assert (none.offered, none.specs(), none.guide()) == ((), [], "")


def test_every_observation_is_json_that_ends_with_the_budget_and_every_call_is_logged():
    box = toolbox(profile_of(budgets={"max_reveals": 30}))
    calls = battery(outcomes=True)
    errors = set()
    for number, (action, arguments) in enumerate(calls, start=1):
        result = box.call(action, arguments)
        assert isinstance(result, ToolResult) and result.text == encode(result.observation)
        assert json.loads(result.text) == result.observation
        assert list(result.observation)[-1] == "budget"
        assert list(result.observation["budget"]) == ["actions_left", "reveals_left"]
        assert len(result.text) <= 6000 and result.log["chars"] == len(result.text)
        log = result.log
        assert log is box.log[-1] and log["seq"] == number == len(box.log)
        assert (log["action"], log["arguments"]) == (action, arguments)
        assert log["left"] == {
            "actions": result.observation["budget"]["actions_left"],
            "reveals": result.observation["budget"]["reveals_left"],
        }
        assert log["ms"] >= 0 and json.loads(json.dumps(log)) == log
        assert log["error"] == code_of(result)
        if log["error"]:
            errors.add(log["error"])
            assert list(result.observation) == ["error", "budget"]
            assert list(result.observation["error"]) == ["code", "message"]
            assert log["charged"] == {"actions": 0, "reveals": 0} and log["error"] in ERROR_CODES
        else:
            assert log["charged"]["actions"] == (0 if action == "record_hypothesis" else 1)
            assert set(log["revealed"]) <= set(log["returned"]["records"])
            assert log["charged"]["reveals"] == len(log["revealed"])
        records = mini_store().records(int(name[1:]) for name in log["returned"]["records"])
        assert log["returned"]["records"] == {f"R{record.rid}": record.row_id for record in records}
    counters = box.counters()
    assert errors == {"reveals_exhausted"}
    assert (
        counters["actions"]
        == sum(log["charged"]["actions"] for log in box.log)
        == len(calls) - 2 - sum(log["error"] is not None for log in box.log)
    )
    assert counters["reveals"] == sum(log["charged"]["reveals"] for log in box.log) == 30 == len(box.revealed)
    assert counters["actions_left"] == 100_000 - counters["actions"]
    assert (counters["reveals_left"], counters["calls"]) == (0, len(calls))
    assert counters["errors"] == {code: sum(log["error"] == code for log in box.log) for code in errors}
    assert counters["hypotheses"] == 2 == len(box.hypotheses)


def test_actions_are_charged_until_none_is_left_and_errors_are_free():
    box = toolbox(profile_of(budgets={"max_actions": 2, "max_reveals": 5}))
    assert code_of(box.call("search_evidence", {"query": "x", "limit": 99})) == "bad_argument"
    assert code_of(box.call("inspect_experiment", {"experiment": "E999"})) == "unknown_handle"
    assert code_of(box.call("fly_to_the_moon", {})) == "action_disabled"
    assert box.actions_left == 2
    assert box.call("search_evidence", {"query": "ZX-17"}).observation["budget"]["actions_left"] == 1
    assert box.call("record_hypothesis", {"statement": "a guess"}).observation == {
        "recorded": 1,
        "budget": {"actions_left": 1, "reveals_left": 5},
    }
    assert box.call("reveal_outcome", {"records": ["R1"]}).observation["budget"] == {
        "actions_left": 0,
        "reveals_left": 4,
    }
    for action, arguments in [
        ("search_evidence", {"query": "ZX-17"}),
        ("reveal_outcome", {"records": ["R1"]}),  # already revealed, but showing it is still an action
        ("search_evidence", {"limit": "many"}),  # the budget is checked before the arguments
        ("inspect_experiment", {"experiment": "E999"}),
    ]:
        result = box.call(action, arguments)
        assert code_of(result) == "budget_exhausted" and FINAL_ANSWER in result.text
        assert result.observation["budget"] == {"actions_left": 0, "reveals_left": 4}
    assert box.call("record_hypothesis", {"statement": "still free"}).observation["recorded"] == 2
    assert box.counters()["actions"] == 2 and box.counters()["errors"]["budget_exhausted"] == 4
    none = toolbox(profile_of(budgets={"max_actions": 0}))
    assert code_of(none.call("resolve_entity", {"text": "GENEA"})) == "budget_exhausted"


def test_reveals_are_charged_once_per_record_and_run_out():
    box = toolbox(profile_of(budgets={"max_reveals": 3}))
    first = box.call("reveal_outcome", {"records": ["R1", "R2", "R1", "R3", "R13", "R14"][:5]})
    assert rids_in(first.observation["outcomes"]) == [1, 2, 3]
    assert first.observation["not_revealed"] == ["R13"]
    assert first.observation["warnings"] == ["R13 not shown: no reveals left"]
    assert first.observation["budget"]["reveals_left"] == 0 and first.log["charged"] == {
        "actions": 1,
        "reveals": 3,
    }
    assert box.revealed == [1, 2, 3]
    for action, arguments in [
        ("reveal_outcome", {"records": ["R13"]}),
        ("reveal_outcome", {"records": ["R1", "R13"]}),
        ("search_outcomes", {"query": "marker"}),
        ("compare_interventions", {"records": ["R1", "R13"], "with_outcomes": True}),
    ]:
        result = box.call(action, arguments)
        assert code_of(result) == "reveals_exhausted", action
        assert result.log["charged"] == {"actions": 0, "reveals": 0}
    # What is revealed stays free to show; setups stay free to read.
    again = box.call("reveal_outcome", {"records": ["R2", "R1"]})
    assert rids_in(again.observation["outcomes"]) == [2, 1] and again.log["charged"] == {
        "actions": 1,
        "reveals": 0,
    }
    compared = box.call("compare_interventions", {"records": ["R1", "R2", "R3"], "with_outcomes": True})
    assert (
        all(row["outcome"] for row in compared.observation["rows"])
        and compared.log["charged"]["reveals"] == 0
    )
    assert code_of(box.call("compare_interventions", {"records": ["R1", "R13"]})) is None
    assert box.counters()["reveals"] == 3 and box.reveals_left == 0
    none = toolbox(profile_of(budgets={"max_reveals": 0}))
    assert code_of(none.call("reveal_outcome", {"records": ["R1"]})) == "reveals_exhausted"


def test_a_hypothesis_can_be_required_before_any_outcome():
    box = toolbox(profile_of(actions={"reveal_requires_hypothesis": True}))
    outcome_calls = [
        ("reveal_outcome", {"records": ["R1"]}),
        ("search_outcomes", {"query": "marker"}),
        ("compare_interventions", {"records": ["R1", "R2"], "with_outcomes": True}),
    ]
    for action, arguments in outcome_calls:
        result = box.call(action, arguments)
        assert code_of(result) == "hypothesis_required" and result.log["charged"]["actions"] == 0
    assert code_of(box.call("compare_interventions", {"records": ["R1", "R2"]})) is None
    assert code_of(box.call("search_evidence", {"query": "ZX-17"})) is None
    assert code_of(box.call("record_hypothesis", {"statement": ""})) == "bad_argument"  # not yet a hypothesis
    assert code_of(box.call(*outcome_calls[0])) == "hypothesis_required"
    assert box.call("record_hypothesis", {"statement": "marker M3 goes down"}).observation["recorded"] == 1
    for action, arguments in outcome_calls:
        assert code_of(box.call(action, arguments)) is None
    free = toolbox()
    assert code_of(free.call(*outcome_calls[0])) is None


GARBAGE: list[tuple[str, Any]] = [
    ("search_evidence", None),
    ("search_evidence", []),
    ("search_evidence", "ZX-17"),
    ("search_evidence", {}),
    ("search_evidence", {"query": 5}),
    ("search_evidence", {"query": ""}),
    ("search_evidence", {"query": "!!! ??? ..."}),
    ("search_evidence", {"query": "x" * 501}),
    ("search_evidence", {"query": "a", "limit": 0}),
    ("search_evidence", {"query": "a", "limit": 13}),
    ("search_evidence", {"query": "a", "limit": "8"}),
    ("search_evidence", {"query": "a", "limit": True}),
    ("search_evidence", {"query": "a", "limit": 2.5}),
    ("search_evidence", {"query": "a", "offset": -1}),
    ("search_evidence", {"query": "a", "filters": "human"}),
    ("search_evidence", {"query": "a", "filters": {"species_group": "martian"}}),
    ("search_evidence", {"query": "a", "filters": {"is_cancer": "yes"}}),
    ("search_evidence", {"query": "a", "filters": {"colour": "red"}}),
    ("search_evidence", {"query": "a", "filters": {"perturbagen_key": 3}}),
    ("search_evidence", {"query": "a", "filters": {"perturbagen_key": "zx17"}}),
    ("search_evidence", {"query": "a", "filters": {"context_key": "ALPHA-1"}}),
    ("search_outcomes", {"query": "a", "filters": {"cell_line_key": "no such line"}}),
    ("search_evidence", {"query": "a", "sort": "newest"}),
    ("search_evidence", {"query": "a", 7: 1}),
    ("resolve_entity", {"text": "   "}),
    ("resolve_entity", {"text": "GENEA", "kind": "protein"}),
    ("resolve_entity", {"text": ["GENEA"]}),
    ("search_outcomes", {"query": "a", "limit": 6}),
    ("search_outcomes", {"query": "a", "offset": 5}),
    ("inspect_experiment", {}),
    ("inspect_experiment", {"experiment": "E1", "record": "R1"}),
    ("inspect_experiment", {"experiment": "R1"}),
    ("inspect_experiment", {"experiment": 5}),
    ("inspect_experiment", {"record": "R"}),
    ("inspect_experiment", {"record": "R1; DROP TABLE record"}),
    ("inspect_experiment", {"record": "R1", "offset": -1}),
    ("compare_interventions", {}),
    ("compare_interventions", {"records": ["R1"]}),
    ("compare_interventions", {"records": ["R1", "R1"]}),
    ("compare_interventions", {"records": [f"R{rid}" for rid in range(1, 10)]}),
    ("compare_interventions", {"records": "R1,R2"}),
    ("compare_interventions", {"records": [1, 2]}),
    ("compare_interventions", {"records": ["R1", "E2"]}),
    ("compare_interventions", {"records": ["R1", "R2"], "experiment": "E1"}),
    ("compare_interventions", {"records": ["R1", "R2"], "with_outcomes": "yes"}),
    ("find_related_experiments", {"record": "R1"}),
    ("find_related_experiments", {"record": "R1", "relation": "similar"}),
    ("find_related_experiments", {"record": "R1", "relation": "same_both", "limit": 13}),
    ("find_related_experiments", {"record": "R1", "relation": "same_both", "offset": -1}),
    ("inspect_experiment", {"experiment": "P1"}),
    ("find_related_experiments", {"relation": "same_both"}),
    ("reveal_outcome", {}),
    ("reveal_outcome", {"records": []}),
    ("reveal_outcome", {"records": [f"R{rid}" for rid in range(1, 7)]}),
    ("reveal_outcome", {"records": ["E1"]}),
    ("reveal_outcome", {"records": ["R1"], "prediction": 5}),
    ("reveal_outcome", {"records": [None]}),
    ("record_hypothesis", {}),
    ("record_hypothesis", {"statement": " "}),
    ("record_hypothesis", {"statement": "word " * 81}),
    ("record_hypothesis", {"statement": "a guess", "confidence": "certain"}),
    ("record_hypothesis", {"statement": "a guess", "records": [7]}),
    ("record_hypothesis", {"statement": "a guess", "records": ["R1" * 11]}),
    ("record_hypothesis", {"statement": "a guess", "records": "R1"}),
]


@pytest.mark.parametrize(("action", "arguments"), GARBAGE)
def test_arguments_a_model_got_wrong_are_refused_not_raised(action, arguments):
    box = toolbox(profile_of(budgets={"max_actions": 5, "max_reveals": 5}))
    result = box.call(action, arguments)
    assert code_of(result) == "bad_argument", result.observation
    assert result.observation["error"]["message"] and len(result.text) < 400
    assert result.observation["budget"] == {"actions_left": 5, "reveals_left": 5}
    assert result.log["charged"] == {"actions": 0, "reveals": 0} and result.log["arguments"] == arguments
    assert box.revealed == [] and box.hypotheses == [] and len(box.log) == 1


def test_a_refusal_names_unknown_keys_in_part_and_is_never_longer_than_a_result():
    limit = 2000
    box = toolbox(profile_of(budgets={"max_result_chars": limit}))
    long_key = "K" * 30_000
    many = {f"{i:03d}" + "k" * 97: 1 for i in range(200)}
    calls = [
        ("search_evidence", {"query": "x", long_key: 1}),
        ("search_evidence", {"query": "x", "filters": {long_key: 1}}),
        ("search_evidence", {"query": "x", **many}),
        ("search_outcomes", {"query": "x", "filters": many}),
        ("record_hypothesis", {"statement": "s", **{str(i) * 39: i for i in range(1, 10)}}),
    ]
    for action, arguments in calls:
        result = box.call(action, arguments)
        assert code_of(result) == "bad_argument" and len(result.text) <= 500, (action, len(result.text))
        assert result.log["charged"] == {"actions": 0, "reveals": 0}
    # Each key cut to 40 characters, five named and the rest counted; the keys there are still listed.
    message = box.call("search_evidence", {"query": "x", long_key: 1}).observation["error"]["message"]
    assert message == f"unknown key in arguments: {'K' * 39}…; the keys are query, filters, limit, offset"
    message = box.call("search_evidence", {"query": "x", **many}).observation["error"]["message"]
    named = ", ".join(f"{i:03d}" + "k" * 36 + "…" for i in range(5))
    assert message == (
        f"unknown key in arguments: {named} and 195 more; the keys are query, filters, limit, offset"
    )
    assert (tools.MAX_KEYS_NAMED, tools.MAX_KEY_NAMED) == (5, 40)
    in_filters = box.call("search_outcomes", {"query": "x", "filters": many}).observation["error"]["message"]
    assert in_filters.startswith(f"unknown key in filters: {named} and 195 more; the keys are species_group,")
    five = {f"key{i}": 1 for i in range(5)}
    assert (
        "key0, key1, key2, key3, key4; the keys are"
        in (box.call("search_evidence", {"query": "x", **five}).observation["error"]["message"])
    )
    # Whatever a refusal says, it is an observation and no longer than one may be: the end of the
    # message goes, the code and the budget stay.
    for size in (1, 1500, 1950, 2000, 2001, 5000, 50_000):
        for filling in ("m", '"', "\\", "é\n"):
            observation, text = box._refusal("bad_argument", filling * size)
            assert len(text) <= limit and text == tools.encode(observation), (size, filling)
            assert observation["error"]["code"] == "bad_argument" and list(observation) == ["error", "budget"]
            assert observation["error"]["message"] == filling * size or (
                observation["error"]["message"].endswith("…") and len(text) > limit - 8
            )
    for action, arguments in battery(outcomes=True):
        assert len(box.call(action, arguments).text) <= limit, (action, arguments)


def test_arguments_are_checked_with_defaults_and_some_leniency():
    schema = tools.argument_schemas(mini_store() and View(mini_store(), profile_of(), TASK).vocabulary())
    assert check_arguments(schema["search_evidence"], {"query": "zx"}) == {
        "query": "zx",
        "limit": 8,
        "offset": 0,
    }
    assert check_arguments(schema["search_evidence"], {"query": "zx", "filters": None, "limit": None}) == {
        "query": "zx",
        "limit": 8,
        "offset": 0,
    }
    assert check_arguments(schema["search_evidence"], {"query": "zx", "limit": 3.0})["limit"] == 3
    assert check_arguments(schema["resolve_entity"], {"text": "zx"}) == {"text": "zx", "kind": "any"}
    # Three by default: every new hit costs a reveal, and a default call must not take a third of them.
    assert check_arguments(schema["search_outcomes"], {"query": "zx"})["limit"] == 3
    assert check_arguments(schema["search_outcomes"], {"query": "zx", "limit": 5})["limit"] == 5
    assert check_arguments(schema["compare_interventions"], {"experiment": "E1"}) == {
        "experiment": "E1",
        "with_outcomes": False,
    }
    assert check_arguments(schema["find_related_experiments"], {"record": "R1", "relation": "same_both"}) == {
        "record": "R1",
        "relation": "same_both",
        "limit": 8,
        "offset": 0,
    }
    box = toolbox()
    assert rids_in(box.call("inspect_experiment", {"record": " r2 "}).observation["arms"]) == [1, 2, 3, 4]
    assert box.call("inspect_experiment", {"experiment": "e01"}).observation["experiment"] == "E1"
    assert (
        code_of(box.call("search_evidence", {"query": "zx", "filters": None, "limit": 2.0, "offset": None}))
        is None
    )
    messages = {
        "limit must be from 1 to 12": ("search_evidence", {"query": "a", "limit": 13}),
        "unknown key in arguments: sort; the keys are query, filters, limit, offset": (
            "search_evidence",
            {"query": "a", "sort": 1},
        ),
        "filters.species_group must be one of: human, mouse, other": (
            "search_evidence",
            {"query": "a", "filters": {"species_group": "Human"}},
        ),
        "query is required": ("search_evidence", {"limit": 3}),
        '"E1" is not a record handle; one looks like "R12" (R and a number)': (
            "reveal_outcome",
            {"records": ["E1"]},
        ),
        '"R1" is not an experiment handle; one looks like "E12" (E and a number)': (
            "inspect_experiment",
            {"experiment": "R1"},
        ),
        # A paper handle is on every card, and no action takes one: the message says what to do instead.
        '"P4" is a paper handle, which no action takes: a paper is a label. To see a paper, inspect one '
        "of its experiments and read sibling_experiments": ("inspect_experiment", {"experiment": "P4"}),
        'no record carries context_key "ALPHA-1"; take one from a record card (context_key), or use a '
        "cell_line key from resolve_entity": (
            "search_evidence",
            {"query": "a", "filters": {"context_key": "ALPHA-1"}},
        ),
        'no record carries perturbagen_key "zx17"; keys look like compound|name or gene|lof|SYMBOL: take '
        "one from resolve_entity or a record card": (
            "search_outcomes",
            {"query": "a", "filters": {"perturbagen_key": "zx17"}},
        ),
        "statement has 81 words; the limit is 80": ("record_hypothesis", {"statement": "word " * 81}),
    }
    for message, (action, arguments) in messages.items():
        assert box.call(action, arguments).observation["error"]["message"] == message


def test_a_long_observation_loses_trailing_items_and_pages_still_join_up():
    limit = 1500
    box = toolbox(tight(profile_of(), limit))
    expected = [hit.rid for hit in mini_store().search_setup_text("cells")]
    assert len(expected) > 40
    seen: list[int] = []
    offset: int | None = 0
    pages = 0
    while offset is not None:
        result = box.call("search_evidence", {"query": "cells", "limit": 12, "offset": offset})
        observation = result.observation
        assert len(result.text) <= limit and json.loads(result.text) == observation
        page = rids_in(observation["hits"])
        assert page and observation["n_matching"] == len(expected)
        if len(seen) + 12 <= len(expected):
            assert observation["dropped"] == {"hits": 12 - len(page)} == result.log["dropped"]
        assert list(observation)[-2:] == ["dropped", "budget"] or "dropped" not in observation
        seen += page
        offset = observation["next_offset"]
        assert offset in (None, len(seen))
        pages += 1
    assert seen == expected and pages > 4

    inspected = box.call("inspect_experiment", {"experiment": "E11"}).observation
    assert inspected["n_arms"] == 4 and 1 <= len(inspected["arms"]) < 4
    assert inspected["next_offset"] == len(inspected["arms"])
    assert inspected["dropped"]["arms"] == 4 - len(inspected["arms"])
    rest = box.call(
        "inspect_experiment", {"experiment": "E11", "offset": inspected["next_offset"]}
    ).observation
    assert (
        rids_in(inspected["arms"]) + rids_in(rest["arms"])
        == [30, 31, 32, 33][: len(inspected["arms"]) + len(rest["arms"])]
    )


def test_nothing_is_charged_or_revealed_for_an_item_that_was_dropped():
    box = toolbox(tight(profile_of(budgets={"max_reveals": 10}), 1000))
    found = box.call("search_outcomes", {"query": "marker", "limit": 5})
    shown = rids_in(found.observation["hits"])
    assert 1 <= len(shown) < 5 and found.observation["dropped"] == {"hits": 5 - len(shown)}
    assert box.revealed == shown and found.log["charged"]["reveals"] == len(shown)
    assert found.observation["budget"]["reveals_left"] == 10 - len(shown)
    assert all(hit["revealed"] for hit in found.observation["hits"])

    compared = box.call("compare_interventions", {"experiment": "E11", "with_outcomes": True})
    rows = rids_in(compared.observation["rows"])
    assert 2 <= len(rows) < 4 and compared.observation["dropped"] == {"rows": 4 - len(rows)}
    assert box.revealed == shown + [rid for rid in rows if rid not in shown]
    assert len(compared.text) <= 1000

    small = toolbox(tight(profile_of(budgets={"max_reveals": 10}), 1000))
    revealed = small.call("reveal_outcome", {"records": ["R22", "R23", "R24", "R25", "R26"]})
    kept = rids_in(revealed.observation["outcomes"])
    assert 1 <= len(kept) < 5 and small.revealed == kept
    assert revealed.observation["not_revealed"] == [f"R{rid}" for rid in [22, 23, 24, 25, 26][len(kept) :]]
    assert "too long" in revealed.observation["warnings"][0]
    assert revealed.log["charged"] == {"actions": 1, "reveals": len(kept)}


# --- 4.3 the actions one by one -----------------------------------------------------------------------


CANDIDATE_KEYS = ["key", "key_type", "kind", "action", "names", "n_records", "n_papers", "via"]


def resolved(box: Toolbox, text: str, kind: str = "any") -> list[dict[str, Any]]:
    return box.call("resolve_entity", {"text": text, "kind": kind}).observation["candidates"]


def test_resolve_entity_lists_keys_best_match_first():
    box = toolbox()
    genea = resolved(box, "GENEA")
    assert [list(candidate) for candidate in genea] == [CANDIDATE_KEYS] * len(genea)
    assert [(c["key"], c["action"], c["n_records"], c["n_papers"], c["via"]) for c in genea[:2]] == [
        ("gene|lof|GENEA", "loss_of_function", 5, 3, "exact"),
        ("gene|gof|GENEA", "gain_of_function", 2, 2, "exact"),
    ]
    assert all(1 <= len(candidate["names"]) <= 3 for candidate in genea)

    def keys(text: str, kind: str = "any") -> list[str]:
        return [candidate["key"] for candidate in resolved(box, text, kind)]

    def how(text: str) -> list[str]:
        return [candidate["via"] for candidate in resolved(box, text)]

    assert keys("zx-17") == keys("ZX17") == keys("zx 17")[:1] == ["compound|zx17"]  # exact, then squashed
    assert (how("zx-17"), how("zx 17")) == (["exact"], ["squashed"])
    assert keys("ZX17 mesylate") == ["compound|zx17"]  # a second name of the same key
    assert keys("gene") == ["gene|lof|GENEA", "gene|lof|GENEB", "gene|gof|GENEA", "gene|mut|GENEC"]  # prefix
    assert set(how("gene")) == {"prefix"}
    assert keys("f9") == ["biologic|factor f9"] and how("f9") == ["token"]  # a word of the name
    assert keys("alpha-1") == ["ALPHA1"]
    assert keys("beta2", "cell_line") == ["BETA2"] and keys("no such thing") == []
    line = resolved(box, "BETA-2", "cell_line")[0]
    assert line == {
        "key": "BETA2",
        "key_type": "cell_line",
        "kind": "cell_line",
        "action": "",
        "names": ["BETA-2"],
        "n_records": len(mini_store().refs_by_key("cell_line", "BETA2")),
        "n_papers": 3,
        "via": "exact",
    }
    assert len(keys("g")) <= 10
    # A lookup that finds nothing is an ordinary answer, and costs its action like any other.
    nothing = box.call("resolve_entity", {"text": "no such thing"})
    assert nothing.observation["candidates"] == [] and nothing.log["charged"] == {"actions": 1, "reveals": 0}


def test_resolve_entity_takes_the_kind_as_a_preference_not_a_filter():
    box = toolbox()

    def keys(text: str, kind: str = "any") -> list[str]:
        return [candidate["key"] for candidate in resolved(box, text, kind)]

    # A wrong guess of the kind hides nothing: the key comes back, with the kind it has.
    assert keys("GENEA", "compound") == keys("GENEA", "biologic") == keys("GENEA")
    assert (
        keys("alpha-1", "gene") == ["ALPHA1"] and resolved(box, "alpha-1", "gene")[0]["kind"] == "cell_line"
    )
    assert keys("microbe K2", "compound") == keys("microbe K2", "pathogen") == ["pathogen|microbe k2"]
    # A right one puts its keys first within a kind of match.
    genes = ["gene|lof|GENEA", "gene|lof|GENEB", "gene|gof|GENEA", "gene|mut|GENEC"]
    assert keys("g") == ["GAMMA3", *genes] == keys("g", "cell_line")
    assert keys("g", "gene") == [*genes, "GAMMA3"]
    # Every kind the schema offers is one the View takes; one it does not offer is refused.
    for kind in ENTITY_KINDS:
        assert code_of(box.call("resolve_entity", {"text": "ZX-17", "kind": kind})) is None
        assert keys("ZX-17", kind) == ["compound|zx17"]
    assert code_of(box.call("resolve_entity", {"text": "ZX-17", "kind": "protein"})) == "bad_argument"
    with pytest.raises(ValueError, match="unknown entity kind"):
        box.view.resolve("ZX-17", "protein")


def test_resolve_entity_finds_a_gene_by_an_alias_and_says_that_it_is_one():
    box = toolbox()
    # "KRN7" is no name the atlas uses: HGNC lists it for GENEA and for GENEC, and the answer says so.
    krn7 = resolved(box, "krn7")
    assert [(c["key"], c["via"], c["alias"]) for c in krn7] == [
        ("gene|lof|GENEA", "exact", "KRN7"),
        ("gene|gof|GENEA", "exact", "KRN7"),
        ("gene|mut|GENEC", "exact", "KRN7"),
    ]
    assert [list(candidate) for candidate in krn7] == [[*CANDIDATE_KEYS, "alias"]] * 3
    assert all("KRN7" not in candidate["names"] for candidate in krn7)  # no record writes it
    assert [c["n_records"] for c in krn7] == [5, 2, 2]
    # A name of the atlas itself is not marked.
    assert all("alias" not in candidate for candidate in resolved(box, "GENEA"))
    # A Greek letter, written or spelled out, is folded to the letter gene symbols use.
    for text in ("BRX-γ", "BRX-gamma", "brxγ"):
        (found,) = resolved(box, text)
        assert (found["key"], found["via"], found["alias"]) == ("gene|lof|GENEB", "squashed", "BRXG"), text
    (by_name,) = resolved(box, "branch regulator B")
    assert (by_name["key"], by_name["alias"]) == ("gene|lof|GENEB", "branch regulator B")
    # A name of the atlas comes before an alias in the same kind of match: "GENEC V12D" is the atlas's
    # name of the GENEC key, "GENEC" (the symbol) only HGNC's, and both start with "genec".
    assert [(c["key"], c.get("alias")) for c in resolved(box, "genec")] == [("gene|mut|GENEC", "GENEC")]
    assert [(c["key"], c.get("alias")) for c in resolved(box, "gen")][-1] == ("gene|mut|GENEC", None)


def test_resolve_entity_orders_keys_by_the_records_that_can_be_seen():
    # Hiding P6 takes two of the five GENEA knockout records (R43, R44) and one of the two GENEC ones.
    hiding = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-6", PAPER_SUFFIX[6]))
    found = [(c["key"], c["n_records"]) for c in resolved(hiding, "gene")]
    assert found == [
        ("gene|lof|GENEB", 5),
        ("gene|lof|GENEA", 3),
        ("gene|gof|GENEA", 2),
        ("gene|mut|GENEC", 1),
    ]
    # Ordered on the whole index, GENEA would stand first with fewer records than the key below it:
    # a sign that it has records the question cannot see.
    assert [c["key"] for c in resolved(toolbox(), "gene")][:2] == ["gene|lof|GENEA", "gene|lof|GENEB"]
    for text in RESOLVE_TEXTS:
        candidates = resolved(hiding, text)
        ranks = [
            (view.ALIAS_MATCHES.index(c["via"]), "alias" in c, -c["n_records"])
            for c in candidates
            if c["via"] != "text"
        ]
        assert ranks == sorted(ranks), text
    # A name of the atlas still comes before an alias, whatever the counts: hiding P4 leaves the
    # "omega syndrome model" key two records, and the GENEA knockout key that "OLDA1" is an alias of, five.
    hiding_p4 = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-4", PAPER_SUFFIX[4]))
    assert [(c["key"], c["n_records"], c.get("alias")) for c in resolved(hiding_p4, "o")] == [
        ("disease_state|omega syndrome model", 2, None),
        ("gene|lof|GENEA", 5, "OLDA1"),
        ("gene|gof|GENEA", 2, "OLDA1"),
    ]
    # With nothing hidden the keys are the store's, each kind of match in the store's order of counts.
    plain = toolbox()
    for text in ("gene", "g", "krn7", "GENEA", "microbe"):
        from_store = []
        for match in ("exact", "squashed", "prefix", "token"):
            for alias in mini_store().alias_lookup(text, match):
                if alias.key not in from_store:
                    from_store.append(alias.key)
        assert [c["key"] for c in resolved(plain, text) if c["via"] != "text"] == from_store, text


def test_resolve_entity_lists_keys_with_as_many_visible_records_by_key(tmp_path):
    # Blocking three of its five records leaves the GENEA knockout key two, as many as the GENEA
    # overexpression key and the GENEC key have. In the store's order (records of the whole index) it
    # stands before them: first among equals, which says that it has records that cannot be seen.
    blocked = [5, 7, 28]
    assert [alias.key for alias in mini_store().alias_lookup("gene", "prefix")][:4] == [
        "gene|lof|GENEA",
        "gene|lof|GENEB",
        "gene|gof|GENEA",
        "gene|mut|GENEC",
    ]
    profile = profile_of(
        rules=("blocklist",), leakage={"blocklist_path": str(write_blocklist(tmp_path, blocked))}
    )
    hiding = toolbox(profile, TASK)
    assert [(c["key"], c["n_records"]) for c in resolved(hiding, "gene")] == [
        ("gene|lof|GENEB", 5),
        ("gene|gof|GENEA", 2),
        ("gene|lof|GENEA", 2),
        ("gene|mut|GENEC", 2),
    ]
    # Whatever is hidden, two keys found the same way with the same count stand in the order of the keys.
    for task, a_profile in [
        (TASK, profile),
        (TASK, profile_of()),
        *[
            (TaskRef(f"task-{pid}", PAPER_SUFFIX[pid]), profile_of(rules=("source_paper",)))
            for pid in ALL_PIDS
        ],
    ]:
        box = toolbox(a_profile, task)
        for text in [*RESOLVE_TEXTS, "o", "h", "m", "l", "k", "z", "b", "a"]:
            candidates = [c for c in resolved(box, text) if c["via"] != "text"]
            for first, second in zip(candidates, candidates[1:], strict=False):
                same = [(c["via"], "alias" in c, c["n_records"]) for c in (first, second)]
                if same[0] == same[1] and first["via"] != "squashed":
                    assert first["key"] < second["key"], (task, text, first["key"], second["key"])


def test_resolve_entity_guesses_a_key_from_the_text_of_records_when_no_name_matches():
    box = toolbox()
    # "knockout" is in no name; nine records of five papers say it. Three of the papers carry the GENEA
    # loss-of-function key on such a record; two carry GENEB's and two ZX-17, which is no guess.
    result = box.call("resolve_entity", {"text": "knockout"})
    found = result.observation["candidates"]
    assert [(c["key"], c["via"], c["n_records"]) for c in found] == [("gene|lof|GENEA", "text", 5)]
    assert [list(candidate) for candidate in found] == [CANDIDATE_KEYS]
    assert found[0]["names"] == ["GENEA"] and found[0]["kind"] == "gene"
    assert list(result.observation) == ["candidates", "note", "budget"]
    assert "guess" in result.observation["note"] and result.log["charged"]["actions"] == 1
    assert "note" not in box.call("resolve_entity", {"text": "GENEA"}).observation
    # Asked for a cell line, the guess is the line those records are in in most papers (three; BETA-2
    # in one).
    assert [c["key"] for c in resolved(box, "knockout", "cell_line")] == ["ALPHA1"]
    # Every word has to be in the record: nine records say "knockout" and four "heat", none both.
    assert resolved(box, "heat knockout") == []
    # The setup text is what is read: a word that only an outcome holds guesses nothing.
    assert resolved(box, "quorvex") == resolved(box, "plimsoll") == []
    # A name that only starts or holds a name's words is not the name: a guess is looked for beside it.
    # Six records say "macrophages", all of two papers: two papers are no evidence, whatever they carry.
    assert resolved(box, "macrophages") == []
    assert [(c["key"], c["via"]) for c in resolved(box, "heat")] == [
        ("environmental|heat pulse 41c", "prefix")
    ]
    # ... and none beside a name found as written.
    assert {c["via"] for c in resolved(box, "factor F9")} == {"exact"}

    # A hidden record does not vote, and a key with no visible record is not guessed.
    # P6 is one of the three papers that vote for GENEA: with P6 hidden two are left, and no guess.
    hiding_p6 = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-6", PAPER_SUFFIX[6]))
    assert resolved(hiding_p6, "knockout") == []
    # With P4 hidden, which votes for GENEB, the three are still there; the count is the visible one.
    hiding_p4 = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-4", PAPER_SUFFIX[4]))
    assert [(c["key"], c["n_records"]) for c in resolved(hiding_p4, "knockout")] == [("gene|lof|GENEA", 5)]
    hiding_p1 = toolbox(profile_of(rules=("source_paper",)), TASK)
    assert resolved(hiding_p1, "knockout") == []


def test_text_guesses_are_voted_by_paper_not_by_record():
    box = toolbox()
    store = mini_store()

    def said_in(text: str) -> tuple[int, int]:
        hits = store.search_setup_text(text, mode="all")
        return len(hits), len({hit.pid for hit in hits})

    # Five records say "mice", all with the omega syndrome model key, but they are of two papers:
    # counted by record that key was guessed (five votes of five), one paper with four arms doing it.
    assert said_in("mice") == (5, 2)
    assert resolved(box, "mice") == [] == box.view._resolve_by_text("mice", "any")
    # Three records say "xenografts", all in BETA-2 cells and all of one paper: no guess of the line.
    assert said_in("xenografts") == (3, 1)
    assert resolved(box, "xenografts", "cell_line") == []
    # 19 records of three papers say "alpha". ZX-17 is on seven of them and factor F9 on three, each in
    # all three papers: three votes each, where by record ZX-17 alone had the quarter of 19 it took.
    # GENEA's knockout, on four records of two papers, has two votes and is no guess.
    assert said_in("alpha") == (19, 3)
    guesses = box.view._resolve_by_text("alpha", "any")
    assert [(guess.key, guess.n_papers) for guess in guesses] == [
        ("biologic|factor f9", 6),  # three of its six papers, against three of ZX-17's eight
        ("compound|zx17", 8),
    ]
    assert all(guess.via == "text" for guess in guesses)
    # The share line is of papers too: a key needs a quarter of the papers that say the words. Seven
    # papers say "cells"; QR-5 is carried in all seven, ZX-17 in six, factor F9 in five, and three more
    # keys in three each, which are left out by the limit of three guesses.
    assert said_in("cells")[1] == 7
    assert [c["key"] for c in resolved(box, "cells")] == [
        "compound|qr5",
        "compound|zx17",
        "biologic|factor f9",
    ]


def test_resolve_entity_guesses_nothing_from_one_or_two_records():
    box = toolbox()
    store = mini_store()
    # One record says "mixed culture", one "implantation", one "hairpin", two "culture": every key on
    # such a record would be a guess, the commonest co-treatment of the atlas first.
    for text, n_records in (("mixed culture", 1), ("implantation", 1), ("hairpin", 1), ("culture", 2)):
        assert len(store.search_setup_text(text, mode="all")) == n_records, text
        assert resolved(box, text) == [], text
        assert box.view._resolve_by_text(text, "any") == [], text
    # Three will do, when they are a quarter of the records that say the word: "xenografts" is said
    # by three records (R34 to R36), ZX-17 and the GENEB knockout are on two each.
    assert len(store.search_setup_text("xenografts", mode="all")) == 3
    assert resolved(box, "xenografts") == []
    # "microbe" starts a name; ZX-17 is on one of the four records that say it, and is no guess now.
    assert [(c["key"], c["via"]) for c in resolved(box, "microbe")] == [("pathogen|microbe k2", "prefix")]
    assert view._TEXT_VOTES == 3


@pytest.fixture(scope="module")
def abbreviation_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mini atlas with two changes. HGNC lists "KNOCKOUT" as an alias symbol of GENEC, as it lists
    "NAC" for a gene while the records write NAC for acetylcysteine (and "MINX1", which starts with a
    word of the records). And the four records with a heat pulse (all the records of that key) also
    carry ZX-17, the commonest key of the atlas."""
    root = tmp_path_factory.mktemp("atlas_abbreviation")
    sources = root / "sources"
    shutil.copytree(MINI_DIR, sources, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    heated = {record.row_id for record in mini_store().records([9, 29, 37, 52])}
    assert len(heated) == 4

    def norm(rows: list[dict[str, str]]) -> None:
        for row in rows:
            if row["row_id"] in heated:
                row |= {"perturbagen_keys": "compound|zx17;" + row["perturbagen_keys"], "n_perturbagens": "2"}

    def agents(rows: list[dict[str, str]]) -> None:
        (model,) = [row for row in rows if row["row_id"] == f"{paper_uuid(1)}:0"]
        rows += [model | {"row_id": row_id} for row_id in sorted(heated)]

    rewrite(sources / "triplets_norm.csv", norm)
    rewrite(sources / "perturbagens_norm.csv", agents)
    hgnc = (sources / "hgnc.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    header = hgnc[0].rstrip("\n").split("\t")
    changed = 0
    for at, line in enumerate(hgnc):
        cells = line.rstrip("\n").split("\t")
        if cells[header.index("symbol")] == "GENEC":
            cells[header.index("alias_symbol")] = "KRN7|p61|KNOCKOUT|MINX1"
            hgnc[at] = "\t".join(cells) + "\n"
            changed += 1
    assert changed == 1
    (sources / "hgnc.txt").write_text("".join(hgnc), encoding="utf-8")
    build_index(load_sources(sources / "sources.yaml"), root / "index")
    return root / "index"


def test_an_hgnc_alias_does_not_stop_the_guess_from_the_text_of_records(abbreviation_index):
    profile = profile_of(abbreviation_index)
    box = Toolbox(View(AtlasStore.open(abbreviation_index), profile, TASK), profile)
    store = AtlasStore.open(abbreviation_index)
    (alias,) = store.alias_lookup("knockout")
    assert (alias.key, alias.source, alias.name) == ("gene|mut|GENEC", "hgnc", "KNOCKOUT")
    # The alias is an exact match, of a key that no record saying "knockout" carries. Counted as a name
    # found, it was the whole answer; the key those records carry in three papers follows it now.
    result = box.call("resolve_entity", {"text": "knockout"})
    assert [(c["key"], c["via"], c.get("alias")) for c in result.observation["candidates"]] == [
        ("gene|mut|GENEC", "exact", "KNOCKOUT"),
        ("gene|lof|GENEA", "text", None),
    ]
    assert "guess" in result.observation["note"]
    # The same when a kind is given: the kind is an order, and the alias is of that kind.
    assert [c["key"] for c in resolved(box, "KNOCKOUT", "gene")] == ["gene|mut|GENEC", "gene|lof|GENEA"]
    assert [c["key"] for c in resolved(box, "knockout", "cell_line")] == ["gene|mut|GENEC", "ALPHA1"]
    # A name the atlas itself uses is still the whole answer, also when HGNC has the name as well:
    # "GENEC" is HGNC's symbol, "GENEA" the atlas's own name.
    assert {c["via"] for c in resolved(box, "GENEA")} == {"exact"} and "note" not in box.call(
        "resolve_entity", {"text": "GENEA"}
    ).observation
    # ... and an alias that no record's text holds brings no guess with it.
    assert [(c["key"], c["via"]) for c in resolved(box, "p61")] == [("gene|mut|GENEC", "exact")]


def test_text_guesses_carried_equally_often_are_told_apart_by_share_not_size(abbreviation_index):
    profile = profile_of(abbreviation_index)
    a_view = View(AtlasStore.open(abbreviation_index), profile, TASK)
    # Four records say "30 min": the four with a heat pulse, which all carry ZX-17 here as well. Four
    # votes each; the heat pulse key has those four records and no other, the ZX-17 key twenty.
    guesses = a_view._resolve_by_text("30 min", "any")
    assert [(guess.key, guess.n_records, guess.via) for guess in guesses] == [
        ("environmental|heat pulse 41c", 4, "text"),
        ("compound|zx17", 20, "text"),
    ]
    box = Toolbox(a_view, profile)
    assert [c["key"] for c in resolved(box, "30 min")] == ["environmental|heat pulse 41c", "compound|zx17"]
    # More votes still come before a larger share, and the kind asked for before both.
    assert [c["key"] for c in resolved(box, "30 min", "compound")] == [
        "compound|zx17",
        "environmental|heat pulse 41c",
    ]
    # A name that starts with the text and that the records carry comes with the guesses, before the
    # names that only start with it; it keeps the way it was found.
    assert [(c["key"], c["via"]) for c in resolved(box, "heat")] == [
        ("environmental|heat pulse 41c", "prefix"),
        ("compound|zx17", "text"),
    ]


def test_resolve_entity_puts_what_the_records_carry_before_names_that_only_start_with_the_text(
    abbreviation_index,
):
    profile = profile_of(abbreviation_index)
    box = Toolbox(View(AtlasStore.open(abbreviation_index), profile, TASK), profile)
    # "MINX1", an HGNC alias of GENEC, starts with "min"; the four records that say "min" carry the
    # heat pulse key and ZX-17, none of them GENEC. What the records carry comes first.
    assert [(c["key"], c["via"], c.get("alias")) for c in resolved(box, "min")] == [
        ("environmental|heat pulse 41c", "text", None),
        ("compound|zx17", "text", None),
        ("gene|mut|GENEC", "prefix", "MINX1"),
    ]
    # A name the records do carry keeps the way it was found and stands with the guesses.
    assert [(c["key"], c["via"]) for c in resolved(box, "heat")] == [
        ("environmental|heat pulse 41c", "prefix"),
        ("compound|zx17", "text"),
    ]
    # The records vote on perturbagens: they say nothing for or against a cell line, which keeps its
    # place before the guesses, unless a kind was asked for.
    plain = toolbox()
    assert [(c["key"], c["via"]) for c in resolved(plain, "alpha")] == [
        ("ALPHA1", "prefix"),
        ("biologic|factor f9", "text"),
        ("compound|zx17", "text"),
    ]
    assert [(c["key"], c["via"]) for c in resolved(plain, "alpha", "compound")] == [
        ("compound|zx17", "text"),
        ("biologic|factor f9", "text"),
        ("ALPHA1", "prefix"),
    ]
    assert [c["key"] for c in resolved(plain, "alpha", "cell_line")] == ["ALPHA1"]
    # No record says "g": nothing is carried and nothing moves.
    assert [c["via"] for c in resolved(plain, "g")] == ["prefix"] * 5
    # "cells" is said by 48 records of seven papers: the keys carried in the most of them are guesses.
    assert [(c["key"], c["via"]) for c in resolved(plain, "cells")] == [
        ("compound|qr5", "text"),
        ("compound|zx17", "text"),
        ("biologic|factor f9", "text"),
    ]
    # Ten candidates at most, the guesses among them.
    assert len(resolved(box, "min")) <= 10 and len(plain.view.resolve("alpha", limit=1)) == 1


def test_search_evidence_returns_record_cards_ranked_by_setup_text():
    box = toolbox()
    result = box.call("search_evidence", {"query": "ZX-17 in ALPHA-1 cells"})
    observation = result.observation
    assert list(observation) == ["hits", "n_matching", "n_all_words", "next_offset", "budget"]
    hits = observation["hits"]
    expected = mini_store().search_setup_text("ZX-17 in ALPHA-1 cells")
    assert len(hits) == 8 and observation["next_offset"] == 8 and observation["n_matching"] == len(expected)
    # Any word matches, so n_matching is most of the atlas; n_all_words is the number that says something.
    every_word = mini_store().match_setup_text("ZX-17 in ALPHA-1 cells")
    assert observation["n_all_words"] == len(every_word) == 10 < observation["n_matching"] == 51
    assert all(list(hit) == [*RECORD_CARD_KEYS, "score"] for hit in hits)
    assert [(int(hit["record"][1:]), hit["score"]) for hit in hits] == [
        (found.rid, round(found.score, 3)) for found in expected[:8]
    ]
    assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    store = mini_store()
    for hit in hits:
        record = store.record(int(hit["record"][1:]))
        experiment = store.experiment(record.eid)
        assert hit | {"score": 0} == {
            "record": f"R{record.rid}",
            "experiment": f"E{record.eid}",
            "paper": f"P{record.pid}",
            "state_name": experiment.state_name,
            "perturbation": record.pert_text,
            # The key says the kind and, for these, the action; the names are the keys' own.
            "perturbagens": [
                {"key": agent.perturbagen_key} for agent in store.perturbagens([record.rid])[record.rid]
            ],
            "context": record.context,
            "context_key": record.context_key,
            "species": record.species,
            "setting": record.setting,
            "modality_group": record.modality_group,
            "confidence": record.experiment_confidence,
            "score": 0,
        }
    last = box.call(
        "search_evidence", {"query": "ZX-17 in ALPHA-1 cells", "limit": 12, "offset": len(expected) - 2}
    )
    assert len(last.observation["hits"]) == 2 and last.observation["next_offset"] is None
    beyond = box.call("search_evidence", {"query": "ZX-17", "offset": 5000}).observation
    assert beyond["hits"] == [] and beyond["next_offset"] is None and beyond["n_matching"] > 0
    filtered = box.call(
        "search_evidence",
        {
            "query": "ZX-17",
            "filters": {"species_group": "mouse", "perturbagen_key": "compound|zx17"},
            "limit": 12,
        },
    ).observation
    assert filtered["n_matching"] == len(filtered["hits"]) == filtered["n_all_words"] > 0
    assert all(hit["species"] == "Mus musculus" for hit in filtered["hits"])
    assert all("compound|zx17" in [agent["key"] for agent in hit["perturbagens"]] for hit in filtered["hits"])
    # A word that only an outcome holds finds nothing.
    assert box.call("search_evidence", {"query": "quorvex plimsoll"}).observation["n_matching"] == 0
    box.call("reveal_outcome", {"records": [hits[0]["record"]]})
    after = box.call("search_evidence", {"query": "ZX-17 in ALPHA-1 cells"}).observation["hits"]
    assert list(after[0]) == [*RECORD_CARD_KEYS, "revealed", "score"] and after[0]["revealed"] is True
    assert all("revealed" not in hit for hit in after[1:])


def test_n_all_words_counts_the_visible_records_that_hold_every_word():
    store = mini_store()
    hidden = rids_of_papers(1)
    hiding = toolbox(profile_of(rules=("source_paper",)), TASK)
    for query in SEARCH_QUERIES:
        for filters in FILTER_SETS[:4]:
            every_word = {ref.rid for ref in store.match_setup_text(query, Filters(**filters))}
            shown = toolbox().call("search_evidence", {"query": query, "filters": filters}).observation
            assert shown["n_all_words"] == len(every_word) <= shown["n_matching"]
            behind = hiding.call("search_evidence", {"query": query, "filters": filters}).observation
            assert behind["n_all_words"] == len(every_word - hidden) <= behind["n_matching"]
    # One word: every match holds every word.
    one = toolbox().call("search_evidence", {"query": "macrophages"}).observation
    assert one["n_all_words"] == one["n_matching"] > 0
    assert toolbox().view.n_all_words("ZX-17 in ALPHA-1 cells") > hiding.view.n_all_words(
        "ZX-17 in ALPHA-1 cells"
    )


def test_search_outcomes_reveals_every_hit_it_returns():
    box = toolbox(profile_of(budgets={"max_reveals": 4}))
    first = box.call("search_outcomes", {"query": "quorvex"})
    assert list(first.observation) == ["hits", "budget"]
    (hit,) = first.observation["hits"]
    assert list(hit) == [*RECORD_CARD_KEYS, "revealed", "outcome_snippet"]
    assert hit["record"] == "R2" and hit["revealed"] is True and "quorvex" in hit["outcome_snippet"]
    assert first.log["charged"] == {"actions": 1, "reveals": 1} and box.revealed == [2]
    again = box.call("search_outcomes", {"query": "quorvex"})
    assert (
        again.log["charged"] == {"actions": 1, "reveals": 0}
        and again.observation["budget"]["reveals_left"] == 3
    )
    many = box.call("search_outcomes", {"query": "marker M3 down", "limit": 5})
    ranked = outcome_hits("marker M3 down", limit=5)
    assert len(ranked) == 5
    assert rids_in(many.observation["hits"]) == ranked[:3] and many.log["charged"]["reveals"] == 3
    # How many more match is not said: that would be something about outcomes that was not paid for.
    assert many.observation["warnings"] == ["more records may match; no reveals left"]
    assert not re.search(r"\d", many.observation["warnings"][0])
    assert box.reveals_left == 0 and box.revealed == [2, *ranked[:3]]
    assert code_of(box.call("search_outcomes", {"query": "quorvex"})) == "reveals_exhausted"
    filtered = toolbox().call("search_outcomes", {"query": "marker", "filters": {"species_group": "other"}})
    assert filtered.observation["hits"] and all(
        hit["species"] == "Danio rerio" for hit in filtered.observation["hits"]
    )
    # A search with no hit costs its action and no reveal.
    nothing = toolbox().call("search_outcomes", {"query": "zzzz"})
    assert nothing.observation == {"hits": [], "budget": {"actions_left": 99_999, "reveals_left": 100_000}}
    assert nothing.log["charged"] == {"actions": 1, "reveals": 0}
    # Three hits unless more are asked for, and never more than five.
    assert len(toolbox().call("search_outcomes", {"query": "marker"}).observation["hits"]) == 3
    assert len(toolbox().call("search_outcomes", {"query": "marker", "limit": 5}).observation["hits"]) == 5


def test_search_outcomes_returns_no_record_that_only_shares_a_direction_word():
    assert {"down", "up", "unchanged", "increased", "reduced", "expression"} <= GENERIC_OUTCOME_WORDS
    box = toolbox()
    # 28 outcomes of the mini atlas say "down" and one says "quorvex". Any-word matching fills the
    # list with four records that only say "down", at a reveal each.
    downs = mini_store().search_outcome_text("down")
    assert len(downs) > 20 and len(mini_store().search_outcome_text("quorvex down", limit=5)) == 5
    found = box.call("search_outcomes", {"query": "quorvex down", "limit": 5})
    assert rids_in(found.observation["hits"]) == [2] and found.log["charged"] == {"actions": 1, "reveals": 1}
    assert "warnings" not in found.observation and "dropped" not in found.observation
    # Records that hold every word come first, whatever the words are.
    both = outcome_hits("viability unchanged", "viability", limit=5)
    every = [hit.rid for hit in mini_store().search_outcome_text("viability unchanged", mode="all")]
    assert both[: len(every)] == every and 2 <= len(every) < 5
    assert (
        rids_in(box.call("search_outcomes", {"query": "viability unchanged", "limit": 5}).observation["hits"])
        == both
    )
    assert all(
        "viability" in outcome_text(rid) for rid in both
    )  # the rest hold the word that says something, not just "unchanged"
    # Words that say nothing by themselves: a record must hold all of them.
    only_generic = box.call("search_outcomes", {"query": "expression up", "limit": 5})
    assert only_generic.observation["hits"] == []
    assert len(box.call("search_outcomes", {"query": "up", "limit": 5}).observation["hits"]) == 5
    # ... and a stopword beside them does not stand in for a word that says something: three outcomes
    # say both "unchanged" and "fold", and six say "in".
    assert len(mini_store().search_outcome_text("in")) == 6
    stopword = box.call("search_outcomes", {"query": "unchanged in fold", "limit": 5})
    assert (
        rids_in(stopword.observation["hits"])
        == [50, 23, 20]
        == [hit.rid for hit in mini_store().search_outcome_text("unchanged fold", mode="all")]
    )
    # Nor does a function word, though hardly an outcome holds one: "again" is in one outcome (R5) and
    # "viability" in eight, and the search is about the viability.
    assert mini_store().outcome_word_counts(["again", "viability"]) == {"again": 1, "viability": 8}
    assert rids_in(
        box.call("search_outcomes", {"query": "viability again down", "limit": 5}).observation["hits"]
    ) == outcome_hits("viability again down", "viability", limit=5)
    assert box.call("search_outcomes", {"query": "what did they again report"}).observation["hits"] == []
    # The same under a filter, which is where filler used to come from.
    alpha = {"context_key": "ALPHA1"}
    filtered = box.call("search_outcomes", {"query": "quorvex unchanged", "filters": alpha, "limit": 5})
    assert (
        rids_in(filtered.observation["hits"])
        == [2]
        == outcome_hits("quorvex unchanged", "quorvex", filters=Filters(**alpha), limit=5)
    )


# The battery's outcome queries, and what each is read as: (the query with a name written in parts as
# one word, the word a record must hold to be listed without holding every word).
OUTCOME_QUERIES = {
    "ZX-17 in ALPHA-1 cells": ("zx17 alpha1 cells", "zx17"),  # four outcomes say ZX-17, eighteen ALPHA-1
    "GENEA knockout": ("GENEA knockout", "knockout"),  # no outcome says "knockout": nothing is found
    "macrophages infection": ("macrophages infection", "infection"),
    "cells": ("cells", None),
    "factor F9 delta T cells": ("factor F9 delta T cells", "factor"),
    "marker M3 down 40%; viability unchanged": ("marker M3 down 40 viability unchanged", "viability"),
    "quorvex plimsoll": ("quorvex plimsoll", "quorvex"),
    "tolerance lost": ("tolerance lost", "tolerance"),
    "omega syndrome model mice diet": ("omega syndrome model mice diet", "diet"),
    "theta neurons heat pulse": ("theta neurons heat pulse", "heat"),
    "marker M3 quorvex": ("marker M3 quorvex", "quorvex"),
    # "M9" is too short to be searched alone and joins the word after it: R7 and R56 say "M9 cleaved".
    "M9 cleaved down": ("M9 cleaved down", "m9 cleaved"),
    "marker M3 down": ("marker M3 down", None),
    "firing neurite": ("firing neurite", "neurite"),
}


def test_search_outcomes_lists_what_holds_every_word_then_what_holds_the_word_the_query_is_about():
    assert set(SEARCH_QUERIES) <= set(OUTCOME_QUERIES)
    store = mini_store()
    for query, (every_word, term) in OUTCOME_QUERIES.items():
        found = toolbox().view.outcome_term(query)
        assert (found and found.joined) == term, query
        for limit in (1, 3, 5):
            shown = toolbox().call("search_outcomes", {"query": query, "limit": limit}).observation["hits"]
            assert rids_in(shown) == outcome_hits(every_word, term, limit=limit), (query, limit)
        # Read from the outcome texts themselves: a hit holds the word the query is about, or it holds
        # every word of the query.
        every = {hit.rid for hit in store.search_outcome_text(every_word, mode="all")}
        for rid in rids_in(
            toolbox().call("search_outcomes", {"query": query, "limit": 5}).observation["hits"]
        ):
            said = re.sub(r"[\W_]+", "", outcome_text(rid))
            assert rid in every or term.replace(" ", "")[:5] in said, (query, rid)


def test_search_outcomes_takes_a_name_written_in_parts_as_one_term():
    box = toolbox()
    store = mini_store()

    def found(query: str, limit: int = 5) -> list[int]:
        return rids_in(box.call("search_outcomes", {"query": query, "limit": limit}).observation["hits"])

    # Two records end as "K2-primed" macrophages and one as "K2-infected" cells: three outcomes hold
    # "k2". Read as its separate words, the name finds the third as well, and whatever says "primed".
    assert store.outcome_word_counts(["k2", "k2primed", "k2infected"]) == {
        "k2": 3,
        "k2primed": 2,
        "k2infected": 1,
    }
    assert [hit.rid for hit in store.search_outcome_text("K2-primed plimsoll")] == [22, 49, 18, 25]
    assert found("K2-primed plimsoll") == found("K2-primed") == [22, 49]
    assert found("K2-infected marker") == [18] and found("k2 primed") == [22, 49]
    assert all("k2-primed" in outcome_text(rid) for rid in found("K2-primed down"))
    # The same in the pass that asks for every word: R5 says "ZX-17" and "tolerance" apart, R2 and R6
    # end as "ZX-17-tolerant" cells.
    assert [hit.rid for hit in store.search_outcome_text("ZX-17-tolerant", mode="all")] == [6, 2, 5]
    assert found("ZX-17-tolerant") == found("ZX-17-tolerant cells") == [6, 2]
    assert "zx-17-tolerant" not in outcome_text(5)
    # The other spellings of the name are found: the index files "re-entry" as "reentry" too.
    assert found("reentry") == found("re-entry") == found("Re-Entry up") == [8, 9]
    # A name written in parts whose parts are words is still every one of its words in the first pass
    # ("contact" and "inhibition" apart, R16; R17 and R41 say "contact inhibited").
    assert found("contact-inhibition lost") == [16]


def test_search_outcomes_never_lists_a_record_for_a_number_or_a_short_word():
    box = toolbox()
    store = mini_store()

    def found(query: str, limit: int = 5) -> list[int]:
        return rids_in(box.call("search_outcomes", {"query": query, "limit": limit}).observation["hits"])

    # Thirteen outcomes say "M3", four say "20", five "3-fold": none of them is what a query is about.
    assert store.outcome_word_counts(["m3", "20", "3fold", "quorvex"]) == {
        "m3": 13,
        "20": 4,
        "3fold": 5,
        "quorvex": 1,
    }
    for query in ("M3 quorvex", "20 quorvex", "3-fold quorvex", "quorvex 20%", "24 h quorvex", "quorvex 24h"):
        assert len(store.search_outcome_text(query)) > 1 or "24" in query, query
        assert found(query) == [2], query
    # With nothing else in the query, such a word is asked for like any other: every word must be held.
    assert found("M3", 3) == [hit.rid for hit in store.search_outcome_text("M3", limit=3)]
    assert found("M3 20") == [hit.rid for hit in store.search_outcome_text("M3 20", mode="all")] == [43]
    assert found("K2") == [22, 49, 18] and found("20 30 40") == []
    assert box.view.outcome_term("M3 20 up 3-fold 24h") is None


def test_search_outcomes_is_about_the_rarest_word_and_a_name_before_a_word(monkeypatch):
    box = toolbox()
    store = mini_store()

    def found(query: str, limit: int = 5) -> list[int]:
        return rids_in(box.call("search_outcomes", {"query": query, "limit": limit}).observation["hits"])

    def term(query: str) -> str | None:
        piece = box.view.outcome_term(query)
        return piece and piece.joined

    counts = store.outcome_word_counts(
        ["plimsoll", "viability", "neurite", "firing", "k2primed", "geneanull"]
    )
    assert counts == {"plimsoll": 1, "viability": 8, "neurite": 2, "firing": 4, "k2primed": 2, "geneanull": 4}
    # No record holds both words: the one in fewer outcomes is what the search is about, wherever it
    # stands in the query. The records that only hold the commoner word are not listed.
    assert term("viability plimsoll") == term("plimsoll viability") == "plimsoll"
    assert found("viability plimsoll") == found("plimsoll viability") == [25]
    assert term("firing neurite") == term("neurite firing up") == "neurite"
    assert found("firing neurite") == [53, 58] and len(store.search_outcome_text("firing neurite")) == 6
    # Two words in as many outcomes: the one written first.
    assert store.outcome_word_counts(["quorvex"]) == {"quorvex": 1}
    assert found("quorvex plimsoll") == [2] and found("plimsoll quorvex") == [25]
    # A word no outcome holds is the rarest there is: nothing is found, and that is the answer.
    assert term("viability zzzz") == "zzzz" and found("viability zzzz") == []
    # A piece written like a name comes before a word, although the word is in fewer outcomes ...
    assert term("K2-primed plimsoll") == "k2primed" and found("plimsoll K2-primed") == [22, 49]
    # ... unless the name is in more than one outcome in twenty (three of the sixty here): then it is
    # a word like any other. "GENEA-null" is in four.
    assert view._NAME_CEILING == 0.05
    assert term("GENEA-null plimsoll") == "plimsoll" and found("GENEA-null plimsoll") == [25]
    monkeypatch.setattr(view, "_NAME_CEILING", 0.1)
    assert term("GENEA-null plimsoll") == "geneanull" and found("GENEA-null plimsoll") == [47, 48, 43, 46]
    monkeypatch.setattr(view, "_NAME_CEILING", 0.0)
    assert term("K2-primed plimsoll") == "plimsoll"


def test_a_word_of_time_or_of_the_readout_is_never_what_an_outcome_search_is_about():
    never = [
        *("day", "days", "hour", "hours", "week", "weeks", "month", "months", "time", "times"),
        *("staining", "stained", "stains", "release", "released", "releasing", "production", "produced"),
        *("secretion", "secreted", "secretes", "happen", "happens", "happened", "treated"),
        *("positive", "negative"),
    ]
    assert set(never) <= GENERIC_OUTCOME_WORDS
    assert [piece.filler for piece in outcome_pieces(" ".join(never))] == [True] * len(never)
    box = toolbox()
    store = mini_store()
    # Five outcomes say "weeks" and eight "viability": by rarity alone the search was about the weeks,
    # and listed five records for the length of an experiment.
    counts = {word: len(store.search_outcome_text(word, mode="all")) for word in ("weeks", "viability")}
    assert counts == {"weeks": 5, "viability": 8}
    for query in ("viability 3 weeks", "weeks viability", "viability staining at week 3"):
        assert box.view.outcome_term(query).joined == "viability", query
    found = rids_in(
        box.call("search_outcomes", {"query": "viability 3 weeks", "limit": 5}).observation["hits"]
    )
    assert found == outcome_hits("viability 3 weeks", "viability", limit=5) and len(found) == 5
    assert all("viability" in outcome_text(rid) for rid in found)
    # With nothing else in the query there is no term: a record must hold every word.
    assert box.view.outcome_term("3 weeks") is None and box.view.outcome_term("released over time") is None
    assert rids_in(box.call("search_outcomes", {"query": "weeks", "limit": 5}).observation["hits"]) == [
        hit.rid for hit in store.search_outcome_text("weeks", mode="all")
    ]


def test_a_piece_above_the_ceiling_is_never_the_term_while_another_is_below_it():
    box = toolbox()
    words = ["viability", "liver", "expansion", "firing", "plimsoll", "neurite", "cleaved", "tolerance"]
    held = box.view._outcomes_holding(words)
    ceiling = view._NAME_CEILING * 60
    assert {word for word in words if held[word] > ceiling} == {"viability", "liver", "expansion", "firing"}
    for first in words:
        for second in words:
            term = box.view.outcome_term(f"{first}, {second}")
            assert held[term.joined] == min(held[first], held[second]), (first, second)
            if min(held[first], held[second]) <= ceiling:
                assert held[term.joined] <= ceiling, (first, second)
    # ... also when the piece above it is written like a name: "GENEA-null" is in four outcomes.
    assert box.view.outcome_term("GENEA-null, neurite").joined == "neurite"
    assert box.view.outcome_term("neurite, GENEA-null, viability").joined == "neurite"


def test_a_two_character_name_joins_the_word_after_it_as_one_phrase():
    def pieces(query: str) -> list[tuple[str, bool]]:
        return [(piece.joined, piece.phrase) for piece in outcome_pieces(query)]

    assert pieces("M2 polarization increased") == [("m2 polarization", True), ("increased", False)]
    for short in ("M1", "G1", "S6", "3D"):
        assert pieces(f"{short} arrest") == [(f"{short.lower()} arrest", True)], short
    (piece,) = outcome_pieces("(M2 polarization)")
    assert (piece.written, piece.words) == ("(M2 polarization)", ("m2", "polarization"))
    assert piece.spellings == ("m2 polarization",) and piece.phrase
    assert not piece.filler and not piece.generic and not piece.named
    # Across a blank only, and only a plain word: not a direction or readout word, not a name, not
    # another short piece; and nothing joins a number, a single letter or a word of two letters.
    apart = {
        "M2 markers": ["m2", "markers"],
        "M2 CD206": ["m2", "cd206"],
        "M2 IL-10": ["m2", "il10"],
        "M2, polarization": ["m2", "polarization"],
        "M2/polarization": ["m2", "polarization"],
        "M2 of polarization": ["m2", "polarization"],
        "polarization M2": ["polarization", "m2"],
        "M1 M2": ["m1", "m2"],
        "24 arrest": ["24", "arrest"],
        "T arrest": ["t", "arrest"],
        "IL arrest": ["il", "arrest"],
        "M-2 arrest": ["m2", "arrest"],
    }
    for query, joined in apart.items():
        assert pieces(query) == [(word, False) for word in joined], query
    assert pieces("M1/M2 polarization") == [("m1", False), ("m2 polarization", True)]
    assert pieces("M2 polarization and M2 markers") == [
        ("m2 polarization", True),
        ("m2", False),
        ("markers", False),
    ]
    # The pass that asks for every word reads the phrase as its words, as before.
    assert view._all_words_query(outcome_pieces("M2 polarization IL-6")) == "M2 polarization il6"

    box = toolbox()
    store = mini_store()

    def found(query: str, a_box: Toolbox = box) -> list[int]:
        return rids_in(a_box.call("search_outcomes", {"query": query, "limit": 5}).observation["hits"])

    # Three outcomes say "cleaved": R7 and R56 "marker M9 cleaved", R44 "cleaved marker M9". Read as
    # the word after "M9" the query was about any "cleaved"; it is about "M9 cleaved" now.
    assert {hit.rid for hit in store.search_outcome_text("cleaved", mode="all")} == {7, 44, 56}
    assert box.view._outcomes_holding(["m9 cleaved", "cleaved", "expansion"]) == {
        "m9 cleaved": 2,
        "cleaved": 3,
        "expansion": 6,
    }
    term = box.view.outcome_term("M9 cleaved expansion")
    assert (term.joined, term.phrase, term.written) == ("m9 cleaved", True, "M9 cleaved")
    assert found("M9 cleaved expansion") == [7, 56] == outcome_hits("zzzz", "m9 cleaved", limit=5)
    shown = box.call("search_outcomes", {"query": "M9 cleaved expansion"}).observation["hits"]
    assert all("M9 cleaved" in hit["outcome_snippet"] for hit in shown)
    # Under a filter and with a paper hidden the phrase is what a record must hold, and the count is
    # of visible outcomes.
    beta = {"cell_line_key": "BETA2"}
    filtered = box.call("search_outcomes", {"query": "M9 cleaved expansion", "filters": beta})
    assert rids_in(filtered.observation["hits"]) == [56]
    hiding = toolbox(profile_of(rules=("source_paper",)), TASK)
    assert hiding.view._outcomes_holding(["m9 cleaved"]) == {"m9 cleaved": 1}
    assert found("M9 cleaved expansion", hiding) == [56]
    # A phrase that no visible outcome writes is taken apart: the word stands alone, as it did.
    assert box.view._outcomes_holding(["m3 quorvex", "m2 regained"]) == {"m3 quorvex": 0, "m2 regained": 0}
    assert box.view.outcome_term("M3 quorvex").joined == "quorvex" and found("M3 quorvex") == [2]
    assert box.view.outcome_term("M2 regained expansion").joined == "regained"
    hiding_p8 = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-8", PAPER_SUFFIX[8]))
    assert found("M9 cleaved expansion", hiding_p8) == [7]
    hiding_both = View(mini_store(), profile_of(leakage={"end_state_experiments": "hide"}), TASK)
    assert hiding_both.outcome_term("M9 cleaved expansion").joined == "m9 cleaved"


def test_two_words_the_outcomes_write_as_one_expression_are_one_term(monkeypatch):
    def pairs(query: str) -> list[tuple[str, str]]:
        return [(first.joined, second.joined) for first, second in outcome_pairs(query)]

    # Which pieces of a query may be one expression: next to each other across a blank, each one word
    # that can be a term, the second a plain word.
    assert pairs("DNA damage increased") == [("dna", "damage")]
    assert pairs("cell cycle arrest staining") == [("cycle", "arrest")]
    assert pairs("tumour volume expansion") == [("tumour", "volume"), ("volume", "expansion")]
    assert pairs("growth rate expansion") == []  # "rate" is a readout word: no term, alone or in a pair
    for query in (
        "CD80 CD86",  # two names
        "phospho AKT",
        "apoptosis, proliferation",
        "apoptosis/proliferation",
        "cycle of arrest",
        "IL-6 secretion",
        "IL-6 arrest",  # a name written in parts is its own term
        "M2 polarization",  # joined already
        "arrest increased",
    ):
        assert pairs(query) == [], query

    box = toolbox()
    store = mini_store()

    def term(query: str) -> tuple[str, bool]:
        piece = box.view.outcome_term(query)
        return piece.joined, piece.phrase

    def found(query: str) -> list[int]:
        return rids_in(box.call("search_outcomes", {"query": query, "limit": 5}).observation["hits"])

    # Three outcomes say "tumour" and two "volume"; both of those say "tumour volume", R36 "no tumours
    # detected". Two of three is two thirds of the outcomes with the commoner word: one expression.
    assert box.view._outcomes_holding(["tumour", "volume", "tumour volume"]) == {
        "tumour": 3,
        "volume": 2,
        "tumour volume": 2,
    }
    assert {hit.rid for hit in store.search_outcome_text("tumour", mode="all")} == {34, 35, 36}
    assert term("tumour volume expansion") == ("tumour volume", True)
    assert found("tumour volume expansion") == [34, 35] == outcome_hits("zzzz", "tumour volume", limit=5)
    assert box.view.outcome_term("(Tumour volume), expansion").written == "(Tumour volume)"
    assert box.view.outcome_term("tumour volume expansion").alone is None  # "tumour" is no name
    # Each piece joins once, the earlier pair first; the phrase is then a piece like another.
    assert box.view._outcomes_holding(["organoid", "diameter", "organoid diameter"]) == {
        "organoid": 3,
        "diameter": 2,
        "organoid diameter": 2,
    }
    assert term("organoid diameter viability") == ("organoid diameter", True)
    assert term("organoid diameter plimsoll") == ("plimsoll", False)
    # A name still comes before it, and a phrase is no name.
    assert term("K2-primed tumour volume") == ("k2primed", False)
    # Two words that no outcome writes together stay two: the rarer one, as before.
    assert box.view._outcomes_holding(["neurite firing"]) == {"neurite firing": 0}
    assert term("neurite firing") == ("neurite", False) and found("neurite firing") == [53, 58]
    # ... and so do two that are together in too few of the outcomes that hold them. Liver is in four
    # outcomes and weight in one, "liver weight": a quarter of those with the commoner word.
    assert box.view._outcomes_holding(["liver", "weight", "liver weight"]) == {
        "liver": 4,
        "weight": 1,
        "liver weight": 1,
    }
    assert term("liver weight expansion") == ("liver weight", True)
    monkeypatch.setattr(view, "_PHRASE_SHARE", 0.26)
    assert term("liver weight expansion") == ("weight", False)
    assert found("liver weight expansion") == outcome_hits("liver weight expansion", "weight", limit=5)
    monkeypatch.setattr(view, "_PHRASE_SHARE", 0.25)
    assert term("liver weight expansion") == ("liver weight", True)


def test_a_phrase_is_held_where_the_text_writes_another_form_of_its_words():
    # The index matches a word by its stem, and the stems here are the index's own.
    built = sqlite3.connect(mini_store().path)
    (schema,) = built.execute("SELECT sql FROM sqlite_master WHERE name = 'fts_outcome'").fetchone()
    built.close()
    assert view._TEXT_INDEX in schema and "porter" in view._TEXT_INDEX
    assert view.index_stems(["polarization", "polarized", "polarizing", "polarised", "M2", ""]) == {
        "polarization": ("polar",),
        "polarized": ("polar",),
        "polarizing": ("polar",),
        "polarised": ("polaris",),
        "M2": ("m2",),
        "": (),
    }
    # So a phrase is held where its words stand next to each other in any form of theirs. Looked for
    # by the first letters of "polarization", "M2-polarized" was no holder of "M2 polarization".
    place = view.phrase_place(("m2", "polarization"))

    def held(text: str) -> bool:
        return place(text) is not None

    for text in ("M2-polarized macrophages", "more M2 polarized cells", "M2 polarization", "M-2 polarizing"):
        assert held(text), text
    for text in ("M2 macrophage polarization", "CM2 polarized", "M2 and polarized", "M12-polarized"):
        assert not held(text), text
    assert not held("M2 polarised")  # another stem for the index, which does not find it either
    assert view.phrase_place(("m2", "polarized"))("more M2 polarization of macrophages") == 5
    assert view.phrase_place(("cycle", "arrest"))("cell-cycle arrested in G1") == 5
    assert view.phrase_place(("cycle", "arrest"))("a cycle, cycling arrests") == 9  # every place is tried
    assert view.phrase_place(("dna", "damage"))("DNA-damaging agents; DNA damage") == 0  # the first
    assert view.phrase_place(("dna", "damage"))("cDNA damage") is None and not held("")
    # The snippet of such a hit is placed where the text writes the phrase in its other form.
    outcome = an_outcome("no change in M2 markers; " * 9 + "more M2-polarized macrophages", "macrophages")
    pieces = outcome_pieces("M2 polarization increased")
    assert tools._places(outcome.delta, pieces[:1]) == [outcome.delta.index("M2-polarized")]
    assert "M2-polarized" in tools._outcome_snippet(outcome, pieces, pieces[0])[1]

    box = toolbox()
    store = mini_store()

    def found(query: str, filters: dict[str, str] | None = None) -> list[int]:
        arguments = {"query": query, "limit": 5} | ({"filters": filters} if filters else {})
        return rids_in(box.call("search_outcomes", arguments).observation["hits"])

    # On the mini atlas: R7 and R56 say "marker M9 cleaved", R44 "cleaved marker M9". The index takes
    # "cleaving" for the same word, and so does the phrase.
    assert {hit.rid for hit in store.search_outcome_text("cleaving", mode="all")} == {7, 44, 56}
    assert box.view._outcomes_holding(["m9 cleaving", "m9 cleaved", "m9 cleave"]) == {
        "m9 cleaving": 2,
        "m9 cleaved": 2,
        "m9 cleave": 2,
    }
    term = box.view.outcome_term("M9 cleaving expansion")
    assert (term.joined, term.phrase) == ("m9 cleaving", True)
    assert found("M9 cleaving expansion") == [7, 56] == found("M9 cleaved expansion")
    assert found("M9 cleaving increased", {"cell_line_key": "BETA2"}) == [56]
    # ... and the first word of a pair as much as the last.
    assert box.view._outcomes_holding(["tumours volume", "organoids diameters"]) == {
        "tumours volume": 2,
        "organoids diameters": 2,
    }
    assert found("tumours volume expansion") == [34, 35]


def test_a_name_that_opens_an_expression_keeps_its_other_holders(monkeypatch):
    box = toolbox()

    def found(query: str, limit: int = 5, filters: dict[str, str] | None = None) -> list[int]:
        arguments = {"query": query, "limit": limit} | ({"filters": filters} if filters else {})
        return rids_in(box.call("search_outcomes", arguments).observation["hits"])

    # "tumour volume" is one expression of the mini atlas (R34, R35); R36 says "no tumours detected".
    # Written like any word, the search is about the expression and R36 is not listed.
    assert found("tumour volume expansion") == [34, 35]
    # Written like a name (and in no more outcomes than a name may be), the name keeps every record
    # it had when it was searched alone: those that hold the phrase first, then the others.
    assert outcome_pieces("TUMOUR volume")[0].named and not outcome_pieces("tumour volume")[0].named
    term = box.view.outcome_term("TUMOUR volume expansion")
    assert (term.joined, term.phrase, term.written) == ("tumour volume", True, "TUMOUR volume")
    assert term.alone == QueryPiece("TUMOUR", ("tumour",)) and not term.named
    assert found("TUMOUR volume expansion") == [34, 35, 36]
    alone = found("TUMOUR expansion")
    assert alone == outcome_hits("TUMOUR expansion", "tumour", limit=5) and set(alone) == {34, 35, 36}
    assert alone != [34, 35, 36]  # by the name alone R36 came first: the phrase's records lead now
    # Up to the limit, under a filter, and with the question's own paper hidden.
    assert found("TUMOUR volume expansion", limit=2) == [34, 35]
    assert found("TUMOUR volume expansion", limit=3) == [34, 35, 36]
    assert found("TUMOUR volume", filters={"cell_line_key": "BETA2"}) == [34, 35, 36]
    hiding_p4 = toolbox(profile_of(rules=("source_paper",)), TaskRef("task-4", PAPER_SUFFIX[4]))
    # (No visible outcome holds the name then: the name alone is the term, and nothing is found.)
    term = hiding_p4.view.outcome_term("TUMOUR volume expansion")
    assert (term.joined, term.phrase, term.alone) == ("tumour", False, None)
    assert hiding_p4.call("search_outcomes", {"query": "TUMOUR volume expansion"}).observation["hits"] == []
    # The snippet of a record that holds the name only is placed on the name.
    shown = box.call("search_outcomes", {"query": "TUMOUR volume expansion", "limit": 5}).observation["hits"]
    assert ["tumour" in hit["outcome_snippet"].lower() for hit in shown] == [True, True, True]
    assert "tumours detected" in shown[2]["outcome_snippet"]
    # A molecule written in capitals is no marker: "DNA damage" stays the expression alone.
    assert {"dna", "rna"} == view._NO_MARKER
    monkeypatch.setattr(view, "_NO_MARKER", frozenset({"tumour"}))
    term = box.view.outcome_term("TUMOUR volume expansion")
    assert (term.joined, term.alone) == ("tumour volume", None)
    assert found("TUMOUR volume expansion") == [34, 35]
    monkeypatch.undo()

    # Among several names the one chosen is chosen by its own count, as if the pair were not joined:
    # the name in three outcomes before the one in eight, although the phrase is in two.
    monkeypatch.setattr(view, "_NAME_CEILING", 0.2)
    counts = box.view._outcomes_holding(["tumour", "viability", "tumour volume"])
    assert counts == {"tumour": 3, "viability": 8, "tumour volume": 2}
    for query in ("TUMOUR volume VIABILITY", "VIABILITY, TUMOUR volume"):
        term = box.view.outcome_term(query)
        assert (term.joined, term.alone.joined) == ("tumour volume", "tumour"), query
    assert box.view.outcome_term("TUMOUR volume K2-primed").joined == "k2primed"  # in two outcomes
    # A name above the ceiling is no name: the pair is one piece like any other, without `alone`.
    monkeypatch.setattr(view, "_NAME_CEILING", 0.04)
    term = box.view.outcome_term("TUMOUR volume expansion")
    assert (term.joined, term.alone) == ("tumour volume", None)
    assert found("TUMOUR volume expansion") == [34, 35]


def test_the_snippet_of_a_record_listed_for_the_name_alone_shows_the_name():
    # A search about a name that opens an expression lists the records that hold the name some other
    # way after those that hold the phrase. The reviewer's record R9329: what changed says
    # "inflammasome" and not the name, which stands in the end state only.
    name = QueryPiece("NLRP3", ("nlrp3",))
    term = QueryPiece("NLRP3 inflammasome", ("nlrp3", "inflammasome"), phrase=True, alone=name)
    pieces = outcome_pieces("NLRP3 inflammasome reduced")
    outcome = an_outcome(
        "Failed to induce the inflammasome-activated state; cells remained LPS-primed; " + "no change; " * 30,
        "LPS-primed macrophage, NLRP3 low",
        "Macrophage after priming, with reduced NLRP3 and no ASC specks.",
    )
    assert tools._places(outcome.delta, [term]) == [] and tools._places(outcome.delta, [name]) == []
    assert tools._places(outcome.delta, [term], apart=True) == [outcome.delta.index("inflammasome")]
    part, snippet = tools._outcome_snippet(outcome, pieces, term)
    assert (part, snippet) == ("ending_cell_state", "LPS-primed macrophage, NLRP3 low")
    # The phrase still decides before the name where a field writes it ...
    written = an_outcome("NLRP3 up; " + "no change; " * 30, "x", "primed, then NLRP3-inflammasome assembly")
    assert tools._outcome_snippet(written, pieces, term)[0] == "end_state_description"
    # ... and a name written in parts is found whole before any part of it or of the phrase.
    parts = QueryPiece("IL-1β", ("il", "1β"))
    release = QueryPiece("IL-1β release", ("il", "1β", "release"), phrase=True, alone=parts)
    apart = an_outcome("release of IL-18 and of the 1β form unchanged", "IL1B-high monocyte")
    assert tools._outcome_snippet(apart, outcome_pieces("IL-1β release"), release)[0] == "ending_cell_state"
    # Without `alone` nothing changed: the term, whole and then in its words, before the other pieces.
    plain = QueryPiece("cycle arrest", ("cycle", "arrest"), phrase=True)
    pieces = outcome_pieces("cycle arrest in fibroblasts")
    whole = an_outcome("growth arrest in most cells", "cycle-arrested fibroblast")
    assert tools._outcome_snippet(whole, pieces, plain)[0] == "ending_cell_state"
    assert (
        tools._outcome_snippet(an_outcome("arrest of growth", "resting fibroblast"), pieces, plain)[0]
        == "delta"
    )


def test_the_work_of_one_outcome_search_is_bounded(monkeypatch):
    # Two forms of one word are no pair that could be an expression: every record that holds the one
    # holds the other, and all of them would be read to find that none writes "tumour tumours".
    def pairs(query: str) -> list[tuple[str, str]]:
        return [(first.joined, second.joined) for first, second in outcome_pairs(query)]

    assert view.index_stems(["tumour", "tumours"]) == {"tumour": ("tumour",), "tumours": ("tumour",)}
    assert pairs("tumour tumours volume") == [("tumours", "volume")]
    assert pairs("volume tumour tumoured") == [("volume", "tumour")]
    assert pairs("tumour volume") == [("tumour", "volume")]

    # Of the pairs that could be an expression only the first _MAX_PAIRS are counted.
    assert (view._MAX_PAIRS, view._READ_AT_ONCE) == (8, 250)
    query = "tumour volume organoid diameter neurite length liver weight"
    counted: list[str] = []
    count = View._written_together

    def counting(self: View, phrase: str, needed: float) -> int:
        counted.append(phrase)
        return count(self, phrase, needed)

    monkeypatch.setattr(View, "_written_together", counting)
    assert toolbox().view.outcome_term(query).joined == "liver weight"
    assert counted == ["tumour volume", "organoid diameter", "neurite length", "liver weight"]
    counted.clear()
    monkeypatch.setattr(view, "_MAX_PAIRS", 3)
    term = toolbox().view.outcome_term(query)
    assert (term.joined, term.phrase) == ("weight", False)  # the fourth pair stays two words
    assert counted == ["tumour volume", "organoid diameter", "neurite length"]
    monkeypatch.undo()

    # A count stops reading once the phrase cannot reach the share it needs.
    store = Traced(mini_store())
    box = toolbox(store=store)
    both = len(store.search_outcome_text("m3 viability", mode="all"))
    assert both == 6 and box.view._holders("m3 viability") == []  # 6 hold both words, none together
    monkeypatch.setattr(view, "_READ_AT_ONCE", 1)
    for needed, read in ((0, 6), (1, 6), (4, 3), (6, 1), (7, 0)):
        store.called.clear()
        assert box.view._holders("m3 viability", needed=needed) == []
        assert store.called.count("outcomes") == read, needed
    # Either way the answer says the same: fewer than needed, or the whole count, which is kept.
    assert box.view._written_together("m3 viability", 4) < 4
    assert "m3 viability" not in box.view._visible_holding
    store.called.clear()
    assert box.view._written_together("m3 viability", 5) < 5  # known to fall short of 4: nothing is read
    assert store.called == []
    assert box.view._written_together("tumour volume", 2) == 2 == box.view._visible_holding["tumour volume"]
    assert [hit.rid for hit in box.view._holders("tumour volume", needed=2)] == [34, 35]
    monkeypatch.undo()

    # No query of the mini atlas reads differently with the bound than without it.
    queries = [
        "tumour volume expansion",
        "TUMOUR volume VIABILITY",
        "organoid diameter down, neurite length up",
        "firing rate and growth rate",
        "M9 cleaving expansion",
        "viability expansion marker M3",
        query,
    ]
    bounded = [
        (toolbox().view.outcome_term(text), toolbox().view.search_outcomes(text, limit=5)) for text in queries
    ]
    monkeypatch.setattr(view, "_MAX_PAIRS", 10**6)
    monkeypatch.setattr(View, "_written_together", lambda self, phrase, _: len(self._holders(phrase)))
    assert bounded == [
        (toolbox().view.outcome_term(text), toolbox().view.search_outcomes(text, limit=5)) for text in queries
    ]


def test_the_stemmer_table_is_left_clean_by_a_call_that_raises():
    # SQLite cannot take a lone surrogate. The words of the call that came before it in the list were
    # in the table already, and the next call read them as stems of its own first words.
    with pytest.raises(UnicodeEncodeError):
        view.index_stems(["qqzza", "\ud800x"])
    assert "qqzza" not in view._STEMS and "\ud800x" not in view._STEMS
    assert view.index_stems(["qqzzb", "polarized"]) == {"qqzzb": ("qqzzb",), "polarized": ("polar",)}
    assert view._STEMS["qqzzb"] == ("qqzzb",)
    assert view.index_stems(["qqzza"]) == {"qqzza": ("qqzza",)}
    # Nothing is left in the table after a call that went well either.
    (rows,) = view._STEMMER.table.execute("SELECT count(*) FROM stem").fetchone()
    assert rows == 0


def test_a_listed_form_of_a_time_or_readout_word_is_filler_as_it_is_written():
    forms = [
        *("treatments", "timing", "timed", "time-dependent", "time-course", "day-7", "day7", "week-2"),
        *("daily", "weekly", "wks", "pre-treated", "pretreated", "co-treated", "post-treatment"),
        *("vehicle-treated", "stainings", "immunostaining", "negatively"),
        *("earlier", "later", "onset", "duration", "overnight", "monthly", "hourly", "assay", "assays"),
        *("rate", "rates", "vitro", "vivo", "dose-dependent", "Day-7", "TIMING", "positively", "doses"),
        *("week2", "wk2", "hr24", "month-3", "7-day", "48-hour", "pretreatment", "Time-Dependent"),
    ]
    for form in forms:
        (piece,) = outcome_pieces(form)
        assert piece.filler, form
        # ... and so never the term, never taken for a name, never half of an expression.
        assert outcome_pairs(f"apoptosis {form}") == outcome_pairs(f"{form} apoptosis") == [], form
    # A piece with a number in it is filler without being a listed word.
    assert not outcome_pieces("day-7")[0].generic and outcome_pieces("time-dependent")[0].generic
    # Only what is listed: not a word that holds a listed one, not a name beside a number.
    for kept in ("lifetime", "overproduction", "lateral", "doubling", "CO2", "MIN6", "IL-6", "T-cell"):
        (piece,) = outcome_pieces(kept)
        assert not piece.filler, kept
    for kept in ("CD8-positive", "5-FU", "day-old", "time-lapse", "S6", "apoptosis"):
        assert not outcome_pieces(kept)[0].generic, kept
    assert {"earlier", "onset", "duration", "overnight", "daily", "weekly", "monthly", "hourly"} <= (
        GENERIC_OUTCOME_WORDS
    )
    assert {"assay", "rate", "vitro", "vivo", "later", "dose", "dependent"} <= GENERIC_OUTCOME_WORDS

    box = toolbox()
    # No outcome of the mini atlas says "timing" or "treatments". Taken for the rarest word of the
    # query, each made the search about itself, and the search found nothing.
    for query in ("viability timing", "treatments viability", "viability day-7", "time-dependent viability"):
        assert box.view.outcome_term(query).joined == "viability", query
        hits = box.call("search_outcomes", {"query": query, "limit": 5}).observation["hits"]
        assert rids_in(hits) == outcome_hits(query, "viability", limit=5) and len(hits) == 5, query
    assert box.view.outcome_term("timing of the treatments, day-7 overnight") is None


def test_a_name_is_never_filler():
    def first_piece(text: str) -> QueryPiece:
        return outcome_pieces(f"{text} expression increased")[0]

    # One letter and a number is a name (a lncRNA, cell lines, a histone variant, an MHC gene), not an
    # hour or a day; "H3.3" is the parts "h3" and "3".
    for name in ("H19", "H1299", "H358", "H3.3", "H3.1", "H2-D1", "D3-induced", "D14", "h24", "d7-induced"):
        piece = first_piece(name)
        assert not piece.filler and not piece.generic, name
    assert view._TIME_POINT.fullmatch("day7") and view._TIME_POINT.fullmatch("hr24")
    assert not view._TIME_POINT.fullmatch("h24") and not view._TIME_POINT.fullmatch("d3")
    # A part written in capitals is no listed word and no unit of time: a compound, nitric oxide,
    # homologous recombination, an antibody clone, a cell line.
    for name in (
        "VS-6063",
        "PRE-084",
        "NO-producing",
        "HR-dependent",
        "HRS-3",
        "hRS7",
        "UP-007",
        "CO-treated",
    ):
        assert not first_piece(name).filler, name
    for word in ("pre-treated", "hr-24", "hrs-3", "hrs7", "up-regulated"):
        assert first_piece(word).filler, word
    assert view._in_capitals("VS") and view._in_capitals("D3") and view._in_capitals("PrE")
    assert not view._in_capitals("Day") and not view._in_capitals("7") and not view._in_capitals("N")
    # ... unless the whole query is in capitals, where a capital tells nothing.
    assert [piece.filler for piece in outcome_pieces("MIGRATION DAY-7 TIME-DEPENDENT")] == [False, True, True]
    assert [piece.filler for piece in outcome_pieces("migration DAY-7 TIME-DEPENDENT")] == [False] * 3
    # A hyphenated piece of listed words that is not written out is no filler in either case.
    assert not outcome_pieces("NO-PRODUCING")[0].filler and not outcome_pieces("NO-producing")[0].filler
    assert outcome_pieces("PRE-TREATED")[0].filler and not outcome_pieces("PRE-treated cells")[0].filler
    # By itself a listed word is one in any case, as before ("DAYS", "Timing"); only the four that
    # stand before a listed word are names when they are written in capitals.
    assert first_piece("DAYS").generic and first_piece("Timing").generic and first_piece("RATE").generic
    assert first_piece("pre").generic and first_piece("Post").generic and first_piece("non").generic
    assert not first_piece("PrE").filler and not first_piece("POST").filler and not first_piece("NON").filler
    assert outcome_pieces("PRE")[0].generic  # the whole query in capitals
    # A number counts beside a word of time only: a 16-cell embryo, caspase 3-positive cells and
    # compound 991 are things a search can be about.
    for name in ("16-cell", "3-positive", "991-treated", "13-inhibited", "level-1", "post-10", "pre-084"):
        assert not outcome_pieces(name)[0].filler, name
    for time in ("day-7", "7-day", "day7-14", "17-minute", "post-day-2", "72h+48h", "24-h", "10-fold"):
        assert outcome_pieces(time)[0].filler, time
    # A listed word is looked up as it is written. By the index's stem these were forms of "positive",
    # "production", "dependent", "time" and "dose", and "DAI" (a disease score) a form of "day".
    stems = view.index_stems(["position", "positive", "dai", "day"])
    assert stems["position"] == stems["positive"] and stems["dai"] == stems["day"]
    for word in ("position", "product", "products", "productive", "dependence", "dependency"):
        assert not outcome_pieces(word)[0].filler, word
    for word in ("timely", "DAI", "dai", "producer"):
        assert not outcome_pieces(f"{word} increased")[0].filler, word
    assert not {"position", "product", "dependence", "dai"} & GENERIC_OUTCOME_WORDS

    # So such a name is what a search is about again, and never dropped for the word beside it.
    box = toolbox()
    for query in ("H19 viability", "viability H3.3", "VS-6063 viability reduced", "viability position"):
        assert box.view.outcome_term(query).joined != "viability", query
    assert box.view.outcome_term("K2-primed viability").joined == "k2primed"
    assert outcome_pairs("H19 expansion") == [
        (QueryPiece("H19", ("h19",)), QueryPiece("expansion", ("expansion",)))
    ]


def test_a_hyphenated_piece_of_listed_words_is_filler_only_when_it_is_written_out_or_tells_a_time():
    def first_piece(text: str) -> QueryPiece:
        return outcome_pieces(f"{text} apoptosis")[0]

    # Every part is a listed direction, readout or function word, and a search can still be about it:
    # a contact, a way of cell death, a population, a gel.
    for term in (
        "cell-cell",
        "activation-induced",
        "activity-dependent",
        "high-frequency",
        "double-negative",
        "double-positive",
        "co-expression",
        "co-expressing",
        "non-reducing",
        "over-expression",
        "co-stimulated",
        "co-staining",
    ):
        piece = first_piece(term)
        assert not piece.filler and not piece.generic, term
    # Not written out and no unit of time in it, so an ordinary piece like any other ("Vs" is a compound).
    for term in ("vs-treated", "lower-level", "time-depending", "no-go"):
        assert not first_piece(term).filler, term
    # Written out in `_HYPHENATED_FILLER`: when, beside what, how much. Each entry takes effect, in lower
    # case and with a capital that opens a part.
    for words in sorted(view._HYPHENATED_FILLER):
        for form in ("-".join(words), "-".join(word.capitalize() for word in words)):
            piece = first_piece(form)
            assert piece.generic and piece.filler, form
    for form in (
        "time-dependent",
        "dose-dependently",
        "over-time",
        "vehicle-treated",
        "mock-treated",
        "post-treatment",
        "positive-control",
        "low-dose",
        "high-level",
        "fold-change",
        "no-effect",
        "non-significant",
    ):
        assert tuple(form.split("-")) in view._HYPHENATED_FILLER, form
    # A unit of time in it, with listed words, numbers and measures around it.
    for form in ("per-day", "day-7", "7-day", "post-day-2"):
        assert first_piece(form).filler, form
    assert first_piece("per-day").generic
    # Nothing but numbers and measures.
    assert first_piece("24-48h").filler
    # A number beside a listed word that tells no time can be a name.
    assert not first_piece("16-cell").filler and not first_piece("3-positive").filler
    # The forms of "depend", "assay" and "dose" are words about how, as the listed ones are.
    for word in ("depending", "depends", "depend", "depended", "assayed", "dosing", "dosed"):
        assert first_piece(word).generic, word
    for word in ("dependence", "dependency", "position", "product", "producer", "secretory"):
        assert not first_piece(word).generic, word

    # So a search is about such a term and not about the plain word beside it; a written-out form
    # leaves the plain word as what the search is about.
    box = toolbox()
    for query in ("cell-cell viability", "viability activation-induced", "double-negative viability"):
        assert box.view.outcome_term(query).joined != "viability", query
    for query in ("fold-change viability", "viability over-time", "non-significant viability low-dose"):
        assert box.view.outcome_term(query).joined == "viability", query


def test_an_outcome_query_is_cut_into_pieces_that_say_what_they_are():
    def pieces(query: str) -> list[tuple[str, ...]]:
        return [piece.words for piece in outcome_pieces(query)]

    assert pieces("PD-L1 expression increased") == [("pd", "l1"), ("expression",), ("increased",)]
    # Cut at blanks and at "/", "," and ";"; a stopword is left out; each piece once.
    assert pieces("IL-6/IL-10, TNF-α; and the IL-6 of il-6") == [("il", "6"), ("il", "10"), ("tnf", "α")]
    assert pieces("(Ki-67+) cells: p-STAT3.") == [("ki", "67"), ("cells",), ("p", "stat3")]
    # More than four parts are no name: the words one by one.
    assert pieces("a-b-c-d-e-f") == [("b",), ("c",), ("d",), ("e",), ("f",)]
    assert pieces("") == pieces(" / , ;") == []
    # The spellings a piece is searched under are each one word.
    assert QueryPiece("PD-L1", ("pd", "l1")).spellings == ("pdl1",)
    assert QueryPiece("TNF-α", ("tnf", "α")).spellings == ("tnfα", "tnfa", "tnfalpha")
    assert QueryPiece("tnf-alpha", ("tnf", "alpha")).spellings == ("tnfalpha", "tnfa", "tnfα")
    assert QueryPiece("IL-1β", ("il", "1β")).spellings == ("il1β", "il1b", "il1beta")
    assert QueryPiece("apoptosis", ("apoptosis",)).spellings == ("apoptosis",)
    by_text = {
        piece.written: piece
        for piece in outcome_pieces(
            "IL6 mTOR FOXP3 TNF-α tnf-alpha c-Myc p53 Apoptosis apoptosis dose-dependent E-cadherin "
            "up-regulated increased had M2 7 24h 10μM 2-fold 0.5 5-FU T-cell mRNA"
        )
    }
    named = {text for text, piece in by_text.items() if piece.named}
    filler = {text for text, piece in by_text.items() if piece.filler}
    generic = {text for text, piece in by_text.items() if piece.generic}
    # Written like a name: a digit, a capital after the first letter, a Greek letter (also spelled out).
    assert named == {
        "IL6", "mTOR", "FOXP3", "TNF-α", "tnf-alpha", "c-Myc", "p53", "M2", "7", "24h", "10μM", "2-fold",
        "0.5", "5-FU", "mRNA",
    }  # fmt: skip
    # Never what a query is about: direction, readout, time and function words, numbers, measures, 1-2
    # letters.
    assert generic == {"dose-dependent", "up-regulated", "increased", "had"}
    assert filler == generic | {"M2", "7", "24h", "10μM", "2-fold", "0.5"}
    assert not by_text["5-FU"].filler and not by_text["T-cell"].filler and not by_text["mRNA"].filler
    assert {
        "had",
        "which",
        "markedly",
        "percentage",
        "rose",
        "abolished",
        "diminishes",
    } <= GENERIC_OUTCOME_WORDS
    assert not {"protein", "apoptosis", "mrna", "proliferation", "migration"} & GENERIC_OUTCOME_WORDS


def test_a_search_outcomes_snippet_is_cut_from_the_part_of_the_outcome_that_matched():
    box = toolbox()
    store = mini_store()
    outcome = store.outcomes([5])[5]
    # "resensitized" is the end state of R5 and "respond" is in its description; its delta has neither.
    assert "resensitized" not in outcome.delta and "respond" not in outcome.ending_cell_state
    (by_state,) = box.call("search_outcomes", {"query": "resensitized"}).observation["hits"]
    assert (by_state["record"], by_state["snippet_of"]) == ("R5", "ending_cell_state")
    assert by_state["outcome_snippet"] == outcome.ending_cell_state
    assert list(by_state) == [*RECORD_CARD_KEYS, "revealed", "outcome_snippet", "snippet_of"]
    (by_text,) = box.call("search_outcomes", {"query": "respond again"}).observation["hits"]
    assert (by_text["snippet_of"], by_text["outcome_snippet"]) == ("end_state_description", outcome.end_text)
    # What changed is the part shown when it holds a word of the query, and then the part is not named.
    (by_delta,) = box.call("search_outcomes", {"query": "tolerance lost", "limit": 1}).observation["hits"]
    assert by_delta["outcome_snippet"] == outcome.delta and "snippet_of" not in by_delta
    # A word that says something decides before a direction word does: "down" is in the delta of R38,
    # "shrunken" only in its end state.
    (mixed,) = box.call("search_outcomes", {"query": "shrunken down", "limit": 1}).observation["hits"]
    assert (mixed["record"], mixed["snippet_of"]) == ("R38", "ending_cell_state")
    assert "down" in store.outcomes([38])[38].delta
    # The word the search is about decides before another word of the query does: "viability" is in the
    # delta of R56, the line's name only in its end state.
    (about,) = box.call("search_outcomes", {"query": "viability in BETA-2 cells", "limit": 1}).observation[
        "hits"
    ]
    assert about["record"] == "R56" and "snippet_of" not in about and "viability" in about["outcome_snippet"]
    assert "beta-2" not in store.outcomes([56])[56].delta.lower()
    # ... also when that word is in a later part: R2 ends as "ZX-17-tolerant" cells, which is what this
    # search is about, and what changed in it says "proliferation".
    tolerant = box.call("search_outcomes", {"query": "ZX-17-tolerant proliferation"}).observation["hits"]
    assert [(hit["record"], hit.get("snippet_of")) for hit in tolerant][0] == ("R2", "ending_cell_state")
    assert "proliferation" in store.outcomes([2])[2].delta


def an_outcome(delta: str, end_state: str = "", description: str = "") -> Outcome:
    return Outcome(
        rid=1, delta=delta, ending_cell_state=end_state, end_text=description, end_key="", end_eid=None
    )


def test_a_snippet_is_placed_on_the_name_not_on_letters_of_it_inside_another_word():
    # The reviewer's record: "l1" stands inside "IL10" in what changed, the name only in the description.
    outcome = an_outcome(
        "increased GDF15-TGFBR2 interactions; " * 8 + "reduced IL6/IL10/CSF ligand-receptor networks",
        "IFNγ-unresponsive macrophage",
        "IFNγ-unresponsive macrophage: PD-L1-deficient macrophage with reduced SPI1.",
    )
    pieces = outcome_pieces("PD-L1 expression increased")
    name = pieces[:1]
    assert "l1" in outcome.delta.lower() and len(outcome.delta) > 200
    assert tools._places(outcome.delta, name) == tools._places(outcome.delta, name, apart=True) == []
    assert tools._places(outcome.end_text, name) == [outcome.end_text.index("PD-L1")]
    part, snippet = tools._outcome_snippet(outcome, pieces, name[0])
    assert part == "end_state_description" and "PD-L1" in snippet
    # ... and without being told what the search is about: the name before the direction word.
    assert tools._outcome_snippet(outcome, pieces)[0] == "end_state_description"
    # The whole name in a later part comes before a word of it in an earlier one ...
    apart = an_outcome(
        "reduced PD-1 on T cells", "exhausted T cell", "T cell: PD-L1 high on the tumour side."
    )
    assert tools._places(apart.delta, name) == [] and tools._places(apart.delta, name, apart=True) == [8]
    assert tools._outcome_snippet(apart, pieces, name[0])[0] == "end_state_description"
    # ... and where the name is written whole nowhere, its words apart place the snippet.
    spread = an_outcome("no change in viability; " * 12 + "the ligand L1 of PD rose", "treated cells")
    assert tools._outcome_snippet(spread, pieces, name[0]) == ("delta", "…" + spread.delta[-198:])
    assert "ligand L1 of PD" in tools._outcome_snippet(spread, outcome_pieces("PD-L1"))[1]
    # A name too short to search by is still shown before a direction word is.
    short = an_outcome("expression up 2-fold", "M1 macrophage", "M1 macrophage: as described.")
    assert tools._outcome_snippet(short, outcome_pieces("M1 up")) == ("ending_cell_state", "M1 macrophage")
    assert tools._outcome_snippet(short, outcome_pieces("up")) == ("delta", "expression up 2-fold")
    assert tools._outcome_snippet(short, outcome_pieces("zzzz")) == ("delta", "expression up 2-fold")

    def places(query: str, text: str, **how: bool) -> list[int]:
        return tools._places(text, outcome_pieces(query), **how)

    # From the start of a word, and for a short word or one with a digit to the end of it.
    for text in ("IL10 up", "ILT3 up", "IL-6R up", "ANVIL 6 up", "IL-60"):
        assert places("IL-6", text) == [], text
    for text in ("IL-6 up", "il6+", "(IL 6)", "IL‑6,", "IL_6", "more IL-6-driven"):
        assert len(places("IL-6", text)) == 1, text
    assert places("il", "IL10 and ILT3") == [] and places("il", "the IL family") == [4]
    assert places("p53", "TP53 and p53-null") == [9] and places("MYC", "MYCN; c-MYC") == [8]
    # A longer word is found by its start, as the index matches stems.
    assert places("cells", "the cell; excellent") == [4] and places(
        "senescence", "presenescent senescent"
    ) == [13]
    # The words of a name next to each other before any of them apart.
    assert places("PD-L1", "L1CAM, then PD alone") == []
    assert places("PD-L1", "L1 and PD alone", apart=True) == [7, 0]
    assert places("Cyclin D1", "cyclin D1; cyclin E") == [0, 7]  # two pieces: a blank is between them
    # A Greek letter, its name and the letter gene symbols use stand for each other inside a name.
    for text in ("TNF-α", "TNFα", "tnf-alpha", "TNF alpha", "TNFA", "TNF-a"):
        assert places("TNF-α", text) == places("tnf-alpha", text) == [0], text
    assert places("TNF-α", "TNFAIP3") == [] and places("IFN-γ", "ifng up") == [0]
    assert places("gamma", "γ chain") == places("γ", "the gamma chain"[4:]) == [0]
    assert places("gamma", "5 g of it") == []  # the letter by itself is no part of a name
    # In the action: a name in the end state is shown although a letter pair of it is in what changed.
    assert tools._snippet("a" * 150 + " marker " + "b" * 150, 151).startswith("…") is True


def test_a_snippet_finds_a_name_the_text_cuts_where_the_query_does_not():
    # The index files "pdl1" for "PD-L1", so the query "PDL1" finds that outcome: the snippet has to
    # show it. And the reverse, a name the query writes in parts and the text in one, or cut elsewhere.
    before = "no change in viability; " * 12
    cases = [
        ("PDL1 increased", "PD-L1"),
        ("MMP9 secretion", "MMP-9"),
        ("Ecadherin lost", "E-cadherin"),
        ("cMyc", "c-Myc"),
        ("IL17A", "IL-17A"),
        ("HLADR", "HLA-DR"),
        ("NFκB activity", "NF-κB"),
        ("C57BL6", "C57BL/6"),
        ("IL-1β release", "IL1-β"),
        ("MMP-9 up", "MMP9"),
        ("PD-L1", "PDL-1"),
        ("E-cadherin", "Ecadherin"),
    ]
    for query, written in cases:
        outcome = an_outcome(before + f"{written} rose in treated cells", "treated cells")
        pieces = outcome_pieces(query)
        assert tools._places(outcome.delta, pieces[:1]) == [len(before)], query
        part, snippet = tools._outcome_snippet(outcome, pieces, pieces[0])
        assert part == "delta" and written in snippet and len(snippet) <= tools.SNIPPET, query

    def places(query: str, text: str) -> list[int]:
        return tools._places(text, outcome_pieces(query))

    # Punctuation inside the name, not a blank, and still the whole name: not a longer one.
    assert places("PDL1", "PD L1 high") == [] and places("Ecadherin", "the E cadherin") == []
    for text in ("IL-6R up", "IL-60", "sIL-6", "IL10"):
        assert places("IL6", text) == [], text
    assert places("MMP9", "MMP-91 and MMP-9") == [11] and places("PDL1", "XPD-L1; PD-L1") == [8]
    assert places("Ecadherin", "N-cadherin and E-cadherins") == [15]
    # In the action, on the mini atlas: two outcomes end as "K2-primed" macrophages.
    hits = toolbox().call("search_outcomes", {"query": "K2primed"}).observation["hits"]
    assert rids_in(hits) == [22, 49]
    assert all(
        hit["snippet_of"] == "ending_cell_state" and "K2-primed" in hit["outcome_snippet"] for hit in hits
    )


def test_a_snippet_finds_a_greek_letter_the_query_fuses_into_a_word():
    # The index reads "TNFalpha" as "TNF-α" (`greek_folds`), so that outcome is a hit; the snippet has
    # to show it. Spelled letter by letter, the name was not found and the snippet fell elsewhere.
    before = "no change in viability; " * 12
    cases = [
        ("TNFalpha levels", "TNF-α"),
        ("TNFalpha", "TNFα"),
        ("TNFalpha", "TNF alpha"),
        ("TNFalpha", "TNFA"),
        ("IFNgamma secretion", "IFN-γ"),
        ("IL1beta", "IL-1β"),
        ("IL1beta", "IL1-β"),
        ("IL-1beta release", "IL1-β"),
        ("TGFbeta", "TGF-β"),
        ("TGFbeta1", "TGF-β1"),
        ("TGF-beta1", "TGFβ1"),
        ("HIF1alpha", "HIF-1α"),
        ("HIF1alpha", "HIF1A"),
        ("NFkappaB", "NFkappaB"),
    ]
    for query, written in cases:
        outcome = an_outcome(before + f"{written} rose in treated cells", "treated cells")
        pieces = outcome_pieces(query)
        assert tools._places(outcome.delta, pieces[:1]) == [len(before)], (query, written)
        part, snippet = tools._outcome_snippet(outcome, pieces, pieces[0])
        assert part == "delta" and written in snippet and len(snippet) <= tools.SNIPPET, (query, written)

    def places(query: str, text: str) -> list[int]:
        return tools._places(text, outcome_pieces(query))

    # Still the whole name: not a longer one, not the stem before a word that starts with the letter.
    for text in ("TNFAIP3 up", "TNF-αR", "TNF a lot", "TNF and alpha", "sTNF-α"):
        assert places("TNFalpha", text) == [], text
    assert places("TGFbeta", "TGF-β1") == [] and places("TGFbeta1", "TGF-β") == []
    assert places("IL1beta", "IL-18; IL-1β") == [7]
    # A word that only ends like a letter's name after one character is spelled as it is written.
    assert places("Abeta", "Ab and Abeta") == [7] and places("beta1", "β1 and beta1") == [7]


def test_inspect_experiment_shows_the_state_its_arms_and_the_sibling_states(monkeypatch):
    box = toolbox()
    by_record = box.call("inspect_experiment", {"record": "R6"}).observation
    by_handle = box.call("inspect_experiment", {"experiment": "E2"}).observation
    assert by_record | {"budget": 0} == by_handle | {"budget": 0}
    assert list(by_handle) == [
        "experiment",
        "paper",
        "state",
        "n_arms",
        "offset",
        "arms",
        "next_offset",
        "sibling_experiments",
        "revealed",
        "budget",
    ]
    assert by_handle["offset"] == 0
    store = mini_store()
    experiment = store.experiment(2)
    assert by_handle["experiment"] == "E2"
    assert by_handle["paper"] == {
        "paper": "P1",
        "title": store.paper(1).title,
        "doi": store.paper(1).doi,
        "year": 2025,
        "n_experiments": 4,
    }
    assert by_handle["state"] == {
        "state_name": experiment.state_name,
        "state_text": experiment.state_text,
        "cell_type": "alpha carcinoma cell",
        "lineage": "epithelial",
        "is_cancer": True,
        "cancer_type": "alpha carcinoma",
        "cell_line": "ALPHA-1",
        "species": "Homo sapiens",
        "context_key": "ALPHA1",
        "cluster_label": "Carcinoma lines",
    }
    assert (
        by_handle["n_arms"] == 3
        and rids_in(by_handle["arms"]) == [5, 6, 7]
        and by_handle["next_offset"] is None
    )
    # An arm does not say again what the experiment above it says.
    assert all(list(arm) == ARM_KEYS for arm in by_handle["arms"])
    assert by_handle["arms"][2] == {
        "record": "R7",
        "perturbation": store.record(7).pert_text,
        "perturbagens": [{"key": "compound|qr5"}, {"key": "gene|lof|GENEA"}],
        "context": store.record(7).context,
        "setting": "in_vitro",
        "modality_group": "combination",
        "confidence": "validated",
    }
    assert by_handle["sibling_experiments"] == [
        {"experiment": f"E{other.eid}", "state_name": other.state_name, "n_arms": other.n_records}
        for other in store.experiments([1, 3, 4])
    ]
    assert by_handle["revealed"] == []
    box.call("reveal_outcome", {"records": ["R6", "R13"]})
    after = box.call("inspect_experiment", {"experiment": "E2"}).observation
    outcome = store.outcomes([6])[6]
    assert after["revealed"] == [
        {"record": "R6", "delta": outcome.delta, "ending_cell_state": outcome.ending_cell_state}
    ]
    assert [arm.get("revealed") for arm in after["arms"]] == [None, True, None]
    assert list(after["arms"][1]) == [*ARM_KEYS, "revealed"]
    # An arm whose context key is not the experiment's says so: R12 is a mixed culture within E4.
    mixed = box.call("inspect_experiment", {"experiment": "E4"}).observation
    assert mixed["state"]["context_key"] == "BETA2"
    assert ["context_key" in arm for arm in mixed["arms"]] == [False, False, True]
    assert mixed["arms"][2]["context_key"] == store.record(12).context_key != "BETA2"
    assert all("species" not in arm and "state_name" not in arm for arm in mixed["arms"])
    # The handles of what is shown are still in the log, although the arms do not repeat them.
    logged = box.log[-1]["returned"]
    assert list(logged["records"]) == ["R10", "R11", "R12"] and logged["papers"] == ["P1"]
    assert logged["experiments"] == ["E4", "E1", "E2", "E3"]
    plain = box.call("inspect_experiment", {"experiment": "E17"}).observation["state"]
    assert plain["cell_line"] is None and plain["cancer_type"] is None and plain["is_cancer"] is False

    monkeypatch.setattr(tools, "ARMS_PAGE", 2)
    first = box.call("inspect_experiment", {"experiment": "E11"}).observation
    assert (rids_in(first["arms"]), first["n_arms"], first["next_offset"]) == ([30, 31], 4, 2)
    second = box.call("inspect_experiment", {"experiment": "E11", "offset": 2}).observation
    assert (rids_in(second["arms"]), second["next_offset"]) == ([32, 33], None)
    # Asked by record, the page shown is the one that holds the record.
    by_record = box.call("inspect_experiment", {"record": "R33"}).observation
    assert (rids_in(by_record["arms"]), by_record["offset"], by_record["next_offset"]) == ([32, 33], 2, None)
    assert rids_in(box.call("inspect_experiment", {"record": "R33", "offset": 0}).observation["arms"]) == [
        30,
        31,
    ]
    assert box.call("inspect_experiment", {"experiment": "E11", "offset": 9}).observation["arms"] == []


def test_compare_interventions_says_what_is_shared_and_never_merges_rows(monkeypatch):
    box = toolbox()
    result = box.call("compare_interventions", {"records": ["R55", "R56", "R57"]})
    observation = result.observation
    assert list(observation) == ["shared", "rows", "warnings", "budget"]
    assert observation["shared"] == {
        "context_key": "BETA2",
        "perturbagen_keys": [],
        "species": "Homo sapiens",
        "setting": "in_vitro",
    }
    store = mini_store()
    assert observation["rows"] == [
        {
            "record": f"R{record.rid}",
            "experiment": "E19",
            "perturbation": record.pert_text,
            "differs": {"perturbagens": list(record.perturbagen_keys), "context": None, "setting": None},
            "outcome": None,
        }
        for record in store.records([55, 56, 57])
    ]
    # R55 and R56 are the same compound at two doses: two rows and a warning, not one row.
    assert observation["warnings"] == [
        "R55, R56 have the same perturbagen keys: they differ in dose, timing, context or readout "
        "(read perturbation)"
    ]
    assert result.log["charged"] == {"actions": 1, "reveals": 0} and box.revealed == []

    across = box.call("compare_interventions", {"records": ["R1", "R13", "R24", "R30", "R4"]}).observation
    assert across["shared"] == {"context_key": None, "perturbagen_keys": [], "species": None, "setting": None}
    assert [row["differs"]["context"] for row in across["rows"]] == [
        record.context_key for record in store.records([1, 13, 24, 30, 4])
    ]
    assert [row["differs"]["setting"] for row in across["rows"]] == ["in_vitro"] * 3 + ["in_vivo", "in_vitro"]
    assert [row["experiment"] for row in across["rows"]] == ["E1", "E5", "E8", "E11", "E1"]
    joined = " | ".join(across["warnings"])
    assert "the rows come from 4 experiments in 4 paper(s)" in joined and "the rows mix species" in joined
    assert "R4: no perturbagen key" in joined and "background, not a tested agent: disease_state|" in joined
    assert "R1, R13 have the same perturbagen keys" in joined

    shared_key = box.call("compare_interventions", {"records": ["R30", "R31", "R32"]}).observation
    assert shared_key["shared"]["perturbagen_keys"] == ["disease_state|omega syndrome model"]
    assert [row["differs"]["perturbagens"] for row in shared_key["rows"]] == [
        ["compound|zx17"],
        ["compound|qr5"],
        ["diet|high-sigma diet"],
    ]

    whole = box.call("compare_interventions", {"experiment": "E2", "with_outcomes": True})
    outcomes = store.outcomes([5, 6, 7])
    assert [row["outcome"] for row in whole.observation["rows"]] == [
        {"delta": outcomes[rid].delta, "ending_cell_state": outcomes[rid].ending_cell_state}
        for rid in (5, 6, 7)
    ]
    assert whole.log["charged"] == {"actions": 1, "reveals": 3} and box.revealed == [5, 6, 7]
    assert whole.log["revealed"] == ["R5", "R6", "R7"]
    partly = box.call("compare_interventions", {"records": ["R5", "R8"], "with_outcomes": True})
    assert partly.log["charged"] == {"actions": 1, "reveals": 1}
    hidden_again = box.call("compare_interventions", {"records": ["R5", "R8"]}).observation
    assert [row["outcome"] for row in hidden_again["rows"]] == [None, None]

    short = toolbox(profile_of(budgets={"max_reveals": 1}))
    cut_short = short.call("compare_interventions", {"experiment": "E1", "with_outcomes": True})
    assert [row["outcome"] is not None for row in cut_short.observation["rows"]] == [
        True,
        False,
        False,
        False,
    ]
    assert "R2, R3, R4: outcome not shown, no reveals left" in cut_short.observation["warnings"]
    assert cut_short.log["charged"]["reveals"] == 1 and short.revealed == [1]

    monkeypatch.setattr(tools, "COMPARE_MAX", 3)
    capped = box.call("compare_interventions", {"experiment": "E11"}).observation
    assert rids_in(capped["rows"]) == [30, 31, 32]
    assert capped["warnings"][0] == "E11 has 4 arms; the first 3 are compared, give records to choose others"


def test_find_related_experiments_matches_on_tested_agents_and_puts_other_papers_first():
    box = toolbox()
    result = box.call("find_related_experiments", {"record": "R1", "relation": "same_both"})
    observation = result.observation
    assert list(observation) == ["anchor", "hits", "n_matching", "next_offset", "budget"]
    assert observation["anchor"] == {
        "context_key": "ALPHA1",
        "core_keys": ["compound|zx17"],
        "background_keys": [],
    }
    # One record of each other paper (P2, P6) before a second of either; the own paper's last.
    assert rids_in(observation["hits"]) == [13, 44, 14, 46, 2] and observation["n_matching"] == 5
    assert observation["next_offset"] is None
    assert all(list(hit) == [*RECORD_CARD_KEYS, "shared_keys", "other_paper"] for hit in observation["hits"])
    assert [hit["other_paper"] for hit in observation["hits"]] == [True, True, True, True, False]
    assert all(hit["shared_keys"] == ["compound|zx17"] for hit in observation["hits"])
    assert result.log["charged"] == {"actions": 1, "reveals": 0}

    for rid in ALL_RIDS:
        for relation in RELATIONS:
            found = box.call(
                "find_related_experiments", {"record": f"R{rid}", "relation": relation, "limit": 12}
            )
            hits = found.observation["hits"]
            expected = related_rids(rid, relation, set())
            assert found.observation["n_matching"] == len(expected) and set(rids_in(hits)) <= expected
            assert f"R{rid}" not in [hit["record"] for hit in hits]
            flags = [hit["other_paper"] for hit in hits]
            assert flags == sorted(flags, reverse=True), (rid, relation)
            if relation != "same_context":
                assert all(hit["shared_keys"] for hit in hits)

    # R24 is ZX-17 in a disease model: the model is background and is never matched on.
    background = box.call(
        "find_related_experiments", {"record": "R24", "relation": "same_perturbagen", "limit": 12}
    )
    assert background.observation["anchor"]["core_keys"] == ["compound|zx17"]
    assert background.observation["anchor"]["background_keys"] == ["disease_state|omega syndrome model"]
    related = set(rids_in(background.observation["hits"]))
    assert {
        31,
        32,
        33,
        60,
    } & related == set() and 30 in related  # R30 shares ZX-17, the others only the model
    assert set(RIDS_DISEASE_BACKGROUND) >= {24, 30, 31, 32, 33, 60}
    only_model = box.call(
        "find_related_experiments", {"record": "R33", "relation": "same_perturbagen"}
    ).observation
    assert (
        only_model["hits"] == []
        and only_model["n_matching"] == 0
        and "no perturbagen key" in only_model["warnings"][0]
    )
    untreated = box.call(
        "find_related_experiments", {"record": f"R{RID_NO_PERTURBAGEN}", "relation": "same_context"}
    ).observation
    assert (
        untreated["anchor"]["core_keys"] == [] and untreated["n_matching"] > 0 and "warnings" not in untreated
    )
    two = box.call(
        "find_related_experiments", {"record": "R1", "relation": "same_perturbagen", "limit": 2}
    ).observation
    assert len(two["hits"]) == 2 and two["n_matching"] == len(related_rids(1, "same_perturbagen", set()))
    assert two["next_offset"] == 2


def test_find_related_experiments_pages_and_its_first_page_spans_papers():
    box = toolbox()
    store = mini_store()
    expected = related_rids(1, "same_perturbagen", set())  # the fifteen other records with ZX-17
    assert len(expected) == 15
    seen: list[int] = []
    offset: int | None = 0
    while offset is not None:
        page = box.call(
            "find_related_experiments",
            {"record": "R1", "relation": "same_perturbagen", "limit": 4, "offset": offset},
        ).observation
        assert page["n_matching"] == 15 and len(page["hits"]) <= 4
        seen += rids_in(page["hits"])
        offset = page["next_offset"]
        assert offset in (None, len(seen))
    assert set(seen) == expected and len(seen) == 15  # every related record, each once
    whole = box.call(
        "find_related_experiments", {"record": "R1", "relation": "same_perturbagen", "limit": 12}
    ).observation
    assert rids_in(whole["hits"]) == seen[:12] and whole["next_offset"] == 12
    # The first seven are one record of each of the seven other papers, in the order of their ids;
    # ordered by rid alone the first seven would come from four papers.
    papers = [store.record(rid).pid for rid in seen]
    assert papers[:7] == [2, 3, 4, 5, 6, 7, 8] and set(papers[7:12]) <= {2, 4, 6, 7, 8}
    assert len({store.record(rid).pid for rid in sorted(expected - rids_of_papers(1))[:7]}) == 4
    assert papers[-3:] == [1, 1, 1] and seen[-3:] == [2, 10, 12]  # the anchor's own paper comes last
    assert [hit["other_paper"] for hit in whole["hits"]] == [True] * 12
    # A paper's best record is the one that shares most keys, and a turn lists the best of them first:
    # R9 and R4 are the second records of their papers, and R4 comes first of the two.
    refs = [Ref(2, 1, 10), Ref(9, 1, 10), Ref(3, 2, 20), Ref(4, 2, 20), Ref(5, 3, 30), Ref(6, 4, 99)]
    refs.append(Ref(7, 4, 99))
    shared = Counter({2: 2, 9: 1, 3: 1, 4: 1, 5: 2, 6: 1, 7: 2})
    in_turn = tools._by_paper_in_turn(reversed(refs), 99, shared)
    assert [ref.rid for ref in in_turn] == [2, 5, 3, 4, 9, 7, 6]
    beyond = box.call(
        "find_related_experiments", {"record": "R1", "relation": "same_perturbagen", "offset": 500}
    ).observation
    assert beyond["hits"] == [] and beyond["next_offset"] is None and beyond["n_matching"] == 15
    # A page cut short by the size limit is followed by the right one.
    tightly = toolbox(tight(profile_of(), 2000))
    first = tightly.call(
        "find_related_experiments", {"record": "R1", "relation": "same_perturbagen", "limit": 12}
    ).observation
    assert 1 <= len(first["hits"]) < 12 and first["dropped"] == {"hits": 12 - len(first["hits"])}
    assert first["next_offset"] == len(first["hits"]) and rids_in(first["hits"]) == seen[: len(first["hits"])]


def test_reveal_outcome_shows_the_whole_outcome_and_charges_new_records_only():
    box = toolbox()
    result = box.call("reveal_outcome", {"records": ["R2", "R1"], "prediction": "marker M3 goes down"})
    store = mini_store()
    outcomes = store.outcomes([1, 2])
    assert result.observation == {
        "outcomes": [
            {
                "record": "R2",
                "delta": outcomes[2].delta,
                "ending_cell_state": outcomes[2].ending_cell_state,
                "end_state_description": outcomes[2].end_text,
                "leads_to_experiment": "E2",
            },
            {
                "record": "R1",
                "delta": outcomes[1].delta,
                "ending_cell_state": outcomes[1].ending_cell_state,
                "end_state_description": outcomes[1].end_text,
            },
        ],
        "budget": {"actions_left": 99_999, "reveals_left": 99_998},
    }
    assert (
        result.log["revealed"] == ["R2", "R1"]
        and result.log["arguments"]["prediction"] == "marker M3 goes down"
    )
    assert result.log["returned"]["experiments"] == ["E2"]
    again = box.call("reveal_outcome", {"records": ["R1", "R3", "R1"]})
    assert rids_in(again.observation["outcomes"]) == [1, 3] and again.log["charged"] == {
        "actions": 1,
        "reveals": 1,
    }
    assert box.revealed == [2, 1, 3] and "not_revealed" not in again.observation
    assert "end_key" not in result.text and paper_uuid(1) not in result.text


def test_record_hypothesis_is_free_and_says_nothing_back():
    box = toolbox(profile_of(budgets={"max_actions": 1}))
    right = box.call(
        "record_hypothesis", {"statement": "marker M3 goes down", "confidence": "high", "records": ["R1"]}
    )
    wrong = box.call("record_hypothesis", {"statement": "marker M3 goes up tenfold " * 8})
    assert right.observation == {"recorded": 1, "budget": {"actions_left": 1, "reveals_left": 100_000}}
    assert wrong.observation == right.observation | {"recorded": 2}
    assert right.log["charged"] == {"actions": 0, "reveals": 0} and right.log["returned"]["records"] == {}
    assert box.hypotheses == [
        {"statement": "marker M3 goes down", "confidence": "high", "records": ["R1"]},
        {"statement": ("marker M3 goes up tenfold " * 8).strip(), "confidence": None, "records": []},
    ]
    assert box.call("record_hypothesis", {"statement": "word " * 80}).observation["recorded"] == 3
    # A record it names is noted, not looked up: R999 does not exist, and nothing says so.
    noted = box.call("record_hypothesis", {"statement": "a guess", "records": ["R999"]})
    assert noted.observation == right.observation | {"recorded": 4}
    assert box.hypotheses[-1]["records"] == ["R999"]
    assert len(box.hypotheses) == 4 and box.actions_left == 1


# --- texts: 240 characters, except a state description and a revealed outcome -------------------------

LONG_PERTURBATION = "ZX-17 at 1 uM for 24 h" + ", then washed and rested for one hour" * 20
LONG_CONTEXT = "ALPHA-1 cells, in vitro" + ", passage nine in flask seven" * 12
LONG_STATE = "ALPHA-1 cells:" + " Adherent line grown in standard medium, marker M3 high at baseline." * 10
LONG_DELTA = (
    "marker M3 down 40%;" + " viability unchanged at day two;" * 30 + " zibbel index 0.7;" + " end." * 60
)
LONG_END = "ALPHA-1 cells:" + " as before, with marker M3 lower than at baseline." * 14
EXTRA_AGENTS = [(f"compound ZZ-{n:02d}", f"compound|zz{n:02d}") for n in range(1, 11)]


def rewrite(path: Path, change: Any) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    change(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def long_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mini atlas with record R1 made long: its texts, its outcome and eleven perturbagens."""
    root = tmp_path_factory.mktemp("atlas_long")
    sources = root / "sources"
    shutil.copytree(MINI_DIR, sources, ignore=shutil.ignore_patterns("*.py", "__pycache__"))

    def triplets(rows: list[dict[str, str]]) -> None:
        for row in rows[:4]:  # the four records of E1 share its state text
            row["state_text"] = LONG_STATE
        rows[0] |= {"pert_text": LONG_PERTURBATION, "context": LONG_CONTEXT, "delta": LONG_DELTA}

    def norm(rows: list[dict[str, str]]) -> None:
        keys = sorted([rows[0]["perturbagen_keys"], *(key for _, key in EXTRA_AGENTS)])
        rows[0] |= {"perturbagen_keys": ";".join(keys), "n_perturbagens": str(len(keys))}

    def agents(rows: list[dict[str, str]]) -> None:
        row_id = rows[0]["row_id"]
        rows[1:1] = [
            {
                "row_id": row_id,
                "name": name,
                "kind": "compound",
                "model_kind": "compound",
                "action": "treatment",
                "perturbagen_key": key,
            }
            for name, key in EXTRA_AGENTS
        ]

    rewrite(sources / "triplets.csv", triplets)
    rewrite(sources / "triplets_norm.csv", norm)
    rewrite(sources / "perturbagens_norm.csv", agents)
    rewrite(sources / "trajectories.csv", lambda rows: rows[0].update(end_text=LONG_END))
    build_index(load_sources(sources / "sources.yaml"), root / "index")
    return root / "index"


def long_box(long_index: Path, chars: int = 6000) -> Toolbox:
    profile = tight(profile_of(long_index), chars)
    return Toolbox(View(AtlasStore.open(long_index), profile, TASK), profile)


def test_texts_are_cut_at_240_characters_except_a_state_and_a_revealed_outcome(long_index):
    assert (
        max(map(len, (LONG_PERTURBATION, LONG_CONTEXT, LONG_STATE, LONG_END))) > 300
        and len(LONG_DELTA) > 1000
    )
    box = long_box(long_index)
    card = box.call("inspect_experiment", {"record": "R1"}).observation["arms"][0]
    assert card["record"] == "R1"
    for key, full in (("perturbation", LONG_PERTURBATION), ("context", LONG_CONTEXT)):
        assert len(card[key]) <= 240 and card[key].endswith("…") and full.startswith(card[key][:-1])
    assert len(card["perturbagens"]) == 8 and card["more_perturbagens"] == 3
    # A name that is not the key's own is on the card, with the key.
    assert card["perturbagens"][:2] == [
        {"key": "compound|zx17"},
        {"key": "compound|zz01", "name": "compound ZZ-01"},
    ]
    searched = box.call("search_evidence", {"query": "washed and rested", "limit": 1}).observation["hits"][0]
    assert {key: searched[key] for key in card} == card
    assert set(searched) - set(card) == {
        "experiment",
        "paper",
        "state_name",
        "context_key",
        "species",
        "score",
    }
    # In full: the state description of an inspected experiment, and a revealed outcome.
    inspected = box.call("inspect_experiment", {"experiment": "E1"}).observation
    assert inspected["state"]["state_text"] == LONG_STATE
    found = box.call("search_outcomes", {"query": "zibbel"}).observation["hits"][0]
    snippet = found["outcome_snippet"]
    assert (
        len(snippet) <= 200
        and "zibbel index 0.7" in snippet
        and snippet.startswith("…")
        and snippet.endswith("…")
    )
    revealed = box.call("reveal_outcome", {"records": ["R1"]})
    assert revealed.observation["outcomes"][0] == {
        "record": "R1",
        "delta": LONG_DELTA,
        "ending_cell_state": "ALPHA-1 cells",
        "end_state_description": LONG_END,
    }
    assert revealed.log["charged"]["reveals"] == 0  # the search hit had revealed it
    compared = box.call("compare_interventions", {"records": ["R1", "R2"], "with_outcomes": True}).observation
    for text in (compared["rows"][0]["outcome"]["delta"], compared["rows"][0]["perturbation"]):
        assert 230 < len(text) <= 240 and text.endswith("…")
    shown = box.call("inspect_experiment", {"experiment": "E1"}).observation["revealed"][0]
    assert shown["record"] == "R1" and 230 < len(shown["delta"]) <= 240 and shown["delta"].endswith("…")
    related = box.call("find_related_experiments", {"record": "R13", "relation": "same_both"}).observation
    assert [len(hit["perturbation"]) <= 240 for hit in related["hits"]] == [True] * len(related["hits"])
    assert (
        cut("a" * 240) == "a" * 240 and cut("a" * 241) == "a" * 239 + "…" and cut("word " * 60)[-2:] == "d…"
    )


def test_an_observation_that_is_still_too_long_has_its_texts_cut_not_its_json(long_index):
    box = long_box(long_index, 1000)
    revealed = box.call("reveal_outcome", {"records": ["R1", "R2"]})
    observation = revealed.observation
    assert len(revealed.text) <= 1000 and json.loads(revealed.text) == observation
    assert rids_in(observation["outcomes"]) == [1] and observation["text_cut"] is True
    assert observation["dropped"] == {"outcomes": 1} and observation["not_revealed"] == ["R2"]
    assert observation["outcomes"][0]["delta"].endswith("…") and LONG_DELTA.startswith(
        observation["outcomes"][0]["delta"][:-1]
    )
    assert list(observation)[-3:] == ["dropped", "text_cut", "budget"]
    assert box.revealed == [1] and revealed.log["charged"] == {"actions": 1, "reveals": 1}
    # What cannot be made to fit is refused, not sent broken and not charged.
    refused = box.call("inspect_experiment", {"experiment": "E1"})
    assert code_of(refused) == "bad_argument" and "does not fit in 1000 characters" in refused.text
    assert refused.log["charged"]["actions"] == 0
    inspected = long_box(long_index, 1800).call("inspect_experiment", {"experiment": "E1"})
    assert len(inspected.text) <= 1800 and json.loads(inspected.text)["experiment"] == "E1"
    first = inspected.observation["arms"][0]
    assert first["record"] == "R1" and len(first["perturbagens"]) == 2 and first["more_perturbagens"] == 9
    assert inspected.observation["next_offset"] == len(inspected.observation["arms"]) < 4
    # Keys are never cut: they must stay usable as filters.
    assert inspected.observation["state"]["context_key"] == "ALPHA1"
    assert first["perturbagens"] == [
        {"key": "compound|zx17"},
        {"key": "compound|zz01", "name": "compound ZZ-01"},
    ]
    # Asked by record, the arm of that record is not among the ones given up. R3 is the third arm,
    # after the long R1: the page from the first arm does not fit with R3 on it, so the page starts at
    # R3 and holds what fits from there, with no text cut.
    by_record = long_box(long_index, 1800).call("inspect_experiment", {"record": "R3"})
    assert rids_in(by_record.observation["arms"]) == [3, 4] and "text_cut" not in by_record.observation
    assert (by_record.observation["offset"], by_record.observation["next_offset"]) == (2, None)
    assert by_record.observation["dropped"] == {"sibling_experiments": 2}
    assert rids_in(
        long_box(long_index, 1800).call("inspect_experiment", {"record": "R1"}).observation["arms"]
    ) == [1]
    # With less room still the texts are cut, and the answer is the record's arm alone: never a
    # refusal while one arm fits. (It was refused as "does not fit", and the same call with the
    # record's own place as offset answered.)
    tighter = long_box(long_index, 1300).call("inspect_experiment", {"record": "R3"})
    assert code_of(tighter) is None and rids_in(tighter.observation["arms"]) == [3]
    assert tighter.observation["offset"] == 2 and tighter.observation["text_cut"] is True
    assert tighter.observation == long_box(long_index, 1300).call(
        "inspect_experiment", {"experiment": "E1", "offset": 2}
    ).observation | {"budget": tighter.observation["budget"]}
    assert code_of(long_box(long_index, 1300).call("inspect_experiment", {"record": "R1"})) is None
    # Refused only when the one arm asked for cannot be made to fit: in 1000 characters that is the
    # long R1 and R2, whose perturbation is the longest of the other three.
    answered = []
    for place, record in enumerate(("R1", "R2", "R3", "R4")):
        shown = long_box(long_index, 1000).call("inspect_experiment", {"record": record})
        alone = long_box(long_index, 1000).call("inspect_experiment", {"experiment": "E1", "offset": place})
        assert code_of(shown) == code_of(alone), record
        if code_of(shown) is None:
            assert rids_in(shown.observation["arms"]) == [place + 1]
            answered.append(record)
    assert answered == ["R3", "R4"]
    full = long_box(long_index).call("reveal_outcome", {"records": ["R1", "R2"]})
    assert "text_cut" not in full.observation and "dropped" not in full.observation


# --- a record card says nothing twice, and the sizes offered are sizes that fit ------------------------


def test_a_perturbagen_is_listed_by_its_key_and_what_the_key_does_not_say():
    def entry(name: str, kind: str, action: str, key: str) -> dict[str, str]:
        return agent_entry(Perturbagen(rid=1, name=name, kind=kind, action=action, perturbagen_key=key))

    # The key alone: its first part is the kind, its last the name, and the action is the one it implies.
    assert entry("ZX-17", "compound", "treatment", "compound|zx17") == {"key": "compound|zx17"}
    assert entry("GENEA", "gene", "loss_of_function", "gene|lof|GENEA") == {"key": "gene|lof|GENEA"}
    assert entry("Genea", "gene", "gain_of_function", "gene|gof|GENEA") == {"key": "gene|gof|GENEA"}
    assert entry("microbe K2", "pathogen", "infection", "pathogen|microbe k2") == {
        "key": "pathogen|microbe k2"
    }
    assert entry("heat pulse 41C", "environmental", "exposure", "environmental|heat pulse 41c") == {
        "key": "environmental|heat pulse 41c"
    }
    assert entry("high-sigma diet", "diet", "exposure", "diet|high-sigma diet") == {
        "key": "diet|high-sigma diet"
    }
    assert entry("omega syndrome model", "disease_state", "other", "disease_state|omega syndrome model") == {
        "key": "disease_state|omega syndrome model"
    }
    # A name the key does not give: a particular mutant, an older symbol, a trade name.
    assert entry("GENEC V12D", "gene", "mutation", "gene|mut|GENEC") == {
        "key": "gene|mut|GENEC",
        "name": "GENEC V12D",
    }
    assert entry("OLDA1", "gene", "loss_of_function", "gene|lof|GENEA") == {
        "key": "gene|lof|GENEA",
        "name": "OLDA1",
    }
    assert entry("ZX17 mesylate", "compound", "treatment", "compound|zx17")["name"] == "ZX17 mesylate"
    assert len(entry("n" * 300, "compound", "treatment", "compound|zx17")["name"]) == 100
    # An action the key does not imply: every action of kind "other", and the odd one of a known kind.
    assert entry("ligand L4-β", "other", "treatment", "other|ligand l4-β") == {
        "key": "other|ligand l4-β",
        "action": "treatment",
    }
    assert entry("ZX-17", "compound", "other", "compound|zx17") == {"key": "compound|zx17", "action": "other"}
    assert entry("GENEA", "gene", "other", "gene|lof|GENEA") == {"key": "gene|lof|GENEA", "action": "other"}
    assert entry("ZX-17", "compound", "exposure", "compound|zx17")["action"] == "exposure"
    # A kind that is not the key's first part, and a key in no known form: nothing is taken for granted.
    assert entry("ZX-17", "biologic", "treatment", "compound|zx17") == {
        "key": "compound|zx17",
        "kind": "biologic",
    }
    assert entry("ZX-17", "compound", "treatment", "zx17") == {
        "key": "zx17",
        "kind": "compound",
        "action": "treatment",
    }
    # Every perturbagen of the mini atlas can be read back from its entry.
    implied = {
        **tools._KIND_ACTIONS,
        **{f"gene|{code}": action for code, action in tools._KEY_ACTIONS.items()},
    }
    for found in mini_store().perturbagens(ALL_RIDS).values():
        for agent in found:
            listed = agent_entry(agent)
            parts = listed["key"].split("|")
            form = f"gene|{parts[1]}" if len(parts) == 3 else parts[0]
            assert listed.get("kind", parts[0]) == agent.kind
            assert listed.get("action", implied.get(form)) == agent.action
            assert tools.squash(listed.get("name", parts[-1])) == tools.squash(agent.name)


LONG_ARM = "QR-5 at 5 uM for 24 h" + ", followed by a wash and a rest of one hour in fresh medium" * 6
N_WIDE = 30  # arms added to E19 of the mini atlas: R61..R90, after its own R55, R56, R57


@pytest.fixture(scope="module")
def wide_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The mini atlas with thirty more arms on experiment E19, each with a long perturbation text, a
    name that is not its key's and an action that is not the usual one."""
    root = tmp_path_factory.mktemp("atlas_wide")
    sources = root / "sources"
    shutil.copytree(MINI_DIR, sources, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    like = f"{paper_uuid(8)}:2"  # R57: QR-5 in E19

    def clones(rows: list[dict[str, str]], **change: str) -> None:
        (model,) = [row for row in rows if row["row_id"] == like]
        rows += [model | {"row_id": f"{paper_uuid(8)}:{6 + n}"} | change for n in range(N_WIDE)]

    def triplets(rows: list[dict[str, str]]) -> None:
        clones(rows)
        for n, row in enumerate(rows[-N_WIDE:]):
            row["pert_text"] = f"{LONG_ARM} (series {n})"

    def norm(rows: list[dict[str, str]]) -> None:
        clones(rows)
        rows[-N_WIDE] |= {"perturbagen_keys": "compound|qr5;compound|qrγ", "n_perturbagens": "2"}

    def agents(rows: list[dict[str, str]]) -> None:
        clones(rows, name="QRG", action="other")
        rows.append(
            rows[-N_WIDE] | {"name": "QR-γ", "action": "treatment", "perturbagen_key": "compound|qrγ"}
        )

    rewrite(sources / "triplets.csv", triplets)
    rewrite(sources / "triplets_norm.csv", norm)
    rewrite(sources / "perturbagens_norm.csv", agents)
    rewrite(sources / "trajectories.csv", clones)
    listed = (sources / "sources.yaml").read_text(encoding="utf-8")
    (sources / "sources.yaml").write_text(
        listed.replace("records: 60", f"records: {60 + N_WIDE}"), encoding="utf-8"
    )
    build_index(load_sources(sources / "sources.yaml"), root / "index")
    return root / "index"


def wide_box(wide_index: Path, chars: int = 6000) -> Toolbox:
    profile = tight(profile_of(wide_index), chars)
    return Toolbox(View(AtlasStore.open(wide_index), profile, TASK), profile)


WIDE_ARMS = [55, 56, 57, *range(61, 61 + N_WIDE)]


def test_inspect_by_record_always_shows_the_record_it_was_asked_for(wide_index):
    store = AtlasStore.open(wide_index)
    assert [ref.rid for ref in store.refs_of_experiment(19)] == WIDE_ARMS and len(LONG_ARM) > 300
    box = wide_box(wide_index)
    moved = []
    for at, rid in enumerate(WIDE_ARMS):
        result = box.call("inspect_experiment", {"record": f"R{rid}"})
        observation = result.observation
        arms = rids_in(observation["arms"])
        assert rid in arms, rid  # whatever the size limit took
        assert len(result.text) <= 6000 and observation["n_arms"] == 33
        offset = observation["offset"]
        assert arms == WIDE_ARMS[offset : offset + len(arms)]
        assert observation["next_offset"] == (offset + len(arms) if offset + len(arms) < 33 else None)
        # The page of twelve that holds the record, as inspect by experiment shows it, whenever the
        # record is among the arms that page keeps: the arms listed before the record come with it.
        page = at // 12 * 12
        by_page = box.call("inspect_experiment", {"experiment": "E19", "offset": page}).observation
        if rid in rids_in(by_page["arms"]):
            assert observation == by_page | {"budget": observation["budget"]}, rid
        else:
            # Only then does the page start at the record, with what fits from there.
            assert offset == at and len(arms) > 1, rid
            assert observation == box.call(
                "inspect_experiment", {"experiment": "E19", "offset": at}
            ).observation | {"budget": observation["budget"]}
            moved.append(at)
    # Of the 33 records one is not on its page of twelve as fitted: the twelfth arm of the second page,
    # of which eleven fit. (The page started at the record for every arm that stood fifth or later.)
    assert moved == [23]
    whole_page = box.call("inspect_experiment", {"experiment": "E19", "offset": 12}).observation
    assert len(whole_page["arms"]) == 11 and whole_page["dropped"] == {"arms": 1}
    assert WIDE_ARMS[23] not in rids_in(whole_page["arms"])
    assert rids_in(box.call("inspect_experiment", {"record": "R80"}).observation["arms"])[0] == WIDE_ARMS[12]
    # An offset that is given is used as given, also with a record.
    given = box.call("inspect_experiment", {"record": "R90", "offset": 0}).observation
    assert given["offset"] == 0 and rids_in(given["arms"])[0] == 55 and 90 not in rids_in(given["arms"])


@pytest.mark.parametrize("chars", [2000, 2500, 3000])
def test_inspect_by_record_is_never_refused_as_too_long_while_one_arm_fits(wide_index, chars):
    # The least a profile may ask for is 2000 characters. Four of these long arms fit in that; a
    # record that stands fifth on its page was answered "does not fit", which the model can do
    # nothing about: it does not know the record's place.
    box = wide_box(wide_index, chars)
    starts = set()
    for at, rid in enumerate(WIDE_ARMS):
        result = box.call("inspect_experiment", {"record": f"R{rid}"})
        assert code_of(result) is None, (rid, result.observation)
        observation = result.observation
        arms = rids_in(observation["arms"])
        assert rid in arms and len(result.text) <= chars and result.log["charged"]["actions"] == 1
        page = at // 12 * 12
        by_page = rids_in(
            box.call("inspect_experiment", {"experiment": "E19", "offset": page}).observation["arms"]
        )
        # The page from its own start when that keeps the record; else from the record, and then as
        # many arms as a page that starts there holds.
        assert observation["offset"] == (page if rid in by_page else at), rid
        if rid not in by_page:
            from_record = box.call("inspect_experiment", {"experiment": "E19", "offset": at}).observation
            assert arms == rids_in(from_record["arms"]) and arms[0] == rid
            assert observation.get("dropped", {}).get("arms", 0) == min(12, 33 - at) - len(arms)
        starts.add(observation["offset"] == page)
    assert starts == {True, False}  # both happen at every size tried


def test_a_card_adds_the_name_and_the_action_only_where_the_key_does_not_say_them(wide_index):
    box = wide_box(wide_index)
    arms = box.call("inspect_experiment", {"record": "R62"}).observation["arms"]
    by_record = {arm["record"]: arm for arm in arms}
    assert by_record["R57"]["perturbagens"] == [{"key": "compound|qr5"}]
    named = [{"key": "compound|qr5", "name": "QRG", "action": "other"}]
    assert by_record["R62"]["perturbagens"] == named
    assert by_record["R61"]["perturbagens"] == [*named, {"key": "compound|qrγ"}]
    hits = box.call("search_evidence", {"query": "QRG series", "limit": 3}).observation["hits"]
    assert len(hits) == 3 and all(int(hit["record"][1:]) > 61 for hit in hits)
    for hit in hits:
        assert hit["perturbagens"] == named and list(hit) == [*RECORD_CARD_KEYS, "score"]
    # The new name is one the key can be found by.
    assert [c["key"] for c in resolved(box, "QRG")] == ["compound|qr5"]


def test_resolve_entity_lists_the_name_as_written_before_a_folded_spelling_of_it(wide_index):
    # Once punctuation is dropped, "QR γ" is the name "QR-γ" of one record, and with the Greek letter
    # folded it is "QRG", a name of the key that forty records carry. The name as written comes first,
    # although the other key has more records.
    box = wide_box(wide_index)
    found = resolved(box, "QR γ")
    assert [(c["key"], c["via"], c["n_records"]) for c in found] == [
        ("compound|qrγ", "squashed", 1),
        ("compound|qr5", "squashed", 11 + N_WIDE),
    ]
    assert [c["key"] for c in resolved(box, "QR-γ")] == ["compound|qrγ", "compound|qr5"]  # exact, squashed
    assert [c["key"] for c in resolved(box, "QR gamma")] == ["compound|qr5", "compound|qrγ"]  # both folded


def test_the_largest_sizes_offered_fit_in_a_result(wide_index):
    # On the mini atlas, whose cards are of ordinary length, twelve hits and twelve arms come back whole.
    box = toolbox()
    for query in SEARCH_QUERIES[:4]:
        found = box.call("search_evidence", {"query": query, "limit": 12})
        assert "dropped" not in found.observation and len(found.text) <= 6000
        assert len(found.observation["hits"]) == min(12, found.observation["n_matching"])
    related = box.call(
        "find_related_experiments", {"record": "R1", "relation": "same_perturbagen", "limit": 12}
    )
    assert len(related.observation["hits"]) == 12 and "dropped" not in related.observation
    # Twelve arms of ordinary length are a page: R61.. of the wide atlas with their long text cut to
    # the 240 characters a card shows.
    wide = wide_box(wide_index)
    page = wide.call("inspect_experiment", {"experiment": "E19", "offset": 0})
    arms = page.observation["arms"]
    assert len(arms) + page.observation.get("dropped", {}).get("arms", 0) == 12 == tools.ARMS_PAGE
    assert all(len(arm["perturbation"]) <= 240 for arm in arms)
    # A card of the old shape took about half as much again for the same record.
    record, agents = mini_store().record(7), mini_store().perturbagens([7])[7]
    (card,) = box.call("search_evidence", {"query": record.pert_text, "limit": 1}).observation["hits"]
    old_agents = [
        {"name": agent.name, "kind": agent.kind, "action": agent.action, "key": agent.perturbagen_key}
        for agent in agents
    ]
    old = card | {"perturbagens": old_agents, "revealed": False}
    assert len(encode(card)) < 0.8 * len(encode(old))


# --- text that cannot be written, and faults that are not the model's ---------------------------------

LONE = "\ud83d"  # half of a surrogate pair: what json.loads makes of an unpaired \\ud83d escape
UNWRITABLE: list[tuple[Any, Any]] = [
    ("resolve_entity", {"text": f"ZX-17 {LONE}"}),
    ("resolve_entity", {"text": LONE}),
    ("search_evidence", {"query": "zx", "filters": {"perturbagen_key": f"compound|zx17{LONE}"}}),
    ("search_evidence", {"query": "zx", "filters": {"context_key": LONE}}),
    ("search_outcomes", {"query": "marker", "filters": {"cell_line_key": f"BETA2{LONE}"}}),
    ("search_evidence", {"query": f"ZX-17 cells {LONE}"}),
    ("search_outcomes", {"query": f"marker {LONE}"}),
    ("inspect_experiment", {"record": LONE}),
    ("inspect_experiment", {"experiment": f"E1{LONE}"}),
    ("reveal_outcome", {"records": ["R1"], "prediction": f"down {LONE}"}),
    ("record_hypothesis", {"statement": f"a guess {LONE}", "records": ["R1"]}),
    ("search_evidence", {"query": "zx", f"sort{LONE}": 1}),
    ("search_evidence", {"query": "zx", "filters": {f"colour{LONE}": "red"}}),
    (f"fly_to_the_moon{LONE}", {"query": "zx"}),
    ("search_evidence", [f"zx {LONE}"]),
]


@pytest.mark.parametrize(("action", "arguments"), UNWRITABLE)
def test_text_that_cannot_be_written_as_utf8_is_replaced_not_raised(tmp_path, action, arguments):
    assert json.loads('"\\ud83d"') == LONE
    with pytest.raises(UnicodeEncodeError):
        LONE.encode("utf-8")
    box = toolbox()
    result = box.call(action, arguments)  # used to raise from the store, or to return what cannot be sent
    # The observation can be sent to a provider and the log line written to a file, as the agent does.
    assert json.loads(result.text.encode("utf-8")) == result.observation
    line = json.dumps(result.log, ensure_ascii=False)
    (tmp_path / "atlas_actions.jsonl").write_text(line + "\n", encoding="utf-8")
    assert LONE not in line and LONE not in result.text
    # What is logged is what was run: the arguments with the character replaced, not the ones given.
    assert (
        result.log["arguments"] == clean(arguments) != arguments or isinstance(action, str) and LONE in action
    )
    assert result.log["action"] == clean(action)
    assert "?" in json.dumps([result.log["action"], result.log["arguments"]], ensure_ascii=False)
    code = code_of(result)
    assert code in (None, "bad_argument", "action_disabled", "unknown_handle")
    assert result.log["charged"]["actions"] == (0 if code or action == "record_hypothesis" else 1)
    assert box.counters()["calls"] == 1


def test_cleaning_leaves_text_that_can_be_written_as_it_is():
    arguments = {
        "query": "IFN-γ in 🧫 cultures, naïve T cells",
        "filters": {"context_key": "ALPHA1", "is_cancer": True},
        "limit": 3,
        "nothing": None,
        "list": ["β", 2.5, {"δ": "ε"}],
    }
    cleaned = clean(arguments)
    assert (
        cleaned == arguments and cleaned is not arguments and cleaned["filters"] is not arguments["filters"]
    )
    assert clean(f"a{LONE}b") == "a?b" and clean({f"k{LONE}": [f"{LONE}"]}) == {"k?": ["?"]}
    assert clean(7) == 7 and clean(None) is None and clean({7: 1}) == {7: 1}
    # The log holds its own copy: changing the arguments afterwards does not change the log.
    box = toolbox()
    given = {"query": "ZX-17", "filters": {"context_key": "ALPHA1"}}
    logged = box.call("search_evidence", given).log["arguments"]
    given["filters"]["context_key"] = "BETA2"
    assert logged == {"query": "ZX-17", "filters": {"context_key": "ALPHA1"}}


def nested(levels: int, shape: str) -> Any:
    """A list or an object of `levels` levels, built without recursion: [[[...]]] or {"a": {"a": ...}}."""
    value: Any = [] if shape == "list" else {"a": 1}
    for _ in range(levels - 1):
        value = [value] if shape == "list" else {"a": value}
    return value


def levels_of(value: Any) -> int:
    """How many lists and objects stand inside each other in `value`, down its first chain of them
    (without recursion)."""
    levels = 0
    while isinstance(value, dict | list):
        levels += 1
        inner = list(value.values()) if isinstance(value, dict) else value
        value = next((item for item in inner if isinstance(item, dict | list)), None)
    return levels


@pytest.mark.parametrize("shape", ["list", "object"])
@pytest.mark.parametrize("levels", [3, MAX_NESTING - 1, MAX_NESTING, 990, 1000, 5000, 200_000])
def test_arguments_nested_however_deep_are_refused_not_raised(tmp_path, levels, shape):
    # json.loads accepts thousands of levels on this Python, and from 1000 on the call raised
    # RecursionError out of `clean`, which ran before the handler of last resort.
    box = toolbox(profile_of(budgets={"max_actions": 5, "max_reveals": 5}))
    arguments = {"query": "cells", "filters": nested(levels, shape)}
    assert levels_of(arguments) == levels + 1
    result = box.call("search_evidence", arguments)
    assert code_of(result) == "bad_argument" and len(result.text) < 400
    assert result.log["charged"] == {"actions": 0, "reveals": 0} and box.counters()["actions"] == 0
    # The log line can be written, as the agent writes it: what is logged is at most MAX_NESTING deep.
    line = json.dumps(result.log, ensure_ascii=False)
    (tmp_path / "atlas_actions.jsonl").write_text(line + "\n", encoding="utf-8")
    logged = result.log["arguments"]
    assert levels_of(logged) == min(levels + 1, MAX_NESTING) and logged["query"] == "cells"
    assert (tools.TOO_DEEP in line) == (levels + 1 > MAX_NESTING)
    # The trial goes on.
    assert code_of(box.call("search_evidence", {"query": "cells"})) is None


def test_cleaning_cuts_off_what_is_nested_deeper_than_an_argument_can_be():
    # MAX_NESTING levels, counting the arguments themselves, come back as they are; a list or an object
    # inside that many others is replaced by a word, whatever it held.
    for shape in ("list", "object"):
        kept = nested(MAX_NESTING, shape)
        assert clean(kept) == kept and levels_of(clean(kept)) == MAX_NESTING
        cut_off = clean(nested(MAX_NESTING + 1, shape))
        assert levels_of(cut_off) == MAX_NESTING and tools.TOO_DEEP in json.dumps(cut_off)
        assert tools.TOO_DEEP not in json.dumps(clean(kept))
        deep = clean(nested(300_000, shape))  # no stack to run out of
        assert levels_of(deep) == MAX_NESTING
    # Beside the deep value, everything else is kept and cleaned as before.
    mixed = clean({"query": f"zx {LONE}", "filters": nested(MAX_NESTING + 5, "object"), "limit": 3})
    assert mixed["query"] == "zx ?" and mixed["limit"] == 3 and levels_of(mixed) == MAX_NESTING
    # A string, a number and null are no nesting: a wide value is not a deep one.
    wide = {"records": [f"R{n}" for n in range(500)], "more": {str(n): [n] for n in range(500)}}
    assert clean(wide) == wide


def test_a_call_whose_name_or_arguments_cannot_even_be_cleaned_is_answered(monkeypatch, caplog):
    box = toolbox(profile_of(budgets={"max_actions": 5, "max_reveals": 5}))
    # A name of any type is an action that does not exist, not a fault.
    for name in (["search_evidence"], {"action": "search_evidence"}, 7, None, nested(5000, "list")):
        result = box.call(name, {"query": "cells"})
        assert code_of(result) == "action_disabled" and result.log["charged"]["actions"] == 0
        json.dumps(result.log)

    def broken(value: Any, *args: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    # Should `clean` itself fail, the handler of last resort answers: it runs inside it.
    monkeypatch.setattr(tools, "clean", broken)
    with caplog.at_level(logging.ERROR, logger="p2c_task_re.atlas.tools"):
        result = box.call("search_evidence", {"query": "cells"})
    assert result.observation == {
        "error": {"code": "bad_argument", "message": "the call could not be run; try other arguments"},
        "budget": {"actions_left": 5, "reveals_left": 5},
    }
    # Nothing that could not be cleaned is logged.
    assert (result.log["action"], result.log["arguments"]) == ("?", {})
    assert result.log["charged"] == {"actions": 0, "reveals": 0} and "RecursionError" in caplog.text
    assert box.counters()["calls"] == 6 and box.counters()["actions"] == 0


def test_a_fault_inside_an_action_is_answered_as_an_error_and_logged_with_its_traceback(monkeypatch, caplog):
    box = toolbox(profile_of(budgets={"max_actions": 5, "max_reveals": 5}))

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(box.view, "search_setup", broken)
    monkeypatch.setattr(box.view, "outcomes", broken)
    with caplog.at_level(logging.ERROR, logger="p2c_task_re.atlas.tools"):
        result = box.call("search_evidence", {"query": "ZX-17"})
        reveal = box.call("reveal_outcome", {"records": ["R1"]})
    for failed in (result, reveal):
        assert code_of(failed) == "bad_argument"
        assert failed.observation == {
            "error": {"code": "bad_argument", "message": "the call could not be run; try other arguments"},
            "budget": {"actions_left": 5, "reveals_left": 5},
        }
        assert failed.log["charged"] == {"actions": 0, "reveals": 0} and failed.log["revealed"] == []
    assert (
        box.counters()["actions"] == 0
        and box.revealed == []
        and box.counters()["errors"] == {"bad_argument": 2}
    )
    # Not swallowed: the log has the fault, the task and the action, with the traceback.
    assert "database disk image is malformed" in caplog.text and "Traceback" in caplog.text
    assert "task-1: search_evidence raised" in caplog.text and "malformed" not in result.text
    # The actions that do not pass the fault still answer.
    assert code_of(box.call("inspect_experiment", {"experiment": "E1"})) is None
    assert box.counters()["actions"] == 1


# --- by hand ------------------------------------------------------------------------------------------


def test_one_action_can_be_run_from_the_command_line(tmp_path, capsys):
    profile = tmp_path / "mini.yaml"
    profile.write_text(json.dumps({"name": "mini", "index": str(mini_index())}), encoding="utf-8")
    arguments = json.dumps({"query": "ZX-17", "limit": 2})
    assert tools.main([str(profile), "search_evidence", arguments, "task-1", PAPER_SUFFIX[1]]) == 0
    printed = capsys.readouterr()
    assert (
        len(json.loads(printed.out)["hits"]) == 2 and json.loads(printed.err)["action"] == "search_evidence"
    )
    assert tools.main([str(profile), "search_evidence", "{not json"]) == 1
    assert capsys.readouterr().err.startswith("error: ")
    missing = tmp_path / "missing.yaml"
    missing.write_text(json.dumps({"name": "missing", "index": str(tmp_path / "nowhere")}), encoding="utf-8")
    assert tools.main([str(missing), "search_evidence", arguments]) == 1
    assert tools.main([str(profile)]) == 2
    box = tools.open_toolbox(resolve_profile(load_profile(profile)), TASK)
    assert box.view.own_pids == {1} and len(box.specs()) == 8
