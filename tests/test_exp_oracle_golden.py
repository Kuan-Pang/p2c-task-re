"""Golden examples of the experiment oracle on the REAL indexes (docs/experiment_oracle_plan.md, section 5),
and the leakage replay of the 35 M1 tasks. Read-only; skipped where outputs/atlas/p2c_v2_r3 is not built.

Run with `uv run pytest tests/test_exp_oracle_golden.py -q`.

The examples are frozen to the index ids the profiles pin. The M1 profile's tests also need the companion
blocklist (outputs/exp_oracle/m1_companions_ext.json, `python -m p2c_task_re.exp_oracle.companions`) and
are skipped without it.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from p2c_task_re.atlas.store import AtlasStore
from p2c_task_re.atlas.view import TaskRef, paper_key
from p2c_task_re.exp_oracle.config import OracleProfile, load_profile, resolve_profile
from p2c_task_re.exp_oracle.tools import OracleToolbox, open_toolbox

REPO_ROOT = Path(__file__).resolve().parents[1]
R3 = REPO_ROOT / "outputs" / "atlas" / "p2c_v2_r3"
EXT = REPO_ROOT / "outputs" / "atlas" / "p2c_v2_ext_r2"
PROFILES = REPO_ROOT / "configs" / "exp_oracle"
M1_TASKS = REPO_ROOT / "outputs" / "datasets" / "m1_bench_defs_rewardkit"
TASK_A = "2025.08.30.673282-f2-bwd-02"
PROPOSAL_A = {"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"], "setting": "in_vitro"}
PROPOSAL_B = {"agents": ["TNF-alpha"], "cell": "THP-1 macrophage", "readouts": ["NFκB", "IL-6"]}

pytestmark = pytest.mark.skipif(not (R3 / "atlas.sqlite").is_file(), reason="the r3 index is not built here")


def profile(name: str, **budgets: Any) -> OracleProfile:
    found = resolve_profile(load_profile(PROFILES / f"{name}.yaml"), REPO_ROOT)
    if budgets:
        found = found.model_copy(update={"budgets": found.budgets.model_copy(update=budgets)})
    return found


def r3_profile() -> OracleProfile:
    """native_eval with its source_paper rule only. The examples are not native tasks, so the native
    companion blocklist has no entry for them; none of their papers is in the hand list."""
    found = profile("native_eval")
    return found.model_copy(
        update={
            "leakage": found.leakage.model_copy(update={"rules": ["source_paper"], "blocklist_path": None})
        }
    )


def m1_profile(**budgets: Any) -> OracleProfile:
    loaded = load_profile(PROFILES / "m1_eval_ext.yaml")
    if not (EXT / "atlas.sqlite").is_file() or not (REPO_ROOT / loaded.leakage.blocklist_path).is_file():
        pytest.skip("the ext index or the M1 companion blocklist is not built here")
    return profile("m1_eval_ext", **budgets)


def query(toolbox: OracleToolbox, arguments: dict[str, Any]) -> dict[str, Any]:
    result = toolbox.call("query_experiment", arguments)
    assert "error" not in result.observation, result.observation
    return result.observation


# ---------------------------------------------------------------------------------------- example A


def check_example_a(observation: dict[str, Any], pool: tuple[int, int]) -> None:
    assert observation["asked"]["perturbation"] == ["compound|jq1"]
    assert observation["asked"]["cell"] == "ASPC1 (human, pancreatic ductal adenocarcinoma cell, tumor)"
    first = observation["matches"][0]
    assert first["record"] == "R10535" and first["experiment"] == "E3712" and first["overall"] == "related"
    assert first["match"]["perturbation"] == "same" and first["match"]["cell"] == "same_lineage"
    assert first["match"]["readouts"] == {"BRD2": "not_reported"}
    assert "MYC protein" in first["outcome"]["change"]
    assert (observation["pool"]["records"], observation["pool"]["papers"]) == pool
    assert observation["pool"]["readout_reported"] == {"BRD2": 0}
    assert observation["relaxed"] == [
        "cell: no visible JQ1 record in ASPC1 or another pancreatic ductal adenocarcinoma cell",
        "readout: no visible JQ1 record reports BRD2",
    ]
    assert all(match["overall"] == "related" for match in observation["matches"])


def test_example_a_on_r3():
    toolbox = open_toolbox(r3_profile(), TaskRef(TASK_A, "2025.08.30.673282"), None)
    check_example_a(query(toolbox, PROPOSAL_A), (38, 14))


def test_example_a_under_the_m1_profile():
    toolbox = open_toolbox(m1_profile(), TaskRef(TASK_A, "2025.08.30.673282"), None)
    assert toolbox.view.describe()["hidden_papers"] == 1
    check_example_a(query(toolbox, PROPOSAL_A), (44, 17))


# ---------------------------------------------------------------------------------------- example B


def test_example_b_an_independent_close_analog():
    toolbox = open_toolbox(r3_profile(), TaskRef("held-out-R14570", "2025.11.20.689631"), None)
    assert toolbox.view.record(14570) is None  # the held-out record's paper is hidden
    observation = query(toolbox, PROPOSAL_B)
    assert observation["asked"]["perturbation"] == ["biologic|TNF"]
    assert observation["asked"]["cell"].startswith("THP1 (human")
    first, second = observation["matches"]
    assert (first["record"], second["record"]) == ("R38864", "R18617")
    for match in (first, second):
        assert match["overall"] == "close"
        assert match["match"]["perturbation"] == "same" and match["match"]["cell"] == "same_line"
        assert match["match"]["readouts"]["NFκB"] == "reported"
    assert (
        first["setup"]["confidence"] == "validated" and second["setup"]["confidence"] == "single_experiment"
    )
    assert (
        "NF-κB p65" in first["outcome"]["change"] and "NFκB pathway activation" in second["outcome"]["change"]
    )
    assert observation["relaxed"] == []


def test_cells_resolve_on_the_real_index():
    toolbox = open_toolbox(r3_profile(), TaskRef("cells", "2025.11.20.689631"), None)
    matcher = toolbox._matcher
    from p2c_task_re.exp_oracle.matcher import Proposal

    pdac = matcher.resolve(Proposal(agents=("JQ1",), cell="PDAC")).cell
    assert pdac.step == 3 and "pancreatic ductal adenocarcinoma cell" in pdac.cell_type_names
    u373 = matcher.resolve(Proposal(agents=("temozolomide",), cell="U373")).cell
    assert u373.step in (1, 2)
    macrophage = matcher.resolve(Proposal(agents=("LPS",), cell="primary human macrophages")).cell
    assert macrophage.step == 3 and macrophage.cell_type_names == ("macrophage",)


# ---------------------------------------------------------------------------------------- leakage replay


def m1_tasks() -> list[Path]:
    return sorted(path.parent for path in M1_TASKS.glob("*/task.toml"))


def strong_proposals(store: AtlasStore, paper_id: str, instruction: str) -> list[dict[str, Any]]:
    """Three proposals as close to the question's own experiment as its instruction allows: the agents and
    genes of the question's own paper that the instruction names (the most named first), and its cell."""
    own = [paper.pid for paper in store.papers() if paper_key(paper.doi_suffix) == paper_key(paper_id)]
    refs = store.refs_of_papers(own)
    agents = store.perturbagens([ref.rid for ref in refs])
    lowered = instruction.lower()

    def named(name: str) -> bool:
        return bool(name) and re.search(rf"(?<![\w-]){re.escape(name.lower())}(?![\w-])", lowered) is not None

    counts: Counter[tuple[str, str]] = Counter()
    for found in agents.values():
        for agent in found:
            key = agent.perturbagen_key
            if key.startswith("disease_state|"):
                continue
            part = key.split("|")[-1]
            if named(agent.name) or named(part):
                counts[(key, agent.name if named(agent.name) else part)] += 1
    if not counts:  # nothing named: the paper's own commonest keys
        for found in agents.values():
            for agent in found:
                if not agent.perturbagen_key.startswith("disease_state|"):
                    counts[(agent.perturbagen_key, agent.name)] += 1
    chosen = [pair for pair, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))][:3]
    experiments = store.experiments(sorted({ref.eid for ref in refs}))
    lines = [e.cell_line for e in experiments if e.cell_line and named(e.cell_line)]
    cell = (
        Counter(lines).most_common(1)[0][0]
        if lines
        else Counter(e.cell_type for e in experiments).most_common(1)[0][0]
    )

    def slot(key: str, name: str) -> dict[str, list[str]]:
        parts = key.split("|")
        if parts[0] == "gene" and len(parts) == 3:
            return {{"lof": "knockdown", "gof": "overexpress", "mut": "mutate"}[parts[1]]: [parts[2]]}
        return {"agents": [name[:80]]}

    proposals = []
    for place, (key, name) in enumerate(chosen):
        proposal: dict[str, Any] = {"cell": cell[:80]} if place < 2 else {}
        proposal |= slot(key, name)
        if place == 1 and chosen:
            first_key, first_name = chosen[0]
            for slot_name, names in slot(first_key, first_name).items():
                proposal[slot_name] = [*proposal.get(slot_name, []), *names][:3]
        proposals.append(proposal)
    return proposals or [{"cell": cell[:80], "readouts": ["proliferation"]}]


def replay(oracle: OracleProfile, blocklist: dict[str, list[str]] | None) -> dict[str, int]:
    """Every M1 task's strong proposals, and every experiment they show opened. Fails on any row of the
    question's own paper (the toolbox raises) or of a companion it lists."""
    store = AtlasStore.open(oracle.index)
    totals: Counter[str] = Counter()
    for folder in m1_tasks():
        metadata = tomllib.loads((folder / "task.toml").read_text(encoding="utf-8"))["metadata"]
        task = TaskRef(folder.name, metadata["paper_id"])
        toolbox = open_toolbox(oracle, task, None)
        instruction = (folder / "instruction.md").read_text(encoding="utf-8")
        for proposal in strong_proposals(store, metadata["paper_id"], instruction):
            toolbox.call("query_experiment", proposal)
        for eid in sorted(toolbox.shown_eids):
            toolbox.call("open_experiment", {"experiment": f"E{eid}"})
        companions = set(blocklist.get(folder.name, [])) if blocklist is not None else set()
        for entry in toolbox.log:
            shown = set(entry["returned"]["records"].values())
            assert not shown & companions, (folder.name, sorted(shown & companions))
        counters = toolbox.counters()
        assert counters["own_paper_records"] == counters["own_paper_experiments"] == 0, folder.name
        totals["tasks"] += 1
        totals["records_shown"] += len(toolbox.shown_rids)
        totals["queries"] += counters["queries"]
    return dict(totals)


def test_the_35_m1_tasks_show_no_own_paper_and_no_companion_row():
    if not m1_tasks():
        pytest.skip("the M1 dataset is not here")
    oracle = m1_profile(max_calls=99)
    blocklist = json.loads((REPO_ROOT / oracle.leakage.blocklist_path).read_text(encoding="utf-8"))
    totals = replay(oracle, blocklist)
    assert totals["tasks"] == 35 and totals["records_shown"] > 35


def test_the_35_m1_tasks_show_no_own_paper_row_on_ext_with_the_source_paper_hidden():
    if not m1_tasks() or not (EXT / "atlas.sqlite").is_file():
        pytest.skip("the M1 dataset or the ext index is not here")
    oracle = load_profile(PROFILES / "m1_eval_ext.yaml")
    leakage = oracle.leakage.model_copy(update={"rules": ["source_paper"], "blocklist_path": None})
    oracle = resolve_profile(oracle.model_copy(update={"leakage": leakage}), REPO_ROOT)
    oracle = oracle.model_copy(update={"budgets": oracle.budgets.model_copy(update={"max_calls": 99})})
    assert replay(oracle, None)["tasks"] == 35
