"""The experiment oracle's toolbox (exp_oracle/tools.py) on the synthetic mini atlas: the three tools, the
budget, forgiving names, the answer check per family, fitting, the audit, leakage, the guide and the
profiles. No model, no /lfs.

Run with `uv run pytest tests/test_exp_oracle_tools.py -q`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from atlas_fixtures import MINI_COUNTS, PAPER_SUFFIX, mini_index, mini_store, row_id

from p2c_task_re import families
from p2c_task_re.atlas.config import ProfileError
from p2c_task_re.atlas.config import load_profile as load_atlas_profile
from p2c_task_re.atlas.store import AtlasStore
from p2c_task_re.atlas.tools import check_arguments
from p2c_task_re.atlas.view import TaskRef
from p2c_task_re.exp_oracle import tools
from p2c_task_re.exp_oracle.config import OracleProfile, load_profile, resolve_profile
from p2c_task_re.exp_oracle.errors import OracleHarnessError
from p2c_task_re.exp_oracle.native_tasks import SPLIT_DATE
from p2c_task_re.exp_oracle.split import SplitView, open_view
from p2c_task_re.exp_oracle.tools import (
    ERROR_CODES,
    GUIDE,
    TOOLS,
    OracleResult,
    OracleToolbox,
    answer_problems,
    open_toolbox,
)
from p2c_task_re.llm import ToolSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN = REPO_ROOT / "docs" / "experiment_oracle_plan.md"
PROFILES = REPO_ROOT / "configs" / "exp_oracle"
TASK = TaskRef("task-8", PAPER_SUFFIX[8])  # a question from P8 (R55-R60, E19-E20)
F2_CORE = {"arms": ["up_arm", "down_arm"], "values": ["zx17", "qr5"]}
CORES = {
    "F1": {"markers": ["M3", "M5"], "classes": ["up", "down", "unchanged"]},
    "F2": F2_CORE,
    "F3": {"arms": ["a", "b", "c"]},
    "F4": {"options": ["A", "B", "C", "D"]},
    "F5": {},
    "F6": {**F2_CORE},
    "F7": {},
}
VALID = {
    "F1": {"markers": {"M3": "down", "M5": "up"}},
    "F2": {"arms": {"up_arm": "qr5", "down_arm": "zx17"}},
    "F3": {"ranking": [["a"], ["b", "c"]]},
    "F4": {"choice": "B"},
    "F5": {"mechanism_primary": "ZX-17 blocks M3", "key_entities": ["ZX-17", "M3"]},
    "F6": {"arms": {"up_arm": "qr5", "down_arm": "zx17"}, "state": "tolerant cells"},
    "F7": {"experiment": "GENEA knockout in ALPHA-1 cells"},
}
INVALID = {
    "F1": (
        {"markers": {"M3": "sideways", "M5": "up"}},
        "answer.markers.M3 must be one of: up, down, unchanged",
    ),
    "F2": ({"arms": {"up_arm": "qr5"}}, "answer.arms is missing down_arm"),
    "F3": ({"ranking": [["a", "z"]]}, "answer.ranking[0][1] must be one of: a, b, c"),
    "F4": ({"choice": "E"}, "answer.choice must be one of: A, B, C, D"),
    "F5": ({"mechanism_primary": "x", "key_entities": []}, "answer.key_entities must hold at least 1 items"),
    "F6": ({"arms": {"up_arm": "qr5", "down_arm": "zx17"}}, "answer is missing state"),
    "F7": ({"experiment": "x", "why": "y"}, "answer has a key the format does not: why"),
}


def profile_of(
    rules: tuple[str, ...] = ("source_paper",), blocklist: Path | None = None, **changes: Any
) -> OracleProfile:
    leakage: dict[str, Any] = {"rules": list(rules), **changes.pop("leakage", {})}
    if blocklist is not None:
        leakage["blocklist_path"] = str(blocklist)
    data = {"name": "mini-oracle", "index": str(mini_index()), "leakage": leakage, **changes}
    return OracleProfile.model_validate(data)


def toolbox_of(
    task: TaskRef = TASK, answer_schema: dict[str, Any] | None = None, **profile: Any
) -> OracleToolbox:
    return open_toolbox(profile_of(**profile), task, answer_schema)


def query(toolbox: OracleToolbox, **arguments: Any) -> OracleResult:
    return toolbox.call("query_experiment", arguments)


def error_of(result: OracleResult) -> str | None:
    return result.observation.get("error", {}).get("code")


# ---------------------------------------------------------------------------------------- the specs


def test_the_three_tools_are_offered_with_checkable_schemas():
    toolbox = toolbox_of(answer_schema=families.answer_fields_schema("F4", CORES["F4"]))
    specs = toolbox.specs()
    assert (
        [spec.name for spec in specs]
        == list(TOOLS)
        == ["query_experiment", "open_experiment", "submit_answer"]
    )
    assert all(isinstance(spec, ToolSpec) for spec in specs)
    wire = {spec.name: spec.parameters for spec in specs}
    assert "additionalProperties" not in json.dumps(wire)
    assert set(wire["query_experiment"]["properties"]) == {
        "agents", "knockdown", "overexpress", "mutate", "background", "cell", "species", "setting",
        "readouts", "conditions", "expect",
    }  # fmt: skip
    assert wire["open_experiment"]["required"] == ["experiment"]
    assert wire["submit_answer"]["properties"]["answer"]["properties"]["choice"]["enum"] == [
        "A",
        "B",
        "C",
        "D",
    ]
    assert wire["submit_answer"]["required"] == ["answer", "rationale"]
    # The schemas the toolbox checks with are those check_arguments reads.
    schemas = tools.argument_schemas(None)
    checked = check_arguments(schemas["query_experiment"], {"agents": ["ZX-17"], "species": "human"})
    assert checked == {"agents": ["ZX-17"], "species": "human"}
    assert schemas["submit_answer"]["properties"]["answer"] == {"type": "object"}
    assert "up to 2 real experiments" in specs[0].description


def plan_prompt() -> str:
    text = PLAN.read_text(encoding="utf-8")
    section = text[text.index("## 3. The system prompt") :]
    return section.split("```text\n", 1)[1].split("\n```", 1)[0]


def test_the_guide_is_the_plans_prompt_with_its_fill_ins():
    assert plan_prompt() == GUIDE
    toolbox = toolbox_of()  # P8 hidden: 18 experiments of 7 papers are visible
    experiments, papers = toolbox.visible_counts()
    assert (experiments, papers) == (MINI_COUNTS["experiments"] - 2, MINI_COUNTS["papers"] - 1)
    expected = plan_prompt().format(n_experiments=18, n_papers=7, k=2, max_calls=6, max_turns=10)
    assert toolbox.guide() == expected
    assert "{" not in toolbox.guide()
    custom = toolbox_of(oracle={"k": 3}, budgets={"max_calls": 4, "max_turns": 7})
    assert "up to 3\n  records" in custom.guide() and "- 4 oracle calls" in custom.guide()
    assert "and 7 replies" in custom.guide()


def test_counts_are_rounded_in_the_guide():
    assert tools._about(18) == "18"
    assert tools._about(999) == "999"
    assert tools._about(3444) == "about 3,400"
    assert tools._about(14994) == "about 15,000"
    assert tools._about(44523) == "about 45,000"


# ---------------------------------------------------------------------------------------- query


def test_a_query_returns_matches_pool_relaxed_and_the_budget_last():
    toolbox = toolbox_of()
    result = query(toolbox, agents=["ZX-17"], cell="ALPHA-1", readouts=["M3"], setting="in_vitro")
    observation = result.observation
    assert list(observation) == ["asked", "matches", "pool", "relaxed", "notes", "budget"]
    assert observation["budget"] == {"calls_left": 5, "replies_left": 10}
    assert observation["asked"]["perturbation"] == ["compound|zx17"]
    first = observation["matches"][0]
    assert list(first) == ["record", "experiment", "overall", "match", "setup", "outcome", "n_arms"]
    assert first["record"] == "R1" and first["experiment"] == "E1" and first["overall"] == "close"
    assert first["match"] == {
        "perturbation": "same", "extra": [], "missing": [], "cell": "same_line", "setting": "same",
        "readouts": {"M3": "reported"},
    }  # fmt: skip
    assert first["setup"] == {
        "state": "ALPHA-1 cells", "perturbation": "ZX-17 at 1 uM for 24 h", "keys": ["compound|zx17"],
        "context": "ALPHA-1 cells, in vitro", "setting": "in_vitro", "year": 2025, "confidence": "validated",
    }  # fmt: skip
    assert first["outcome"] == {
        "change": "marker M3 down 40%; viability unchanged",
        "end_state": "ALPHA-1 cells",
    }
    assert first["n_arms"] == 4
    assert len(observation["matches"]) == 2 and observation["relaxed"] == []
    assert result.text == tools.encode(observation) and result.submitted is None
    assert result.log["charged"] == 1 and result.log["labels"] == ["close", "close"]
    assert result.log["returned"]["records"] == {"R1": row_id(1, 0), "R13": row_id(2, 0)}
    assert toolbox.shown_eids == {1, 5} and toolbox.shown_rids == {1, 13}


def test_nothing_of_a_paper_or_an_end_state_is_shown():
    toolbox = toolbox_of(rules=())
    texts = [
        query(toolbox, agents=["ZX-17"], cell="ALPHA-1").text,
        query(toolbox, agents=["factor F9"], readouts=["M2"]).text,
        query(toolbox, readouts=["M4"], cell="epsilon macrophages").text,
    ]
    for eid in sorted(toolbox.shown_eids)[:2]:
        texts.append(toolbox.call("open_experiment", {"experiment": f"E{eid}"}).text)
    titles = [paper.title for paper in mini_store().papers()]
    for text in texts:
        for word in ('"paper"', '"title"', '"doi"', "10.64898", "end_text", "end_eid", "leads_to", "sibling"):
            assert word not in text
        assert not re.search(r'"P\d+"', text)
        assert not any(title in text for title in titles)


def test_errors_are_free_and_the_budget_runs_out():
    toolbox = toolbox_of(budgets={"max_calls": 2})
    assert error_of(query(toolbox)) == "bad_argument"  # no perturbation and no readout
    assert error_of(query(toolbox, agents=["ZX-17"], colour="blue")) == "bad_argument"
    assert error_of(toolbox.call("open_experiment", {"experiment": "E1"})) == "unknown_handle"
    assert error_of(toolbox.call("browse", {})) == "action_disabled"
    assert toolbox.calls_left == 2
    assert error_of(query(toolbox, agents=["ZX-17"])) is None
    assert error_of(query(toolbox, agents=["QR-5"])) is None
    assert toolbox.calls_left == 0
    exhausted = query(toolbox, agents=["ZX-17"])
    assert error_of(exhausted) == "budget_exhausted"
    assert exhausted.observation["budget"]["calls_left"] == 0 and exhausted.log["charged"] == 0
    counters = toolbox.counters()
    assert counters["calls"] == 7 and counters["charged"] == 2 and counters["queries"] == 2
    assert counters["errors"] == {
        "action_disabled": 1, "bad_argument": 2, "budget_exhausted": 1, "unknown_handle": 1,
    }  # fmt: skip
    assert set(counters["errors"]) <= set(ERROR_CODES)
    # submit_answer is free with no calls left.
    done = toolbox.call("submit_answer", {"answer": {"x": 1}, "rationale": "r"})
    assert done.submitted == {"answer": {"x": 1}, "rationale": "r"}


def test_conditions_and_expect_may_be_empty():
    # Plan section 4.1 gives these two logged fields only a maxLength.
    toolbox = toolbox_of()
    wire = {spec.name: spec.parameters for spec in toolbox.specs()}["query_experiment"]["properties"]
    assert wire["conditions"] == {
        "type": "string", "maxLength": 200, "description": "dose, time, comparator: logged, never matched",
    }  # fmt: skip
    assert wire["expect"] == {
        "type": "string", "maxLength": 300,
        "description": "what you expect, before you see it: logged, never checked",
    }  # fmt: skip
    assert error_of(query(toolbox, agents=["ZX-17"], conditions="", expect="")) is None
    assert toolbox.calls_left == 5
    too_long = query(toolbox, agents=["ZX-17"], conditions="x" * 201)
    assert error_of(too_long) == "bad_argument" and toolbox.calls_left == 5


def test_a_proposal_with_nothing_to_match_on_is_refused_and_free():
    toolbox = toolbox_of()
    for arguments in ({"agents": [" "]}, {"agents": [" "], "readouts": [" "]}, {"knockdown": ["  ", "\t"]}):
        result = query(toolbox, **arguments)
        assert error_of(result) == "bad_argument", arguments
        assert "a blank name does not count" in result.observation["error"]["message"]
    # Every agent was also given as background: once it is set aside, nothing is left to match on.
    cancelled = query(toolbox, agents=["ZX-17"], background=["ZX-17"])
    assert error_of(cancelled) == "bad_argument"
    message = cancelled.observation["error"]["message"]
    assert "compound|zx17 was also given as background" in message and "readouts" in message
    assert toolbox.calls_left == 6 and toolbox.counters()["charged"] == 0
    # With readouts left, the same background is a readout-mode query, and charged.
    assert error_of(query(toolbox, agents=["ZX-17"], background=["ZX-17"], readouts=["M3"])) is None
    assert toolbox.calls_left == 5


def test_replies_left_shows_in_every_observation():
    toolbox = toolbox_of()
    toolbox.replies_left = 3
    assert query(toolbox, agents=["ZX-17"]).observation["budget"] == {"calls_left": 5, "replies_left": 3}
    toolbox.replies_left = 1
    assert query(toolbox, colour="x").observation["budget"] == {"calls_left": 5, "replies_left": 1}


def test_forgiving_names_are_taken_and_echoed():
    toolbox = toolbox_of()
    result = query(toolbox, compounds="ZX-17", cell_line="ALPHA-1", knockout=["GENEA"])
    notes = result.observation["notes"]
    assert "compounds taken as agents" in notes and "cell_line taken as cell" in notes
    assert "knockout taken as knockdown" in notes and "agents taken as a list of one" in notes
    assert result.observation["asked"]["perturbation"] == ["compound|zx17", "gene|lof|GENEA"]
    gain = query(toolbox, gain_of_function=["GENEA"], cell_type="alpha carcinoma cell")
    assert gain.observation["asked"]["perturbation"] == ["gene|gof|GENEA"]
    assert "cell_type taken as cell" in gain.observation["notes"]
    twice = query(toolbox, cell="ALPHA-1", cell_line="ALPHA-1", agents=["ZX-17"])
    assert error_of(twice) == "bad_argument" and "give cell once" in twice.observation["error"]["message"]
    unknown = query(toolbox, agents=["ZX-17"], colour="blue")
    message = unknown.observation["error"]["message"]
    assert "unknown key in arguments: colour" in message and "agents, knockdown" in message
    for name in ("final_answer", "answer"):
        box = toolbox_of()
        submitted = box.call(name, {"answer": {"k": "v"}, "rationale": "because"})
        assert submitted.submitted == {"answer": {"k": "v"}, "rationale": "because"}
        assert f"{name} taken as submit_answer" in submitted.observation["notes"]
        assert submitted.log["tool"] == "submit_answer" and submitted.log["given_tool"] == name


def test_the_same_call_gives_the_same_text():
    arguments = {"agents": ["ZX-17"], "cell": "BETA-2", "readouts": ["M3", "viability"], "expect": "M3 down"}
    first, second = toolbox_of(), toolbox_of()
    assert query(first, **arguments).text == query(second, **arguments).text
    assert query(first, readouts=["M4"]).text == query(second, readouts=["M4"]).text


DETERMINISM_SCRIPT = """
import sys
sys.path.insert(0, sys.argv[1])
from test_exp_oracle_tools import query, toolbox_of
toolbox = toolbox_of()
for arguments in (
    {"agents": ["ZX-17", "QR-5"], "cell": "BETA-2", "readouts": ["M3", "M5"]},
    {"readouts": ["M4"], "cell": "epsilon macrophages"},
    {"knockdown": ["GENEA"], "overexpress": ["GENEB"], "species": "human"},
):
    print(query(toolbox, **arguments).text)
print(toolbox.call("open_experiment", {"experiment": "E4"}).text)
"""


def test_observations_are_byte_identical_across_processes():
    import os
    import subprocess

    outputs = []
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, "-c", DETERMINISM_SCRIPT, str(Path(__file__).parent)],
            capture_output=True, text=True, env=env, check=True, timeout=300,
        )  # fmt: skip
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1] and outputs[0].count("\n") == 4


def test_an_observation_is_fitted_to_max_result_chars():
    arguments = {"agents": ["ZX-17"], "cell": "ALPHA-1", "readouts": ["M3"], "conditions": "1 uM, 24 h"}
    whole = query(toolbox_of(rules=(), oracle={"k": 3}), **arguments)
    assert len(whole.observation["matches"]) == 3 and "dropped" not in whole.observation
    # The mini atlas's texts are short: a limit below the profile's floor of 2000 makes them too long.
    for limit in (len(whole.text) - 1, 1200, 800):
        toolbox = toolbox_of(rules=(), oracle={"k": 3})
        toolbox._max_chars = limit
        result = query(toolbox, **arguments)
        assert len(result.text) <= limit
        kept = [match["record"] for match in result.observation["matches"]]
        assert result.observation["dropped"] == {"matches": 3 - len(kept)} or len(kept) == 3
        assert result.log["labels"] == [match["overall"] for match in result.observation["matches"]]
        assert set(result.log["returned"]["records"]) == set(kept)
        assert toolbox.shown_rids == {int(handle[1:]) for handle in kept}
    assert len(kept) == 1  # at 800 one match is left
    assert toolbox.counters()["labels"]["close"] == 1
    # Too long whatever is cut: refused as any other call that cannot be answered, and free.
    toolbox = toolbox_of(rules=())
    toolbox._max_chars = 300
    refused = query(toolbox, **arguments)
    assert error_of(refused) == "bad_argument" and toolbox.calls_left == 6


# ---------------------------------------------------------------------------------------- open


def test_texts_are_shortened_when_dropping_is_not_enough():
    card = {
        "matches": [{"setup": {"perturbation": "x" * 500, "year": 2020}, "outcome": {"change": "y" * 900}}]
    }
    tools._shorten(card, 120)
    assert (
        len(card["matches"][0]["setup"]["perturbation"]) == 120
        and card["matches"][0]["setup"]["year"] == 2020
    )
    assert card["matches"][0]["outcome"]["change"].endswith("…")


def test_open_experiment_takes_only_experiments_shown_earlier():
    toolbox = toolbox_of()
    assert error_of(toolbox.call("open_experiment", {"experiment": "E1"})) == "unknown_handle"
    assert error_of(toolbox.call("open_experiment", {"experiment": "P1"})) == "bad_argument"
    query(toolbox, agents=["QR-5"], cell="ALPHA-1")
    assert 1 in toolbox.shown_eids
    opened = toolbox.call("open_experiment", {"experiment": "E1"}).observation
    assert list(opened) == ["experiment", "state", "year", "n_arms", "arms", "budget"]
    assert opened["n_arms"] == 4 and [arm["record"] for arm in opened["arms"]] == ["R3", "R1", "R2", "R4"]
    assert opened["arms"][0]["matched"] is True and "matched" not in opened["arms"][1]
    assert opened["arms"][1]["outcome"]["change"] == "marker M3 down 40%; viability unchanged"
    assert opened["state"]["name"] == "ALPHA-1 cells" and opened["year"] == 2025
    assert opened["budget"]["calls_left"] == 4
    # E2 was never shown (it is where R2 ends): its handle is refused, also through R2's arm.
    assert error_of(toolbox.call("open_experiment", {"experiment": "E2"})) == "unknown_handle"
    # A record shown earlier stands for its experiment.
    by_record = toolbox.call("open_experiment", {"experiment": "R1"})
    assert (
        by_record.observation["experiment"] == "E1"
        and "R1 taken as its experiment E1" in by_record.observation["notes"]
    )
    renamed = toolbox.call("open_experiment", {"experiment_id": "E1"})
    assert renamed.observation["experiment"] == "E1"


def test_open_experiment_lists_at_most_twelve_arms():
    assert tools.MAX_ARMS == 12
    toolbox = toolbox_of(rules=(), budgets={"max_result_chars": 2000})
    query(toolbox, agents=["ZX-17"], cell="ALPHA-1")
    opened = toolbox.call("open_experiment", {"experiment": "E1"})
    assert len(opened.text) <= 2000 and opened.observation["arms"][0]["record"] == "R1"


# ---------------------------------------------------------------------------------------- submit


@pytest.mark.parametrize("family", sorted(CORES))
def test_submit_answer_checks_the_answer_against_the_family_schema(family):
    schema = families.answer_fields_schema(family, CORES[family])
    assert answer_problems(schema, VALID[family]) == []
    wrong, problem = INVALID[family]
    assert any(found.startswith(problem) for found in answer_problems(schema, wrong)), answer_problems(
        schema, wrong
    )
    toolbox = toolbox_of(answer_schema=schema)
    refused = toolbox.call("submit_answer", {"answer": wrong, "rationale": "r"})
    assert error_of(refused) == "invalid_answer" and problem in refused.observation["error"]["message"]
    assert refused.submitted is None and toolbox.submitted is None and refused.log["charged"] == 0
    accepted = toolbox.call("submit_answer", {"answer": VALID[family], "rationale": "from R1"})
    assert accepted.submitted == {"answer": VALID[family], "rationale": "from R1"}
    assert accepted.observation["submitted"] is True and toolbox.submitted == accepted.submitted
    assert toolbox.counters()["invalid_answers"] == 1
    # The question is over: nothing more runs.
    assert error_of(query(toolbox, agents=["ZX-17"])) == "action_disabled"


def test_after_max_invalid_answers_the_next_is_taken_as_it_is():
    schema = families.answer_fields_schema("F4", CORES["F4"])
    toolbox = toolbox_of(answer_schema=schema)
    for _ in range(2):
        assert (
            error_of(toolbox.call("submit_answer", {"answer": {"choice": "Z"}, "rationale": "r"}))
            == "invalid_answer"
        )
    last = toolbox.call("submit_answer", {"answer": {"choice": "Z"}})
    assert last.submitted == {"answer": {"choice": "Z"}, "rationale": ""}
    assert last.observation["valid"] is False and last.log["valid_answer"] is False
    assert toolbox.counters()["invalid_answers"] == 3
    strict = toolbox_of(answer_schema=schema, answer={"max_invalid": 0})
    assert strict.call("submit_answer", {"answer": {"choice": "Z"}, "rationale": "r"}).submitted is not None


def test_submit_answer_needs_a_rationale_and_reads_an_answer_given_as_text():
    schema = families.answer_fields_schema("F4", CORES["F4"])
    toolbox = toolbox_of(answer_schema=schema)
    missing = toolbox.call("submit_answer", {"answer": {"choice": "A"}})
    assert (
        error_of(missing) == "invalid_answer"
        and "rationale is required" in missing.observation["error"]["message"]
    )
    as_text = toolbox.call("submit_answer", {"answer": '```json\n{"choice": "A"}\n```', "rationale": "r"})
    assert as_text.submitted == {"answer": {"choice": "A"}, "rationale": "r"}
    flat = toolbox_of(answer_schema=schema).call("submit_answer", {"choice": "C", "rationale": "r"})
    assert flat.submitted == {"answer": {"choice": "C"}, "rationale": "r"}
    extra = toolbox_of(answer_schema=schema).call(
        "submit_answer", {"answer": {"choice": "C"}, "rationale": "r", "x": 1}
    )
    assert error_of(extra) == "invalid_answer" and "unknown key: x" in extra.observation["error"]["message"]


# ---------------------------------------------------------------------------------------- audit


def test_a_row_of_the_own_paper_is_a_harness_fault():
    toolbox = toolbox_of(TaskRef("task-1", PAPER_SUFFIX[1]), rules=())
    with pytest.raises(OracleHarnessError, match="own paper"):
        query(toolbox, agents=["ZX-17"], cell="ALPHA-1")
    assert toolbox.log[-1]["audit_fault"] is True and toolbox.log[-1]["own_paper_records"] >= 1
    assert toolbox.calls_left == 6 and toolbox.shown_eids == set()
    logged = toolbox_of(TaskRef("task-1", PAPER_SUFFIX[1]), rules=(), audit_fault=False)
    result = query(logged, agents=["ZX-17"], cell="ALPHA-1")
    assert result.log["own_paper_records"] >= 1 and "own_paper_handles" in result.log
    assert logged.counters()["own_paper_records"] >= 1
    # The audit's own set holds the own paper too (read from the store by its pid, not from the View).
    assert set(result.log["own_paper_handles"]) <= set(result.log["blocklist_rows"])


def _forced_into_matches(toolbox: OracleToolbox, monkeypatch: pytest.MonkeyPatch, rid: int) -> None:
    """Make the toolbox's matcher put record `rid` (and its experiment) first, as a broken matcher would."""
    store = mini_store()
    record = store.record(rid)
    experiment = store.experiments([record.eid])[0]
    match = toolbox._matcher.match

    def leaky(resolved):
        result = match(resolved)
        result.matches[0].record, result.matches[0].experiment = record, experiment
        return result

    monkeypatch.setattr(toolbox._matcher, "match", leaky)


@pytest.mark.parametrize("rule", ["blocklist", "dated_on_or_after_question"])
def test_a_handle_the_view_hides_is_a_harness_fault(rule, tmp_path, monkeypatch):
    # Plan section 6: any own-paper or blocklist row in an observation is a harness fault. The View hides
    # these rows already; this is the backstop for a matcher that would read past it.
    store = mini_store()
    if rule == "blocklist":
        # The question is from P8; R1 and R2 of P1 are blocklisted as a companion's rows.
        task, hidden_rid = TASK, 1
        blocklist = tmp_path / "blocklist.json"
        blocked = [record.row_id for record in store.records([1, 2])]
        blocklist.write_text(json.dumps({TASK.task_id: blocked}), encoding="utf-8")
        profile: dict[str, Any] = {"rules": ("source_paper", "blocklist"), "blocklist": blocklist}
    else:
        # The question is from P6 (2026-03-05): P8 (2026-04-11) is dated after it, and R55 is P8's.
        task, hidden_rid = TaskRef("task-6", PAPER_SUFFIX[6]), 55
        profile = {"rules": ("source_paper", "dated_on_or_after_question")}
    toolbox = toolbox_of(task, **profile)
    assert toolbox.view.record(hidden_rid) is None
    _forced_into_matches(toolbox, monkeypatch, hidden_rid)
    with pytest.raises(OracleHarnessError, match="leakage rules hide"):
        query(toolbox, agents=["ZX-17"])
    line = toolbox.log[-1]
    assert line["audit_fault"] is True and f"R{hidden_rid}" in line["hidden_handles"]
    assert line["own_paper_records"] == 0  # not the own paper: the own-paper audit alone misses it
    assert toolbox.calls_left == 6 and toolbox.shown_rids == set() and toolbox.shown_eids == set()
    # Without audit_fault the observation is sent, and the handles are logged.
    logged = toolbox_of(task, audit_fault=False, **profile)
    _forced_into_matches(logged, monkeypatch, hidden_rid)
    result = query(logged, agents=["ZX-17"])
    assert result.observation["matches"][0]["record"] == f"R{hidden_rid}"
    assert f"R{hidden_rid}" in result.log["hidden_handles"] and "audit_fault" not in result.log


def test_a_visible_observation_logs_no_hidden_handle():
    result = query(toolbox_of(), agents=["ZX-17"], cell="ALPHA-1")
    assert error_of(result) is None and "hidden_handles" not in result.log
    assert "blocklist_rows" not in result.log


def write_blocklist(tmp_path: Path, entries: dict[str, list[int]]) -> Path:
    """A blocklist file {task_id: [row_id, ...]} of these records of the mini atlas."""
    store = mini_store()
    listed = {task: [record.row_id for record in store.records(rids)] for task, rids in entries.items()}
    path = tmp_path / "blocklist.json"
    path.write_text(json.dumps(listed), encoding="utf-8")
    return path


def test_the_audit_reads_the_blocklist_and_the_own_paper_from_the_store(tmp_path):
    # Plan section 6: the audit does not ask the View. The question is from P8 (R55-R60, E19-E20); R1 and
    # R2 of E1 (R1-R4) are blocklisted, and R2 ends in the state E2 (R5-R7) starts from.
    blocklist = write_blocklist(tmp_path, {TASK.task_id: [1, 2]})
    for rules in (("source_paper", "blocklist"), ("source_paper",), ()):
        found = tools.audit_rows(profile_of(rules, blocklist), TASK)
        assert found.rids == {1, 2, 5, 6, 7, 55, 56, 57, 58, 59, 60}, rules
        assert found.eids == {2, 19, 20}, rules  # E1 keeps visible records: it is not in the set
    whole = write_blocklist(tmp_path, {TASK.task_id: [1, 2, 3, 4]})
    assert tools.audit_rows(profile_of(("source_paper",), whole), TASK).eids == {1, 2, 19, 20}
    alone = tools.audit_rows(profile_of(("source_paper",)), TASK)
    assert (alone.rids, alone.eids) == (set(range(55, 61)), {19, 20})
    assert tools.audit_rows(profile_of(()), TaskRef("no-paper")).rids == set()


def test_a_blocklisted_row_is_a_harness_fault_with_the_blocklist_rule_off(tmp_path):
    # A profile that names a blocklist but leaves its rule out (or a View that would miss a row): the View
    # shows the row, and the audit still faults on it.
    top = query(toolbox_of(), agents=["ZX-17"], cell="ALPHA-1").observation["matches"][0]
    rid = int(top["record"][1:])
    blocklist = write_blocklist(tmp_path, {TASK.task_id: [rid]})
    toolbox = toolbox_of(rules=("source_paper",), blocklist=blocklist)
    assert toolbox.view.record(rid) is not None
    with pytest.raises(OracleHarnessError, match="blocklist") as raised:
        query(toolbox, agents=["ZX-17"], cell="ALPHA-1")
    assert f"R{rid}" in str(raised.value) and str(blocklist) in str(raised.value)
    line = toolbox.log[-1]
    assert line["audit_fault"] is True and line["blocklist_rows"] == [f"R{rid}"]
    assert "hidden_handles" not in line  # the View lets it through: only the audit catches it
    assert toolbox.calls_left == 6 and toolbox.shown_rids == set() and toolbox.shown_eids == set()
    # Without audit_fault the observation is sent, and the handles are logged and counted.
    logged = toolbox_of(rules=("source_paper",), blocklist=blocklist, audit_fault=False)
    result = query(logged, agents=["ZX-17"], cell="ALPHA-1")
    assert result.observation["matches"][0]["record"] == f"R{rid}"
    assert result.log["blocklist_rows"] == [f"R{rid}"] and "audit_fault" not in result.log
    query(logged, agents=["ZX-17"], cell="ALPHA-1")
    assert logged.counters()["blocklist_rows"] == 1  # distinct handles
    assert toolbox_of().counters()["blocklist_rows"] == 0


def test_an_experiment_a_blocklisted_row_ends_in_is_a_harness_fault(tmp_path, monkeypatch):
    # R2 ends in the state E2 starts from: E2 and its records R5-R7 are in the audit's set.
    blocklist = write_blocklist(tmp_path, {TASK.task_id: [2]})
    toolbox = toolbox_of(rules=("source_paper",), blocklist=blocklist)
    _forced_into_matches(toolbox, monkeypatch, 6)
    with pytest.raises(OracleHarnessError, match="blocklist"):
        query(toolbox, agents=["ZX-17"])
    assert {"R6", "E2"} <= set(toolbox.log[-1]["blocklist_rows"])


@pytest.mark.parametrize("rules", [("source_paper", "blocklist"), ("source_paper",)])
def test_a_blocklist_without_an_entry_for_the_task_is_a_clear_harness_error(rules, tmp_path):
    blocklist = write_blocklist(tmp_path, {"another-task": [1]})
    with pytest.raises(OracleHarnessError) as raised:
        toolbox_of(rules=rules, blocklist=blocklist)
    message = str(raised.value)
    assert "mini-oracle" in message and TASK.task_id in message and str(blocklist) in message
    assert "no entry" in message and "companions" in message
    blocklist.write_text(json.dumps({TASK.task_id: ["no-such-row"]}), encoding="utf-8")
    with pytest.raises(OracleHarnessError, match="another index"):
        toolbox_of(rules=rules, blocklist=blocklist)
    blocklist.write_text(json.dumps({TASK.task_id: "r1"}), encoding="utf-8")
    with pytest.raises(OracleHarnessError, match="list of row_ids"):
        toolbox_of(rules=rules, blocklist=blocklist)


def test_an_unreadable_blocklist_is_a_harness_error_with_the_rule_off(tmp_path):
    with pytest.raises(OracleHarnessError, match="cannot read the blocklist") as raised:
        toolbox_of(rules=("source_paper",), blocklist=tmp_path / "absent.json")
    assert ", task " in str(raised.value)  # every blocklist error names the task, as the others do


def test_profile_needs_the_audit_for_audit_fault():
    with pytest.raises(ValueError, match="audit_fault needs leakage.audit"):
        profile_of(leakage={"audit": False})
    assert profile_of(leakage={"audit": False}, audit_fault=False).audit_fault is False


def battery() -> list[tuple[str, dict[str, Any]]]:
    """Every query the property tests run: each agent, gene change, cell and readout of the mini atlas."""
    agents = ["ZX-17", "QR-5", "factor F9", "heat pulse 41C", "microbe K2", "ligand L4-β", "high-sigma diet"]
    cells = [
        None,
        "ALPHA-1",
        "BETA-2",
        "GAMMA-3",
        "delta T cells",
        "epsilon macrophages",
        "theta neurons",
        "liver",
    ]
    calls: list[tuple[str, dict[str, Any]]] = []
    for agent in agents:
        for cell in cells:
            calls.append(("query_experiment", {"agents": [agent], **({"cell": cell} if cell else {})}))
    for slot in ("knockdown", "overexpress", "mutate"):
        for gene in ("GENEA", "GENEB", "GENEC"):
            calls.append(("query_experiment", {slot: [gene], "readouts": ["M2", "M3"]}))
    for marker in ("M1", "M2", "M3", "M4", "M5", "M6", "M8", "M9", "viability"):
        calls.append(("query_experiment", {"readouts": [marker]}))
        calls.append(("query_experiment", {"readouts": [marker], "cell": "ALPHA-1"}))
    calls.append(("query_experiment", {"agents": ["ZX-17", "QR-5"], "cell": "BETA-2", "readouts": ["M3"]}))
    return calls


@pytest.mark.parametrize("pid", range(1, MINI_COUNTS["papers"] + 1))
def test_no_hidden_row_is_ever_shown(pid, tmp_path):
    # The question is from paper `pid`; a companion is blocked by row id: the first two records of the
    # next paper, and through them any experiment they end in.
    store = mini_store()
    other = pid % MINI_COUNTS["papers"] + 1
    companion = sorted(ref.rid for ref in store.refs_of_papers([other]))[:2]
    blocked = [record.row_id for record in store.records(companion)]
    blocklist = tmp_path / "blocklist.json"
    blocklist.write_text(json.dumps({f"task-{pid}": blocked}), encoding="utf-8")
    task = TaskRef(f"task-{pid}", PAPER_SUFFIX[pid])
    toolbox = toolbox_of(
        task, rules=("source_paper", "blocklist"), blocklist=blocklist, budgets={"max_calls": 999}
    )
    ends = [eid for eid in (store.outcomes(companion)[rid].end_eid for rid in companion) if eid is not None]
    hidden_rids = {ref.rid for ref in store.refs_of_papers([pid])} | set(companion)
    hidden_rids |= {ref.rid for eid in ends for ref in store.refs_of_experiment(eid)}
    hidden_eids = {experiment.eid for experiment in store.experiments_of_paper(pid)} | set(ends)
    for name, arguments in battery():
        result = toolbox.call(name, arguments)
        handles = re.findall(r'"([RE])(\d+)"', result.text)
        assert not {int(n) for letter, n in handles if letter == "R"} & hidden_rids, arguments
        assert not {int(n) for letter, n in handles if letter == "E"} & hidden_eids, arguments
    for eid in sorted(toolbox.shown_eids):
        result = toolbox.call("open_experiment", {"experiment": f"E{eid}"})
        assert error_of(result) is None
        assert not {int(n) for n in re.findall(r'"R(\d+)"', result.text)} & hidden_rids
    for eid in sorted(hidden_eids):
        assert error_of(toolbox.call("open_experiment", {"experiment": f"E{eid}"})) == "unknown_handle"
    counters = toolbox.counters()
    assert counters["own_paper_records"] == counters["own_paper_experiments"] == 0


# ---------------------------------------------------------------------------------------- the split


DATED = ("source_paper", "dated_on_or_after_question")


def visible_pids(toolbox: OracleToolbox) -> set[int]:
    return {paper.pid for paper in toolbox.view.papers([paper.pid for paper in mini_store().papers()])}


def test_split_before_hides_by_the_fixed_date_not_the_questions():
    # Train papers (dated before 2025-07-01): P1 (2025-03-14) and P7 (2025-06-30); P5 has no date.
    split = {"split_before": "2025-07-01", "leakage": {"undated": "drop"}}
    early = toolbox_of(TaskRef("task-1", PAPER_SUFFIX[1]), rules=DATED, **split)
    late = toolbox_of(TaskRef("task-7", PAPER_SUFFIX[7]), rules=DATED, **split)
    assert isinstance(early.view, SplitView) and early.view.describe()["split_before"] == "2025-07-01"
    assert visible_pids(early) == {7} and visible_pids(late) == {1}  # the whole split but the own paper
    assert any("split_before 2025-07-01: 6 papers" in note for note in early.view.notes)
    # The question's own date is not used: without split_before, the early question sees nothing.
    assert (
        visible_pids(toolbox_of(TaskRef("task-1", PAPER_SUFFIX[1]), rules=DATED, leakage={"undated": "drop"}))
        == set()
    )
    kept = toolbox_of(TaskRef("task-1", PAPER_SUFFIX[1]), rules=DATED, split_before="2025-07-01")
    assert visible_pids(kept) == {5, 7}  # undated: keep
    # An eval-split paper never reaches an observation, and the guide counts the split.
    for name, arguments in battery():
        result = early.call(name, arguments)
        assert not {int(n) for n in re.findall(r'"R(\d+)"', result.text)} - set(range(49, 55))
    assert early.visible_counts() == (2, 1)


def test_split_before_is_a_date_and_needs_the_dated_rule():
    assert profile_of(DATED, split_before="2025-07-01").split_before == "2025-07-01"
    for bad in ("2025-7-1", "2025-02-30", "July 2025", "2025-07-01T00:00"):
        with pytest.raises(ValueError, match="split_before must be a date"):
            profile_of(DATED, split_before=bad)
    with pytest.raises(ValueError, match="needs the dated_on_or_after_question rule"):
        profile_of(("source_paper",), split_before="2025-07-01")
    assert "split_before=2025-07-01" in profile_of(DATED, split_before="2025-07-01").summary()
    assert not isinstance(toolbox_of().view, SplitView)


def test_an_unquoted_split_date_in_yaml_is_read(tmp_path):
    path = tmp_path / "split.yaml"
    path.write_text(
        f"name: split\nindex: {mini_index()}\nleakage:\n  rules: [source_paper, dated_on_or_after_question]\n"
        "split_before: 2025-07-01\n",
        encoding="utf-8",
    )
    profile = load_profile(path)
    assert profile.split_before == "2025-07-01"
    assert (
        OracleProfile.model_validate(profile.model_dump(mode="json")) == profile
    )  # as a job file carries it


def test_a_split_view_checks_the_pinned_index_id():
    profile = profile_of(DATED, split_before="2025-07-01", index_id="0000000000000000")
    with pytest.raises(ProfileError, match="pins index_id 0000000000000000"):
        open_view(profile, TASK)


# ---------------------------------------------------------------------------------------- profiles, CLI


@pytest.mark.parametrize("name", ["m1_eval_ext", "m1_eval_r3", "native_train", "native_eval"])
def test_the_shipped_oracle_profiles_load(name):
    profile = load_profile(PROFILES / f"{name}.yaml")
    assert profile.name == name.replace("_", "-") and profile.oracle.k == 2
    assert profile.budgets.max_calls == 6 and profile.budgets.max_turns == 10
    assert profile.oracle.carrier_keys == [
        "biologic|ANTI-CD3E",
        "biologic|ANTI-CD28",
        "biologic|IL2",
        "compound|dmso",
    ]
    rules = {
        "m1_eval_ext": ["source_paper", "blocklist"],
        "m1_eval_r3": ["source_paper", "blocklist"],
        "native_train": ["source_paper", "dated_on_or_after_question", "blocklist"],
        "native_eval": ["source_paper", "blocklist"],
    }[name]
    assert profile.leakage.rules == rules
    assert Path(profile.index).name == ("p2c_v2_ext_r2" if name == "m1_eval_ext" else "p2c_v2_r3")
    if name.startswith("native"):
        assert profile.leakage.blocklist_path == Path("outputs/exp_oracle/native_companions_r3.json")
    if name == "native_train":
        # The whole train split, as the native tasks are split (plan section 7), not by each question's date.
        assert profile.leakage.undated == "drop" and profile.split_before == SPLIT_DATE
    else:
        assert profile.split_before is None
    index = REPO_ROOT / profile.index
    blocklist = profile.leakage.blocklist_path
    if not index.is_dir() or (blocklist is not None and not (REPO_ROOT / blocklist).is_file()):
        pytest.skip("the index or the blocklist is not built here")
    assert resolve_profile(profile, REPO_ROOT).index_id == profile.index_id


def real_native_profile(name: str) -> OracleProfile:
    profile = load_profile(PROFILES / f"{name}.yaml")
    if not (REPO_ROOT / profile.index).is_dir() or not (REPO_ROOT / profile.leakage.blocklist_path).is_file():
        pytest.skip("the r3 index or the native companion blocklist is not built here")
    return resolve_profile(profile, REPO_ROOT)


def test_native_eval_hides_the_hand_listed_companion():
    # 2025.10.23.684131 is a companion of 2025.10.28.685153 (docs/atlas_harness.md); its R9257 was the top
    # match of this query under source_paper alone.
    task = TaskRef("native-ta-2025.10.28.685153-e12332", "2025.10.28.685153")
    toolbox = open_toolbox(real_native_profile("native_eval"), task, None)
    assert toolbox.view.record(9257) is None
    result = query(toolbox, agents=["poly(I:C)"], cell="spongiotrophoblast")
    assert error_of(result) is None and "R9257" not in result.text
    assert all(match["record"] != "R9257" for match in result.observation["matches"])


def test_the_audit_catches_a_companion_row_on_m1_ext_with_the_blocklist_rule_off():
    # The reviewer's misconfigured profile: m1_eval_ext names its blocklist but leaves the rule out, so
    # the View shows the companion's R200 for temozolomide. The audit reads the blocklist itself.
    profile = real_native_profile("m1_eval_ext")
    misconfigured = profile.model_copy(
        update={"leakage": profile.leakage.model_copy(update={"rules": ["source_paper"]})}
    )
    task = TaskRef("2026.05.07.723296-f4-bwd-01", "2026.05.07.723296")
    toolbox = open_toolbox(misconfigured, task, None)
    assert toolbox.view.record(200) is not None
    with pytest.raises(OracleHarnessError, match="blocklist"):
        query(toolbox, agents=["temozolomide"])
    assert "R200" in toolbox.log[-1]["blocklist_rows"] and toolbox.calls_left == 6
    # Under the shipped profile the View hides R200, and the same query is sent.
    shipped = open_toolbox(profile, task, None)
    result = query(shipped, agents=["temozolomide"])
    assert error_of(result) is None and "R200" not in result.text and "blocklist_rows" not in result.log


@pytest.mark.parametrize("name", ["m1_eval_ext", "m1_eval_r3", "native_eval"])
def test_the_audit_set_is_hidden_by_the_view_under_the_shipped_profiles(name):
    # No false fault: everything the audit faults on, the shipped profile's View hides, for every task
    # whose blocklist entry is not empty (and the M1 tasks, whose own paper r3 holds for 6 of 35).
    profile = real_native_profile(name)
    listed = json.loads(Path(profile.leakage.blocklist_path).read_text(encoding="utf-8"))
    tasks = [task for task, rows in listed.items() if rows or name.startswith("m1")]
    store = AtlasStore.open(profile.index)
    assert tasks
    for task_id in tasks:
        paper = re.search(r"\d{4}\.\d{2}\.\d{2}\.\d{6}", task_id).group(0)
        toolbox = open_toolbox(profile, TaskRef(task_id, paper), None)
        found = tools.audit_rows(profile, toolbox.view.task)
        assert set(store.rids_of_row_ids(listed[task_id]).values()) <= found.rids, task_id
        assert toolbox.view.records(sorted(found.rids)) == [], task_id
        assert toolbox.view.experiments(sorted(found.eids)) == [], task_id


def test_native_train_sees_the_whole_train_split_whatever_the_questions_date():
    profile = real_native_profile("native_train")
    store = AtlasStore.open(profile.index)
    papers = store.papers()
    guides = set()
    for task in (
        TaskRef("native-ta-2019.12.13.875369-e11094", "2019.12.13.875369"),  # the earliest train paper
        TaskRef("native-ta-2025.10.28.685153-e12332", "2025.10.28.685153"),  # an eval task, for contrast
    ):
        toolbox = open_toolbox(profile, task, None)
        visible = toolbox.view.papers([paper.pid for paper in papers])
        assert all(paper.doi_date is not None and paper.doi_date < SPLIT_DATE for paper in visible)
        experiments, n_papers = toolbox.visible_counts()
        assert 10_500 <= experiments <= 11_500 and 2_500 <= n_papers <= 2_546
        guides.add(toolbox.guide())
    assert len(guides) == 1  # the same counts, as the guide rounds them


def test_the_v1_hidden_atlas_profile_hides_the_companions_and_the_paper_identity():
    profile = load_atlas_profile(REPO_ROOT / "configs" / "atlas" / "v1_hidden_ext.yaml")
    oracle = load_profile(PROFILES / "m1_eval_ext.yaml")
    assert profile.leakage.rules == ["source_paper", "blocklist"] and profile.leakage.hide_paper_identity
    assert profile.leakage.blocklist_path == oracle.leakage.blocklist_path
    assert (profile.index, profile.index_id) == (oracle.index, oracle.index_id)
    source = load_atlas_profile(REPO_ROOT / "configs" / "atlas" / "source_paper_ext.yaml")
    assert profile.actions == source.actions and profile.budgets == source.budgets


def test_the_command_line_runs_one_tool(tmp_path, capsys):
    path = tmp_path / "mini.yaml"
    path.write_text(
        f"name: mini\nindex: {mini_index()}\nleakage:\n  rules: [source_paper]\n", encoding="utf-8"
    )
    arguments = json.dumps({"agents": ["ZX-17"], "cell": "ALPHA-1"})
    assert tools.main([str(path), "query_experiment", arguments, "t", PAPER_SUFFIX[1]]) == 0
    out, err = capsys.readouterr()
    observation = json.loads(out)
    assert observation["matches"][0]["record"] == "R13" and json.loads(err)["tool"] == "query_experiment"
    assert tools.main([str(path), "open_experiment", '{"experiment": "E5"}', "t", PAPER_SUFFIX[1]]) == 0
    assert json.loads(capsys.readouterr()[0])["experiment"] == "E5"
    assert tools.main([str(path)]) == 2
    assert tools.main([str(tmp_path / "absent.yaml"), "query_experiment", "{}"]) == 1
