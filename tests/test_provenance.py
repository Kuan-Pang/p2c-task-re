"""V1 provenance (gates/provenance.py; docs/pipeline.md §3 row V1).

The hand-built F4 example passes: its target fact and its seven paper groundings are verbatim paper text, the
target in a Results section. Each failure mode is then made by breaking one record: a target quote that is
not in the paper, a target that is not reported, a grounding quote that does not locate.
"""

from __future__ import annotations

from typing import Any

import pytest
from m1_helpers import fake_context, fixture_candidate

from p2c_task_re.gates import provenance
from p2c_task_re.records import Candidate


def no_model(role, spec, user, system, schema):
    raise AssertionError("V1 makes no model call")


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    return fake_context(tmp_path, monkeypatch, no_model)


def with_fact(cand: Candidate, fact_id: str, **changes: Any) -> Candidate:
    facts = cand.facts.model_copy(deep=True)
    fact = facts.fact(fact_id)
    for key, value in changes.items():
        setattr(fact, key, value)
    return cand.model_copy(update={"facts": facts})


def with_grounding(cand: Candidate, criterion_id: str, quote: str) -> Candidate:
    recipe = cand.recipe.model_copy(deep=True)
    for criterion in recipe.criteria:
        if criterion["id"] == criterion_id:
            criterion["grounding"]["quote"] = quote
    return cand.model_copy(update={"recipe": recipe})


def test_the_hand_built_example_passes(tmp_path, ctx) -> None:
    result = provenance.run(ctx, fixture_candidate(tmp_path))

    assert result.gate == "V1"
    assert result.passed, result.feedback
    assert result.feedback is None and not result.fatal and result.cost_usd == 0.0
    [target] = result.details["targets"]
    assert (target["fact_id"], target["located"], target["section"]) == ("f08", True, "results")
    assert len(result.details["groundings"]) == 7
    assert all(g["located"] for g in result.details["groundings"])


def test_a_target_quote_that_is_not_paper_text_fails(tmp_path, ctx) -> None:
    cand = with_fact(
        fixture_candidate(tmp_path), "f08", quote="SGC3027 lowered CD8+ cells to 11% of control."
    )
    result = provenance.run(ctx, cand)

    assert not result.passed and not result.fatal
    assert "target fact f08: its quote is not in the paper text" in result.feedback
    assert "SGC3027 lowered CD8+ cells to 11% of control." in result.feedback


def test_stale_offsets_fall_back_to_locating_the_quote(tmp_path, ctx) -> None:
    cand = with_fact(fixture_candidate(tmp_path), "f08", start=0, end=40)
    result = provenance.run(ctx, cand)

    assert result.passed, result.feedback
    assert result.details["targets"][0]["section"] == "results"


def test_a_target_outside_results_and_legends_fails(tmp_path, ctx) -> None:
    cand = fixture_candidate(tmp_path)
    recipe = cand.recipe.model_copy(
        update={"target_fact_ids": ["f36"], "withheld_fact_ids": [*cand.recipe.withheld_fact_ids, "f36"]}
    )
    result = provenance.run(ctx, cand.model_copy(update={"recipe": recipe}))

    assert not result.passed
    assert "target fact f36: its quote is in the abstract text, not Results or a figure legend" in (
        result.feedback
    )


def test_a_target_the_fact_sheet_marks_unreported_fails(tmp_path, ctx) -> None:
    cand = with_fact(fixture_candidate(tmp_path), "f08", reported=False)
    result = provenance.run(ctx, cand)

    assert not result.passed
    assert "cannot be a gold source" in result.feedback


def test_a_grounding_quote_that_does_not_locate_fails(tmp_path, ctx) -> None:
    cand = with_grounding(
        fixture_candidate(tmp_path), "d4", "Both PRMT7 forms bound p65 identically in vitro."
    )
    result = provenance.run(ctx, cand)

    assert not result.passed and not result.fatal
    assert result.feedback.startswith(
        "V1 provenance:\n- criterion d4: its grounding quote is not in the paper"
    )
    assert [g["criterion"] for g in result.details["groundings"] if not g["located"]] == ["d4"]


def test_a_grounding_quote_differing_only_in_whitespace_and_dashes_locates(tmp_path, ctx) -> None:
    cand = fixture_candidate(tmp_path)
    quote = next(c for c in cand.recipe.criteria if c["id"] == "d1")["grounding"]["quote"]
    cand = with_grounding(cand, "d1", "  " + quote.replace("-", "–").replace(" ", "\n  ") + " ")
    assert provenance.run(ctx, cand).passed


def test_instruction_and_k_premise_groundings_are_not_v1s_to_check(tmp_path, ctx) -> None:
    cand = fixture_candidate(tmp_path)
    recipe = cand.recipe.model_copy(deep=True)
    recipe.criteria[0]["grounding"] = {"source": "k_premise", "text": "not paper text"}
    recipe.criteria[1]["grounding"] = {"source": "instruction", "quote": "not paper text either"}
    result = provenance.run(ctx, cand.model_copy(update={"recipe": recipe}))

    assert result.passed
    assert len(result.details["groundings"]) == 5


def test_every_problem_is_listed_at_once(tmp_path, ctx) -> None:
    cand = with_fact(fixture_candidate(tmp_path), "f08", quote="Not in the paper at all.")
    cand = with_grounding(cand, "d2", "Nor is this.")
    result = provenance.run(ctx, cand)

    assert len(result.details["problems"]) == 2
    assert result.summary.startswith("2 quote(s) failed provenance")
