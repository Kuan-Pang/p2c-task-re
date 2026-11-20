"""The M1 records and the shared fixtures (docs/pipeline.md §7, PLAN §3).

Two halves: the fixtures in tests/fixtures/m1/ load into `records` models and agree with the hand-built
F4 example task they describe, and the records' own rules hold — the Recipe validators, `strict_schema`,
and the `context` helpers every stage uses (`ask_json`, `load_prompt`, `fill`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from m1_helpers import (
    EXAMPLE_TASK,
    PAPER_ID,
    SEED_ID,
    TASK_ID,
    fake_context,
    fixture_attack,
    fixture_candidate,
    fixture_extraction,
    fixture_facts,
    fixture_paper,
    fixture_recipe,
    fixture_seed,
    reply,
    write_attack,
)
from pydantic import BaseModel, ValidationError

from p2c_task_re.context import StageError, fill, load_prompt, parse_json_object
from p2c_task_re.grading import grade
from p2c_task_re.records import REPORTED_SECTIONS, Recipe, Step, strict_schema
from p2c_task_re.stages.package import strip_canary
from p2c_task_re.text import locate_quote, section_at

ABLATIONS = Path(__file__).resolve().parent / "fixtures" / "ablations" / TASK_ID

PROMPT = """A note for the reader, dropped when the file is loaded.

## system
You are a {{ROLE}}.

## user
Facts:
{{FACTS}}
"""


@pytest.fixture(scope="module")
def paper():
    return fixture_paper()


@pytest.fixture(scope="module")
def facts():
    return fixture_facts()


@pytest.fixture(scope="module")
def recipe():
    return fixture_recipe()


@pytest.fixture(scope="module")
def rubric() -> dict[str, Any]:
    return json.loads((EXAMPLE_TASK / "tests" / "rubric.json").read_text())


@pytest.fixture(scope="module")
def gold() -> dict[str, Any]:
    return json.loads((EXAMPLE_TASK / "tests" / "gold.json").read_text())


@pytest.fixture(scope="module")
def question_md() -> str:
    return (EXAMPLE_TASK / "tests" / "question.md").read_text()


@pytest.fixture(scope="module")
def background(question_md) -> str:
    return question_md.split("# Question", 1)[0]


@pytest.fixture
def prompt_file(tmp_path) -> Path:
    path = tmp_path / "prompt.md"
    path.write_text(PROMPT)
    return path


# ------------------------------------------------------------------------------------ the fact sheet


def test_every_fact_quote_is_verbatim_at_its_offsets_in_the_section_it_names(paper, facts):
    for fact in facts.facts:
        assert paper.text[fact.start : fact.end] == fact.quote, fact.fact_id
        assert locate_quote(paper.text, fact.quote) == (fact.start, fact.end), fact.fact_id
        section = section_at(paper.sections, fact.start)
        assert section is not None and section.kind == fact.section, fact.fact_id
        assert fact.reported == (fact.section in REPORTED_SECTIONS), fact.fact_id


def test_the_fact_sheet_is_for_this_paper_with_unique_ids_and_known_triplets(facts):
    assert facts.paper_id == PAPER_ID
    ids = [fact.fact_id for fact in facts.facts]
    assert sorted(ids) == sorted(set(ids))
    indices = {triplet.index for triplet in fixture_extraction().triplets}
    for fact in facts.facts:
        assert set(fact.triplets) <= indices, fact.fact_id
    for check in facts.triplets:
        assert check.index in indices
        assert check.fact_ids and all(facts.fact(fact_id) for fact_id in check.fact_ids)
        assert check.note


def test_the_triplets_the_f4_and_f5_examples_use_are_verified(facts):
    for index in (9, 10, 12, 13, 15, 16, 17, 18):
        assert facts.verified(index), index
    # The F4 target (SGC3027) is reported once: no second system or assay repeats that arm.
    assert [check.replicated for check in facts.triplets if check.index == 12] == [False]
    # The F5 target (the inactive mutant on p65) is, in two assays.
    assert [check.replicated for check in facts.triplets if check.index == 15] == [True]


def test_both_example_tasks_targets_are_reported_facts_of_the_sheet(facts):
    for fact_id, index in (("f08", 12), ("f13", 15), ("f14", 15)):
        fact = facts.fact(fact_id)
        assert fact.reported and fact.section in REPORTED_SECTIONS, fact_id
        assert index in fact.triplets, fact_id
        assert fact_id in {
            cited for check in facts.triplets if check.index == index for cited in check.fact_ids
        }


def test_a_fact_sheet_rejects_an_unknown_fact_id(facts):
    with pytest.raises(KeyError, match="f99"):
        facts.fact("f99")


# ------------------------------------------------------- the recipe against the example task folder


def test_the_recipe_names_the_example_task_and_its_seed(recipe):
    assert (recipe.task_id, recipe.seed_id, recipe.version) == (TASK_ID, SEED_ID, 1)
    assert (recipe.family, recipe.direction) == ("F4", "backward")
    assert recipe.state_labels == {}  # backward: the revealed outcome keeps its real labels (PLAN §1)


def test_every_premise_is_background_text_and_cites_known_revealed_facts(recipe, facts, background):
    for premise in recipe.premises:
        assert premise.text in background, premise.text[:60]
        for fact_id in premise.fact_ids:
            facts.fact(fact_id)
    assert set(recipe.revealed_fact_ids()).isdisjoint(recipe.withheld_fact_ids)


def test_the_question_is_the_example_tasks_question(recipe, question_md):
    assert recipe.question in question_md.split("# Question", 1)[1]


def test_the_gold_and_the_criteria_are_the_example_tasks(recipe, gold, rubric):
    assert recipe.gold_answer == gold["answer"]
    assert recipe.gold_rationale == gold["rationale"]
    assert len(recipe.gold_rationale.split()) <= rubric["rationale_word_cap"]
    assert recipe.criteria == rubric["criteria"]
    assert recipe.core == rubric["core"]
    assert recipe.gold_answer["choice"] in recipe.core["options"]


def test_every_criterion_grounded_in_the_paper_quotes_a_fact_of_the_sheet(paper, recipe, facts):
    quotes = {fact.quote for fact in facts.facts}
    grounded = 0
    for criterion in recipe.criteria:
        grounding = criterion["grounding"]
        if grounding["source"] != "paper":
            continue
        grounded += 1
        assert locate_quote(paper.text, grounding["quote"]) is not None, criterion["id"]
        assert grounding["quote"] in quotes, criterion["id"]
    assert grounded == len(recipe.criteria)  # every F4 criterion is grounded in the paper


def test_the_f5_examples_criteria_are_grounded_in_the_same_fact_sheet(paper, facts):
    """The other hand-built task on this paper (examples/tasks/2026.04.25.720790-f5-01)."""
    f5 = EXAMPLE_TASK.parent / "2026.04.25.720790-f5-01"
    rubric = json.loads((f5 / "tests" / "rubric.json").read_text())
    quotes = {fact.quote for fact in facts.facts}
    for criterion in rubric["criteria"]:
        grounding = criterion["grounding"]
        if grounding["source"] != "paper":
            continue
        assert locate_quote(paper.text, grounding["quote"]) is not None, criterion["id"]
        assert grounding["quote"] in quotes, criterion["id"]


def test_every_step_is_licensed_by_a_revealed_fact_or_a_k_premise(recipe, facts):
    allowed = recipe.revealed_fact_ids() | {k.id for k in recipe.k_premises}
    assert any(step.is_dp for step in recipe.steps)
    for step in recipe.steps:
        assert step.licensed_by
        assert set(step.licensed_by) <= allowed, step.n
        for fact_id in set(step.licensed_by) & recipe.revealed_fact_ids():
            facts.fact(fact_id)


def test_no_k_premise_names_a_withheld_fact_or_this_paper(recipe, facts):
    withheld = [facts.fact(fact_id).statement.lower() for fact_id in recipe.withheld_fact_ids]
    for k in recipe.k_premises:
        text = k.text.lower()
        assert "prmt7" not in text and "sgc3027" not in text and "ms54" not in text, k.id
        assert not any(statement in text for statement in withheld), k.id


def test_the_target_is_withheld_reported_and_redacted_for_the_open_book_probe(recipe, facts):
    assert recipe.target_fact_ids == ["f08"]
    assert set(recipe.target_fact_ids) <= set(recipe.withheld_fact_ids)
    for fact_id in recipe.withheld_fact_ids:
        assert facts.fact(fact_id)
    target = facts.fact("f08")
    assert target.reported and recipe.open_book.target_quote == target.quote
    # Backward: the withheld half is the perturbation, so that is what the probe redacts.
    assert "SGC3027" not in recipe.open_book.redacted
    assert "11%" in recipe.open_book.redacted


def test_only_the_targets_revealed_outcome_reaches_the_question(recipe, question_md):
    """Backward reveal (PLAN §1): the target's outcome is in the question, the distractors' are not."""
    assert "11%" in question_md
    for number in ("48%", "44.7%", "67.1%", "15%"):
        assert number not in question_md, number
    assert recipe.premises[-1].fact_ids == []  # it states the revealed half of the withheld target


# ------------------------------------------------------------------------------- the seed and attack


def test_the_seed_fixes_the_family_direction_and_field_split(facts):
    seed = fixture_seed()
    assert (seed.seed_id, seed.paper_id, seed.family, seed.direction) == (SEED_ID, PAPER_ID, "F4", "backward")
    assert seed.target == [12] and seed.distractors == [10, 18]
    assert facts.verified(12) and all(facts.verified(index) for index in seed.distractors)
    assert "description_of_perturbation" in seed.withhold
    assert set(seed.reveal).isdisjoint(seed.withhold)
    assert seed.tier == "A'" and seed.status == "kept" and seed.reason is None
    assert seed.entailment is not None and not seed.entailment.entailed
    assert len(seed.entailment.votes) == 3
    assert 0.0 <= seed.token_leak < 0.5  # under stages.select.token_prefilter


def test_the_seeds_distractors_are_other_perturbations_of_the_same_start_state(facts):
    seed = fixture_seed()
    triplets = {triplet.index: triplet for triplet in fixture_extraction().triplets}
    target = triplets[seed.target[0]]
    for index in seed.distractors:
        distractor = triplets[index]
        assert distractor.starting_cell_state == target.starting_cell_state
        assert distractor.description_of_perturbation != target.description_of_perturbation
        assert facts.verified(index)


def test_the_attack_covers_every_kind_with_envelopes_that_parse(recipe):
    attack = fixture_attack()
    assert {case.kind for case in attack.cases} == {"must_pass", "must_fail", "must_not_pass"}
    names = [case.name for case in attack.cases]
    assert sorted(names) == sorted(set(names))
    for case in attack.cases:
        assert set(case.answer) == {"answer", "rationale"}, case.name
        assert case.answer["answer"]["choice"] in recipe.core["options"], case.name
        assert case.note
        matches_gold = case.answer["answer"] == recipe.gold_answer
        assert matches_gold == (case.kind != "must_fail"), case.name
    assert attack.alt_answer["answer"] != recipe.gold_answer
    assert attack.alt_answer["answer"]["choice"] in recipe.core["options"]
    assert attack.alt_derivation


def test_every_attack_case_is_one_of_the_stored_ablation_envelopes():
    stored = {path.name: json.loads(path.read_text()) for path in ABLATIONS.glob("*.json")}
    expected = stored.pop("expected.json")
    cases = {json.dumps(case.answer, sort_keys=True) for case in fixture_attack().cases}
    for name, envelope in stored.items():
        assert json.dumps(envelope, sort_keys=True) in cases, name
    assert set(expected["ablations"]) == set(stored)


# ------------------------------------------------------------------------- the candidate a gate sees


def test_fixture_candidate_is_a_packaged_task_folder_with_its_recipe(tmp_path):
    cand = fixture_candidate(tmp_path)
    assert cand.task_id == TASK_ID and cand.version == 1 and cand.tag == f"{TASK_ID}/v1"
    assert grade.check_tests_dir(cand.dir / "tests") == []
    assert (cand.dir / "task.toml").is_file()
    assert Recipe.model_validate_json((cand.dir / "recipe.json").read_text()) == cand.recipe
    instruction = (cand.dir / "instruction.md").read_text()
    assert strip_canary(instruction) == (cand.dir / "tests" / "question.md").read_text()
    for name in ("paper.txt", "paper.json", "extraction.json", "facts.json"):
        assert (cand.paper_dir / name).is_file(), name
    assert cand.facts.fact("f08").quote in (cand.paper_dir / "paper.txt").read_text()
    assert cand.seed.seed_id == cand.recipe.seed_id


def test_write_attack_leaves_one_answer_file_per_case(tmp_path):
    cand = fixture_candidate(tmp_path)
    attack = write_attack(cand)
    written = sorted(path.name for path in (cand.dir / "answers").glob("*.json"))
    assert written == sorted(f"{case.kind}__{case.name}.json" for case in attack.cases)
    assert (cand.dir / "attack.json").is_file()


# ------------------------------------------------------------------------------- the record's rules


def rebuilt(recipe: Recipe, **changes: Any) -> Recipe:
    """The recipe with `changes`, re-validated (model_copy alone skips the validators)."""
    return Recipe.model_validate(recipe.model_copy(update=changes).model_dump())


def test_steps_must_be_numbered_from_one_in_order(recipe):
    with pytest.raises(ValidationError, match="numbered 1..n"):
        rebuilt(recipe, steps=[step.model_copy(update={"n": step.n + 1}) for step in recipe.steps])
    with pytest.raises(ValidationError, match="numbered 1..n"):
        rebuilt(recipe, steps=list(reversed(recipe.steps)))


def test_a_dp_needs_a_wrong_alternative_and_a_plain_step_may_not_have_one(recipe):
    with pytest.raises(ValidationError, match="wrong_alternative is required"):
        rebuilt(
            recipe,
            steps=[
                step.model_copy(update={"wrong_alternative": None}) if step.is_dp else step
                for step in recipe.steps
            ],
        )
    with pytest.raises(ValidationError, match="wrong_alternative is required"):
        rebuilt(
            recipe,
            steps=[
                step if step.is_dp else step.model_copy(update={"wrong_alternative": "a fork"})
                for step in recipe.steps
            ],
        )


def test_a_target_fact_must_also_be_withheld(recipe):
    with pytest.raises(ValidationError, match="target_fact_ids must be a subset"):
        rebuilt(recipe, withheld_fact_ids=["f07"])


def test_a_step_rejects_an_unknown_field():
    with pytest.raises(ValidationError):
        Step(n=1, claim="c", licensed_by=["f01"], is_dp=False, wrong_alternative=None, note="x")


# ------------------------------------------------------------------------------- structured output


class _Vote(BaseModel):
    """A small fixed shape, the kind of record a gate asks for with strict structured output."""

    verdict: bool
    reason: str
    picked: str | None = None


def test_strict_schema_closes_every_object_and_requires_every_property():
    schema = strict_schema(_Vote)
    assert schema["additionalProperties"] is False
    assert sorted(schema["required"]) == ["picked", "reason", "verdict"]
    assert "default" not in schema["properties"]["picked"]
    assert "$defs" not in schema


def test_strict_schema_inlines_a_nested_model():
    class _Panel(BaseModel):
        votes: list[_Vote]

    schema = strict_schema(_Panel)
    assert "$ref" not in json.dumps(schema)
    assert schema["properties"]["votes"]["items"]["required"]


def test_strict_schema_refuses_a_record_with_a_free_form_object():
    with pytest.raises(ValueError, match="free-form object"):
        strict_schema(Recipe)


# --------------------------------------------------------------------------------- prompts and JSON


def test_load_prompt_splits_sections_and_drops_the_note(prompt_file):
    sections = load_prompt(prompt_file)
    assert sorted(sections) == ["system", "user"]
    assert sections["system"] == "You are a {{ROLE}}."
    assert sections["user"].startswith("Facts:")


def test_fill_inserts_strings_verbatim_and_json_encodes_the_rest(prompt_file):
    sections = load_prompt(prompt_file)
    assert fill(sections["system"], ROLE="checker") == "You are a checker."
    assert '"fact_id": "f01"' in fill(sections["user"], FACTS=[{"fact_id": "f01"}])
    assert fill(sections["system"], ROLE="{{FACTS}}") == "You are a {{FACTS}}."  # never re-scanned
    with pytest.raises(KeyError, match="FACTS"):
        fill(sections["user"], ROLE="checker")


def test_parse_json_object_allows_one_enclosing_fence():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object(' {"a": 1} ') == {"a": 1}
    with pytest.raises(ValueError, match="not an object"):
        parse_json_object("[1, 2]")


def test_parse_json_object_reads_past_stray_closing_brackets_only():
    """A complete object followed by an extra "}" is that object; other trailing text is an error."""
    assert parse_json_object('{"a": {"b": 1}}}') == {"a": {"b": 1}}
    assert parse_json_object('```json\n{"a": [1, 2]}]\n}\n```') == {"a": [1, 2]}
    for bad in ('{"a": 1} {"a": 2}', '{"a": 1} and a note', '{"a": 1}, "b": 2}'):
        with pytest.raises(ValueError):
            parse_json_object(bad)


def test_ask_json_parses_a_fenced_reply_and_bills_the_call(tmp_path, monkeypatch):
    calls: list[tuple[str, str | None]] = []

    def responder(role, spec, user, system, schema):
        calls.append((role, system))
        return '```json\n{"issues": []}\n```'

    ctx = fake_context(tmp_path, monkeypatch, responder)
    value, completion = ctx.ask_json("critic", system="be strict", user="review this", tag="t/v1/S5")
    assert value == {"issues": []}
    assert calls == [("critic", "be strict")]
    assert completion.input_tokens and ctx.ledger.spent(tag="t/v1/S5") > 0
    assert ctx.ledger.spent(role="critic") == ctx.ledger.spent()


def test_ask_json_validates_against_a_model(tmp_path, monkeypatch):
    recipe = fixture_recipe()
    ctx = fake_context(tmp_path, monkeypatch, lambda *_: recipe.model_dump_json())
    value, _ = ctx.ask_json("generator", system=None, user="write the recipe", model=Recipe)
    assert value == recipe


def test_ask_json_repairs_once_quoting_the_error(tmp_path, monkeypatch):
    seen: list[str] = []

    def responder(role, spec, user, system, schema):
        seen.append(user)
        return "not json at all" if len(seen) == 1 else '{"ok": true}'

    ctx = fake_context(tmp_path, monkeypatch, responder)
    value, _ = ctx.ask_json("generator", system=None, user="write the recipe")
    assert value == {"ok": True}
    assert len(seen) == 2
    assert seen[1].startswith("write the recipe")
    assert "could not be used" in seen[1] and "Expecting value" in seen[1]


def test_ask_json_raises_stage_error_after_a_second_bad_reply(tmp_path, monkeypatch):
    ctx = fake_context(tmp_path, monkeypatch, lambda *_: '{"family": "F9"}')
    with pytest.raises(StageError, match="not a valid Recipe"):
        ctx.ask_json("generator", system=None, user="write the recipe", model=Recipe)
    lines = ctx.ledger.path.read_text().splitlines()
    assert len(lines) == 2  # the first attempt and the repair, both billed


def test_ask_json_raises_stage_error_on_a_refusal(tmp_path, monkeypatch):
    def responder(role, spec, user, system, schema):
        return reply("I can't help with that.", refusal=True, refusal_category="harmful_content")

    ctx = fake_context(tmp_path, monkeypatch, responder)
    with pytest.raises(StageError, match=r"adversary refused \(harmful_content\)"):
        ctx.ask_json("adversary", system=None, user="attack this")
    assert json.loads(ctx.ledger.path.read_text().splitlines()[0])["refusal"] is True


def test_the_fake_context_is_the_pilot_run_and_records_every_call(tmp_path, monkeypatch):
    ctx = fake_context(tmp_path, monkeypatch, lambda *_: "fine")
    assert ctx.cfg.run_name == "pilot" and ctx.cfg.pilot is not None
    assert ctx.run_dir.is_dir() and ctx.ledger.path == ctx.run_dir / "calls.jsonl"
    judging = ctx.judging(samples=1)
    assert judging.samples == 1 and judging.model == ctx.cfg.models.roles.judge.model
    assert ctx.judging().samples == ctx.cfg.stages.grading.judge_samples
    completion = ctx.call("judge", "grade this", tag="t/v1/V5")
    assert completion.text == "fine" and not completion.refusal
    line = json.loads(ctx.ledger.path.read_text().splitlines()[0])
    assert line["role"] == "judge" and line["tag"] == "t/v1/V5" and line["cost_usd"] > 0


def test_a_list_role_needs_an_explicit_spec(tmp_path, monkeypatch):
    ctx = fake_context(tmp_path, monkeypatch, lambda *_: "fine")
    with pytest.raises(ValueError, match="pass spec="):
        ctx.call("checker", "vote")
    spec = ctx.cfg.models.roles.checker[0]
    assert ctx.call("checker", "vote", spec=spec).model == spec.model


def test_write_atomic_replaces_the_file_and_leaves_no_temporary(tmp_path) -> None:
    from p2c_task_re.records import write_atomic

    target = tmp_path / "run" / "status.json"
    write_atomic(target, '{"status": "accepted"}\n')
    write_atomic(target, '{"status": "dropped"}\n')
    assert target.read_text(encoding="utf-8") == '{"status": "dropped"}\n'
    assert [path.name for path in target.parent.iterdir()] == ["status.json"]
