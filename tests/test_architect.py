"""S2 task architect (stages/architect.py; docs/pipeline.md §2, §4), with a fake generator.

The architect's prompt carries the seed's material and one example task from another paper, never an id
or title of the seed's paper; code sets the ids the seed owns; a reply with problems (check_recipe,
revision_problems, S3's lints) goes back once with them listed; after that a check_recipe or
revision_problems failure raises StageError, while S3's lints are left for S3. {"withdraw": ...} raises
Withdrawn. A revision shows the previous recipe and every feedback item. An F5 or F7 seed is also shown
the paper's title and abstract as what is already public, and a core criterion the leak gate found public
for the candidate goes back once when a recipe repeats it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import pytest
from m1_helpers import (
    PAPER_ID,
    SEED_ID,
    TASK_ID,
    fake_context,
    fixture_facts,
    fixture_paper,
    fixture_recipe,
    fixture_seed,
    reply,
    write_paper_dir,
)

from p2c_task_re.context import StageError, load_prompt
from p2c_task_re.data.jats import PaperText
from p2c_task_re.records import Entailment, Recipe, Seed, Step
from p2c_task_re.stages import architect, build, critic, select

F2_EXAMPLE = "2026.02.17.706358-f2-fwd-01"
F4_EXAMPLE = "2026.04.25.720790-f4-bwd-01"
F5_EXAMPLE = "2026.04.25.720790-f5-01"


def clean_recipe() -> Recipe:
    """The fixture recipe, which passes every S3 lint as it stands (tests/test_build.py checks it raw)."""
    return fixture_recipe()


def recipe_dict(**changes: Any) -> dict[str, Any]:
    """The lint-clean fixture recipe as a dict, with the given top-level fields replaced."""
    return clean_recipe().model_dump() | changes


def recipe_json(**changes: Any) -> str:
    """The lint-clean fixture recipe as a model would send it, with the given top-level fields replaced."""
    return json.dumps(recipe_dict(**changes), ensure_ascii=False)


class Generator:
    """Answers each generator call with the next scripted reply and records what it was sent."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, role, spec, user, system, schema):
        self.calls.append({"role": role, "user": user, "system": system, "schema": schema})
        return self.replies.pop(0)


def write(tmp_path, monkeypatch, generator: Generator, **kwargs: Any) -> Recipe:
    ctx = fake_context(tmp_path, monkeypatch, generator)
    paper_dir = write_paper_dir(tmp_path)
    kwargs = {"task_id": TASK_ID, "version": 1} | kwargs
    return architect.write_recipe(ctx, fixture_seed(), fixture_facts(), paper_dir, **kwargs)


def lints(tmp_path, monkeypatch, recipe: Recipe) -> list[str]:
    """build.recipe_lints on the fixture seed and fact sheet (it makes no model call)."""
    ctx = fake_context(tmp_path, monkeypatch, Generator())
    return build.recipe_lints(ctx, recipe, fixture_facts(), fixture_seed(), write_paper_dir(tmp_path))


# ------------------------------------------------------------------------------------- happy path


def test_code_sets_the_fields_the_seed_owns(tmp_path, monkeypatch) -> None:
    generator = Generator(
        recipe_json(task_id="mine", seed_id="mine", version=9, family="F2", direction="forward")
    )
    recipe = write(tmp_path, monkeypatch, generator, version=3)

    assert (recipe.task_id, recipe.seed_id, recipe.version) == (TASK_ID, SEED_ID, 3)
    assert (recipe.family, recipe.direction) == ("F4", "backward")
    assert recipe.premises == fixture_recipe().premises
    assert len(generator.calls) == 1 and generator.calls[0]["role"] == "generator"  # no problems: no repair
    assert generator.calls[0]["schema"] is None  # a recipe is free JSON, validated by ask_json


def test_the_call_is_billed_to_the_architect_tag(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Generator(recipe_json()))
    architect.write_recipe(
        ctx, fixture_seed(), fixture_facts(), write_paper_dir(tmp_path), task_id=TASK_ID, version=2
    )
    assert ctx.ledger.spent(tag=f"{TASK_ID}/v2/S2") > 0


def test_the_prompt_carries_the_seed_material_and_no_paper_identity(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    user, system = generator.calls[0]["user"], generator.calls[0]["system"]
    facts = fixture_facts()

    assert "staged evidence" in system.lower() and "decision point" in system.lower()
    assert "F4 inverse inference (backward)" in user  # the family contract
    assert "w_core = 0.60" in user and "250 words" in user
    assert '"index": 12' in user and '"role": "target"' in user and '"role": "distractor"' in user
    assert facts.fact("f08").statement in user and facts.fact("f08").quote in user
    assert facts.fact("f30").statement in user
    assert facts.fact("f30").quote not in user  # unreported: no quote to ground a gold on
    for identity in (PAPER_ID, SEED_ID, TASK_ID, fixture_paper().title.splitlines()[0], "10.64898"):
        assert identity not in user
    assert "Api5 OE" in user  # the P1 example, since the seed is from P3
    assert "The three perturbations of PRMT7 available in this paper" not in user
    assert "2026.02.17.706358" not in user


# ---------------------------------------------------------------------------------------- checks


def test_a_reply_that_breaks_the_fact_sheet_is_sent_back_once(tmp_path, monkeypatch) -> None:
    premises = recipe_dict()["premises"]
    premises[0]["fact_ids"].append("f99")
    generator = Generator(recipe_json(premises=premises), recipe_json())
    recipe = write(tmp_path, monkeypatch, generator)

    assert recipe.premises == fixture_recipe().premises
    assert len(generator.calls) == 2
    repair = generator.calls[1]["user"]
    assert repair.startswith(generator.calls[0]["user"])
    assert "premise 1 names f99, which is not in the fact sheet" in repair
    assert '"f99"' in repair  # the broken recipe is shown back


def test_what_a_first_draft_was_sent_back_for_is_recorded(tmp_path, monkeypatch) -> None:
    """One JSON line per repair round in candidates/<task_id>/s2_repairs.jsonl; none for a clean draft."""
    premises = recipe_dict()["premises"]
    premises[0]["fact_ids"].append("f99")
    ctx = fake_context(tmp_path, monkeypatch, Generator(recipe_json(premises=premises), recipe_json()))
    architect.write_recipe(
        ctx, fixture_seed(), fixture_facts(), write_paper_dir(tmp_path), task_id=TASK_ID, version=1
    )
    path = architect.repairs_path(ctx.run_dir, TASK_ID)
    (row,) = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert row["version"] == 1
    assert any("premise 1 names f99" in problem for problem in row["problems"])

    clean = fake_context(tmp_path / "clean", monkeypatch, Generator(recipe_json()))
    architect.write_recipe(
        clean, fixture_seed(), fixture_facts(), write_paper_dir(tmp_path), task_id=TASK_ID, version=1
    )
    assert not architect.repairs_path(clean.run_dir, TASK_ID).exists()


def still_broken(kind: str) -> tuple[dict[str, Any], str]:
    """Recipe changes and the problem check_recipe reports for them."""
    recipe = recipe_dict()
    if kind == "unknown_fact":
        recipe["withheld_fact_ids"].append("f99")
        return recipe, "withheld_fact_ids names f99, which is not in the fact sheet"
    if kind == "unverbatim_grounding":
        recipe["criteria"][1]["grounding"]["quote"] = "MS54 made PRMT7 vanish from T cells."
        return recipe, "criterion d2: its grounding quote is not an exact substring of any fact's quote"
    if kind == "unreported_target":
        recipe["target_fact_ids"] = ["f36"]
        recipe["withheld_fact_ids"].append("f36")
        return recipe, "target fact f36 is from the abstract section, not Results or a figure legend"
    if kind == "target_off_seed":
        recipe["target_fact_ids"] = ["f06"]
        return recipe, "no target fact states the seed's target triplet(s) [12]"
    if kind == "invented_open_book":
        recipe["open_book"]["target_quote"] = "SGC3027 lowered the CD8+ fraction."
        return recipe, "open_book.target_quote is not verbatim paper text"
    raise ValueError(kind)


KINDS = ["unknown_fact", "unverbatim_grounding", "unreported_target", "target_off_seed", "invented_open_book"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_reply_still_broken_after_the_repair_is_a_stage_error(tmp_path, monkeypatch, kind) -> None:
    recipe, problem = still_broken(kind)
    generator = Generator(json.dumps(recipe), json.dumps(recipe))
    with pytest.raises(StageError, match="the repaired recipe still fails") as error:
        write(tmp_path, monkeypatch, generator)
    assert not isinstance(error.value, architect.Withdrawn)
    assert problem in str(error.value)
    assert problem in generator.calls[1]["user"]
    assert len(generator.calls) == 2


def lint_broken(kind: str) -> tuple[dict[str, Any], str]:
    """Recipe changes that only S3's lints (build.recipe_lints) catch, and the problem they report."""
    recipe = recipe_dict()
    if kind == "unknown_licence":
        recipe["steps"][0]["licensed_by"].append("K7")
        return (
            recipe,
            "step 1 is licensed by K7, which is neither a fact revealed in the premises nor a K-premise",
        )
    if kind == "withheld_premise":
        recipe["premises"][0]["fact_ids"].append("f08")
        return recipe, "premise 1 cites withheld fact(s) f08"
    if kind == "nothing_redacted":
        recipe["open_book"]["redacted"] = recipe["open_book"]["target_quote"]
        return (
            recipe,
            "open_book.redacted must replace the withheld perturbation with '[perturbation withheld]'",
        )
    if kind == "wrong_marker":  # findings 5, 14: the forward marker on a backward recipe
        recipe["open_book"]["redacted"] = recipe["open_book"]["redacted"].replace(
            "[perturbation withheld]", "[result withheld]"
        )
        return recipe, "open_book.redacted uses [result withheld], which this task does not withhold"
    if kind == "heavy_criterion":  # yield plan B7: d2 and d4 at 4 of 13 judge points
        recipe["criteria"] = fixture_recipe().criteria
        recipe["criteria"][6]["points"] = 2
        return recipe, "criterion d2 carries 4 of the 13 judge points (31%), over the 30% cap"
    if kind == "no_revealed_outcome":
        recipe["revealed_outcome"] = None
        return recipe, "revealed_outcome is empty"
    if kind == "scoring_limits_criterion":  # rule D2: the stem and rubric lints reach the repair round
        text = "Acknowledges that the evidence does not settle whether PRMT7 restrains p65 by a second route."
        limit = recipe["criteria"][6] | {"id": "u1", "text": text, "capability": "uncertainty", "points": 3}
        recipe["criteria"].append(limit)
        return recipe, "criterion u1 (3 points, capability uncertainty) grades a statement of what"
    if kind == "open_reasoning_request":  # rule B1
        ending = "the other two, including whether catalysis is required."
        recipe["question"] = recipe["question"].replace("the other two.", ending)
        return recipe, "the Question's reasoning request is not the contract's closed form"
    if kind == "abstract_copy":  # leak rule A6: the abstract's own sentence as a premise
        text = "To enable therapeutic translation, we developed a PRMT7-targeting PROTAC degrader (MS54)."
        recipe["premises"].append({"text": text, "fact_ids": ["f28"]})
        return recipe, "premise 13 copies the paper's abstract (\"to enable therapeutic translation we"
    if kind == "malformed_core":  # finding 0: a core missing a key is a problem, not a crash
        recipe["core"] = {"type": "choice"}
        return recipe, "the answer contract cannot be rendered (KeyError"
    raise ValueError(kind)


LINT_KINDS = [
    "unknown_licence",
    "withheld_premise",
    "nothing_redacted",
    "wrong_marker",
    "heavy_criterion",
    "no_revealed_outcome",
    "malformed_core",
    "scoring_limits_criterion",
    "open_reasoning_request",
    "abstract_copy",
]


@pytest.mark.parametrize("kind", LINT_KINDS)
def test_a_lint_problem_is_repaired_once_and_then_left_to_s3(tmp_path, monkeypatch, kind) -> None:
    """Yield plan A1: S3's lints go into the one repair round; what is left after it is S3's to fail."""
    recipe, problem = lint_broken(kind)
    generator = Generator(json.dumps(recipe), json.dumps(recipe))
    returned = write(tmp_path, monkeypatch, generator)

    assert len(generator.calls) == 2
    assert problem in generator.calls[1]["user"]
    assert returned == Recipe.model_validate(recipe)  # the fixture's ids are the ones code sets
    assert any(problem in lint for lint in lints(tmp_path, monkeypatch, returned))


@pytest.mark.parametrize("kind", ["wrong_marker", "heavy_criterion"])
def test_a_lint_problem_the_repair_fixes_costs_one_extra_call(tmp_path, monkeypatch, kind) -> None:
    recipe, problem = lint_broken(kind)
    generator = Generator(json.dumps(recipe), recipe_json())
    returned = write(tmp_path, monkeypatch, generator)
    assert len(generator.calls) == 2 and problem in generator.calls[1]["user"]
    assert returned.open_book == clean_recipe().open_book and returned.criteria == clean_recipe().criteria


def test_a_hard_problem_left_after_a_lint_repair_is_a_stage_error(tmp_path, monkeypatch) -> None:
    linted, _ = lint_broken("wrong_marker")
    broken, problem = still_broken("target_off_seed")
    generator = Generator(json.dumps(linted), json.dumps(broken))
    with pytest.raises(StageError, match="the repaired recipe still fails") as error:
        write(tmp_path, monkeypatch, generator)
    assert problem in str(error.value)


def test_the_fixture_recipe_passes_every_check(tmp_path, monkeypatch) -> None:
    paper_dir = write_paper_dir(tmp_path)
    text = (paper_dir / "paper.txt").read_text(encoding="utf-8")
    assert architect.check_recipe(fixture_recipe(), fixture_seed(), fixture_facts(), text) == []
    assert lints(tmp_path, monkeypatch, clean_recipe()) == []


def test_check_recipe_leaves_the_redaction_to_s3(tmp_path) -> None:
    """The marker rules live in build.open_book_problems only (findings 5, 14): no duplicate rule here."""
    recipe, _ = lint_broken("wrong_marker")
    paper_dir = write_paper_dir(tmp_path)
    text = (paper_dir / "paper.txt").read_text(encoding="utf-8")
    assert architect.check_recipe(Recipe.model_validate(recipe), fixture_seed(), fixture_facts(), text) == []


# ------------------------------------------------------------------------------------- withdraw


def test_a_withdrawal_raises_withdrawn_with_its_reason(tmp_path, monkeypatch) -> None:
    """Yield plan A3(ii): the architect may decline a seed it cannot make sound."""
    reason = "the options sgc3027 and ms54_protac are not separated by any reported outcome"
    generator = Generator(json.dumps({"withdraw": f"  {reason} "}))
    with pytest.raises(architect.Withdrawn) as error:
        write(tmp_path, monkeypatch, generator)

    assert isinstance(error.value, StageError)  # the loop's StageError path still catches it
    assert error.value.reason == reason
    assert str(error.value) == f"architect withdrew: {reason}"
    assert len(generator.calls) == 1


def test_the_architect_may_withdraw_in_the_repair_round(tmp_path, monkeypatch) -> None:
    broken, _ = still_broken("target_off_seed")
    generator = Generator(json.dumps(broken), json.dumps({"withdraw": "no reported fact licenses the null"}))
    with pytest.raises(architect.Withdrawn, match="no reported fact licenses the null"):
        write(tmp_path, monkeypatch, generator)
    assert len(generator.calls) == 2


def test_the_architect_may_withdraw_on_a_revision(tmp_path, monkeypatch) -> None:
    generator = Generator(json.dumps({"withdraw": "no licensed DP remains"}))
    with pytest.raises(architect.Withdrawn, match="no licensed DP remains"):
        write(tmp_path, monkeypatch, generator, version=2, previous=fixture_recipe(), feedback=("V3: K1",))


@pytest.mark.parametrize("bad", [{"withdraw": " "}, {"withdraw": "why", "notes": "extra"}])
def test_a_malformed_withdrawal_goes_through_the_ask_json_repair(tmp_path, monkeypatch, bad) -> None:
    generator = Generator(json.dumps(bad), recipe_json())
    recipe = write(tmp_path, monkeypatch, generator)
    assert recipe.task_id == TASK_ID
    assert "Your previous reply could not be used" in generator.calls[1]["user"]


def test_the_prompt_says_when_to_withdraw(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    system = generator.calls[0]["system"]
    assert '{"withdraw": "' in system
    assert "Withdrawing beats inventing a discriminator, hiding a reported fact that refutes a step" in system


def test_unparseable_json_goes_through_the_ask_json_repair(tmp_path, monkeypatch) -> None:
    generator = Generator("Here is the recipe you asked for.", recipe_json())
    recipe = write(tmp_path, monkeypatch, generator)
    assert recipe.task_id == TASK_ID
    assert "Your previous reply could not be used" in generator.calls[1]["user"]


def test_a_refusal_is_a_stage_error(tmp_path, monkeypatch) -> None:
    generator = Generator(reply("", refusal=True, refusal_category="bio"))
    with pytest.raises(StageError, match="refused"):
        write(tmp_path, monkeypatch, generator)


# -------------------------------------------------------------------------------------- revision


def test_a_revision_shows_the_previous_recipe_and_every_feedback_item(tmp_path, monkeypatch) -> None:
    previous = fixture_recipe().model_copy(update={"notes": "PREVIOUS-RECIPE-NOTES"})
    feedback = (
        "S3 build and lints:\n- the Background uses the cue 'notably': state the evidence neutrally",
        "V3: K2 was rated not general biology by 2 of 3 checkers",
    )
    generator = Generator(recipe_json())
    recipe = write(tmp_path, monkeypatch, generator, version=2, previous=previous, feedback=feedback)

    assert recipe.version == 2
    user = generator.calls[0]["user"]
    assert "This is a revision" in user
    assert "Fix exactly the problems listed" in user
    assert "PREVIOUS-RECIPE-NOTES" in user
    assert f"1. {feedback[0]}" in user and f"2. {feedback[1]}" in user
    assert user.index("Your seed") < user.index("This is a revision")


def test_a_public_fact_is_marked_for_the_architect_and_never_a_target_fact(tmp_path) -> None:
    """S0's leak vote found the abstract states it: withholding it would hide nothing."""
    recipe = fixture_recipe()
    target = recipe.target_fact_ids[0]
    votes = [{"model": "m", "verdict": "entailed", "evidence": "", "fact_id": target}] * 3
    seed = fixture_seed().model_copy(update={"entailment": Entailment(entailed=False, votes=votes)})
    text = (write_paper_dir(tmp_path) / "paper.txt").read_text(encoding="utf-8")
    problems = architect.check_recipe(recipe, seed, fixture_facts(), text)
    assert any(f"target fact {target} is public" in problem for problem in problems)
    lines = [json.loads(line) for line in architect.fact_lines(fixture_facts(), public={target}).splitlines()]
    assert [line["fact_id"] for line in lines if line.get("public")] == [target]


def test_a_revision_may_not_unmark_a_decision_point(tmp_path, monkeypatch) -> None:
    """The smoke run's F1 v5 escaped V3's fork test by setting is_dp false on the step that failed it."""
    previous = clean_recipe()
    unmarked = recipe_dict()
    dp_step = next(step for step in unmarked["steps"] if step["is_dp"])
    dp_step["is_dp"], dp_step["wrong_alternative"] = False, None
    generator = Generator(json.dumps(unmarked), json.dumps(unmarked))

    with pytest.raises(StageError, match="never by un-marking it"):
        write(tmp_path, monkeypatch, generator, version=2, previous=previous, feedback=("V3: step 2 failed",))
    assert "never by un-marking it" in generator.calls[1]["user"]
    assert architect.revision_problems(fixture_recipe(), previous) == []
    assert architect.revision_problems(fixture_recipe(), None) == []


def with_steps(recipe: Recipe, steps: list[Step]) -> Recipe:
    """`recipe` with these steps, renumbered from 1."""
    return recipe.model_copy(
        update={"steps": [s.model_copy(update={"n": n}) for n, s in enumerate(steps, 1)]}
    )


def unmarked(step: Step) -> Step:
    return step.model_copy(update={"is_dp": False, "wrong_alternative": None})


def test_a_revision_may_drop_a_decision_point_only_by_removing_its_step() -> None:
    """Yield plan C4(iv): a DP a gate found not derivable is removed with its step, never un-marked: the DP
    count may fall by k only when the step count fell by at least k."""
    previous = fixture_recipe()
    s1, s2, s3, s4 = previous.steps  # s1-s3 are DPs, s4 is not
    assert [s.is_dp for s in previous.steps] == [True, True, True, False]
    reworded = unmarked(s3).model_copy(update={"claim": "So the remaining arm is the catalytic inhibitor."})
    allowed = [[s1, s3, s4], [s1, s4], [s1, s2, s3], [s1, s2, reworded]]
    for steps in allowed:
        assert architect.revision_problems(with_steps(previous, steps), previous) == [], steps

    problems = architect.revision_problems(with_steps(previous, [unmarked(s1), s2, s3, s4]), previous)
    assert len(problems) == 2  # the count, and step 1 keeping its DP claim unmarked
    assert (
        "has 2 decision point(s) where the recipe it revises had 3, but only 0 fewer step(s)" in problems[0]
    )
    assert problems[1].startswith("step(s) 1 keep the claim of a decision point")
    longer = with_steps(previous, [unmarked(s1), s2, s3, s4, s4])  # more steps than before: no DP may go
    assert architect.revision_problems(longer, previous)


def test_a_revision_may_not_keep_a_dp_claim_on_a_step_it_unmarks() -> None:
    """Un-marking step 3 while deleting step 4 keeps the count rule, but the failed
    inference stays in the derivation with no fork test; a non-DP step with a previous DP's claim fails."""
    previous = fixture_recipe()
    s1, s2, s3, _ = previous.steps
    for kept in (unmarked(s3), unmarked(s3).model_copy(update={"claim": "  " + s3.claim.upper() + " "})):
        problems = architect.revision_problems(with_steps(previous, [s1, s2, kept]), previous)
        assert problems == [
            "step(s) 3 keep the claim of a decision point of the recipe it revises but are not marked is_dp: "
            "keep it a DP and fix it, or remove the inference"
        ]


def test_a_first_version_has_no_revision_section(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    assert "This is a revision" not in generator.calls[0]["user"]


# ------------------------------------------------- what is already public (leak rules A4, A5)

PUBLIC_HEADING = "# What is already public"
PUBLIC_CORE = "States that PRMT7 physically associates with RelA (p65)."
ABSTRACT_STATES = "Mechanistically, PRMT7 associated with RelA and restricted its nuclear translocation."


def f5_seed() -> Seed:
    """The fixture seed as an F5 one: same paper, same target triplet."""
    return fixture_seed().model_copy(update={"family": "F5", "direction": None})


def write_f5(tmp_path, monkeypatch, generator: Generator, before=None, **kwargs: Any) -> Recipe:
    """write_recipe on the F5 seed; `before(ctx)` prepares the run folder first."""
    ctx = fake_context(tmp_path, monkeypatch, generator)
    paper_dir = write_paper_dir(tmp_path)
    if before:
        before(ctx)
    kwargs = {"task_id": TASK_ID, "version": 1} | kwargs
    return architect.write_recipe(ctx, f5_seed(), fixture_facts(), paper_dir, **kwargs)


def test_an_f5_architect_is_shown_the_title_and_abstract_before_the_worked_example(
    tmp_path, monkeypatch
) -> None:
    """The fixture recipe is an F4 one, so under the F5 seed S3's lints send it back: the repair prompt,
    built from the first, carries the block too."""
    generator = Generator(recipe_json(), recipe_json())
    write_f5(tmp_path, monkeypatch, generator)
    user, repair = (call["user"] for call in generator.calls)
    paper = fixture_paper()
    block = user[user.index(PUBLIC_HEADING) : user.index("# A worked example")]

    assert user.count(PUBLIC_HEADING) == 1
    assert user.index("# The fact sheet") < user.index(PUBLIC_HEADING) < user.index("# A worked example")
    assert paper.title in block and paper.abstract.strip() in block and ABSTRACT_STATES in block
    assert "A solver may know them, so nothing they state can be what the core grades." in block
    assert "{{" not in user
    assert user.rstrip().endswith("Write the recipe for your seed as one JSON object.")
    assert repair.startswith(user) and "Code found problems in your reply" in repair
    assert PAPER_ID not in user and "10.64898" not in user  # still no id of the paper


def test_a_revision_of_an_f5_seed_keeps_the_block_before_the_revision_section(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json(), recipe_json())
    write_f5(tmp_path, monkeypatch, generator, version=2, previous=fixture_recipe(), feedback=("leak: ...",))
    user = generator.calls[0]["user"]
    assert user.index(PUBLIC_HEADING) < user.index("# A worked example") < user.index("# This is a revision")


def test_no_other_family_is_shown_the_title_or_abstract(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    user = generator.calls[0]["user"]
    assert PUBLIC_HEADING not in user and ABSTRACT_STATES not in user
    assert fixture_paper().title not in user
    assert architect.public_block("{{TITLE}}", fixture_seed(), write_paper_dir(tmp_path)) == ""
    for family in ("F5", "F7"):
        seed = fixture_seed().model_copy(update={"family": family, "direction": None})
        assert architect.public_block("{{TITLE}}", seed, write_paper_dir(tmp_path)) == fixture_paper().title


def test_a_paper_without_an_abstract_gets_no_public_block_and_a_warning(
    tmp_path, monkeypatch, caplog
) -> None:
    paper = fixture_paper()
    title = next(section for section in paper.sections if section.kind == "title")
    bare = PaperText(
        text=paper.title, sections=[title.model_copy(update={"start": 0, "end": len(paper.title)})]
    )

    def drop_the_abstract(ctx) -> None:
        (ctx.run_dir / "papers" / PAPER_ID / "paper.json").write_text(
            bare.model_dump_json(), encoding="utf-8"
        )

    generator = Generator(recipe_json(), recipe_json())
    with caplog.at_level(logging.WARNING, logger=architect.__name__):
        write_f5(tmp_path, monkeypatch, generator, before=drop_the_abstract)
    assert PUBLIC_HEADING not in generator.calls[0]["user"]
    assert "the paper has no abstract text; the public block is left out" in caplog.text


def test_the_public_section_says_what_the_core_may_not_grade() -> None:
    public = sections()["public"]
    assert public.startswith(PUBLIC_HEADING)
    for told in (
        "Checkers will compare your gold sentence and each `core: true` criterion with this text, ignoring "
        "which cell type or model it shows a relation in.",
        "Each core criterion grades a distinct inference that needs at least one part of the answer this "
        "text does not state",
        "that part is one a step of your derivation concludes from revealed facts",
        "Do not repeat one unstated part across criteria: if only one such part exists, use one core "
        "criterion.",
        "or a 0-point `core: false` criterion",
        "Take the Background's wording from the fact sheet, never from this text",
        f"a run of {build.COPIED_WORDS} or more words copied from it is refused",
        "If this text states the whole answer, withdraw.",
        "In F5 the gold sentence includes an unstated part too.",  # F7 has no gold sentence: it is not voted
    ):
        assert told in public, told
    assert ". The gold sentence includes" not in public
    system = sections()["system"]
    assert "satisfiable from the paper's title and abstract alone (shown with the seed)" in system
    assert architect.PUBLIC_BEFORE in sections()["user"]  # where `write_recipe` puts the block
    for name, text in sections().items():  # nowhere else: the critic reads the contracts, not the abstract
        if name not in ("public", "system"):
            assert "abstract" not in text.casefold(), name


def public_core_votes(ctx) -> None:
    """What the leak gate leaves after it found `PUBLIC_CORE` public for this candidate."""
    public = [{"model": "m", "stated": [ABSTRACT_STATES], "missing": "", "verdict": "entailed"}] * 3
    partial = [
        {"model": "m", "stated": [], "missing": "that catalysis is not needed", "verdict": "partial"}
    ] * 3
    verdicts = {
        PUBLIC_CORE: Entailment(entailed=True, votes=public),
        "The gold sentence.": Entailment(entailed=False, votes=partial),
    }
    path = build.leak_votes_path(ctx.run_dir / "candidates" / TASK_ID, "graded")
    path.parent.mkdir(parents=True, exist_ok=True)
    select.write_leak_votes(path, verdicts, select.vote_binding(ctx, "graded"))


def with_public_core(core: bool = True) -> str:
    criteria = recipe_dict()["criteria"]
    criteria[0] |= {"text": PUBLIC_CORE.upper(), "core": core}
    return recipe_json(criteria=criteria)


def test_a_core_criterion_the_leak_gate_found_public_goes_back_once_and_is_then_left_to_the_gate(
    tmp_path, monkeypatch
) -> None:
    """A soft problem: the repair round is told, with the unstated parts the votes named, and a recipe
    that still carries the text is returned (the leak gate fails it again from its saved votes, at no
    cost and with feedback), never dropped at S2."""
    generator = Generator(with_public_core(), with_public_core())
    recipe = write_f5(tmp_path, monkeypatch, generator, before=public_core_votes, version=2)
    assert len(generator.calls) == 2
    problem = (
        f"- core criterion {recipe.criteria[0]['id']} repeats text the leak gate already found public for "
        f'this question (the title or abstract states it: "{ABSTRACT_STATES}"): make it require a part of '
        "the answer the title and abstract do not state (the checker votes named as unstated: that "
        "catalysis is not needed), or make it `core: false` with 0 points"
    )
    assert problem in generator.calls[1]["user"]
    assert recipe.criteria[0]["text"] == PUBLIC_CORE.upper() and recipe.criteria[0]["core"] is True


def test_public_content_may_return_as_a_non_core_criterion_or_in_another_family(
    tmp_path, monkeypatch
) -> None:
    generator = Generator(with_public_core(core=False), with_public_core(core=False))
    write_f5(tmp_path, monkeypatch, generator, before=public_core_votes, version=2)
    assert "the leak gate already found public" not in generator.calls[1]["user"]

    f4 = Generator(recipe_json())  # the F4 seed: no graded claim, so the saved votes are never read
    ctx = fake_context(tmp_path, monkeypatch, f4)
    public_core_votes(ctx)
    architect.write_recipe(
        ctx, fixture_seed(), fixture_facts(), write_paper_dir(tmp_path), task_id=TASK_ID, version=2
    )
    assert len(f4.calls) == 1


def test_a_first_version_has_no_saved_votes_and_no_such_problem(tmp_path, monkeypatch) -> None:
    generator = Generator(with_public_core(), with_public_core())
    write_f5(tmp_path, monkeypatch, generator)
    assert "the leak gate already found public" not in generator.calls[1]["user"]


# -------------------------------------------------------------------------------------- exemplar


PILOT_PAPERS = [
    "2026.02.17.706358",
    "2026.03.11.710967",
    "2026.04.25.720790",
    "2026.04.08.717325",
    "2026.05.28.728506",
]
SHAPES = [("F1", "forward"), ("F2", "forward"), ("F2", "backward"), ("F3", "forward"), ("F4", "backward"),
          ("F5", None), ("F7", None)]  # fmt: skip


@pytest.mark.parametrize("paper_id", PILOT_PAPERS)
@pytest.mark.parametrize(("family", "direction"), SHAPES)
def test_the_exemplar_is_never_from_the_seeds_paper(paper_id, family, direction) -> None:
    seed = fixture_seed().model_copy(update={"paper_id": paper_id, "family": family, "direction": direction})
    chosen = architect.choose_exemplar(seed)
    assert chosen in architect.EXEMPLARS
    assert not chosen.startswith(f"{paper_id}-")


@pytest.mark.parametrize(
    ("paper_id", "family", "direction", "expected"),
    [
        ("2026.04.25.720790", "F4", "backward", F2_EXAMPLE),  # P3: only P1's example may be shown
        ("2026.04.25.720790", "F5", None, F2_EXAMPLE),
        ("2026.03.11.710967", "F4", "backward", F4_EXAMPLE),  # same family
        ("2026.03.11.710967", "F2", "backward", F2_EXAMPLE),
        ("2026.03.11.710967", "F7", None, F5_EXAMPLE),  # same (null) direction
        ("2026.03.11.710967", "F1", "forward", F2_EXAMPLE),
        ("2026.02.17.706358", "F2", "forward", F4_EXAMPLE),  # P1: the first listed of P3's two
        ("2026.02.17.706358", "F5", None, F5_EXAMPLE),
    ],
)
def test_the_exemplar_is_the_closest_allowed_example(paper_id, family, direction, expected) -> None:
    seed = fixture_seed().model_copy(update={"paper_id": paper_id, "family": family, "direction": direction})
    assert architect.choose_exemplar(seed) == expected


def test_an_exemplar_with_a_recipe_shows_it_without_ids() -> None:
    text = architect.render_exemplar(F4_EXAMPLE)
    assert "What the solver sees:" in text and "# Background" in text
    assert '"premises": [' in text and '"task_id": "-"' in text and '"seed_id": "-"' in text
    assert "2026.04.25.720790" not in text
    assert "<!-- p2c-canary" not in text


def test_an_exemplar_without_a_recipe_shows_its_rubric_and_gold() -> None:
    text = architect.render_exemplar(F2_EXAMPLE)
    assert '"type": "arm_enum"' in text and '"criteria": [' in text and '"rationale": "Both branches' in text
    assert "2026.02.17.706358" not in text


def test_the_f5_exemplar_shows_the_fixed_question() -> None:
    """The F5 example is what F5 and F7 architects are shown: its Question is the contract's fixed shape,
    not the earlier open request."""
    text = architect.render_exemplar(F5_EXAMPLE)
    assert "State the primary mechanism by which " in text
    assert f", in one sentence. {build.FIXED_REQUEST['F5']}" in text
    assert "that accounts for" not in text


# --------------------------------------------------------------------------------- seed triplets


def test_a_sibling_mechanism_is_shown_unless_the_seed_bans_it(tmp_path) -> None:
    """Review finding 13: a seed flagged no_sibling_mechanism shows no mechanism on context or distractor
    rows (the target row keeps its own)."""
    paper_dir = write_paper_dir(tmp_path)
    shown = architect.seed_triplets(fixture_seed(), fixture_facts(), paper_dir)
    assert {row["index"] for row in shown if "mechanism" in row} >= {12, 13, 10}

    banned = fixture_seed().model_copy(update={"flags": ["no_sibling_mechanism"]})
    rows = architect.seed_triplets(banned, fixture_facts(), paper_dir)
    assert [row["index"] for row in rows] == [row["index"] for row in shown]
    for row in rows:
        hidden = row["role"] != "target"
        assert ("mechanism" in row, "mechanism_source" in row) == (not hidden, not hidden), row["index"]
        assert row["delta"] and row["description_of_perturbation"]


def test_a_banned_sibling_mechanism_never_reaches_the_prompt(tmp_path, monkeypatch) -> None:
    sibling = "PRMT7 associates with RelA (p65) and restricts its nuclear t"  # triplet 13's mechanism
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    assert sibling in generator.calls[0]["user"]

    banned = fixture_seed().model_copy(update={"flags": ["no_sibling_mechanism"]})
    generator = Generator(recipe_json())
    ctx = fake_context(tmp_path, monkeypatch, generator)
    architect.write_recipe(
        ctx, banned, fixture_facts(), write_paper_dir(tmp_path), task_id=TASK_ID, version=1
    )
    user, system = generator.calls[0]["user"], generator.calls[0]["system"]
    assert sibling not in user
    assert "a sibling's mechanism may not enter P" in system


# ------------------------------------------------------------------------------------ the prompt


def test_the_prompt_names_every_redaction_marker_and_the_30_percent_cap(tmp_path, monkeypatch) -> None:
    generator = Generator(recipe_json())
    write(tmp_path, monkeypatch, generator)
    system = generator.calls[0]["system"]
    for mark in build.WITHHELD_MARKS.values():
        assert mark in system
    assert f"no criterion carries more than {build.MAX_CRITERION_PERCENT}% of them" in system
    assert "40%" not in system
    assert "never reveal a fact only to introduce a word" in system
    assert '"revealed_outcome"' in system


# The Question's fixed texts, written out here (not read from `build`) so these tests pin the prompt's own
# wording: the reasoning request of each family's contract, and the fixed Question of F5 and F7.
REASONING_ASKS = {
    "F1": ["Give the reasoning that fixes each value."],
    "F2": ["Give the reasoning that fixes each value.", "Give the reasoning that fixes each assignment."],
    "F3": ["Give the reasoning that fixes each arm's position."],
    "F4": ["Give the reasoning that excludes each other option."],
    "F5": ["Give the reasoning that supports each link of the mechanism."],
    "F6": ["Give the reasoning that fixes each value."],
    "F7": ["Give the reasoning that fixes each design choice."],
}
FIXED_QUESTION = {
    "F5": (
        "State the primary mechanism by which <phenomenon>, in one sentence. Then list 3 to 6 key entities "
        "the mechanism requires. Give the reasoning that supports each link of the mechanism."
    ),
    "F7": (
        "State what is manipulated, the comparison and what the comparator receives, the readout, and the "
        "result each hypothesis predicts. Do not report an observed result. Give the reasoning that fixes "
        "each design choice."
    ),
}
ONE_CORE = (
    "Each core criterion grades an essential element no other core criterion names; when only one such "
    "element exists, use one core criterion."
)
SLOTS = {
    "system": set(),
    "user": {"SEED", "CONTRACT", "W_CORE", "CAP", "FAMILY", "DIRECTION", "TRIPLETS", "FACTS", "EXEMPLAR"},
    "public": {"TITLE", "ABSTRACT"},
    "revision": {"FEEDBACK", "PREVIOUS"},
    "repair": {"RECIPE", "PROBLEMS"},
} | {family: set() for family in REASONING_ASKS}


def sections() -> dict[str, str]:
    return load_prompt(architect.PROMPT)


def test_the_texts_pinned_here_are_the_ones_build_owns() -> None:
    """The contracts are pinned against the texts written out above and S3 lints against build's constants:
    the two must be the same texts, or the prompt asks for a Question the lint rejects."""
    for family, asks in REASONING_ASKS.items():
        assert asks[0] == build.REASONING_ASK[family] == build.reasoning_ask(family, "forward")
        assert asks[-1] == build.reasoning_ask(family, "backward")
    assert set(FIXED_QUESTION) == set(build.FIXED_REQUEST)
    for family, question in FIXED_QUESTION.items():
        assert question.endswith(build.FIXED_REQUEST[family])
    assert FIXED_QUESTION["F7"] == build.FIXED_REQUEST["F7"]


def test_the_prompt_keeps_its_sections_and_slots() -> None:
    prompts = sections()
    assert set(SLOTS) <= set(prompts)
    for name, slots in SLOTS.items():
        assert set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", prompts[name])) == slots, name


@pytest.mark.parametrize("family", sorted(REASONING_ASKS))
def test_each_contract_carries_its_reasoning_request(family) -> None:
    contract = sections()[family]
    for ask in REASONING_ASKS[family]:
        assert f'"{ask}"' in contract or f'{ask}"' in contract, ask
    if family not in FIXED_QUESTION:
        assert "\n- Question ends with: " in contract


def test_the_f2_contract_gives_the_request_of_each_direction() -> None:
    forward, backward = REASONING_ASKS["F2"]
    assert f'- Question ends with: "{forward}" (forward) or "{backward}" (backward).' in sections()["F2"]


@pytest.mark.parametrize("family", sorted(FIXED_QUESTION))
def test_the_judged_contracts_give_the_fixed_question_verbatim(family) -> None:
    contract = sections()[family]
    assert f'"{FIXED_QUESTION[family]}"' in contract
    assert "Question ends with:" not in contract  # the whole request is fixed, not only its last sentence


def test_the_f5_question_is_the_phenomenon_and_the_fixed_request_only() -> None:
    contract = sections()["F5"]
    assert "The Question is the phenomenon and the fixed request, nothing else" in contract
    assert "names no kinds of entity to list" in contract and "holds no table" in contract
    assert "3–6 key entities" not in contract  # the old, open request


def test_the_f5_contract_holds_no_rule_the_critic_cannot_check() -> None:
    """The critic is shown the F5 contract, but neither which facts a premise cites nor the brief that
    defines a "bold lead-in line", and the Backgrounds it reads open blocks in bold: the rule that every F5
    block cites a fact (build.stem_problems) is given in the brief, where the term is defined."""
    system = sections()["system"]
    assert (
        "or a bold lead-in line (`**...**`) that cites no facts (never in F5, where every Background block "
        "cites a fact: join a heading to the block it introduces)"
    ) in system
    recipe = fixture_recipe().model_copy(update={"family": "F5", "core": {"type": "judged"}})
    for contract in (sections()["F5"], critic.contract(recipe)):
        assert "lead-in" not in contract and "cites a fact" not in contract


def test_the_f4_contract_says_where_a_criterion_that_excludes_an_option_sits() -> None:
    """F4's own request is "the reasoning that excludes each other option", and S3 refuses refutation
    wording off a decision point (build.refutation_problems): the contract says which step to give."""
    contract = sections()["F4"]
    assert "A criterion that excludes an option takes the `step` of the decision point that excludes it." in (
        contract
    )
    recipe = fixture_recipe()
    dp_steps = {step.n for step in recipe.steps if step.is_dp}
    excludes = "Excludes `prmt7_cko` and `ms54_protac` because both remove PRMT7 protein."
    for step in (1, 2, 3, 4):
        criteria = [
            dict(c) | ({"text": excludes, "step": step} if c["id"] == "d6" else {}) for c in recipe.criteria
        ]
        problems = build.refutation_problems(recipe.model_copy(update={"criteria": criteria}))
        assert (problems == []) is (step in dp_steps)


def test_the_f7_contract_allows_no_slot_of_the_tasks_own() -> None:
    assert "Never add a slot of this task's own" in sections()["F7"]


@pytest.mark.parametrize("family", sorted(FIXED_QUESTION))
def test_the_judged_contracts_ask_for_one_to_four_core_criteria(family) -> None:
    contract = sections()[family]
    assert "1–4 criteria with `core: true`" in contract and ONE_CORE in contract
    assert "2–4" not in contract


def test_the_design_brief_asks_for_one_to_four_core_criteria() -> None:
    system = sections()["system"]
    assert "where 1–4 criteria with `core: true` (3–5 points each)" in system
    assert "2–4" not in system


@pytest.mark.parametrize("family", sorted(FIXED_QUESTION))
def test_the_critics_contract_never_mentions_the_title_or_abstract(family) -> None:
    """S5 is not shown the abstract, so the contract it reads may hold no clause about it (leak rule A5)."""
    recipe = fixture_recipe().model_copy(update={"family": family, "core": {"type": "judged"}})
    contract = critic.contract(recipe)
    assert contract.startswith(sections()[family])
    assert "title" not in contract.casefold() and "abstract" not in contract.casefold()


def test_the_question_holds_the_estimand_the_key_definitions_and_the_fixed_request() -> None:
    system = sections()["system"]
    assert "The Question holds three things and nothing else:" in system
    for part in (
        "- The estimand, stated exactly",
        "- The definition of each answer key",
        "- The contract's fixed request",
    ):
        assert part in system
    assert "Its allowed values, its tie rule and its one-to-one instruction" in system
    assert "Add no explanatory clause after the name" in system
    assert "never relabel another arm's reagent by the property a decision point turns on" in system
    assert "The Question never says what the reasoning must settle" in system
    assert "Ask for the reasoning" not in system  # the contract gives the only request
    assert "the Question ends with the contract's fixed request" in system  # the pre-reply check


def test_the_brief_allows_the_counted_request_its_worked_examples_use() -> None:
    """The brief said "copied exactly", while the F2 and F4 worked examples every enum architect is told to
    match end "... fixes each of the four values." and "... excludes the other two." (both pass the lint)."""
    system = sections()["system"]
    assert "copied exactly as the Question's last words" not in system
    assert (
        "- The contract's fixed request as the Question's last words: its \"Question ends with\" line, or "
        'that request with this task\'s count in place of "each" ("each of the four values", "the other '
        'two"); in F5 and F7 the fixed Question the contract gives, copied exactly.'
    ) in system
    tails = {}
    for task_id in architect.EXEMPLARS:  # what each worked example's Question ends with
        tests = architect.EXAMPLES / task_id / "tests"
        shown = (tests / "question.md").read_text(encoding="utf-8")
        question = shown.split("\n# Question\n", 1)[1].split("\n# Answer format", 1)[0]
        family = json.loads((tests / "rubric.json").read_text(encoding="utf-8"))["family"]
        tails[family] = build.stem_sentences(question)[-1]
        if family in build.FIXED_REQUEST:
            assert " ".join(question.split()).endswith(build.FIXED_REQUEST[family])
        else:
            assert build.CLOSED_ASK.search(tails[family].rstrip(". ")), tails[family]
    assert tails["F2"] == "Give the reasoning that fixes each of the four values."
    assert tails["F4"].endswith(", and give the reasoning that excludes the other two.")


def test_the_rubric_rules_pay_for_inference_only() -> None:
    system = sections()["system"]
    assert "- Points pay for inference only. A non-core criterion with points names the evidence" in system
    assert "earns nothing" not in system  # a paraphrased premise is not masked
    assert "a criterion may require rejecting a DP's wrong alternative" in system
    assert "beyond the reasoning for the answer and the rejection of a DP's wrong alternative" in system
    assert "Never widen the Question to cover a criterion" in system
    assert 'has `capability: "uncertainty"` and 0 points' in system
    assert "The gold rationale satisfies every scoring criterion." in system
    assert "Spend at most one clause on what P leaves open" in system
    assert "Say briefly what P leaves open" not in system
    assert "an answer with an empty rationale must earn no judge points" in system


def test_the_brief_gives_the_criterion_wording_only_a_rationale_can_meet() -> None:
    """V5 fails an F1-F5 rubric that pays an answer with no rationale, and the judge credited "Uses ... to
    conclude ..." criteria from an F5 answer sentence alone (6 of 20 in the pilot, 0 of 4 worded "In its
    reasoning ..."): the brief gives the form V5's feedback asks for, from one constant."""
    system = sections()["system"]
    assert build.REASONED_FORM == "In its reasoning, cites <observation> and uses it to conclude <claim>"
    assert (
        "In F1–F5 word it so that only the rationale can meet it, never an answer field alone: "
        f'"{build.REASONED_FORM}".'
    ) in system
    assert build.INFERENCE_FORM.search(build.REASONED_FORM)  # S3's statement lint accepts the form


def test_the_brief_says_how_to_hedge_a_scoring_criterion() -> None:
    """Three texts tell the architect to hedge a criterion, and a hedge that says what the evidence leaves
    open makes it a limits criterion (build.limits_problems): the brief says which hedge is safe."""
    system = sections()["system"]
    assert (
        'A hedged scoring criterion puts the hedge in its conclusion ("likely", "tentatively", "consistent '
        'with") and adds no clause about what the evidence does not show or leaves untested: such a clause '
        "makes it a limits criterion."
    ) in system
    uses = "Uses the FGF2 increase in the medium to conclude that secreted FGF2 is {} for FGFR1 activation"
    for hedge in ("likely required", "tentatively required", "consistent with a requirement"):
        assert build.limit_phrase(uses.format(hedge) + ".") is None
    for clause in (", while necessity is not established.", " as an inference rather than directly tested."):
        assert build.limit_phrase(uses.format("likely required") + clause) is not None


def test_a_revealed_fact_may_state_the_setup_or_define_an_answer_key() -> None:
    """The brief asked for the setup that defines the estimand and, two sentences on, to "leave out facts no
    step uses"; the F4 worked example reveals ten such facts (the setup, the options)."""
    system = sections()["system"]
    assert "Leave out facts no step uses." not in system
    assert (
        "Leave out a fact that no step uses, unless it states that setup or defines an option or key the "
        "answer uses."
    ) in system
    assert (
        "every revealed fact is used by a step, states the setup that defines the estimand, or defines an "
        "option or key the answer uses (never reveal a fact only to introduce a word)"
    ) in system


def test_the_30_percent_cap_needs_four_scoring_criteria_reached_by_splitting() -> None:
    system = sections()["system"]
    cap = f"no criterion carries more than {build.MAX_CRITERION_PERCENT}% of them. So at least four non-core"
    assert cap in system
    assert 'reach four by splitting a DP\'s "Uses" criterion into its atomic inferences' in system
    assert "never by adding a caveat, a restated premise or a citation criterion" in system


def test_the_prompt_never_says_the_answer_format_asks_for_the_rejected_reading() -> None:
    """build.RATIONALE_ASK is off by default, so no prompt may promise the solver is asked for it."""
    for text in (*sections().values(), *load_prompt(critic.PROMPT).values()):
        assert "which reading you reject" not in text
        assert "Answer format asks" not in text and "Answer format, which code writes" not in text


def test_a_revision_never_adds_to_the_question() -> None:
    revision = sections()["revision"]
    assert "Never fix a failed gate by adding to the Question" in revision
    assert "the gold claims more than the Background settles: reveal the fact that settles it" in revision
    assert "or narrow the gold and the core criteria to what is settled (hedge the rest)" in revision
    assert "Problems, oldest first:" in revision


def test_the_critic_is_told_what_unrequested_content_costs() -> None:
    system = load_prompt(critic.PROMPT)["system"]
    assert "a caveat or limit of the evidence, a follow-up experiment, an effect size" in system
    assert "is minor unless its points can flip a pass on an otherwise complete answer" in system
    assert "carries points under a capability other than `uncertainty`" in system
    assert "satisfies from the answer value or the Question alone" in system
    assert "a criterion that requires rejecting a DP's wrong alternative" in system  # part of the design
    assert "a clause in the Question that says what the reasoning must settle" in system  # never asked for
    assert "No fix adds to the Question what the answer must address" in system
