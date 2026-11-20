"""S3 context builder, the recipe lints and the leak gate (stages/build.py; docs/pipeline.md §3 S3, leak).

The F4 fixture recipe — also S2's worked example, so it is checked raw — renders back into the hand-built
example task, packages cleanly and passes every lint. Each lint then fires on a recipe broken in exactly its
way, `recipe_lints` reports what S3 reports without touching the run folder, a malformed core
or gold fails S3 instead of raising, and the leak gate turns `select.entailment`'s verdicts into a
GateResult: a public target is fatal, a public core criterion of an F5/F7 task is feedback, and every
verdict is saved per candidate so a later version or a resume votes only what is missing. The checker is
a scripted responder; no model is called.

The stem lint (`stem_problems`) is tested on the pilot's Questions verbatim, on every bypass of its first
draft and on the sound paraphrases it still refuses; the rubric lints (`rubric_problems`, `limits_problems`,
`scoring_problems`, `refutation_problems`) on pilot criteria, with the one points line a feedback carries.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from m1_helpers import (
    EXAMPLE_TASK,
    PAPER_ID,
    TASK_ID,
    fake_context,
    fixture_candidate,
    fixture_extraction,
    fixture_facts,
    fixture_paper,
    fixture_recipe,
    fixture_seed,
    reply,
    write_paper_dir,
)

from p2c_task_re import families, llm, run
from p2c_task_re.config import Build
from p2c_task_re.context import StageError
from p2c_task_re.data.jats import PaperText
from p2c_task_re.grading import grade
from p2c_task_re.records import Candidate, Entailment, GateResult, KPremise, Premise, Recipe, Step
from p2c_task_re.stages import architect, build, select
from p2c_task_re.stages.package import strip_canary


def no_model(role, spec, user, system, schema):
    raise AssertionError("S3 makes no model call")


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "_manifest", lambda path: {PAPER_ID: "train"})
    return fake_context(tmp_path, monkeypatch, no_model)


def fresh(tmp_path: Path, **recipe_changes: Any) -> Candidate:
    """The fixture candidate with an empty version folder, its recipe changed as given."""
    cand = fixture_candidate(tmp_path)
    shutil.rmtree(cand.dir)
    cand.dir.mkdir()
    recipe = cand.recipe.model_copy(update=recipe_changes, deep=True)
    return cand.model_copy(update={"recipe": recipe})


def sections(markdown: str) -> dict[str, str]:
    """`# Heading` → body, for the three sections of an instruction."""
    parts = re.split(r"^# (.+)$", markdown, flags=re.MULTILINE)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2], strict=True)}


def question_md() -> str:
    return (EXAMPLE_TASK / "tests" / "question.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------ rendering the example back


def test_the_fixture_recipe_renders_the_example_task(tmp_path, ctx) -> None:
    cand = fresh(tmp_path)
    result = build.run(ctx, cand)

    assert result.gate == "S3"
    assert result.passed, result.feedback
    assert result.feedback is None and not result.fatal
    instruction = (cand.dir / "instruction.md").read_text(encoding="utf-8")
    example = (EXAMPLE_TASK / "instruction.md").read_text(encoding="utf-8")
    assert instruction.splitlines()[0] == example.splitlines()[0]  # the canary line
    ours, theirs = sections(instruction), sections(example)
    assert list(ours) == ["Background", "Question", "Answer format"]
    assert ours["Background"] == theirs["Background"]
    assert ours["Question"] == theirs["Question"]

    tests = cand.dir / "tests"
    assert (tests / "question.md").read_text(encoding="utf-8") == strip_canary(instruction)
    expected_rubric = json.loads((EXAMPLE_TASK / "tests" / "rubric.json").read_text(encoding="utf-8"))
    assert json.loads((tests / "rubric.json").read_text(encoding="utf-8")) == expected_rubric
    gold = json.loads((tests / "gold.json").read_text(encoding="utf-8"))
    assert gold == json.loads((EXAMPLE_TASK / "tests" / "gold.json").read_text(encoding="utf-8"))
    assert grade.check_tests_dir(tests) == []


def test_the_folder_is_packaged_in_place_with_the_papers_split(tmp_path, ctx) -> None:
    cand = fresh(tmp_path)
    assert build.run(ctx, cand).passed
    toml = tomllib.loads((cand.dir / "task.toml").read_text(encoding="utf-8"))
    assert toml["task"]["name"] == f"p2c/{TASK_ID}"
    assert toml["metadata"]["split"] == "train"
    assert toml["metadata"]["provenance"] == "pipeline"
    assert toml["metadata"]["paper_id"] == PAPER_ID
    for name in ("solution/solve.sh", "tests/test.sh", "tests/grade.py", "tests/judge_prompt.md"):
        assert (cand.dir / name).is_file(), name
    assert sorted(path.name for path in cand.dir.parent.iterdir()) == ["v1"]  # no link left beside it


def test_the_answer_format_block_is_the_family_example(tmp_path, ctx) -> None:
    cand = fresh(tmp_path)
    build.run(ctx, cand)
    answer_format = sections((cand.dir / "instruction.md").read_text(encoding="utf-8"))["Answer format"]
    assert "(at most 250 words; text beyond the cap is ignored)" in answer_format
    block = re.search(r"```json\n(.*?)\n```", answer_format, re.DOTALL)
    assert block is not None
    assert json.loads(block.group(1)) == families.example_answer("F4", cand.recipe.core)


def test_consecutive_list_items_stay_one_list(tmp_path) -> None:
    premises = [
        Premise(text="A paragraph.", fact_ids=[]),
        Premise(text="- first", fact_ids=[]),
        Premise(text="- second", fact_ids=[]),
        Premise(text="**A heading.**", fact_ids=[]),
        Premise(text="1. one", fact_ids=[]),
        Premise(text="2. two", fact_ids=[]),
    ]
    recipe = fresh(tmp_path, premises=premises).recipe
    assert build.render_background(recipe) == (
        "A paragraph.\n\n- first\n- second\n\n**A heading.**\n\n1. one\n2. two"
    )


def test_paper_split_reads_the_frozen_manifest(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"papers": [{"doi": f"10.64898/{PAPER_ID}", "split": "dev"}]}))
    ctx = SimpleNamespace(cfg=SimpleNamespace(data=SimpleNamespace(split_manifest=manifest)))
    assert build.paper_split(ctx, PAPER_ID) == "dev"
    assert build.paper_split(ctx, "2026.01.01.000001") == "unassigned"


# -------------------------------------------------------------------------------------------- lints


def premises_plus(recipe: Recipe, text: str, fact_ids: tuple[str, ...] = ("f03",)) -> list[Premise]:
    return [*recipe.premises, Premise(text=text, fact_ids=list(fact_ids))]


TARGET_QUOTE = fixture_recipe().open_book.target_quote
FINDING_6_REDACTION = (
    "Instead, a drastic decrease was observed in SGC3027-treated CD8+ T cells, [perturbation withheld]."
)


def broken(recipe: Recipe, kind: str) -> dict[str, Any]:
    """The recipe changes that break exactly one lint."""
    steps = [step.model_copy() for step in recipe.steps]
    premises = [premise.model_copy() for premise in recipe.premises]
    criteria = [dict(criterion) for criterion in recipe.criteria]
    open_book = recipe.open_book.model_copy()
    if kind == "no_dp":
        return {"steps": [s.model_copy(update={"is_dp": False, "wrong_alternative": None}) for s in steps]}
    if kind == "licensed_by_withheld":
        steps[0] = steps[0].model_copy(update={"licensed_by": [*steps[0].licensed_by, "f07"]})
        return {"steps": steps}
    if kind == "licensed_by_unknown":
        steps[1] = steps[1].model_copy(update={"licensed_by": [*steps[1].licensed_by, "K9"]})
        return {"steps": steps}
    if kind == "licensed_by_empty":
        steps[3] = steps[3].model_copy(update={"licensed_by": []})
        return {"steps": steps}
    if kind == "dp_on_k_premises_alone":
        steps[0] = steps[0].model_copy(update={"licensed_by": ["K1"]})
        return {"steps": steps}
    if kind == "last_step_not_the_gold":
        claim = "The arm in which the CD8+ fraction fell to about 11% is therefore the catalytic inhibitor."
        steps[3] = steps[3].model_copy(update={"claim": claim})
        return {"steps": steps}
    if kind == "premise_cites_withheld":
        premises[0] = premises[0].model_copy(update={"fact_ids": [*premises[0].fact_ids, "f07"]})
        return {"premises": premises}
    if kind == "withheld_term":
        return {"premises": premises_plus(recipe, "In an earlier culture the CD8+ fraction reached 67.1%.")}
    if kind == "withheld_term_uncited":  # citing no fact does not launder a withheld one
        text = "In an earlier culture the CD8+ fraction reached 67.1%."
        return {"premises": premises_plus(recipe, text, fact_ids=())}
    if kind == "k_premise_direction":  # yield plan C4(i): K3 licenses DP step 3, which concludes on CD8+
        text = "Relieving a restraint on NF-kB typically raises the CD8+ fraction of an activated culture."
        k_premises = [k.model_copy(update={"text": text}) if k.id == "K3" else k for k in recipe.k_premises]
        return {"k_premises": k_premises}
    if kind == "state_label":
        return {
            "premises": premises_plus(recipe, "Activated CD8+ T cells were counted."),
            "state_labels": {"State A": "Activated CD8+ T cell"},
        }
    if kind == "cue_word":
        premises[0] = premises[0].model_copy(update={"text": "Notably, " + premises[0].text})
        return {"premises": premises}
    if kind == "figure_reference":
        premises[1] = premises[1].model_copy(update={"text": premises[1].text + " (Figure 2G)"})
        return {"premises": premises}
    if kind == "criterion_mentions_paper":
        criteria[1]["text"] += " as the authors show"
        return {"criteria": criteria}
    if kind == "rationale_mentions_paper":
        return {"gold_rationale": "As the paper reports, " + recipe.gold_rationale[:400]}
    if kind == "meta_premise":
        return {"premises": premises_plus(recipe, "No revealed observation links PRMT7 to CD4+ cells.")}
    if kind == "meta_criterion":
        criteria[1]["text"] += ", although nothing given shows how the degrader acts on CD4+ cells"
        return {"criteria": criteria}
    if kind == "undefined_core_name":
        return {"core": {"type": "choice", "options": [*recipe.core["options"], "ms54_n1"]}}
    if kind == "criterion_over_share":
        criteria[1]["points"] = 6
        return {"criteria": criteria}
    if kind == "rationale_over_cap":
        return {"gold_rationale": recipe.gold_rationale + " " + recipe.gold_rationale}
    if kind == "gold_not_an_option":
        return {"gold_answer": {"choice": "vehicle"}}
    if kind == "no_revealed_outcome":
        return {"revealed_outcome": None}
    if kind == "revealed_outcome_not_stated":
        return {"revealed_outcome": "CD8+ cells fell to 11% of the culture."}
    if kind == "wrong_marker":
        redacted = open_book.redacted.replace("[perturbation withheld]", "[result withheld]")
        return {"open_book": open_book.model_copy(update={"redacted": redacted})}
    if kind == "redaction_keeps_the_quote":
        return {
            "open_book": open_book.model_copy(update={"redacted": TARGET_QUOTE + " [perturbation withheld]"})
        }
    if kind == "redaction_not_the_quote":
        redacted = "A drastic loss was seen in [perturbation withheld] CD8+ T cells."
        return {"open_book": open_book.model_copy(update={"redacted": redacted})}
    if kind == "redaction_names_the_perturbation":  # review finding 6's forward-style redaction
        redacted = FINDING_6_REDACTION
        return {"open_book": open_book.model_copy(update={"redacted": redacted})}
    if kind == "open_reasoning_request":
        ending = "the other two, including whether catalysis is required."
        return {"question": recipe.question.replace("the other two.", ending)}
    if kind == "no_reasoning_request":
        request = ", and give the reasoning that excludes the other two"
        return {"question": recipe.question.replace(request, "")}
    if kind == "itemising_question":
        listed = "three perturbations, including the degrader,"
        return {"question": recipe.question.replace("three perturbations", listed)}
    if kind == "directive_in_question":
        return {"question": "Consider whether catalysis is required. " + recipe.question}
    if kind == "scoring_statement":
        criteria[1]["text"] = "States that the PROTAC removes PRMT7 protein."
        return {"criteria": criteria}
    if kind == "question_grounded_criterion":
        quote = "Which of the three perturbations was applied"
        criteria[1]["grounding"] = {"source": "instruction", "quote": quote}
        return {"criteria": criteria}
    if kind == "abstract_copy":  # the abstract's sentence with its case and punctuation changed
        text = "to enable therapeutic translation: we developed a PRMT7-targeting PROTAC degrader, MS54."
        return {"premises": premises_plus(recipe, text, ("f28",))}
    if kind == "limits_criterion":
        text = "Acknowledges that the evidence does not settle whether PRMT7 restrains p65 by a second route."
        limit = criteria[6] | {"id": "u1", "text": text, "capability": "uncertainty", "points": 3}
        return {"criteria": [*criteria, limit]}
    if kind == "refutation_off_a_dp":
        criteria[6]["step"] = 4
        return {"criteria": criteria}
    if kind == "too_few_scoring_criteria":
        criteria[6]["points"] = 0
        return {"criteria": criteria}
    raise ValueError(kind)


LINTS = {
    "no_dp": "no derivation step is a DP",
    "licensed_by_withheld": "step 1 is licensed by f07, which is neither a fact revealed",
    "licensed_by_unknown": "step 2 is licensed by K9",
    "licensed_by_empty": "step 4 has an empty licensed_by",
    "dp_on_k_premises_alone": "step 1 is a DP licensed by K-premises alone",
    "last_step_not_the_gold": "the last step's claim does not name 'sgc3027'",
    "premise_cites_withheld": "premise 1 cites withheld fact(s) f07",
    "withheld_term": (
        "uses '67.1%' from withheld fact f06, which no revealed fact contains: reword it without the term; "
        "never reveal a fact only to introduce a word: a fact enters P only if a step uses it"
    ),
    "withheld_term_uncited": "uses '67.1%' from withheld fact f06",
    "k_premise_direction": "K-premise K3 gives a direction for cd8, nfkb, which DP step 3 concludes about",
    "state_label": "names the real end state 'Activated CD8+ T cell'",
    "cue_word": "the Background uses the cue 'notably'",
    "figure_reference": "refers to a figure, table or panel ('Figure')",
    "criterion_mentions_paper": "criterion d2 mentions 'authors'",
    "rationale_mentions_paper": "the gold rationale mentions 'paper'",
    "meta_premise": "premise 13 speaks about the premise set ('No revealed observation')",
    "meta_criterion": "criterion d2 speaks about the premise set ('nothing given')",
    "undefined_core_name": "core names 'ms54_n1', which the Background and Question never define",
    "criterion_over_share": "criterion d2 carries 6 of the 16 judge points (38%), over the 30% cap",
    "rationale_over_cap": "over the 250-word cap",
    "gold_not_an_option": "grade.py --check:",
    "no_revealed_outcome": "revealed_outcome is empty",
    "revealed_outcome_not_stated": "no premise states revealed_outcome verbatim",
    "wrong_marker": "uses [result withheld], which this task does not withhold",
    "redaction_keeps_the_quote": "open_book.redacted still contains the whole target_quote",
    "redaction_not_the_quote": "open_book.redacted is not target_quote with spans replaced",
    "redaction_names_the_perturbation": "open_book.redacted still names the withheld perturbation (sgc3027)",
    "open_reasoning_request": (
        "the Question's reasoning request is not the contract's closed form ('Answer with exactly one of "
        "`prmt7_cko`, `ms54_protac`, `sgc3027`, and give the reasoning that excludes the other two, "
        "including whether catalysis is required.'): a solver finds the decision points, the Question never "
        "lists them. Write exactly 'Give the reasoning that excludes each other option.' and delete the rest "
        "of that request"
    ),
    "no_reasoning_request": (
        "the Question never asks for the reasoning: end it with 'Give the reasoning that excludes each other "
        "option.'"
    ),
    "itemising_question": (
        "the Question itemises what the answer must cover ('including' in 'Which of the three perturbations, "
        "including the degrader, was applied"
    ),
    "directive_in_question": (
        "the Question tells the solver what to weigh ('Consider whether' in 'Consider whether catalysis is "
        "required.')"
    ),
    "scoring_statement": "criterion d2 (4 points) pays for a statement, not an inference",
    "question_grounded_criterion": "criterion d2 (4 points) is grounded in the Question's own wording",
    "limits_criterion": "criterion u1 (3 points, capability uncertainty) grades a statement of what",
    "refutation_off_a_dp": "criterion d7 requires rejecting an alternative ('Rules out') but grades step 4",
    "too_few_scoring_criteria": "only 3 judged criteria carry points (d2 4, d4 4, d6 3)",
    "abstract_copy": (
        "premise 13 copies the paper's abstract (\"to enable therapeutic translation we developed a prmt7 "
        'targeting protac degrader ms54"): state the observation from the fact it cites, in your own words'
    ),
}


def test_the_fixture_passes_every_lint(tmp_path) -> None:
    cand = fresh(tmp_path)
    assert build.lint(cand.recipe, cand.facts, question_md(), 250) == []


def test_the_raw_fixture_recipe_passes_recipe_lints(tmp_path, ctx) -> None:
    """S2 shows tests/fixtures/m1/recipe_f4.json raw as its worked example, so the file
    itself — no patching — must satisfy every S3 lint, or the example teaches a recipe S3 fails."""
    cand = fixture_candidate(tmp_path)
    assert build.recipe_lints(ctx, fixture_recipe(), fixture_facts(), fixture_seed(), cand.paper_dir) == []


@pytest.mark.parametrize("kind", list(LINTS))
def test_each_lint_fires_on_its_own_defect(tmp_path, ctx, kind) -> None:
    cand = fresh(tmp_path, **broken(fixture_recipe(), kind))
    result = build.run(ctx, cand)
    assert not result.passed and not result.fatal
    assert result.feedback is not None and result.feedback.startswith("S3 build and lints:")
    assert LINTS[kind] in result.feedback, result.feedback
    assert result.details["problems"]
    assert result.summary.startswith(f"{len(result.details['problems'])} problem(s): ")


def test_every_failed_lint_is_reported_at_once(tmp_path, ctx) -> None:
    changes = broken(fixture_recipe(), "no_dp") | broken(fixture_recipe(), "criterion_mentions_paper")
    result = build.run(ctx, fresh(tmp_path, **changes))
    assert LINTS["no_dp"] in result.feedback
    assert LINTS["criterion_mentions_paper"] in result.feedback


# ---------------------------------------------------------------------------------- recipe_lints (A1)


def test_recipe_lints_is_clean_on_the_fixture_and_leaves_the_run_folder_alone(tmp_path, ctx) -> None:
    cand = fresh(tmp_path)
    assert build.recipe_lints(ctx, cand.recipe, cand.facts, cand.seed, cand.paper_dir) == []
    assert list(cand.dir.iterdir()) == []


@pytest.mark.parametrize(
    "kind",
    [
        "withheld_term",
        "gold_not_an_option",
        "wrong_marker",
        "criterion_over_share",
        "open_reasoning_request",  # the stem and rubric lints run in S2's repair round too
        "scoring_statement",
        "limits_criterion",
        "refutation_off_a_dp",
        "abstract_copy",  # so is the abstract-copy lint: recipe_lints reads the paper as S3 does
    ],
)
def test_recipe_lints_reports_what_s3_reports(tmp_path, ctx, kind) -> None:
    cand = fresh(tmp_path, **broken(fixture_recipe(), kind))
    problems = build.recipe_lints(ctx, cand.recipe, cand.facts, cand.seed, cand.paper_dir)
    assert problems == build.run(ctx, cand).details["problems"]


# ------------------------------------------------------- a malformed core or gold fails, never raises


F3_RECIPE = {
    "family": "F3",
    "direction": "forward",
    "core": {"type": "ranking", "arms": ["prmt7_cko", "ms54_protac", "sgc3027"], "critical_top": True},
    "gold_answer": {"ranking": [["prmt7_cko", "ms54_protac"]]},  # leaves out an arm: TestsDirError
}
MALFORMED_RECIPES = {
    "core_without_options": (
        {"core": {"type": "choice"}},
        "the answer contract cannot be rendered (KeyError",
    ),
    "options_not_strings": (
        {"core": {"type": "choice", "options": [1, 2]}},
        "the answer contract cannot be rendered (TypeError",
    ),
    "f3_gold_ranking_invalid": (F3_RECIPE, "grade.py --check cannot score the gold against the core"),
    "core_type_not_a_name": (
        {"core": {"type": ["choice"], "options": ["prmt7_cko", "ms54_protac", "sgc3027"]}},
        "the lints cannot read the recipe (TypeError",
    ),
}


@pytest.mark.parametrize("kind", list(MALFORMED_RECIPES))
def test_a_malformed_core_or_gold_fails_s3_with_feedback(tmp_path, ctx, kind) -> None:
    changes, expected = MALFORMED_RECIPES[kind]
    cand = fresh(tmp_path, **changes)
    result = build.run(ctx, cand)
    assert not result.passed and not result.fatal
    assert expected in result.feedback, result.feedback
    assert any(
        expected in p for p in build.recipe_lints(ctx, cand.recipe, cand.facts, cand.seed, cand.paper_dir)
    )


# ------------------------------------------------------------------------------- withheld terms (B1)


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("IL-9", {"il9"}),
        ("il9_il6", {"il9", "il6"}),
        ("IL-1β", {"il1b"}),
        ("COX-2", {"cox2"}),
        ("Siglec-E", {"siglece"}),
        ("NF-κB and NF-kB", {"nfkb"}),
        ("TNF-α, TNFα", {"tnfa"}),
        ("PD173074-treated", {"pd173074"}),
        ("BV2-CD22", {"bv2", "cd22"}),
        ("anti-IL-6 and anti-PD-1", {"il6", "pd1"}),
        ("TGF-β-induced", {"tgfb"}),
        ("EVs from MSCs", {"msc"}),
        ("EV_KN343", {"kn343"}),
        ("AXL-high cells", {"axl"}),
        ("Il2rg:LPS", {"il2rg", "lps"}),
        ("wild-type, non-catalytic, T-cell-specific, naïve", set()),
        ("qPCR, RT-qPCR, EdU, eGFP, mRNA, siRNA, DMSO", set()),
        (
            "SGC3027-treated CD8+ cells fell to 11% (2.4-fold), as RelA did",
            {"sgc3027", "cd8", "11%", "2.4-fold", "rela"},
        ),
    ],
)
def test_terms(text, terms) -> None:
    assert build._terms(text) == terms


def test_slash_pairs_split_and_bare_abbreviations_are_not_terms() -> None:
    assert build._terms("FGF2/FGFR1 and pERK1/2 rose in OE but not EV spheroids") == {
        "fgf2",
        "fgfr1",
        "perk1",
    }


def test_the_revealed_outcome_is_exempt_only_backward() -> None:
    recipe = fixture_recipe()
    assert build.withheld_terms_in(question_md(), recipe, fixture_facts()) == {}
    forward = recipe.model_copy(update={"direction": "forward"})
    assert "11%" in build.withheld_terms_in(question_md(), forward, fixture_facts())["f08"]


def test_backward_exempts_the_revealed_outcome_but_not_the_premises_that_cite_no_fact() -> None:
    recipe, facts = fixture_recipe(), fixture_facts()
    question = "The CD8+ fraction was about 11%."
    assert build.withheld_terms_in(question, recipe, facts) == {}
    # The outcome premise cites no fact, but that alone exempts nothing, and
    # open_book.redacted ("... dropping from ∼30% to ∼11% ...") does not either (review finding 6).
    no_outcome = recipe.model_copy(update={"revealed_outcome": None})
    assert not recipe.premises[-1].fact_ids and "∼11%" in no_outcome.open_book.redacted
    assert build.withheld_terms_in(question, no_outcome, facts) == {"f08": ["11%"]}


def test_a_line_that_introduces_a_declared_key_exempts_its_names_but_not_its_quantities() -> None:
    """A key line exempts the name-like words that define the key (S6C here, from the
    withheld f25), never a withheld quantity such as f06's 67.1%."""
    forward = fixture_recipe().model_copy(update={"direction": "forward"})
    facts = fixture_facts()
    for line in (
        "- `prmt7_cko` — its CD8+ fraction (S6C) reached 67.1%.",
        "| `prmt7_cko` | S6C | 67.1% |",
        "2. **`prmt7_cko`** S6C 67.1%",
    ):
        assert build.withheld_terms_in(line, forward, facts) == {"f06": ["67.1%"]}, line
    for line in ("The deletion `prmt7_cko` (S6C) reached 67.1%.", "- `other_arm` — S6C, 67.1%."):
        assert build.withheld_terms_in(line, forward, facts) == {"f06": ["67.1%"], "f25": ["s6c"]}, line


def test_exempt_text_exempts_what_the_solver_already_reads() -> None:
    """C5: V3 scans a K-premise with question.md as exempt_text."""
    recipe, facts = fixture_recipe(), fixture_facts()
    k_premise = "Deleting a restraint on NF-kB can raise a population to 67.1% of a culture."
    assert build.withheld_terms_in(k_premise, recipe, facts) == {"f06": ["67.1%"]}
    assert build.withheld_terms_in(k_premise, recipe, facts, exempt_text="... reached 67.1% ...") == {}


def test_an_arm_id_exempts_the_names_it_is_built_from(tmp_path) -> None:
    """A forward question must name the readout it asks about, and `core` declaring the arm is what
    makes that legitimate (the outcome, not the readout's name, is what may not leak)."""
    cand = fresh(tmp_path)
    recipe = cand.recipe.model_copy(
        update={
            "direction": "forward",
            "core": {"type": "arm_enum", "values": ["up"], "arms": ["Il1b_LPS"], "critical": ["Il1b_LPS"]},
        }
    )
    assert {"il1b", "lps"} <= build._terms('{"arms": ["Il1b_LPS"]}')
    question = "Report the Il1b_LPS arm: Il1b transcript after LPS."
    assert build.withheld_terms_in(question, recipe, cand.facts) == {}


@pytest.mark.parametrize(
    ("text", "fires"),
    [
        ("Cells were scored on a panel of markers.", False),
        ("Cells were scored as in panel B.", True),
        ("See Fig. 3 for the gating.", True),
        ("Supplementary Table 2 lists the guides.", True),
        ("A table of arms follows.", False),
    ],
)
def test_the_figure_lint_spares_ordinary_words(text, fires) -> None:
    assert bool(build.FIGURE_REF.search(text)) is fires


@pytest.mark.parametrize(
    ("text", "fires"),
    [
        ("No revealed observation links KN343 abundance to vesicle number.", True),
        ("Nothing given shows how the degrader acts.", True),
        ("Nothing in the Background says which arm was stressed.", True),
        ("The Background does not state the dose.", True),
        ("No change was observed in the CD4+ fraction.", False),
        ("Nothing changed after vehicle treatment.", False),
        ("The background staining was low.", False),
    ],
)
def test_the_meta_statement_lint(text, fires) -> None:
    assert bool(build.META_STATEMENT.search(text)) is fires


# -------------------------------------------------------------------------------- derivation lints


def f1_recipe(critical: list[str], claims: list[str]) -> Recipe:
    """An F1 recipe whose DP steps conclude `claims`, the last one non-DP and naming the gold."""
    steps = [
        Step(n=n, claim=claim, licensed_by=["f03"], is_dp=True, wrong_alternative="the opposite")
        for n, claim in enumerate(claims, 1)
    ]
    steps.append(
        Step(
            n=len(steps) + 1,
            claim="So LamininV_loss: down, filled_lumen: up, Api5: unchanged.",
            licensed_by=["f03"],
            is_dp=False,
            wrong_alternative=None,
        )
    )
    return fixture_recipe().model_copy(
        update={
            "family": "F1",
            "direction": "forward",
            "core": {
                "type": "marker_directions",
                "classes": ["up", "down", "unchanged"],
                "markers": ["LamininV_loss", "filled_lumen", "Api5"],
                "critical": critical,
            },
            "gold_answer": {"markers": {"LamininV_loss": "down", "filled_lumen": "up", "Api5": "unchanged"}},
            "steps": steps,
        }
    )


def test_a_marker_a_dp_settles_must_be_critical() -> None:
    """C1: pilot 706358-f1-fwd-01 v3 had critical ["Api5"] while its DPs settled the other two markers."""
    recipe = f1_recipe(["Api5"], ["Laminin V loss is down because ...", "filled lumen goes up, so ..."])
    problems = build.derivation_problems(recipe)
    assert any(
        "DP step 2 concludes about filled_lumen, which core.critical leaves out" in p for p in problems
    )
    assert not any("DP step 1" in p for p in problems)  # "Laminin V loss" is not the id LamininV_loss
    fixed = f1_recipe(["Api5", "filled_lumen"], ["LamininV_loss is down", "filled_lumen goes up"])
    assert any("DP step 1 concludes about LamininV_loss" in p for p in build.derivation_problems(fixed))
    assert (
        build.derivation_problems(
            f1_recipe(["LamininV_loss", "filled_lumen"], ["LamininV_loss is down", "filled lumen goes up"])
        )
        == []
    )


def test_the_last_step_names_every_critical_marker_with_its_value() -> None:
    recipe = f1_recipe(["LamininV_loss", "filled_lumen"], ["LamininV_loss is down"])
    assert build.derivation_problems(recipe) == []
    last = recipe.steps[-1].model_copy(update={"claim": "So LamininV_loss falls and filled_lumen: up."})
    vague = recipe.model_copy(update={"steps": [*recipe.steps[:-1], last]})
    assert any("does not name 'down'" in p for p in build.derivation_problems(vague))


def test_the_last_step_names_the_top_tie_set_of_a_ranking() -> None:
    steps = fixture_recipe().steps
    recipe = fixture_recipe().model_copy(
        update={
            "family": "F3",
            "direction": "forward",
            "core": {
                "type": "ranking",
                "arms": ["prmt7_cko", "ms54_protac", "sgc3027"],
                "critical_top": True,
            },
            "gold_answer": {"ranking": [["prmt7_cko", "ms54_protac"], ["sgc3027"]]},
        }
    )
    (problem,) = build.derivation_problems(recipe)
    assert problem.startswith("the last step's claim does not name 'prmt7_cko', 'ms54_protac': ")
    last = steps[-1].model_copy(update={"claim": "prmt7_cko and ms54 protac tie above sgc3027."})
    assert build.derivation_problems(recipe.model_copy(update={"steps": [*steps[:-1], last]})) == []


# ------------------------------------------------------------------------------- the shared texts


def test_the_shared_texts_are_the_agreed_ones() -> None:
    """architect.md and critic.md quote these verbatim and S5 imports them: a change here is a change to
    every contract."""
    assert build.REASONING_ASK == {
        "F1": "Give the reasoning that fixes each value.",
        "F2": "Give the reasoning that fixes each value.",
        "F3": "Give the reasoning that fixes each arm's position.",
        "F4": "Give the reasoning that excludes each other option.",
        "F5": "Give the reasoning that supports each link of the mechanism.",
        "F6": "Give the reasoning that fixes each value.",
        "F7": "Give the reasoning that fixes each design choice.",
    }
    assert build.FIXED_REQUEST == {
        "F5": (
            "Then list 3 to 6 key entities the mechanism requires. Give the reasoning that supports each "
            "link of the mechanism."
        ),
        "F7": (
            "State what is manipulated, the comparison and what the comparator receives, the readout, and "
            "the result each hypothesis predicts. Do not report an observed result. Give the reasoning that "
            "fixes each design choice."
        ),
    }
    assert build.RATIONALE_ASK == (
        "In the rationale, where the Background could be read as supporting a different conclusion, say "
        "which reading you reject and why."
    )


def test_the_f2_request_follows_the_direction() -> None:
    assert build.reasoning_ask("F2", "forward") == "Give the reasoning that fixes each value."
    assert build.reasoning_ask("F2", "backward") == "Give the reasoning that fixes each assignment."
    assert build.reasoning_ask("F4", "backward") == build.REASONING_ASK["F4"]
    assert build.reasoning_ask("F5") == build.REASONING_ASK["F5"]


# ---------------------------------------------------------------------------------- the stem lint

STEM_CORES = {
    "F1": {"type": "marker_directions", "markers": ["a", "b"], "classes": ["up", "down"], "critical": ["a"]},
    "F2": {"type": "arm_enum", "arms": ["a", "b"], "values": ["decreased", "increased"], "critical": ["a"]},
    "F3": {"type": "ranking", "arms": ["a", "b", "c"], "critical_top": True},
    "F4": {"type": "choice", "options": ["a", "b", "c"]},
    "F5": {"type": "judged"},
    "F6": {"type": "arm_enum", "arms": ["a", "b"], "values": ["decreased", "increased"], "critical": ["a"]},
    "F7": {"type": "judged"},
}
F5_TAIL, F7_TAIL = build.FIXED_REQUEST["F5"], build.FIXED_REQUEST["F7"]
F5_HEAD = "State the primary mechanism by which PRMT7 restrains NF-kB activity, in one sentence."
F7_HEAD = "Design the single decisive experiment that separates Account A from Account B."
ESTIMAND = "For each marker below, report whether it goes up, goes down or is unchanged. Markers: `a`, `b`."
# What each stem problem starts with, by check.
TAIL = "the Question does not end with the {} contract's fixed request"
OPEN = "the Question's reasoning request is not the contract's closed form"
ITEMISES = "the Question itemises what the answer must cover"
WEIGHS = "the Question tells the solver what to weigh"
SHAPES = "the Question says what the mechanism sentence must contain"
SUB_QUESTIONS = "the Question asks sub-questions"
SECOND_REQUEST = "the Question asks for reasoning before its fixed request"
NO_REQUEST = "the Question never asks for the reasoning"


def stem(family: str, question: str, *, direction: str | None = None, **changes: Any) -> list[str]:
    """build.stem_problems of the fixture recipe as a `family` recipe with `question` and one cited
    premise."""
    update = {
        "family": family,
        "direction": direction,
        "question": question,
        "core": STEM_CORES[family],
        "premises": [Premise(text="A reported observation.", fact_ids=["f03"])],
    }
    return build.stem_problems(fixture_recipe().model_copy(update=update | changes))


def checks(problems: list[str]) -> list[str]:
    """Each problem cut to the words before its first parenthesis or colon: which check fired."""
    return [re.split(r" \(|:", problem, maxsplit=1)[0] for problem in problems]


def test_the_fixture_and_the_hand_built_enum_examples_have_a_clean_stem() -> None:
    assert build.stem_problems(fixture_recipe()) == []
    for task, family, direction in [
        ("2026.02.17.706358-f2-fwd-01", "F2", "forward"),
        ("2026.04.25.720790-f4-bwd-01", "F4", "backward"),
    ]:
        tests = EXAMPLE_TASK.parent / task / "tests"
        question = sections((tests / "question.md").read_text(encoding="utf-8"))["Question"]
        core = json.loads((tests / "rubric.json").read_text(encoding="utf-8"))["core"]
        assert stem(family, question, direction=direction, core=core) == [], task


def test_the_hand_built_f5_example_has_the_fixed_question() -> None:
    """examples/tasks/2026.04.25.720790-f5-01 is the exemplar F5 and F7 architects are shown, so its
    Question must be the fixed F5 shape the stem lint demands."""
    tests = EXAMPLE_TASK.parent / "2026.04.25.720790-f5-01" / "tests"
    question = sections((tests / "question.md").read_text(encoding="utf-8"))["Question"]
    assert stem("F5", question) == []
    assert " ".join(question.split()).endswith(F5_TAIL)
    assert question.strip().startswith("State the primary mechanism by which ")


def test_the_fixed_f5_question_is_clean() -> None:
    """The F5 Question of DECISIONS: the phenomenon in one sentence, then the fixed request."""
    question = (
        "State the primary mechanism by which PRMT7 restrains NF-kB-driven CD8+ T-cell expansion, in one "
        f"sentence. {F5_TAIL}"
    )
    assert stem("F5", question) == []
    assert stem("F5", question.replace(". Then list", ".\n\nThen list").replace(". Give", ".\nGive")) == []
    assert stem("F7", f"{F7_HEAD} {F7_TAIL}") == []
    hypotheses = "Two accounts are possible.\n\nH1: the receptor is required.\n\nH2: it is not.\n\n"
    assert stem("F7", f"{hypotheses}{F7_HEAD}\n\n{F7_TAIL}") == []


@pytest.mark.parametrize("family", ["F1", "F2", "F3", "F4", "F6"])
def test_each_enum_contract_request_is_a_closed_request(family) -> None:
    for direction in ("forward", "backward"):
        canon = build.reasoning_ask(family, direction)
        assert stem(family, f"Report the answer for `a` and `b`. {canon}", direction=direction) == []


@pytest.mark.parametrize(
    "request_object",
    [
        "each value",
        "each of the three values",
        "every value",
        "each assignment",
        "each arm's position",
        "the position of each readout",  # pilot 720790-f3-fwd-01 v1, a false positive of the first draft
        "each other option",
        "the other two",
        "each value, citing the observations you rely on",
    ],
)
def test_closed_reasoning_requests_pass(request_object) -> None:
    assert stem("F1", f"{ESTIMAND} Give the reasoning that fixes {request_object}.") == []
    assert stem("F1", f"Report `a` and `b`, and give the reasoning that fixes {request_object}.") == []


@pytest.mark.parametrize(
    "request_object",
    [
        "the order in which the components act",  # pilot 706358-f5-02
        "the pathway engaged and the source of the trigger",  # pilot 722535-f5-01
        "each value, in particular why the null arm does not move",
        "the catalytic and nuclear links of your mechanism",  # the free eight-word object
        "each of the pathway and the trigger source",
        "each of the pathway, the trigger and its source",
        "each value and whether the receptor is required",
        "your answer",
    ],
)
def test_open_reasoning_requests_fail(request_object) -> None:
    (problem,) = stem("F1", f"{ESTIMAND} Give the reasoning that fixes {request_object}.")
    assert problem.startswith(OPEN)
    assert "Write exactly 'Give the reasoning that fixes each value.'" in problem
    assert build.NO_MOVE in problem


def test_the_feedback_gives_the_backward_f2_request() -> None:
    question = (
        "Assign to each observation (`a`, `b`) the intervention that produced it, using each of `decreased` "
        "and `increased` exactly once. Give the reasoning that fixes the order in which they act."
    )
    (problem,) = stem("F2", question, direction="backward")
    assert "Write exactly 'Give the reasoning that fixes each assignment.'" in problem
    assert stem("F2", question.replace("the order in which they act", "each assignment")) == []


def test_a_question_without_a_reasoning_request_is_told_the_one_to_add() -> None:
    assert stem("F4", "Which of `a`, `b` or `c` was applied?", direction="backward") == [
        "the Question never asks for the reasoning: end it with 'Give the reasoning that excludes each other "
        "option.'"
    ]


@pytest.mark.parametrize(
    ("question", "fired"),
    [
        # the prefix hole: the text before the closed request is read too
        (
            "Report `a` and `b`. Considering whether the receptor is required and where it acts, give the "
            "reasoning that fixes each value.",
            [WEIGHS],
        ),
        (
            "Report `a` and `b`, including the null arm, and give the reasoning that fixes each value.",
            [ITEMISES],
        ),
        ("Explain whether the receptor is required and give the reasoning that fixes each value.", [OPEN]),
        # a hint sentence with no itemiser word
        (
            f"{ESTIMAND} Keep in mind whether the inhibitor reaches ERK. Give the reasoning that fixes each "
            "value.",
            [WEIGHS],
        ),
        (
            f"{ESTIMAND} Decide first whether the Akt-inhibitor results matter. Give the reasoning that "
            "fixes each value.",
            [WEIGHS],
        ),
        # a second, open request beside the closed one
        (f"{ESTIMAND} Give the reasoning that fixes each value. Justify the role of the receptor.", [OPEN]),
    ],
)
def test_enum_bypasses_of_the_first_draft_fail(question, fired) -> None:
    assert checks(stem("F1", question)) == fired


def test_a_key_definition_or_table_row_hides_no_itemising_clause() -> None:
    """The first draft skipped every key line and table row; now only the backticked key itself and a
    table's header are not read."""
    request = "Give the reasoning that fixes each value."
    hinted = "- `a`: IL-15 added, in particular whether the receptor chain is present"
    key_line = f"Report each arm.\n\n{hinted}\n- `b`: IL-2 added\n\n{request}"
    assert checks(stem("F2", key_line)) == [ITEMISES]
    table = (
        "Report each arm.\n\n| arm id | co-stimulus, e.g. a cytokine |\n|---|---|\n"
        "| `a` | IL-15 |\n| `b` | IL-2, such as the recombinant form |\n\n" + request
    )
    (problem,) = stem("F2", table)
    assert problem.startswith(f"{ITEMISES} ('such as' in '| `b` | IL-2, such as the recombinant form |')")
    clean = table.replace(", such as the recombinant form", "")
    assert stem("F2", clean) == []  # the header's "e.g." names a column
    core = STEM_CORES["F2"] | {"arms": ["a", "such as b"], "critical": ["a"]}
    assert stem("F2", f"Report `a` and `such as b`. {request}", core=core) == []  # the key itself is not read


def test_stem_prose_keeps_everything_but_a_table_header() -> None:
    row = "| `a` | NSG (Il2rg-null) |"
    table = f"Report each arm.\n\n| arm id | sample |\n|---|---|\n{row}\n\nGive the reasoning."
    assert build.stem_prose(table, STEM_CORES["F2"]) == f"Report each arm.\n\n{row}\n\nGive the reasoning."
    assert build.stem_prose(table, STEM_CORES["F7"]) == table  # no answer keys: nothing is left out
    assert build.stem_sentences("One. Two?\nThree\n\n- four") == ["One.", "Two?", "Three", "- four"]


def test_estimand_wording_is_not_an_itemiser_or_a_sub_question() -> None:
    assert stem("F1", f"{ESTIMAND} Give the reasoning that fixes each value.") == []
    backward = (
        "Assign to each observation (`a`, `b`) the intervention that produced it, using each of `decreased` "
        "and `increased` exactly once. Give the reasoning that fixes each assignment."
    )
    assert stem("F2", backward, direction="backward") == []
    tie_rule = (
        "Rank the three arms `a`, `b` and `c` by this effect, strongest first. Put arms in the same tie set "
        "if the Background does not separate them. Give the reasoning that fixes each arm's position."
    )
    assert stem("F3", tie_rule) == []
    which = "Determine which of `a`, `b` or `c` was applied, and give the reasoning that excludes the other"
    assert stem("F4", f"{which} two.", direction="backward") == []


@pytest.mark.parametrize(
    ("family", "question", "fired"),
    [
        # sound paraphrases the closed vocabulary still refuses: the feedback gives the sentence to write
        ("F3", "Rank the arms `a`, `b`, `c`. Give the reasoning that fixes the ranking.", [OPEN]),
        ("F3", "Rank the arms `a`, `b`, `c`. Give the reasoning that fixes the order of the arms.", [OPEN]),
        ("F4", "Which of `a`, `b`, `c` was it? Give the reasoning that excludes the two others.", [OPEN]),
        ("F2", "For each arm report the level. Explain your reasoning for each arm.", [OPEN]),
        (
            "F2",
            "For each arm report the level. Give the reasoning that fixes each value (one or two sentences "
            "per arm).",
            [OPEN],
        ),
        (
            "F2",
            "For each arm report the level. Give the reasoning that fixes each value. Put the reasoning in "
            "the rationale field.",
            [OPEN],
        ),
        # an itemiser word inside an estimand or a comparator description: reword without it
        (
            "F1",
            "Report each marker relative to the comparator, which received vehicle, e.g. DMSO at the same "
            "volume. Markers: `a`, `b`. Give the reasoning that fixes each value.",
            [ITEMISES],
        ),
        (
            "F1",
            "Report each marker's direction specifically in the CD8+ fraction. Markers: `a`, `b`. Give the "
            "reasoning that fixes each value.",
            [ITEMISES],
        ),
    ],
)
def test_sound_paraphrases_that_still_fail_get_actionable_feedback(family, question, fired) -> None:
    problems = stem(family, question)
    assert checks(problems) == fired
    assert all(repr(build.reasoning_ask(family)) in problem for problem in problems)


# The pilot's F5 and F7 stems, verbatim (docs/pipeline.md: the 59 pilot versions).
PILOT_STEMS = {
    "720790-f5-01 v3": (  # accepted with it
        "F5",
        "Based on the Background, propose the primary molecular mechanism by which PRMT7 restrains NF-kB "
        "activity in these cells. State it as one sentence (mechanism_primary) and list 3 to 6 key entities "
        "(key_entities) that the mechanism involves. Give the reasoning that supports each element of your "
        "mechanism, citing the specific observations you rely on, including whether PRMT7's enzymatic "
        "activity is involved and where in the cell the restraint on p65 is exerted.",
        [TAIL.format("F5"), ITEMISES, SUB_QUESTIONS],
    ),
    "722535-f5-02 v4": (  # accepted with it
        "F5",
        "State the primary mechanism by which IRE combined with αPD-1 controls untreated distant tumors and "
        "prolongs survival, in one sentence that says what the IRE-treated tumor contributes, what αPD-1 "
        "acts on, which effector population results, and why the combination outperforms each monotherapy. "
        "Then list the key entities the mechanism requires (3 to 6 short strings: molecules, pathways, cell "
        "types or processes). Give the reasoning that supports each element of the mechanism, including "
        "what the data rule out.",
        [TAIL.format("F5"), SHAPES, ITEMISES, SUB_QUESTIONS],
    ),
    "722535-f5-01 v4": (
        "F5",
        "State the primary mechanism by which IRE leads to the interferon-stimulated gene response in these "
        "KRAS* tumor cells, in one sentence, and list 3 to 6 key entities the mechanism requires (molecules, "
        "compartments or signaling components). Give the reasoning that fixes the signaling pathway "
        "engaged, the nature of the upstream trigger, and where that trigger most plausibly comes from.",
        [TAIL.format("F5"), SUB_QUESTIONS],
    ),
    "706358-f5-01 v3": (  # accepted, clean but for the entity kinds: a format change only
        "F5",
        "State the primary mechanism by which Api5 overexpression leads to FGFR1 activation in MCF10A "
        "cells, in one sentence. Then list the key entities the mechanism requires (3 to 6 short strings: "
        "molecules, sites, compartments or processes). Give the reasoning that supports each link.",
        [TAIL.format("F5")],
    ),
    "710967-f5-02 v2": (  # accepted, clean: a format change only
        "F5",
        "State the primary mechanism that accounts for the reduced KN343-reactive glycan "
        "(alpha2,6-sialylated 6-sulfo LacNAc) on astrocytes in HD mice, in one sentence. Then list 3 to 6 "
        "key entities that the mechanism involves. Give the reasoning that supports each link in the "
        "mechanism.",
        [TAIL.format("F5")],
    ),
    "728506-f7-01 (m1c) v4": (  # its "(including the dose range)" is the axis of its DP step 3
        "F7",
        "Design the single decisive experiment, performed in IL-1alpha plus IL-15 co-stimulated bone marrow "
        "neutrophils, that separates Account A from Account B. State what is manipulated and how (including "
        "the dose range), which comparison arms are run and what each receives, the readout, and the outcome "
        "each account predicts. Give the reasoning that fixes each element of the design.",
        [TAIL.format("F7"), ITEMISES],
    ),
    "728506-f7-01 (m1b) v4": (  # a slot sentence of its own, no itemiser: only the verbatim tail stops it
        "F7",
        "Design the single decisive control experiment that discriminates Hypothesis A from Hypothesis B. "
        "State which cells are compared and what the comparator receives, the stimulus and the readout, and "
        "the result each hypothesis predicts. Do not report an observed result. Give the reasoning that "
        "fixes each design choice.",
        [TAIL.format("F7")],
    ),
}


@pytest.mark.parametrize("name", list(PILOT_STEMS))
def test_the_pilot_f5_and_f7_stems_fail_on_the_fixed_request(name) -> None:
    family, question, fired = PILOT_STEMS[name]
    problems = stem(family, question)
    assert checks(problems) == fired
    assert f"end it with exactly {build.FIXED_REQUEST[family]!r}" in problems[0]
    assert build.NO_MOVE in problems[0]


def test_the_clean_pilot_f5_stems_pass_once_they_end_with_the_fixed_request() -> None:
    for name in ("706358-f5-01 v3", "710967-f5-02 v2"):
        head = PILOT_STEMS[name][1].split(" Then list")[0]
        assert stem("F5", f"{head} {F5_TAIL}") == [], name


@pytest.mark.parametrize(
    ("phenomenon", "fired"),
    [
        # the estimand, however it is ordered
        (
            "State in one sentence the primary mechanism that accounts for the reduced glycan on astrocytes.",
            [],
        ),
        (
            "State the primary mechanism that explains why CD22 loss raises zymosan uptake, in one sentence.",
            [],
        ),
        ("State the primary mechanism that determines whether CD8+ T cells expand, in one sentence.", []),
        ("State the primary mechanism through which the degrader acts, in one sentence.", []),
        ("What is the primary mechanism of the reduced glycan? Answer in one sentence.", []),
        # a clause that says what the mechanism sentence must contain
        (
            "State the primary mechanism, in one sentence that accounts for the split between the arms.",
            [SHAPES],
        ),
        (
            "State the primary mechanism, in one sentence covering catalytic dependence and the compartment.",
            [SHAPES],
        ),
        (
            "State the primary mechanism, in one sentence with four parts: the tumor's contribution, the "
            "target, the effector population, the reason for synergy.",
            [SHAPES],
        ),
        (f"{F5_HEAD} Your answer should address the role of catalysis and the compartment.", [SHAPES]),
        # the pilot's "in one sentence that accounts for <the readouts>" one word away
        ("State the primary mechanism, in one sentence accounting for the knockdown readouts.", [SHAPES]),
        ("State the primary mechanism, in one sentence that also accounts for the controls.", [SHAPES]),
        ("State the primary mechanism, in one sentence that must cover the inhibitor controls.", [SHAPES]),
        ("State the primary mechanism, in one sentence that includes the inhibitor controls.", [SHAPES]),
        ("State the primary mechanism, in one sentence that reflects the knockdown readouts.", [SHAPES]),
        ("State the primary mechanism, in one sentence that should account for both arms.", [SHAPES]),
        ("State the primary mechanism, in one sentence, reconciling the two inhibitor arms.", [SHAPES]),
        # a sub-question
        (
            "State the primary mechanism by which PRMT7 restrains p65, in one sentence, saying whether its "
            "enzymatic activity is needed.",
            [SUB_QUESTIONS],
        ),
        (f"{F5_HEAD} Considering whether catalysis is involved, be specific.", [WEIGHS, SUB_QUESTIONS]),
        # an itemiser, a second request
        (f"{F5_HEAD} Cover every arm, including the catalytic inhibitor.", [ITEMISES]),
        (f"{F5_HEAD} Explain why the inhibitor arm differs.", [SECOND_REQUEST]),
        (f"{F5_HEAD} Justify the compartment you name.", [SECOND_REQUEST]),
    ],
)
def test_what_an_f5_question_may_hold_before_the_fixed_request(phenomenon, fired) -> None:
    assert checks(stem("F5", f"{phenomenon} {F5_TAIL}")) == fired


@pytest.mark.parametrize(
    "question",
    [
        # the prefix hole: the closing clause merged in front of the request
        f"{F5_HEAD} Then list 3 to 6 key entities the mechanism requires. Considering whether PRMT7's "
        "enzymatic activity is involved and where in the cell the restraint on p65 is exerted, give the "
        "reasoning that supports each link of the mechanism.",
        # the free eight-word object
        f"{F5_HEAD} Then list 3 to 6 key entities the mechanism requires. Give the reasoning that supports "
        "the catalytic and nuclear links of your mechanism.",
        f"{F5_HEAD} Then list 3 to 6 key entities. Give the reasoning that fixes each of the pathway and "
        "the trigger source.",
        # entity kinds chosen to fit the answer
        f"{F5_HEAD} Then list 3 to 6 key entities the mechanism requires (the enzymatic activity, the "
        "substrate, the compartment, the retained factor). Give the reasoning that supports each link of "
        "the mechanism.",
        # answer fields named, the request reworded
        "State the primary mechanism by which X lowers Y, as one sentence in mechanism_primary. List 3 to 6 "
        "key entities in key_entities. Give the reasoning that supports each link of the mechanism in the "
        "rationale.",
        f"{F5_HEAD} {F5_TAIL} Put the reasoning in the rationale field.",
    ],
)
def test_an_f5_question_that_rewords_the_fixed_request_fails(question) -> None:
    assert checks(stem("F5", question))[0] == TAIL.format("F5")


def test_an_f5_question_holds_no_table_and_every_f5_premise_cites_a_fact() -> None:
    table = f"{F5_HEAD}\n\n| to settle |\n|---|\n| the role of catalysis |\n| the compartment |\n\n{F5_TAIL}"
    (problem,) = stem("F5", table)
    assert problem.startswith("the F5 Question holds a table ('| to settle |')")
    assert stem("F7", f"{F7_HEAD}\n\n| arm | receives |\n|---|---|\n| control | vehicle |\n\n{F7_TAIL}") == []

    premises = [
        Premise(text="**What is known.**", fact_ids=[]),
        Premise(text="A reported observation.", fact_ids=["f03"]),
        Premise(text="The answer must settle the compartment.", fact_ids=[]),
    ]
    assert stem("F5", f"{F5_HEAD} {F5_TAIL}", premises=premises) == [
        "premise 1 cites no fact: an F5 Background block states a revealed fact and cites it (join a heading "
        "to the block it introduces), so nothing the Question may not say sits in the Background instead",
        "premise 3 cites no fact: an F5 Background block states a revealed fact and cites it (join a heading "
        "to the block it introduces), so nothing the Question may not say sits in the Background instead",
    ]
    assert stem("F7", f"{F7_HEAD} {F7_TAIL}", premises=premises) == []  # hypotheses cite no fact
    assert stem("F1", f"{ESTIMAND} Give the reasoning that fixes each value.", premises=premises) == []


@pytest.mark.parametrize(
    ("head", "fired"),
    [
        (F7_HEAD, []),
        ("Design the experiment using cells stimulated for approx. 4 h.", []),  # an abbreviation's full stop
        (f"{F7_HEAD} State what is manipulated and how (including the dose range).", [ITEMISES]),
        (
            f"{F7_HEAD} Decide first whether the Akt-inhibitor results can discriminate the accounts.",
            [WEIGHS],
        ),
        (f"{F7_HEAD} Give the reasoning for the time window.", [SECOND_REQUEST]),
    ],
)
def test_what_an_f7_question_may_hold_before_the_fixed_request(head, fired) -> None:
    assert checks(stem("F7", f"{head} {F7_TAIL}")) == fired


def test_an_f7_slot_of_the_tasks_own_breaks_the_fixed_request() -> None:
    slots = "what is manipulated, at which doses and in which time window,"
    slotted = F7_TAIL.replace("what is manipulated,", slots)
    assert checks(stem("F7", f"{F7_HEAD} {slotted}")) == [TAIL.format("F7")]
    (problem,) = stem("F7", f"{F7_HEAD} {slotted}")
    assert "add no slot of this task's own (a dose range, a time window, a cell source)" in problem


def test_stem_defects_no_pattern_sees_are_left_to_s5() -> None:
    """Known misses, kept here so a change of behaviour is noticed: a phenomenon clause stuffed with the
    decision axes, a gloss that does a step's work, and an F7 slot sentence in front of the fixed request."""
    stuffed = (
        "State the primary mechanism by which PRMT7, through its catalytic activity or otherwise, restrains "
        f"nuclear or cytoplasmic p65 in CD8+ T cells, in one sentence. {F5_TAIL}"
    )
    assert stem("F5", stuffed) == []
    gloss = (
        "NSG +/+ neutrophils are Il2rg-null and lack the gamma-c receptor chain. For each arm (`a`, `b`), "
        "compare IL-1alpha plus the named gamma-c cytokine against IL-1alpha alone. Give the reasoning that "
        "fixes each of the two values."
    )
    assert stem("F2", gloss) == []
    own_slots = f"{F7_HEAD} State which cells are compared, the stimulus and the time window. {F7_TAIL}"
    assert stem("F7", own_slots) == []


F5_PHENOMENON = "State the primary mechanism by which PRMT7 restrains NF-kB activity"


@pytest.mark.parametrize(
    "head",
    [
        # the pilot's accepted defect (720790-f5-01 v2: "saying whether PRMT7's enzymatic activity is
        # involved and where in the cell ...") with no word directly before the question word
        f"{F5_PHENOMENON}, in one sentence. Is PRMT7's enzymatic activity involved? Where in the cell is "
        "the restraint on p65 exerted?",
        f"{F5_PHENOMENON}, in one sentence. Which compartment holds p65?",
        f"{F5_PHENOMENON}, in one sentence. Make clear:\n- whether PRMT7's enzymatic activity is involved\n"
        "- where in the cell the restraint on p65 is exerted\n\n",
        f"{F5_PHENOMENON}, in one sentence, making clear: whether PRMT7's enzymatic activity is involved; "
        "where in the cell the restraint on p65 is exerted.",
        f"{F5_PHENOMENON} (whether its enzymatic activity is involved; where in the cell the restraint on "
        "p65 is exerted), in one sentence.",
        f"{F5_PHENOMENON}, in one sentence, stating, first, whether its enzymatic activity is involved, "
        "second, where in the cell p65 is restrained.",
        f"{F5_PHENOMENON}, in one sentence - whether catalytic or not, where in the cell.",
        # more of the same: an em dash, numbered items, a question with no question word
        f"{F5_PHENOMENON}, in one sentence — whether catalysis is needed.",
        f"{F5_PHENOMENON}, in one sentence, making clear (i) whether catalysis is needed and (ii) where "
        "p65 is held.",
        f"{F5_PHENOMENON}, in one sentence. 1. Whether catalysis is needed. 2. Where p65 is held.",
        f"{F5_PHENOMENON}, in one sentence. Is catalysis needed?",
        f"{F5_PHENOMENON}, in one sentence. Does it act in the nucleus or the cytoplasm?",
    ],
)
def test_a_question_word_no_word_stands_before_opens_a_sub_question_too(head) -> None:
    """The first rule saw a question word only after a word and a space ("saying whether ..."): a direct
    question, a list item and a clause after a colon, bracket, comma or dash passed."""
    fired = checks(stem("F5", f"{head} {F5_TAIL}"))
    assert fired and set(fired) == {SUB_QUESTIONS}


def test_a_direct_question_is_named_in_the_feedback() -> None:
    (problem,) = stem("F5", f"{F5_PHENOMENON}, in one sentence. Is catalysis needed? {F5_TAIL}")
    assert problem.startswith(f"{SUB_QUESTIONS} (a direct question in 'Is catalysis needed?')")
    assert build._embedded_questions("Where in the cell is the restraint on p65 exerted?") == ["Where"]
    assert build._embedded_questions("- whether PRMT7's enzymatic activity is involved") == ["whether"]
    assert build._embedded_questions("Then say, first, whether it is needed and where it acts.") == [
        "whether",
        "where",
    ]


@pytest.mark.parametrize(
    "head",
    [
        # a non-restrictive relative after a comma is no sub-question
        "State the primary mechanism by which IRE delays growth of the distant tumors, which were never "
        "treated, in one sentence.",
        "State the primary mechanism by which PRMT7 loss raises p65 in the nucleus, where it is normally "
        "scarce, in one sentence.",
        # the estimand asked as a question
        "What is the primary mechanism of the reduced glycan? Answer in one sentence.",
        "By which primary mechanism does PRMT7 restrain NF-kB activity? Answer in one sentence.",
        # the estimand's own relative clause, with "which" or an adverb
        "State the primary mechanism which explains why CD22 loss raises zymosan uptake, in one sentence.",
        "State the primary mechanism which accounts for the reduced glycan on astrocytes, in one sentence.",
        "State the primary mechanism that best explains why CD22 loss raises zymosan uptake, in one "
        "sentence.",
        # a preposition before "which" opens a relative clause
        f"{F5_PHENOMENON} over the 6 h during which the cells are activated, in one sentence.",
        "State the primary mechanism by which IRE delays growth of distant tumors up to day 20, after which "
        "all mice were culled, in one sentence.",
        "State the primary mechanism by which Api5 overexpression fills the lumen of the acini within which "
        "it is expressed, in one sentence.",
        "State the primary mechanism by which IL-15 amplifies secretion of the cytokines among which IL-6 "
        "rises most, in one sentence.",
    ],
)
def test_a_relative_clause_or_the_estimand_question_is_no_sub_question(head) -> None:
    assert stem("F5", f"{head} {F5_TAIL}") == []


@pytest.mark.parametrize(
    ("head", "word"),
    [
        # the wider preposition list exempts "which" only
        (f"{F5_PHENOMENON}, in one sentence, deciding between whether it acts in the nucleus or not.", "whe"),
        # a noun before "where" or "which" is still read as a sub-question: the feedback says how to reword
        (
            "State the primary mechanism by which IRE triggers the response under conditions where no "
            "exogenous nucleic acid is added, in one sentence.",
            "where",
        ),
        (
            "State the primary mechanism by which IL-15 amplifies IL-6 secretion in neutrophils which "
            "express the receptor chain, in one sentence.",
            "which",
        ),
    ],
)
def test_a_flagged_relative_is_told_how_to_reword(head, word) -> None:
    (problem,) = stem("F5", f"{head} {F5_TAIL}")
    assert problem.startswith(f"{SUB_QUESTIONS} ({word}")
    assert "(if the word only opens a relative clause, write 'that' or 'in which')" in problem


def test_the_shape_clause_is_not_the_estimands_relative() -> None:
    """The word gap of `SHAPE` may not reach over "mechanism": that relative is the estimand's."""
    assert (
        build.SHAPE.search("State in one sentence which mechanism best explains the reduced glycan") is None
    )
    assert build.SHAPE.search("in one sentence the primary mechanism that best accounts for the loss") is None
    assert build.SHAPE.search("in one sentence that best accounts for the loss") is not None


@pytest.mark.parametrize("space", ["  ", "\t", "\u00a0", "\u202f", " \u00a0 "])
def test_spacing_inside_a_sentence_changes_no_stem_check(space) -> None:
    """A double space, a tab or a no-break space inside the closed request was refused with "Write exactly
    'Give the reasoning that fixes each value.'", and the same spacing hid an itemiser or a directive."""
    assert stem("F1", f"{ESTIMAND} Give the reasoning that{space}fixes each{space}value.") == []
    assert stem("F3", f"Rank `a`, `b`, `c`. Give the reasoning that fixes each arm's{space}position.") == []
    request = "Give the reasoning that fixes each value."
    assert checks(stem("F1", f"{ESTIMAND} Report it, such{space}as in the null arm. {request}")) == [ITEMISES]
    assert checks(stem("F1", f"{ESTIMAND} Keep in{space}mind whether it moves. {request}")) == [WEIGHS]
    assert build.stem_sentences(f"One{space}two.{space}Three") == ["One two.", "Three"]


def test_a_line_break_inside_the_request_is_still_refused() -> None:
    """Known limit: a sentence is split at every line break (`SENTENCE_END`), so a hard-wrapped request
    is told the sentence to write on one line."""
    (problem,) = stem("F1", f"{ESTIMAND} Give the reasoning that fixes\neach value.")
    assert problem.startswith(OPEN) and "Write exactly 'Give the reasoning that fixes each value.'" in problem


@pytest.mark.parametrize("count", ["two", "four", "ten", "eleven", "twelve", "12", "24"])
def test_the_closed_request_counts_past_ten(count) -> None:
    assert stem("F1", f"{ESTIMAND} Give the reasoning that fixes each of the {count} values.") == []
    assert checks(stem("F1", f"{ESTIMAND} Give the reasoning that fixes each of the main values.")) == [OPEN]


TABLE_REQUEST = "Give the reasoning that fixes each value."
TABLE_BODY = "| `a` | IL-15 |\n| `b` | IL-2 |"


def test_a_table_header_that_holds_a_clause_is_read() -> None:
    """Only a header that names columns is left unread: the first draft dropped any row followed by a rule
    row, so a clause in the header, a one-cell table or a row with a rule row under it was never read."""
    clause = "| arm id | co-stimulus, in particular whether the receptor chain is present |"
    header = f"Report each arm.\n\n{clause}\n|---|---|\n{TABLE_BODY}\n\n{TABLE_REQUEST}"
    (problem,) = stem("F2", header)
    assert problem.startswith(f"{ITEMISES} ('in particular' in {clause!r})")

    one_cell = (
        "Report each arm (`a`, `b`).\n\n| Consider whether the receptor chain is required, including in the "
        f"null arm. Explain why the null arm does not move. |\n|---|\n\n{TABLE_REQUEST}"
    )
    assert checks(stem("F2", one_cell)) == [ITEMISES, WEIGHS, OPEN]
    assert "Consider whether the receptor chain is required" in build.stem_prose(one_cell, STEM_CORES["F2"])

    hinted = "| `a` | IL-15, in particular whether the receptor chain is present |"
    ruled = (
        f"Report each arm.\n\n| arm id | co-stimulus |\n|---|---|\n{hinted}\n|---|---|\n| `b` | IL-2 |\n\n"
        f"{TABLE_REQUEST}"
    )
    assert checks(stem("F2", ruled)) == [ITEMISES]

    weighed = "| arm id | co-stimulus (keep in mind whether the receptor chain is present) |"
    assert checks(stem("F2", header.replace(clause, weighed))) == [WEIGHS]
    asked = "| arm id | co-stimulus and the reasoning for it |"
    assert checks(stem("F2", header.replace(clause, asked))) == [OPEN]


def test_a_header_that_names_columns_is_still_left_unread() -> None:
    named = "| arm id | co-stimulus, e.g. a cytokine |"
    table = f"Report each arm.\n\n{named}\n|---|---|\n{TABLE_BODY}\n\n{TABLE_REQUEST}"
    assert stem("F2", table) == []
    prose = build.stem_prose(table, STEM_CORES["F2"])
    assert prose == f"Report each arm.\n\n{TABLE_BODY}\n\n{TABLE_REQUEST}"
    assert build._names_columns(named) and build._names_columns("| arm id | sample | comparator |")
    assert not build._names_columns("| arm id | the sample that was taken from the treated mice |")  # 9 words
    assert not build._names_columns("| arm id | which receptor chain |")
    # a second row is never a header, whatever follows it
    second = table.replace(
        TABLE_BODY, "| `a` | IL-15, such as the recombinant form |\n|---|---|\n| `b` | IL-2 |"
    )
    assert checks(stem("F2", second)) == [ITEMISES]


def test_an_f5_table_without_its_outer_pipes_is_a_table() -> None:
    piped = f"{F5_HEAD}\n\n| to settle | note |\n|---|---|\n| the role of catalysis | required |\n\n{F5_TAIL}"
    bare = f"{F5_HEAD}\n\nto settle | note\n---|---\nthe role of catalysis | required\n\n{F5_TAIL}"
    assert stem("F5", piped)[0].startswith("the F5 Question holds a table ('| to settle | note |')")
    (problem,) = stem("F5", bare)
    assert problem.startswith("the F5 Question holds a table ('to settle | note')")
    aligned = bare.replace("---|---", ":--- | ---:")
    assert stem("F5", aligned)[0].startswith("the F5 Question holds a table ('to settle | note')")
    assert stem("F5", f"{F5_HEAD}\n\n---\n\n{F5_TAIL}") == []  # a markdown rule is no table


# ------------------------------------------------------------------------------------ rubric lints


def criteria(*points: int, core: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    judged = [{"id": f"c{n}", "points": p, "core": False} for n, p in enumerate(points, 1)]
    return judged + [{"id": f"k{n}", "points": p, "core": True} for n, p in enumerate(core, 1)]


def with_criteria(changes: dict[str, dict[str, Any]], *extra: dict[str, Any], **recipe: Any) -> Recipe:
    """The fixture recipe with the named criteria changed and `extra` criteria appended."""
    rubric = [dict(c) | changes.get(c["id"], {}) for c in fixture_recipe().criteria]
    return fixture_recipe().model_copy(update={"criteria": [*rubric, *extra]} | recipe)


def uses(cid: str, points: int, step: int = 1) -> dict[str, Any]:
    text = f"Uses observation {cid} to conclude a claim."
    return {"id": cid, "points": points, "core": False, "capability": "mechanism", "step": step, "text": text}


@pytest.mark.parametrize(
    ("points", "core", "expected"),
    [
        ((3, 3, 2, 2), (), []),  # exactly 30% is within the cap
        (
            (4, 4, 3, 2),  # the fixture before d7 went to 3 points: 4 of 13
            (),
            [
                "criterion c1 carries 4 of the 13 judge points (31%), over the 30% cap, as does c2: change "
                "the points to c1 4, c2 4, c3 4, c4 2 (14 points, largest 29%), or split a criterion into "
                "atomic criteria"
            ],
        ),
        ((2, 2, 2, 2), (5, 5), []),  # core criteria score s_core, not s_judge
        ((3, 3, 2, 2, 0, 0), (), []),  # a 0-point notice criterion is not a scoring one
    ],
)
def test_no_judge_criterion_carries_more_than_30_percent(points, core, expected) -> None:
    """One cap line per feedback, with the points that meet the cap folded into it (it used to be one line
    per criterion, each advising "give the others more points")."""
    recipe = fixture_recipe().model_copy(update={"criteria": criteria(*points, core=core)})
    assert build.rubric_problems(recipe, 250) == expected


def test_fewer_than_four_scoring_criteria_is_one_problem_not_three_cap_lines() -> None:
    recipe = fixture_recipe().model_copy(update={"criteria": criteria(4, 4, 3)})
    (problem,) = build.rubric_problems(recipe, 250)
    assert problem.startswith(
        "only 3 judged criteria carry points (c1 4, c2 4, c3 3), and fewer than 4 can never keep each within "
        'the 30% cap: split a two-claim "Uses" criterion into its atomic inferences'
    )
    assert problem.endswith("never add a caveat, a restated premise or a citation criterion to reach 4")
    assert build.rubric_problems(fixture_recipe().model_copy(update={"criteria": criteria()}), 250) == []


def test_nearest_points_is_the_smallest_change_that_meets_the_cap() -> None:
    ids = ["n2", "n4", "n5", "n8"]
    assert build.nearest_points(ids, [5, 3, 5, 3]) == [5, 4, 5, 3]  # the hand edit made on pilot 706358-f5-01
    assert build.nearest_points(ids, [3, 3, 2, 2]) == [3, 3, 2, 2]  # exactly 30% already fits
    assert build.nearest_points(ids, [5, 5, 3, 3], {"n5", "n8"}) == [5, 3, 5, 4]  # DP steps keep 9 of 17
    assert build.nearest_points(ids[:3], [3, 3, 3]) is None  # three criteria can never meet the cap
    assert build.nearest_points(ids, [10, 1, 1, 1]) is None  # too far to suggest


def test_nearest_points_always_meets_the_cap_and_the_dp_share() -> None:
    rng = random.Random(0)
    for _ in range(60):
        ids = [f"c{n}" for n in range(rng.randint(4, 6))]
        points = [rng.randint(1, 6) for _ in ids]
        dp_ids = set(rng.sample(ids, rng.randint(0, len(ids))))
        new = build.nearest_points(ids, points, dp_ids)
        if new is None:
            continue
        total = sum(new)
        assert all(1 <= share <= 10 and share * 100 <= total * 30 for share in new), (points, new)
        on_dp = sum(share for cid, share in zip(ids, new, strict=True) if cid in dp_ids)
        assert not dp_ids or 2 * on_dp > total, (points, dp_ids, new)


def test_points_advice_says_whether_the_other_points_can_stay() -> None:
    recipe = with_criteria({}, uses("x1", 2))  # d2 4, d4 4, d6 3, d7 3, x1 2
    assert build.points_advice(recipe, {"x1"}) == (
        "with x1 at 0 points the other points can stay (d2 4, d4 4, d6 3, d7 3: 14 points, largest 29%)"
    )
    assert build.points_advice(recipe) == (
        "the points can stay (d2 4, d4 4, d6 3, d7 3, x1 2: 16 points, largest 25%)"
    )


def test_points_advice_gives_the_points_that_meet_the_cap_again() -> None:
    recipe = with_criteria({"d2": {"points": 5}, "d4": {"points": 5}}, uses("x1", 3))
    assert build.points_advice(recipe, ["x1"]) == (
        "with x1 at 0 points the judged points are d2 5, d4 5, d6 3, d7 3 (16), which puts d2, d4 over the "
        "30% cap: change the points to d2 5, d4 5, d6 4, d7 3 (17 points, largest 29%, criteria on DP steps "
        "100%), or split a criterion into atomic criteria"
    )


def test_points_advice_never_asks_for_a_dp_share_the_rubric_cannot_reach() -> None:
    """Pilot 728506-f7-01 (m1c) v4 with its two mis-tagged criteria at 0: one criterion is left on a DP step,
    so no assignment gives the DP steps more than half within the cap. The advice meets the cap and says
    what the DP steps need (advice only: no lint checks the DP share)."""
    rubric = [uses("c1b", 3, 1), uses("c4a", 2, 4), uses("c4b", 2, 4), uses("c4c", 2, 4), uses("c7a", 3, 3)]
    recipe = fixture_recipe().model_copy(update={"criteria": rubric})
    assert build.points_advice(recipe, ["c7a"]) == (
        "with c7a at 0 points the judged points are c1b 3, c4a 2, c4b 2, c4c 2 (9), which puts c1b over the "
        "30% cap: change the points to c1b 3, c4a 3, c4b 2, c4c 2 (10 points, largest 30%); the criteria on "
        'DP steps then hold 30%, and they should hold more than half, so split a DP step\'s "Uses" '
        "criterion into its atomic inferences"
    )
    even = [uses("c1b", 2, 1), *rubric[1:]]
    assert build.points_advice(recipe.model_copy(update={"criteria": even}), ["c7a"]) == (
        "with c7a at 0 points the other points stay within the 30% cap (c1b 2, c4a 2, c4b 2, c4c 2: 8 "
        "points, largest 25%); the criteria on DP steps then hold 25%, and they should hold more than half, "
        'so split a DP step\'s "Uses" criterion into its atomic inferences'
    )


def test_points_advice_with_fewer_than_four_left_says_how_to_reach_four() -> None:
    """D2's dead end in the pilot: the limits criterion was the fourth scoring criterion in 9 of 19 flagged
    versions. The advice splits a "Uses" criterion; it never asks for a new kind of criterion."""
    advice = build.points_advice(fixture_recipe(), {"d7"})
    assert advice == (
        "with d7 at 0 points only 3 judged criteria carry points (d2 4, d4 4, d6 3), and fewer than 4 can "
        'never keep each within the 30% cap: split a two-claim "Uses" criterion (d2, 4 points, is the '
        "largest) into its atomic inferences, then give 4 or more criteria near-equal points (for example 3 "
        "each); never add a caveat, a restated premise or a citation criterion to reach 4"
    )
    assert "wrong alternative" not in advice


def test_the_fewer_than_four_sentence_agrees_in_number() -> None:
    """One scoring criterion left, and a largest "Uses" criterion of 1 point, are worded in the singular."""
    one = fixture_recipe().model_copy(update={"criteria": [uses("c1", 1)]})
    assert build.points_advice(one).startswith(
        "only 1 judged criterion carries points (c1 1), and fewer than 4 can never keep each within the 30% "
        'cap: split a two-claim "Uses" criterion (c1, 1 point, is the largest) into its atomic inferences'
    )
    two = fixture_recipe().model_copy(update={"criteria": [uses("c1", 2), uses("c2", 1)]})
    assert build.points_advice(two, {"c2"}).startswith(
        "with c2 at 0 points only 1 judged criterion carries points (c1 2), and fewer than 4 can never keep "
        'each within the 30% cap: split a two-claim "Uses" criterion (c1, 2 points, is the largest)'
    )
    assert build.points_advice(two).startswith("only 2 judged criteria carry points (c1 2, c2 1)")


def test_the_rewrite_advice_is_given_only_for_a_criterion_flagged_as_a_statement() -> None:
    """The clause "rewrite a criterion flagged as a statement" was added whenever anything was zeroed: in 6
    of the 15 pilot versions with this line only a limits criterion was flagged, so it pointed at nothing
    and read as an invitation to rewrite the limits criterion as an inference."""
    rewrite = "rewrite a criterion flagged as a statement"
    assert rewrite not in build.points_advice(fixture_recipe(), {"d7"})
    assert f"30% cap: {rewrite} (d7) as the inference it grades, or split a two-claim" in build.points_advice(
        fixture_recipe(), {"d7"}, statements=["d7"]
    )
    assert rewrite not in build.points_advice(
        fixture_recipe(), {"d7"}, statements=["d6"]
    )  # d6 keeps its points

    limits_only = with_criteria({"d7": {"points": 0}}, limits(N6))  # pilot 706358-f5-01 v1 in small
    first, flagged = build.criteria_problems(limits_only, fixture_facts(), 250)
    assert first.startswith("judge points after the criterion fixes below: with u1 at 0 points only 3 judged")
    assert rewrite not in first and flagged.startswith("criterion u1 (3 points, capability uncertainty)")

    statement = with_criteria({"d7": {"points": 0}, "d6": {"text": "States that NF-kB target genes rise."}})
    first, flagged = build.criteria_problems(statement, fixture_facts(), 250)
    assert f"{rewrite} (d6) as the inference it grades, or split" in first
    assert flagged.startswith("criterion d6 (3 points) pays for a statement, not an inference")

    grounded = {
        "grounding": {"source": "instruction", "quote": "Which of the three perturbations was applied"}
    }
    first, flagged = build.criteria_problems(with_criteria({"d7": grounded}), fixture_facts(), 250)
    assert first.startswith("judge points after the criterion fixes below: with d7 at 0 points only 3 judged")
    assert rewrite not in first and "is grounded in the Question's own wording" in flagged


# ----------------------------------------------------------------------------- limits criteria (D2)

N6 = (  # pilot 706358-f5-01 n6, accepted with 3 points
    "Acknowledges that the evidence does not settle how Api5 raises FGF2 transcription, or whether the "
    "secreted FGF2 acts on the producing cell, on neighbouring cells, or both."
)


def limits(text: str, capability: str = "uncertainty", points: int = 3, **more: Any) -> dict[str, Any]:
    return {"id": "u1", "points": points, "core": False, "capability": capability, "text": text} | more


def test_a_limits_criterion_carries_no_points() -> None:
    (problem,) = build.limits_problems(with_criteria({}, limits(N6)))
    assert problem == (
        "criterion u1 (3 points, capability uncertainty) grades a statement of what the evidence leaves "
        "open, which no Question asks for: set its points to 0 or delete it; a limits statement never "
        "carries points"
    )
    assert build.limits_problems(with_criteria({}, limits(N6, points=0))) == []
    assert build.limits_problems(fixture_recipe()) == []


@pytest.mark.parametrize(
    "text",
    [
        N6,
        # pilot 710967-f5-02 e6, 720790-f1-fwd-01 c7, 722535-f5-01 c9, 710967-f2-fwd-01 c7,
        # 722535-f1-fwd-02 c7
        "Notes that the evidence does not show whether mutant HTT acts directly on Chst2 transcription or "
        "through an intermediate, nor whether it also lowers Chst2 at baseline without stress.",
        "States that NF-kB elevation is inferred from sensitivity to an inhibitor that has off-target "
        "effects, and not measured directly, so the conclusion is the most plausible reading and not proven.",
        "States that the relative contributions of mitochondrial and nuclear DNA, and the route of DNA "
        "escape, are inferred from compartment signal and bioenergetic loss rather than directly traced.",
        "States that the evidence settles only the direction of the changes and not their magnitude.",
        "Acknowledges that the respiration and ATP measurements are functional readouts that support, but do "
        "not directly measure, the direction of the OXPHOS transcript signature.",
        # the same content re-tagged and reworded as a conclusion
        "Uses the absence of a neutralisation experiment to conclude that the route by which Api5 raises "
        "FGF2 transcription is not settled.",
        "Concludes that the evidence does not settle how Api5 raises FGF2 transcription.",
        "Recognizes and uses the lack of a baseline comparison to conclude that a direct action of mutant "
        "HTT on Chst2 transcription is unproven.",
        "Distinguishes what the data establish (impaired stress induction) from what they leave untested "
        "(direct versus indirect action on Chst2).",
        "Qualifies the mechanism: direct action of mutant HTT on Chst2 transcription versus an intermediate "
        "is an open question.",
        "Limits the claim to impaired induction, since the data are silent on baseline Chst2.",
        "Explains that the evidence is insufficient to tell whether mutant HTT acts directly on Chst2.",
        "States that it is unknown whether mutant HTT acts directly on Chst2 transcription.",
        "States that the autocrine versus paracrine route of FGF2 is uncertain.",
    ],
)
def test_a_limits_statement_is_caught_by_its_wording_whatever_its_capability(text) -> None:
    (problem,) = build.limits_problems(with_criteria({}, limits(text, capability="mechanism")))
    assert problem.startswith("criterion u1 (3 points, capability mechanism) grades a statement of what")
    phrase = build.limit_phrase(text)
    assert phrase is not None and phrase in " ".join(text.split())
    assert problem.endswith(
        f'; its text states a limit of the evidence ("{phrase}") whatever its capability says, so a new tag '
        "clears nothing"
    )


def test_the_limits_feedback_quotes_the_words_that_state_the_limit() -> None:
    """A wording-only flag could not be diagnosed: the feedback named no phrase."""
    assert build.limit_phrase(N6) == "evidence does not settle"
    assert build.limit_phrase("States that the data  are\nsilent on baseline Chst2.") == "data are silent"
    dp = (  # an F7 DP conclusion of this shape is still read as a limit: the quote says which words did it
        "Uses the incompleteness of the inhibitors to argue that inhibitor experiments cannot distinguish H1 "
        "from H2, and so chooses a genetic loss of gamma-c."
    )
    (problem,) = build.limits_problems(with_criteria({}, limits(dp, capability="design")))
    assert 'states a limit of the evidence ("experiments cannot distinguish") whatever' in problem


@pytest.mark.parametrize(
    "text",
    [
        # null results and comparisons: sound criteria the first draft's wording key flagged
        "States that the Akt inhibitor did not show the pERK loss seen with the FGFR1 inhibitor.",
        "States that catalytic inhibition does not show increased nuclear p65, unlike PRMT7 loss.",
        "Notes that MS023 treatment did not establish the H3K4me1 increase, so type I PRMT inhibition is "
        "excluded.",
        "States that the EV arm does show CD22 internalisation while the whole-cell arm does not.",
        "States that ligand-high astrocytes do not resolve into puncta, so the outcome is unchanged.",
        "States that antibody blockade cannot establish cis-ligand masking in gamma-c deficient cells.",
        "Mentions that the rescue did not allow nuclear entry of p65.",
        "Uses that confound to conclude that the in vivo genotype comparison (survival, pathology, footpad "
        "activation state) cannot distinguish a neutrophil-intrinsic requirement from an extrinsic milieu "
        "effect",
        "Uses the presence of the same ligand on cells and EVs to conclude that ligand presence does not "
        "distinguish the two interventions",
        "Rules out the alternative that the catalytic inhibitor simply failed to reach PRMT7.",
        # limits statements the wording key misses when they are also re-tagged: left to S5
        "Uses the conditioned-medium data to conclude that whether secreted FGF2 acts on the producing cell "
        "or its neighbours cannot be determined.",
        "Identifies as unresolved whether mutant HTT acts directly on Chst2 transcription or through an "
        "intermediate.",
        "Notes the limitation that FGF2 was never neutralised.",
        # an evidence noun in the observation clause of a sound inference: what was observed is no limit
        "Uses the observation that the catalytically dead mutant does not show weaker repression to conclude "
        "that the restraint on p65 is methyltransferase-independent.",
        "Uses the result that Akt inhibition does not show reduced pERK1/2 to conclude that ERK signalling "
        "remains active in Akt-inhibited spheroids.",
        "Uses the finding that IL-15 alone is insufficient to induce IL-6 to conclude that the gamma-c "
        "cytokine amplifies an IL-1-driven signal.",
        "Uses the data showing that IL-1alpha alone is insufficient for full IL-6 output to conclude that "
        "co-stimulation is synergistic.",
        "Uses the patch-clamp data showing that the mutation leaves the channel open to conclude that "
        "inactivation, not activation, is lost.",
        "Uses the ATAC-seq data showing that the Chst2 locus is silent in Q89 cells to conclude that "
        "induction fails at the level of chromatin.",
        "Uses the bulk measurements, which cannot separate CD4+ from CD8+ cells, to justify sorting the "
        "populations before the readout.",
        "Uses the observation that receptor levels do not determine uptake to conclude that CD22 acts on "
        "signalling downstream of the receptor.",
        # a null result with an evidence noun as its subject, and "is not <participle>" that states biology
        "Concludes from the reporter result that PRMT7 does not establish repression through its catalytic "
        "activity, because the dead mutant represses equally.",
        "States that the knockdown results do not show the pERK loss seen with the FGFR1 inhibitor.",
        "Uses the persistent neutrophil counts to conclude that inflammation is not resolved in the "
        "knockout, so PRMT7 loss delays resolution.",
        "Uses the unchanged viral rebound to conclude that the latent reservoir is not established later in "
        "treated animals but is unchanged in size.",
        "Uses the equal repression by the inactive mutant to conclude that the restraint on p65 is not "
        "determined by PRMT7's catalytic activity.",
    ],
)
def test_the_wording_key_leaves_sound_criteria_alone(text) -> None:
    assert build.limits_problems(with_criteria({}, limits(text, capability="mechanism"))) == []


@pytest.mark.parametrize(
    "text",
    [
        # the narrowed verbs still state a limit before an open complement, and at the end of a clause
        "Notes that the data do not establish that FGF2 acts in an autocrine manner.",
        "States that the experiments cannot tell us whether the receptor chain is required.",
        "Places the three arms in one tie set, stating that the evidence does not allow ordering their "
        "magnitudes.",
        "Acknowledges that the data do not allow us to say how Api5 raises FGF2.",
        "States that the route of DNA escape is not determined.",
        "Notes that whether the reservoir shrinks is not established, so the claim stays tentative.",
        "States that it is not resolved whether mutant HTT acts directly.",
        # a limit in the conclusion of a criterion whose evidence clause is skipped
        "Uses the observation that FGF2 was never neutralised to conclude that the evidence does not settle "
        "the route.",
    ],
)
def test_the_narrowed_wording_key_still_reads_a_limit(text) -> None:
    assert build.limit_phrase(text) is not None
    assert len(build.limits_problems(with_criteria({}, limits(text, capability="mechanism")))) == 1


def test_the_retag_advice_is_given_only_when_the_text_names_no_limit() -> None:
    """Pilot 728506-f7-01 (m1c) c7a: a dose-escalation design inference tagged `uncertainty`."""
    mistagged = (
        "Uses escalation of the inhibitor dose until the response plateaus to separate incomplete inhibition "
        "from inhibitor-independent output."
    )
    (problem,) = build.limits_problems(with_criteria({}, limits(mistagged)))
    assert problem.endswith(
        "if its text names no limit of the evidence it is mis-tagged: give it the capability that names what "
        "it grades (direction, comparison, control-logic, mechanism or design)"
    )
    (named,) = build.limits_problems(with_criteria({}, limits(N6)))
    assert "mis-tagged" not in named


def test_no_core_criterion_is_a_limits_criterion() -> None:
    core = limits(N6, points=4) | {"core": True}
    (problem,) = build.limits_problems(with_criteria({}, core))
    assert problem.startswith("criterion u1 is a core criterion that grades a statement of what the evidence")
    assert build.rubric_problems(with_criteria({}, core), 250) == []  # nothing to zero: no points line


def test_no_question_sentence_licenses_a_scoring_limits_criterion() -> None:
    """No hatch: the first draft let a Question that says "does not settle" keep the points."""
    question = fixture_recipe().question + " State what the Background does not settle."
    assert len(build.limits_problems(with_criteria({}, limits(N6), question=question))) == 1


F3_TIE = {
    "family": "F3",
    "direction": "forward",
    "core": {"type": "ranking", "arms": ["pd173074", "akti", "uo126"], "critical_top": True},
    "gold_answer": {"ranking": [["pd173074", "uo126"], ["akti"]]},
}
C6 = (  # pilot 706358-f3-fwd-01 c6: the DP's own criterion for a tie the core scores
    "Ties PD173074 and UO126 rather than ranking PD173074 strictly above UO126 because it blocks both Akt "
    "and ERK or acts earlier, stating that the Background does not separate them."
)


def test_an_f3_criterion_that_names_a_gold_tie_set_grades_the_answer() -> None:
    assert build.limits_problems(with_criteria({}, limits(C6), **F3_TIE)) == []
    one_arm = "Places UO126 first, stating that the evidence does not settle how it compares with the rest."
    assert len(build.limits_problems(with_criteria({}, limits(one_arm), **F3_TIE))) == 1
    across_sets = "Ties PD173074 and Akti, stating that the evidence does not separate them."
    assert len(build.limits_problems(with_criteria({}, limits(across_sets), **F3_TIE))) == 1
    assert len(build.limits_problems(with_criteria({}, limits(C6)))) == 1  # the F4 fixture has no tie set
    untied = F3_TIE | {"gold_answer": {"ranking": [["pd173074"], ["uo126"], ["akti"]]}}
    assert len(build.limits_problems(with_criteria({}, limits(C6), **untied))) == 1


# ------------------------------------------------------------------- points pay for inference (C1)


@pytest.mark.parametrize(
    ("text", "inference"),
    [
        # pilot texts: 706358-f5-01 n7, 710967-f5-02 e0, 728506-f2-fwd-01 c5, 722535-f5-01 c8
        (
            "States that FGFR1 phosphorylation precedes and leads to phosphorylation of the adaptor "
            "FRS2alpha.",
            False,
        ),
        (
            "Identifies the sulfotransferase CHST2 as the enzyme whose reduced expression accounts for the "
            "loss of the KN343 glycan on HD astrocytes.",
            False,
        ),
        (
            "States that in gamma-c-sufficient NOD scid +/+ neutrophils, IL-15 plus IL-1alpha gives "
            "increased IL-6 relative to IL-1alpha alone.",
            False,
        ),
        (
            "Gives the ordered chain IRE injury, then self-DNA escape, then cGAS, then STING, then ISGs.",
            False,
        ),
        (
            "Assigns the later-stage-only Cd22 increase accompanied by reduced CD68 (outcome_C) to "
            "r6_2_disease.",
            False,
        ),
        (
            "Uses the equal repression by the inactive mutant to conclude that catalysis is not required.",
            True,
        ),
        ("Rejects a failed treatment because pre-treatment abolishes PROTAC-mediated degradation.", True),
        ("Assigns outcome_B to mhtt_alone by combining elimination with the likely inference.", True),
        (
            "In its reasoning, ties the FGF2 in the medium to receptor activation, citing the conditioned "
            "media.",
            True,
        ),
        ("Places both arms in the strongest position, since both lower pERK1/2.", True),
    ],
)
def test_the_inference_form(text, inference) -> None:
    assert bool(build.INFERENCE_FORM.search(text)) is inference


def test_a_scoring_statement_is_a_problem_wherever_it_is_grounded() -> None:
    statement = "States that the PROTAC removes PRMT7 protein."
    (problem,) = build.scoring_problems(with_criteria({"d2": {"text": statement}}), fixture_facts())
    assert problem == (
        "criterion d2 (4 points) pays for a statement, not an inference: its text names no evidence used and "
        "no conclusion drawn; its grounding quote lies in premise 10, fact f26 (the premise that opens "
        '"2. `ms54_protac` — MS54, a VHL-recruiting PROTAC built from the PRMT7 binder SGC8158. MS54 '
        'lowers"). Write it as the '
        'inference it grades ("Uses <observation> to conclude <the claim of step 1>" or "Rejects <the '
        'wrong alternative> because <observation>"), or set it to 0 points as a "Recognizes ..." notice '
        "criterion"
    )
    assert "restating" not in problem and "what it states is shown" not in problem
    # the clause says where the grounding lies, whatever the criterion states: it says nothing about the text
    other = "Assigns outcome_B to the kinase-dead arm."
    (moved,) = build.scoring_problems(with_criteria({"d2": {"text": other}}), fixture_facts())
    assert "; its grounding quote lies in premise 10, fact f26 (the premise that opens " in moved
    for grounding in (
        {"source": "k_premise", "text": "A PROTAC recruits an E3 ligase to its target."},
        {"source": "paper", "quote": fixture_facts().fact("f08").quote},  # a withheld fact
        {"source": "instruction", "quote": "a sentence no premise holds"},
        None,
    ):
        recipe = with_criteria({"d2": {"text": statement, "grounding": grounding, "step": None}})
        (unlocated,) = build.scoring_problems(recipe, fixture_facts())
        assert unlocated.startswith(
            "criterion d2 (4 points) pays for a statement, not an inference: its text names no evidence used "
            'and no conclusion drawn. Write it as the inference it grades ("Uses <observation> to conclude '
            "<a step's claim>\""
        ), grounding


def test_a_notice_criterion_and_a_grounded_inference_are_not_problems() -> None:
    facts = fixture_facts()
    assert build.scoring_problems(fixture_recipe(), facts) == []  # d1, d3, d5: 0-point "Recognizes ..."
    premise = fixture_recipe().premises[0].text
    n8 = {  # the pilot 706358-f5-01 n8 shape: an inference grounded on an instruction premise may score
        "text": "In its reasoning, explains that a ligand-independent action is not the best account because "
        "the extra FGF2 is found outside the cell in the medium.",
        "grounding": {"source": "instruction", "quote": " ".join(premise.split()[:12])},
    }
    assert build.scoring_problems(with_criteria({"d2": n8}), facts) == []
    assert build.scoring_problems(with_criteria({"d1": {"text": "States a fact.", "points": 0}}), facts) == []
    core = {"id": "k1", "points": 4, "core": True, "text": "States the mechanism."}
    assert build.scoring_problems(with_criteria({}, core), facts) == []


def test_a_criterion_grounded_in_the_question_is_a_problem_whatever_its_wording() -> None:
    """Pilot 728506-f2-fwd-01 c7: its text holds "Explains" and ", so", and it graded the Question's own
    comparator. The fix offered is 0 points or a new inference, never a new grounding label."""
    c7 = {
        "points": 2,
        "text": "Explains that each option was applied to the same cells, so the choice reflects the "
        "outcome.",
        "grounding": {"source": "instruction", "quote": "Which of the three perturbations was applied"},
    }
    (problem,) = build.scoring_problems(with_criteria({"d7": c7}), fixture_facts())
    assert problem == (
        "criterion d7 (2 points) is grounded in the Question's own wording (\"Which of the three "
        "perturbations "
        'was applied"), so it pays for repeating the task statement: set it to 0 points, or replace it with '
        "a criterion for an inference the Question does not already state, grounded in the fact or "
        "K-premise that licenses that inference (the same text under a new grounding is not a fix)"
    )


def test_each_fix_offered_for_a_question_grounded_criterion_clears_it() -> None:
    """The message used to offer "rewrite its text", which could never clear a lint that reads only the
    grounding quote; it now names the whole fix."""
    facts = fixture_facts()
    quote = "Which of the three perturbations was applied"
    grounded = {"grounding": {"source": "instruction", "quote": quote}}
    flagged = "is grounded in the Question's own wording"
    assert flagged in build.scoring_problems(with_criteria({"d7": grounded}), facts)[0]
    assert build.scoring_problems(with_criteria({"d7": grounded | {"points": 0}}), facts) == []
    inference = "Uses the block of PROTAC-mediated degradation to conclude that the inhibitor reached PRMT7."
    reworded = with_criteria({"d7": grounded | {"text": inference}})  # a new text alone is not the fix
    assert flagged in build.scoring_problems(reworded, facts)[0]
    for licensed in (
        {"source": "paper", "quote": fixture_recipe().criteria[6]["grounding"]["quote"]},
        {"source": "k_premise", "text": "A PROTAC recruits an E3 ligase to its target."},
    ):
        replaced = with_criteria({"d7": {"text": inference, "grounding": licensed}})
        assert build.scoring_problems(replaced, facts) == []


def test_the_f6_state_criterion_may_state_the_answer_field_it_grades() -> None:
    """F6: `state` is graded by a judge criterion (the contract), not by the core, so the criterion that
    names the gold state is no bare statement; any other statement still is."""
    f6 = {
        "family": "F6",
        "direction": "forward",
        "core": {"type": "arm_enum", "arms": ["a", "b"], "values": ["up", "down"], "critical": ["a"]},
        "gold_answer": {"arms": {"a": "up", "b": "down"}, "state": "Exhausted CD8+ T cell"},
    }
    names_state = {"text": "Gives the resulting state as an exhausted CD8+ T cell."}
    assert build.scoring_problems(with_criteria({"d2": names_state}, **f6), fixture_facts()) == []
    other = {"text": "States that the PROTAC removes PRMT7 protein."}
    assert len(build.scoring_problems(with_criteria({"d2": other}, **f6), fixture_facts())) == 1
    assert len(build.scoring_problems(with_criteria({"d2": names_state}), fixture_facts())) == 1  # F4


@pytest.mark.parametrize(
    ("state", "text", "names"),
    [
        ("Th1", "States that the cells become Th1 cells.", True),
        ("Th1", "States that IL-17 marks Th17 cells.", False),  # a substring is not the state
        ("M2", "States that IGFBP-M2a is secreted.", False),
        ("exhausted", "States that the treatment leaves the pool unexhausted.", False),
        ("regulatory T cell", "States that the cells become regulatory T cells.", True),  # a plural names it
        ("regulatory_T_cell", "Gives the state as a regulatory T cell.", True),
    ],
)
def test_the_f6_state_is_named_as_whole_words(state, text, names) -> None:
    f6 = {
        "family": "F6",
        "direction": "forward",
        "core": {"type": "arm_enum", "arms": ["a", "b"], "values": ["up", "down"], "critical": ["a"]},
        "gold_answer": {"arms": {"a": "up", "b": "down"}, "state": state},
    }
    problems = build.scoring_problems(with_criteria({"d2": {"text": text}}, **f6), fixture_facts())
    assert (problems == []) is names


def test_a_limits_criterion_is_reported_once() -> None:
    """D2 zeroes a limits criterion, so C1 does not report the same criterion as a statement."""
    recipe = with_criteria({}, limits(N6))
    assert build.scoring_problems(recipe, fixture_facts()) == []
    assert [cid for cid, _ in build._scoring_hits(recipe, fixture_facts(), set())] == ["u1"]
    tie = with_criteria({}, limits("Places PD173074 and UO126 in one tie set."), **F3_TIE)
    assert build.limits_problems(tie) == []  # not a limits criterion, so the statement test reads it
    assert len(build.scoring_problems(tie, fixture_facts())) == 1


def test_the_rubric_lints_tolerate_criteria_without_text_or_grounding() -> None:
    recipe = fixture_recipe().model_copy(update={"criteria": criteria(3, 3, 2, 2, core=(4,))})
    facts = fixture_facts()
    assert len(build.scoring_problems(recipe, facts)) == 4
    assert build.limits_problems(recipe) == [] and build.refutation_problems(recipe) == []
    odd = [{"id": "x", "points": "3"}, {"points": 2, "core": False, "grounding": "f03", "step": [1]}]
    recipe = fixture_recipe().model_copy(update={"criteria": odd})
    assert len(build.criteria_problems(recipe, facts, 250)) == 2  # the points line, the one scoring criterion


# -------------------------------------------------------------- one points line per feedback (C4)


def test_one_feedback_holds_one_points_line_and_it_comes_first() -> None:
    """A recipe over the cap with a flagged statement and a flagged limits criterion: the first draft gave
    two different point assignments. The summary line of a failed S3 is its first problem."""
    recipe = with_criteria(
        {"d2": {"points": 6}, "d6": {"text": "States that NF-kB target genes rise."}}, limits(N6, points=2)
    )
    problems = build.criteria_problems(recipe, fixture_facts(), 250)
    opening = "criterion d2 carries 6 of the 18 judge points"
    assert [problem.split(" (")[0] for problem in problems] == [opening, "criterion u1", "criterion d6"]
    assert problems[0] == (
        "criterion d2 carries 6 of the 18 judge points (33%), over the 30% cap: with d6, u1 at 0 points only "
        "3 judged criteria carry points (d2 6, d4 4, d7 3), and fewer than 4 can never keep each within the "
        "30% cap: rewrite a criterion flagged as a statement (d6) as the inference it grades, or split a "
        "two-claim "
        '"Uses" criterion (d2, 6 points, is the largest) into its atomic inferences, then give 4 or more '
        "criteria near-equal points (for example 3 each); never add a caveat, a restated premise or a "
        "citation criterion to reach 4"
    )
    assert sum("change the points to" in p or "near-equal points" in p for p in problems) == 1


def test_zeroing_with_nothing_over_the_cap_still_gets_its_points_line() -> None:
    """Pilot 706358-f5-01 v3 in small: with the limits criterion at 0 the rest must be re-spread, and the
    feedback says how in the same round."""
    rubric = [uses("n2", 5), uses("n4", 3, 2), uses("n5", 5, 2), uses("n8", 3, 3), limits(N6) | {"id": "n6"}]
    recipe = fixture_recipe().model_copy(update={"criteria": rubric})
    problems = build.criteria_problems(recipe, fixture_facts(), 250)
    assert problems[0] == (
        "judge points after the criterion fixes below: with n6 at 0 points the judged points are n2 5, n4 3, "
        "n5 5, n8 3 (16), which puts n2, n5 over the 30% cap: change the points to n2 5, n4 4, n5 5, n8 3 "
        "(17 points, largest 29%, criteria on DP steps 100%), or split a criterion into atomic criteria"
    )
    assert len(problems) == 2 and problems[1].startswith("criterion n6 (3 points, capability uncertainty)")


def test_a_failed_s3_summary_carries_the_points_line(tmp_path, ctx) -> None:
    result = build.run(ctx, fresh(tmp_path, **broken(fixture_recipe(), "limits_criterion")))
    assert result.summary == (
        "2 problem(s): judge points after the criterion fixes below: with u1 at 0 points the other points "
        "can stay (d2 4, d4 4, d6 3, d7 3: 14 points, largest 29%)"
    )
    assert result.details["problems"][1].startswith("criterion u1 (3 points, capability uncertainty)")


# ------------------------------------------------------------------ refutation on a DP step (D3)


def test_a_refutation_criterion_grades_a_decision_point() -> None:
    assert build.refutation_problems(fixture_recipe()) == []  # d7 "Rules out ..." sits on DP step 2
    assert build.refutation_problems(with_criteria({"d7": {"step": 4}})) == [
        "criterion d7 requires rejecting an alternative ('Rules out') but grades step 4, which is not a "
        "decision point: attach it to the DP whose wrong_alternative it rejects (DP steps: 1, 2, 3), or set "
        "it to 0 points; if the word describes the biology and not an alternative being rejected, reword it"
    ]
    (no_step,) = build.refutation_problems(with_criteria({"d7": {"step": None}}))
    assert "but grades no step, which is not a decision point" in no_step
    assert build.refutation_problems(with_criteria({"d7": {"step": 4, "points": 0}})) == []
    assert build.refutation_problems(with_criteria({"d6": {"step": 4}})) == []  # "Uses ...": no refutation


@pytest.mark.parametrize(
    ("text", "refutes"),
    [
        ("Rejects a failed treatment because the inhibitor engages its target.", True),
        ("Excludes a technical explanation for the Akt arm by citing that the inhibitor lowers pAkt.", True),
        ("Uses the pre-treatment result, ruling out a failed treatment.", True),
        (
            "Explains that a ligand-independent action is not the best account because FGF2 is in the "
            "medium.",
            True,
        ),
        ("Uses the lowering of pERK1/2 by both inhibitors to place both in the strongest position.", False),
        (
            "Uses the unchanged ERK activity to conclude that Laminin V loss persists, rather than "
            "reverting.",
            False,
        ),
    ],
)
def test_the_refutation_wording(text, refutes) -> None:
    assert bool(build.REFUTATION.search(text)) is refutes


@pytest.mark.parametrize(
    ("text", "refutes"),
    [
        # biology that shares a stem with a refutation verb: a passive or a noun rejects no alternative
        (
            "Uses the observation that allografts are rejected in wild-type recipients to conclude a need.",
            False,
        ),
        (
            "Uses tumor rejection in the combination arm only to conclude that the response is systemic.",
            False,
        ),
        (
            "Uses the observation that p65 is excluded from the nucleus to conclude cytoplasmic retention.",
            False,
        ),
        ("Uses the finding that CD8+ T cells are excluded from the tumor core to conclude a block.", False),
        ("Uses the count after dead cells were excluded by the viability gate to conclude a loss.", False),
        ("Uses the immune-excluded phenotype to conclude that trafficking is impaired.", False),
        # the criterion's own act, in every active form the pilot used
        ("Uses the unchanged Api5 level to exclude feedback from the receptor as the mechanism.", True),
        ("Uses the medium result to reject the alternative that FGF2 acts inside the cell.", True),
        ("Places FGF2 upstream, explicitly rejecting a ligand-independent action.", True),
        ("Cites the pre-treatment result and rejects the idea that the inhibitor failed.", True),
        ("Refutes a failed treatment by citing target engagement.", True),
        ("Excludes `prmt7_cko` and `ms54_protac` because both remove PRMT7 protein.", True),
    ],
)
def test_the_refutation_wording_is_the_criterions_own_act(text, refutes) -> None:
    assert bool(build.REFUTATION.search(text)) is refutes
    problems = build.refutation_problems(with_criteria({"d6": {"text": text, "step": 4}}))
    assert len(problems) == refutes


def test_the_points_line_counts_a_refutation_criterion_the_feedback_offers_to_zero() -> None:
    """The D3 line offers "or set it to 0 points", but its criterion was not in the points line's union: on
    the fixture that fix left three scoring criteria and failed the next lint."""
    recipe = with_criteria({"d7": {"step": 4}})
    first, flagged = build.criteria_problems(recipe, fixture_facts(), 250)
    assert first == (
        "judge points after the criterion fixes below: with d7 at 0 points only 3 judged criteria carry "
        "points (d2 4, d4 4, d6 3), and fewer than 4 can never keep each within the 30% cap: split a "
        'two-claim "Uses" criterion (d2, 4 points, is the largest) into its atomic inferences, then give 4 '
        "or more criteria near-equal points (for example 3 each); never add a caveat, a restated premise or "
        "a citation criterion to reach 4"
    )
    assert flagged.startswith(
        "criterion d7 requires rejecting an alternative ('Rules out') but grades step 4"
    )
    # with a fifth scoring criterion the line gives the points that fit once d7 is at 0
    five = with_criteria({"d7": {"step": 4}}, uses("x9", 2))
    first, _ = build.criteria_problems(five, fixture_facts(), 250)
    assert first == (
        "judge points after the criterion fixes below: with d7 at 0 points the judged points are d2 4, d4 4, "
        "d6 3, x9 2 (13), which puts d2, d4 over the 30% cap: change the points to d2 4, d4 4, d6 4, x9 2 "
        "(14 points, largest 29%, criteria on DP steps 100%), or split a criterion into atomic criteria"
    )
    taken = with_criteria(
        {"d7": {"step": 4, "points": 0}, "d6": {"points": 4}}, uses("x9", 2)
    )  # the second offered fix, with the points the line gave
    assert build.criteria_problems(taken, fixture_facts(), 250) == []
    assert (
        build.criteria_problems(with_criteria({"d7": {"step": 2}}), fixture_facts(), 250) == []
    )  # the first


# ----------------------------------------------------------- the optional rationale request (D1)

TEMPLATE_WITHOUT_THE_FLAG = """\
<!-- {canary} -->

# Background

{background}

# Question

{question}

# Answer format

Reply with exactly one JSON object in this schema; it is saved verbatim to /app/output/answer.json and \
graded, including the rationale (at most {cap} words; text beyond the cap is ignored).

```json
{example}
```
"""


def test_without_the_flag_the_instruction_is_what_it_was() -> None:
    recipe = fixture_recipe()
    expected = TEMPLATE_WITHOUT_THE_FLAG.format(
        canary="a canary",
        background=build.render_background(recipe),
        question=recipe.question.strip(),
        cap=250,
        example=json.dumps(families.example_answer("F4", recipe.core), indent=2, ensure_ascii=False),
    )
    assert build.render_instruction(recipe, "a canary", 250) == expected
    assert build.render_instruction(recipe, "a canary", 250, rationale_ask=False) == expected
    files = build.task_files(recipe, "a canary", 0.6, 250)
    assert files["instruction.md"] == expected and build.RATIONALE_ASK not in files["tests/question.md"]


def test_the_flag_adds_the_rationale_request_after_the_word_cap_sentence() -> None:
    recipe = fixture_recipe()
    off = build.render_instruction(recipe, "a canary", 250)
    on = build.render_instruction(recipe, "a canary", 250, rationale_ask=True)
    cap_sentence = "(at most 250 words; text beyond the cap is ignored)."
    assert on == off.replace(f"{cap_sentence}\n\n", f"{cap_sentence}\n\n{build.RATIONALE_ASK}\n\n")
    assert on.count(build.RATIONALE_ASK) == 1 and on.index(build.RATIONALE_ASK) < on.index("```json")
    files = build.task_files(recipe, "a canary", 0.6, 250, rationale_ask=True)
    assert files["instruction.md"] == on and files["tests/question.md"] == strip_canary(on)


def test_s3_reads_the_flag_from_the_config(tmp_path, ctx) -> None:
    assert ctx.cfg.stages.build.rationale_ask is False  # off until the owner turns it on
    cand = fresh(tmp_path)
    assert build.run(ctx, cand).passed
    assert build.RATIONALE_ASK not in (cand.dir / "instruction.md").read_text(encoding="utf-8")

    stages = ctx.cfg.stages.model_copy(update={"build": Build(rationale_ask=True)})
    ctx.cfg = ctx.cfg.model_copy(update={"stages": stages})
    cand = fresh(tmp_path)
    result = build.run(ctx, cand)
    assert result.passed, result.feedback
    answer_format = sections((cand.dir / "instruction.md").read_text(encoding="utf-8"))["Answer format"]
    assert build.RATIONALE_ASK in answer_format
    assert build.RATIONALE_ASK in (cand.dir / "tests" / "question.md").read_text(encoding="utf-8")
    assert build.recipe_lints(ctx, cand.recipe, cand.facts, cand.seed, cand.paper_dir) == []


def test_the_rationale_request_trips_no_lint() -> None:
    ask = build.RATIONALE_ASK
    for name in ("CUE_WORDS", "FIGURE_REF", "PAPER_REF", "META_STATEMENT", "LIMITS_KEY", "ITEMISER"):
        assert getattr(build, name).search(ask) is None, name
    assert build.withheld_terms_in(ask, fixture_recipe(), fixture_facts()) == {}


# --------------------------------------------------------------------------------- open-book lints


@pytest.mark.parametrize(
    ("family", "direction", "marks"),
    [
        ("F1", "forward", ["result"]),
        ("F2", "forward", ["result"]),
        ("F3", "forward", ["result"]),
        ("F2", "backward", ["perturbation"]),
        ("F4", "backward", ["perturbation"]),
        ("F5", None, ["mechanism"]),
        ("F7", None, ["experiment", "result"]),
    ],
)
def test_marks_for_each_family(family, direction, marks) -> None:
    recipe = fixture_recipe().model_copy(update={"family": family, "direction": direction})
    assert build.marks_for(recipe) == marks


def redacted_as(family: str, redacted: str) -> Recipe:
    recipe = fixture_recipe().model_copy(update={"family": family, "direction": None})
    return recipe.model_copy(update={"open_book": recipe.open_book.model_copy(update={"redacted": redacted})})


def test_f7_withholds_the_experiment_and_its_result() -> None:
    """Review finding 5: pilot 706358-f7-01 kept PD173074 and redacted only the result."""
    good = (
        "Instead, a drastic decrease was observed in [experiment withheld] CD8+ T cells, [result withheld]."
    )
    assert build.open_book_problems(redacted_as("F7", good), {"sgc3027"}) == []
    result_only = (
        "Instead, a drastic decrease was observed in SGC3027-treated CD8+ T cells, [result withheld]."
    )
    assert build.open_book_problems(redacted_as("F7", result_only), {"sgc3027"}) == [
        "open_book.redacted must replace the withheld experiment with '[experiment withheld]'",
        "open_book.redacted still names the withheld perturbation (sgc3027): put it inside the marker",
    ]


def test_f5_withholds_the_mechanism() -> None:
    redacted = "Instead, a drastic decrease was observed in SGC3027-treated CD8+ T cells, [result withheld]."
    problems = build.open_book_problems(redacted_as("F5", redacted), set())
    assert problems[0] == "open_book.redacted must replace the withheld mechanism with '[mechanism withheld]'"
    assert problems[1].startswith(
        "open_book.redacted uses [result withheld], which this task does not withhold"
    )
    mechanism = (
        "Instead, a drastic decrease was observed in SGC3027-treated CD8+ T cells, [mechanism withheld]."
    )
    assert build.open_book_problems(redacted_as("F5", mechanism), set()) == []


def test_each_marker_must_replace_a_non_blank_span() -> None:
    inserted = TARGET_QUOTE.replace("observed in ", "observed in [perturbation withheld] ")
    recipe = fixture_recipe()
    recipe = recipe.model_copy(
        update={"open_book": recipe.open_book.model_copy(update={"redacted": inserted})}
    )
    assert any(
        "is not target_quote with spans replaced" in p for p in build.open_book_problems(recipe, set())
    )


def test_perturbation_tokens_are_what_the_other_options_do_not_share(tmp_path) -> None:
    cand = fixture_candidate(tmp_path)
    seed = fixture_seed()  # target 12 (SGC3027), distractors 10 (deletion) and 18 (MS54)
    assert build.perturbation_tokens(seed, cand.paper_dir) == {"applied", "catalytic", "inhibitor", "sgc3027"}
    f7 = seed.model_copy(update={"distractors": [], "context": [10, 18]})  # no distractors: the context arms
    assert build.perturbation_tokens(f7, cand.paper_dir) == {"applied", "catalytic", "inhibitor", "sgc3027"}
    rescue = f7.model_copy(update={"context": [10, 17, 18]})  # 17 rescues MS54 with SGC3027
    assert "sgc3027" not in build.perturbation_tokens(rescue, cand.paper_dir)


def with_rows(cand: Candidate, **rows: dict[str, str]) -> Path:
    """cand's paper dir with the given triplet fields changed (`t12={"context": ...}`); returns it."""
    extraction = fixture_extraction()
    triplets = [row.model_copy(update=rows.get(f"t{row.index}", {})) for row in extraction.triplets]
    path = cand.paper_dir / "extraction.json"
    path.write_text(extraction.model_copy(update={"triplets": triplets}).model_dump_json(), encoding="utf-8")
    return cand.paper_dir


@pytest.mark.parametrize(
    ("description", "redacted", "name"),
    [
        ("CD22R130A-expressing microglia given EVs", "microglia expressing CD22R130A", "cd22r130a"),
        ("microglia expressing CD22R130A given EVs", "CD22R130A-expressing microglia", "cd22r130a"),
        ("SGC3027-treated control T cells", "SGC3027 treated cells", "sgc3027"),
        ("SGC3027 applied to control T cells", "SGC3027-treated cells", "sgc3027"),
        ("Lentiviral overexpression of CD22", "CD22 over-expression", "overexpression"),
    ],
)
def test_a_perturbation_name_is_caught_however_the_redaction_writes_the_compound(
    tmp_path, description, redacted, name
) -> None:
    """select.tokens keeps a hyphen compound whole, so the lint compares the
    compound, its parts and its unhyphenated form on both sides."""
    cand = fixture_candidate(tmp_path)
    paper_dir = with_rows(cand, t12={"description_of_perturbation": description})
    recipe = fixture_recipe()
    open_book = recipe.open_book.model_copy(update={"redacted": f"[perturbation withheld] {redacted}"})
    distinctive = build.perturbation_tokens(fixture_seed(), paper_dir)
    problems = build.open_book_problems(recipe.model_copy(update={"open_book": open_book}), distinctive)
    leaked = [p for p in problems if p.startswith("open_book.redacted still names the withheld perturbation")]
    assert leaked and re.search(rf"[(, ]{name}[,)]", leaked[0]), (sorted(distinctive), problems)


def test_the_targets_context_is_not_subtracted_from_its_perturbation(tmp_path) -> None:
    """Backward and F7, the target's context often names the perturbation (pilot
    706358-f4-bwd-01: "conditioned media from Api5-OE cells"), so only its start state, species and assay
    are shared."""
    cand = fixture_candidate(tmp_path)
    paper_dir = with_rows(
        cand,
        t12={
            "description_of_perturbation": "Conditioned media collected from Api5-OE cultures",
            "context": "MCF10A cells grown in conditioned media",
        },
    )
    distinctive = build.perturbation_tokens(fixture_seed(), paper_dir)
    assert {"conditioned", "media", "api5-oe", "api5oe"} <= distinctive


def test_an_f7_redaction_may_keep_what_the_question_already_names(tmp_path) -> None:
    cand = fixture_candidate(tmp_path)
    recipe = fixture_recipe().model_copy(update={"family": "F7", "direction": None})
    redacted = (
        "Instead, a drastic decrease was observed in [experiment withheld] CD8+ T cells, [result withheld]."
    )
    recipe = recipe.model_copy(
        update={"open_book": recipe.open_book.model_copy(update={"redacted": redacted})}
    )
    seed = fixture_seed()
    lints = build._lints(recipe, cand.facts, seed, cand.paper_dir, question_md(), 250)
    assert not any("names the withheld" in p for p in lints)
    named = redacted.replace("[experiment withheld] CD8+", "SGC3027-treated [experiment withheld] CD8+")
    shown = recipe.model_copy(update={"open_book": recipe.open_book.model_copy(update={"redacted": named})})
    assert any(
        "names the withheld perturbation (" in p and "sgc3027" in p
        for p in build._lints(shown, cand.facts, seed, cand.paper_dir, "No name here.", 250)
    )
    # question.md names SGC3027 (an option), so the F7 exemption clears it
    assert not any(
        "names the withheld" in p
        for p in build._lints(shown, cand.facts, seed, cand.paper_dir, question_md(), 250)
    )


F5_OBSERVED = "Cells grown in Api5 OE conditioned media showed increased phosphorylation of FGFR1"
F5_CLAUSE = (
    "indicating that Api5 OE increases the levels of FGF2, leading to its elevated secretion and activation "
    "of FGFR1/FRS2α signalling."
)
F5_QUOTE = f"{F5_OBSERVED}, {F5_CLAUSE}"
F5_MECHANISM = "Api5 overexpression raises FGF2 secretion and activates FGFR1/FRS2α signalling."


@pytest.mark.parametrize(
    ("redacted", "leaks"),
    [
        (f"{F5_OBSERVED}, [mechanism withheld].", False),
        (f"Cells grown in Api5 OE conditioned media showed [mechanism withheld], {F5_CLAUSE}", True),
    ],
)
def test_an_f5_redaction_may_not_keep_the_mechanism_clause(tmp_path, redacted, leaks) -> None:
    """Pilot 706358-f5-01 v5: hiding the observation and keeping the "indicating that
    ..." clause leaves the mechanism in the evidence; it is caught by the mechanism's content tokens that
    question.md does not show."""
    cand = fixture_candidate(tmp_path)
    paper_dir = with_rows(cand, t12={"mechanism": F5_MECHANISM})
    recipe = fixture_recipe().model_copy(update={"family": "F5", "direction": None})
    recipe = recipe.model_copy(
        update={
            "open_book": recipe.open_book.model_copy(update={"target_quote": F5_QUOTE, "redacted": redacted})
        }
    )
    question = (
        "Api5 overexpression raised phosphorylation of FGFR1 in MCF10A cells grown in conditioned media."
    )
    lints = build._lints(recipe, cand.facts, fixture_seed(), paper_dir, question, 250)
    stated = [p for p in lints if "still states the withheld mechanism" in p]
    assert bool(stated) is leaks, lints
    if leaks:
        assert "secretion" in stated[0] and "signalling" in stated[0]


def test_a_k_premise_may_not_give_the_direction_its_dp_concludes() -> None:
    """Yield plan C4(i): pilot 710967-f2-fwd-02's K2 ("transcript levels usually change
    little") carried its DP's gold "unchanged"; the step's direction for a marker is its gold value."""
    recipe = f1_recipe(["LamininV_loss", "Api5"], ["LamininV_loss is down", "By K9, Api5 mRNA follows."])
    steps = [*recipe.steps]
    steps[1] = steps[1].model_copy(update={"licensed_by": ["f03", "K9"]})
    recipe = recipe.model_copy(update={"steps": steps})

    def with_k(text: str) -> Recipe:
        return recipe.model_copy(update={"k_premises": [*recipe.k_premises, KPremise(id="K9", text=text)]})

    flat = with_k("Api5 transcript levels usually change little after modest shifts in upstream signalling.")
    assert any(
        p.startswith("K-premise K9 gives a direction for api5, which DP step 2 concludes about")
        for p in build.derivation_problems(flat)
    )
    neutral = with_k("Api5 is an anti-apoptotic protein whose transcript is stable in epithelial cells.")
    assert build.derivation_problems(neutral) == []
    other_direction = with_k("Api5 protein usually rises when cells are stressed.")  # gold: unchanged
    assert build.derivation_problems(other_direction) == []


# ------------------------------------------------------------ the abstract-copy lint (leak rule A6)


PUBLIC = (fixture_paper().title, fixture_paper().abstract)  # what `_lints` hands `lint` as `public`
ABSTRACT_SENTENCE = "MS54-treated CTLs exhibited NF-κB pathway activation similar to Prmt7-deficient CTLs."
COPIED_SENTENCE = "ms54 treated ctls exhibited nf kb pathway activation similar to prmt7 deficient ctls"


def copies(text: str = "", *, question: str | None = None) -> list[str]:
    """The abstract-copy problems of the fixture recipe with one more premise, or with another Question."""
    recipe = fixture_recipe()
    changes: dict[str, Any] = {"premises": premises_plus(recipe, text, ("f24",))} if text else {}
    if question is not None:
        changes["question"] = question
    recipe = recipe.model_copy(update=changes)
    rendered = strip_canary(build.render_instruction(recipe, "canary", 250))
    return build.abstract_copy_problems(recipe, rendered, PUBLIC)


def test_the_fixture_copies_no_run_of_eight_words_from_its_title_or_abstract() -> None:
    assert ABSTRACT_SENTENCE in PUBLIC[1]
    assert build.abstract_copy_problems(fixture_recipe(), question_md(), PUBLIC) == []
    assert all(build.shared_runs(question_md(), source, build.COPIED_WORDS) == [] for source in PUBLIC)


def test_a_premise_that_copies_the_abstract_is_a_problem_naming_the_premise_and_the_run() -> None:
    assert copies(ABSTRACT_SENTENCE) == [
        f'premise 13 copies the paper\'s abstract ("{COPIED_SENTENCE}"): state the observation from the '
        "fact it cites, in your own words"
    ]


@pytest.mark.parametrize(
    ("text", "copied"),
    [
        ("MS54-treated CTLs exhibited NF-kB pathway activation similar to the knockout.", True),  # 8 words
        # 7 words: "NF-kB" is one word, though it folds to two pieces and the run to eight
        ("Here, CTLs exhibited NF-kB pathway activation similar to the knockout.", False),
        ("Here, the cells exhibited NF-kB pathway activation similar to the knockout.", False),  # 6 words
        (
            "MS54-treated CTLs showed the NF-kB activation seen in Prmt7-deficient CTLs.",
            False,
        ),  # a paraphrase
    ],
)
def test_a_run_of_eight_words_is_a_copy_and_seven_are_not(text, copied) -> None:
    assert bool(copies(text)) is copied
    assert build.COPIED_WORDS == 8


@pytest.mark.parametrize(
    "text",
    [
        ABSTRACT_SENTENCE.upper(),
        "MS54 treated CTLs exhibited NF-kB pathway activation similar to Prmt7 deficient CTLs",  # κ, hyphens
        "**MS54-treated CTLs** exhibited: NF-κB pathway activation, similar to *Prmt7-deficient* CTLs!",
        "MS54-treated CTLs exhibited\nNF-κB pathway activation (similar to Prmt7-deficient CTLs).",
        f"- In the first culture, {ABSTRACT_SENTENCE[:-1].lower()}, as measured at 72 h.",
    ],
)
def test_case_punctuation_markdown_and_greek_letters_hide_no_copy(text) -> None:
    (problem,) = copies(text)
    assert COPIED_SENTENCE in problem


def test_a_copied_title_and_a_copying_question_are_problems_too() -> None:
    (title,) = copies("PRMT7 restricts CD8+ T cells expansion via the NF-kB pathway in mice.")
    assert title.startswith(
        'premise 13 copies the paper\'s title ("prmt7 restricts cd8 t cells expansion via the nf kb pathway")'
    )
    question = f"Given that {ABSTRACT_SENTENCE[:-1]}, {fixture_recipe().question}"
    (asked,) = copies(question=question)
    assert asked == (
        f'the Question copies the paper\'s abstract ("{COPIED_SENTENCE}"): word it from the fact sheet, '
        "never from the title or abstract"
    )


def test_each_copied_run_is_one_problem_and_the_run_is_the_longest_one() -> None:
    second = "Mechanistically, PRMT7 associated with RelA and restricted its nuclear translocation."
    problems = copies(f"{ABSTRACT_SENTENCE} In other words: {second}")
    assert len(problems) == 2
    assert COPIED_SENTENCE in problems[0]  # one run of 13 words, not six overlapping runs of 8
    assert (
        "mechanistically prmt7 associated with rela and restricted its nuclear translocation" in problems[1]
    )
    assert build.shared_runs(ABSTRACT_SENTENCE, PUBLIC[1], 8) == [COPIED_SENTENCE]
    assert build.shared_runs(ABSTRACT_SENTENCE, PUBLIC[1], 14) == []


def test_the_pieces_of_one_compound_name_are_one_word() -> None:
    """A run was counted in folded pieces, so "CD22 ligand, α2,6-sialylated-6-sulfo-LacNAc," (three words,
    nine pieces) was an 8-word copy with advice to use "your own words" for a name (pilot paper 710967)."""
    abstract = (
        "KN343 recognises the CD22 ligand, α2,6-sialylated-6-sulfo-LacNAc, which is primarily expressed by "
        "astrocytes in the mouse brain."
    )
    named = (
        "KN343 staining showed that astrocytes of R6/2 mice carried more of the CD22 ligand, "
        "α2,6-sialylated-6-sulfo-LacNAc, than wild-type astrocytes."
    )
    respelled = named.replace("α2,6-sialylated-6-sulfo-LacNAc", "α2-6-sialylated 6-sulfo LacNAc")
    for text in (named, respelled):
        recipe = fixture_recipe()
        recipe = recipe.model_copy(update={"premises": premises_plus(recipe, text, ("f24",))})
        rendered = strip_canary(build.render_instruction(recipe, "canary", 250))
        assert build.abstract_copy_problems(recipe, rendered, ("", abstract)) == [], text
        assert build.shared_runs(text, abstract, 8) == []
    assert build.shared_runs("the CD22 ligand, α2,6-sialylated-6-sulfo-LacNAc,", abstract, 3) == [
        "the cd22 ligand a2 6 sialylated 6 sulfo lacnac"
    ]
    # a copied sentence is still a copy however the name inside it is spelled: matching is on the pieces
    copied = (
        "The α2-6-sialylated 6-sulfo LacNAc, which is primarily expressed by astrocytes in the mouse brain."
    )
    assert build.shared_runs(copied, abstract, 8) == [
        "a2 6 sialylated 6 sulfo lacnac which is primarily expressed by astrocytes in the mouse brain"
    ]


def test_a_run_that_crosses_premises_names_each_premise_that_holds_a_piece() -> None:
    """Two consecutive abstract sentences copied as two premises are one run no single premise holds: the
    problem said "the instruction copies ... state the observation from the fact it cites"."""
    before = "To enable therapeutic translation, we developed a PRMT7-targeting PROTAC degrader (MS54)."
    assert f"{before} {ABSTRACT_SENTENCE}" in PUBLIC[1]

    def two(first: str, second: str) -> list[str]:
        recipe = fixture_recipe()
        recipe = recipe.model_copy(update={"premises": premises_plus(recipe, first, ("f28",))})
        recipe = recipe.model_copy(update={"premises": premises_plus(recipe, second, ("f24",))})
        rendered = strip_canary(build.render_instruction(recipe, "canary", 250))
        return build.abstract_copy_problems(recipe, rendered, PUBLIC)

    (problem,) = two(before, ABSTRACT_SENTENCE)
    assert problem == (
        "premises 13 and 14 together copy the paper's abstract (\"to enable therapeutic translation we "
        f'developed a prmt7 targeting protac degrader ms54 {COPIED_SENTENCE}"): state each observation from '
        "the fact its premise cites, in your own words"
    )
    # one sentence split over two premises, fewer than eight words in each
    (split,) = two("MS54-treated CTLs exhibited NF-κB pathway", "activation similar to Prmt7-deficient CTLs.")
    assert split.startswith(f'premises 13 and 14 together copy the paper\'s abstract ("{COPIED_SENTENCE}")')
    assert build._named(["premise 2", "premise 3", "premise 4"]) == "premises 2, 3 and 4"


def test_a_run_broken_by_one_changed_word_is_left_to_the_reviewers() -> None:
    """The lint's known limit: a sentence copied with one word swapped in its middle passes (here six
    copied words on each side)."""
    assert (
        copies("MS54-treated CTLs exhibited NF-kB signalling activation similar to Prmt7-deficient CTLs.")
        == []
    )


def test_the_lint_checks_nothing_without_the_title_and_abstract() -> None:
    recipe = fixture_recipe()
    recipe = recipe.model_copy(update={"premises": premises_plus(recipe, ABSTRACT_SENTENCE, ("f24",))})
    rendered = strip_canary(build.render_instruction(recipe, "canary", 250))
    without = build.lint(recipe, fixture_facts(), rendered, 250)
    assert not any("copies the paper" in problem for problem in without)
    with_public = build.lint(recipe, fixture_facts(), rendered, 250, public=PUBLIC)
    assert [problem for problem in with_public if problem not in without] == [
        f'premise 13 copies the paper\'s abstract ("{COPIED_SENTENCE}"): state the observation from the '
        "fact it cites, in your own words"
    ]


def test_the_copy_problem_comes_after_the_rubric_group() -> None:
    """The summary line of a failed S3 is its first problem, and that stays the points line."""
    recipe = fixture_recipe()
    changes = broken(recipe, "criterion_over_share") | broken(recipe, "abstract_copy")
    recipe = recipe.model_copy(update=changes)
    rendered = strip_canary(build.render_instruction(recipe, "canary", 250))
    problems = build.lint(recipe, fixture_facts(), rendered, 250, public=PUBLIC)
    assert problems[0].startswith("criterion d2 carries 6 of the 16 judge points (38%), over the 30% cap")
    assert any(problem.startswith("premise 13 copies the paper's abstract") for problem in problems[1:])


# --------------------------------------------------------------------------------------------- leak


STATED = "Mechanistically, PRMT7 associated with RelA and restricted its nuclear translocation."
GOLD = "PRMT7 binds RelA in the cytoplasm and holds it there without needing its methyltransferase activity."
CORE = {
    "c1": "States that PRMT7 physically associates with RelA (p65).",
    "c2": "States that PRMT7 restrains p65 in the cytoplasm, limiting its nuclear translocation.",
    "c3": "States that the restraint does not depend on PRMT7 methyltransferase activity.",
}
MISSING = "that the restraint is independent of PRMT7 methyltransferase activity"
NO_RELATION = "every relation the requirement names"


def graded(verdict: str, stated: tuple[str, ...] = (), missing: str = "", general: bool = False) -> str:
    """One graded checker vote, as prompts/entailment_graded.md asks for it."""
    vote = {"stated": list(stated), "missing": missing, "verdict": verdict}
    return json.dumps(vote | {"missing_is_general_knowledge": general})


IS_PUBLIC = graded("entailed", (STATED,))
PARTLY = graded("partial", (STATED,), MISSING)
CLEAR = graded("not_entailed", (), NO_RELATION)


class Checker:
    """A scripted checker. The target claim gets `target`; a graded claim gets the reply whose phrase its
    text holds: one reply for every vote, or a list with one per vote (the last repeats). A reply may be
    an exception to raise or a refusal (`reply(..., refusal=True)`). `calls` lists (role, claim) per vote,
    the role "" for the target."""

    def __init__(self, graded_replies: dict[str, Any] | None = None, *, target: str = "not_entailed") -> None:
        self.replies = graded_replies or {}
        self.target = target
        self.calls: list[tuple[str, str]] = []

    def __call__(self, role, spec, user, system, schema):
        assert role == "checker"
        if "\nREQUIREMENT (" not in user:
            claim = user.split("\nRESULT\n", 1)[1].rsplit("\n\nDoes the title", 1)[0]
            self.calls.append(("", claim))
            return json.dumps({"verdict": self.target, "evidence": STATED})
        claim_role, rest = user.split("\nREQUIREMENT (", 1)[1].split(")\n", 1)
        claim = rest.rsplit("\n\nWould an answer", 1)[0]
        cast = sum(seen == claim for _, seen in self.calls)
        self.calls.append((claim_role, claim))
        answer = next(answer for phrase, answer in self.replies.items() if phrase in claim)
        if isinstance(answer, list):
            answer = answer[min(cast, len(answer) - 1)]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def voted(self, since: int = 0) -> list[str]:
        """The distinct claims voted from call `since` on, in order."""
        return list(dict.fromkeys(claim for _, claim in self.calls[since:]))


def mechanism_candidate(
    tmp_path: Path,
    *,
    family: str = "F5",
    core: dict[str, str] = CORE,
    gold: str = GOLD,
    version: int = 1,
) -> Candidate:
    """The fixture candidate as an F5 or F7 one: a judged core, the `core` criteria and one non-core."""
    cand = fixture_candidate(tmp_path, version=version)
    base = {"section": "mechanism", "points": 4, "capability": "mechanism", "step": 1}
    base["grounding"] = {"source": "k_premise", "text": "..."}
    criteria = [base | {"id": cid, "text": text, "core": True} for cid, text in core.items()]
    criteria.append(base | {"id": "d1", "text": "Uses the pull-down to conclude the binding.", "core": False})
    answer = {"mechanism_primary": gold, "key_entities": ["PRMT7", "RelA"]}
    recipe = cand.recipe.model_copy(
        update={
            "family": family,
            "direction": None,
            "version": version,
            "core": {"type": "judged"},
            "gold_answer": answer if family == "F5" else {"experiment": "Compare the two mutants."},
            "criteria": criteria,
        }
    )
    return cand.model_copy(update={"recipe": recipe})


def leak(tmp_path, monkeypatch, checker: Checker, **candidate: Any):
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = mechanism_candidate(tmp_path, **candidate)
    return ctx, cand, build.leak_gate(ctx, cand)


def states(result: GateResult) -> dict[str, str]:
    return {row["id"]: row["state"] for row in result.details["claims"]}


def votes_file(cand: Candidate, kind: str) -> Path:
    return build.leak_votes_path(cand.dir.parent, kind)


def fake_entailment(entailed: bool, seen: dict[str, Any]):
    def entailment(ctx, claim, title, abstract, *, tag):
        seen.update(claim=claim, title=title, abstract=abstract, tag=tag)
        checker = ctx.cfg.models.roles.checker[0]
        ctx.call("checker", "vote", spec=checker, tag=tag)  # bills the gate's tag like a real vote
        verdict = "entailed" if entailed else "not_entailed"
        votes = [{"model": checker.model, "verdict": verdict, "evidence": "..."}] * 3
        return Entailment(entailed=entailed, votes=votes)

    return entailment


@pytest.mark.parametrize("entailed", [False, True])
def test_leak_gate_is_fatal_on_an_entailed_target(tmp_path, monkeypatch, entailed) -> None:
    """The F4 fixture has one claim, voted as S0 votes: `select.entailment` is called without kind or role,
    so this fake with the old signature still serves it."""
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: "{}")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(select, "entailment", fake_entailment(entailed, seen))
    cand = fixture_candidate(tmp_path)

    result = build.leak_gate(ctx, cand)

    assert result.gate == "leak"
    assert result.passed is not entailed and result.fatal is entailed
    assert result.feedback is None
    assert seen["tag"] == f"{TASK_ID}/v1/leak"
    assert seen["title"].startswith("PRMT7 restricts CD8+ T cells expansion")
    assert seen["abstract"].startswith("Abstract")
    assert result.cost_usd == pytest.approx(ctx.ledger.spent(tag=seen["tag"])) and result.cost_usd > 0
    assert result.details["claim"] == seen["claim"] == build.leak_claim(cand)
    assert result.details["votes"][0]["verdict"] == ("entailed" if entailed else "not_entailed")
    hits = 3 if entailed else 0
    assert result.summary == f"{hits}/3 checker votes find the target in the title or abstract"
    assert result.details["decision"] == ("fatal" if entailed else "pass")
    assert [row["id"] for row in result.details["claims"]] == ["target"]
    assert result.details["public"] == (["target"] if entailed else []) and result.details["partial"] == []
    saved = select.read_leak_votes(votes_file(cand, "result"), select.vote_binding(ctx, "result"))
    assert list(saved) == [seen["claim"]] and saved[seen["claim"]].entailed is entailed
    assert votes_file(cand, "result") == ctx.run_dir / "candidates" / TASK_ID / "leak_votes.json"
    assert not votes_file(cand, "graded").exists()  # no graded claim outside F5 and F7


def test_leak_claim_pairs_a_backward_outcome_with_its_perturbation(tmp_path) -> None:
    cand = fixture_candidate(tmp_path)
    statement = cand.facts.fact("f08").statement
    claim = build.leak_claim(cand)
    assert claim.startswith(statement)
    assert "\nThis result was produced by: PRMT7 catalytic inhibitor SGC3027 (10 " in claim
    assert claim.endswith("applied to control Prmt7FL/FL T cells.")
    forward = cand.model_copy(update={"recipe": cand.recipe.model_copy(update={"direction": "forward"})})
    assert build.leak_claim(forward) == statement


# ------------------------------------------------------------------ the graded claims (leak rule A1)


def test_the_leak_claims_are_the_target_then_what_a_mechanism_task_grades(tmp_path) -> None:
    f5 = build.leak_claims(mechanism_candidate(tmp_path))
    assert [claim.id for claim in f5] == ["target", "gold", "core:c1", "core:c2", "core:c3"]
    assert [claim.kind for claim in f5] == ["result", "graded", "graded", "graded", "graded"]
    assert [claim.role for claim in f5] == ["", build.GOLD_ROLE, *[build.CORE_ROLE] * 3]
    assert f5[0].text == fixture_facts().fact("f08").statement  # no direction: the target facts alone
    assert [claim.text for claim in f5[1:]] == [GOLD, *CORE.values()]  # never the non-core criterion
    f7 = build.leak_claims(mechanism_candidate(tmp_path, family="F7"))
    assert [claim.id for claim in f7] == ["target", "core:c1", "core:c2", "core:c3"]  # no gold sentence
    assert [claim.id for claim in build.leak_claims(fixture_candidate(tmp_path))] == ["target"]


def test_a_malformed_gold_or_criterion_is_left_out_of_the_claims_not_raised(tmp_path) -> None:
    cand = mechanism_candidate(tmp_path, gold="   ")
    criteria = [dict(criterion) for criterion in cand.recipe.criteria]
    criteria[0]["text"] = None
    criteria[1]["core"] = "yes"
    recipe = cand.recipe.model_copy(update={"criteria": criteria})
    claims = build.leak_claims(cand.model_copy(update={"recipe": recipe}))
    assert [claim.id for claim in claims] == ["target", "core:c3"]


def verdict_of(*verdicts: str) -> Entailment:
    votes = [{"model": "m", "verdict": verdict} for verdict in verdicts]
    usable = [verdict for verdict in verdicts if verdict != "unusable"]
    return Entailment(entailed=usable.count("entailed") * 2 > len(usable), votes=votes)


@pytest.mark.parametrize(
    ("verdicts", "state"),
    [
        (("entailed", "entailed", "partial"), "public"),
        (("entailed", "entailed", "not_entailed"), "public"),
        (("entailed", "unusable", "unusable"), "public"),
        (("entailed", "partial", "not_entailed"), "partial"),
        (("partial", "partial", "not_entailed"), "partial"),
        (("partial", "partial", "unusable"), "partial"),
        (("entailed", "not_entailed", "not_entailed"), "clear"),
        (("partial", "not_entailed", "not_entailed"), "clear"),
        (("entailed", "not_entailed", "unusable"), "clear"),  # one of two usable votes is no majority
        (("not_entailed", "not_entailed", "not_entailed"), "clear"),
    ],
)
def test_a_claim_is_public_partly_stated_or_clear_by_the_majority_of_its_usable_votes(
    verdicts, state
) -> None:
    assert build.claim_state(verdict_of(*verdicts)) == state


@pytest.mark.parametrize(
    ("claim_states", "decision"),
    [
        ({"target": "public"}, "fatal"),
        ({"target": "clear"}, "pass"),
        ({"target": "clear", "gold": "partial", "core:c1": "public", "core:c2": "partial"}, "feedback"),
        ({"target": "clear", "gold": "public", "core:c1": "public", "core:c2": "public"}, "feedback"),
        ({"target": "clear", "core:k1": "public"}, "feedback"),  # F7: no gold sentence
        ({"target": "clear", "gold": "public", "core:c1": "partial", "core:c2": "clear"}, "pass"),
        ({"target": "clear", "gold": "partial", "core:c1": "partial"}, "pass"),
    ],
)
def test_only_a_public_target_is_fatal_and_only_a_public_core_criterion_is_feedback(
    claim_states, decision
) -> None:
    assert build.leak_decision(claim_states) == decision


def test_an_entailed_target_is_fatal_and_no_graded_claim_is_voted(tmp_path, monkeypatch) -> None:
    checker = Checker({"": IS_PUBLIC}, target="entailed")
    _, cand, result = leak(tmp_path, monkeypatch, checker)
    assert not result.passed and result.fatal and result.feedback is None
    assert checker.calls == [("", build.leak_claim(cand))] * 3
    assert result.summary == "3/3 checker votes find the target in the title or abstract"
    assert result.details["decision"] == "fatal" and states(result) == {"target": "public"}
    assert result.details["claims"][0]["stated"] == [STATED]  # the target vote's evidence
    assert not votes_file(cand, "graded").exists()


def test_a_public_core_criterion_fails_with_feedback_and_is_not_fatal(tmp_path, monkeypatch) -> None:
    checker = Checker({"binds RelA": PARTLY, "associates": IS_PUBLIC, "restrains": PARTLY, "depend": CLEAR})
    ctx, cand, result = leak(tmp_path, monkeypatch, checker)

    assert not result.passed and not result.fatal
    assert states(result) == {
        "target": "clear",
        "gold": "partial",
        "core:c1": "public",
        "core:c2": "partial",
        "core:c3": "clear",
    }
    assert result.details["public"] == ["core:c1"] and result.details["partial"] == ["gold", "core:c2"]
    assert result.details["decision"] == "feedback"
    assert result.details["claim"] == build.leak_claim(cand) and len(result.details["votes"]) == 3
    feedback = result.feedback
    assert feedback is not None and feedback.startswith("leak: the paper's title and abstract already state")
    assert f'- core criterion c1: "{CORE["c1"]}"\n  title/abstract: "{STATED}"' in feedback
    assert "gold_answer.mechanism_primary" not in feedback  # the gold sentence is not public
    assert f"- the gold sentence: {MISSING}" in feedback and f"- core criterion c2: {MISSING}" in feedback
    assert f"- core criterion c3: {NO_RELATION}" in feedback
    for told in (
        "each `core: true` criterion grades a distinct inference that needs a part of the answer the title "
        "and abstract do not state",
        "Do not repeat one unstated part across criteria; if only one such part exists, use one core "
        "criterion.",
        "may be a premise or a 0-point `core: false` criterion",
        "Keep the target facts and the withheld facts as they are unless the fix needs another.",
        "Not a fix: naming the cell type, cell line, species or assay",
        "withdraw.",
    ):
        assert told in feedback, told
    assert "2-4" not in feedback and "Merge" not in feedback  # the first draft's advice
    assert len(checker.calls) == 15 and result.cost_usd == pytest.approx(
        ctx.ledger.spent(tag=f"{cand.tag}/leak")
    )
    roles = {claim: role for role, claim in checker.calls}
    assert roles[GOLD] == "the reference answer" and roles[CORE["c1"]] == "a grading criterion"


def test_every_core_criterion_public_with_a_partial_gold_is_feedback(tmp_path, monkeypatch) -> None:
    """Pilot 720790-f5-01 v1: the abstract states each core criterion, and only the gold sentence asks for
    the part it does not state. That part is what the revision builds on."""
    checker = Checker({"binds RelA": PARTLY, "States that": IS_PUBLIC})
    _, _, result = leak(tmp_path, monkeypatch, checker)
    assert not result.passed and not result.fatal
    assert result.details["public"] == ["core:c1", "core:c2", "core:c3"]
    assert result.details["partial"] == ["gold"]
    unstated = result.feedback.split("Not stated by the title or abstract", 1)[1].split("\n\n", 1)[0]
    assert unstated.splitlines()[1:] == [f"- the gold sentence: {MISSING}"]


@pytest.mark.parametrize("family", ["F5", "F7"])
def test_the_whole_graded_answer_public_is_feedback_and_never_fatal(tmp_path, monkeypatch, family) -> None:
    """DECISIONS A1: the votes measure this recipe, not the seed, so no graded verdict drops a candidate."""
    _, _, result = leak(tmp_path, monkeypatch, Checker({"": IS_PUBLIC}), family=family)
    assert not result.passed and not result.fatal and result.details["decision"] == "feedback"
    assert "- (the votes named none)" in result.feedback and "withdraw" in result.feedback
    gold_public = "- the gold sentence (gold_answer.mechanism_primary): " in result.feedback
    assert gold_public is (family == "F5")
    assert ("Restate gold_answer.mechanism_primary" in result.feedback) is (family == "F5")
    assert ("gold" in states(result)) is (family == "F5")


def test_a_public_gold_sentence_alone_passes_and_is_recorded(tmp_path, monkeypatch) -> None:
    checker = Checker({"binds RelA": IS_PUBLIC, "associates": PARTLY, "States that": CLEAR})
    _, _, result = leak(tmp_path, monkeypatch, checker)
    assert result.passed and not result.fatal and result.feedback is None
    assert result.details["public"] == ["gold"] and result.details["partial"] == ["core:c1"]
    assert result.details["decision"] == "pass"
    assert result.summary == (
        "0/3 checker votes find the target in the title or abstract; graded core: 0 of 3 criteria public, "
        "1 claim(s) partly stated; the gold sentence is public (recorded)"
    )


def test_partly_stated_claims_pass_and_are_recorded_for_the_review_page(tmp_path, monkeypatch) -> None:
    general = graded("partial", (STATED,), "that FGF2 activates FGFR1", general=True)
    split = [IS_PUBLIC, general, CLEAR]  # one vote each: entailed, partial, not_entailed
    checker = Checker({"binds RelA": PARTLY, "associates": split, "States that": CLEAR})
    _, _, result = leak(tmp_path, monkeypatch, checker)
    assert result.passed and result.feedback is None and result.details["decision"] == "pass"
    assert result.details["public"] == [] and result.details["partial"] == ["gold", "core:c1"]
    assert result.summary.endswith("graded core: 0 of 3 criteria public, 2 claim(s) partly stated")
    rows = {row["id"]: row for row in result.details["claims"]}
    assert set(rows["core:c1"]) == {
        "id",
        "kind",
        "text",
        "state",
        "cached",
        "votes",
        "stated",
        "missing",
        "missing_is_general_knowledge",
    }
    assert rows["core:c1"] | {"votes": None} == {
        "id": "core:c1",
        "kind": "graded",
        "text": CORE["c1"],
        "state": "partial",
        "cached": False,
        "votes": None,
        "stated": [STATED],
        "missing": "that FGF2 activates FGFR1",  # the first vote that is not `entailed`
        "missing_is_general_knowledge": True,
    }
    assert [vote["verdict"] for vote in rows["core:c1"]["votes"]] == ["entailed", "partial", "not_entailed"]
    assert rows["gold"]["missing"] == MISSING and rows["gold"]["missing_is_general_knowledge"] is False
    assert rows["core:c2"]["state"] == "clear" and rows["core:c2"]["stated"] == []
    assert rows["target"]["kind"] == "result" and rows["target"]["missing"] == ""


def test_the_feedback_quotes_only_the_stated_entries_found_in_the_title_or_abstract(
    tmp_path, monkeypatch
) -> None:
    invented = "PRMT7 is a cytoplasmic anchor of RelA."
    joined = "Title: PRMT7 restricts expansion ... restricted its nuclear translocation"
    relaid = STATED.replace(" ", "  ").upper()  # found whatever its case and spacing
    checker = Checker(
        {
            "binds RelA": CLEAR,
            "associates": graded("entailed", (invented, relaid)),
            "restrains": graded("entailed", (joined,)),
            "depend": CLEAR,
        }
    )
    _, _, result = leak(tmp_path, monkeypatch, checker)
    assert (
        f'- core criterion c1: "{CORE["c1"]}"\n  title/abstract: "{" ".join(relaid.split())}"'
        in result.feedback
    )
    assert invented not in result.feedback
    assert f'- core criterion c2: "{CORE["c2"]}"\n  title/abstract: "{joined}"' in result.feedback  # as sent


def test_the_summary_of_a_failed_leak_quotes_the_abstract_and_names_no_criterion(
    tmp_path, monkeypatch
) -> None:
    """`run.revision_feedback` shows this line beside a later version's recipe, whose criterion ids may
    name other texts (21 of the pilot's 38 core ids changed text between versions)."""
    second = "Prmt7 deficiency transcriptionally reprogrammed CD8+ T cells by activating the NF-κB pathway"
    assert second in PUBLIC[1]
    replies = {"binds RelA": PARTLY, "associates": IS_PUBLIC, "restrains": graded("entailed", (second,))}
    _, cand, result = leak(tmp_path, monkeypatch, Checker(replies | {"depend": IS_PUBLIC}))
    assert result.summary == (
        f'the title and abstract already state "{STATED}"; no core criterion may be satisfiable from '
        "that alone"
    )  # the second sentence would pass 160 characters, and a sentence quoted twice is quoted once
    assert "\n" not in result.summary and not re.search(r"\bc\d\b|core:", result.summary)

    later = GateResult(gate="V3", passed=False, summary="step 2 is not derivable", feedback="V3: fix step 2")
    attempts = [run.Attempt(1, cand.recipe, result), run.Attempt(2, cand.recipe, later)]
    lines = run.revision_feedback(attempts, attempts[1])
    assert lines == [f"v1 failed leak: {result.summary} ({run.FIXED})", "V3: fix step 2"]


def test_a_long_stated_sentence_is_cut_in_the_summary() -> None:
    long = "PRMT7 " + "associated with RelA and " * 12 + "restricted its nuclear translocation."
    row = {"id": "core:k1", "state": "public", "stated": [long, STATED]}
    summary = build.leak_summary([row, {"id": "gold", "state": "public", "stated": ["the gold's sentence"]}])
    quoted = summary.split('"')[1]
    assert quoted == long[: build.SUMMARY_QUOTE_CHARS].rstrip() + "..." and "gold" not in summary
    assert STATED not in summary  # no room left for a second sentence
    assert build.leak_summary([row | {"stated": []}]) == (
        "the title and abstract already state what a core criterion grades"
    )


def test_a_graded_claim_no_checker_would_vote_on_raises_and_is_not_saved(tmp_path, monkeypatch) -> None:
    refused = reply("I cannot judge this", refusal=True)
    checker = Checker({"binds RelA": PARTLY, "associates": CLEAR, "restrains": CLEAR, "depend": refused})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = mechanism_candidate(tmp_path)
    with pytest.raises(StageError, match=r"leak .*/v1/leak: no usable checker vote on core:c3$"):
        build.leak_gate(ctx, cand)
    saved = select.read_leak_votes(votes_file(cand, "graded"), select.vote_binding(ctx, "graded"))
    assert set(saved) == {GOLD, CORE["c1"], CORE["c2"]}  # a resume asks only for the refused claim


def without_abstract(paper: PaperText, text: str = "") -> PaperText:
    """The paper with its abstract section replaced by `text` (nothing, or a bare heading)."""
    title = next(section for section in paper.sections if section.kind == "title")
    sections = [title.model_copy(update={"start": 0, "end": len(paper.title)})]
    if text:
        start = len(paper.title) + 2
        sections.append(
            title.model_copy(update={"kind": "abstract", "start": start, "end": start + len(text)})
        )
    return PaperText(text=f"{paper.title}\n\n{text}", sections=sections)


@pytest.mark.parametrize("abstract", ["", "Abstract", " Summary \n"])
def test_a_paper_without_abstract_text_stops_the_gate_before_any_vote(
    tmp_path, monkeypatch, abstract
) -> None:
    """With nothing to compare, every claim would be voted not_entailed and the gate would pass silently."""
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = mechanism_candidate(tmp_path)
    paper = without_abstract(fixture_paper(), abstract)
    assert paper.title == fixture_paper().title and not build.has_abstract(paper)
    (cand.paper_dir / "paper.json").write_text(paper.model_dump_json(), encoding="utf-8")
    with pytest.raises(StageError, match=f"papers/{PAPER_ID}/paper.json has no abstract text"):
        build.leak_gate(ctx, cand)
    assert checker.calls == [] and build.has_abstract(fixture_paper())


# ------------------------------------------------------------- the saved verdicts (leak rule A3)


def test_a_later_version_with_the_same_claims_votes_nothing_and_costs_nothing(tmp_path, monkeypatch) -> None:
    checker = Checker({"binds RelA": PARTLY, "associates": IS_PUBLIC, "States that": CLEAR})
    ctx, first, v1 = leak(tmp_path, monkeypatch, checker)
    cast = len(checker.calls)
    assert cast == 15 and v1.cost_usd > 0 and not any(row["cached"] for row in v1.details["claims"])

    second = mechanism_candidate(tmp_path, version=2)
    v2 = build.leak_gate(ctx, second)

    assert len(checker.calls) == cast and v2.cost_usd == 0  # this version's own leak tag paid for nothing
    assert all(row["cached"] for row in v2.details["claims"]) and states(v2) == states(v1)
    assert (v2.passed, v2.fatal, v2.summary, v2.feedback) == (v1.passed, v1.fatal, v1.summary, v1.feedback)
    assert votes_file(first, "graded") == votes_file(second, "graded")  # one file per candidate


@pytest.mark.parametrize(
    "returned",
    [
        "states that PRMT7 physically  associates with RelA (p65).",  # one capital and one space changed
        "States that PRMT7 physically\u00a0associates with RelA (p65).",
        "STATES THAT PRMT7 PHYSICALLY ASSOCIATES WITH RELA (P65).",
    ],
)
def test_a_public_criterion_that_returns_in_another_case_or_spacing_is_not_voted_again(
    tmp_path, monkeypatch, returned
) -> None:
    """S2's repair round calls such a text the same (`public_core_problems` folds case and whitespace), but
    the saved verdicts were looked up by the exact text: the criterion was voted afresh, and a second vote
    set that came back `partial` let the version pass."""
    replies = {returned: PARTLY, "binds RelA": PARTLY, "associates": IS_PUBLIC, "States that": CLEAR}
    checker = Checker(replies)  # the returned spelling would be voted `partial` if it were voted
    ctx, _, v1 = leak(tmp_path, monkeypatch, checker)
    cast = len(checker.calls)
    assert v1.details["public"] == ["core:c1"] and cast == 15

    second = mechanism_candidate(tmp_path, version=2, core=CORE | {"c1": returned})
    assert len(build.public_core_problems(ctx, TASK_ID, second.recipe, second.paper_dir)) == 1
    v2 = build.leak_gate(ctx, second)

    assert len(checker.calls) == cast and v2.cost_usd == 0  # decided from the saved votes, at no cost
    assert not v2.passed and not v2.fatal and v2.details["public"] == ["core:c1"]
    row = next(row for row in v2.details["claims"] if row["id"] == "core:c1")
    assert row["cached"] and row["text"] == returned  # the row keeps the text as this version writes it
    assert f'- core criterion c1: "{returned}"' in v2.feedback
    # a rewording is another claim: it is voted
    reworded = CORE | {"c1": "States that PRMT7 physically associates with RelA in the cytoplasm."}
    build.leak_gate(ctx, mechanism_candidate(tmp_path, version=3, core=reworded))
    assert checker.voted(cast) == [reworded["c1"]]


def test_a_revision_votes_only_the_claims_it_changed(tmp_path, monkeypatch) -> None:
    checker = Checker(
        {"binds RelA": PARTLY, "associates": IS_PUBLIC, "States that": CLEAR, "Concludes": PARTLY}
    )
    ctx, _, _ = leak(tmp_path, monkeypatch, checker)
    cast = len(checker.calls)
    rescoped = CORE | {"c1": "Concludes that PRMT7 holds RelA by binding it, not by methylating it."}
    v2 = build.leak_gate(ctx, mechanism_candidate(tmp_path, version=2, core=rescoped))
    assert checker.voted(cast) == [rescoped["c1"]] and len(checker.calls) == cast + 3
    assert v2.passed and {row["id"]: row["cached"] for row in v2.details["claims"]} == {
        "target": True,
        "gold": True,
        "core:c1": False,
        "core:c2": True,
        "core:c3": True,
    }
    assert v2.cost_usd == pytest.approx(ctx.ledger.spent(tag=f"{TASK_ID}/v2/leak")) and v2.cost_usd > 0


def test_saved_verdicts_are_read_back_and_only_the_missing_claims_are_voted(tmp_path, monkeypatch) -> None:
    checker = Checker({"": CLEAR})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = mechanism_candidate(tmp_path)
    public = Entailment(entailed=True, votes=[json.loads(IS_PUBLIC) | {"model": "m"}] * 3)
    select.write_leak_votes(
        votes_file(cand, "graded"), {GOLD: public, CORE["c2"]: public}, select.vote_binding(ctx, "graded")
    )
    result = build.leak_gate(ctx, cand)
    assert checker.voted()[0] == build.leak_claim(cand)
    assert sorted(checker.voted()[1:]) == sorted([CORE["c1"], CORE["c3"]]) and len(checker.calls) == 9
    assert states(result) == {
        "target": "clear",
        "gold": "public",
        "core:c1": "clear",
        "core:c2": "public",
        "core:c3": "clear",
    }
    assert not result.passed and result.details["public"] == ["gold", "core:c2"]
    saved = json.loads(votes_file(cand, "graded").read_text(encoding="utf-8"))
    assert set(saved) == {"prompt_sha256", "entailment_votes", "verdicts"} and len(saved["verdicts"]) == 4


@pytest.mark.parametrize("stale", ["another_prompt", "another_vote_count", "unbound"])
def test_verdicts_saved_under_another_prompt_or_vote_count_are_voted_again(
    tmp_path, monkeypatch, stale
) -> None:
    """The graded prompt will be edited after its live calibration: a verdict it did not produce is not
    this gate's verdict, and `public_core_problems` may not read it as one either."""
    checker = Checker({"": CLEAR})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = mechanism_candidate(tmp_path)
    binding = select.vote_binding(ctx, "graded")
    assert binding == {
        "prompt_sha256": hashlib.sha256((select.PROMPTS / "entailment_graded.md").read_bytes()).hexdigest(),
        "entailment_votes": 3,
    }
    public = Entailment(entailed=True, votes=[json.loads(IS_PUBLIC) | {"model": "m"}] * 3)
    old = {
        "another_prompt": binding | {"prompt_sha256": "0" * 64},
        "another_vote_count": binding | {"entailment_votes": 5},
        "unbound": None,  # S0's bare {claim: verdict} file
    }[stale]
    select.write_leak_votes(votes_file(cand, "graded"), {text: public for text in CORE.values()}, old)

    assert build.public_core_problems(ctx, TASK_ID, cand.recipe, cand.paper_dir) == []
    result = build.leak_gate(ctx, cand)

    assert result.passed and len(checker.calls) == 15  # every claim voted, none read back
    assert not any(row["cached"] for row in result.details["claims"])
    saved = select.read_leak_votes(votes_file(cand, "graded"), binding)
    assert set(saved) == {GOLD, *CORE.values()} and not any(verdict.entailed for verdict in saved.values())
    assert select.vote_binding(ctx, "result") != binding  # each file is bound to its own prompt


def test_an_api_error_mid_gate_keeps_the_verdicts_cast_and_a_resume_votes_the_rest(
    tmp_path, monkeypatch
) -> None:
    """One claim at a time, so the order is fixed: the claims voted before the error are saved, the gate
    writes no result, and the next run votes exactly the claims still missing."""
    error = llm.LLMError("openai gpt call for role 'checker' failed: APITimeoutError")
    checker = Checker(
        {"binds RelA": PARTLY, "associates": CLEAR, "restrains": [error, CLEAR], "depend": CLEAR}
    )
    ctx = fake_context(tmp_path, monkeypatch, checker)
    ctx.cfg = ctx.cfg.model_copy(update={"concurrency": 1})
    cand = mechanism_candidate(tmp_path)
    monkeypatch.setattr(run, "GATES", (("leak", build.leak_gate),))

    with pytest.raises(llm.LLMError):
        run.run_gates(ctx, cand)

    assert not (cand.dir / "gates.json").exists()
    binding = select.vote_binding(ctx, "graded")
    saved = select.read_leak_votes(votes_file(cand, "graded"), binding)
    assert GOLD in saved and CORE["c1"] in saved and CORE["c2"] not in saved
    assert set(saved) <= set(checker.voted())
    assert all(len(verdict.votes) == 3 for verdict in saved.values())
    cast = len(checker.calls)
    missing = [text for text in CORE.values() if text not in saved]

    (result,) = run.run_gates(ctx, cand)

    assert checker.voted(cast) == missing and len(checker.calls) == cast + 3 * len(missing)
    assert result.passed and [row["cached"] for row in result.details["claims"]] == [
        row["text"] in saved or row["id"] == "target" for row in result.details["claims"]
    ]
    assert json.loads((cand.dir / "gates.json").read_text(encoding="utf-8"))[0]["gate"] == "leak"


# ------------------------------------------------- a public core criterion may not return (A4)


def test_a_core_criterion_the_gate_found_public_is_a_problem_when_it_returns(tmp_path, monkeypatch) -> None:
    checker = Checker({"binds RelA": PARTLY, "associates": IS_PUBLIC, "restrains": PARTLY, "depend": CLEAR})
    ctx, cand, result = leak(tmp_path, monkeypatch, checker)
    assert result.details["public"] == ["core:c1"]
    cast = len(checker.calls)

    def problems(criteria: list[dict[str, Any]], family: str = "F5") -> list[str]:
        recipe = cand.recipe.model_copy(update={"criteria": criteria, "family": family, "version": 2})
        return build.public_core_problems(ctx, TASK_ID, recipe, cand.paper_dir)

    criteria = [dict(criterion) for criterion in cand.recipe.criteria]
    assert len(problems(criteria)) == 1
    criteria[0] |= {"id": "k9", "text": "  states that PRMT7 physically\nASSOCIATES with RelA (p65). "}
    (problem,) = problems(criteria)  # the same text, whatever its id, case and spacing
    assert problem == (
        "core criterion k9 repeats text the leak gate already found public for this question (the title or "
        f'abstract states it: "{STATED}"): make it require a part of the answer the title and abstract do '
        f"not state (the checker votes named as unstated: {MISSING}; {NO_RELATION}), or make it "
        "`core: false` with 0 points"
    )
    assert problems([criteria[0] | {"core": False}, *criteria[1:]]) == []  # public content may be non-core
    assert problems([criteria[0] | {"text": CORE["c1"] + " It needs no catalysis."}, *criteria[1:]]) == []
    assert problems(criteria, family="F4") == []
    assert len(checker.calls) == cast  # no model call


def test_with_no_saved_votes_no_core_criterion_is_a_returning_one(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Checker())
    cand = mechanism_candidate(tmp_path)
    assert build.public_core_problems(ctx, TASK_ID, cand.recipe, cand.paper_dir) == []  # version 1


# --------------------------------------------------- the candidate loop on a leak failure (run.py)


def test_a_public_core_criterion_earns_a_revision_that_is_shown_the_leak_feedback(
    tmp_path, monkeypatch
) -> None:
    """run.py needs no change: a leak failure with feedback that is not fatal is a failed attempt like any
    other, so the architect revises it with the feedback in full, and the re-scoped core passes."""
    rescoped = {"c1": "Concludes that PRMT7 holds RelA by binding it, not by methylating it."}
    checker = Checker(
        {"binds RelA": PARTLY, "associates": IS_PUBLIC, "States that": CLEAR, "Concludes": PARTLY}
    )
    ctx = fake_context(tmp_path, monkeypatch, checker)
    write_paper_dir(tmp_path)
    asked: list[tuple[int, int | None, list[str]]] = []

    def write_recipe(ctx, seed, sheet, paper_dir, *, task_id, version, previous=None, feedback=()):
        asked.append((version, previous.version if previous else None, list(feedback)))
        core = CORE if version == 1 else rescoped
        return mechanism_candidate(tmp_path, version=version, core=core).recipe

    def passing(name: str):
        return lambda ctx, cand: GateResult(gate=name, passed=True, summary=f"{name} holds")

    monkeypatch.setattr(architect, "write_recipe", write_recipe)
    gates = tuple((name, build.leak_gate if name == "leak" else passing(name)) for name, _ in run.GATES)
    monkeypatch.setattr(run, "GATES", gates)

    status = run.run_candidate(ctx, TASK_ID, fixture_seed())

    assert (status["status"], status["version"], status["revisions"]) == ("accepted", 2, 1)
    folder = ctx.run_dir / "candidates" / TASK_ID
    first = json.loads((folder / "v1" / "gates.json").read_text(encoding="utf-8"))
    assert [(gate["gate"], gate["passed"], gate["fatal"]) for gate in first] == [
        ("S3", True, False),
        ("leak", False, False),
    ]
    assert asked == [(1, None, []), (2, 1, [first[1]["feedback"]])]
    assert first[1]["feedback"].startswith("leak: the paper's title and abstract already state")
    second = json.loads((folder / "v2" / "gates.json").read_text(encoding="utf-8"))
    leak_v2 = second[1]
    assert leak_v2["passed"] and leak_v2["details"]["partial"] == ["gold", "core:c1"]
    assert status["cost_usd"] == pytest.approx(first[1]["cost_usd"] + leak_v2["cost_usd"], abs=1e-4)
    assert leak_v2["cost_usd"] < first[1]["cost_usd"]  # v2 paid for its one new claim only
