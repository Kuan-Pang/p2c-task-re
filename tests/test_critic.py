"""S5 critic (stages/critic.py; docs/pipeline.md §3 row S5).

A clean review of the hand-built F4 example passes; minor issues do not block; a blocker or major issue
fails with its fix in the feedback; conflicting evidence in the source, a gold the facts contradict and an
unworkable verdict on a failing review are fatal. The critic is shown the solver's view, the rubric, the
family contract with the core spec, the gold and derivation, V3's fork tests, every fact with its role,
S6's alternative and what earlier versions failed on — but no task id.

The stem check: code keeps a `stem` entry only when every guard holds and records the kept, dropped and
missing entries in the details; by default they change no verdict, and with `stages.critic.stem_blocking`
on a kept part-(a) entry fails an F5 or F7 review once per candidate, never fatally — a failure that uses
a revision like any other, so on the last allowed version it drops the candidate.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from m1_helpers import (
    EXAMPLE_TASK,
    PAPER_ID,
    TASK_ID,
    fake_context,
    fixture_attack,
    fixture_candidate,
    fixture_recipe,
    fixture_seed,
    reply,
    run_dir,
    write_attack,
    write_paper_dir,
)
from pydantic import ValidationError

from p2c_task_re import run
from p2c_task_re.config import Critic
from p2c_task_re.context import StageError, load_prompt
from p2c_task_re.records import GateResult, Recipe
from p2c_task_re.stages import architect, build, critic, select

TAG = f"{TASK_ID}/v1/S5"
CHECKS = (
    "minimal_viable_prompt",
    "threshold_robustness",
    "decision_point",
    "literature_defensible",
    "controlled_evidence",
)


def review(
    *issues: dict[str, Any],
    gold: str = "consistent",
    unworkable: str | None = None,
    stem: list[dict[str, Any]] | None = None,
) -> str:
    return json.dumps(
        {
            "checklist": {name: {"passed": True, "evidence": "holds"} for name in CHECKS},
            "issues": list(issues),
            "gold_vs_facts": {"verdict": gold, "evidence": "f08 states the SGC3027 arm fell to about 11%"},
            "unworkable": {"verdict": unworkable is not None, "reason": unworkable or ""},
            "stem": stem or [],
        }
    )


def issue(severity: str, finding: str = "underspecified_prompt", **changes: str) -> dict[str, str]:
    return {
        "category": "fact_check",
        "finding": finding,
        "severity": severity,
        "location": "Background, option 3",
        "problem": f"a {severity} problem",
        "fix": f"the {severity} fix",
        "history": "reverses no fix an earlier review asked for" if severity == "major" else "",
    } | changes


def run_with(
    tmp_path,
    monkeypatch,
    *replies: str,
    prompts: list[str] | None = None,
    version: int = 1,
    recipe: Recipe | None = None,
    blocking: bool = False,
):
    """One S5 run on the fixture candidate (on `recipe` when given), the critic answering `replies` in
    turn; `blocking` turns `stages.critic.stem_blocking` on."""
    queue = list(replies)

    def respond(role, spec, user, system, schema):
        assert role == "critic" and schema is None
        if prompts is not None:
            prompts.append(user)
        return queue.pop(0)

    ctx = fake_context(tmp_path, monkeypatch, respond)
    if blocking:
        stages = ctx.cfg.stages.model_copy(update={"critic": Critic(stem_blocking=True)})
        ctx.cfg = ctx.cfg.model_copy(update={"stages": stages})
    cand = fixture_candidate(tmp_path, version=version)
    if recipe is not None:
        cand = cand.model_copy(update={"recipe": recipe})
    write_attack(cand)
    return ctx, critic.run(ctx, cand)


def prompt_of(tmp_path, monkeypatch, version: int = 1) -> str:
    prompts: list[str] = []
    run_with(tmp_path, monkeypatch, review(), prompts=prompts, version=version)
    [prompt] = prompts
    return prompt


def write_gates(version_dir: Path, *results: GateResult) -> None:
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "gates.json").write_text(json.dumps([r.model_dump(mode="json") for r in results]))


def version_dir(tmp_path, version: int) -> Path:
    return run_dir(tmp_path) / "candidates" / TASK_ID / f"v{version}"


# ----------------------------------------------------------------------------------------- verdicts


def test_a_clean_review_passes(tmp_path, monkeypatch) -> None:
    ctx, result = run_with(tmp_path, monkeypatch, review())

    assert result.gate == "S5" and result.passed and result.feedback is None and not result.fatal
    assert result.summary == "no blocker or major issue (0 blocker, 0 major, 0 minor)"
    assert set(result.details["checklist"]) == set(CHECKS)
    assert result.details["gold_vs_facts"]["verdict"] == "consistent"
    assert result.details["unworkable"] == {"verdict": False, "reason": ""}
    assert result.cost_usd == pytest.approx(ctx.ledger.spent(tag=TAG)) and result.cost_usd > 0


def test_minor_issues_do_not_block(tmp_path, monkeypatch) -> None:
    _, result = run_with(
        tmp_path, monkeypatch, review(issue("minor"), issue("minor", location="criterion d7"))
    )
    assert result.passed
    assert len(result.details["issues"]) == 2


def test_a_major_issue_fails_with_its_fix(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(issue("minor"), issue("major", "contrived_setup")))

    assert not result.passed and not result.fatal
    lines = result.feedback.splitlines()
    assert lines[0] == "S5 critic review (fix blocker and major issues; minor ones are optional):"
    assert lines[1] == (
        "- [major] contrived_setup (fact_check) at Background, option 3: a major problem Fix: the major fix"
    )
    assert lines[2].startswith("- [minor] underspecified_prompt")
    assert result.summary.startswith("0 blocker, 1 major, 1 minor; first: [major] contrived_setup")
    assert result.details["issues"][0]["history"] == "reverses no fix an earlier review asked for"


def test_a_blocker_fails(tmp_path, monkeypatch) -> None:
    alt = issue("blocker", "alternate_defensible_answer_failing", category="question_rubric_consistency")
    _, result = run_with(tmp_path, monkeypatch, review(alt))
    assert not result.passed and not result.fatal
    assert "[blocker] alternate_defensible_answer_failing" in result.feedback


def test_conflicting_evidence_in_the_source_is_fatal(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(issue("major", "conflicting_evidence_in_source")))
    assert not result.passed and result.fatal


def test_a_minor_note_of_conflicting_evidence_is_neither_a_failure_nor_fatal(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(issue("minor", "conflicting_evidence_in_source")))
    assert result.passed and not result.fatal


def test_a_gold_the_facts_contradict_is_fatal(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(gold="contradicted"))

    assert not result.passed and result.fatal
    assert result.feedback.splitlines()[1].startswith(
        "- [blocker] the gold is contradicted by the paper's facts"
    )
    assert result.summary.startswith("0 blocker, 0 major, 0 minor; first: the gold is contradicted")


def test_an_unworkable_major_is_fatal_with_its_reason(tmp_path, monkeypatch) -> None:
    reason = "only the withheld target f08 licenses the critical arm"
    _, result = run_with(tmp_path, monkeypatch, review(issue("minor"), issue("major"), unworkable=reason))

    assert not result.passed and result.fatal
    assert result.summary == f"unworkable: {reason}"
    lines = result.feedback.splitlines()
    assert lines[1] == f"- [unworkable] no revision from these facts can fix it: {reason}"
    assert lines[2].startswith("- [major] underspecified_prompt")
    assert result.details["unworkable"] == {"verdict": True, "reason": reason}


def test_an_unworkable_verdict_without_a_blocker_or_major_changes_nothing(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(issue("minor"), unworkable="nothing can fix it"))
    assert result.passed and not result.fatal
    assert result.details["unworkable"]["verdict"] is True


def test_a_review_without_an_unworkable_verdict_is_invalid(tmp_path, monkeypatch) -> None:
    bare = json.loads(review())
    del bare["unworkable"]
    with pytest.raises(StageError, match="not a valid Review"):
        run_with(tmp_path, monkeypatch, json.dumps(bare), json.dumps(bare))


def test_an_invalid_review_is_repaired_once_then_a_stage_error(tmp_path, monkeypatch) -> None:
    bad = review(issue("critical"))
    ctx, result = run_with(tmp_path, monkeypatch, bad, review())
    assert result.passed

    with pytest.raises(StageError, match="not a valid Review"):
        run_with(tmp_path / "again", monkeypatch, bad, bad)


def test_a_refusal_is_a_stage_error(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: reply("", refusal=True))
    cand = fixture_candidate(tmp_path)
    write_attack(cand)
    with pytest.raises(StageError, match="critic refused"):
        critic.run(ctx, cand)


# ------------------------------------------------------------------------------------- the prompt


def test_the_prompt_shows_the_review_material_but_no_ids(tmp_path, monkeypatch) -> None:
    prompt = prompt_of(tmp_path, monkeypatch)
    cand = fixture_candidate(tmp_path)

    assert (cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip() in prompt
    assert cand.recipe.gold_rationale in prompt
    assert all(criterion["text"] in prompt for criterion in cand.recipe.criteria)
    assert all(step.claim in prompt for step in cand.recipe.steps)
    assert all(k.text in prompt for k in cand.recipe.k_premises)
    assert fixture_attack().alt_derivation in prompt
    assert cand.recipe.notes in prompt
    facts = {
        json.loads(line)["fact_id"]: json.loads(line)
        for line in prompt.splitlines()
        if line.startswith('{"fact_id"')
    }
    assert len(facts) == len(cand.facts.facts)
    assert {fid: facts[fid]["role"] for fid in ("f08", "f06", "f13", "f31")} == {
        "f08": "target",
        "f06": "withheld",
        "f13": "revealed",
        "f31": "unused",
    }
    assert facts["f08"]["quote"] == cand.facts.fact("f08").quote
    assert TASK_ID not in prompt and PAPER_ID not in prompt


def test_the_prompt_shows_the_family_contract_and_the_core_spec(tmp_path, monkeypatch) -> None:
    prompt = prompt_of(tmp_path, monkeypatch)
    recipe = fixture_candidate(tmp_path).recipe

    rules = load_prompt(architect.PROMPT)["F4"]
    assert rules.startswith("F4 inverse inference") and rules in prompt
    assert critic.contract(recipe) in prompt
    assert json.dumps(recipe.core, indent=2) in critic.contract(recipe)


def test_a_first_version_has_no_history_and_no_recorded_forks(tmp_path, monkeypatch) -> None:
    prompt = prompt_of(tmp_path, monkeypatch)
    assert "(first version)" in prompt
    assert "(no fork test recorded for this version)" in prompt


def test_the_prompt_shows_the_fork_tests_v3_recorded_for_this_version(tmp_path, monkeypatch) -> None:
    cand = fixture_candidate(tmp_path)
    forks = [
        {"step": 1, "claim": "c1", "picks": 6, "samples": 6, "passed": True, "votes": []},
        {"step": 3, "claim": "c3", "picks": 5, "samples": 6, "passed": True, "votes": []},
    ]
    v3 = GateResult(gate="V3", passed=True, summary="DPs 2/2 pass", details={"forks": forks, "fork_pass": 5})
    write_gates(cand.dir, GateResult(gate="S3", passed=True, summary="ok"), v3)

    prompt = prompt_of(tmp_path, monkeypatch)
    assert "- step 1: the claim was picked in 6 of 6 samples: passed\n" in prompt
    assert "- step 3: the claim was picked in 5 of 6 samples: passed" in prompt
    assert "(no fork test recorded" not in prompt


def test_the_history_shows_earlier_failures_and_only_s5_blockers_and_majors(tmp_path, monkeypatch) -> None:
    s5_issues = [
        issue("major", "contrived_setup", problem="the f32 premise is contrived", fix="drop the f32 premise"),
        issue("minor", problem="a wording nit", fix="reword it"),
    ]
    for item in s5_issues:  # an earlier version's issues may predate the `history` field
        del item["history"]
    s5 = GateResult(
        gate="S5",
        passed=False,
        summary="0 blocker, 1 major, 1 minor; first: [major] contrived_setup",
        feedback="S5 critic review (...):\n- [major] ...\n- [minor] a wording nit",
        details={"issues": s5_issues},
    )
    v3 = GateResult(
        gate="V3",
        passed=False,
        summary="K-premises 1/1 pass; DPs 0/1 pass",
        feedback="V3 derivability:\n- DP step 2: reveal the fact that rules out the wrong alternative.",
    )
    write_gates(version_dir(tmp_path, 1), GateResult(gate="S3", passed=True, summary="ok"), s5)
    write_gates(version_dir(tmp_path, 2), v3)

    prompt = prompt_of(tmp_path, monkeypatch, version=3)
    history = prompt.split("# Earlier versions of this question", 1)[1]
    s5_block, v3_block = history.split("## v1: failed S5", 1)[1].split("## v2: failed V3", 1)
    assert s5.summary in s5_block
    assert (
        "- [major] contrived_setup (fact_check) at Background, option 3: the f32 premise is contrived "
        "Fix: drop the f32 premise"
    ) in s5_block
    assert "a wording nit" not in prompt
    assert v3.summary in v3_block and v3.feedback in v3_block
    assert "(first version)" not in prompt


def test_fact_roles(tmp_path) -> None:
    roles = critic.fact_roles(fixture_candidate(tmp_path).recipe)
    assert roles["f08"] == "target"
    assert {fid for fid, role in roles.items() if role == "withheld"} == {"f06", "f07", "f09", "f25", "f35"}
    assert roles["f23"] == "revealed" and "f31" not in roles


# ---------------------------------------------------------------------------- the stem check: guards

# The fixture Question (F4): "Which of the three perturbations was applied in the experiment that produced
# the observed outcome? Answer with exactly one of `prmt7_cko`, `ms54_protac`, `sgc3027`, and give the
# reasoning that excludes the other two." Its DPs are steps 1-3; step 4 is not one.
F4_QUOTE = "applied in the experiment that produced the observed outcome"
F5_QUESTION = (
    "State the primary mechanism by which PRMT7 restrains NF-κB-driven CD8+ T-cell expansion, in one "
    "sentence, saying whether its `enzymatic activity` is needed and where in the cell the restraint on "
    "p65 is *exerted*. " + build.FIXED_REQUEST["F5"]
)
F5_QUOTE = "whether its enzymatic activity is needed"
# F5 Questions that pass S3's stem lint (F5_QUESTION, with its "saying whether ...", does not): the contract's
# shape with nothing added, and one whose phenomenon clause is stretched to name a DP's axis.
F5_PHENOMENON = "PRMT7 restrains NF-κB-driven CD8+ T-cell expansion"
F5_CLEAN = (
    f"State the primary mechanism by which {F5_PHENOMENON}, in one sentence. " + build.FIXED_REQUEST["F5"]
)
F5_STRETCH = "through its catalytic activity inside the nucleus"
F5_STRETCHED = (
    f"State the primary mechanism by which {F5_PHENOMENON} {F5_STRETCH}, in one sentence. "
    + build.FIXED_REQUEST["F5"]
)
F7_QUESTION = (
    "Design the single decisive experiment that discriminates Hypothesis A from Hypothesis B, choosing the "
    "dose range that separates them. " + build.FIXED_REQUEST["F7"]
)


def entry(step: int, quote: str, part: str = "a", why: str = "It names the fork the step decides.") -> dict:
    return {"step": step, "part": part, "quote": quote, "why": why}


def judged(family: str, question: str) -> Recipe:
    """The fixture recipe as an F5 or F7 one: no answer keys, `question` as its Question."""
    return fixture_recipe().model_copy(
        update={"family": family, "direction": None, "core": {"type": "judged"}, "question": question}
    )


def lint_clean(recipe: Recipe) -> bool:
    """Does the recipe's Question pass S3's stem lint? (The fixture's premises that cite no fact are given
    one: the F5 lint asks every premise to cite a fact, and that is not what these tests are about.)"""
    premises = [p.model_copy(update={"fact_ids": p.fact_ids or ["f01"]}) for p in recipe.premises]
    return build.stem_problems(recipe.model_copy(update={"premises": premises})) == []


def sorted_out(recipe: Recipe, *entries: dict) -> tuple[list[dict], list[dict], list[int]]:
    return critic.stem_entries(recipe, [critic.StemClause(**item) for item in entries])


def reason_for(recipe: Recipe, item: dict) -> str | None:
    """Why code drops `item` (None when it keeps it)."""
    kept, dropped, _ = sorted_out(recipe, item)
    assert len(kept) + len(dropped) == 1
    return dropped[0]["reason"] if dropped else None


def test_a_review_without_stem_entries_is_invalid(tmp_path, monkeypatch) -> None:
    bare = json.loads(review())
    del bare["stem"]
    with pytest.raises(StageError, match="not a valid Review"):
        run_with(tmp_path, monkeypatch, json.dumps(bare), json.dumps(bare))


def test_a_stem_entry_needs_a_known_part(tmp_path, monkeypatch) -> None:
    prompts: list[str] = []
    bad = review(stem=[entry(1, F4_QUOTE, part="c")])
    _, result = run_with(tmp_path, monkeypatch, bad, review(stem=[entry(1, F4_QUOTE)]), prompts=prompts)
    assert result.details["stem"] == [entry(1, F4_QUOTE)]
    assert len(prompts) == 2 and "stem.0.part" in prompts[1]  # the repair call, shown the error

    for part in ("c", "a and b", "both", 1):
        with pytest.raises(ValidationError):
            critic.StemClause(**entry(1, F4_QUOTE) | {"part": part})


@pytest.mark.parametrize(
    ("part", "read_as"),
    [
        ("A", "a"),
        ("(a)", "a"),
        ("a ", "a"),
        (" (B) ", "b"),
        ("a)", "a"),
        ("( b )", "b"),
        (None, ""),
        (" ", ""),
    ],
)
def test_a_part_is_read_whatever_its_case_spaces_and_parentheses(part, read_as) -> None:
    assert critic.StemClause(**entry(1, F4_QUOTE) | {"part": part}).part == read_as


@pytest.mark.parametrize("part", ["A", "(a)", "a "])
def test_a_slip_in_a_record_only_part_costs_neither_a_repair_call_nor_the_review(
    tmp_path, monkeypatch, part
) -> None:
    """With the flag off the stem entries change no verdict, so a part written "A" must not cost the review:
    one reply (a repair call would find the queue empty), the entry recorded under part "a"."""
    prompts: list[str] = []
    stem = [entry(1, F4_QUOTE, part=part), {"step": 2, "part": None, "quote": "", "why": ""}]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), prompts=prompts)

    assert result.passed and result.feedback is None and len(prompts) == 1
    assert result.summary == "no blocker or major issue (0 blocker, 0 major, 0 minor)"
    assert result.details["stem"] == [entry(1, F4_QUOTE)] and result.details["stem_dropped"] == []
    assert result.details["stem_missing"] == [3]


def test_a_quote_found_in_the_question_is_kept() -> None:
    recipe = fixture_recipe()
    kept, dropped, missing = sorted_out(recipe, entry(1, F4_QUOTE), entry(2, F4_QUOTE, part="b"))
    assert kept == [entry(1, F4_QUOTE), entry(2, F4_QUOTE, part="b")]
    assert dropped == [] and missing == [3]


def test_an_entry_with_an_empty_quote_is_neither_kept_nor_dropped_nor_missing() -> None:
    recipe = fixture_recipe()
    clean = [entry(n, "", part="", why="") for n in (1, 2, 3)]
    assert sorted_out(recipe, *clean) == ([], [], [])
    assert sorted_out(recipe, entry(2, "  ", part="a")) == ([], [], [1, 3])


def test_a_reply_with_no_stem_entries_leaves_every_decision_point_missing() -> None:
    assert sorted_out(fixture_recipe()) == ([], [], [1, 2, 3])


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (entry(4, F4_QUOTE), "step 4 is not a decision point"),
        (entry(9, F4_QUOTE), "step 9 is not a decision point"),
        (entry(1, "observed outcome"), "the quote has fewer than 3 words"),
        (entry(1, "the ... outcome"), "the quote has fewer than 3 words"),
        # three Question words in order, no two of them adjacent in the Question
        (entry(1, "perturbations ... experiment ... outcome"), "the quote's pieces are too short to locate"),
        (
            entry(1, "the three … applied in [...] observed outcome"),
            "the quote's pieces are too short to locate",
        ),
        # Background text, not Question text
        (entry(1, "PRMT7 is predominantly cytoplasmic in T cells"), "the quote is not in the Question"),
        (entry(1, "applied in the experiment that made the outcome"), "the quote is not in the Question"),
        # whole words only: "perturbation" is not "perturbations"
        (entry(1, "of the three perturbation"), "the quote is not in the Question"),
        # the closed request, as the Question words it and as the contract gives it
        (
            entry(1, "and give the reasoning that excludes the other two"),
            "the quote is part of the contract's fixed request",
        ),
        (
            entry(1, "reasoning that excludes the other two."),
            "the quote is part of the contract's fixed request",
        ),
        # the sentence that lists the options, with and without its backticks
        (
            entry(1, "Answer with exactly one of `prmt7_cko`, `ms54_protac`, `sgc3027`"),
            "the quote sits in a sentence that defines an answer key or lists the allowed values",
        ),
        (
            entry(1, "exactly one of prmt7_cko, ms54_protac, sgc3027"),
            "the quote sits in a sentence that defines an answer key or lists the allowed values",
        ),
        # a quote that runs from a free sentence into the option list
        (
            entry(1, "produced the observed outcome? Answer with exactly one"),
            "the quote sits in a sentence that defines an answer key or lists the allowed values",
        ),
        (entry(1, F4_QUOTE, part=""), "the entry does not say which part, a or b, the quote falls under"),
    ],
)
def test_each_guard_drops_the_entry_with_its_reason(item: dict, reason: str) -> None:
    recipe = fixture_recipe()
    kept, dropped, missing = sorted_out(recipe, item)
    assert kept == [] and dropped == [item | {"reason": reason}]
    assert missing == [n for n in (1, 2, 3) if n != item["step"]]


def test_a_repeated_entry_is_dropped() -> None:
    recipe = fixture_recipe()
    again = entry(1, "Applied in the experiment that produced the `observed` outcome", why="Again.")
    kept, dropped, _ = sorted_out(recipe, entry(1, F4_QUOTE), again, entry(2, F4_QUOTE))
    assert kept == [entry(1, F4_QUOTE), entry(2, F4_QUOTE)]  # the same text for another DP is its own entry
    assert dropped == [again | {"reason": "it repeats an earlier entry for this step"}]


@pytest.mark.parametrize("parts", ["ab", "ba"])
def test_the_same_text_under_both_parts_is_two_entries_in_either_order(tmp_path, monkeypatch, parts) -> None:
    """The brief asks for "an entry for each" part, so part b filed first must not cost the part-a entry —
    the one that blocks under the flag."""
    recipe = judged("F5", F5_STRETCHED)
    stem = [entry(2, F5_STRETCH, part=part) for part in parts]
    again = entry(2, F5_STRETCH.upper(), part="a", why="Again.")
    kept, dropped, _ = sorted_out(recipe, *stem, again)
    assert kept == stem  # one entry per part
    assert dropped == [again | {"reason": "it repeats an earlier entry for this step"}]  # not two per part

    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert not result.passed and not result.fatal and result.details["stem_forced"] is True
    assert result.details["stem"] == stem and result.details["stem_dropped"] == []
    assert [item["finding"] for item in result.details["issues"]] == [critic.STEM_FINDING]


def test_a_part_b_quote_the_background_also_states_is_dropped() -> None:
    stated = "PRMT7 is predominantly cytoplasmic in T cells"
    recipe = fixture_recipe()
    assert any(stated in premise.text for premise in recipe.premises)
    recipe = recipe.model_copy(update={"question": f"{stated}. {recipe.question}"})

    assert reason_for(recipe, entry(1, stated, part="b")) == "a Background premise states it too"
    assert reason_for(recipe, entry(1, stated, part="a")) is None  # part (a) is not about what P states
    gloss = "Which of the three perturbations was applied"
    assert reason_for(recipe, entry(1, gloss, part="b")) is None  # only the Question says it


def test_a_sentence_that_lists_the_allowed_values_without_backticks_is_not_quoted() -> None:
    question = (
        "Cells are treated with 2 uM PD173074, which blocks the receptor upstream of both kinases. For each "
        "marker, report whether it goes up, goes down or is unchanged relative to untreated cells. Markers: "
        "`pAkt` (phosphorylated Akt, the kinase the receptor signals through). Give the reasoning that fixes "
        "each value."
    )
    core = {"type": "marker_directions", "classes": ["up", "down", "unchanged"], "markers": ["pAkt"]}
    recipe = fixture_recipe().model_copy(
        update={"family": "F1", "direction": "forward", "core": core, "question": question}
    )
    key_sentence = "the quote sits in a sentence that defines an answer key or lists the allowed values"

    values = entry(1, "report whether it goes up, goes down or is unchanged")
    assert reason_for(recipe, values) == key_sentence
    assert reason_for(recipe, entry(1, "the kinase the receptor signals through", part="b")) == key_sentence
    fixed = "the quote is part of the contract's fixed request"
    assert reason_for(recipe, entry(1, "Give the reasoning that fixes each value.")) == fixed
    # one allowed value in passing does not make a sentence the value list
    assert reason_for(recipe, entry(1, "blocks the receptor upstream of both kinases", part="b")) is None


def test_the_whole_fixed_request_is_exempt_in_f5_and_f7() -> None:
    fixed = "the quote is part of the contract's fixed request"
    f5, f7 = judged("F5", F5_QUESTION), judged("F7", F7_QUESTION)

    assert reason_for(f7, entry(1, "what the comparator receives")) == fixed  # a slot, not REASONING_ASK
    assert reason_for(f7, entry(1, "Do not report an observed result.")) == fixed
    assert reason_for(f7, entry(1, build.REASONING_ASK["F7"])) == fixed
    assert reason_for(f7, entry(1, "choosing the dose range that separates them")) is None
    assert reason_for(f5, entry(1, "Then list 3 to 6 key entities the mechanism requires")) == fixed
    assert reason_for(f5, entry(1, "State the primary mechanism by which ... in one sentence")) == fixed
    assert reason_for(f5, entry(1, "in one sentence")) == fixed
    # text that only starts in the frame is not exempt
    beyond = entry(1, "in one sentence, saying whether its enzymatic activity is needed")
    assert reason_for(f5, beyond) is None
    # nor is a shortened quote with one piece in the fixed request and one outside it
    for recipe, mixed in (
        (f5, "State the primary mechanism by which ... whether its enzymatic activity is needed"),
        (f5, "whether its enzymatic activity is needed ... Then list 3 to 6 key entities"),
        (f7, "choosing the dose range that separates them ... what the comparator receives"),
        (f7, "Design the single decisive experiment ... Do not report an observed result"),
    ):
        assert reason_for(recipe, entry(1, mixed)) is None, mixed


def test_a_quote_that_runs_from_one_fixed_text_into_the_next_is_exempt(tmp_path, monkeypatch) -> None:
    """F5's "in one sentence" and its fixed tail touch. A quote across that join is contract text and
    nothing else, and S3 rejects a Question without it — so the fix "delete that text" must never be asked."""
    fixed = "the quote is part of the contract's fixed request"
    recipe = judged("F5", F5_CLEAN)
    assert lint_clean(recipe)

    across = "in one sentence. Then list 3 to 6 key entities"
    assert reason_for(recipe, entry(2, across)) == fixed
    assert reason_for(recipe, entry(2, "one sentence. Then")) == fixed
    assert reason_for(recipe, entry(2, "State the primary mechanism ... in one sentence. Then list")) == fixed
    assert reason_for(recipe, entry(2, "expansion, in one sentence. Then list")) is None  # the phenomenon
    assert reason_for(recipe, entry(2, F5_PHENOMENON)) is None

    stem = [entry(2, across)]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert result.passed and result.details["issues"] == [] and result.details["stem"] == []
    assert result.details["stem_dropped"] == [stem[0] | {"reason": fixed}]
    cut = recipe.model_copy(update={"question": F5_CLEAN.replace(across, "")})
    assert not lint_clean(cut)  # what the standard fix would have produced


def test_no_run_of_fixed_request_text_is_kept_in_f5() -> None:
    """Every run of three or more words of an F5 Question that holds no word of the phenomenon — inside the
    frame, inside the tail or across the two — is dropped as the fixed request."""
    fixed = "the quote is part of the contract's fixed request"
    recipe = judged("F5", F5_CLEAN)
    words = F5_CLEAN.split()
    first, last = words.index("PRMT7"), words.index("expansion,")
    runs = [
        " ".join(words[start:end])
        for start in range(len(words))
        for end in range(start + critic.MIN_QUOTE_WORDS, len(words) + 1)
        if end <= first or start > last
    ]
    assert len(runs) > 200
    assert [quote for quote in runs if reason_for(recipe, entry(2, quote)) != fixed] == []


def test_the_f5_frame_is_exempt_when_the_question_words_it_another_way() -> None:
    """S3 accepts "State the primary mechanism that accounts for ...", where the frame's own text never
    occurs word for word; a quote from inside the frame is still the fixed request."""
    question = F5_CLEAN.replace("by which", "that accounts for how")
    recipe = judged("F5", question)
    assert question != F5_CLEAN and lint_clean(recipe)
    assert reason_for(recipe, entry(2, "State the primary mechanism")) == (
        "the quote is part of the contract's fixed request"
    )


def test_the_fixed_texts_follow_the_family_and_the_direction() -> None:
    recipe = fixture_recipe()
    sentences = build.stem_sentences(recipe.question)
    assert critic.fixed_texts(recipe, sentences) == [
        build.REASONING_ASK["F4"],
        build.REASONING_ASK["F4"],
        "and give the reasoning that excludes the other two",
    ]
    backward = recipe.model_copy(update={"family": "F2", "direction": "backward"})
    assert build.REASONING_ASK_BACKWARD["F2"] in critic.fixed_texts(backward, [])
    assert critic.fixed_texts(judged("F7", F7_QUESTION), [])[-1] == build.FIXED_REQUEST["F7"]
    assert critic.fixed_texts(judged("F5", F5_QUESTION), [])[2:] == [
        build.FIXED_REQUEST["F5"],
        *critic.F5_FRAME,
    ]


@pytest.mark.parametrize(
    "quote",
    [
        F5_QUOTE,  # the Question backticks `enzymatic activity`
        "whether its `enzymatic activity` is needed",
        "WHETHER ITS ENZYMATIC   ACTIVITY IS NEEDED",
        "restrains NF-kB-driven CD8+ T-cell expansion",  # the Question writes NF-κB
        "restrains NF-κB-driven CD8+ T-cell expansion",
        "the restraint on p65 is exerted",  # the Question emphasises *exerted*
        "“whether its enzymatic activity is needed”",
        "whether its enzymatic activity is needed ... where in the cell the restraint on p65 is exerted",
        "whether its enzymatic activity is needed […] the restraint on p65 is exerted",
        "saying whether its enzymatic activity… where in the cell…",
        # shortened quotes that end, or start, on one word: one piece of three words locates them
        "whether its enzymatic activity is needed ... exerted",
        "PRMT7 restrains NF-κB-driven ... expansion",
        "PRMT7 ... whether its enzymatic activity is needed",
    ],
)
def test_a_quote_is_matched_whatever_its_marks_case_and_greek_letters(quote: str) -> None:
    assert reason_for(judged("F5", F5_QUESTION), entry(2, quote)) is None


def test_a_hyphenated_compound_counts_as_one_word() -> None:
    recipe = judged("F5", F5_QUESTION)
    assert reason_for(recipe, entry(2, "T-cell expansion")) == "the quote has fewer than 3 words"
    assert reason_for(recipe, entry(2, "- T-cell ... expansion,")) == "the quote has fewer than 3 words"
    assert reason_for(recipe, entry(2, "CD8+ T-cell expansion")) is None


def test_single_words_joined_by_ellipses_are_not_a_quote(tmp_path, monkeypatch) -> None:
    """Looking the quote up in the Question is what guards against an invented one, and words that are
    merely in order locate nothing: no text to delete, so no entry — and, with the flag on, no failure."""
    recipe = judged("F5", F5_CLEAN)
    short = "the quote's pieces are too short to locate"
    for quote in (
        "mechanism ... restrains ... requires",
        "PRMT7 ... expansion ... requires",
        "PRMT7 … T-cell … entities",
        "PRMT7 restrains ... expansion",  # true, but no piece has three words
        "CD8+ T-cell ... key entities ... mechanism requires",
    ):
        assert reason_for(recipe, entry(2, quote)) == short, quote
    # the same words without the ellipses were never found
    assert reason_for(recipe, entry(2, "PRMT7 expansion requires")) == "the quote is not in the Question"
    assert reason_for(recipe, entry(2, "PRMT7 restrains NF-κB-driven ... expansion")) is None

    stem = [entry(2, "mechanism ... restrains ... requires")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert result.passed and result.details["stem"] == [] and result.details["issues"] == []
    assert result.details["stem_dropped"] == [stem[0] | {"reason": short}]


def test_the_fragments_of_a_shortened_quote_must_come_in_order() -> None:
    recipe = judged("F5", F5_QUESTION)
    swapped = "where in the cell the restraint on p65 is exerted ... whether its enzymatic activity is needed"
    assert reason_for(recipe, entry(2, swapped)) == "the quote is not in the Question"
    half = "whether its enzymatic activity is needed ... where in the nucleus"
    assert reason_for(recipe, entry(2, half)) == "the quote is not in the Question"


def test_a_table_row_cannot_hide_a_gloss_from_the_record() -> None:
    """A quote from a row that holds an answer key is dropped, but with its reason, so the record shows it;
    a table's header is not Question text."""
    question = (
        "For each arm, report the secreted level against IL-1alpha alone. Use exactly one of `decreased`, "
        "`unchanged`, `increased` per arm.\n\n"
        "| arm id | neutrophils | co-stimulus |\n|---|---|---|\n"
        "| `il2_nsg` | NSG +/+ (Il2rg-null, lacking the receptor chain) | IL-2 |\n\n"
        "Give the reasoning that fixes each of the two values."
    )
    core = {"type": "arm_enum", "values": ["decreased", "unchanged", "increased"], "arms": ["il2_nsg"]}
    recipe = fixture_recipe().model_copy(
        update={"family": "F2", "direction": "forward", "core": core, "question": question}
    )
    row = entry(1, "Il2rg-null, lacking the receptor chain", part="b")
    assert reason_for(recipe, row) == (
        "the quote sits in a sentence that defines an answer key or lists the allowed values"
    )
    header = entry(1, "arm id | neutrophils | co-stimulus")
    assert reason_for(recipe, header) == "the quote is not in the Question"
    request = entry(1, "Give the reasoning that fixes each of the two values.")
    assert reason_for(recipe, request) == "the quote is part of the contract's fixed request"


# ------------------------------------------------------------------ the stem check: recorded by default


def test_by_default_a_kept_entry_is_recorded_and_changes_nothing(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE), entry(3, "in one sentence"), entry(1, "", part="", why="")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe)

    assert result.passed and result.feedback is None and not result.fatal
    assert result.summary == "no blocker or major issue (0 blocker, 0 major, 0 minor)"
    assert result.details["issues"] == []
    assert result.details["stem"] == [entry(2, F5_QUOTE)]
    assert result.details["stem_dropped"] == [
        entry(3, "in one sentence") | {"reason": "the quote is part of the contract's fixed request"}
    ]
    assert result.details["stem_missing"] == [] and result.details["stem_forced"] is False


def test_the_details_name_the_decision_points_the_reply_skipped(tmp_path, monkeypatch) -> None:
    _, result = run_with(tmp_path, monkeypatch, review(stem=[entry(2, F4_QUOTE)]))
    assert result.passed
    assert result.details["stem"] == [entry(2, F4_QUOTE)] and result.details["stem_missing"] == [1, 3]

    _, result = run_with(tmp_path / "empty", monkeypatch, review())
    assert result.passed and result.details["stem_missing"] == [1, 2, 3]
    assert result.details["stem"] == [] and result.details["stem_dropped"] == []


REVIEWS = {
    "clean": {},
    "minor": {"issues": [issue("minor")]},
    "major": {"issues": [issue("minor"), issue("major")]},
    "blocker": {"issues": [issue("blocker")]},
    "contradicted": {"gold": "contradicted"},
    "conflicting": {"issues": [issue("major", "conflicting_evidence_in_source")]},
    "unworkable": {"issues": [issue("major")], "unworkable": "no fact can fix it"},
    "unworkable_minor": {"issues": [issue("minor")], "unworkable": "no fact can fix it"},
}


@pytest.mark.parametrize("name", REVIEWS)
@pytest.mark.parametrize("family", ["F4", "F5", "F7"])
def test_with_the_flag_off_stem_entries_never_change_the_verdict(tmp_path, monkeypatch, name, family) -> None:
    case = REVIEWS[name]
    recipe, stem = {
        "F4": (None, [entry(1, F4_QUOTE)]),
        "F5": (judged("F5", F5_QUESTION), [entry(2, F5_QUOTE), entry(3, "the restraint on p65 is exerted")]),
        "F7": (judged("F7", F7_QUESTION), [entry(1, "choosing the dose range that separates them")]),
    }[family]
    issues = case.get("issues", [])
    rest = {key: value for key, value in case.items() if key != "issues"}

    _, without = run_with(tmp_path / "without", monkeypatch, review(*issues, **rest), recipe=recipe)
    _, with_stem = run_with(tmp_path / "with", monkeypatch, review(*issues, **rest, stem=stem), recipe=recipe)

    assert with_stem.details["stem"] == stem and without.details["stem"] == []
    assert with_stem.details["stem_forced"] is False
    for field in ("passed", "fatal", "summary", "feedback"):
        assert getattr(with_stem, field) == getattr(without, field), field
    assert with_stem.details["issues"] == without.details["issues"]
    assert all(item["finding"] != critic.STEM_FINDING for item in with_stem.details["issues"])


# -------------------------------------------------------------------- the stem check: behind the flag


def test_with_the_flag_on_a_kept_part_a_entry_fails_an_f5_review_with_the_standard_fix(
    tmp_path, monkeypatch
) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE, why="It tells the solver catalysis is the fork")]
    reply_ = review(issue("minor"), stem=stem)
    _, result = run_with(tmp_path, monkeypatch, reply_, recipe=recipe, blocking=True)

    assert not result.passed and not result.fatal
    lines = result.feedback.splitlines()
    assert lines[1] == (
        "- [major] stem_names_decision (scientific_ambition) at Question: the Question text "
        "'whether its enzymatic activity is needed' names what decision point step 2 decides: It tells the "
        "solver catalysis is the fork. Fix: delete that text, or reword it so that it names nothing the "
        "decision point decides (not its axis, its candidates or the kind of conclusion): the Question "
        f"holds only the estimand and the contract's fixed request ({build.FIXED_REQUEST['F5']!r}); "
        f"{build.NO_MOVE}."
    )
    assert lines[2].startswith("- [minor] underspecified_prompt") and len(lines) == 3
    assert result.summary.startswith("0 blocker, 1 major, 1 minor; first: [major] stem_names_decision")
    [stem_issue, _] = result.details["issues"]
    assert stem_issue["severity"] == "major" and stem_issue["history"] == critic.STEM_HISTORY
    assert set(stem_issue) == set(critic.Issue.model_fields)
    assert result.details["stem"] == stem and result.details["stem_forced"] is True


def test_with_the_flag_on_a_stretched_phenomenon_fails_a_question_that_passes_s3(
    tmp_path, monkeypatch
) -> None:
    """F5_QUESTION never reaches S5 (S3's stem lint rejects its "saying whether ..."); this Question does."""
    recipe = judged("F5", F5_STRETCHED)
    assert lint_clean(recipe) and not lint_clean(judged("F5", F5_QUESTION))
    stem = [entry(2, F5_STRETCH), entry(1, "", part="", why=""), entry(3, "", part="", why="")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)

    assert not result.passed and not result.fatal and result.details["stem_forced"] is True
    assert result.details["stem"] == [stem[0]] and result.details["stem_missing"] == []
    assert result.summary.startswith("0 blocker, 1 major, 0 minor; first: [major] stem_names_decision")
    assert f"the Question text {F5_STRETCH!r} names what decision point step 2 decides" in result.feedback

    _, off = run_with(tmp_path / "off", monkeypatch, review(stem=stem), recipe=recipe)
    assert off.passed and off.details["stem"] == [stem[0]] and off.details["stem_forced"] is False


def test_with_the_flag_on_an_f7_entry_blocks_too(tmp_path, monkeypatch) -> None:
    recipe = judged("F7", F7_QUESTION)
    stem = [entry(1, "choosing the dose range that separates them"), entry(2, "what the comparator receives")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)

    assert not result.passed and not result.fatal and result.details["stem_forced"] is True
    assert result.feedback.count("stem_names_decision") == 1  # the fixed slot was dropped
    assert repr(build.FIXED_REQUEST["F7"]) in result.feedback
    assert [item["step"] for item in result.details["stem_dropped"]] == [2]


def test_with_the_flag_on_each_kept_part_a_entry_is_one_issue(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE), entry(3, "where in the cell the restraint on p65 is exerted")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert not result.passed and result.summary.startswith("0 blocker, 2 major, 0 minor")
    assert [item["finding"] for item in result.details["issues"]] == [critic.STEM_FINDING] * 2


def test_with_the_flag_on_part_b_is_only_recorded(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE, part="b")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert result.passed and result.details["issues"] == []
    assert result.details["stem"] == stem and result.details["stem_forced"] is False


def test_with_the_flag_on_the_other_families_are_only_recorded(tmp_path, monkeypatch) -> None:
    stem = [entry(1, F4_QUOTE)]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), blocking=True)
    assert result.passed and result.details["issues"] == []
    assert result.details["stem"] == stem and result.details["stem_forced"] is False


def test_with_the_flag_on_a_dropped_entry_does_not_block(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, "whether catalysis is required"), entry(4, F5_QUOTE), entry(3, F5_QUOTE, part="")]
    _, result = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert result.passed and result.details["stem"] == []
    assert [item["reason"] for item in result.details["stem_dropped"]] == [
        "the quote is not in the Question",
        "step 4 is not a decision point",
        "the entry does not say which part, a or b, the quote falls under",
    ]


def test_a_stem_issue_with_an_unworkable_verdict_and_only_minor_issues_is_not_fatal(
    tmp_path, monkeypatch
) -> None:
    recipe = judged("F5", F5_QUESTION)
    reply_ = review(issue("minor"), unworkable="nothing can fix it", stem=[entry(2, F5_QUOTE)])
    _, result = run_with(tmp_path, monkeypatch, reply_, recipe=recipe, blocking=True)

    assert not result.passed and not result.fatal
    assert result.summary.startswith("0 blocker, 1 major, 1 minor; first: [major] stem_names_decision")
    assert "[unworkable]" not in result.feedback and "unworkable" not in result.summary
    assert result.details["unworkable"]["verdict"] is True and result.details["stem_forced"] is True


def test_a_stem_issue_never_makes_a_review_fatal_and_never_hides_what_is(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE)]

    # a minor note of conflicting evidence beside a stem major: failing, not fatal
    noted = review(issue("minor", "conflicting_evidence_in_source"), stem=stem)
    _, result = run_with(tmp_path / "noted", monkeypatch, noted, recipe=recipe, blocking=True)
    assert not result.passed and not result.fatal

    # the critic's own unworkable major stays fatal, and its summary stays the critic's
    own = review(issue("major"), unworkable="only the target licenses it", stem=stem)
    _, result = run_with(tmp_path / "own", monkeypatch, own, recipe=recipe, blocking=True)
    assert not result.passed and result.fatal
    assert result.summary == "unworkable: only the target licenses it"
    assert result.details["stem_forced"] is False
    lines = result.feedback.splitlines()
    assert lines[2].startswith("- [major] underspecified_prompt")  # the critic's own major comes first
    assert lines[3].startswith("- [major] stem_names_decision")

    # a gold the facts contradict is fatal whatever the stem says
    _, result = run_with(
        tmp_path / "gold", monkeypatch, review(gold="contradicted", stem=stem), recipe=recipe, blocking=True
    )
    assert result.fatal and result.details["stem_forced"] is False


def test_the_stem_check_fails_a_candidate_at_most_once(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE)]
    _, first = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True)
    assert not first.passed and first.details["stem_forced"] is True
    write_gates(version_dir(tmp_path, 1), GateResult(gate="S3", passed=True, summary="ok"), first)

    _, second = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True, version=2)
    assert second.passed and second.feedback is None
    assert second.summary == "no blocker or major issue (0 blocker, 0 major, 1 minor)"
    [recorded] = second.details["issues"]
    assert recorded["finding"] == critic.STEM_FINDING and recorded["severity"] == "minor"
    assert recorded["history"] == critic.STEM_HISTORY + critic.STEM_SPENT
    assert second.details["stem"] == stem and second.details["stem_forced"] is False

    # S5's own verdict still stands on the later version
    write_gates(version_dir(tmp_path, 2), second)
    own = review(issue("major"), stem=stem)
    _, third = run_with(tmp_path, monkeypatch, own, recipe=recipe, blocking=True, version=3)
    assert not third.passed and third.details["stem_forced"] is False
    assert third.summary.startswith("0 blocker, 1 major, 1 minor; first: [major] underspecified_prompt")
    assert "- [minor] stem_names_decision" in third.feedback


def loop_outcome(
    tmp_path, monkeypatch, *replies: str, blocking: bool, max_revisions: int = 1
) -> tuple[dict[str, Any], list[GateResult]]:
    """One candidate through `run.candidates_stage` with the real S5 (the critic answering `replies`, one
    per version): the architect returns the stretched F5 recipe, S3 copies the example task folder, V4
    fails every version but the last allowed one and every other gate passes. Returns status.json and the
    S5 result of each version."""
    queue = list(replies)
    ctx = fake_context(tmp_path, monkeypatch, lambda role, spec, user, system, schema: queue.pop(0))
    stages = ctx.cfg.stages
    candidate = stages.candidate.model_copy(update={"max_revisions": max_revisions})
    stages = stages.model_copy(update={"critic": Critic(stem_blocking=blocking), "candidate": candidate})
    ctx.cfg = ctx.cfg.model_copy(update={"stages": stages})
    write_paper_dir(tmp_path)
    select.write_seeds(ctx.run_dir, [fixture_seed().model_copy(update={"status": "kept", "reason": None})])
    monkeypatch.setattr(build, "paper_split", lambda ctx, paper_id: "train")  # the manifest is on /lfs

    def write_recipe(ctx, seed, sheet, paper_dir, *, task_id, version, previous=None, feedback=()):
        update = {"task_id": task_id, "seed_id": seed.seed_id, "version": version}
        return judged("F5", F5_STRETCHED).model_copy(update=update)

    def gate_for(name: str):
        def gate(ctx, cand) -> GateResult:
            if name == "S3":
                shutil.copytree(EXAMPLE_TASK, cand.dir, dirs_exist_ok=True)
            if name == "S5":
                write_attack(cand)
                return critic.run(ctx, cand)
            if name == "V4" and cand.version <= max_revisions:
                return GateResult(gate="V4", passed=False, summary="V4 failed", feedback="re-key it")
            return GateResult(gate=name, passed=True, summary=f"{name} holds")

        return gate

    monkeypatch.setattr(architect, "write_recipe", write_recipe)
    monkeypatch.setattr(run, "GATES", tuple((name, gate_for(name)) for name, _ in run.GATES))
    run.candidates_stage(ctx)

    folder = ctx.run_dir / "candidates" / TASK_ID
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    reviews = [
        result
        for version in range(1, status["version"] + 1)
        for result in critic.read_gates(folder / f"v{version}")
        if result.gate == "S5"
    ]
    return status, reviews


def test_the_one_stem_failure_uses_a_revision_so_on_the_last_version_it_drops_the_candidate(
    tmp_path, monkeypatch
) -> None:
    """`critic.run` does not look at the revisions left. A stem entry first kept while a revision is left
    costs that revision; first kept on the last allowed version (max_revisions + 1), it fails S5 like any
    other major there, and the candidate is dropped although the critic's own review passed."""
    quiet = review(stem=[entry(n, "", part="", why="") for n in (1, 2, 3)])
    loud = review(stem=[entry(2, F5_STRETCH)])

    # v1 passes S5 and fails V4; on v2, the last version, the critic quotes the stretch for the first time
    status, reviews = loop_outcome(tmp_path / "off", monkeypatch, quiet, loud, blocking=False)
    assert (status["status"], status["version"]) == ("accepted", 2)
    assert [result.passed for result in reviews] == [True, True]

    status, reviews = loop_outcome(tmp_path / "last", monkeypatch, quiet, loud, blocking=True)
    assert (status["status"], status["version"], status["gate"]) == ("dropped", 2, "S5")
    assert status["reason"].startswith(
        "1 revision(s) used; last: 0 blocker, 1 major, 0 minor; first: [major] stem_names_decision"
    )
    assert [result.passed for result in reviews] == [True, False]
    assert not reviews[1].fatal and reviews[1].details["stem_forced"] is True

    # the same entry kept on v1 and again on v2: one revision spent, then filed as minor and accepted
    status, reviews = loop_outcome(tmp_path / "early", monkeypatch, loud, loud, blocking=True)
    assert (status["status"], status["version"]) == ("accepted", 2)
    assert [result.details["stem_forced"] for result in reviews] == [True, False]
    assert [item["severity"] for item in reviews[1].details["issues"]] == ["minor"]

    # with no revision to spend, the first stem failure is the dropping one
    status, reviews = loop_outcome(tmp_path / "none", monkeypatch, loud, blocking=True, max_revisions=0)
    assert (status["status"], status["version"], status["gate"]) == ("dropped", 1, "S5")
    assert status["reason"].startswith("0 revision(s) used; last: 0 blocker, 1 major, 0 minor")


def test_a_failure_the_critic_also_caused_does_not_spend_the_one_stem_failure(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    stem = [entry(2, F5_QUOTE)]
    both = review(issue("major"), stem=stem)
    _, first = run_with(tmp_path, monkeypatch, both, recipe=recipe, blocking=True)
    assert not first.passed and first.details["stem_forced"] is False
    # the stem issue rides along as a major, to be fixed in the same revision
    assert first.feedback.count("- [major]") == 2
    write_gates(version_dir(tmp_path, 1), first)

    _, second = run_with(tmp_path, monkeypatch, review(stem=stem), recipe=recipe, blocking=True, version=2)
    assert not second.passed and second.details["stem_forced"] is True


def test_s5_results_written_before_the_stem_check_count_as_no_stem_failure(tmp_path, monkeypatch) -> None:
    old = GateResult(
        gate="S5",
        passed=False,
        summary="0 blocker, 1 major, 0 minor; first: [major] contrived_setup",
        feedback="S5 critic review (...):\n- [major] ...",
        details={"issues": [issue("major", "contrived_setup")]},  # no stem keys
    )
    write_gates(version_dir(tmp_path, 1), old)
    cand = fixture_candidate(tmp_path, version=2)
    assert critic.stem_forced_before(cand) is False
    assert critic.stem_forced_before(fixture_candidate(tmp_path, version=1)) is False

    recipe = judged("F5", F5_QUESTION)
    reply_ = review(stem=[entry(2, F5_QUOTE)])
    _, result = run_with(tmp_path, monkeypatch, reply_, recipe=recipe, blocking=True, version=2)
    assert not result.passed and result.details["stem_forced"] is True


def test_the_next_version_is_shown_the_stem_issue_with_its_fix(tmp_path, monkeypatch) -> None:
    recipe = judged("F5", F5_QUESTION)
    _, first = run_with(
        tmp_path, monkeypatch, review(stem=[entry(2, F5_QUOTE)]), recipe=recipe, blocking=True
    )
    write_gates(version_dir(tmp_path, 1), first)

    prompt = prompt_of(tmp_path, monkeypatch, version=2)
    block = prompt.split("## v1: failed S5", 1)[1]
    assert "- [major] stem_names_decision (scientific_ambition) at Question: the Question text" in block
    assert critic.STEM_FIX.format(request=build.FIXED_REQUEST["F5"], no_move=build.NO_MOVE) in block


def test_a_stem_issue_without_a_reason_still_reads_as_a_sentence() -> None:
    recipe = judged("F5", F5_QUESTION)
    made = critic.stem_issue(recipe, entry(2, F5_QUOTE, why="  "), "major")
    assert made["problem"].endswith("decides: it hands the solver that step's axis.")
    assert critic.issue_line(made).count(" Fix: ") == 1


# ------------------------------------------------------------------------- the stem check: the prompt


def test_the_brief_carries_the_stem_check_and_its_reply_field() -> None:
    system = load_prompt(critic.PROMPT)["system"]
    assert system.index("# The stem check (`stem`)") < system.index("# Unworkable")
    section = system.split("# The stem check (`stem`)", 1)[1].split("# Unworkable", 1)[0]
    for phrase in (
        "read the Question section alone",
        "part `a`",
        "part `b`",
        "the contract's fixed request",
        "anything a Background premise also states",
        "at least one entry for every decision point",
        "at least three words",
        "`stem` is separate from `issues` and replaces none of them",
    ):
        assert phrase in section, phrase
    assert "also quoted under `stem`" in system.split("`contrived_setup` —", 1)[1].splitlines()[0]

    example = json.loads(system[system.index('{"checklist"') :])
    parsed = critic.Review.model_validate(example)
    assert parsed.stem == [critic.StemClause(step=2, part="", quote="", why="")]


def test_the_prompt_shows_the_fixed_request_the_stem_check_exempts(tmp_path, monkeypatch) -> None:
    prompt = prompt_of(tmp_path, monkeypatch)
    assert f'- Question ends with: "{build.REASONING_ASK["F4"]}"' in prompt

    prompts: list[str] = []
    run_with(tmp_path / "f5", monkeypatch, review(), prompts=prompts, recipe=judged("F5", F5_QUESTION))
    assert build.FIXED_REQUEST["F5"] in prompts[0]
