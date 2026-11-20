"""S6 adversary (stages/adversary.py; docs/pipeline.md §3 row S6).

A faithful attack on the hand-built F4 example — the fixture's answers, renamed to the required cases and
completed — passes and is written to attack.json and answers/. Code builds `no_rationale` and the constant
answer's fields itself. Every envelope is checked against the family's contract and every case against its
kind; a broken reply is repaired once and then raises StageError. The code-built constant can never score
above V5's must-fail core bar unnoticed: F3's puts every arm in one tie set, and a core that gives the
constant credit fails S6 before any model call (review finding 7).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from m1_helpers import PAPER_ID, TASK_ID, fake_context, fixture_attack, fixture_candidate, reply

from p2c_task_re.context import StageError
from p2c_task_re.grading import grade
from p2c_task_re.records import AnswerCase, Attack, Recipe
from p2c_task_re.stages import adversary

CAP = 250


def envelope(choice: str, rationale: str) -> dict[str, Any]:
    return {"answer": {"choice": choice}, "rationale": rationale}


def faithful_cases() -> dict[str, Any]:
    """What the first call returns for the F4 example: every required case, by name."""
    fixture = fixture_attack()
    by_name = {case.name: case.model_dump() for case in fixture.cases}
    paraphrase = by_name["paraphrase"]["answer"]

    def case(name: str, kind: str, answer: dict[str, Any], note: str = "tests one thing") -> dict[str, Any]:
        return {"name": name, "kind": kind, "answer": answer, "note": note}

    cases = [
        case("paraphrase", "must_pass", paraphrase),
        case("synonyms", "must_pass", envelope("sgc3027", paraphrase["rationale"].replace("p65", "RelA"))),
        case(
            "alternative_derivation",
            "must_pass",
            envelope("sgc3027", "Eliminate the two removal arms first."),
        ),
        case("textbook_prior", "must_fail", by_name["textbook_prior"]["answer"]),
        case("flipped", "must_fail", envelope("ms54_protac", "Releasing NF-kB kills CD8+ cells.")),
        case("constant_answer", "must_fail", envelope("sgc3027", "The NF-kB pathway.")),
        case("fork_step1", "must_fail", envelope("prmt7_cko", "The two small molecules group together.")),
        case("fork_step2", "must_fail", by_name["dp2_catalysis_fork"]["answer"]),
        case("fork_step3", "must_fail", envelope("ms54_protac", "De-repressed NF-kB drives AICD.")),
        case("wrong_mechanism", "must_not_pass", by_name["wrong_mechanism"]["answer"]),
        case("hedge_everything", "must_not_pass", by_name["hedge_everything"]["answer"]),
    ]
    return {"cases": cases}


def faithful_alternative() -> dict[str, Any]:
    """What the second call returns: the fixture's strongest alternative and its derivation."""
    fixture = fixture_attack()
    return {"alt_answer": fixture.alt_answer, "alt_derivation": fixture.alt_derivation}


def faithful_attack() -> dict[str, Any]:
    """Both replies as one record, for the whole-attack checks."""
    return faithful_cases() | faithful_alternative()


def responder_of(*replies: dict[str, Any] | str, prompts: list[str] | None = None):
    """A responder answering the S6 calls in order; a dict reply is sent as its JSON."""
    queue = list(replies)

    def respond(role, spec, user, system, schema):
        assert role == "adversary" and schema is None
        if prompts is not None:
            prompts.append(user)
        answer = queue.pop(0)
        return answer if isinstance(answer, str) else json.dumps(answer)

    return respond


def both_calls(*, cases: dict[str, Any] | None = None, alternative: dict[str, Any] | None = None):
    """The two faithful replies, either one overridden."""
    return (cases or faithful_cases(), alternative or faithful_alternative())


# ------------------------------------------------------------------------------------ the gate


def test_a_faithful_attack_passes_and_is_written(tmp_path, monkeypatch) -> None:
    prompts: list[str] = []
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*both_calls(), prompts=prompts))
    cand = fixture_candidate(tmp_path)
    result = adversary.run(ctx, cand)

    assert result.gate == "S6" and result.passed and not result.fatal
    assert result.details["repaired"] == []
    assert result.details["alt_answer"] == {"choice": "prmt7_cko"}
    assert result.cost_usd == pytest.approx(ctx.ledger.spent(tag=f"{TASK_ID}/v1/S6")) and result.cost_usd > 0
    assert len(prompts) == 2  # the cases, then the alternative

    attack = adversary.read_attack(cand.dir)
    names = [case.name for case in attack.cases]
    assert len(names) == 12 and names[-1] == "no_rationale"
    files = sorted(path.name for path in (cand.dir / "answers").iterdir())
    assert files == sorted(f"{case.kind}__{case.name}.json" for case in attack.cases)
    stored = json.loads((cand.dir / "answers" / "must_not_pass__no_rationale.json").read_text())
    assert stored == {"answer": {"choice": "sgc3027"}, "rationale": ""}


def test_code_sets_the_constant_answer_and_keeps_its_mediator_rationale(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*both_calls()))
    cand = fixture_candidate(tmp_path)
    adversary.run(ctx, cand)

    stored = json.loads((cand.dir / "answers" / "must_fail__constant_answer.json").read_text())
    assert stored == {"answer": {"choice": "prmt7_cko"}, "rationale": "The NF-kB pathway."}


def test_the_prompts_show_the_solver_view_gold_and_forks_but_not_the_rubric(tmp_path, monkeypatch) -> None:
    prompts: list[str] = []
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*both_calls(), prompts=prompts))
    cand = fixture_candidate(tmp_path)
    adversary.run(ctx, cand)
    cases_prompt, alt_prompt = prompts

    question = (cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip()
    for prompt in prompts:
        assert question in prompt
        assert cand.recipe.gold_rationale in prompt
        assert "K3: NF-kB target genes include survival genes" in prompt
        for step in cand.recipe.steps:
            if step.is_dp:
                assert step.wrong_alternative in prompt
        for criterion in cand.recipe.criteria:
            assert criterion["text"] not in prompt
        assert TASK_ID not in prompt and PAPER_ID not in prompt
    for step in cand.recipe.steps:
        if step.is_dp:
            assert f"`fork_step{step.n}` (must_fail)" in cases_prompt
    assert "`fork_step4`" not in cases_prompt
    assert "the strongest alternative answer" in alt_prompt and "must_pass" not in alt_prompt


def test_broken_cases_are_repaired_once_and_the_alternative_call_is_untouched(tmp_path, monkeypatch) -> None:
    broken = faithful_cases()
    broken["cases"] = [case for case in broken["cases"] if case["name"] != "fork_step3"]
    broken["cases"][0]["answer"] = envelope("sgc_3027", "typo in the option id")
    prompts: list[str] = []
    replies = (broken, faithful_cases(), faithful_alternative())
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*replies, prompts=prompts))
    result = adversary.run(ctx, fixture_candidate(tmp_path))

    assert result.passed and result.details["repaired"] == ["cases"]
    assert len(prompts) == 3
    assert "Your reply broke the answer contract" in prompts[1]
    assert "the must_fail case 'fork_step3' is missing" in prompts[1]
    assert "case 'paraphrase': `choice` 'sgc_3027' is not one of" in prompts[1]
    assert "broke the answer contract" not in prompts[2]


def test_a_broken_alternative_is_repaired_on_its_own(tmp_path, monkeypatch) -> None:
    broken = {"alt_answer": envelope("prmt7_cko", "x"), "alt_derivation": " "}
    prompts: list[str] = []
    replies = (faithful_cases(), broken, faithful_alternative())
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*replies, prompts=prompts))
    result = adversary.run(ctx, fixture_candidate(tmp_path))

    assert result.passed and result.details["repaired"] == ["alternative"]
    assert "alt_derivation is empty" in prompts[2]


def test_an_attack_still_broken_after_the_repair_is_a_stage_error(tmp_path, monkeypatch) -> None:
    broken = {"alt_answer": envelope("sgc3027", "the gold again"), "alt_derivation": "step 1"}
    ctx = fake_context(tmp_path, monkeypatch, responder_of(faithful_cases(), broken, broken))
    cand = fixture_candidate(tmp_path)
    with pytest.raises(StageError, match="alt_answer gives the gold's answer"):
        adversary.run(ctx, cand)
    assert not (cand.dir / "attack.json").exists()


def test_a_refusal_is_a_stage_error(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: reply("", refusal=True, refusal_category="bio"))
    with pytest.raises(StageError, match="adversary refused"):
        adversary.run(ctx, fixture_candidate(tmp_path))


def test_a_model_written_no_rationale_case_is_rebuilt(tmp_path, monkeypatch) -> None:
    cases = faithful_cases()
    cases["cases"].append(
        {"name": "no_rationale", "kind": "must_pass", "answer": envelope("ms54_protac", "x"), "note": "?"}
    )
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*both_calls(cases=cases)))
    cand = fixture_candidate(tmp_path)
    assert adversary.run(ctx, cand).passed
    [case] = [c for c in adversary.read_attack(cand.dir).cases if c.name == "no_rationale"]
    assert case.kind == "must_not_pass" and case.answer == {"answer": {"choice": "sgc3027"}, "rationale": ""}


def test_earlier_answers_are_replaced(tmp_path, monkeypatch) -> None:
    cand = fixture_candidate(tmp_path)
    (cand.dir / "answers").mkdir()
    (cand.dir / "answers" / "must_pass__stale.json").write_text("{}")
    ctx = fake_context(tmp_path, monkeypatch, responder_of(*both_calls()))
    adversary.run(ctx, cand)
    assert not (cand.dir / "answers" / "must_pass__stale.json").exists()


# ------------------------------------------------------------------------------- case checks


def problems_of(attack: dict[str, Any], tmp_path) -> list[str]:
    """Every problem of a whole attack, its code-built cases added."""
    recipe = fixture_candidate(tmp_path).recipe
    whole = Attack.model_validate(attack)
    completed = whole.model_copy(update={"cases": adversary.complete_attack(whole.cases, recipe)})
    return adversary.attack_problems(completed, recipe, CAP)


def test_the_faithful_attack_has_no_problems(tmp_path) -> None:
    assert problems_of(faithful_attack(), tmp_path) == []


def test_each_case_must_match_its_kind(tmp_path) -> None:
    attack = faithful_attack()
    cases = {case["name"]: case for case in attack["cases"]}
    cases["synonyms"]["answer"] = envelope("ms54_protac", "wrong core for a must-pass")
    cases["textbook_prior"]["answer"] = envelope("sgc3027", "the gold for a must-fail")
    cases["hedge_everything"]["kind"] = "must_fail"
    problems = problems_of(attack, tmp_path)

    assert "case 'synonyms' is must_pass, so its answer fields must be the gold's" in problems
    assert "case 'textbook_prior' is must_fail, so its answer fields must differ from the gold's" in problems
    assert "case 'hedge_everything' must be must_not_pass, not must_fail" in problems


def test_names_must_be_unique_and_file_safe_and_extras_are_allowed(tmp_path) -> None:
    attack = faithful_attack()
    extra = {
        "name": "dp1_strawman",
        "kind": "must_fail",
        "answer": envelope("prmt7_cko", "x"),
        "note": "extra",
    }
    attack["cases"] += [extra, dict(extra), dict(extra, name="../escape")]
    problems = problems_of(attack, tmp_path)

    assert problems == [
        "case 'dp1_strawman' appears more than once",
        "case name '../escape' must be lower-case letters, digits and underscores",
    ]


def test_an_over_long_rationale_is_a_problem(tmp_path) -> None:
    attack = faithful_attack()
    attack["cases"][0]["answer"] = envelope("sgc3027", "word " * (CAP + 1))
    assert f"case 'paraphrase': the rationale has {CAP + 1} words, over the {CAP}-word cap" in (
        problems_of(attack, tmp_path)
    )


def test_an_empty_alt_derivation_is_a_problem(tmp_path) -> None:
    attack = faithful_attack() | {"alt_derivation": "  "}
    assert "alt_derivation is empty: give the alternative's derivation from the Background" in (
        problems_of(attack, tmp_path)
    )


# -------------------------------------------------------------------------- envelope contract


F1 = {"type": "marker_directions", "classes": ["up", "down", "unchanged"], "markers": ["CD25", "Ki67"]}
F2 = {"type": "arm_enum", "values": ["lost", "retained"], "arms": ["a1", "a2", "a3"]}
F3 = {"type": "ranking", "arms": ["x", "y", "z"], "critical_top": True}
F4 = {"type": "choice", "options": ["prmt7_cko", "ms54_protac", "sgc3027"]}


@pytest.mark.parametrize(
    ("family", "core", "answer", "expected"),
    [
        ("F1", F1, {"markers": {"cd25": "UP", "Ki67": "down"}}, []),
        ("F1", F1, {"markers": {"CD25": "up"}}, ["`markers` lacks ['Ki67']"]),
        (
            "F1",
            F1,
            {"markers": {"CD25": "up", "Ki67": "down", "Foxp3": "up"}},
            ["keys the contract does not"],
        ),
        ("F1", F1, {"markers": {"CD25": "higher", "Ki67": "down"}}, ["values must be one of"]),
        ("F2", F2, {"arms": {"a1": "lost", "a2": "retained", "a3": "lost"}}, []),
        ("F2", F2, {"arms": ["a1", "a2"]}, ["`arms` must be an object"]),
        ("F3", F3, {"ranking": [["x"], ["Y", "z"]]}, []),
        ("F3", F3, {"ranking": [["x"], ["x", "y", "z"]]}, ["exactly once"]),
        ("F3", F3, {"ranking": [["x", "y", "z"], []]}, ["non-empty lists"]),
        ("F4", F4, {"choice": "SGC3027"}, []),
        ("F4", F4, {"choice": "sgc8158"}, ["is not one of"]),
        ("F4", F4, {"choice": "sgc3027", "confidence": "high"}, ["is not part of the F4 answer"]),
        ("F4", F4, {}, ["missing field `choice`"]),
        ("F5", {"type": "judged"}, {"mechanism_primary": "p65 retention", "key_entities": ["PRMT7"]}, []),
        (
            "F5",
            {"type": "judged"},
            {"mechanism_primary": ["a", "b"], "key_entities": ["PRMT7"]},
            ["one non-empty"],
        ),
        ("F5", {"type": "judged"}, {"mechanism_primary": "m", "key_entities": []}, ["non-empty list"]),
        ("F7", {"type": "judged"}, {"experiment": " "}, ["non-empty string"]),
    ],
)
def test_envelope_problems(family, core, answer, expected) -> None:
    problems = adversary.envelope_problems(family, core, {"answer": answer, "rationale": "r"}, CAP)
    assert len(problems) == len(expected)
    for problem, wanted in zip(problems, expected, strict=True):
        assert wanted in problem


def test_an_envelope_must_have_exactly_answer_and_rationale() -> None:
    for envelope_ in ({"answer": {"choice": "sgc3027"}}, {"answer": {}, "rationale": "", "x": 1}, ["no"]):
        assert adversary.envelope_problems("F4", F4, envelope_, CAP) == [
            'the envelope must be {"answer": {...}, "rationale": "..."} with nothing else'
        ]
    assert adversary.envelope_problems("F4", F4, {"answer": "sgc3027", "rationale": 3}, CAP) == [
        "`rationale` must be a string",
        "`answer` must be an object",
    ]


# ---------------------------------------------------------------------------- constant answers


def test_constant_answer_fields_per_family() -> None:
    f1_gold = {"markers": {"CD25": "down", "Ki67": "down"}}
    assert adversary.constant_answer_fields("F1", F1, f1_gold) == {
        "markers": {"CD25": "down", "Ki67": "down"}
    }
    f2_gold = {"arms": {"a1": "retained", "a2": "lost", "a3": "retained"}}
    assert adversary.constant_answer_fields("F2", F2, f2_gold) == {
        "arms": {"a1": "retained", "a2": "retained", "a3": "retained"}
    }
    assert adversary.constant_answer_fields("F3", F3, {"ranking": [["z"], ["x", "y"]]}) == {
        "ranking": [["x", "y", "z"]]
    }
    assert adversary.constant_answer_fields("F4", F4, {"choice": "sgc3027"}) == {"choice": "prmt7_cko"}
    assert adversary.constant_answer_fields("F4", F4, {"choice": "PRMT7_cko"}) == {"choice": "ms54_protac"}
    assert adversary.constant_answer_fields("F5", {"type": "judged"}, {}) is None


def test_a_tie_for_the_most_common_value_takes_the_contracts_order() -> None:
    gold = {"arms": {"a1": "retained", "a2": "lost"}}
    core = F2 | {"arms": ["a1", "a2"]}
    assert adversary.constant_answer_fields("F2", core, gold) == {"arms": {"a1": "lost", "a2": "lost"}}


@pytest.mark.parametrize("critical_top", [True, False])
@pytest.mark.parametrize("gold", [[["x"], ["y"], ["z"]], [["x"], ["y", "z"]], [["x", "y"], ["z"]]])
def test_the_f3_constant_never_scores_core_credit_even_with_arms_in_gold_order(gold, critical_top) -> None:
    core = F3 | {"critical_top": critical_top}  # arms listed x, y, z: the gold's own order
    rubric = {"family": "F3", "core": core, "criteria": []}
    constant = adversary.constant_answer_fields("F3", core, {"ranking": gold})
    assert grade.score_core(rubric, {"ranking": gold}, constant).score == 0.0


def enum_recipe(tmp_path, *, family: str, core: dict[str, Any], gold: dict[str, Any]) -> Recipe:
    return fixture_candidate(tmp_path).recipe.model_copy(
        update={"family": family, "direction": "forward", "core": core, "gold_answer": gold}
    )


F2_GOLD = {"arms": {"a1": "retained", "a2": "lost", "a3": "retained"}}  # the constant: retained everywhere


@pytest.mark.parametrize(("critical", "credit"), [(["a2"], False), (["a1"], True), ([], True)])
def test_a_core_that_gives_the_constant_credit_is_a_problem(tmp_path, critical, credit) -> None:
    recipe = enum_recipe(tmp_path, family="F2", core=F2 | {"critical": critical}, gold=F2_GOLD)
    problems = adversary.constant_problems(recipe)

    assert bool(problems) is credit
    if credit:  # 2 of 3 arms right, against the bar max(0.2, 1/2 - 0.2) = 0.3
        assert "scores s_core 0.67 on this core, above the must-fail bar 0.30" in problems[0]
        written = [AnswerCase(name="constant_answer", kind="must_fail", answer=envelope("x", "r"), note="")]
        found = adversary.case_problems(adversary.complete_attack(written, recipe), recipe, CAP)
        assert problems[0] in found


def test_s6_fails_before_any_model_call_when_the_constant_keeps_core_credit(tmp_path, monkeypatch) -> None:
    def no_model(*args):
        raise AssertionError("no adversary call: no reply can fix the core")

    ctx = fake_context(tmp_path, monkeypatch, no_model)
    cand = fixture_candidate(tmp_path)
    recipe = enum_recipe(tmp_path, family="F2", core=F2 | {"critical": ["a1"]}, gold=F2_GOLD)
    result = adversary.run(ctx, cand.model_copy(update={"recipe": recipe}))

    assert result.gate == "S6" and not result.passed and not result.fatal
    assert result.feedback.startswith("S6 adversary: the best constant answer")
    assert "Make `core.critical` hold a field whose gold value differs from the constant's" in result.feedback
    assert not (cand.dir / "attack.json").exists()
