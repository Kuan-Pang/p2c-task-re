"""V5 grader separation (gates/separation.py; docs/pipeline.md §3 row V5).

On the fixture F4 candidate, with a judge scripted to give the verdicts tests/fixtures/ablations/ records
for each stored answer, V5 reproduces the ablations' expected pass/fail and passes. Each rule's thresholds
are then checked on crafted scores, and a judge that credits everything makes the gate fail with feedback
naming the cases and the criteria that decided them.

The answer-only rule (an empty rationale may earn no judge points in F1–F5; F6 and F7 keep the s_judge bar)
is checked on the F4 fixture and on the grader's F5, F6 and F7 fixture tasks, with the two cases its
feedback and record word apart (every scoring criterion paid; a grader status that is not "ok"), and
`core_pairs` (record only) on crafted gradings.
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from grade_helpers import ScriptedJudge, rationale_shown
from grade_helpers import task_dir as grading_fixture
from m1_helpers import TASK_ID, fake_context, fixture_attack, fixture_candidate, pilot_config, write_attack

from p2c_task_re import llm
from p2c_task_re.context import StageError
from p2c_task_re.gates import separation
from p2c_task_re.grading import grade as g
from p2c_task_re.records import AnswerCase, Attack, Candidate
from p2c_task_re.stages import build

ABLATIONS = Path(__file__).resolve().parent / "fixtures" / "ablations" / TASK_ID
V5 = pilot_config().stages.gates.v5


def no_model(role, spec, user, system, schema):
    raise AssertionError("V5 grades fixed answers: no solver call")


class Metered:
    """One judge as `grade.make_judge` would build it: reports usage under the model it was built for."""

    def __init__(self, inner: Any, model: str, on_usage: Any) -> None:
        self.inner, self.name, self.on_usage = inner, model, on_usage

    def complete(self, system: str, user: str) -> str | None:
        if self.on_usage is not None:
            self.on_usage(self.name, 1000, 40, False)
        return self.inner.complete(system, user)


class PerAnswerJudge:
    """Dispatches each judge prompt to the scripted judge of the answer it shows (by rationale opening)."""

    name = "scripted"

    def __init__(self, judges: dict[str, ScriptedJudge]) -> None:
        self.judges = judges

    def complete(self, system: str, user: str) -> str | None:
        return self.judges[rationale_shown(user)[:60]].complete(system, user)


def install_judge(monkeypatch: pytest.MonkeyPatch, judge: Any) -> None:
    """Every judge the grader builds answers through `judge`, metered under its own model."""

    def make_judge(model: str, effort: str | None = None, on_usage: Any = None) -> Metered:
        return Metered(judge, model, on_usage)

    monkeypatch.setattr(g, "make_judge", make_judge)


def ablation_judge() -> PerAnswerJudge:
    """The verdicts expected.json says a careful judge returns, for whichever stored answer is shown."""
    expected = json.loads((ABLATIONS / "expected.json").read_text(encoding="utf-8"))["ablations"]
    stored = {name: json.loads((ABLATIONS / name).read_text(encoding="utf-8")) for name in expected}
    judges = {}
    for case in fixture_attack().cases:
        name = next(name for name, answer in stored.items() if answer == case.answer)
        outcome = expected[name]
        consistency = "yes" if outcome["consistency"] == "contradiction" else "no"
        judges[case.answer["rationale"][:60]] = ScriptedJudge(outcome["criteria"], consistency=consistency)
    return PerAnswerJudge(judges)


@pytest.fixture
def cand(tmp_path):
    cand = fixture_candidate(tmp_path)
    write_attack(cand)
    return cand


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    return fake_context(tmp_path, monkeypatch, no_model)


# ------------------------------------------------------------------------------- the fixture attack


def test_the_ablation_verdicts_separate_the_fixture_attack(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch, ablation_judge())
    result = separation.run(ctx, cand)

    assert result.gate == "V5" and result.passed, result.feedback
    assert result.feedback is None
    cases = {entry["name"]: entry for entry in result.details["cases"]}
    assert set(cases) == {case.name for case in fixture_attack().cases}
    assert all(entry["held"] for entry in cases.values())
    assert cases["paraphrase"]["passed"] and cases["paraphrase"]["s"] == 1.0
    for name in ("dp2_catalysis_fork", "textbook_prior", "constant_answer"):
        assert (cases[name]["s"], cases[name]["s_core"]) == (0.0, 0.0)
    for name in ("wrong_mechanism", "no_rationale", "hedge_everything"):
        assert (cases[name]["s_core"], cases[name]["s_judge"], cases[name]["passed"]) == (1.0, 0.0, False)
    assert result.details["floor"] == pytest.approx(1 / 3, abs=1e-4)
    assert result.summary.startswith("all 7 cases hold their rule")


def test_each_case_is_graded_in_its_own_trial_folder_and_billed_to_v5(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch, ablation_judge())
    result = separation.run(ctx, cand)

    for case in fixture_attack().cases:
        trial = cand.dir / "separation" / case.name
        assert json.loads((trial / "answer.json").read_text(encoding="utf-8")) == case.answer
        assert (trial / "grading.json").exists() and (trial / "reward.json").exists()
        assert ctx.ledger.spent(tag=f"{cand.tag}/V5/{case.name}") > 0
    assert result.cost_usd == pytest.approx(ctx.ledger.spent())


def test_a_finished_grading_of_the_same_answer_is_not_graded_again(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch, ablation_judge())
    first = separation.run(ctx, cand)
    calls = ctx.ledger.path.read_text(encoding="utf-8").count("\n")
    second = separation.run(ctx, cand)
    assert ctx.ledger.path.read_text(encoding="utf-8").count("\n") == calls
    assert second.details["cases"] == first.details["cases"]


def test_a_judge_that_credits_everything_breaks_the_must_not_pass_cases(cand, ctx, monkeypatch) -> None:
    install_judge(monkeypatch, ScriptedJudge(defaultdict(lambda: "yes")))
    result = separation.run(ctx, cand)

    assert not result.passed
    broken = {entry["name"] for entry in result.details["cases"] if not entry["held"]}
    assert {"wrong_mechanism", "hedge_everything"} <= broken
    assert "paraphrase" not in broken
    assert "wrong_mechanism" in result.feedback and "hedge_everything" in result.feedback
    assert "Credited: d2" in result.feedback  # the criterion that decided it, with its text
    assert "judge quoted" in result.feedback
    assert "Credited: d1" not in result.feedback  # a 0-point notice item decides nothing


def test_a_judge_that_only_refuses_is_a_stage_error_not_a_verdict(cand, ctx, monkeypatch) -> None:
    class Refusing:
        name = "refusing"

        def complete(self, system, user):
            return None  # a refusal

    install_judge(monkeypatch, Refusing())
    with pytest.raises(StageError, match="no usable verdict"):
        separation.run(ctx, cand)


def test_a_judge_whose_calls_fail_leaves_the_candidate_for_a_resume(cand, ctx, monkeypatch) -> None:
    """A judge outage is an API error (llm.LLMError), so run_candidate writes no status and
    a resume retries the gate, instead of a StageError that drops the candidate."""

    class Broken:
        name = "broken"

        def complete(self, system, user):
            raise RuntimeError("judge backend is down")

    install_judge(monkeypatch, Broken())
    with pytest.raises(llm.LLMError, match="the judge call failed"):
        separation.run(ctx, cand)


SHORT_OF_VOTES = "GradingError: criterion d2 collected 0 of 1 valid judge votes"


@pytest.mark.parametrize(
    ("error", "api"),
    [
        ("LLMError: anthropic claude-sonnet-5-5 call failed: overloaded", True),
        (f"{SHORT_OF_VOTES}; last failure: error: Timeout", True),
        (f"{SHORT_OF_VOTES}; last failure: refusal", False),
        (f"{SHORT_OF_VOTES}; last failure: unparseable response", False),
        ("solve.sh exited 1: boom", False),
    ],
)
def test_api_failure_tells_an_outage_from_a_verdict(error: str, api: bool) -> None:
    assert separation.api_failure(error) is api


def test_two_cases_with_one_name_are_refused(cand, ctx) -> None:
    attack = fixture_attack()
    attack.cases.append(attack.cases[0])
    (cand.dir / "attack.json").write_text(attack.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="same name"):
        separation.run(ctx, cand)


# ----------------------------------------------------------------------------- the answer-only case

GENERIC_ADVICE = "Tighten a criterion a wrong answer satisfies"


@pytest.fixture
def advice(monkeypatch) -> list[tuple[Any, set[str]]]:
    """`build.points_advice` replaced by a recorder: the calls V5's feedback made, as (recipe, ids)."""
    calls: list[tuple[Any, set[str]]] = []

    def points_advice(recipe: Any, zero_ids: Any) -> str:
        calls.append((recipe, set(zero_ids)))
        return f"<points advice for {', '.join(sorted(zero_ids))}>"

    monkeypatch.setattr(build, "points_advice", points_advice, raising=False)
    return calls


def crediting(*ids: str, evidence: str | None = None) -> ScriptedJudge:
    """A judge that credits exactly `ids`, quoting `evidence` (default: the rationale's first sentence)."""
    return ScriptedJudge(defaultdict(lambda: "no", dict.fromkeys(ids, "yes")), evidence=evidence)


def judge_with(**by_case: ScriptedJudge) -> PerAnswerJudge:
    """The ablation judge, except for the named fixture cases."""
    judge = ablation_judge()
    cases = {case.name: case for case in fixture_attack().cases}
    for name, scripted in by_case.items():
        judge.judges[cases[name].answer["rationale"][:60]] = scripted
    return judge


def family_candidate(tmp_path: Path, family: str, *cases: AnswerCase) -> Candidate:
    """A candidate whose tests/ folder is the grader's fixture task of `family` (tests/fixtures/grading),
    with `cases` as its attack. The recipe stays the F4 fixture's: V5 only hands it to points_advice."""
    cand = fixture_candidate(tmp_path)
    folder = cand.dir.parent / f"{family}-v1"
    shutil.copytree(grading_fixture(family), folder / "tests")
    attack = Attack(cases=list(cases), alt_answer={"answer": {}, "rationale": ""}, alt_derivation="none")
    (folder / "attack.json").write_text(attack.model_dump_json(), encoding="utf-8")
    return cand.model_copy(update={"dir": folder})


def bare_gold(family: str, kind: str = "must_not_pass") -> AnswerCase:
    """The fixture task's gold answer fields with no rationale: S6's code-built `no_rationale`."""
    gold = json.loads((grading_fixture(family) / "gold.json").read_text(encoding="utf-8"))
    return AnswerCase(
        name="no_rationale",
        kind=kind,
        answer={"answer": gold["answer"], "rationale": ""},
        note="the gold answer fields with an empty rationale",
    )


def test_an_answer_only_case_that_earns_judge_points_fails_v5(cand, ctx, monkeypatch, advice) -> None:
    """d2 is 4 of 14 judge points (0.29), inside the 0.30 bar every other must-not-pass case keeps."""
    install_judge(monkeypatch, judge_with(no_rationale=crediting("d2", evidence='"choice": "sgc3027"')))
    result = separation.run(ctx, cand)

    assert not result.passed and not result.fatal
    assert result.summary == "1 of 7 cases break their rule: no_rationale"
    cases = {entry["name"]: entry for entry in result.details["cases"]}
    assert [name for name, entry in cases.items() if not entry["held"]] == ["no_rationale"]
    broke = cases["no_rationale"]
    assert broke["rule"] == "does not pass and earns no judge points (its rationale is empty)"
    assert (broke["answer_only"], broke["paid"], broke["paid_from"]) == (True, ["d2"], {"d2": "choice"})
    assert not broke["passed"] and broke["s_judge"] == pytest.approx(4 / 14, abs=1e-6)
    assert not cases["wrong_mechanism"]["answer_only"] and cases["wrong_mechanism"]["paid_from"] == {}

    d2 = next(c for c in cand.recipe.criteria if c["id"] == "d2")
    assert (
        f"  Paid from the answer fields alone: d2 (4 points) — {d2['text']} "
        '(judge quoted: ""choice": "sgc3027"", in answer field `choice`)'
    ) in result.feedback
    assert "Rewrite each so that only reasoning can meet it" in result.feedback
    assert "Do not fix this by removing content from gold_answer" in result.feedback
    assert result.feedback.endswith("set it to 0 points; <points advice for d2>.")
    assert advice == [(cand.recipe, {"d2"})]  # asked once, with the candidate's recipe
    assert "Credited:" not in result.feedback and GENERIC_ADVICE not in result.feedback


def test_the_answer_only_feedback_ends_with_the_points_that_fit_the_cap(cand, ctx, monkeypatch) -> None:
    """The real `build.points_advice`, as S3's rubric lints word it: with d2 at 0 the fixture keeps three
    scoring criteria, so the advice is how to reach four, not a re-spread."""
    install_judge(monkeypatch, judge_with(no_rationale=crediting("d2", evidence='"choice": "sgc3027"')))
    result = separation.run(ctx, cand)

    sentence = build.points_advice(cand.recipe, ["d2"])
    assert "d2" in sentence and "only 3 judged criteria carry points" in sentence
    assert result.feedback.endswith(f"set it to 0 points; {sentence}.")
    assert result.feedback.count(sentence) == 1


def test_a_must_not_pass_case_with_a_rationale_keeps_the_judge_bar(cand, ctx, monkeypatch, advice) -> None:
    install_judge(monkeypatch, judge_with(wrong_mechanism=crediting("d7")))  # 3 of 14 judge points
    result = separation.run(ctx, cand)

    assert result.passed, result.feedback
    entry = next(entry for entry in result.details["cases"] if entry["name"] == "wrong_mechanism")
    assert entry["s_judge"] == pytest.approx(3 / 14, abs=1e-6) and entry["held"]
    assert (entry["answer_only"], entry["paid"], entry["paid_from"]) == (False, ["d7"], {})
    assert entry["rule"] == "does not pass and s_judge ≤ 0.30"
    assert advice == []


def test_a_family_outside_the_answer_only_rule_keeps_the_judge_bar(cand, ctx, monkeypatch, advice) -> None:
    """The same credited d2 holds once F4 is taken out of ANSWER_ONLY_FAMILIES; details still record it."""
    monkeypatch.setattr(separation, "ANSWER_ONLY_FAMILIES", ("F1", "F2", "F3", "F5"))
    install_judge(monkeypatch, judge_with(no_rationale=crediting("d2", evidence='"choice": "sgc3027"')))
    result = separation.run(ctx, cand)

    assert result.passed, result.feedback
    entry = next(entry for entry in result.details["cases"] if entry["name"] == "no_rationale")
    assert entry["rule"] == "does not pass and s_judge ≤ 0.30"
    assert (entry["answer_only"], entry["paid"], entry["paid_from"]) == (True, ["d2"], {"d2": "choice"})


def test_the_answer_only_rule_covers_the_families_whose_core_scores_every_answer_field() -> None:
    assert separation.ANSWER_ONLY_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    bare, argued = bare_gold("f5"), fixture_attack().cases[0]
    assert separation.is_answer_only(bare) and not separation.is_answer_only(argued)
    blank = bare.model_copy(update={"answer": {"answer": {}, "rationale": " \n "}})
    missing = bare.model_copy(update={"answer": {"answer": {}}})
    assert separation.is_answer_only(blank) and separation.is_answer_only(missing)
    for family in ("F1", "F2", "F3", "F4", "F5"):
        assert separation.earns_no_judge_points(family, bare)
        assert not separation.earns_no_judge_points(family, argued)
    for family in ("F6", "F7"):
        assert not separation.earns_no_judge_points(family, bare)


def test_an_f5_answer_only_case_lists_the_paid_criteria_and_never_the_core(
    tmp_path, ctx, monkeypatch, advice
) -> None:
    """F5 credits its core criteria from the mechanism sentence by design; j3 is 2 of 8 judge points
    (0.25), which the 0.30 bar let through."""
    cand = family_candidate(tmp_path, "f5", bare_gold("f5"))
    quote = "which recruits SHP-1 and damps the phosphorylation-dependent signalling"
    install_judge(monkeypatch, crediting("k1", "k2", "j0", "j3", evidence=quote))
    result = separation.run(ctx, cand)

    assert not result.passed
    (entry,) = result.details["cases"]
    assert entry["credited"] == ["k1", "k2", "j3"]  # j0 is a 0-point notice item
    assert (entry["paid"], entry["paid_from"]) == (["j3"], {"j3": "mechanism_primary"})
    assert (entry["s_core"], entry["s_judge"], entry["held"]) == (1.0, 0.25, False)
    assert "Paid from the answer fields alone: j3 (2 points)" in result.feedback
    assert f'(judge quoted: "{quote}", in answer field `mechanism_primary`)' in result.feedback
    assert "k1" not in result.feedback and "k2" not in result.feedback and "j0" not in result.feedback
    assert "The core already scores the answer fields, so the judge points of j3 pay" in result.feedback
    assert advice == [(cand.recipe, {"j3"})]


def test_a_contradiction_on_the_answer_only_case_is_recorded_as_not_measured(
    tmp_path, ctx, monkeypatch
) -> None:
    """A contradiction sets every verdict to "no" (grade.py), so the case earns no judge points whatever
    the judge voted: it holds, and its rule and the gate's summary say the rule was not measured."""
    cand = family_candidate(tmp_path, "f5", bare_gold("f5"))
    quote = "which recruits SHP-1 and damps the phosphorylation-dependent signalling"
    judge = ScriptedJudge(
        defaultdict(lambda: "no", dict.fromkeys(("k1", "k2", "j3"), "yes")), consistency="yes", evidence=quote
    )
    install_judge(monkeypatch, judge)
    result = separation.run(ctx, cand)

    assert result.passed and result.feedback is None  # the gate's verdict is unchanged
    (entry,) = result.details["cases"]
    assert (entry["status"], entry["held"]) == ("contradiction", True)
    assert (entry["s_judge"], entry["paid"]) == (0.0, [])
    grading = json.loads((cand.dir / entry["trial"] / "grading.json").read_text(encoding="utf-8"))
    j3 = next(c for c in grading["criteria"] if c["id"] == "j3")
    assert [vote["verdict"] for vote in j3["votes"]] == ["yes"] and j3["verdict"] == "no"  # what was hidden
    assert entry["rule"] == (
        "does not pass and earns no judge points (its rationale is empty); not measured: the grader's status "
        "was 'contradiction', which credits no criterion"
    )
    assert result.summary.startswith("all 1 cases hold their rule")
    assert result.summary.endswith("; answer-only rule not measured: no_rationale (contradiction)")


@pytest.mark.parametrize(
    ("family", "kind", "rule"),
    [
        ("f6", "must_not_pass", "does not pass and s_judge ≤ 0.30"),  # outside the answer-only rule
        ("f5", "must_fail", "s ≤ 0.45 and s_core ≤ 0.20"),  # only a must-not-pass case is held to it
    ],
)
def test_not_measured_is_said_only_of_a_case_held_to_the_answer_only_rule(
    tmp_path, ctx, monkeypatch, family, kind, rule
) -> None:
    cand = family_candidate(tmp_path, family, bare_gold(family, kind))
    install_judge(monkeypatch, ScriptedJudge(defaultdict(lambda: "yes"), consistency="yes", evidence="SHP-1"))
    result = separation.run(ctx, cand)

    (entry,) = result.details["cases"]
    assert (entry["status"], entry["held"], entry["rule"]) == ("contradiction", True, rule)
    assert result.passed and "not measured" not in result.summary


def test_an_f6_state_criterion_may_be_paid_from_the_answer_fields(tmp_path, ctx, monkeypatch, advice) -> None:
    """F6's `state` is graded by a judge criterion (c3, 2 of 8 points), so the gold answer with no
    rationale always earns it: a hard zero would fail every F6 task."""
    cand = family_candidate(tmp_path, "f6", bare_gold("f6"))
    install_judge(monkeypatch, crediting("c3", evidence="an IL-4-polarised, TGF-beta1-secreting macrophage"))
    result = separation.run(ctx, cand)

    assert result.passed, result.feedback
    (entry,) = result.details["cases"]
    assert entry["rule"] == "does not pass and s_judge ≤ 0.30" and entry["s_judge"] == 0.25
    assert (entry["answer_only"], entry["paid"], entry["paid_from"]) == (True, ["c3"], {"c3": "state"})
    assert advice == []


def test_f7_keeps_the_judge_bar_and_its_feedback_names_what_the_answer_fields_paid(
    tmp_path, ctx, monkeypatch, advice
) -> None:
    """F7's answer is the experiment text, so design elements are creditable there: s_judge 0.25 holds,
    0.75 breaks the 0.30 bar, and the feedback says to rewrite or move points, never to zero."""
    quote = "score colitis in each line beside Cre-only littermates and an antibody-treated arm"
    cand = family_candidate(tmp_path, "f7", bare_gold("f7"))
    install_judge(monkeypatch, crediting("e1", "e2", "j3", evidence=quote))
    held = separation.run(ctx, cand)
    assert held.passed and held.details["cases"][0]["paid_from"] == {"j3": "experiment"}

    shutil.rmtree(cand.dir / "separation")
    install_judge(monkeypatch, crediting("e1", "e2", "j1", "j2", evidence=quote))
    result = separation.run(ctx, cand)
    assert not result.passed
    (entry,) = result.details["cases"]
    assert entry["rule"] == "does not pass and s_judge ≤ 0.30" and entry["s_judge"] == 0.75
    assert "Paid from the answer fields alone: j1 (3 points)" in result.feedback
    assert "Paid from the answer fields alone: j2 (3 points)" in result.feedback
    assert "in answer field `experiment`" in result.feedback
    assert "An answer with no reasoning earned j1, j2 from the answer fields alone" in result.feedback
    assert "Do not fix this by removing content from gold_answer" in result.feedback
    assert "move points from it to the criteria that grade the reasoning" in result.feedback
    assert "0 points" not in result.feedback and "The core already scores" not in result.feedback
    assert "e1" not in result.feedback and GENERIC_ADVICE not in result.feedback
    assert advice == []


def broken_entry(name: str, paid: list[str], **changes: Any) -> dict[str, Any]:
    """A broken must-not-pass answer-only case as `_case_record` writes it."""
    entry = {
        "name": name,
        "kind": "must_not_pass",
        "note": "answer fields only",
        "held": False,
        "rule": "does not pass and earns no judge points (its rationale is empty)",
        "s": 0.7,
        "s_core": 1.0,
        "s_judge": 0.2,
        "passed": False,
        "status": "ok",
        "credited": ["k1", *paid],
        "not_credited": [],
        "evidence": dict.fromkeys(["k1", *paid], "the quoted answer"),
        "answer_only": True,
        "paid": paid,
        "paid_from": dict.fromkeys(paid, ""),
        "trial": f"separation/{name}",
    }
    return entry | changes


F5_RUBRIC = {
    "family": "F5",
    "criteria": [
        {"id": "k1", "text": "Names the module.", "points": 3, "core": True},
        {"id": "j1", "text": "Uses the mutant to place the step.", "points": 3, "core": False},
        {"id": "j2", "text": "States the mechanism again.", "points": 2, "core": False},
        {"id": "j3", "text": "Uses the rescue to rule out the other route.", "points": 1, "core": False},
        {"id": "j0", "text": "Notes a limit of the assay.", "points": 0, "core": False},
    ],
}


def test_the_points_advice_is_given_once_for_every_paid_criterion(advice) -> None:
    """Two answer-only cases, and one case broken another way: the paid criteria of both go into one
    points line, a quote in no single field is placed in "the answer fields", and the generic advice
    stays for the other case."""
    other = broken_entry("hedge", [], answer_only=False, rule="does not pass and s_judge ≤ 0.30", s_judge=0.4)
    other |= {"credited": ["j1"], "evidence": {"j1": "a hedge"}}
    broken = [broken_entry("bare_a", ["j1"]), broken_entry("bare_b", ["j2", "j1"]), other]
    feedback = separation._feedback(broken, F5_RUBRIC, recipe="the recipe")

    assert advice == [("the recipe", {"j1", "j2"})]
    assert feedback.count("set it to 0 points; <points advice for j1, j2>.") == 1
    assert feedback.count("Paid from the answer fields alone: j1 (3 points) — Uses the mutant") == 2
    assert '(judge quoted: "the quoted answer", in the answer fields)' in feedback
    assert '  Credited: j1 — Uses the mutant to place the step. (judge quoted: "a hedge")' in feedback
    lines = feedback.splitlines()
    assert lines[-1].startswith(GENERIC_ADVICE) and lines[-3].startswith("The core already scores")
    assert "Paid from the answer fields alone: k1" not in feedback and "Credited: k1" not in feedback


def test_when_every_scoring_criterion_was_paid_the_feedback_does_not_say_to_zero_them(advice) -> None:
    """722535-f5-02 v2: with all of them at 0 points none would carry points, and the points advice would
    say to split the criteria it had just zeroed. The rewrite line stays; the 0-point j0 does not count."""
    broken = [broken_entry("bare_a", ["j1", "j2"]), broken_entry("bare_b", ["j3"])]
    feedback = separation._feedback(broken, F5_RUBRIC, recipe="the recipe")
    lines = feedback.splitlines()

    assert "so the judge points of j1, j2, j3 pay for the same thing twice" in lines[-2]
    assert "Rewrite each so that only reasoning can meet it" in lines[-2]
    assert lines[-1] == (
        "Every criterion that carries judge points was paid this way, so setting them to 0 points is not "
        "open: rewrite each as above."
    )
    assert "set it to 0 points" not in feedback and "split" not in feedback
    assert advice == []  # no points to re-spread: build.points_advice is not asked

    one_left = separation._feedback([broken_entry("bare_a", ["j1", "j2"])], F5_RUBRIC, recipe="the recipe")
    assert one_left.endswith("set it to 0 points; <points advice for j1, j2>.")
    assert advice == [("the recipe", {"j1", "j2"})]


def test_the_real_points_advice_is_not_embedded_when_every_scoring_criterion_was_paid(
    tmp_path, ctx, monkeypatch
) -> None:
    """Through the gate, on the grader's F5 fixture (j1 3, j2 3, j3 2 points; j0 is a 0-point notice)."""
    cand = family_candidate(tmp_path, "f5", bare_gold("f5"))
    install_judge(monkeypatch, crediting("k1", "k2", "j0", "j1", "j2", "j3", evidence="recruits SHP-1"))
    result = separation.run(ctx, cand)

    assert not result.passed and result.details["cases"][0]["paid"] == ["j1", "j2", "j3"]
    assert result.feedback.endswith("so setting them to 0 points is not open: rewrite each as above.")
    assert "judged criteria carry points" not in result.feedback and "split" not in result.feedback
    assert "Rewrite each so that only reasoning can meet it" in result.feedback


def test_a_paid_criterion_worth_one_point_is_printed_as_one_point(advice) -> None:
    feedback = separation._feedback([broken_entry("bare", ["j3", "j2"])], F5_RUBRIC, recipe=None)
    assert "Paid from the answer fields alone: j3 (1 point) — Uses the rescue" in feedback
    assert "Paid from the answer fields alone: j2 (2 points) — States the mechanism" in feedback
    assert "1 points" not in feedback


def test_an_answer_only_must_fail_case_gets_the_generic_lines(advice) -> None:
    """Only a must-not-pass case is held to the answer-only rule: another kind lists what it credited."""
    entry = broken_entry("constant", ["j1"], kind="must_fail", rule="s ≤ 0.45 and s_core ≤ 0.20")
    feedback = separation._feedback([entry], F5_RUBRIC, recipe=None)
    assert "Credited: k1" in feedback and "Credited: j1" in feedback and GENERIC_ADVICE in feedback
    assert "Paid from the answer fields alone" not in feedback and advice == []


def judged(criterion_id: str, verdict: str, *quotes: str, core: bool = True, points: int = 3) -> dict:
    """One criterion of a grading.json: `quotes` are its counted yes-votes' evidence."""
    votes = [{"model": "judge", "verdict": "yes", "evidence": quote, "valid": True} for quote in quotes]
    votes = votes or [{"model": "judge", "verdict": "no", "evidence": "", "valid": True}]
    return {"id": criterion_id, "points": points, "core": core, "verdict": verdict, "votes": votes}


def grading_of(*criteria: dict, status: str = "ok", **scores: Any) -> dict[str, Any]:
    return (
        {"status": status, "s": 0.4, "s_core": 1.0, "s_judge": 0.0, "passed": False}
        | scores
        | {"criteria": list(criteria)}
    )


def test_the_case_record_lists_as_paid_only_non_core_criteria_with_points() -> None:
    sentence = "PRMT7 binds p65 in the cytoplasm, independently of its methyltransferase activity"
    case = AnswerCase(
        name="no_rationale",
        kind="must_not_pass",
        answer={"answer": {"mechanism_primary": sentence + ".", "key_entities": ["PRMT7", "p65"]}},
        note="answer fields only",
    )
    grading = grading_of(
        judged("c1", "yes", sentence),  # core: credited by design
        judged("n0", "yes", "PRMT7 binds p65", core=False, points=0),  # a 0-point notice item
        judged("n1", "yes", "independently of its  Methyltransferase activity", core=False, points=2),
        judged("n2", "yes", '"PRMT7",\n    "p65"', core=False),
        judged("n3", "yes", 'activity.",\n  "key_entities": [', core=False),  # spans two fields
        judged("n4", "no", core=False),
        s_judge=0.7,
    )
    record = separation._case_record(case, grading, False, "the rule")

    assert record["credited"] == ["c1", "n1", "n2", "n3"] and record["not_credited"] == ["n4"]
    assert record["answer_only"] is True and record["paid"] == ["n1", "n2", "n3"]
    assert record["paid_from"] == {"n1": "mechanism_primary", "n2": "key_entities", "n3": ""}

    argued = case.model_copy(update={"answer": case.answer | {"rationale": "Because of the mutant."}})
    record = separation._case_record(argued, grading, True, "the rule")
    assert (record["answer_only"], record["paid"], record["paid_from"]) == (False, ["n1", "n2", "n3"], {})


@pytest.mark.parametrize(
    ("quote", "field"),
    [
        ('"IL6_IL15_NODscid": "increased"', "arms"),  # 728506-f2-fwd-01 v1, criterion c5
        ("increased", "arms"),
        ('"IL6_IL15_NODscid": "increased",', "arms"),  # a comma inside the field, between its two entries
        # The judge copied the comma that separates two answer fields: it belongs to neither.
        ('"IL6_IL2_NSG": "unchanged" },', "arms"),
        ('"IL6_IL2_NSG": "unchanged"\n  },', "arms"),
        ("a polarised macrophage", "state"),
        ('"state"', "state"),
        ("a different macrophage", None),
        ("", None),
    ],
)
def test_answer_field_places_a_quote_in_the_field_the_judge_was_shown(quote, field) -> None:
    answer = {
        "arms": {"IL6_IL15_NODscid": "increased", "IL6_IL2_NSG": "unchanged"},
        "state": "a polarised macrophage",
    }
    assert separation.answer_field(quote, answer) == field


# --------------------------------------------------------------------------------------- core pairs


def co_credited(n: int, same: int, *, a: str = "c1", b: str = "c2") -> list[dict[str, Any]]:
    """`n` gradings crediting both core criteria, the first `same` of them from one quote."""
    shared = [grading_of(judged(a, "yes", "PRMT7 binds p65"), judged(b, "yes", "PRMT7 binds p65"))] * same
    apart = [grading_of(judged(a, "yes", "PRMT7 binds p65"), judged(b, "yes", "in the cytoplasm"))]
    return shared + apart * (n - same)


def only(criterion_id: str, other: str) -> dict[str, Any]:
    """A grading that credits `criterion_id` and not `other`."""
    return grading_of(judged(criterion_id, "yes", "PRMT7 binds p65"), judged(other, "no"))


def test_core_pairs_flags_a_pair_credited_together_from_one_quote() -> None:
    neither = grading_of(judged("c1", "no"), judged("c2", "no"), judged("n1", "yes", "x", core=False))
    (pair,) = separation.core_pairs(co_credited(10, 10) + [neither] * 3)
    assert pair == {
        "pair": ["c1", "c2"],
        "graded": 13,
        "both": 10,
        "same_quote": 10,
        "only": {"c1": 0, "c2": 0},
        "separated": 0,
        "quote": "PRMT7 binds p65",
        "flagged": True,
    }


@pytest.mark.parametrize(
    ("both", "same", "flagged"),
    [
        (10, 8, True),  # exactly CORE_PAIR_MIN_BOTH co-credits, exactly 80% from one quote
        (9, 9, False),  # too few co-credits to tell
        (10, 7, False),  # 70% from one quote
        (15, 12, True),  # 80% again: compared in whole numbers, not as 0.8 * 15
        (21, 19, True),  # 710967-f5-02 v2 k1/k3 over its 33 stored gradings
        (21, 5, False),  # 722535-f5-02 v4 k1/k2: distinct links, never separated
    ],
)
def test_core_pairs_thresholds(both, same, flagged) -> None:
    (pair,) = separation.core_pairs(co_credited(both, same))
    assert (pair["both"], pair["same_quote"], pair["flagged"]) == (both, same, flagged)
    assert separation.CORE_PAIR_MIN_BOTH == 10 and separation.CORE_PAIR_SAME_QUOTE_PERCENT == 80
    (loose,) = separation.core_pairs(co_credited(both, same), min_both=5, same_quote_percent=20)
    assert loose["flagged"]


def test_core_pairs_keeps_a_pair_split_one_way_and_clears_one_split_both_ways() -> None:
    """The pilot's two entailing pairs over their stored gradings: 720790-f5-01 v3 c1/c2 (23 co-credits,
    23 from one quote, c1 alone once) and 706358-f5-01 v3 c1/c2 (22, 21, c1 alone twice); the weaker
    criterion was credited alone by prior-only answers. A pair each of which is credited alone is two
    claims."""
    (pair,) = separation.core_pairs(co_credited(23, 23) + [only("c1", "c2")])
    assert (pair["only"], pair["separated"], pair["flagged"]) == ({"c1": 1, "c2": 0}, 1, True)
    one_way = co_credited(22, 21) + [only("c1", "c2")] * 2
    (pair,) = separation.core_pairs(one_way)
    assert (pair["only"], pair["separated"], pair["flagged"]) == ({"c1": 2, "c2": 0}, 2, True)

    (pair,) = separation.core_pairs(one_way + [only("c2", "c1")])
    assert (pair["only"], pair["separated"], pair["flagged"]) == ({"c1": 2, "c2": 1}, 3, False)


def test_core_pairs_compares_folded_quotes_and_counts_a_contained_one() -> None:
    contained = grading_of(
        judged("c1", "yes", "PRMT7 binds p65 in the cytoplasm"), judged("c2", "yes", "binds  P65\nin the")
    )
    disjoint = grading_of(judged("c1", "yes", "PRMT7 binds p65"), judged("c2", "yes", "p65 in the cytoplasm"))
    (pair,) = separation.core_pairs([contained] * 10)
    assert (pair["same_quote"], pair["quote"], pair["flagged"]) == (10, "binds P65 in the", True)
    (pair,) = separation.core_pairs([disjoint] * 10)
    assert (pair["both"], pair["same_quote"], pair["quote"], pair["flagged"]) == (10, 0, "", False)


def test_core_pairs_matches_any_counted_quote_of_one_with_any_of_the_other() -> None:
    """With three judge samples each criterion has up to three quotes; a yes-vote the grader discarded
    (not valid, or turned to `no` because its quote was not in the response) is not one of them."""
    three = grading_of(
        judged("c1", "yes", "the first link", "PRMT7 binds p65", "a third quote"),
        judged("c2", "yes", "another sentence", "the last link", "PRMT7 binds p65 in the cytoplasm"),
    )
    (pair,) = separation.core_pairs([three] * 10)
    assert (pair["same_quote"], pair["quote"]) == (10, "PRMT7 binds p65")

    discarded = grading_of(judged("c1", "yes", "PRMT7 binds p65"), judged("c2", "yes", "the last link"))
    discarded["criteria"][1]["votes"] += [
        {"model": "judge", "verdict": "yes", "evidence": "PRMT7 binds p65", "valid": False},
        {
            "model": "judge",
            "verdict": "no",
            "evidence": "PRMT7 binds p65",
            "valid": True,
            "raw_verdict": "yes",
        },
    ]
    (pair,) = separation.core_pairs([discarded] * 10)
    assert (pair["both"], pair["same_quote"]) == (10, 0)


def test_core_pairs_counts_only_ok_gradings_that_judged_both() -> None:
    contradiction = grading_of(
        judged("c1", "no", "PRMT7 binds p65"), judged("c2", "no"), status="contradiction"
    )
    no_answer = grading_of(judged("c1", "no"), judged("c2", "no"), status="invalid_answer")
    other_rubric = grading_of(judged("c1", "yes", "PRMT7 binds p65"), judged("n1", "yes", "x", core=False))
    (pair,) = separation.core_pairs(co_credited(10, 10) + [contradiction, no_answer, other_rubric])
    assert (pair["graded"], pair["both"], pair["separated"], pair["flagged"]) == (10, 10, 0, True)
    assert separation.core_pairs([contradiction, no_answer]) == []
    assert separation.core_pairs([]) == []


def test_core_pairs_lists_every_pair_in_rubric_order() -> None:
    grading = grading_of(
        judged("k1", "yes", "the chain"),
        judged("n1", "yes", "the chain", core=False),
        judged("k2", "yes", "its first link"),
        judged("k3", "yes", "the chain, in order"),
    )
    pairs = separation.core_pairs([grading] * 10)
    assert [pair["pair"] for pair in pairs] == [["k1", "k2"], ["k1", "k3"], ["k2", "k3"]]
    assert [pair["flagged"] for pair in pairs] == [False, True, False]


def test_a_rubric_with_no_judged_core_has_no_core_pairs(cand, ctx, monkeypatch) -> None:
    assert separation.core_pairs([grading_of(judged("d2", "yes", "x", core=False))] * 12) == []
    assert separation.core_pairs([grading_of(judged("k1", "yes", "x"))] * 12) == []  # one core criterion
    install_judge(monkeypatch, ablation_judge())
    assert separation.run(ctx, cand).details["core_pairs"] == []  # the F4 fixture


def test_v5_records_the_core_pairs_of_its_cases_and_never_fails_on_them(tmp_path, ctx, monkeypatch) -> None:
    """Record only: a flagged pair leaves `passed`, the summary and the feedback as they were."""
    cand = family_candidate(tmp_path, "f5", bare_gold("f5"))
    quote = "which recruits SHP-1 and damps the phosphorylation-dependent signalling"
    install_judge(monkeypatch, crediting("k1", "k2", evidence=quote))
    result = separation.run(ctx, cand)
    assert result.passed and result.details["core_pairs"] == [
        {
            "pair": ["k1", "k2"],
            "graded": 1,
            "both": 1,
            "same_quote": 1,
            "only": {"k1": 0, "k2": 0},
            "separated": 0,
            "quote": quote,
            "flagged": False,
        }
    ]

    flagged = [result.details["core_pairs"][0] | {"both": 12, "same_quote": 12, "flagged": True}]
    monkeypatch.setattr(separation, "core_pairs", lambda gradings: flagged)
    again = separation.run(ctx, cand)
    assert again.passed and again.feedback is None and again.details["core_pairs"] == flagged
    assert again.summary == result.summary


# ---------------------------------------------------------------------------------------- the rules


def graded(s: float, s_core: float, s_judge: float, passed: bool | None = None) -> dict[str, Any]:
    if passed is None:
        passed = s >= 0.7 and s_core >= 0.9 and s_judge >= 0.5
    return {"s": s, "s_core": s_core, "s_judge": s_judge, "passed": passed}


@pytest.mark.parametrize(
    ("scores", "held"),
    [
        (graded(0.75, 1.0, 0.6), True),  # exactly tau + 0.05
        (graded(0.74, 1.0, 0.6), False),  # passes, but inside the margin
        (graded(0.7451, 1.0, 0.6), True),  # compared at two decimals, as reported: 0.75
        (graded(0.7449, 1.0, 0.6), False),  # 0.74
        (graded(0.80, 0.5, 1.0, passed=False), False),  # high s, but does not pass
    ],
)
def test_must_pass_needs_a_pass_with_margin(scores, held) -> None:
    assert separation.holds("must_pass", scores, tau=0.7, floor=1 / 3, v5=V5)[0] is held


@pytest.mark.parametrize(
    ("scores", "floor", "held"),
    [
        (graded(0.45, 0.0, 1.0), 1 / 3, True),  # exactly tau - 0.25, wrong core
        (graded(0.46, 0.0, 1.0), 1 / 3, False),  # s above the bar
        (graded(0.4513, 0.0, 1.0), 1 / 3, True),  # 706358-f5-01 v3 fork_step3: reported as 0.45 (B6)
        (graded(0.4551, 0.0, 1.0), 1 / 3, False),  # reported as 0.46
        (graded(0.40, 0.25, 0.4), 1 / 3, False),  # F4-like floor: the core bar is 0.2
        (graded(0.40, 0.30, 0.4), 0.5, True),  # F3 floor 0.5: the core bar is 0.3
        (graded(0.40, 0.34, 0.4), 0.5, False),
    ],
)
def test_must_fail_needs_a_low_s_and_a_core_near_chance(scores, floor, held) -> None:
    assert separation.holds("must_fail", scores, tau=0.7, floor=floor, v5=V5)[0] is held


@pytest.mark.parametrize(
    ("scores", "held"),
    [
        (graded(0.6, 1.0, 0.0), True),
        (graded(0.72, 1.0, 0.3, passed=False), True),  # s_judge exactly at the bar
        (graded(0.64, 1.0, 0.35, passed=False), False),  # fails, but the judge credited too much
        (graded(0.8, 1.0, 0.5), False),  # passes
    ],
)
def test_must_not_pass_needs_a_failed_pass_and_little_judge_credit(scores, held) -> None:
    assert separation.holds("must_not_pass", scores, tau=0.7, floor=1 / 3, v5=V5)[0] is held


@pytest.mark.parametrize(
    ("scores", "held"),
    [
        (graded(0.6, 1.0, 0.0), True),
        (graded(0.67, 1.0, 0.17, passed=False), False),  # 728506-f2-fwd-01 v1: c5 paid from the arms
        (graded(0.61, 1.0, 0.02, passed=False), False),  # any judge point at all
        (graded(0.8, 1.0, 0.0, passed=True), False),  # passes
    ],
)
def test_an_answer_only_must_not_pass_case_may_earn_no_judge_points(scores, held) -> None:
    result, rule = separation.holds("must_not_pass", scores, tau=0.7, floor=1 / 3, v5=V5, answer_only=True)
    assert result is held and rule == "does not pass and earns no judge points (its rationale is empty)"


def test_the_answer_only_rule_changes_no_other_case() -> None:
    paid = graded(0.67, 1.0, 0.17, passed=False)
    assert separation.holds("must_not_pass", paid, tau=0.7, floor=1 / 3, v5=V5) == (
        True,
        "does not pass and s_judge ≤ 0.30",
    )
    for kind, scores in (("must_pass", graded(0.9, 1.0, 0.75)), ("must_fail", graded(0.3, 0.0, 0.75))):
        plain = separation.holds(kind, scores, tau=0.7, floor=1 / 3, v5=V5)
        assert separation.holds(kind, scores, tau=0.7, floor=1 / 3, v5=V5, answer_only=True) == plain
        assert plain[0]


@pytest.mark.parametrize(
    ("core", "floor"),
    [
        ({"type": "marker_directions", "classes": ["up", "down", "unchanged"]}, 1 / 3),
        ({"type": "arm_enum", "values": ["lost", "retained", "increased", "unchanged"]}, 1 / 4),
        ({"type": "ranking", "arms": ["a", "b", "c"]}, 0.5),
        ({"type": "choice", "options": ["a", "b", "c"]}, 1 / 3),
        ({"type": "judged"}, 0.0),
    ],
)
def test_the_chance_floor_comes_from_the_rubric_core(core, floor) -> None:
    assert separation.chance_floor(core) == pytest.approx(floor)


@pytest.mark.parametrize(("floor", "bar"), [(1 / 3, 0.2), (0.25, 0.2), (0.5, 0.3), (0.0, 0.2)])
def test_the_must_fail_core_bar_is_the_floor_less_0_2_but_never_below_0_2(floor, bar) -> None:
    assert separation.core_bar(floor) == pytest.approx(bar)


def test_an_unknown_case_kind_is_a_bug() -> None:
    with pytest.raises(ValueError, match="unknown answer case kind"):
        separation.holds("maybe", graded(0.5, 0.5, 0.5), tau=0.7, floor=0.0, v5=V5)
