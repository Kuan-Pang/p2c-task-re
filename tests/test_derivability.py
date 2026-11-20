"""V3 derivability (gates/derivability.py; docs/pipeline.md §3 row V3).

The hand-built F4 example passes when the checkers answer faithfully: its three K-premises are rated general
biology 3/3 and every checker picks the recipe's claim at each of its three DPs. Each failure is then made
by one crafted defect: a K-premise that leaks a withheld term (no vote is spent on it), a K-premise a checker
rates false or two rate study-specific (one study-specific dissent passes: yield plan B4), a DP the checkers
resolve the wrong way. A term question.md already shows is no leak (C5). The A/B order is a seeded shuffle,
and no checker sees the gold, a later step, or which option is the recipe's.
"""

from __future__ import annotations

import json
import re

import pytest
from m1_helpers import TASK_ID, fake_context, fixture_candidate, fixture_recipe, reply

from p2c_task_re.context import StageError
from p2c_task_re.gates import derivability
from p2c_task_re.records import Candidate, KPremise

TAG = f"{TASK_ID}/v1/V3"
OPTION = re.compile(r"^(A|B): (.*)$", re.MULTILINE)


def option_letter(user: str, wanted: set[str]) -> str:
    """The letter (A or B) whose text is one of `wanted`."""
    options = dict(OPTION.findall(user))
    [letter] = [letter for letter, text in options.items() if text in wanted]
    return letter


class Checker:
    """A scripted checker: rates K-premises `general` unless told otherwise, and picks the recipe's claim at
    each DP except in the samples `wrong` lists as (step, sample index)."""

    def __init__(
        self, *, k_verdicts: dict[str, str] | None = None, wrong: set[tuple[int, int]] = frozenset()
    ):
        recipe = fixture_recipe()
        self.claims = {step.claim: step.n for step in recipe.steps}
        self.alternatives = {step.wrong_alternative: step.n for step in recipe.steps if step.is_dp}
        self.k_verdicts = k_verdicts or {}
        self.wrong = wrong
        self.calls: list[dict] = []
        self.fork_samples: dict[int, int] = {}

    def __call__(self, role, spec, user, system, schema):
        assert role == "checker"
        self.calls.append({"model": spec.model, "user": user, "system": system, "schema": schema})
        if "choice" in schema["properties"]:
            step = self.claims[
                next(text for text in dict(OPTION.findall(user)).values() if text in self.claims)
            ]
            sample = self.fork_samples.get(step, 0)
            self.fork_samples[step] = sample + 1
            pool = self.alternatives if (step, sample) in self.wrong else self.claims
            return json.dumps(
                {"choice": option_letter(user, set(pool)), "reason": f"evidence for step {step}"}
            )
        statement = user.split("STATEMENT\n", 1)[1].split("\n\n", 1)[0]
        verdict = self.k_verdicts.get(f"{spec.model}:{statement}", "general")
        return json.dumps({"verdict": verdict, "reason": f"{verdict} in my view"})


def with_k_premise(cand: Candidate, k_id: str, text: str) -> Candidate:
    recipe = cand.recipe.model_copy(deep=True)
    recipe.k_premises = [KPremise(id=k.id, text=text if k.id == k_id else k.text) for k in recipe.k_premises]
    return cand.model_copy(update={"recipe": recipe})


# -------------------------------------------------------------------------------------- the gate


def test_the_hand_built_example_passes_with_faithful_checkers(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))

    assert result.gate == "V3"
    assert result.passed, result.feedback
    assert result.feedback is None and not result.fatal
    assert (
        result.summary == "K-premises 3/3 pass; DPs 3/3 pass (claim picks step 1 6/6, step 2 6/6, step 3 6/6)"
    )
    assert len(checker.calls) == 3 * 3 + 3 * 6
    assert result.cost_usd == pytest.approx(ctx.ledger.spent(tag=TAG)) and result.cost_usd > 0
    assert [fork["step"] for fork in result.details["forks"]] == [1, 2, 3]


def test_the_votes_follow_the_roster_rule(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))

    [k1, *_] = result.details["k_premises"]
    assert [vote["model"] for vote in k1["votes"]] == ["gpt-6.1-sol", "claude-sonnet-5-5", "gpt-6.1-sol"]
    fork = result.details["forks"][0]
    assert [vote["model"] for vote in fork["votes"]] == ["gpt-6.1-sol"] * 3 + ["claude-sonnet-5-5"] * 3


LEAKY_K3 = "Deleting Prmt7 in activated T cells raises the CD8+ fraction to about 44.7%."  # f06's figure


def test_a_k_premise_that_leaks_a_withheld_term_fails_without_votes(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, with_k_premise(fixture_candidate(tmp_path), "K3", LEAKY_K3))

    assert not result.passed and not result.fatal
    k3 = result.details["k_premises"][2]
    assert k3["leaked_terms"] == {"f06": ["44.7%"]} and k3["votes"] == []
    assert len(checker.calls) == 2 * 3 + 3 * 6
    assert result.feedback.startswith("V3 derivability:\n- K-premise K3")
    assert "uses '44.7%' from withheld fact f06" in result.feedback


def test_a_term_question_md_already_shows_is_not_a_leak(tmp_path, monkeypatch) -> None:
    cand = with_k_premise(fixture_candidate(tmp_path), "K3", LEAKY_K3)
    question = cand.dir / "tests" / "question.md"
    question.write_text(question.read_text(encoding="utf-8") + "\nA control culture reached 44.7%.\n")
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, cand)

    k3 = result.details["k_premises"][2]
    assert k3["leaked_terms"] == {} and len(k3["votes"]) == 3 and k3["passed"]


def test_a_k_premise_one_checker_rejects_fails_with_its_reason(tmp_path, monkeypatch) -> None:
    k3 = fixture_recipe().k_premises[2].text
    checker = Checker(k_verdicts={f"claude-sonnet-5-5:{k3}": "false"})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))

    assert not result.passed
    assert result.summary.startswith("K-premises 2/3 pass; DPs 3/3 pass")
    assert "1 of 3 closed-book checkers did not rate it true in general biology" in result.feedback
    assert "claude-sonnet-5-5 (false): false in my view" in result.feedback


def test_one_study_specific_dissent_passes_a_k_premise(tmp_path, monkeypatch) -> None:
    k3 = fixture_recipe().k_premises[2].text  # 710967-f2-bwd-02 v4 K3: general, general, study_specific
    checker = Checker(k_verdicts={f"claude-sonnet-5-5:{k3}": "study_specific"})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))

    assert result.passed, result.feedback
    assert [vote["verdict"] for vote in result.details["k_premises"][2]["votes"]] == [
        "general",
        "study_specific",
        "general",
    ]


@pytest.mark.parametrize(
    ("verdicts", "holds"),
    [
        (["general", "general", "general"], True),
        (["general", "study_specific", "general"], True),
        (["general", "false", "general"], False),  # a false vote is never outvoted
        (["study_specific", "general", "study_specific"], False),
        ([], False),
    ],
)
def test_the_k_premise_rule_is_two_general_and_no_false(verdicts, holds) -> None:
    assert derivability.k_premise_holds(verdicts) is holds


def test_a_dp_the_checkers_resolve_the_wrong_way_fails(tmp_path, monkeypatch) -> None:
    checker = Checker(wrong={(2, 0), (2, 4)})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))

    assert not result.passed
    fork = result.details["forks"][1]
    assert (fork["picks"], fork["samples"], fork["passed"]) == (4, 6, False)
    assert "- DP step 2 (" in result.feedback
    assert "chose this claim in 4 of 6 samples (5 needed)" in result.feedback
    assert "gpt-6.1-sol: evidence for step 2; claude-sonnet-5-5: evidence for step 2" in result.feedback


def test_five_of_six_picks_is_enough(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Checker(wrong={(3, 5)}))
    result = derivability.run(ctx, fixture_candidate(tmp_path))
    assert result.passed
    assert result.details["forks"][2]["picks"] == 5


def test_every_failure_is_reported_at_once(tmp_path, monkeypatch) -> None:
    k1 = fixture_recipe().k_premises[0].text
    checker = Checker(k_verdicts={f"gpt-6.1-sol:{k1}": "study_specific"}, wrong={(1, n) for n in range(6)})
    ctx = fake_context(tmp_path, monkeypatch, checker)
    result = derivability.run(ctx, fixture_candidate(tmp_path))
    assert result.feedback.count("\n- ") == 2
    assert "- K-premise K1" in result.feedback and "- DP step 1" in result.feedback


# --------------------------------------------------------------------------- what checkers see


def test_a_fork_prompt_shows_the_question_and_earlier_claims_only(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = fixture_candidate(tmp_path)
    derivability.run(ctx, cand)
    steps = cand.recipe.steps
    question = (cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip()
    forks = [call["user"] for call in checker.calls if "choice" in call["schema"]["properties"]]

    step1, step3 = forks[0], forks[-1]
    assert question in step1 and "(none yet: this is the first step)" in step1
    assert f"1. {steps[0].claim}\n2. {steps[1].claim}" in step3
    assert steps[3].claim not in step3  # never a later step
    for prompt in forks:
        assert cand.recipe.gold_rationale not in prompt
        assert "wrong alternative" not in prompt.casefold() and "recipe" not in prompt.casefold()


def test_a_k_premise_prompt_is_the_sentence_alone(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = fixture_candidate(tmp_path)
    derivability.run(ctx, cand)
    k_calls = [call["user"] for call in checker.calls if "verdict" in call["schema"]["properties"]]

    assert len(k_calls) == 9
    assert k_calls[0].startswith(f"STATEMENT\n{cand.recipe.k_premises[0].text}\n\n")
    assert all("Background" not in prompt and "PRMT7" not in prompt for prompt in k_calls)


def test_votes_use_strict_schemas(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    derivability.run(ctx, fixture_candidate(tmp_path))
    schemas = {json.dumps(call["schema"], sort_keys=True) for call in checker.calls}
    assert len(schemas) == 2
    for call in checker.calls:
        assert call["schema"]["additionalProperties"] is False
        assert call["schema"]["required"] == list(call["schema"]["properties"])


# ------------------------------------------------------------------------------------ shuffling


def test_the_ab_order_is_a_seeded_shuffle(tmp_path, monkeypatch) -> None:
    orders = []
    for run in range(2):
        ctx = fake_context(tmp_path / str(run), monkeypatch, Checker())
        result = derivability.run(ctx, fixture_candidate(tmp_path / str(run)))
        orders.append([vote["claim_shown_as"] for fork in result.details["forks"] for vote in fork["votes"]])

    assert orders[0] == orders[1]  # the same on every rerun
    for fork in range(3):  # balanced within each step: three samples each way
        shown = orders[0][fork * 6 : (fork + 1) * 6]
        assert shown.count("A") == shown.count("B") == 3
        assert shown[0] != shown[1]  # by alternating
    flips = {derivability.claim_is_a(f"{TASK_ID}/v{n}/V3", 1, 0) for n in range(1, 30)}
    assert flips == {True, False}  # which position a step starts with follows the tag


# --------------------------------------------------------------------------------------- errors


def test_a_refused_vote_is_a_stage_error(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: reply("", refusal=True, refusal_category="bio"))
    with pytest.raises(StageError, match="refused a vote"):
        derivability.run(ctx, fixture_candidate(tmp_path))


def test_an_unusable_vote_is_a_stage_error(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: '{"verdict": "probably", "reason": "?"}')
    with pytest.raises(StageError, match="unusable vote"):
        derivability.run(ctx, fixture_candidate(tmp_path))


def test_a_recipe_without_k_premises_runs_only_the_forks(tmp_path, monkeypatch) -> None:
    checker = Checker()
    ctx = fake_context(tmp_path, monkeypatch, checker)
    cand = fixture_candidate(tmp_path)
    cand = cand.model_copy(update={"recipe": cand.recipe.model_copy(update={"k_premises": []})})
    result = derivability.run(ctx, cand)
    assert result.passed and len(checker.calls) == 18
    assert result.summary.startswith("K-premises 0/0 pass")
