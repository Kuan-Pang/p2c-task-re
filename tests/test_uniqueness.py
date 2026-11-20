"""V4 uniqueness (gates/uniqueness.py; docs/pipeline.md §3 row V4).

The hand-built F4 example, with the fixture attack's strongest alternative (the conditional knockout, argued
as well as it can be), passes when every blind vote prefers the gold. Then: one vote for the alternative asks
for a disambiguating constraint, two re-key, a gold preference held only by the generator's model does not
count, and the X/Y order is a seeded shuffle the voters cannot read the gold from. The constraint feedback
says a constraint is a revealed fact, never a clause of the Question, and when most votes abstain it says
the gold claims more than the Background settles.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
from m1_helpers import (
    PAPER_ID,
    TASK_ID,
    fake_context,
    fixture_attack,
    fixture_candidate,
    fixture_recipe,
    reply,
    write_attack,
)

from p2c_task_re.context import StageError
from p2c_task_re.gates import uniqueness

TAG = f"{TASK_ID}/v1/V4"
GPT, SONNET = "gpt-6.1-sol", "claude-sonnet-5-5"


class Voter:
    """Scripted checkers: the n-th vote prefers `prefs[n]` ("gold", "alt" or "neither")."""

    def __init__(self, *prefs: str):
        self.prefs = list(prefs)
        self.calls: list[dict] = []
        self.gold = fixture_recipe().gold_rationale.strip()

    def __call__(self, role, spec, user, system, schema):
        assert role == "checker"
        self.calls.append({"model": spec.model, "user": user, "schema": schema})
        want = self.prefs[len(self.calls) - 1]
        gold_letter = "X" if user.index(self.gold) < user.index("ANSWER Y") else "Y"
        pick = {"gold": gold_letter, "alt": "Y" if gold_letter == "X" else "X", "neither": "neither"}[want]
        return json.dumps({"preferred": pick, "reason": f"{want} is better supported"})


def candidate(tmp_path):
    cand = fixture_candidate(tmp_path)
    write_attack(cand)
    return cand


def test_the_hand_built_example_passes_when_every_vote_prefers_the_gold(tmp_path, monkeypatch) -> None:
    voter = Voter("gold", "gold", "gold")
    ctx = fake_context(tmp_path, monkeypatch, voter)
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert result.gate == "V4" and result.passed and result.feedback is None and not result.fatal
    assert [call["model"] for call in voter.calls] == [GPT, SONNET, GPT]
    assert result.details["split"] == {
        GPT: {"gold": 2, "alt": 0, "neither": 0},
        SONNET: {"gold": 1, "alt": 0, "neither": 0},
    }
    assert result.summary.startswith("3/3 votes prefer the gold, 0 the alternative")
    assert result.cost_usd == pytest.approx(ctx.ledger.spent(tag=TAG)) and result.cost_usd > 0


def test_one_vote_for_the_alternative_asks_for_a_constraint(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Voter("alt", "gold", "gold"))
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert not result.passed and not result.fatal
    assert result.details["verdict"] == "add the constraint that rules out the alternative, or accept it"
    assert result.feedback.startswith(
        "V4 uniqueness — add the constraint that rules out the alternative, or accept it."
    )
    assert 'strongest alternative answer: {"choice": "prmt7_cko"}' in result.feedback
    assert fixture_attack().alt_derivation.strip() in result.feedback
    assert f"  - {GPT} preferred alt: alt is better supported" in result.feedback
    # where the constraint goes: the second line, straight after the verdict
    assert result.feedback.splitlines()[1] == uniqueness.CONSTRAINT
    assert "never a clause of the Question that says what the answer must address" in result.feedback
    assert uniqueness.MOSTLY_NEITHER not in result.feedback  # one abstention of three is not most


def test_two_votes_for_the_alternative_re_key(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Voter("alt", "gold", "alt"))
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert not result.passed
    assert result.details["verdict"] == "re-key: the alternative is better supported"
    assert result.feedback.startswith("V4 uniqueness — re-key: the alternative is better supported.")
    assert "never a clause of the Question" not in result.feedback  # a re-key adds no constraint
    assert uniqueness.MOSTLY_NEITHER not in result.feedback
    assert result.feedback.splitlines()[1].startswith("The adversary's strongest alternative answer")


def test_one_abstention_does_not_fail_the_gold(tmp_path, monkeypatch) -> None:
    voter = Voter("gold", "gold", "neither")
    ctx = fake_context(tmp_path, monkeypatch, voter)
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert result.passed and len(voter.calls) == 3 and not result.details["tie_break"]
    assert result.summary.startswith("2/3 votes prefer the gold, 0 the alternative, 1 neither")


def test_two_abstentions_draw_one_tie_break_vote_that_can_pass_the_gold(tmp_path, monkeypatch) -> None:
    voter = Voter("neither", "gold", "neither", "gold")  # 706358-f1-fwd-01 v2: 1 gold, 2 neither
    ctx = fake_context(tmp_path, monkeypatch, voter)
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert result.passed and result.details["tie_break"]
    assert [call["model"] for call in voter.calls] == [GPT, SONNET, GPT, GPT]  # the next checker seat
    assert "(one tie-break vote)" in result.summary


@pytest.mark.parametrize("gold_at", [0, 1, 2])
def test_the_tie_break_shows_the_gold_opposite_the_one_gold_vote(tmp_path, monkeypatch, gold_at) -> None:
    """gpt's third seat replays its first slot, so a tie-break by slot alone could repeat
    the gold vote's own prompt; it is cast with the gold in the other slot, so the two counted gold votes
    never share a prompt (and a position bias cannot pass the gate)."""
    prefs = ["neither"] * 3
    prefs[gold_at] = "gold"
    ctx = fake_context(tmp_path, monkeypatch, Voter(*prefs, "gold"))
    result = uniqueness.run(ctx, candidate(tmp_path))

    votes = result.details["votes"]
    assert result.details["tie_break"] and len(votes) == 4
    assert votes[3]["model"] == GPT and votes[3]["gold_shown_as"] != votes[gold_at]["gold_shown_as"]
    assert result.passed


def test_a_tie_break_that_abstains_again_fails_without_re_keying(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Voter("neither", "gold", "neither", "neither"))
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert not result.passed and result.details["tie_break"]
    assert result.details["verdict"] == "add the constraint that rules out the alternative, or accept it"
    assert f"Only the generator's own model ({SONNET}) preferred the gold" in result.feedback
    assert "4 blind votes" in result.feedback and "re-key" not in result.feedback


@pytest.mark.parametrize("prefs", [("neither", "neither", "neither"), ("alt", "neither", "neither")])
def test_no_tie_break_is_drawn_when_one_more_gold_vote_cannot_pass(tmp_path, monkeypatch, prefs) -> None:
    voter = Voter(*prefs)
    ctx = fake_context(tmp_path, monkeypatch, voter)
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert not result.passed and len(voter.calls) == 3 and not result.details["tie_break"]
    assert result.details["verdict"].startswith("add the constraint")  # one alt vote does not re-key


@pytest.mark.parametrize(
    "prefs",
    [
        ("neither", "neither", "neither"),
        ("alt", "neither", "neither"),
        ("neither", "gold", "neither", "neither"),  # 722535-f5-02 v1: the tie-break abstains too
    ],
)
def test_mostly_neither_votes_say_the_gold_claims_more_than_the_background_settles(
    tmp_path, monkeypatch, prefs
) -> None:
    """When the voters found neither answer settled, "or accept it" gives the architect nothing to do: the
    feedback names the three things it can do, and still says where a revealed fact goes (13 of the
    pilot's 16 V4 failures)."""
    ctx = fake_context(tmp_path, monkeypatch, Voter(*prefs))
    result = uniqueness.run(ctx, candidate(tmp_path))

    assert not result.passed and not result.fatal
    assert result.details["verdict"] == "add the constraint that rules out the alternative, or accept it"
    lines = result.feedback.splitlines()
    assert lines[0] == "V4 uniqueness — add the constraint that rules out the alternative, or accept it."
    assert lines[1] == uniqueness.MOSTLY_NEITHER and lines[2] == uniqueness.CONSTRAINT
    assert lines[3].startswith("The adversary's strongest alternative answer")
    assert (
        "the gold claims more than the Background settles: reveal the fact that settles it, or narrow the "
        "gold and the core criteria to what is settled (hedge the rest), or withdraw"
    ) in result.feedback
    assert "never a clause of the Question" in result.feedback


@pytest.mark.parametrize(
    ("count", "mostly"),
    [
        ({"gold": 0, "alt": 0, "neither": 3}, True),
        ({"gold": 1, "alt": 0, "neither": 2}, True),
        ({"gold": 0, "alt": 1, "neither": 2}, True),
        ({"gold": 1, "alt": 0, "neither": 3}, True),  # after a tie-break
        ({"gold": 2, "alt": 0, "neither": 2}, False),  # exactly half is not most
        ({"gold": 2, "alt": 0, "neither": 1}, False),
        ({"gold": 1, "alt": 2, "neither": 0}, False),
        ({"gold": 3, "alt": 0, "neither": 0}, False),
    ],
)
def test_mostly_neither_is_more_than_half_of_the_votes(count, mostly) -> None:
    assert uniqueness.mostly_neither(count) is mostly


def test_a_gold_preference_held_only_by_the_generators_model_does_not_count(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Voter("gold", "gold", "gold"))
    cfg = ctx.cfg.model_copy(deep=True)
    cfg.models.roles.checker = [cfg.models.sonnet]
    result = uniqueness.run(dataclasses.replace(ctx, cfg=cfg), candidate(tmp_path))

    assert not result.passed
    assert result.details["split"] == {SONNET: {"gold": 3, "alt": 0, "neither": 0}}
    assert result.details["verdict"] == "add the constraint that rules out the alternative, or accept it"
    assert f"Only the generator's own model ({SONNET}) preferred the gold" in result.feedback
    assert uniqueness.CONSTRAINT in result.feedback and uniqueness.MOSTLY_NEITHER not in result.feedback


def test_the_votes_do_not_say_which_answer_is_the_gold(tmp_path, monkeypatch) -> None:
    voter = Voter("gold", "gold", "gold")
    ctx = fake_context(tmp_path, monkeypatch, voter)
    cand = candidate(tmp_path)
    result = uniqueness.run(ctx, cand)
    question = (cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip()

    for call in voter.calls:
        prompt = call["user"]
        assert question in prompt
        assert cand.recipe.gold_rationale in prompt and fixture_attack().alt_derivation in prompt
        assert "gold" not in prompt.casefold() and "adversary" not in prompt.casefold()
        assert TASK_ID not in prompt and PAPER_ID not in prompt
        assert call["schema"]["properties"]["preferred"]["enum"] == ["X", "Y", "neither"]
    assert [vote["gold_shown_as"] for vote in result.details["votes"]] == [
        "X" if uniqueness.gold_is_x(TAG, model, ordinal) else "Y"
        for model, ordinal in ((GPT, 0), (SONNET, 0), (GPT, 1))
    ]


def test_one_models_two_votes_never_share_a_slot(tmp_path, monkeypatch) -> None:
    voter = Voter("gold", "gold", "gold")
    ctx = fake_context(tmp_path, monkeypatch, voter)
    result = uniqueness.run(ctx, candidate(tmp_path))

    gpt_votes = [vote for vote in result.details["votes"] if vote["model"] == GPT]
    assert {vote["gold_shown_as"] for vote in gpt_votes} == {"X", "Y"}
    first, _, third = (call["user"] for call in voter.calls)
    assert first != third  # one model never gets the same prompt twice


def test_the_xy_order_alternates_within_each_model_from_a_seeded_coin() -> None:
    assert uniqueness.gold_is_x(TAG, GPT, 1) == uniqueness.gold_is_x(TAG, GPT, 1)  # the same on every rerun
    tags = ["b-f2-fwd-01/v2/V4"] + [f"{TASK_ID}/v{n}/V4" for n in range(1, 20)]
    for tag in tags:  # review finding 9: 'b-f2-fwd-01/v2/V4' used to show GPT the gold as X both times
        assert uniqueness.gold_is_x(tag, GPT, 0) != uniqueness.gold_is_x(tag, GPT, 1)
        assert uniqueness.gold_is_x(tag, GPT, 0) == uniqueness.gold_is_x(tag, GPT, 2)
    starts = {uniqueness.gold_is_x(tag, model, 0) for tag in tags for model in (GPT, SONNET)}
    assert starts == {True, False}  # which slot a model starts with follows the tag and the model


def test_a_refused_vote_is_a_stage_error(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: reply("", refusal=True))
    with pytest.raises(StageError, match="refused a vote"):
        uniqueness.run(ctx, candidate(tmp_path))


def test_running_before_the_adversary_is_a_bug(tmp_path, monkeypatch) -> None:
    ctx = fake_context(tmp_path, monkeypatch, Voter())
    with pytest.raises(FileNotFoundError):
        uniqueness.run(ctx, fixture_candidate(tmp_path))
