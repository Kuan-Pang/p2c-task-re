"""V4 uniqueness: does the Background support the gold better than the adversary's strongest alternative?

PLAN §6 V4, §3 (three votes over two models, the generator-model rule); docs/pipeline.md §3 row V4.

`stages.gates.v4.votes` checker votes (each checker model once, then the non-generator model again:
`select.checker_specs`) see tests/question.md and two answers with their derivations — the gold (answer and
rationale) and S6's alternative (attack.json: `alt_answer`'s fields and `alt_derivation`) — as X and Y,
without being told which is the gold, and answer "which does the Background better support: X, Y, or
neither?" (prompts/uniqueness.md). The gold's slot alternates within each model (`gold_is_x`), so one
model's two votes never see the same prompt.

"neither" is an abstention (yield plan B3). Pass: at least GOLD_VOTES votes prefer the gold, no vote prefers
the alternative, and at least one gold vote comes from a model other than the generator's (PLAN §3: a gold
preference held only by the generator's model does not count). When ABSTENTIONS or more votes abstain and
one more gold vote would decide it, the next checker seat casts one tie-break vote before the gate fails,
with the gold in the slot opposite the one gold vote's, so the two gold votes never share a prompt.
On failure, re-key when at least REKEY_VOTES votes prefer the alternative; otherwise the architect is asked
to add the constraint that rules the alternative out, or to accept it. The feedback then says where a
constraint goes (CONSTRAINT: a revealed fact in the Background, never a clause of the Question), and, when
more than half of the votes abstained, what that means (MOSTLY_NEITHER: the gold claims more than the
Background settles, so reveal the fact that settles it, narrow the gold and the core criteria, or
withdraw). A refused or unusable vote is a `StageError`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from p2c_task_re.context import Context, fill, load_prompt
from p2c_task_re.gates.derivability import ask_vote
from p2c_task_re.llm import RoleSpec
from p2c_task_re.records import Candidate, GateResult
from p2c_task_re.stages.adversary import read_attack
from p2c_task_re.stages.select import checker_specs

PROMPT = Path(__file__).parent / "prompts" / "uniqueness.md"
GOLD_VOTES = 2  # yield plan B3: "≥2 of 3 votes prefer the gold"
ABSTENTIONS = 2  # ... and "≥2 abstentions draw one tie-break vote"
REKEY_VOTES = 2  # PLAN §6 V4: "Alt preferred >= 2 -> the gold is suspect: re-key"
CHOICES = ("gold", "alt", "neither")
# Feedback lines of the add-the-constraint verdict. Without them the architect met it by adding to the
# Question what the answer must address, or had nothing to do when no vote preferred the alternative.
CONSTRAINT = (
    "A constraint is a revealed fact stated in the Background (a premise that cites it); never a clause of "
    "the Question that says what the answer must address."
)
MOSTLY_NEITHER = (
    "Most votes chose neither answer, so the gold claims more than the Background settles: reveal the fact "
    "that settles it, or narrow the gold and the core criteria to what is settled (hedge the rest), or "
    "withdraw."
)


class UniquenessVote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferred: Literal["X", "Y", "neither"]
    reason: str


def run(ctx: Context, cand: Candidate) -> GateResult:
    """The gold-versus-alternative votes for one candidate version (docs/pipeline.md §3 row V4)."""
    tag = f"{cand.tag}/V4"
    prompt = load_prompt(PROMPT)
    question = (cand.dir / "tests" / "question.md").read_text(encoding="utf-8").strip()
    attack = read_attack(cand.dir)
    gold = option_text(cand.recipe.gold_answer, cand.recipe.gold_rationale)
    alt = option_text(attack.alt_answer["answer"], attack.alt_derivation)
    votes: list[dict[str, Any]] = []

    def cast(spec: RoleSpec, gold_letter: str | None = None) -> dict[str, Any]:
        if gold_letter is None:
            ordinal = sum(vote["model"] == spec.model for vote in votes)
            gold_letter = "X" if gold_is_x(tag, spec.model, ordinal) else "Y"
        x, y = (gold, alt) if gold_letter == "X" else (alt, gold)
        user = fill(prompt["user"], QUESTION=question, X=x, Y=y)
        vote = ask_vote(ctx, spec, UniquenessVote, system=prompt["system"], user=user, tag=tag)
        return {
            "model": spec.model,
            "gold_shown_as": gold_letter,
            "pick": vote.preferred,
            "preferred": {"neither": "neither", gold_letter: "gold"}.get(vote.preferred, "alt"),
            "reason": vote.reason,
        }

    for spec in checker_specs(ctx, ctx.cfg.stages.gates.v4.votes):
        votes.append(cast(spec))
    tie_break = tie_break_due(_count(votes))
    if tie_break:  # the seat's model has seen both slots by now, so replay the one the gold vote did not see
        shown = next(vote["gold_shown_as"] for vote in votes if vote["preferred"] == "gold")
        votes.append(cast(checker_specs(ctx, len(votes) + 1)[-1], "Y" if shown == "X" else "X"))

    generator = ctx.spec("generator").model
    count = _count(votes)
    independent = [vote for vote in votes if vote["preferred"] == "gold" and vote["model"] != generator]
    passed = count["gold"] >= GOLD_VOTES and not count["alt"] and bool(independent)
    split = {vote["model"]: _split(votes, vote["model"]) for vote in votes}
    summary = (
        f"{count['gold']}/{len(votes)} votes prefer the gold, {count['alt']} the alternative, "
        f"{count['neither']} neither{' (one tie-break vote)' if tie_break else ''} ({_line(split)})"
    )
    details: dict[str, Any] = {
        "votes": votes,
        "split": split,
        "tie_break": tie_break,
        "alt_answer": attack.alt_answer["answer"],
    }
    cost = ctx.ledger.spent(tag=tag)
    if passed:
        return GateResult(gate="V4", passed=True, summary=summary, details=details, cost_usd=cost)

    if count["alt"] >= REKEY_VOTES:
        verdict, advice = "re-key: the alternative is better supported", ""
    else:
        verdict = "add the constraint that rules out the alternative, or accept it"
        advice = (f"{MOSTLY_NEITHER}\n" if mostly_neither(count) else "") + f"{CONSTRAINT}\n"
    details["verdict"] = verdict
    reasons = "\n".join(
        f"  - {vote['model']} preferred {vote['preferred']}: {vote['reason']}" for vote in votes
    )
    alt_fields = json.dumps(attack.alt_answer["answer"], ensure_ascii=False)
    generator_only = (
        f"Only the generator's own model ({generator}) preferred the gold, and its preference does not "
        "count.\n"
        if count["gold"] and not independent
        else ""
    )
    feedback = (
        f"V4 uniqueness — {verdict}.\n"
        f"{advice}"
        f"The adversary's strongest alternative answer: {alt_fields}\n"
        f"Its derivation: {attack.alt_derivation.strip()}\n"
        f"{len(votes)} blind votes on which answer the Background better supports ({count['gold']} gold, "
        f"{count['alt']} alternative, {count['neither']} neither); it passes with {GOLD_VOTES} gold votes, "
        f"none for the alternative, and a gold vote from a model other than the generator's.\n"
        f"{generator_only}{reasons}"
    )
    return GateResult(
        gate="V4",
        passed=False,
        summary=f"{summary}: {verdict}",
        feedback=feedback,
        details=details,
        cost_usd=cost,
    )


def tie_break_due(count: dict[str, int]) -> bool:
    """Whether the votes so far draw one tie-break vote: ABSTENTIONS or more abstained, none preferred the
    alternative, and one more gold vote would reach GOLD_VOTES — a vote that cannot change the outcome is
    not drawn."""
    return count["neither"] >= ABSTENTIONS and not count["alt"] and count["gold"] == GOLD_VOTES - 1


def mostly_neither(count: dict[str, int]) -> bool:
    """Whether more than half of the votes abstained: the voters found neither answer settled by the
    Background, which no constraint against the alternative repairs."""
    return 2 * count["neither"] > sum(count.values())


def gold_is_x(tag: str, model: str, ordinal: int) -> bool:
    """Whether the gold is shown as X in `model`'s `ordinal`-th vote (0-based, counted per model).

    Each model alternates the two slots, starting from a coin seeded by the gate's tag and the model: the
    order is unpredictable, the same on every rerun, and balanced within each model, so one model's two
    votes never get the same prompt and a model's position bias cannot decide the gate (review finding 9)."""
    starts_as_x = random.Random(f"{tag}/{model}").random() < 0.5
    return starts_as_x == (ordinal % 2 == 0)


def option_text(answer: dict[str, Any], derivation: str) -> str:
    """One answer as a voter sees it: the answer fields, then the derivation."""
    return f"Answer: {json.dumps(answer, ensure_ascii=False)}\nDerivation: {derivation.strip()}"


def _count(votes: list[dict[str, Any]]) -> dict[str, int]:
    return {choice: sum(vote["preferred"] == choice for vote in votes) for choice in CHOICES}


def _split(votes: list[dict], model: str) -> dict[str, int]:
    picks = [vote["preferred"] for vote in votes if vote["model"] == model]
    return {choice: picks.count(choice) for choice in CHOICES}


def _line(split: dict[str, dict[str, int]]) -> str:
    return "; ".join(
        f"{model}: " + ", ".join(f"{n} {choice}" for choice, n in counts.items() if n)
        for model, counts in split.items()
    )
