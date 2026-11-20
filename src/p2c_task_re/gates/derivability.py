"""V3 derivability: every K-premise is general biology, and the Background settles every DP.

PLAN §6 V3, §2 principles 3 and 5, §3 (three votes over two models); docs/pipeline.md §3 row V3.
Solver-visible material only: no checker sees the gold, the rubric, the facts or which option is the recipe's.

    (a) each K-premise
          leak scan     it uses no distinctive term of a withheld fact — `build.withheld_terms_in`, the S3
                        lint's own definition (a name-like word or quantity no revealed fact contains),
                        with question.md's own terms exempt: the solver already reads them (yield plan C5)
          closed book   K_PREMISE_VOTES checker votes (each checker model once, then the non-generator
                        model again: `select.checker_specs`) see the sentence alone and rate it `general`
                        (true in general biology, independent of this study), `study_specific` or `false`
                        (prompts/k_premise.md); it passes on at least K_PREMISE_PASS `general` votes and no
                        `false` vote (yield plan B4)
    (b) each DP step, the fork test: a checker sees tests/question.md and the claims of the earlier steps
          and picks between this step's `claim` and its `wrong_alternative`, shown as A and B in an order
          drawn per sample from an RNG seeded by the gate's tag, the step and the sample index
          (prompts/fork.md); `stages.gates.v3.fork_samples_per_model` samples per checker model, passing
          with at least `fork_pass` picks of the claim

A K-premise that fails the leak scan gets no votes: nothing can rescue it. Every vote is strict structured
output; a refused or unusable vote is a `StageError` (not a task defect). The feedback names each failed
K-premise and DP with the votes' reasons.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from p2c_task_re.context import Context, StageError, fill, load_prompt, parse_json_object
from p2c_task_re.llm import RoleSpec
from p2c_task_re.records import Candidate, GateResult, KPremise, Recipe, Step, strict_schema
from p2c_task_re.stages.build import withheld_terms_in
from p2c_task_re.stages.select import checker_specs

PROMPTS = Path(__file__).parent / "prompts"
K_PREMISE_VOTES = 3  # PLAN §6 V3: three closed-book checker votes per K-premise
K_PREMISE_PASS = 2  # yield plan B4: 2 of 3 `general`, and never a `false`


class KPremiseVote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Literal["general", "study_specific", "false"]
    reason: str


class ForkVote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    choice: Literal["A", "B"]
    reason: str


def run(ctx: Context, cand: Candidate) -> GateResult:
    """The K-premise checks and the fork tests for one candidate version (docs/pipeline.md §3 row V3)."""
    tag = f"{cand.tag}/V3"
    question = (cand.dir / "tests" / "question.md").read_text(encoding="utf-8")
    premises = [check_k_premise(ctx, cand, k, question=question, tag=tag) for k in cand.recipe.k_premises]
    forks = [fork_test(ctx, cand.recipe, step, question, tag=tag) for step in cand.recipe.steps if step.is_dp]

    need = ctx.cfg.stages.gates.v3.fork_pass
    failures = [_k_feedback(result) for result in premises if not result["passed"]]
    failures += [_fork_feedback(result, need) for result in forks if not result["passed"]]
    summary = (
        f"K-premises {sum(r['passed'] for r in premises)}/{len(premises)} pass; DPs "
        f"{sum(r['passed'] for r in forks)}/{len(forks)} pass (claim picks "
        + (", ".join(f"step {r['step']} {r['picks']}/{r['samples']}" for r in forks) or "none")
        + ")"
    )
    return GateResult(
        gate="V3",
        passed=not failures,
        summary=summary,
        feedback="V3 derivability:\n" + "\n".join(failures) if failures else None,
        details={"k_premises": premises, "forks": forks, "fork_pass": need},
        cost_usd=ctx.ledger.spent(tag=tag),
    )


# ------------------------------------------------------------------------------- (a) K-premises


def check_k_premise(ctx: Context, cand: Candidate, k: KPremise, *, question: str, tag: str) -> dict:
    """The leak scan (`question` is question.md, whose terms are exempt), then (if it is clean) the
    closed-book votes on one K-premise."""
    leaked = withheld_terms_in(k.text, cand.recipe, cand.facts, exempt_text=question)
    result: dict = {"id": k.id, "text": k.text, "leaked_terms": leaked, "votes": []}
    if not leaked:
        prompt = load_prompt(PROMPTS / "k_premise.md")
        user = fill(prompt["user"], STATEMENT=k.text.strip())
        for spec in checker_specs(ctx, K_PREMISE_VOTES):
            vote = ask_vote(ctx, spec, KPremiseVote, system=prompt["system"], user=user, tag=tag)
            result["votes"].append({"model": spec.model, "verdict": vote.verdict, "reason": vote.reason})
    result["passed"] = not leaked and k_premise_holds([vote["verdict"] for vote in result["votes"]])
    return result


def k_premise_holds(verdicts: list[str]) -> bool:
    """B4's rule: at least K_PREMISE_PASS `general` votes and no `false` one."""
    return verdicts.count("general") >= K_PREMISE_PASS and "false" not in verdicts


def _k_feedback(result: dict) -> str:
    head = f'- K-premise {result["id"]} ("{result["text"]}")'
    if result["leaked_terms"]:
        terms = "; ".join(
            f"{', '.join(repr(term) for term in terms)} from withheld fact {fact_id}"
            for fact_id, terms in result["leaked_terms"].items()
        )
        return (
            f"{head} uses {terms}, which neither a revealed fact nor the question states. A K-premise is "
            "general biology that names nothing specific to the withheld result: reword it, reveal the fact "
            "it rests on, or derive the step without it."
        )
    against = [vote for vote in result["votes"] if vote["verdict"] != "general"]
    reasons = "; ".join(f"{vote['model']} ({vote['verdict']}): {vote['reason']}" for vote in against)
    return (
        f"{head}: {len(against)} of {len(result['votes'])} closed-book checkers did not rate it true in "
        f"general biology, independent of this study (it needs {K_PREMISE_PASS} `general` votes and no "
        f"`false` one) — {reasons}. Rewrite it as standard biology a reviewer would accept without this "
        "paper, reveal a fact that states it, or derive the step without it."
    )


# ---------------------------------------------------------------------------------- (b) forks


def fork_test(ctx: Context, recipe: Recipe, step: Step, question: str, *, tag: str) -> dict:
    """`fork_samples_per_model` A/B picks per checker model between a DP's claim and its wrong alternative."""
    prompt = load_prompt(PROMPTS / "fork.md")
    earlier = [s.claim for s in recipe.steps if s.n < step.n]
    checkers = ctx.spec("checker")
    if not isinstance(checkers, list) or not checkers:
        raise ValueError("models.roles.checker must be a non-empty list of models")
    votes = []
    for spec in checkers:
        for _ in range(ctx.cfg.stages.gates.v3.fork_samples_per_model):
            claim_first = claim_is_a(tag, step.n, len(votes))
            a, b = (
                (step.claim, step.wrong_alternative) if claim_first else (step.wrong_alternative, step.claim)
            )
            user = fill(prompt["user"], QUESTION=question.strip(), STEPS=steps_so_far(earlier), A=a, B=b)
            vote = ask_vote(ctx, spec, ForkVote, system=prompt["system"], user=user, tag=tag)
            picked_claim = (vote.choice == "A") == claim_first
            votes.append(
                {
                    "model": spec.model,
                    "claim_shown_as": "A" if claim_first else "B",
                    "choice": vote.choice,
                    "picked": "claim" if picked_claim else "wrong_alternative",
                    "reason": vote.reason,
                }
            )
    picks = sum(vote["picked"] == "claim" for vote in votes)
    return {
        "step": step.n,
        "claim": step.claim,
        "wrong_alternative": step.wrong_alternative,
        "picks": picks,
        "samples": len(votes),
        "passed": picks >= ctx.cfg.stages.gates.v3.fork_pass,
        "votes": votes,
    }


def claim_is_a(tag: str, step: int, sample: int) -> bool:
    """Whether the claim is option A in this sample.

    The two positions alternate, and which one the step starts with is a coin from an RNG seeded by the
    gate's tag and the step: the order is unpredictable, the same on every rerun, and balanced within the
    step, so a pass count is never an artefact of always showing the claim in the same place."""
    starts_as_a = random.Random(f"{tag}/step{step}").random() < 0.5
    return starts_as_a == (sample % 2 == 0)


def steps_so_far(claims: list[str]) -> str:
    if not claims:
        return "(none yet: this is the first step)"
    return "\n".join(f"{n}. {claim}" for n, claim in enumerate(claims, 1))


def _fork_feedback(result: dict, need: int) -> str:
    against = [vote for vote in result["votes"] if vote["picked"] != "claim"]
    reasons = "; ".join(f"{vote['model']}: {vote['reason']}" for vote in against)
    return (
        f'- DP step {result["step"]} ("{result["claim"]}"): the checkers chose this claim in '
        f"{result['picks']} of {result['samples']} samples ({need} needed) over the wrong alternative "
        f'("{result["wrong_alternative"]}"). Reasons given for the wrong alternative: {reasons}. Reveal the '
        "fact that rules out the wrong alternative, or rework the step so the Background settles it."
    )


# ------------------------------------------------------------------------------------------ votes


def ask_vote[V: BaseModel](
    ctx: Context, spec: RoleSpec, model: type[V], *, system: str, user: str, tag: str
) -> V:
    """One checker vote as strict structured output; a refusal or an unusable reply is a StageError."""
    answer = ctx.call("checker", user, system=system, spec=spec, schema=strict_schema(model), tag=tag)
    if answer.refusal:
        raise StageError(
            f"checker {spec.model} refused a vote at {tag} ({answer.refusal_category or 'no category'})"
        )
    try:
        return model.model_validate(answer.parsed or parse_json_object(answer.text))
    except ValueError as exc:  # json's and pydantic's errors are both ValueErrors
        raise StageError(f"checker {spec.model} gave an unusable vote at {tag}: {exc}") from exc
