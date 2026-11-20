"""A mechanism (F5) candidate through the whole candidate loop, offline (docs/pipeline.md §2-§4, §7).

`run.run_candidate` with nothing of the pipeline replaced: the real `architect.write_recipe`, the real
`run.GATES` in order and the real runner behind V2 and D (`evaluate.evaluate`). Only the model calls are
scripted, each by the fake its own gate's unit tests use (the leak checker of test_build, the fork checker
of test_derivability, the adversary and critic replies of test_adversary and test_critic, the voter of
test_uniqueness, the per-answer judge of test_separation); the generator replies with the recipe a test
gives it and the panel's solver with the gold or with S6's alternative.

The candidate is the pilot's accepted 2026.03.11.710967-f5-02 (tests/fixtures/m1/f5/): the paper folder
as that run stored it (paper.json, extraction.json, facts.json; paper.txt is paper.json's text), its seed,
its v2 attack, and its v2 recipe brought into line with the S3 lints written since by hand — the Question
in the contract's fixed shape, e0 written as an inference, e6 (a limits statement) at 0 points and the
judge points within the cap. The paper's abstract says "mHTT, but not wild-type HTT, suppressed ligand
synthesis in astrocytes under elevated oxidative stress": it never names CHST2, which every core criterion
of the recipe needs, so `LEAKY` — the recipe with core criterion k1 reworded to that sentence — is what a
public core looks like for this paper.

Three runs: every gate passes; the leak gate finds k1 public and the revision fixes it; the revision
brings the public criterion back unchanged, in its reply and again in its repair round.
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from grade_helpers import ScriptedJudge
from m1_helpers import fake_context
from test_adversary import responder_of
from test_build import CLEAR, graded
from test_build import Checker as LeakChecker
from test_critic import review
from test_derivability import Checker as ForkChecker
from test_separation import PerAnswerJudge, install_judge
from test_uniqueness import Voter

from p2c_task_re import run
from p2c_task_re.context import Context
from p2c_task_re.data.jats import PaperText
from p2c_task_re.records import Attack, Recipe, Seed
from p2c_task_re.stages import adversary, build

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "m1" / "f5"
PAPER_ID = "2026.03.11.710967"
TASK_ID = f"{PAPER_ID}-f5-02"
GATE_NAMES = [name for name, _ in run.GATES]
GPT, SONNET = "gpt-6.1-sol", "claude-sonnet-5-5"
CORE_IDS = ("k1", "k2", "k3")

# The abstract sentence nearest the mechanism, and a core criterion that says no more than it does.
STATED = (
    "mHTT, but not wild-type HTT, suppressed ligand synthesis in astrocytes under elevated oxidative "
    "stress, allowing more CD22 on the microglial surface to inhibit phagocytosis."
)
PUBLIC_K1 = (
    "States that mutant HTT, but not wild-type HTT, suppresses synthesis of the glycan in astrocytes under "
    "oxidative stress."
)
MISSING = "that the suppressed step is the induction of the sulfotransferase CHST2"
PARTLY = graded("partial", (STATED,), MISSING)
# One graded reply per claim, picked by a phrase only that claim holds (test_build.Checker).
GRADED = {
    "blocks the oxidative-stress-driven up-regulation": PARTLY,  # the gold sentence
    "prevents the oxidative-stress-driven induction": PARTLY,  # k1 as the recipe has it
    "suppresses synthesis of the glycan": graded("entailed", (STATED,)),  # k1 as LEAKY has it
    "acts as an inducer": CLEAR,  # k2
    "Gives the chain": PARTLY,  # k3
}
VOTES = 3  # stages.select.entailment_votes


# ------------------------------------------------------------------------------------- fixture records


def f5_seed() -> Seed:
    return Seed.model_validate_json((FIXTURES / "seed_f5.json").read_text(encoding="utf-8"))


def f5_recipe(**k1: Any) -> Recipe:
    """The fixture recipe; `k1` changes fields of its first core criterion."""
    recipe = Recipe.model_validate_json((FIXTURES / "recipe_f5.json").read_text(encoding="utf-8"))
    criteria = [c | k1 if c["id"] == "k1" else c for c in recipe.criteria]
    return recipe.model_copy(update={"criteria": criteria})


def f5_attack() -> Attack:
    return Attack.model_validate_json((FIXTURES / "attack_f5.json").read_text(encoding="utf-8"))


SOUND = f5_recipe()
LEAKY = f5_recipe(text=PUBLIC_K1)


def write_f5_paper(run_dir: Path) -> None:
    """papers/<paper_id>/ of the run folder, as S1 and S0 leave it."""
    paper_dir = run_dir / "papers" / PAPER_ID
    shutil.copytree(FIXTURES / "papers" / PAPER_ID, paper_dir)
    paper = PaperText.model_validate_json((paper_dir / "paper.json").read_text(encoding="utf-8"))
    (paper_dir / "paper.txt").write_text(paper.text, encoding="utf-8")


# ------------------------------------------------------------------------------------------- fakes


class Models:
    """Every model call of one candidate, sent to the fake of the stage or gate that makes it.

    `recipes` are the generator's replies in order (one per architect call, repair rounds included);
    `generator` collects the prompts it was sent and `leak.calls` every leak vote."""

    def __init__(self, *recipes: Recipe) -> None:
        self.recipes = [recipe.model_dump_json() for recipe in recipes]
        self.generator: list[str] = []
        self.leak = LeakChecker(GRADED)
        self.forks = ForkChecker()
        self.forks.claims = {step.claim: step.n for step in SOUND.steps}
        self.forks.alternatives = {step.wrong_alternative: step.n for step in SOUND.steps if step.is_dp}
        self.voter = Voter(*["gold"] * 3)
        self.voter.gold = SOUND.gold_rationale.strip()
        attack = f5_attack()
        written = [case.model_dump() for case in attack.cases if case.name not in adversary.CODE_BUILT]
        alternative = {"alt_answer": attack.alt_answer, "alt_derivation": attack.alt_derivation}
        self.adversary = responder_of({"cases": written}, alternative)
        self.gold = json.dumps({"answer": SOUND.gold_answer, "rationale": SOUND.gold_rationale})
        self.wrong = json.dumps(attack.alt_answer)
        self.critic_calls = 0

    def __call__(self, role, spec, user, system, schema):
        if role == "generator":
            self.generator.append(user)
            return self.recipes.pop(0)
        if role == "adversary":
            return self.adversary(role, spec, user, system, schema)
        if role == "critic":
            self.critic_calls += 1
            dps = [step.n for step in SOUND.steps if step.is_dp]
            return review(stem=[{"step": n, "part": "", "quote": "", "why": ""} for n in dps])
        if role == "solver":  # V2's open-book panel recovers the gold; closed-book only one model does
            open_book, prior_only = "\n# Evidence\n" in user, "Setup: start cell type" in user
            return self.gold if open_book or (spec.model == SONNET and not prior_only) else self.wrong
        assert role == "checker", role
        properties = schema["properties"]
        if "preferred" in properties:
            return self.voter(role, spec, user, system, schema)
        if "choice" in properties:
            return self.forks(role, spec, user, system, schema)
        return self.leak(role, spec, user, system, schema)


def scripted_judge() -> PerAnswerJudge:
    """Credits every criterion of the gold and of a must-pass answer, nothing of a wrong or unreasoned one,
    and for the gold answer without a rationale only the core criteria, quoted from the answer sentence."""
    attack = f5_attack()
    judges = {SOUND.gold_rationale[:60]: ScriptedJudge(defaultdict(lambda: "yes"))}
    for case in attack.cases:
        verdict = "yes" if case.kind == "must_pass" else "no"
        judges[case.answer["rationale"][:60]] = ScriptedJudge(defaultdict(lambda verdict=verdict: verdict))
    judges[attack.alt_answer["rationale"][:60]] = ScriptedJudge(defaultdict(lambda: "no"))
    answer_only = defaultdict(lambda: "no", dict.fromkeys(CORE_IDS, "yes"))
    judges[""] = ScriptedJudge(answer_only, evidence=SOUND.gold_answer["mechanism_primary"])
    return PerAnswerJudge(judges)


def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *recipes: Recipe) -> tuple[Context, Models]:
    """A run folder after S1 and S0 with the F5 paper, and the candidate's models."""
    models = Models(*recipes)
    ctx = fake_context(tmp_path, monkeypatch, models)
    write_f5_paper(ctx.run_dir)
    monkeypatch.setattr(build, "paper_split", lambda ctx, paper_id: "train")  # the manifest is on /lfs
    install_judge(monkeypatch, scripted_judge())
    assert ctx.cfg.stages.build.rationale_ask is False and ctx.cfg.stages.critic.stem_blocking is False
    assert ctx.cfg.stages.select.entailment_votes == VOTES
    return ctx, models


def gates_of(ctx: Context, version: int) -> list[dict[str, Any]]:
    path = ctx.run_dir / "candidates" / TASK_ID / f"v{version}" / "gates.json"
    return json.loads(path.read_text(encoding="utf-8"))


def leak_rows(gate: dict[str, Any]) -> list[tuple[str, str, bool]]:
    return [(row["id"], row["state"], row["cached"]) for row in gate["details"]["claims"]]


def recipe_of(ctx: Context, version: int) -> Recipe:
    path = ctx.run_dir / "candidates" / TASK_ID / f"v{version}" / "recipe.json"
    return Recipe.model_validate_json(path.read_text(encoding="utf-8"))


def assert_accepted(ctx: Context, status: dict[str, Any] | None, version: int) -> list[dict[str, Any]]:
    """The candidate was accepted at `version`, every gate of `run.GATES` passing in order."""
    gates = gates_of(ctx, version)
    assert [(gate["gate"], gate["passed"]) for gate in gates] == [(name, True) for name in GATE_NAMES]
    assert status is not None
    assert (status["status"], status["version"], status["revisions"]) == ("accepted", version, version - 1)
    return gates


# ---------------------------------------------------------------------------------------- the runs


def test_the_fixture_recipes_differ_in_one_core_criterion_and_hold_every_s3_lint() -> None:
    assert SOUND.family == "F5" and SOUND.question.endswith(build.FIXED_REQUEST["F5"])
    assert [c["id"] for c in SOUND.criteria if c.get("core")] == list(CORE_IDS)
    changed = [a["id"] for a, b in zip(SOUND.criteria, LEAKY.criteria, strict=True) if a != b]
    assert changed == ["k1"]
    paper = PaperText.model_validate_json(
        (FIXTURES / "papers" / PAPER_ID / "paper.json").read_text(encoding="utf-8")
    )
    assert STATED in paper.abstract and "CHST2" not in paper.abstract.upper()


def test_an_f5_candidate_is_accepted_when_every_gate_passes(tmp_path, monkeypatch) -> None:
    ctx, models = start(tmp_path, monkeypatch, SOUND)

    status = run.run_candidate(ctx, TASK_ID, f5_seed())

    gates = {gate["gate"]: gate for gate in assert_accepted(ctx, status, 1)}
    # S2: one call, no repair round, and the F5 architect is shown what is public before the example
    [prompt] = models.generator
    public, example = prompt.index("# What is already public"), prompt.index("# A worked example")
    assert public < prompt.index(STATED) < example
    # leak: the target, then the gold sentence and each core criterion as graded claims
    leak = gates["leak"]
    assert leak_rows(leak) == [
        ("target", "clear", False),
        ("gold", "partial", False),
        ("core:k1", "partial", False),
        ("core:k2", "clear", False),
        ("core:k3", "partial", False),
    ]
    assert (leak["details"]["decision"], leak["details"]["public"]) == ("pass", [])
    assert leak["details"]["partial"] == ["gold", "core:k1", "core:k3"]
    assert leak["summary"].endswith("graded core: 0 of 3 criteria public, 3 claim(s) partly stated")
    roles = [role for role, _ in models.leak.calls]
    assert (roles.count(""), roles.count(build.GOLD_ROLE), roles.count(build.CORE_ROLE)) == (3, 3, 9)
    # the record-only keys are written and decide nothing
    s5 = gates["S5"]["details"]
    assert (s5["stem"], s5["stem_dropped"], s5["stem_missing"], s5["stem_forced"]) == ([], [], [], False)
    v5 = gates["V5"]["details"]
    assert [pair["pair"] for pair in v5["core_pairs"]] == [["k1", "k2"], ["k1", "k3"], ["k2", "k3"]]
    bare = next(case for case in v5["cases"] if case["name"] == "no_rationale")
    assert bare["answer_only"] and bare["held"] and bare["credited"] == list(CORE_IDS) and bare["paid"] == []
    assert bare["rule"] == "does not pass and earns no judge points (its rationale is empty)"  # F5's rule
    assert gates["V2"]["details"]["hits"] == 10 and gates["D"]["details"]["p_hat"] == 0.5
    # the candidate's cost is its one architect call plus its gates
    spent = sum(gate["cost_usd"] for gate in gates.values()) + ctx.ledger.spent(tag=f"{TASK_ID}/v1/S2")
    assert status["cost_usd"] == pytest.approx(spent, abs=1e-4)
    assert status["cost_usd"] == pytest.approx(ctx.ledger.spent(), abs=1e-4)


def test_a_public_core_criterion_is_revised_and_the_saved_votes_are_reused(tmp_path, monkeypatch) -> None:
    ctx, models = start(tmp_path, monkeypatch, LEAKY, SOUND)

    status = run.run_candidate(ctx, TASK_ID, f5_seed())

    first = gates_of(ctx, 1)
    assert [(gate["gate"], gate["passed"], gate["fatal"]) for gate in first] == [
        ("S3", True, False),
        ("leak", False, False),
    ]
    leak = first[1]
    assert leak["details"]["public"] == ["core:k1"] and leak["details"]["decision"] == "feedback"
    assert f'"{STATED[:100]}' in leak["summary"] and "k1" not in leak["summary"]  # ids only in the feedback
    assert f'- core criterion k1: "{PUBLIC_K1}"\n  title/abstract: "{STATED}"' in leak["feedback"]
    assert f"- core criterion k3: {MISSING}" in leak["feedback"] and "withdraw" in leak["feedback"]
    assert 0 < leak["cost_usd"] == pytest.approx(ctx.ledger.spent(tag=f"{TASK_ID}/v1/leak"))

    # v2: one architect call (no repair round), shown v1's leak feedback in full
    assert len(models.generator) == 2 and leak["feedback"] in models.generator[1]
    second = assert_accepted(ctx, status, 2)
    assert leak_rows(second[1]) == [
        ("target", "clear", True),
        ("gold", "partial", True),
        ("core:k1", "partial", False),  # the one claim whose text changed
        ("core:k2", "clear", True),
        ("core:k3", "partial", True),
    ]
    assert len(models.leak.calls) == 6 * VOTES and models.leak.voted(5 * VOTES) == [SOUND.criteria[0]["text"]]
    assert second[1]["cost_usd"] == pytest.approx(leak["cost_usd"] / 5)  # one claim of the five was voted
    assert models.critic_calls == 1  # only v2 got as far as S5


def test_a_public_core_criterion_that_returns_costs_a_repair_round_and_fails_from_the_saved_votes(
    tmp_path, monkeypatch
) -> None:
    """v2's architect sends the public criterion back unchanged, twice: the repair round names it, the
    recipe is still returned (a soft problem), and the leak gate fails it again without a vote. v3 fixes
    it."""
    ctx, models = start(tmp_path, monkeypatch, LEAKY, LEAKY, LEAKY, SOUND)

    status = run.run_candidate(ctx, TASK_ID, f5_seed())

    v1, v2, v3_first = models.generator[0], models.generator[1:3], models.generator[3]
    assert len(models.generator) == 4
    returning = "- core criterion k1 repeats text the leak gate already found public for this question"
    assert returning not in v1 and returning not in v2[0]
    repair = v2[1][len(v2[0]) :]  # the repair prompt is the first prompt plus the reply and its problems
    assert v2[1].startswith(v2[0]) and returning in repair and f'"{STATED}"' in repair
    assert f"(the checker votes named as unstated: {MISSING}; " in repair
    assert repair.count("\n- ") == 1  # the returning criterion is the only problem: every lint holds
    assert recipe_of(ctx, 2).criteria[0]["text"] == PUBLIC_K1  # returned all the same

    first, second = gates_of(ctx, 1), gates_of(ctx, 2)
    assert [(gate["gate"], gate["passed"], gate["fatal"]) for gate in second] == [
        ("S3", True, False),
        ("leak", False, False),
    ]
    assert second[1]["cost_usd"] == 0 and all(cached for _, _, cached in leak_rows(second[1]))
    assert second[1]["feedback"] == first[1]["feedback"]

    # v3 starts from v2 (the latest of the two), with v1's failure as one line that names no criterion id
    summary = " ".join(first[1]["summary"].split())
    assert f"1. v1 failed leak: {summary} ({run.AVOID})" in v3_first
    assert f"2. {second[1]['feedback']}" in v3_first
    third = assert_accepted(ctx, status, 3)
    assert [cached for _, _, cached in leak_rows(third[1])] == [True, True, False, True, True]
    assert len(models.leak.calls) == 6 * VOTES  # v1's five claims and v3's new k1; v2 cast none
    assert status["cost_usd"] == pytest.approx(ctx.ledger.spent(), abs=1e-4)
