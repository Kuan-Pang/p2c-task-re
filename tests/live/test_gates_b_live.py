"""Live V5, V2 and D on the fixture F4 candidate with the real panel and judge, then its review page.

V5 grades the fixture attack's 7 stored answers (gating: 1 judge sample per criterion); V2 grades the gold
with 3 judge samples and runs the open-book probe, each panel model × 5; D runs closed-book and prior-only,
each panel model × 3 (the pilot's reduced D). About $3 with the default roster; the ledger stops the run
at $4. Every gate runs whatever the one before it said, so each verdict is measured. The numbers are
printed for a reader to judge; the asserts check only what holds whatever the models answer.

Run, keeping the run folder and the review page under outputs/dev/m1_gates_b/:
`source ~/.api_keys && uv run pytest -m live tests/live/test_gates_b_live.py -q -s \
    --basetemp=outputs/dev/m1_gates_b`

The last three tests calibrate the leak gate's graded votes (stages/build.py `leak_gate`,
prompts/entailment_graded.md) and cost about $0.60 together: the gate on seven mechanism versions of the
pilot runs (the four accepted finals, the two first versions the design expects to come back with feedback,
two borderline ones that are only printed), the hand-built F5 example, and the prompt's three hard
readings (system-agnostic, a negative finding, an F7 experiment). Their expectations were written before
any checker was called; a failure means the prompt, not the task, needs another look. Run them alone with
`-k "leak or graded"`. They need the pilot run folders under outputs/runs/ and skip without them.
"""

import json
import os
import re

import pytest
from m1_helpers import (
    REPO_ROOT,
    TASK_ID,
    fixture_candidate,
    fixture_paper,
    fixture_seed,
    pilot_config,
    write_attack,
)

from p2c_task_re.context import Context
from p2c_task_re.gates import difficulty, separation, wellposed
from p2c_task_re.ledger import Ledger
from p2c_task_re.records import Candidate, FactSheet, Recipe, Seed
from p2c_task_re.stages import build, review, select

BUDGET_USD = 4.0

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("OPENAI_API_KEY")),
        reason="needs ANTHROPIC_API_KEY and OPENAI_API_KEY",
    ),
]


def test_v5_v2_d_and_the_review_page_on_the_fixture_candidate(tmp_path) -> None:
    run = tmp_path / "run"
    ledger = Ledger(run / "calls.jsonl", budget_usd=BUDGET_USD)
    ctx = Context(cfg=pilot_config(), run_dir=run, ledger=ledger)
    cand = fixture_candidate(tmp_path)
    write_attack(cand)

    results = [separation.run(ctx, cand), wellposed.run(ctx, cand), difficulty.run(ctx, cand)]
    failed = next((result.gate for result in results if not result.passed), None)
    (cand.dir / "gates.json").write_text(json.dumps([r.model_dump() for r in results], indent=2) + "\n")
    status = {
        "status": "dropped" if failed else "accepted",
        "version": 1,
        "gate": failed,
        "reason": None,
        "cost_usd": round(ledger.spent(), 4),
        "revisions": 0,
    }
    (cand.dir.parent / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    (run / "seeds.jsonl").write_text(fixture_seed().model_dump_json() + "\n")
    folder = review.write_review(ctx, [TASK_ID])

    v5, v2, d = results
    print(f"\nV5 {'pass' if v5.passed else 'FAIL'} ${v5.cost_usd:.3f}: {v5.summary}")
    for case in v5.details["cases"]:
        print(
            f"  {case['kind']:<14} {case['name']:<20} s {case['s']:.2f} s_core {case['s_core']:.2f} "
            f"s_judge {case['s_judge']:.2f} {'holds' if case['held'] else 'BREAKS'} ({case['rule']})"
        )
    print(f"V2 {'pass' if v2.passed else 'FAIL'} ${v2.cost_usd:.3f}: {v2.summary}")
    print(f"  per model {v2.details.get('per_model')}; gold {v2.details['gold']}")
    for group in v2.details.get("wrong_answers", []):
        print(f"  wrong: {group}")
    print(f"D pass ${d.cost_usd:.3f}: {d.summary}")
    print(f"  closed-book {d.details['per_model']}")
    print(f"  prior-only {d.details['prior_only']}")
    for model, relative in d.details["samples"].items():
        grading = json.loads((cand.dir / relative / "grading.json").read_text())
        scores = " ".join(f"{key} {grading[key]:.2f}" for key in ("s", "s_core", "s_judge"))
        print(f"  sample {model}: {scores}")
    if v2.feedback:
        print("V2 feedback:\n" + v2.feedback)
    if v5.feedback:
        print("V5 feedback:\n" + v5.feedback)
    print(f"review page: {folder / f'{TASK_ID}.md'}")
    print(f"spent ${ledger.spent():.3f} in {len(ledger.path.read_text().splitlines())} calls")

    assert [result.gate for result in results] == ["V5", "V2", "D"]
    assert d.passed and set(d.details["samples"]) <= {spec.model for spec in ctx.cfg.models.roles.panel}
    assert (folder / f"{TASK_ID}.md").exists() and (folder / "index.md").exists()
    assert ledger.spent() <= BUDGET_USD


# ------------------------------------------------- the leak gate's graded votes: a calibration
#
# The expectations below were written from a reading of each claim against its paper's abstract, before
# any checker was called (design/leak-claim.summary.txt). A hard assert is an expectation the design
# rests on; `None` is a borderline claim whose verdict is printed for the owner to judge.

PILOT_RUNS = {
    "m1b": REPO_ROOT / "outputs" / "runs" / "pilot_m1b" / "2026-11-17_18-06-25",
    "m1c": REPO_ROOT / "outputs" / "runs" / "pilot_m1c" / "2026-11-17_19-44-04",
}
LEAK_BUDGET_USD = 1.0
# (run, task, version, expected decision, note). The four accepted finals come first.
PILOT_LEAK_CASES = [
    ("m1b", "2026.04.25.720790-f5-01", 3, "pass", "gold, c1, c2 partial: methyltransferase independence"),
    ("m1b", "2026.05.04.722535-f5-02", 4, "pass", "k1 partial (cGAS-STING stated), k2 clear"),
    ("m1c", "2026.03.11.710967-f5-02", 2, "pass", "CHST2 is never named in the abstract"),
    ("m1b", "2026.02.17.706358-f5-01", 3, None, "borderline c1: FGF2 rise stated, FGFR1 activation not"),
    ("m1b", "2026.04.25.720790-f5-01", 1, "feedback", "c1-c3 public; gold partial"),
    ("m1b", "2026.02.17.706358-f5-01", 1, "feedback", "c1 public: Api5 raises FGF2, verbatim"),
    ("m1b", "2026.05.04.722535-f5-01", 1, None, "borderline c2: mitochondrial DNA as the source"),
]


def pilot_candidate(tmp_path, run_name: str, task_id: str, version: int) -> Candidate:
    """One pilot version as a candidate whose folder is under `tmp_path` (the pilot run folders are
    read-only records: the gate reads the paper from them and writes its votes under `tmp_path`)."""
    source = PILOT_RUNS[run_name]
    if not source.exists():
        pytest.skip(f"the pilot run folder {source} is not on this machine")
    recipe = Recipe.model_validate_json(
        (source / "candidates" / task_id / f"v{version}" / "recipe.json").read_text(encoding="utf-8")
    )
    seeds = [Seed.model_validate_json(line) for line in (source / "seeds.jsonl").read_text().splitlines()]
    seed = next(seed for seed in seeds if seed.seed_id == recipe.seed_id)
    paper_dir = source / "papers" / seed.paper_id
    folder = tmp_path / "run" / "candidates" / task_id / f"v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    return Candidate(
        task_id=task_id,
        version=version,
        dir=folder,
        seed=seed,
        recipe=recipe,
        facts=FactSheet.model_validate_json((paper_dir / "facts.json").read_text(encoding="utf-8")),
        paper_dir=paper_dir,
    )


def show_claims(rows) -> None:
    for row in rows:
        verdicts = "/".join(vote["verdict"] for vote in row["votes"])
        cached = " (cached)" if row["cached"] else ""
        print(f"  {row['id']:<8} {row['state']:<7} [{verdicts}]{cached} {row['text'][:90]}")
        if row["stated"]:
            print(f"           stated: {' / '.join(row['stated'])[:200]}")
        if row["missing"]:
            general = row["missing_is_general_knowledge"]
            print(f"           missing: {row['missing'][:200]} (general knowledge: {general})")


def test_the_leak_gate_on_the_pilots_mechanism_versions(tmp_path) -> None:
    """About $0.45: 7 versions of 5 candidates, 4 to 5 claims each, 3 votes per new claim. The accepted
    finals must pass; 720790-f5-01 v1 and 706358-f5-01 v1 must come back with feedback, never fatally."""
    run = tmp_path / "run"
    ledger = Ledger(run / "calls.jsonl", budget_usd=LEAK_BUDGET_USD)
    ctx = Context(cfg=pilot_config(), run_dir=run, ledger=ledger)
    wrong = []
    for run_name, task_id, version, expected, note in PILOT_LEAK_CASES:
        result = build.leak_gate(ctx, pilot_candidate(tmp_path, run_name, task_id, version))
        decision = result.details["decision"]
        verdict = "as expected" if decision == expected else "RECORD" if expected is None else "UNEXPECTED"
        print(f"\n{task_id} v{version}: {decision} ({verdict}; expected {expected}: {note})")
        print(f"  ${result.cost_usd:.3f}")
        print(f"  {result.summary}")
        show_claims(result.details["claims"])
        if result.feedback:
            print(result.feedback)
        assert not result.fatal, "a graded claim is never fatal, and S0 cleared these targets"
        if expected is not None and decision != expected:
            wrong.append((task_id, version, decision, expected))
    print(f"\nspent ${ledger.spent():.3f} in {len(ledger.path.read_text().splitlines())} calls")
    assert ledger.spent() <= LEAK_BUDGET_USD
    assert not wrong, wrong


def graded_states(ctx: Context, claims: dict[str, tuple[str, str]], tag: str) -> dict[str, str]:
    """`build.claim_state` of each {id: (role, text)} against the fixture paper's title and abstract."""
    paper = fixture_paper()
    states = {}
    for claim_id, (role, text) in claims.items():
        verdict = select.entailment(ctx, text, paper.title, paper.abstract, tag=tag, kind="graded", role=role)
        states[claim_id] = build.claim_state(verdict)
        print(f"\n{claim_id}: {states[claim_id]} | {text[:100]}")
        for vote in verdict.votes:
            print(
                f"  {vote['model'][:16]:<16} {vote['verdict']:<12} missing: {str(vote.get('missing'))[:160]}"
            )
    return states


def test_the_hand_built_f5_example_passes_the_graded_votes(tmp_path) -> None:
    """About $0.06. Every core criterion of examples/tasks/2026.04.25.720790-f5-01 turns on what the
    abstract does not state (the restraint needs no methyltransferase activity), so none is public."""
    ctx = Context(
        cfg=pilot_config(), run_dir=tmp_path, ledger=Ledger(tmp_path / "calls.jsonl", budget_usd=0.5)
    )
    tests_dir = REPO_ROOT / "examples" / "tasks" / "2026.04.25.720790-f5-01" / "tests"
    rubric = json.loads((tests_dir / "rubric.json").read_text(encoding="utf-8"))
    gold = json.loads((tests_dir / "gold.json").read_text(encoding="utf-8"))
    claims = {"gold": (build.GOLD_ROLE, gold["answer"]["mechanism_primary"])}
    claims |= {f"core:{c['id']}": (build.CORE_ROLE, c["text"]) for c in rubric["criteria"] if c.get("core")}
    assert len(claims) == 4
    states = graded_states(ctx, claims, "example/leak")
    assert build.leak_decision({"target": "clear"} | states) == "pass"


def test_the_graded_prompt_on_its_three_hard_readings(tmp_path) -> None:
    """About $0.07, against the fixture paper (PRMT7, whose abstract says "PRMT7 associated with RelA and
    restricted its nuclear translocation" and reports the T-cell-specific Prmt7 deletion).

    1. System-agnostic: the cytoplasmic restraint of p65 is public although the abstract shows it in T
       cells only and names RelA, not p65.
    2. A negative finding is a required part: pilot 720790-f5-01 v3's c1 adds "does not depend on PRMT7
       methyltransferase activity (binding or scaffolding rather than methylation)", which the abstract
       never states, so the claim is partly stated, with that part named as missing.
    3. F7: a reported experiment states its manipulation, comparison and readout (a constructed positive;
       the pilot has no public F7 claim); what a hypothesis predicts for an experiment the abstract does
       not report is not stated."""
    ctx = Context(
        cfg=pilot_config(), run_dir=tmp_path, ledger=Ledger(tmp_path / "calls.jsonl", budget_usd=0.5)
    )
    claims = {
        "restraint": (
            build.CORE_ROLE,
            "PRMT7 restrains p65 in the cytoplasm, so loss of PRMT7 allows p65 nuclear translocation.",
        ),
        "independence": (
            build.CORE_ROLE,
            "The proposed mechanism has PRMT7 restricting p65 to the cytoplasm, so that PRMT7 loss increases "
            "nuclear p65, and has this restriction operating through a mechanism that does not depend on "
            "PRMT7 methyltransferase activity (binding or scaffolding rather than methylation).",
        ),
        "f7_reported": (
            build.CORE_ROLE,
            "The experiment deletes Prmt7 specifically in T cells and compares CD8+ effector differentiation "
            "and cytokine secretion with Prmt7-sufficient control T cells.",
        ),
        "f7_prediction": (
            build.CORE_ROLE,
            "States what each hypothesis predicts: if PRMT7 restrains p65 through its catalytic activity, a "
            "catalytically inactive PRMT7 fails to restore cytoplasmic retention of p65 in PRMT7-deficient "
            "cells, whereas a scaffolding role predicts that it restores retention as well as the wild type.",
        ),
    }
    paper = fixture_paper()
    verdicts = {
        name: select.entailment(
            ctx, text, paper.title, paper.abstract, tag="calibration/leak", kind="graded", role=role
        )
        for name, (role, text) in claims.items()
    }
    for name, verdict in verdicts.items():
        print(f"\n{name}: {build.claim_state(verdict)}")
        for vote in verdict.votes:
            print(f"  {vote['model'][:16]:<16} {vote['verdict']:<12} stated {vote.get('stated')}")
            general = vote.get("missing_is_general_knowledge")
            print(f"  {'':<16} missing: {vote.get('missing')} (general knowledge: {general})")
    states = {name: build.claim_state(verdict) for name, verdict in verdicts.items()}
    assert states["restraint"] == "public"
    assert states["independence"] == "partial"
    missing = " ".join(str(vote.get("missing")) for vote in verdicts["independence"].votes)
    assert re.search(r"methyl|catalytic|enzymatic", missing, re.I), missing
    assert states["f7_reported"] == "public"
    assert states["f7_prediction"] != "public"
