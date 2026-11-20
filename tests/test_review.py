"""The review bundle (stages/review.py; docs/pipeline.md §6).

A synthetic run folder is built from the fixture candidate — status.json, a gates.json with every gate,
D's sampled closed-book trials, seeds.jsonl and a ledger — and the bundle must render from it alone: the
index row and run totals, the question page a biologist reads, and verdicts.csv, whose filled-in verdicts
survive writing the bundle again.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any, get_args

import pytest
from m1_helpers import PAPER_ID, TASK_ID, fake_context, fixture_candidate, fixture_seed

from p2c_task_re.gates import separation
from p2c_task_re.ledger import CallRecord
from p2c_task_re.records import AnswerCase, Entailment, GateName, GateResult
from p2c_task_re.stages import build, critic, review
from p2c_task_re.stages.package import strip_canary

GPT, SONNET = "gpt-6.1-sol", "claude-sonnet-5-5"
OTHER_TASK = f"{PAPER_ID}-f2-fwd-01"


def no_model(role, spec, user, system, schema):
    raise AssertionError("the review bundle makes no model call")


def d_result() -> GateResult:
    return GateResult(
        gate="D",
        passed=True,
        summary="p̂ 0.50 (gpt-6.1-sol 0.33, claude-sonnet-5-5 0.67), medium; prior-only 1/6 passed",
        details={
            "p_hat": 0.5,
            "class": "medium",
            "per_model": {GPT: {"pass_rate": 1 / 3}, SONNET: {"pass_rate": 2 / 3}},
            "prior_only": {"passes": 1, "valid": 6, "wilson_lb": 0.03, "textbook": False},
            "samples": {
                GPT: "difficulty/closed_book/v1/gpt-6.1-sol/01",
                SONNET: "difficulty/closed_book/v1/claude-sonnet-5-5/02",
            },
        },
        cost_usd=0.9,
    )


def write_trial(folder: Path, answer_text: str, grading: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answer.json").write_text(answer_text, encoding="utf-8")
    (folder / "grading.json").write_text(json.dumps(grading), encoding="utf-8")


def criteria(credited: set[str]) -> list[dict[str, Any]]:
    return [{"id": f"d{n}", "verdict": "yes" if f"d{n}" in credited else "no"} for n in range(1, 8)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """The run folder of a finished pilot: one accepted F4 question, one candidate dropped at V2."""
    ctx = fake_context(tmp_path, monkeypatch, no_model)
    cand = fixture_candidate(tmp_path)
    gates = [
        GateResult(gate=gate, passed=True, summary=f"{gate} holds", cost_usd=0.1)
        for gate in get_args(GateName)
    ]
    gates[-1] = d_result()
    (cand.dir / "gates.json").write_text(json.dumps([gate.model_dump() for gate in gates]), encoding="utf-8")
    status = {
        "status": "accepted",
        "version": 1,
        "gate": None,
        "reason": None,
        "cost_usd": 3.2,
        "revisions": 0,
    }
    (cand.dir.parent / "status.json").write_text(json.dumps(status), encoding="utf-8")

    write_trial(
        cand.dir / "difficulty/closed_book/v1/gpt-6.1-sol/01",
        json.dumps(
            {"answer": {"choice": "sgc3027"}, "rationale": "Only the inhibitor leaves PRMT7 in place."}
        ),
        {
            "s": 0.6,
            "s_core": 1.0,
            "s_judge": 0.0,
            "passed": False,
            "status": "ok",
            "criteria": criteria(set()),
        },
    )
    write_trial(
        cand.dir / "difficulty/closed_book/v1/claude-sonnet-5-5/02",
        "I think it is the inhibitor.",  # not an answer envelope
        {
            "s": 0.0,
            "s_core": 0.0,
            "s_judge": 0.0,
            "passed": False,
            "status": "invalid_answer",
            "criteria": [],
        },
    )

    other = ctx.run_dir / "candidates" / OTHER_TASK
    other.mkdir(parents=True)
    dropped = {"status": "dropped", "version": 2, "gate": "V2", "reason": "underspecified", "revisions": 1}
    (other / "status.json").write_text(json.dumps(dropped), encoding="utf-8")

    seed = fixture_seed()
    gone = seed.model_copy(
        update={"seed_id": f"{PAPER_ID}-f1-fwd-s01", "status": "dropped", "reason": "abstract_entails"}
    )
    (ctx.run_dir / "seeds.jsonl").write_text(seed.model_dump_json() + "\n" + gone.model_dump_json() + "\n")

    for role, tag, cost, refusal in [
        ("checker", f"select/{PAPER_ID}", 0.5, False),
        ("generator", f"facts/{PAPER_ID}", 0.25, False),
        ("generator", f"{TASK_ID}/v1/S2", 1.0, False),
        ("solver", f"{TASK_ID}/v1/D/v1/{GPT}/01", 0.75, False),
        ("judge", f"{TASK_ID}/v1/V5/paraphrase", 0.5, True),
        ("generator", f"{OTHER_TASK}/v2/S2", 2.0, False),
    ]:
        ctx.ledger.record(
            CallRecord(
                role=role,
                tag=tag,
                provider="anthropic",
                model_requested=SONNET,
                cost_usd=cost,
                refusal=refusal,
            )
        )
    return ctx, cand


# ------------------------------------------------------------------------------------- the page


def test_the_page_shows_the_instruction_exactly_as_the_solver_sees_it(run) -> None:
    ctx, cand = run
    review.write_review(ctx, [TASK_ID])
    page = (ctx.run_dir / "review" / f"{TASK_ID}.md").read_text(encoding="utf-8")

    seen = strip_canary((cand.dir / "instruction.md").read_text(encoding="utf-8"))
    quoted = "\n".join(f"> {line}" if line.strip() else ">" for line in seen.strip().splitlines())
    assert quoted in page
    assert "p2c-canary" not in page
    assert not re.search(r"<[A-Za-z/!]", page)  # plain markdown: no HTML tag or comment


def test_the_derivation_quotes_each_licensing_premise_and_marks_the_dps(run) -> None:
    ctx, cand = run
    review.write_review(ctx, [TASK_ID])
    page = (ctx.run_dir / "review" / f"{TASK_ID}.md").read_text(encoding="utf-8")
    derivation = page.split("## Derivation")[1].split("## Target evidence")[0]

    for step in cand.recipe.steps:
        assert f"{step.n}. {'**DP** ' if step.is_dp else ''}{step.claim}" in derivation
        if step.is_dp:
            assert f"   - Wrong alternative: {step.wrong_alternative}" in derivation
    fact = cand.facts.fact("f21")
    assert f"   - f21 ({fact.section}): “{fact.quote}”" in derivation
    k1 = next(k for k in cand.recipe.k_premises if k.id == "K1")
    assert f"   - K1 (K-premise, general biology): {k1.text}" in derivation
    target = cand.facts.fact(cand.recipe.target_fact_ids[0])
    assert f"“{target.quote}”" in page.split("## Target evidence")[1]


def test_the_page_lists_rubric_points_gate_verdicts_and_the_sampled_answers(run) -> None:
    ctx, cand = run
    review.write_review(ctx, [TASK_ID])
    page = (ctx.run_dir / "review" / f"{TASK_ID}.md").read_text(encoding="utf-8")

    for criterion in cand.recipe.criteria:
        assert f"| {criterion['id']} | {criterion['step']} | {criterion['points']} | " in page
    assert "Judge criteria carry 14 points" in page and "one of `prmt7_cko`, `ms54_protac`, `sgc3027`" in page
    for gate in get_args(GateName)[:-1]:
        assert f"| {gate} | pass | {gate} holds | $0.10 |" in page
    assert "| D | pass | p̂ 0.50" in page

    answers = page.split("## Closed-book panel answers")[1]
    assert "### gpt-6.1-sol: s 0.60 · s_core 1.00 · s_judge 0.00 · fail" in answers
    assert '"choice": "sgc3027"' in answers and "> Only the inhibitor leaves PRMT7 in place." in answers
    assert "Credited: none. Not credited: d1, d2, d3, d4, d5, d6, d7." in answers
    assert "### claude-sonnet-5-5: s 0.00 · s_core 0.00 · s_judge 0.00 · fail" in answers
    assert "Not a usable answer; the raw reply:\n\n````text\nI think it is the inhibitor.\n````" in answers
    assert "- Spend: $2.25" in page  # every call tagged <task_id>/…: 1.00 + 0.75 + 0.50
    assert f"Trial folder: `candidates/{TASK_ID}/v1/difficulty/closed_book/v1/gpt-6.1-sol/01`" in answers


def test_earlier_versions_say_where_they_stopped(run) -> None:
    ctx, cand = run
    v2 = cand.dir.parent / "v2"
    shutil.copytree(cand.dir, v2)
    failed = [
        GateResult(gate="S3", passed=True, summary="ok"),
        GateResult(gate="V1", passed=False, summary="f08 quote not found"),
    ]
    (cand.dir / "gates.json").write_text(json.dumps([r.model_dump() for r in failed]), encoding="utf-8")
    status = {"status": "accepted", "version": 2, "gate": None, "reason": None, "revisions": 1}
    (cand.dir.parent / "status.json").write_text(json.dumps(status), encoding="utf-8")

    review.write_review(ctx, [TASK_ID])
    page = (ctx.run_dir / "review" / f"{TASK_ID}.md").read_text(encoding="utf-8")
    assert "- Version: v2 (1 revision(s)), accepted" in page
    assert "- v1 stopped at V1: f08 quote not found" in page


# ------------------------------------------------------------------------------------ the index


def test_the_index_has_one_row_per_question_and_the_run_totals(run) -> None:
    ctx, _ = run
    review.write_review(ctx, [TASK_ID])
    index = (ctx.run_dir / "review" / "index.md").read_text(encoding="utf-8")

    row = (
        f"| [{TASK_ID}]({TASK_ID}.md) | {PAPER_ID} | F4 | backward | 0 | 10/10 pass "
        f"| 0.50 (gpt-6.1-sol 0.33 · claude-sonnet-5-5 0.67) | 1/6 | 2.25 |"
    )
    assert row in index
    assert "- Seeds: 2 written, 1 kept for the candidate loop; dropped: abstract_entails 1" in index
    assert "- Candidates: 2 generated: 1 accepted, 1 dropped" in index
    assert "- Spend: $5.00 over 6 calls (S0 $0.50, S1 $0.25, candidates $4.25); $5.00 per question" in index
    assert "| V4 | 2 of 2 |" in index and "| V5 | 2 of 2 |" in index
    assert "| V2 | 1 of 2 |" in index and "| D | 1 of 2 |" in index
    assert "| judge | 1 | 1 | 100.0% |" in index and "| generator | 3 | 0 | 0.0% |" in index


def test_survivors_count_a_candidate_dropped_outside_the_gates_nowhere() -> None:
    statuses = [
        {"status": "accepted"},
        {"status": "dropped", "gate": "S3"},
        {"status": "dropped", "gate": "V3"},
        {"status": "dropped", "gate": None},  # e.g. the architect refused
    ]
    survivors = review.survivors_per_gate(statuses)
    assert (survivors["S3"], survivors["leak"], survivors["V1"], survivors["V3"], survivors["D"]) == (
        2,
        2,
        2,
        1,
        1,
    )


# --------------------------------------------------------------------------------- verdicts.csv


def test_verdicts_start_empty_and_what_a_reviewer_wrote_is_kept(run) -> None:
    ctx, _ = run
    folder = review.write_review(ctx, [TASK_ID])
    path = folder / "verdicts.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        assert list(csv.reader(handle)) == [["task_id", "verdict", "note"], [TASK_ID, "", ""]]

    path.write_text(f'task_id,verdict,note\n{TASK_ID},accept,"clean, derivable"\n', encoding="utf-8")
    review.write_review(ctx, [TASK_ID])
    with path.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == [
            {"task_id": TASK_ID, "verdict": "accept", "note": "clean, derivable"}
        ]


def read_verdicts(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))[1:]


def test_a_verdict_of_a_question_no_longer_selected_is_kept_and_marked(run) -> None:
    ctx, _ = run
    path = ctx.run_dir / "review" / "verdicts.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        f"task_id,verdict,note\n{OTHER_TASK},reject,gold is wrong at step 2\n{TASK_ID},accept,\n",
        encoding="utf-8",
    )

    review.write_review(ctx, [TASK_ID])
    marked = [[TASK_ID, "accept", ""], [OTHER_TASK, "reject", "(no longer selected) gold is wrong at step 2"]]
    assert read_verdicts(path) == marked
    review.write_review(ctx, [TASK_ID])
    assert read_verdicts(path) == marked  # marked once, however often the bundle is written

    review.write_verdicts(path, [OTHER_TASK, TASK_ID])  # selected again: the mark comes off
    assert read_verdicts(path) == [[OTHER_TASK, "reject", "gold is wrong at step 2"], [TASK_ID, "accept", ""]]


def test_a_page_the_new_selection_leaves_out_is_removed(run) -> None:
    ctx, _ = run
    folder = ctx.run_dir / "review"
    folder.mkdir()
    (folder / f"{OTHER_TASK}.md").write_text("# an earlier selection's page\n", encoding="utf-8")
    (folder / "my_notes.md").write_text("a reviewer's own file\n", encoding="utf-8")

    review.write_review(ctx, [TASK_ID])

    assert sorted(path.name for path in folder.iterdir()) == [
        f"{TASK_ID}.md",
        "index.md",
        "my_notes.md",
        "verdicts.csv",
    ]


def test_the_index_lists_the_selection_shortfalls(run) -> None:
    ctx, _ = run
    review.write_review(ctx, [TASK_ID], ["only 1 of max_tasks=10 accepted"])
    index = (ctx.run_dir / "review" / "index.md").read_text(encoding="utf-8")
    assert "## Selection shortfalls\n\n- only 1 of max_tasks=10 accepted" in index
    review.write_review(ctx, [TASK_ID])
    assert "Selection shortfalls" not in (ctx.run_dir / "review" / "index.md").read_text(encoding="utf-8")


# ------------------------------------------------- what the gates record without deciding on it

HEADINGS = [
    "## The instruction, as the solver sees it",
    "## Gold answer",
    "## Derivation",
    "## Target evidence, withheld from the solver",
    "## Rubric",
    "## Gate verdicts",
    "## Closed-book panel answers (one sampled trial per model)",
    "## Architect's notes",
]
LEAK, STEM, BARE, PAIRS = (
    "## What the title and abstract already state",
    "## Question stem check (S5)",
    "## Answer with no rationale (V5)",
    "## Core criteria credited together",
)
SENTENCE = "PRMT7 bound p65 and restricted its nuclear translocation."


def set_details(cand, **details: dict[str, Any]) -> None:
    """Give the named gates of the stored gates.json these details ("leak", "S5", "V5")."""
    path = cand.dir / "gates.json"
    gates = json.loads(path.read_text(encoding="utf-8"))
    assert set(details) <= {gate["gate"] for gate in gates}
    for gate in gates:
        gate["details"] = details.get(gate["gate"], gate["details"])
    path.write_text(json.dumps(gates), encoding="utf-8")


def page_of(ctx, cand) -> str:
    return review.question_page(review.load_question(ctx.run_dir, cand.task_id), 0.0)


def headings(page: str) -> list[str]:
    return [line for line in page.splitlines() if line.startswith("## ")]


def section(page: str, heading: str) -> str:
    return page.split(heading + "\n\n")[1].split("\n\n## ")[0]


def claim_row(claim_id: str, state: str, **more: Any) -> dict[str, Any]:
    verdicts = {"public": ["entailed"] * 3, "partial": ["partial", "partial", "not_entailed"]}
    row = {
        "id": claim_id,
        "kind": "result" if claim_id == "target" else "graded",
        "text": f"the text of {claim_id}",
        "state": state,
        "cached": False,
        "votes": [{"model": GPT, "verdict": verdict} for verdict in verdicts.get(state, ["not_entailed"])],
        "stated": [],
        "missing": "",
        "missing_is_general_knowledge": None,
    }
    return row | more


def test_a_run_folder_written_before_the_new_keys_renders_the_page_as_before(run) -> None:
    ctx, cand = run
    before = page_of(ctx, cand)  # the fixture's gates carry no details but D's
    assert headings(before) == HEADINGS
    set_details(
        cand,  # the details the pilot's gates.json holds for these three gates
        leak={"claim": "PRMT7 loss raises p65.", "votes": [{"model": GPT, "verdict": "not_entailed"}]},
        S5={"issues": [], "checklist": {}, "gold_vs_facts": [], "unworkable": {"verdict": False}},
        V5={
            "floor": 0.33,
            "by_kind": {},
            "cases": [{"name": "no_rationale", "kind": "must_not_pass", "held": True, "credited": ["d2"]}],
        },
    )
    question = review.load_question(ctx.run_dir, cand.task_id)
    assert review.recorded_sections(question) == []
    assert review.question_page(question, 0.0) == before


def test_the_page_lists_the_public_and_partly_stated_claims_of_the_leak_gate(run) -> None:
    ctx, cand = run
    rows = [
        claim_row("target", "clear", stated=[], missing="the direction of the effect"),
        claim_row("gold", "public", stated=[SENTENCE, "A second\n  sentence."]),
        claim_row(
            "core:d2",
            "partial",
            text="Names that PRMT7 acts\nindependently of its methyltransferase activity.",
            stated=[SENTENCE],
            missing="that the restraint does not need the methyltransferase activity",
            missing_is_general_knowledge=True,
        ),
        claim_row("core:d4", "partial", missing="the binding partner", missing_is_general_knowledge=False),
        claim_row("core:d6", "partial"),  # no vote named a missing part
        claim_row("core:d7", "clear", missing="everything"),
    ]
    details = {"claim": "t", "votes": [], "claims": rows, "public": ["gold"], "decision": "pass"}
    set_details(cand, leak=details)
    page = page_of(ctx, cand)

    assert headings(page) == [*HEADINGS[:6], LEAK, *HEADINGS[6:]]
    text = section(page, LEAK)
    assert "(decision: pass)" in text
    assert (
        "- **the gold sentence**, public (entailed 3): the text of gold\n"
        f"  - Stated: “{SENTENCE}”\n"
        "  - Stated: “A second sentence.”\n"
        "- **core criterion d2**, partly stated (partial 2, not_entailed 1): Names that PRMT7 acts "
        "independently of its methyltransferase activity.\n"
        f"  - Stated: “{SENTENCE}”\n"
        "  - Not stated: that the restraint does not need the methyltransferase activity\n"
        "  - The vote calls the unstated part general knowledge: yes (recorded only)\n"
        "- **core criterion d4**, partly stated (partial 2, not_entailed 1): the text of core:d4\n"
        "  - Not stated: the binding partner\n"
        "  - The vote calls the unstated part general knowledge: no (recorded only)\n"
        "- **core criterion d6**, partly stated (partial 2, not_entailed 1): the text of core:d6\n"
        "  - The vote calls the unstated part general knowledge: not said (recorded only)"
    ) in text
    assert "target claim" not in text and "d7" not in text  # a clear claim is not listed
    assert not re.search(r"<[A-Za-z/!]", page)


def test_a_public_target_is_listed_and_clear_claims_alone_add_no_leak_section(run) -> None:
    ctx, cand = run
    fatal = claim_row("target", "public", stated=[SENTENCE])
    set_details(cand, leak={"claims": [fatal], "public": ["target"], "decision": "fatal"})
    text = section(page_of(ctx, cand), LEAK)
    assert "(decision: fatal)" in text
    line = f"- **the target claim**, public (entailed 3): the text of target\n  - Stated: “{SENTENCE}”"
    assert line in text
    assert "general knowledge:" not in text  # the flag belongs to claims that are not public

    # every family's leak result has the target row; a clear target is the usual case and adds nothing
    set_details(cand, leak={"claims": [claim_row("target", "clear")], "public": [], "decision": "pass"})
    assert LEAK not in page_of(ctx, cand)


def test_the_page_lists_the_stem_entries_kept_dropped_and_the_dps_with_none(run) -> None:
    ctx, cand = run
    kept = {"step": 2, "part": "a", "quote": "whether the catalytic\nactivity is needed", "why": "names it"}
    fixed = "the quote is part of the contract's fixed request"
    no_part = "the entry does not say which part, a or b, the quote falls under"
    dropped = [
        {"step": 1, "part": "b", "quote": "the reasoning that excludes", "why": "", "reason": fixed},
        {"step": 3, "part": "", "quote": "the three perturbations", "why": "lists them", "reason": no_part},
    ]
    set_details(
        cand,
        S5={"issues": [], "stem": [kept], "stem_dropped": dropped, "stem_missing": [3], "stem_forced": False},
    )
    page = page_of(ctx, cand)

    assert headings(page) == [*HEADINGS[:6], STEM, *HEADINGS[6:]]
    text = section(page, STEM)
    assert "Recorded only, unless `stages.critic.stem_blocking` is on.\n\n" in text
    assert "failed S5 on the stem check alone" not in text
    assert (
        "Kept (1):\n\n- step 2, part a: “whether the catalytic activity is needed” — names it\n\n"
        "Dropped (2):\n\n"
        "- step 1, part b: “the reasoning that excludes”\n"
        "  - Dropped: the quote is part of the contract's fixed request\n"
        "- step 3, no part given: “the three perturbations” — lists them\n"
        "  - Dropped: the entry does not say which part, a or b, the quote falls under\n\n"
        "Decision points with no entry: step 3."
    ) in text


def test_a_clean_stem_check_says_so_and_a_forced_failure_is_named(run) -> None:
    ctx, cand = run
    set_details(cand, S5={"stem": [], "stem_dropped": [], "stem_missing": [], "stem_forced": True})
    text = section(page_of(ctx, cand), STEM)
    assert "is on. This version failed S5 on the stem check alone.\n\n" in text
    assert text.endswith("Kept: none.\n\nDropped: none.\n\nEvery decision point has an entry.")

    set_details(cand, S5={"stem_missing": [1, 2, 3]})  # a reply with no entry at all
    assert section(page_of(ctx, cand), STEM).endswith(
        "Kept: none.\n\nDropped: none.\n\nDecision points with no entry: step 1, step 2, step 3."
    )


def v5_case(name: str, **more: Any) -> dict[str, Any]:
    case = {
        "name": name,
        "kind": "must_not_pass",
        "held": False,
        "rule": "does not pass and earns no judge points (its rationale is empty)",
        "s": 0.72,
        "s_core": 1.0,
        "s_judge": 4 / 14,
        "credited": ["d2"],
        "evidence": {"d2": '"choice": "sgc3027"'},
        "answer_only": True,
        "paid": ["d2"],
        "paid_from": {"d2": "choice"},
    }
    return case | more


def test_the_page_shows_what_an_answer_with_no_rationale_was_paid_for(run) -> None:
    ctx, cand = run
    cases = [
        v5_case("no_rationale", paid=["d2", "d6"], paid_from={"d2": "choice", "d6": ""}),
        v5_case("paraphrase", answer_only=False),  # it has a rationale: its credits are not shown here
        v5_case("bare_but_unpaid", paid=[], paid_from={}),
    ]
    set_details(cand, V5={"floor": 0.33, "cases": cases, "core_pairs": []})
    page = page_of(ctx, cand)

    assert headings(page) == [*HEADINGS[:6], BARE, *HEADINGS[6:]]
    text = section(page, BARE)
    d2, d6 = (next(c for c in cand.recipe.criteria if c["id"] == name) for name in ("d2", "d6"))
    assert "In F1–F5 the core already scores those fields" in text
    assert (
        "`no_rationale` (must_not_pass): s_judge 0.29; the rule is: does not pass and earns no judge points "
        "(its rationale is empty) (BROKEN).\n\n"
        "| paid | points | answer field | judge's quote | criterion |\n|---|---|---|---|---|\n"
        f'| d2 | 4 | `choice` | “"choice": "sgc3027"” | {d2["text"]} |\n'
        f"| d6 | 3 | no single field |  | {d6['text']} |"
    ) in text
    assert "paraphrase" not in text and "bare_but_unpaid" not in text


def test_an_answer_only_case_that_was_paid_nothing_adds_no_section(run) -> None:
    ctx, cand = run
    held = v5_case("no_rationale", held=True, paid=[], paid_from={}, credited=[], evidence={})
    set_details(cand, V5={"cases": [held, v5_case("paraphrase", answer_only=False)]})
    assert BARE not in page_of(ctx, cand)

    kept_bar = v5_case("no_rationale", held=True, rule="does not pass and s_judge ≤ 0.30")  # F6, F7
    set_details(cand, V5={"cases": [kept_bar]})
    assert "the rule is: does not pass and s_judge ≤ 0.30 (held)." in section(page_of(ctx, cand), BARE)


def test_an_answer_only_case_whose_rule_was_not_measured_is_listed_with_its_rule_alone(run) -> None:
    """A contradiction sets every verdict to "no": the case holds and is paid nothing, yet nothing was
    learned about the criteria, so the page says so (the rule carries `separation.NOT_MEASURED`)."""
    ctx, cand = run
    rule = (
        "does not pass and earns no judge points (its rationale is empty); "
        f"{separation.NOT_MEASURED}: the grader's status was 'contradiction', which credits no criterion"
    )
    unmeasured = v5_case(
        "no_rationale", held=True, rule=rule, s_judge=0.0, credited=[], evidence={}, paid=[], paid_from={}
    )
    unpaid = v5_case("bare_but_unpaid", held=True, credited=[], evidence={}, paid=[], paid_from={})
    set_details(cand, V5={"cases": [unmeasured, unpaid]})
    text = section(page_of(ctx, cand), BARE)

    assert f"`no_rationale` (must_not_pass): s_judge 0.00; the rule is: {rule} (held)." in text
    assert "| paid |" not in text and "bare_but_unpaid" not in text  # no table for a case paid nothing

    paid_too = v5_case("no_rationale", rule=rule)  # an old `paid` key beside the marker still shows its table
    set_details(cand, V5={"cases": [paid_too]})
    assert "| d2 | 4 | `choice` |" in section(page_of(ctx, cand), BARE)


QUOTE = "PRMT7 holds p65 in the cytoplasm, so its loss releases p65 into the nucleus."


def core_grading(k1: str, k2: str, *, status: str = "ok", quotes: tuple[str, str] = (QUOTE, QUOTE)) -> dict:
    """A grading of two core criteria and one judged one; a credited criterion quotes its `quotes` entry."""

    def criterion(name: str, verdict: str, quote: str, core: bool = True) -> dict[str, Any]:
        evidence = quote if verdict == "yes" else ""
        vote = {"model": GPT, "verdict": verdict, "evidence": evidence, "valid": True}
        return {"id": name, "points": 4, "core": core, "verdict": verdict, "votes": [vote]}

    k1, k2 = criterion("k1", k1, quotes[0]), criterion("k2", k2, quotes[1])
    criteria = [k1, k2, criterion("n1", "yes", "x", core=False)]
    return {"status": status, "passed": False, "s": 0.5, "s_core": 0.5, "s_judge": 0.5, "criteria": criteria}


TRIAL_FOLDERS = [  # where the gates store gradings (docs/pipeline.md §1), after V2's one gold folder
    "separation/case_{n}",
    "wellposed/openbook/gpt-6.1-sol/{n:02d}",
    "difficulty/closed_book/v1/claude-sonnet-5-5/1{n:02d}",
    "difficulty/prior_only/prior/gpt-6.1-sol/{n:02d}",
]


def write_gradings(cand, gradings: list[dict]) -> None:
    """Spread gradings over the folders the gates use: V2's gold, then V5's cases, V2's panel, D's trials."""
    for n, grading in enumerate(gradings):
        folder = cand.dir / ("wellposed/gold" if n == 0 else TRIAL_FOLDERS[n % 4].format(n=n))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "grading.json").write_text(json.dumps(grading), encoding="utf-8")


def test_stored_gradings_reads_every_gate_folder_and_never_the_probes(run) -> None:
    ctx, cand = run
    write_gradings(cand, [core_grading("yes", "yes") for _ in range(10)])
    probe = cand.dir / "probes" / "prior" / "trial"
    probe.mkdir(parents=True)
    (probe / "grading.json").write_text(json.dumps(core_grading("yes", "yes")), encoding="utf-8")
    cut = cand.dir / "separation" / "cut_short"
    cut.mkdir()
    (cut / "grading.json").write_text('{"status": "ok", "criteria": [', encoding="utf-8")

    written = {  # gradings per folder: the ten written here, and the fixture's two sampled D trials
        "separation": 2 + 1,  # one of them cut short
        "wellposed/gold": 1,
        "wellposed/openbook": 3,
        "difficulty/closed_book": 2 + 2,
        "difficulty/prior_only": 2,
        "probes": 1,
    }
    for folder, count in written.items():
        assert len(list((cand.dir / folder).rglob("grading.json"))) == count, folder

    gradings = review.stored_gradings(cand.dir)
    assert len(gradings) == 10 + 2  # not the probe's, not the unreadable one
    assert sum(any(c["id"] == "k1" for c in grading["criteria"]) for grading in gradings) == 10


def test_a_core_pair_credited_together_from_one_quote_is_listed(run) -> None:
    ctx, cand = run
    both = [core_grading("yes", "yes") for _ in range(8)]
    contained = [core_grading("yes", "yes", quotes=(QUOTE, f"First, {QUOTE.lower()}  And more."))] * 2
    other_quote = [core_grading("yes", "yes", quotes=(QUOTE, "A different sentence of the answer."))] * 2
    one_way = [core_grading("yes", "no")]  # k1 alone once: the pair is still one-way inseparable
    neither = [core_grading("no", "no")] * 3
    not_ok = [core_grading("yes", "yes", status="contradiction")] * 5
    write_gradings(cand, both + contained + other_quote + one_way + neither + not_ok)
    page = page_of(ctx, cand)

    assert headings(page) == [*HEADINGS[:6], PAIRS, *HEADINGS[6:]]
    text = section(page, PAIRS)
    # 16 of those written here, and the fixture's one usable D trial
    assert text.startswith("Over the 17 stored gradings of this version with status ok")
    assert "credited together at least 10 times, from one quote in at least 80% of those" in text
    assert "Recorded only: no gate fails on it." in text
    assert (
        "| pair | judged both | credited both | from one quote | credited alone | shared quote |\n"
        "|---|---|---|---|---|---|\n"
        f"| k1, k2 | 16 | 12 | 10 (83%) | k1 1 · k2 0 | “{QUOTE}” |"
    ) in text
    assert "n1" not in text  # a judged criterion is in no pair


@pytest.mark.parametrize(
    "gradings",
    [
        [core_grading("yes", "yes")] * 9,  # one co-credit short of the threshold
        [core_grading("yes", "yes")] * 7 + [core_grading("yes", "yes", quotes=(QUOTE, "Another one."))] * 3,
        [core_grading("yes", "yes")] * 12 + [core_grading("yes", "no"), core_grading("no", "yes")],
        [core_grading("yes", "yes", status="contradiction")] * 12,
    ],
    ids=["nine_times", "seventy_percent_one_quote", "each_credited_alone", "no_ok_grading"],
)
def test_a_core_pair_below_a_threshold_adds_no_section(run, gradings) -> None:
    ctx, cand = run
    write_gradings(cand, gradings)
    assert review.flagged_core_pairs(review.stored_gradings(cand.dir)) == []
    assert review.core_pairs_section(cand.dir) == ""
    assert headings(page_of(ctx, cand)) == HEADINGS


def test_the_core_pair_thresholds_are_the_gate_modules(run) -> None:
    ctx, cand = run
    assert (review.separation.CORE_PAIR_MIN_BOTH, review.separation.CORE_PAIR_SAME_QUOTE_PERCENT) == (10, 80)
    gradings = [core_grading("yes", "yes")] * 10
    assert review.flagged_core_pairs(gradings) == [
        pair for pair in review.separation.core_pairs(gradings) if pair["flagged"]
    ]
    assert [pair["pair"] for pair in review.flagged_core_pairs(gradings)] == [["k1", "k2"]]


def test_the_recorded_sections_come_in_gate_order_after_the_verdicts(run) -> None:
    ctx, cand = run
    set_details(
        cand,
        leak={"claims": [claim_row("core:d2", "public", stated=[SENTENCE])], "decision": "feedback"},
        S5={"stem": [], "stem_dropped": [], "stem_missing": []},
        V5={"cases": [v5_case("no_rationale")]},
    )
    write_gradings(cand, [core_grading("yes", "yes")] * 10)
    review.write_review(ctx, [TASK_ID])
    page = (ctx.run_dir / "review" / f"{TASK_ID}.md").read_text(encoding="utf-8")
    assert headings(page) == [*HEADINGS[:6], LEAK, STEM, BARE, PAIRS, *HEADINGS[6:]]
    assert not re.search(r"<[A-Za-z/!]", page)


def test_the_sections_read_the_keys_the_gates_write(run) -> None:
    """The details as the leak gate, S5 and V5 build them today, not as this file spells them."""
    ctx, cand = run
    abstract = f"Background. {SENTENCE} More."
    votes = [
        {
            "model": GPT,
            "stated": [SENTENCE],
            "missing": "the methyltransferase independence",
            "verdict": verdict,
            "missing_is_general_knowledge": True,
        }
        for verdict in ("partial", "partial", "not_entailed")
    ]
    claim = build.LeakClaim("core:d2", "graded", build.CORE_ROLE, "PRMT7 holds p65 without enzyme activity.")
    row = build._claim_row(claim, Entailment(entailed=False, votes=votes), False, abstract)

    question = cand.recipe.question
    quoted = " ".join(question.split()[:6])  # "Which of the three perturbations was applied"
    stem = [
        critic.StemClause(step=1, part="a", quote=quoted, why="names the candidates"),
        critic.StemClause(step=4, part="a", quote=quoted, why="step 4 is no decision point"),
    ]
    kept, dropped, missing = critic.stem_entries(cand.recipe, stem)

    envelope = {"answer": {"choice": "sgc3027"}, "rationale": ""}
    case = AnswerCase(name="no_rationale", kind="must_not_pass", answer=envelope, note="the answer alone")
    quote = '"choice": "sgc3027"'
    graded = [
        {
            "id": c["id"],
            "points": c["points"],
            "core": False,
            "verdict": "yes" if c["id"] == "d2" else "no",
            "votes": [{"model": GPT, "verdict": "yes", "evidence": quote, "valid": True}] * (c["id"] == "d2"),
        }
        for c in cand.recipe.criteria
    ]
    scores = {"s": 0.71, "s_core": 1.0, "s_judge": 4 / 14, "passed": True}
    grading = scores | {"status": "ok", "criteria": graded}
    rule = "does not pass and earns no judge points (its rationale is empty)"
    record = separation._case_record(case, grading, False, rule)

    set_details(
        cand,
        leak={"claims": [row], "public": [], "partial": ["core:d2"], "decision": "pass"},
        S5={"stem": kept, "stem_dropped": dropped, "stem_missing": missing, "stem_forced": False},
        V5={"cases": [record], "core_pairs": separation.core_pairs([grading])},
    )
    page = page_of(ctx, cand)

    assert headings(page) == [*HEADINGS[:6], LEAK, STEM, BARE, *HEADINGS[6:]]
    assert (
        "- **core criterion d2**, partly stated (partial 2, not_entailed 1): PRMT7 holds p65 without "
        f"enzyme activity.\n  - Stated: “{SENTENCE}”\n  - Not stated: the methyltransferase independence\n"
        "  - The vote calls the unstated part general knowledge: yes (recorded only)"
    ) in section(page, LEAK)
    stem_text = section(page, STEM)
    assert len(kept) + len(dropped) == 2 and dropped[-1]["reason"] == "step 4 is not a decision point"
    for entry in kept:
        assert f"- step {entry['step']}, part a: “{quoted}” — {entry['why']}" in stem_text
    for entry in dropped:
        assert f"“{quoted}” — {entry['why']}\n  - Dropped: {entry['reason']}" in stem_text
    assert "Decision points with no entry: step 2, step 3." in stem_text
    assert f"| d2 | 4 | `choice` | “{quote}” | " in section(page, BARE)
