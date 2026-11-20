"""Tests for the candidate loop and the M1 stages in run.py (docs/pipeline.md §1, §4, §5; PLAN §3).

The architect and the gates are replaced by scripted fakes: the fake S3 copies the hand-built F4 example
into the version folder (so package and review have a real task folder), and every other gate passes unless
the test scripts a result for (version, gate). The run folder holds the fixture paper and its fact sheet
(tests/m1_helpers.py); no model is called and nothing reads /lfs.
"""

from __future__ import annotations

import json
import logging
import shutil
import tomllib
from pathlib import Path
from typing import Any

import pytest
from m1_helpers import (
    EXAMPLE_TASK,
    PAPER_ID,
    TASK_ID,
    fake_context,
    fixture_extraction,
    fixture_facts,
    fixture_paper,
    fixture_recipe,
    fixture_seed,
    write_paper_dir,
)

from p2c_task_re import llm, records, run
from p2c_task_re.config import Config
from p2c_task_re.context import Context, StageError
from p2c_task_re.grading import grade
from p2c_task_re.ledger import BudgetExceeded, CallRecord
from p2c_task_re.records import GateResult, Seed
from p2c_task_re.stages import architect, build, facts, package, select

GATE_NAMES = [name for name, _ in run.GATES]
Outcome = GateResult | BaseException


# ----------------------------------------------------------------------------------------- fakes


def no_model(*_: Any) -> str:
    raise AssertionError("the loop tests make no model call")


def configure(cfg: Config, *, pilot: dict[str, Any] | None = None, **candidate: Any) -> Config:
    """The pilot config with `stages.candidate` and `pilot` settings replaced."""
    stages = cfg.stages.model_copy(update={"candidate": cfg.stages.candidate.model_copy(update=candidate)})
    assert cfg.pilot is not None
    return cfg.model_copy(update={"stages": stages, "pilot": cfg.pilot.model_copy(update=pilot or {})})


def kept(seed: Seed, **update: Any) -> Seed:
    return seed.model_copy(update={"status": "kept", "reason": None, **update})


def setup_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seeds: list[Seed] | None = None, **candidate: Any
) -> Context:
    """A run folder after S0 and S1: the fixture paper, its facts.json and seeds.jsonl."""
    ctx = fake_context(tmp_path, monkeypatch, no_model)
    ctx.cfg = configure(ctx.cfg, **candidate)
    write_paper_dir(tmp_path)
    select.write_seeds(ctx.run_dir, seeds or [kept(fixture_seed())])
    monkeypatch.setattr(build, "paper_split", lambda ctx, paper_id: "train")  # the manifest is on /lfs
    return ctx


def fake_architect(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple],
    *,
    cost: float = 0.0,
    refuse_at: int | None = None,
    raises: dict[int, BaseException] | None = None,
) -> None:
    """write_recipe → the fixture recipe for the candidate; records (version, previous version, feedback).
    `refuse_at` makes that version a StageError, `raises` that version's call raise the given error."""

    def write_recipe(ctx, seed, sheet, paper_dir, *, task_id, version, previous=None, feedback=()):
        calls.append(("S2", task_id, version, previous.version if previous else None, list(feedback)))
        if cost:
            ctx.ledger.record(
                CallRecord(
                    role="generator",
                    tag=f"{task_id}/v{version}/S2",
                    provider="anthropic",
                    model_requested="claude-sonnet-5-5",
                    cost_usd=cost,
                )
            )
        if version == refuse_at:
            raise StageError("generator refused (other)")
        if error := (raises or {}).get(version):
            raise error
        update = {"task_id": task_id, "seed_id": seed.seed_id, "version": version}
        return fixture_recipe().model_copy(update=update)

    monkeypatch.setattr(architect, "write_recipe", write_recipe)


def fake_gates(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple],
    outcomes: dict[tuple[int, str], Outcome] | None = None,
    *,
    cost: float = 0.0,
    task_outcomes: dict[tuple[str, int, str], Outcome] | None = None,
) -> None:
    """Every gate passes at `cost`, except a scripted (version, gate) result or exception, or one scripted
    for one candidate only: (task_id, version, gate)."""
    outcomes = outcomes or {}
    task_outcomes = task_outcomes or {}

    def gate_for(name: str):
        def gate(ctx: Context, cand) -> GateResult:
            calls.append((name, cand.task_id, cand.version))
            if name == "S3":
                shutil.copytree(EXAMPLE_TASK, cand.dir, dirs_exist_ok=True)
            outcome = task_outcomes.get(
                (cand.task_id, cand.version, name), outcomes.get((cand.version, name))
            )
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome or GateResult(gate=name, passed=True, summary=f"{name} holds", cost_usd=cost)

        return gate

    monkeypatch.setattr(run, "GATES", tuple((name, gate_for(name)) for name in GATE_NAMES))


def fail(gate: str, feedback: str | None = "fix it", *, fatal: bool = False) -> GateResult:
    return GateResult(gate=gate, passed=False, summary=f"{gate} failed", feedback=feedback, fatal=fatal)


def status(ctx: Context, task_id: str = TASK_ID) -> dict[str, Any]:
    return json.loads((ctx.run_dir / "candidates" / task_id / "status.json").read_text(encoding="utf-8"))


def gates_of(ctx: Context, version: int, task_id: str = TASK_ID) -> list[dict[str, Any]]:
    path = ctx.run_dir / "candidates" / task_id / f"v{version}" / "gates.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gate_calls(calls: list[tuple]) -> list[tuple]:
    return [call for call in calls if call[0] != "S2"]


# ---------------------------------------------------------------------------------------- task ids


def test_task_ids_count_within_paper_family_and_direction() -> None:
    seed = fixture_seed()
    seeds = [
        kept(seed, seed_id="a"),
        seed.model_copy(update={"seed_id": "dropped", "status": "dropped", "reason": "abstract_entails"}),
        kept(seed, seed_id="b"),
        kept(seed, seed_id="c", family="F2", direction="forward"),
        kept(seed, seed_id="d", family="F5", direction=None),
        kept(seed, seed_id="e", paper_id="2026.02.17.706358"),
    ]
    jobs = run.candidate_seeds(seeds)
    assert {task_id: seed.seed_id for task_id, seed in jobs.items()} == {
        f"{PAPER_ID}-f4-bwd-01": "a",
        f"{PAPER_ID}-f4-bwd-02": "b",
        f"{PAPER_ID}-f2-fwd-01": "c",
        f"{PAPER_ID}-f5-01": "d",
        "2026.02.17.706358-f4-bwd-01": "e",
    }
    for task_id, seed in jobs.items():  # the packager reads the paper id back from the task id
        assert package.paper_id_of(task_id, seed.family, seed.direction) == seed.paper_id


# ------------------------------------------------------------------------------------- the loop


def test_a_candidate_that_passes_every_gate_is_accepted(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, cost=0.5)

    run.candidates_stage(ctx)

    assert status(ctx) == {
        "status": "accepted",
        "version": 1,
        "gate": None,
        "reason": None,
        "cost_usd": 5.0,
        "revisions": 0,
    }
    assert gate_calls(calls) == [(name, TASK_ID, 1) for name in GATE_NAMES]
    assert [result["gate"] for result in gates_of(ctx, 1)] == GATE_NAMES
    version = ctx.run_dir / "candidates" / TASK_ID / "v1"
    assert json.loads((version / "recipe.json").read_text())["seed_id"] == fixture_seed().seed_id


def test_a_revision_gets_the_failing_feedback_in_full_and_one_line_per_earlier_version(
    tmp_path, monkeypatch
) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "V3"): fail("V3", "A: K1 fails"), (2, "V4"): fail("V4", "B: re-key")})

    run.candidates_stage(ctx)

    architect_calls = [call for call in calls if call[0] == "S2"]
    assert architect_calls == [
        ("S2", TASK_ID, 1, None, []),
        ("S2", TASK_ID, 2, 1, ["A: K1 fails"]),
        ("S2", TASK_ID, 3, 2, [f"v1 failed V3: V3 failed ({run.FIXED})", "B: re-key"]),
    ]
    assert [result["gate"] for result in gates_of(ctx, 1)] == [
        "S3",
        "leak",
        "V1",
        "V3",
    ]  # stops at the failure
    assert [result["gate"] for result in gates_of(ctx, 2)][0] == "S3"  # a new version starts from S3 again
    assert len(gates_of(ctx, 3)) == len(GATE_NAMES)
    assert (status(ctx)["status"], status(ctx)["version"], status(ctx)["revisions"]) == ("accepted", 3, 2)


def test_a_revision_starts_from_the_version_that_got_furthest(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch, max_revisions=3)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    outcomes = {
        (1, "V4"): fail("V4", "v1: add the constraint"),
        (2, "S3"): fail("S3", "v2: a cue word"),  # the revision of v1 regressed
        (3, "V4"): fail("V4", "v3: add another constraint"),  # back to V4: a tie, so the latest wins
    }
    fake_gates(monkeypatch, calls, outcomes)

    run.candidates_stage(ctx)

    architect_calls = [call[2:] for call in calls if call[0] == "S2"]
    # Oldest version first (architect.md: "Problems, oldest first"), and "already fixed" only for an older
    # version whose gate the base got past: v2's regression and v1's tie are not.
    assert architect_calls == [
        (1, None, []),
        (2, 1, ["v1: add the constraint"]),
        (3, 1, ["v1: add the constraint", f"v2 failed S3: S3 failed ({run.AVOID})"]),
        (
            4,
            3,
            [
                f"v1 failed V4: V4 failed ({run.AVOID})",
                f"v2 failed S3: S3 failed ({run.FIXED})",
                "v3: add another constraint",
            ],
        ),
    ]
    assert (status(ctx)["status"], status(ctx)["version"]) == ("accepted", 4)


def test_the_best_version_is_the_furthest_through_the_gates_then_the_latest() -> None:
    recipe = fixture_recipe()
    attempts = [
        run.Attempt(n, recipe, fail(gate)) for n, gate in [(1, "S5"), (2, "V3"), (3, "S5"), (4, "S3")]
    ]
    assert run.best_attempt([]) is None
    assert run.best_attempt(attempts).version == 3
    assert run.best_attempt(attempts[:2]).version == 1
    assert run.revision_feedback(attempts[:1], attempts[0]) == ["fix it"]
    # base v3 (S5): v1 tied at S5 (not fixed), v2 failed V3 before S5 (fixed), v4 regressed to S3 later
    assert run.revision_feedback(attempts, attempts[2]) == [
        f"v1 failed S5: S5 failed ({run.AVOID})",
        f"v2 failed V3: V3 failed ({run.FIXED})",
        "fix it",
        f"v4 failed S3: S3 failed ({run.AVOID})",
    ]


def test_a_withdrawal_drops_the_candidate_at_s2_with_its_reason(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls, raises={2: architect.Withdrawn("the options share every readout")})
    fake_gates(monkeypatch, calls, {(1, "S5"): fail("S5", "invent a discriminator")})

    run.candidates_stage(ctx)

    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["version"]) == ("dropped", "S2", 2)
    assert status(ctx)["reason"] == "architect withdrew: the options share every readout"
    assert not (ctx.run_dir / "candidates" / TASK_ID / "v2").exists()


def test_an_unworkable_s5_verdict_drops_the_candidate_with_its_reason(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    unworkable = GateResult(
        gate="S5",
        passed=False,
        summary="unworkable: every fix needs the withheld target",
        feedback="S5 critic review:\n- [unworkable] no revision from these facts can fix it",
        fatal=True,
    )
    fake_gates(monkeypatch, calls, {(1, "S5"): unworkable})

    run.candidates_stage(ctx)

    assert sum(call[0] == "S2" for call in calls) == 1  # no revision
    assert (status(ctx)["gate"], status(ctx)["reason"]) == (
        "S5",
        "unworkable: every fix needs the withheld target",
    )


def test_a_fatal_failure_drops_without_a_revision(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "leak"): fail("leak", None, fatal=True)})

    run.candidates_stage(ctx)

    assert sum(call[0] == "S2" for call in calls) == 1
    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["reason"]) == (
        "dropped",
        "leak",
        "leak failed",
    )
    assert status(ctx)["revisions"] == 0


def test_a_stage_error_in_a_gate_is_a_failed_gate_without_feedback(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "S5"): StageError("critic refused (bio)")})

    run.candidates_stage(ctx)

    last = gates_of(ctx, 1)[-1]
    assert (last["gate"], last["passed"], last["feedback"]) == ("S5", False, None)
    assert last["summary"] == "no usable model reply: critic refused (bio)"
    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["version"]) == ("dropped", "S5", 1)
    assert sum(call[0] == "S2" for call in calls) == 1  # no revision spent on it


def test_an_architect_stage_error_drops_the_candidate_at_s2(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls, refuse_at=2)
    fake_gates(monkeypatch, calls, {(1, "V1"): fail("V1", "quote q3 does not locate")})

    run.candidates_stage(ctx)

    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["version"]) == ("dropped", "S2", 2)
    assert status(ctx)["reason"] == "architect: generator refused (other)"
    assert not (ctx.run_dir / "candidates" / TASK_ID / "v2").exists()


def test_the_revision_cap_drops_the_candidate(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch, max_revisions=2)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(n, "V1"): fail("V1", f"quote {n}") for n in (1, 2, 3, 4)})

    run.candidates_stage(ctx)

    assert [call[2] for call in calls if call[0] == "S2"] == [1, 2, 3]
    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["revisions"]) == ("dropped", "V1", 2)
    assert status(ctx)["reason"] == "2 revision(s) used; last: V1 failed"


def test_the_spend_cap_drops_the_candidate_before_the_next_step(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch, max_usd=1.0)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls, cost=0.5)
    fake_gates(monkeypatch, calls, cost=0.25)

    run.candidates_stage(ctx)

    assert gate_calls(calls) == [("S3", TASK_ID, 1), ("leak", TASK_ID, 1)]  # $0.50 + 2 × $0.25
    assert (status(ctx)["status"], status(ctx)["gate"], status(ctx)["cost_usd"]) == ("dropped", "V1", 1.0)
    assert status(ctx)["reason"] == "spend cap: $1.00 of $1.00 spent before V1"


def test_resume_skips_finished_gates_and_finished_candidates(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "V5"): BudgetExceeded("spent $10.00 of the $10.00 budget")})
    with pytest.raises(BudgetExceeded):
        run.candidates_stage(ctx)
    assert [result["gate"] for result in gates_of(ctx, 1)] == GATE_NAMES[: GATE_NAMES.index("V5")]
    assert not (ctx.run_dir / "candidates" / TASK_ID / "status.json").exists()

    calls.clear()
    fake_gates(monkeypatch, calls)
    run.candidates_stage(ctx)
    assert calls == [(name, TASK_ID, 1) for name in ("V5", "V2", "D")]  # no S2: v1/recipe.json exists
    assert status(ctx)["status"] == "accepted"

    calls.clear()
    run.candidates_stage(ctx)
    assert calls == []  # status.json: the candidate is finished


def test_an_api_error_leaves_only_that_candidate_unfinished_for_a_resume(
    tmp_path, monkeypatch, caplog
) -> None:
    seed = fixture_seed()
    ctx = setup_run(tmp_path, monkeypatch, [kept(seed, seed_id=f"s{n}") for n in (1, 2, 3)])
    first, second, third = (f"{PAPER_ID}-f4-bwd-0{n}" for n in (1, 2, 3))
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    api_error = llm.LLMError("anthropic claude-sonnet-5-5 call for role 'critic' failed: APITimeoutError")
    fake_gates(monkeypatch, calls, task_outcomes={(first, 1, "S5"): api_error})

    with caplog.at_level(logging.INFO, logger="p2c_task_re.run"):
        run.candidates_stage(ctx)

    assert not (ctx.run_dir / "candidates" / first / "status.json").exists()
    assert [result["gate"] for result in gates_of(ctx, 1, first)] == GATE_NAMES[: GATE_NAMES.index("S5")]
    assert status(ctx, second)["status"] == status(ctx, third)["status"] == "accepted"
    assert "1 interrupted by API errors" in caplog.text
    assert "APITimeoutError" in caplog.text

    calls.clear()
    fake_gates(monkeypatch, calls)
    run.candidates_stage(ctx)  # the resume retries the failed gate and goes on from there
    assert calls == [(name, first, 1) for name in GATE_NAMES[GATE_NAMES.index("S5") :]]
    assert status(ctx, first)["status"] == "accepted"


def test_an_api_error_in_the_architect_leaves_the_candidate_unfinished(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls, raises={2: llm.LLMError("openai gpt call failed: BadRequestError")})
    fake_gates(monkeypatch, calls, {(1, "V1"): fail("V1", "quote q3 does not locate")})

    run.candidates_stage(ctx)

    assert not (ctx.run_dir / "candidates" / TASK_ID / "status.json").exists()
    assert not (ctx.run_dir / "candidates" / TASK_ID / "v2").exists()

    calls.clear()
    fake_architect(monkeypatch, calls)
    run.candidates_stage(ctx)
    assert calls[0] == ("S2", TASK_ID, 2, 1, ["quote q3 does not locate"])
    assert (status(ctx)["status"], status(ctx)["version"]) == ("accepted", 2)


def test_a_bug_in_one_candidate_lets_the_others_finish_then_is_raised(tmp_path, monkeypatch) -> None:
    seed = fixture_seed()
    ctx = setup_run(tmp_path, monkeypatch, [kept(seed, seed_id=f"s{n}") for n in (1, 2, 3)])
    first, *others = (f"{PAPER_ID}-f4-bwd-0{n}" for n in (1, 2, 3))
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, task_outcomes={(first, 1, "V1"): KeyError("options")})

    with pytest.raises(KeyError, match="options"):
        run.candidates_stage(ctx)

    assert not (ctx.run_dir / "candidates" / first / "status.json").exists()
    assert all(status(ctx, task_id)["status"] == "accepted" for task_id in others)


def test_candidates_run_concurrently_each_through_its_own_gates(tmp_path, monkeypatch) -> None:
    seed = fixture_seed()
    seeds = [kept(seed, seed_id=f"s{n}") for n in (1, 2, 3)]
    ctx = setup_run(tmp_path, monkeypatch, seeds)
    ctx.cfg = ctx.cfg.model_copy(update={"concurrency": 3})
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "V2"): fail("V2", None)})

    run.candidates_stage(ctx)

    task_ids = [f"{PAPER_ID}-f4-bwd-0{n}" for n in (1, 2, 3)]
    assert all(status(ctx, task_id)["gate"] == "V2" for task_id in task_ids)
    for task_id in task_ids:
        assert [call[0] for call in gate_calls(calls) if call[1] == task_id] == GATE_NAMES[:-1]


def test_select_is_skipped_once_seeds_jsonl_exists(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(select, "select_stage", no_model)
    run.select_stage(ctx)  # seeds.jsonl was written by setup_run


def test_select_without_the_fact_sheets_says_to_run_facts_first(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    (ctx.run_dir / "seeds.jsonl").unlink()
    monkeypatch.setattr(select, "select_stage", no_model)
    with pytest.raises(run.PipelineError, match="no facts.json for .*run the facts stage before select"):
        run.select_stage(ctx)  # the pilot's other four papers have no facts.json


def test_a_fresh_run_folder_runs_the_real_facts_and_select_stages(tmp_path, monkeypatch) -> None:
    """On an empty run folder S1 runs first — it writes the paper material from the corpus
    and facts.json — then S0 reads them, drops the seeds the sheet does not support before it chooses, and
    writes seeds.jsonl. Every file a resume reads back goes through write_atomic, and a
    resume repeats no call."""
    sheet = fixture_facts()
    facts_reply = json.dumps(
        {
            "facts": [
                f.model_dump(include={"fact_id", "kind", "statement", "quote", "triplets"})
                for f in sheet.facts
            ],
            "triplets": [check.model_dump() for check in sheet.triplets],
        }
    )
    not_entailed = '{"verdict": "not_entailed", "evidence": "The abstract names the pathway only."}'
    roles: list[str] = []

    def responder(role, spec, user, system, schema):
        roles.append(role)
        return facts_reply if role == "generator" else not_entailed

    ctx = fake_context(tmp_path, monkeypatch, responder)
    ctx.cfg = configure(ctx.cfg, pilot={"papers": [PAPER_ID]})
    monkeypatch.setattr(select, "load_papers", lambda cfg, ids: [(fixture_extraction(), fixture_paper())])
    written: list[str] = []

    def write_atomic(path: Path, text: str) -> None:
        written.append(path.name)
        records.write_atomic(path, text)

    monkeypatch.setattr(select, "write_atomic", write_atomic)
    monkeypatch.setattr(facts, "write_atomic", write_atomic)
    stages = run.planned_stages(["select", "facts"])  # the order comes from STAGES, not the list
    assert [stage.name for stage in stages] == ["facts", "select"]

    for stage in stages:
        stage.run(ctx)

    assert {"paper.txt", "paper.json", "extraction.json", "facts.json", "seeds.jsonl"} <= set(written)
    seeds = {seed.seed_id: seed for seed in select.read_seeds(ctx.run_dir)}
    f3 = seeds[f"{PAPER_ID}-f3-fwd-s01"]  # its targets 2-4 have no verdict on the fixture sheet
    assert (f3.status, f3.reason, f3.entailment) == ("dropped", "target_unverified", None)  # before the vote
    kept = [seed for seed in seeds.values() if seed.status == "kept"]
    assert kept and all(sheet.verified(index) for seed in kept for index in seed.target)
    assert all(
        {12, 15}.isdisjoint(seed.target) for seed in seeds.values()
    )  # excluded M0 targets: never built
    calls = len(roles)
    for stage in stages:
        stage.run(ctx)
    assert len(roles) == calls  # resume: facts.json and seeds.jsonl are kept


# --------------------------------------------------------------------------- final selection


def test_the_final_selection_takes_accepted_candidates_under_the_pilot_caps(tmp_path, monkeypatch) -> None:
    seed = fixture_seed()
    shapes = [("F1", "forward"), ("F2", "forward"), ("F4", "backward"), ("F5", None), ("F7", None)]
    seeds = [kept(seed, seed_id=f"s{n}", family=f, direction=d) for n, (f, d) in enumerate(shapes)]
    ctx = setup_run(tmp_path, monkeypatch, seeds)
    revisions = {"F1": 0, "F2": 2, "F4": 1, "F5": 0, "F7": 0}
    for task_id, seed in run.candidate_seeds(seeds).items():
        outcome = "dropped" if seed.family == "F7" else "accepted"
        run.write_json(
            ctx.run_dir / "candidates" / task_id / "status.json",
            {"status": outcome, "version": 1, "gate": None, "reason": None, "cost_usd": 1.0,
             "revisions": revisions[seed.family]},
        )  # fmt: skip

    chosen, notes = run.final_selection(ctx)

    # max_tasks_per_paper 3 of the four accepted; the forward minimum is furthest from met, then backward.
    assert [seed.family for seed in chosen.values()] == ["F1", "F2", "F4"]
    assert "3 of 10 tasks: not enough accepted candidates" in notes
    assert "no task for F3, F5, F7" in notes


def test_the_package_and_review_stages_write_the_final_selection(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls, {(1, "S3"): fail("S3", "a cue word in the Background")})
    run.candidates_stage(ctx)
    stale = ctx.run_dir / "dataset" / "an-old-selection-f1-fwd-01"
    stale.mkdir(parents=True)

    run.package_stage(ctx)
    run.review_stage(ctx)

    dataset = ctx.run_dir / "dataset"
    task = dataset / TASK_ID
    assert sorted(path.name for path in dataset.iterdir()) == [TASK_ID, "dataset.toml"]  # stale one gone
    # The task folder only: the gates' working files (recipe.json, gates.json, ...) stay in candidates/.
    files = ["environment", "instruction.md", "solution", "task.toml", "tests"]
    assert sorted(path.name for path in task.iterdir()) == files
    assert grade.check_tests_dir(task / "tests") == []
    metadata = tomllib.loads((task / "task.toml").read_text())["metadata"]
    assert (metadata["provenance"], metadata["split"], metadata["family"]) == ("pipeline", "train", "F4")

    manifest = tomllib.loads((dataset / "dataset.toml").read_text())
    assert manifest["dataset"]["name"] == "p2c/pilot"
    assert manifest["tasks"] == [
        {
            "name": f"p2c/{TASK_ID}",
            "paper_id": PAPER_ID,
            "family": "F4",
            "direction": "backward",
            "split": "train",
            "seed_id": fixture_seed().seed_id,
            "version": 2,
            "revisions": 1,
        }
    ]
    assert "1 of 10 tasks: not enough accepted candidates" in manifest["metadata"]["shortfalls"]

    review = ctx.run_dir / "review"
    assert sorted(path.name for path in review.iterdir()) == [f"{TASK_ID}.md", "index.md", "verdicts.csv"]
    page = (review / f"{TASK_ID}.md").read_text()
    assert "v2 (1 revision(s)), accepted" in page and "v1 stopped at S3: S3 failed" in page


def test_run_pipeline_runs_the_pilot_stages_in_order(tmp_path, monkeypatch) -> None:
    ctx = setup_run(tmp_path, monkeypatch)
    ctx.cfg = configure(ctx.cfg, pilot={"papers": [PAPER_ID]})
    order: list[str] = []
    seeds = (ctx.run_dir / "seeds.jsonl").read_text()
    (ctx.run_dir / "seeds.jsonl").unlink()

    def fake_select(ctx: Context, sheets: dict[str, Any]) -> None:
        order.append("select")
        assert list(sheets) == [PAPER_ID]  # S0 is handed S1's sheets
        (ctx.run_dir / "seeds.jsonl").write_text(seeds)

    monkeypatch.setattr(select, "select_stage", fake_select)
    monkeypatch.setattr(facts, "facts_stage", lambda ctx: order.append("facts"))
    calls: list[tuple] = []
    fake_architect(monkeypatch, calls)
    fake_gates(monkeypatch, calls)

    written: list[str] = []

    def write_atomic(path: Path, text: str) -> None:
        written.append(path.name)
        records.write_atomic(path, text)

    monkeypatch.setattr(run, "write_atomic", write_atomic)

    run.run_pipeline(ctx.cfg, ctx.run_dir)

    assert order == ["facts", "select"]  # S1 first: S0's leak gate votes on its facts
    # Every file a resume reads back is replaced whole, never rewritten in place.
    assert {"config.json", "recipe.json", "gates.json", "status.json"} <= set(written)
    assert json.loads((ctx.run_dir / "config.json").read_text())["run_stages"] == ctx.cfg.run_stages
    assert status(ctx)["status"] == "accepted"
    assert (ctx.run_dir / "dataset" / TASK_ID / "task.toml").is_file()
    assert (ctx.run_dir / "review" / "index.md").is_file()
