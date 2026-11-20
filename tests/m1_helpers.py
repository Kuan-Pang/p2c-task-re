"""Shared M1 fixtures: the pilot paper's material, the F4 example's records, and an offline Context.

docs/pipeline.md §7. `tests/fixtures/m1/` holds one real paper (PRMT7 restricts CD8+ T cell expansion,
pilot paper P3) and the records of the hand-built F4 example task, so a stage or gate test can work on a
real packaged task folder with no model call:

    cand = fixture_candidate(tmp_path)              # Candidate over a tmp run folder
    ctx = fake_context(tmp_path, monkeypatch, responder)   # Context whose model calls go to `responder`

`responder(role, spec, user, system, schema)` returns the reply: a string for a normal answer, or a
`reply(...)` Completion to set token counts or to refuse. Every call is written to the run's ledger as a
real call would be, so `ctx.ledger.spent(tag=...)` works in a test.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir

from p2c_task_re import llm
from p2c_task_re.config import Config, validate
from p2c_task_re.context import Context
from p2c_task_re.data.extraction import PaperExtraction
from p2c_task_re.data.jats import PaperText
from p2c_task_re.ledger import CallRecord, Ledger
from p2c_task_re.llm import Completion, RoleSpec
from p2c_task_re.records import Attack, Candidate, FactSheet, Recipe, Seed

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "m1"
PAPER_ID = "2026.04.25.720790"
TASK_ID = "2026.04.25.720790-f4-bwd-01"
SEED_ID = "2026.04.25.720790-f4-bwd-s01"
EXAMPLE_TASK = REPO_ROOT / "examples" / "tasks" / TASK_ID
PAPER_FILES = ("paper.txt", "paper.json", "extraction.json")

# What a fake model call bills, when the responder does not say.
FAKE_INPUT_TOKENS = 1200
FAKE_OUTPUT_TOKENS = 240

Responder = Callable[[str, RoleSpec, str, str | None, dict[str, Any] | None], "str | Completion"]


# ----------------------------------------------------------------------------------- fixture records


def fixture_paper() -> PaperText:
    """The paper as `data.jats.parse_jats` produced it (paper.txt plus section spans)."""
    return PaperText.model_validate_json((FIXTURES / "papers" / PAPER_ID / "paper.json").read_text())


def fixture_extraction() -> PaperExtraction:
    """The deduped extraction the seeds were drawn from (table_2 is `extraction.triplets`)."""
    return PaperExtraction.model_validate_json(
        (FIXTURES / "papers" / PAPER_ID / "extraction.json").read_text()
    )


def fixture_facts() -> FactSheet:
    return FactSheet.model_validate_json((FIXTURES / "facts.json").read_text())


def fixture_seed() -> Seed:
    return Seed.model_validate_json((FIXTURES / "seed_f4.json").read_text())


def fixture_recipe() -> Recipe:
    return Recipe.model_validate_json((FIXTURES / "recipe_f4.json").read_text())


def fixture_attack() -> Attack:
    return Attack.model_validate_json((FIXTURES / "attack_f4.json").read_text())


# -------------------------------------------------------------------------------------- run folder


def run_dir(tmp_path: Path) -> Path:
    """The run folder a test's fixtures share: `<tmp_path>/run`, created if needed."""
    path = tmp_path / "run"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_paper_dir(tmp_path: Path) -> Path:
    """`papers/<paper_id>/` of the run folder: the fixture paper material plus its fact sheet."""
    paper_dir = run_dir(tmp_path) / "papers" / PAPER_ID
    paper_dir.mkdir(parents=True, exist_ok=True)
    for name in PAPER_FILES:
        shutil.copyfile(FIXTURES / "papers" / PAPER_ID / name, paper_dir / name)
    shutil.copyfile(FIXTURES / "facts.json", paper_dir / "facts.json")
    return paper_dir


def fixture_candidate(tmp_path: Path, *, version: int = 1) -> Candidate:
    """One candidate version in a tmp run folder: the F4 example task folder plus its recipe.

    `cand.dir` is `candidates/<task_id>/v<N>/`, a copy of examples/tasks/<task_id> (a packaged task
    folder, so `grade.py` and the packager accept it) with recipe.json beside it; `cand.paper_dir` is
    the run's `papers/<paper_id>/`.
    """
    paper_dir = write_paper_dir(tmp_path)
    version_dir = run_dir(tmp_path) / "candidates" / TASK_ID / f"v{version}"
    if not version_dir.exists():
        shutil.copytree(EXAMPLE_TASK, version_dir)
    recipe = fixture_recipe()
    (version_dir / "recipe.json").write_text(recipe.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return Candidate(
        task_id=TASK_ID,
        version=version,
        dir=version_dir,
        seed=fixture_seed(),
        recipe=recipe,
        facts=fixture_facts(),
        paper_dir=paper_dir,
    )


def write_attack(cand: Candidate) -> Attack:
    """What S6 leaves in a version folder: attack.json and answers/<kind>__<name>.json."""
    attack = fixture_attack()
    (cand.dir / "attack.json").write_text(attack.model_dump_json(indent=2) + "\n", encoding="utf-8")
    answers = cand.dir / "answers"
    answers.mkdir(exist_ok=True)
    for case in attack.cases:
        path = answers / f"{case.kind}__{case.name}.json"
        path.write_text(json.dumps(case.answer, indent=2) + "\n", encoding="utf-8")
    return attack


# ----------------------------------------------------------------------------------- fake context


@cache
def pilot_config() -> Config:
    """The validated config of `p2c-pipeline +experiment=pilot`."""
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        return validate(compose(config_name="pipeline", overrides=["+experiment=pilot"]))


def reply(
    text: str,
    *,
    refusal: bool = False,
    refusal_category: str | None = None,
    model: str = "fake-model",
    input_tokens: int = FAKE_INPUT_TOKENS,
    output_tokens: int = FAKE_OUTPUT_TOKENS,
) -> Completion:
    """One fake model answer. `refusal=True` is what a refused call returns (Context raises StageError)."""
    return Completion(
        text=text,
        parsed=None,
        refusal=refusal,
        refusal_category=refusal_category or ("other" if refusal else None),
        model=model,
        fallback_used=False,
        stop_reason="refusal" if refusal else "end_turn",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=None,
        latency_s=0.0,
    )


def fake_context(tmp_path: Path, monkeypatch: Any, responder: Responder) -> Context:
    """A real `Context` over the pilot config whose model calls go to `responder`, not the network.

    `llm.complete` is replaced for the whole test, so every path that calls a model (`ctx.call`,
    `ctx.ask_json`, a gate, `evaluate`'s solver) is answered by `responder` and recorded in the run's
    `calls.jsonl` with the roster's prices, as a real call would be.
    """
    cfg = pilot_config()
    run = run_dir(tmp_path)
    ledger = Ledger(run / "calls.jsonl", cfg.budget_usd)

    def complete(
        spec: RoleSpec,
        messages: str | list[dict],
        *,
        role: str,
        system: str | None = None,
        schema: dict[str, Any] | None = None,
        ledger: Ledger | None = None,
        allow_fallback: bool = False,
        tag: str | None = None,
    ) -> Completion:
        if ledger is not None:
            ledger.check_budget()
        user = messages if isinstance(messages, str) else json.dumps(messages)
        answer = responder(role, spec, user, system, schema)
        completion = reply(answer, model=spec.model) if isinstance(answer, str) else answer
        if ledger is not None:
            ledger.record(
                CallRecord(
                    role=role,
                    tag=tag,
                    provider=spec.provider,
                    model_requested=spec.model,
                    model_used=completion.model,
                    input_tokens=completion.input_tokens,
                    output_tokens=completion.output_tokens,
                    cost_usd=llm.cost_usd(
                        spec.price_per_mtok, completion.input_tokens, completion.output_tokens
                    ),
                    refusal=completion.refusal,
                    refusal_category=completion.refusal_category,
                    stop_reason=completion.stop_reason,
                    fallback_requested=allow_fallback,
                )
            )
        return completion

    monkeypatch.setattr(llm, "complete", complete)
    return Context(cfg=cfg, run_dir=run, ledger=ledger)
