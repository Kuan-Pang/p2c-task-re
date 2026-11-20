"""Records that pass between pipeline stages and are written to the run folder (PLAN §3, docs/pipeline.md).

One pydantic model per thing a stage hands to the next: the fact sheet (S1), a seed (S0), a recipe (S2), a
gate result (S3, V1–V5, S5, S6, D), the adversary's answers (S6), and the candidate bundle the gates read.
Field-level rules live here; the reasons live in PLAN.md and docs/pipeline.md.

`strict_schema(Model)` turns a model into the JSON schema both providers accept for structured output:
every object closed (`additionalProperties: false`) and every property required, with `$defs` inlined.
LLM-facing models therefore avoid defaults that matter: an optional value is `X | None` and the prompt
says when to use null.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Family = Literal["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
Direction = Literal["forward", "backward"]
SectionKind = str  # data.jats.SectionKind values: results, figure_legend, methods, abstract, ...
REPORTED_SECTIONS = ("results", "figure_legend")  # PLAN §1: "reported" = Results or figure-legend text

STRICT = ConfigDict(extra="forbid")


def write_atomic(path: Path, text: str) -> None:
    """Write a run-folder file so a kill mid-write never leaves it truncated (resume reads it back)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


# ------------------------------------------------------------------------------------------ S1 facts


class Fact(BaseModel):
    """One verified statement from the paper. `quote` is verbatim paper.txt text at [start, end)."""

    model_config = STRICT

    fact_id: str  # "f01", "f02", ... unique within the paper
    kind: Literal["setup", "result", "control", "method", "mechanism"]
    statement: str  # one neutral, self-contained sentence; no figure numbers, no "we"
    quote: str  # the supporting text, verbatim
    start: int
    end: int
    section: SectionKind  # data.jats section kind at `start`
    reported: bool  # section in REPORTED_SECTIONS: only reported facts can be a gold source
    triplets: list[int]  # table_2 indices this fact supports (may be empty)


class TripletCheck(BaseModel):
    """S1's verdict on one extracted triplet: is its outcome stated in Results or a figure legend?"""

    model_config = STRICT

    index: int  # table_2 index
    verified: bool  # its outcome is stated in Results or a figure legend
    replicated: bool  # the paper reports the same conclusion in a second system or assay (PLAN §8 carve-out)
    fact_ids: list[str]  # the facts that state it (both systems' facts when replicated)
    note: str  # why not verified, or what differs from the extraction


class FactSheet(BaseModel):
    """papers/<paper_id>/facts.json."""

    model_config = STRICT

    paper_id: str
    facts: list[Fact]
    triplets: list[TripletCheck]

    def fact(self, fact_id: str) -> Fact:
        for fact in self.facts:
            if fact.fact_id == fact_id:
                return fact
        raise KeyError(f"{self.paper_id}: no fact {fact_id!r}")

    def verified(self, index: int) -> bool:
        return any(check.index == index and check.verified for check in self.triplets)


# -------------------------------------------------------------------------------------------- S0 seeds


class Entailment(BaseModel):
    """S0's leak gate (PLAN §8): does the title+abstract already state the seed's withheld result?"""

    model_config = STRICT

    entailed: bool  # one claim: a majority of its usable votes; a seed: select.leak_verdict over its claims
    # A result vote (prompts/entailment.md): {"model", "verdict": "entailed"|"not_entailed", "evidence"
    # [, "fact_id"]}. A graded vote (prompts/entailment_graded.md, the candidate leak gate on an F5/F7 gold
    # sentence or core criterion): {"model", "stated": [...], "missing", "verdict": "entailed"|"partial"|
    # "not_entailed", "missing_is_general_knowledge"[, "sent": "entailed" when code read it as partial]}.
    # An unusable vote of either kind: {"model", "verdict": "unusable", "evidence": <the error>}.
    votes: list[dict[str, Any]]


class Seed(BaseModel):
    """One line of seeds.jsonl: a question type fixed before generation (PLAN §1 seed spec)."""

    model_config = STRICT

    seed_id: str  # <paper_id>-<family lower>-<fwd|bwd>-s<NN>; F5/F7 drop the direction
    paper_id: str
    family: Family
    direction: Direction | None  # None for F5, F7
    target: list[int]  # table_2 indices whose outcome (forward) or perturbation (backward) is withheld
    context: list[int]  # sibling / control / null-arm triplets the question may reveal
    distractors: list[int]  # backward only: same start state, different perturbation, different outcome
    reveal: list[str]  # triplet fields the solver is given
    withhold: list[str]  # triplet fields the solver must predict
    tier: Literal["A", "A'", "C"]  # of the target (C only as the null half of a pair)
    flags: list[str]  # "paired_null", "needs_replication", "no_sibling_mechanism" (stages/select.py)
    token_leak: float  # pre-filter: fraction of the target's distinctive tokens in title+abstract
    entailment: Entailment | None = None
    status: Literal["candidate", "kept", "dropped"] = "candidate"
    reason: str | None = None  # why dropped


# ---------------------------------------------------------------------------------------- S2 recipe


class Premise(BaseModel):
    """One sentence (or two) of the Background in instruction.md, with the facts it states."""

    model_config = STRICT

    text: str
    fact_ids: list[str]


class KPremise(BaseModel):
    """General biology the derivation needs that the paper does not state (V3 checks it closed-book)."""

    model_config = STRICT

    id: str  # "K1", "K2", ...
    text: str


class Step(BaseModel):
    """One licensed inference of the gold derivation; a DP when a plausible wrong alternative exists."""

    model_config = STRICT

    n: int  # 1-based, in order
    claim: str  # what this step concludes
    licensed_by: list[str]  # fact_ids revealed in the premises and/or K-premise ids
    is_dp: bool
    wrong_alternative: str | None  # the plausible wrong conclusion at this step; required iff is_dp


class OpenBook(BaseModel):
    """V2's extra evidence: the target's own evidence span with its withheld part redacted (build.py lint)."""

    model_config = STRICT

    target_quote: str  # verbatim from paper.txt (the sentence(s) reporting the target result)
    redacted: str  # the same text, its withheld part replaced by the family's marker (build.WITHHELD_MARKS)


class Recipe(BaseModel):
    """candidates/<task_id>/v<N>/recipe.json — everything S3 needs to write the task folder."""

    model_config = STRICT

    task_id: str
    seed_id: str
    version: int
    family: Family
    direction: Direction | None
    premises: list[Premise]  # P, in the order they appear
    question: str
    target_fact_ids: list[str]  # T: the facts whose content is the gold
    withheld_fact_ids: list[str]  # every fact the solver must not see (includes T)
    k_premises: list[KPremise]
    steps: list[Step]
    core: dict[str, Any]  # rubric core spec, docs/task_format.md §5
    gold_answer: dict[str, Any]  # the `answer` object
    gold_rationale: str  # the gold derivation written as a strong answer, within the word cap
    criteria: list[dict[str, Any]]  # judge criteria, docs/task_format.md §4
    state_labels: dict[str, str]  # neutral id → real end-state label (forward relabelling); review only
    open_book: OpenBook
    notes: str  # for the reviewer: what makes T derivable, where the DPs are
    # Backward only: the observed outcome exactly as one Background premise states it (no fact id: it is the
    # revealed half of a withheld fact). The prior-only probe shows it in place of the redacted evidence.
    revealed_outcome: str | None = None

    @model_validator(mode="after")
    def _steps_are_well_formed(self) -> Recipe:
        if [step.n for step in self.steps] != list(range(1, len(self.steps) + 1)):
            raise ValueError("steps must be numbered 1..n in order")
        for step in self.steps:
            if step.is_dp != (step.wrong_alternative is not None):
                raise ValueError(f"step {step.n}: wrong_alternative is required exactly when is_dp")
        if not set(self.target_fact_ids) <= set(self.withheld_fact_ids):
            raise ValueError("target_fact_ids must be a subset of withheld_fact_ids")
        return self

    def revealed_fact_ids(self) -> set[str]:
        return {fact_id for premise in self.premises for fact_id in premise.fact_ids}


# ------------------------------------------------------------------------------------- S6 adversary


class AnswerCase(BaseModel):
    """One fixed answer V5 grades: must pass, must fail, or must not pass (PLAN §6 V5)."""

    model_config = STRICT

    name: str  # e.g. "paraphrase", "flipped", "fork_step2", "wrong_mechanism"
    kind: Literal["must_pass", "must_fail", "must_not_pass"]
    answer: dict[str, Any]  # the full envelope {"answer": {...}, "rationale": "..."}
    note: str  # what this case tests


class Attack(BaseModel):
    """candidates/<task_id>/v<N>/attack.json — S6's output, read by S5, V4 and V5."""

    model_config = STRICT

    cases: list[AnswerCase]
    alt_answer: dict[str, Any]  # the strongest alternative answer envelope (V4's A′, "Alt")
    alt_derivation: str  # its derivation from P


# ------------------------------------------------------------------------------------------- gates


GateName = Literal["S3", "leak", "V1", "V3", "S6", "S5", "V4", "V5", "V2", "D"]


class GateResult(BaseModel):
    """One gate's verdict on one candidate version; gates.json holds the list in run order."""

    model_config = STRICT

    gate: GateName
    passed: bool
    summary: str  # one line, for the log and the review page
    feedback: str | None = None  # for the architect, when a revision may fix it
    fatal: bool = False  # no revision can fix it (e.g. the gold contradicts the paper): drop the seed
    details: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0


# --------------------------------------------------------------------------------------- candidate


class Candidate(BaseModel):
    """What a gate is handed: one version of one candidate, plus the paper material it may need.

    `dir` is candidates/<task_id>/v<N>/, which S3 makes a complete task folder (docs/task_format.md §1)
    with recipe.json, gates.json, attack.json, answers/ and probes/ beside it."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    task_id: str
    version: int
    dir: Path
    seed: Seed
    recipe: Recipe
    facts: FactSheet
    paper_dir: Path  # papers/<paper_id>/ with paper.txt, paper.json, facts.json, extraction.json

    @property
    def tag(self) -> str:
        return f"{self.task_id}/v{self.version}"


# -------------------------------------------------------------------------------- structured output


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema, closed and fully required, with `$defs` inlined (structured output).

    Only for small fixed shapes (votes, verdicts). A model with a free-form `dict` field cannot be
    expressed strictly and raises ValueError; large records (Recipe, FactSheet, Attack) are requested as
    JSON in the reply and validated with pydantic instead (`Context.ask_json`)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {key: walk(value) for key, value in node.items() if key not in ("default", "title")}
            if node.get("type") == "object":
                if "properties" not in node:
                    raise ValueError(f"{model.__name__}: a free-form object cannot be a strict schema")
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            return node
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)
