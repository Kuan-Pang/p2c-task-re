"""S2 task architect: one seed spec → one recipe (PLAN §1–§4, §7; docs/pipeline.md §2, §4).

`write_recipe` asks the `generator` role for a `records.Recipe` with prompts/architect.md, showing it the
seed spec, the triplets the seed names, the paper's fact sheet and one hand-built example task from
another paper; on a revision it also shows the previous recipe and the gates' feedback. An F5 or F7 seed is
also shown the paper's title and abstract, as what is already public (`public_block`): the leak gate votes
the gold sentence and every core criterion against them. No other family's prompt carries them. Code then
sets the fields the seed owns (task_id, seed_id, version, family and direction) and checks the reply before
any gate spends money:

    check_recipe        what S3 does not check: every fact id exists; the target facts are reported and
                        state a seed target triplet; every grounding quote with source "paper" is an exact
                        substring of a fact's quote; open_book.target_quote is paper text
    revision_problems   a revision drops a decision point only by removing its step, never by un-marking it
                        (nor by keeping its claim on a step marked not a DP)
    build.recipe_lints  S3's own checks (grade.py --check and every lint), run on the recipe alone
    build.public_core_problems
                        F5/F7: a core criterion whose text the leak gate already voted public for this
                        candidate may not return

A recipe with problems goes back to the model once with them listed. If check_recipe or revision_problems
still fail after that, the result is a `StageError` (the loop drops the candidate without spending a
revision). Lint problems that remain are not an error: the recipe is returned, and S3 fails it with
feedback. A returning public core criterion is not an error either: the leak gate fails it again on the
verdict saved for that criterion, with the full feedback, and votes only the graded claims whose text is new.

The model may reply {"withdraw": "<reason>"} instead of a recipe when the seed cannot yield a sound
question from these facts; that raises `Withdrawn`. The worked example is never from the seed's own paper
(`choose_exemplar`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Discriminator, RootModel, StringConstraints, Tag

from p2c_task_re.context import Context, StageError, fill, load_prompt
from p2c_task_re.data.extraction import PaperExtraction
from p2c_task_re.data.jats import PaperText
from p2c_task_re.records import FactSheet, Recipe, Seed
from p2c_task_re.stages import build, select
from p2c_task_re.text import locate_quote, normalize

log = logging.getLogger(__name__)

PROMPT = Path(__file__).parent / "prompts" / "architect.md"
# The user prompt's heading that the `public` block (F5/F7: the title and abstract) is put before.
PUBLIC_BEFORE = "# A worked example"
REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = REPO_ROOT / "examples" / "tasks"

# The hand-built M0 tasks (examples/tasks/README.md), in order of preference, with the recipe that
# describes each where one exists.
EXEMPLARS: dict[str, Path | None] = {
    "2026.04.25.720790-f4-bwd-01": REPO_ROOT / "tests" / "fixtures" / "m1" / "recipe_f4.json",
    "2026.02.17.706358-f2-fwd-01": None,
    "2026.04.25.720790-f5-01": None,
}

# The triplet fields the architect is shown (not evidence_source or sample_size, which it never needs).
TRIPLET_FIELDS = (
    "starting_cell_state",
    "ending_cell_state",
    "species",
    "description_of_perturbation",
    "perturbation_modality",
    "context",
    "cell_assay",
    "delta",
    "mechanism",
    "mechanism_source",
    "experiment_confidence",
)
# Left out of the context and distractor rows of a seed flagged no_sibling_mechanism (PLAN §8): a
# sibling's mechanism often restates a control's outcome, so it may not enter P.
SIBLING_MECHANISM = ("mechanism", "mechanism_source")


class Withdrawn(StageError):
    """The architect withdrew: the seed cannot yield a sound question from these facts."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"architect withdrew: {reason}")
        self.reason = reason


class Withdrawal(BaseModel):
    """The reply that withdraws the seed instead of sending a recipe."""

    model_config = ConfigDict(extra="forbid")

    withdraw: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]  # the reason


def _reply_kind(value: Any) -> str:
    return "withdraw" if isinstance(value, dict) and "withdraw" in value else "recipe"


class Reply(
    RootModel[
        Annotated[
            Annotated[Withdrawal, Tag("withdraw")] | Annotated[Recipe, Tag("recipe")],
            Discriminator(_reply_kind),
        ]
    ]
):
    """What the architect sends: a recipe, or {"withdraw": "<reason>"}."""


def write_recipe(
    ctx: Context,
    seed: Seed,
    facts: FactSheet,
    paper_dir: Path,
    *,
    task_id: str,
    version: int,
    previous: Recipe | None = None,
    feedback: Sequence[str] = (),
) -> Recipe:
    """The recipe for one candidate version. Raises Withdrawn when the model withdraws the seed, and
    StageError when no usable recipe comes back."""
    prompts = load_prompt(PROMPT)
    family = getattr(ctx.cfg.families, seed.family.lower())
    # The public block goes in before the worked example; each half of the template is filled on its own,
    # so no inserted text is ever searched for the heading.
    head, heading, tail = prompts["user"].partition(PUBLIC_BEFORE)
    values = {
        "SEED": _json(seed_spec(seed)),
        "CONTRACT": prompts[seed.family],
        "W_CORE": f"{family.w_core:.2f}",
        "CAP": str(family.rationale_word_cap),
        "FAMILY": seed.family,
        "DIRECTION": json.dumps(seed.direction),
        "TRIPLETS": _json(seed_triplets(seed, facts, paper_dir)),
        "FACTS": fact_lines(facts, public=select.public_facts(seed)),
        "EXEMPLAR": render_exemplar(choose_exemplar(seed)),
    }
    public = public_block(prompts["public"], seed, paper_dir)
    user = fill(head, **values) + (f"{public}\n\n" if public else "") + fill(heading + tail, **values)
    if previous is not None:
        user += "\n\n" + fill(
            prompts["revision"],
            FEEDBACK="\n\n".join(f"{n}. {item.strip()}" for n, item in enumerate(feedback, 1)),
            PREVIOUS=previous.model_dump_json(indent=2),
        )
    paper_text = (paper_dir / "paper.txt").read_text(encoding="utf-8")
    tag = f"{task_id}/v{version}/S2"

    def hard_problems(recipe: Recipe) -> list[str]:
        return check_recipe(recipe, seed, facts, paper_text) + revision_problems(recipe, previous)

    def soft_problems(recipe: Recipe) -> list[str]:  # reported in the repair round, never a StageError
        returned = build.public_core_problems(ctx, task_id, recipe, paper_dir)
        return returned + build.recipe_lints(ctx, recipe, facts, seed, paper_dir)

    recipe = _ask(ctx, prompts["system"], user, tag, seed, task_id, version)
    if problems := hard_problems(recipe) + soft_problems(recipe):
        record_repair(ctx, task_id, version, problems)
        repair = (
            user
            + "\n\n"
            + fill(prompts["repair"], RECIPE=recipe.model_dump_json(indent=2), PROBLEMS=_bullets(problems))
        )
        recipe = _ask(ctx, prompts["system"], repair, tag, seed, task_id, version)
        if problems := hard_problems(recipe):
            raise StageError(f"architect {tag}: the repaired recipe still fails: " + "; ".join(problems))
    return recipe


def repairs_path(run_dir: Path, task_id: str) -> Path:
    return run_dir / "candidates" / task_id / "s2_repairs.jsonl"


def record_repair(ctx: Context, task_id: str, version: int, problems: list[str]) -> None:
    """Append what the first draft of `version` was sent back for (one JSON line: version, problems).

    A record only: nothing reads it back. It is how a run shows which S2 checks and S3 lints fire on
    first drafts, since the repaired recipe is the only one kept.
    """
    path = repairs_path(ctx.run_dir, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"version": version, "problems": problems}, ensure_ascii=False) + "\n")
    log.info("architect %s/v%d: repair round, %d problem(s)", task_id, version, len(problems))


def public_block(template: str, seed: Seed, paper_dir: Path) -> str:
    """The `# What is already public` block of the user prompt (prompts/architect.md `## public`): the
    paper's title and abstract, for an F5 or F7 seed only, whose gold sentence and core criteria the leak
    gate votes against them (docs/pipeline.md §2). "" for every other family, which is shown no title, and
    when the paper has no abstract text (logged: the leak gate will stop that candidate)."""
    if seed.family not in build.MECHANISM_FAMILIES:
        return ""
    paper = PaperText.model_validate_json((paper_dir / "paper.json").read_text(encoding="utf-8"))
    if not build.has_abstract(paper):
        log.warning(
            "architect %s: the paper has no abstract text; the public block is left out", seed.seed_id
        )
        return ""
    return fill(template, TITLE=paper.title.strip(), ABSTRACT=paper.abstract.strip())


def _ask(ctx: Context, system: str, user: str, tag: str, seed: Seed, task_id: str, version: int) -> Recipe:
    reply, _ = ctx.ask_json("generator", system=system, user=user, model=Reply, tag=tag)
    if isinstance(reply.root, Withdrawal):
        raise Withdrawn(reply.root.withdraw)
    return reply.root.model_copy(
        update={
            "task_id": task_id,
            "seed_id": seed.seed_id,
            "version": version,
            "family": seed.family,
            "direction": seed.direction,
        }
    )


# ---------------------------------------------------------------------------------------- checks


def revision_problems(recipe: Recipe, previous: Recipe | None) -> list[str]:
    """A revision may not pass V3 by declaring a decision point away (V3 fork-tests only DP steps).

    It may drop a DP that a gate found not derivable from P by removing its step, so the DP count may
    fall by k only when the step count fell by at least k, and no step that is not a DP may keep a claim
    the previous recipe's DP made (un-marking it while deleting another step)."""
    if previous is None:
        return []
    problems = []
    now, before = (sum(step.is_dp for step in r.steps) for r in (recipe, previous))
    removed = max(len(previous.steps) - len(recipe.steps), 0)
    if before - now > removed:
        problems.append(
            f"the revision has {now} decision point(s) where the recipe it revises had {before}, but only "
            f"{removed} fewer step(s): fix a DP that failed its fork test by revealing the fact that settles "
            "it, or replace it with one the facts settle, never by un-marking it; a DP no revealed fact can "
            "license is removed with its step"
        )
    dp_claims = {_claim_key(step.claim) for step in previous.steps if step.is_dp}
    unmarked = [step.n for step in recipe.steps if not step.is_dp and _claim_key(step.claim) in dp_claims]
    if unmarked:
        problems.append(
            f"step(s) {', '.join(map(str, unmarked))} keep the claim of a decision point of the recipe it "
            "revises but are not marked is_dp: keep it a DP and fix it, or remove the inference"
        )
    return problems


def _claim_key(claim: str) -> str:
    return " ".join(normalize(claim).casefold().split())


def check_recipe(recipe: Recipe, seed: Seed, facts: FactSheet, paper_text: str) -> list[str]:
    """What code can verify about a recipe against its seed, its fact sheet and the paper text, beyond
    S3's lints (`build.recipe_lints`); one sentence per problem."""
    known = {fact.fact_id: fact for fact in facts.facts}
    problems = []

    cited = [
        (f"premise {n}", fid) for n, premise in enumerate(recipe.premises, 1) for fid in premise.fact_ids
    ]
    cited += [("target_fact_ids", fid) for fid in recipe.target_fact_ids]
    cited += [("withheld_fact_ids", fid) for fid in recipe.withheld_fact_ids]
    problems += [
        f"{where} names {fid}, which is not in the fact sheet" for where, fid in cited if fid not in known
    ]

    targets = [known[fid] for fid in recipe.target_fact_ids if fid in known]
    public = select.public_facts(seed)
    problems += [
        f"target fact {fact.fact_id} is public: the paper's title or abstract states it (S0's leak vote), so "
        "a question that withholds it is answered by the abstract; choose target facts the abstract does not "
        "state (a public fact may be a premise), or withdraw"
        for fact in targets
        if fact.fact_id in public
    ]
    problems += [
        f"target fact {fact.fact_id} is from the {fact.section} section, not Results or a figure legend, "
        "so it cannot be a gold source"
        for fact in targets
        if not fact.reported
    ]
    stating = {fid for check in facts.triplets if check.index in seed.target for fid in check.fact_ids}
    stating |= {fact.fact_id for fact in facts.facts if set(fact.triplets) & set(seed.target)}
    if targets and not stating & {fact.fact_id for fact in targets}:
        problems.append(
            f"no target fact states the seed's target triplet(s) {seed.target}; the facts that do are "
            f"{', '.join(sorted(stating)) or 'none'}"
        )

    quotes = [normalize(fact.quote) for fact in facts.facts]
    for criterion in recipe.criteria:
        grounding = criterion.get("grounding")
        if not isinstance(grounding, dict) or grounding.get("source") != "paper":
            continue
        quote = normalize(str(grounding.get("quote") or ""))
        if not quote or not any(quote in fact_quote for fact_quote in quotes):
            problems.append(
                f"criterion {criterion.get('id')}: its grounding quote is not an exact substring of any "
                f"fact's quote: {quote[:160]!r}"
            )

    if locate_quote(paper_text, recipe.open_book.target_quote) is None:
        problems.append("open_book.target_quote is not verbatim paper text: copy the target fact's quote")
    return problems


# ---------------------------------------------------------------------------------- prompt material


def seed_spec(seed: Seed) -> dict[str, Any]:
    """The seed as the architect sees it: no ids that name the paper."""
    return seed.model_dump(
        include={
            "family",
            "direction",
            "target",
            "context",
            "distractors",
            "reveal",
            "withhold",
            "tier",
            "flags",
        }
    )


def seed_triplets(seed: Seed, facts: FactSheet, paper_dir: Path) -> list[dict[str, Any]]:
    """The extraction rows the seed names, each with its role and S1's verdict on it. A seed flagged
    no_sibling_mechanism shows no mechanism on its context and distractor rows."""
    extraction = PaperExtraction.model_validate_json(
        (paper_dir / "extraction.json").read_text(encoding="utf-8")
    )
    rows = {row.index: row for row in extraction.triplets}
    checks = {check.index: check for check in facts.triplets}
    hidden = SIBLING_MECHANISM if "no_sibling_mechanism" in seed.flags else ()
    roles = [("target", seed.target), ("context", seed.context), ("distractor", seed.distractors)]
    shown = []
    for role, indices in roles:
        fields = [name for name in TRIPLET_FIELDS if role == "target" or name not in hidden]
        for index in indices:
            row = rows[index]
            entry: dict[str, Any] = {"index": index, "role": role}
            entry |= {name: getattr(row, name) for name in fields if getattr(row, name)}
            if check := checks.get(index):
                entry["check"] = check.model_dump(exclude={"index"})
            shown.append(entry)
    return shown


def fact_lines(facts: FactSheet, public: Collection[str] = ()) -> str:
    """One JSON object per fact; the quote only for reported facts, the ones a gold may rest on; and
    `"public": true` on a fact S0's leak vote found the title or abstract to state."""
    lines = []
    for fact in facts.facts:
        entry = fact.model_dump(include={"fact_id", "kind", "section", "reported", "triplets", "statement"})
        if fact.reported:
            entry["quote"] = fact.quote
        if fact.fact_id in public:
            entry["public"] = True
        lines.append(json.dumps(entry, ensure_ascii=False))
    return "\n".join(lines)


def choose_exemplar(seed: Seed) -> str:
    """The example task to show: never one from the seed's own paper; then the same family, then the same
    direction, then the first listed in EXEMPLARS."""
    allowed = [task_id for task_id in EXEMPLARS if not task_id.startswith(f"{seed.paper_id}-")]
    if not allowed:
        raise ValueError(f"every example task is from {seed.paper_id}; none can be shown")

    def distance(task_id: str) -> tuple[bool, bool]:
        rubric = _read_json(EXAMPLES / task_id / "tests" / "rubric.json")
        return rubric["family"] != seed.family, rubric["direction"] != seed.direction

    return min(allowed, key=distance)


def render_exemplar(task_id: str) -> str:
    """The example as the architect sees it: the solver's view, then the recipe (or rubric and gold).

    Task and seed ids are blanked: they name the example's paper, which the architect never needs."""
    folder = EXAMPLES / task_id
    question = (folder / "tests" / "question.md").read_text(encoding="utf-8").strip()
    parts = ["What the solver sees:", f"````markdown\n{question}\n````"]
    if recipe_path := EXEMPLARS[task_id]:
        recipe = _read_json(recipe_path) | {"task_id": "-", "seed_id": "-"}
        parts += [
            "The recipe it was rendered from (its fact ids refer to that paper's fact sheet, not yours):",
            f"```json\n{_json(recipe)}\n```",
        ]
    else:
        rubric = _read_json(folder / "tests" / "rubric.json")
        gold = _read_json(folder / "tests" / "gold.json")
        parts += [
            "Its answer contract and criteria (in a recipe: `core` and `criteria`):",
            f"```json\n{_json({key: rubric[key] for key in ('core', 'criteria')})}\n```",
            "Its gold (in a recipe: `gold_answer` and `gold_rationale`):",
            f"```json\n{_json({'answer': gold['answer'], 'rationale': gold['rationale']})}\n```",
        ]
    return "\n\n".join(parts)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
