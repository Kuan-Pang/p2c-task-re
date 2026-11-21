"""Stage order, the candidate loop and the run folder (PLAN §3 control flow, §10 `run.py`; docs/pipeline.md
§1, §4, §5).

`STAGES` is the one ordered list of pipeline stages; `run_stages` in the config picks which of them run, and
the order always comes from here. A stage that a later milestone builds is listed with that milestone, and
asking for it fails before anything runs. The stages themselves live in stages/ and gates/; this module only
wires them and runs the per-candidate loop.

The run folder is Hydra's run dir (`hydra.run.dir`, default outputs/runs/<run_name>/<timestamp>/):

    .hydra/  pipeline.log  config.json  calls.jsonl      Hydra's record, the log, the config, the ledger
    papers/<paper_id>/               facts (S1): paper.txt, paper.json, extraction.json, facts.json
    seeds.jsonl                      select (S0): every seed with its status
    candidates/<task_id>/v<N>/       one candidate version: recipe.json, the task folder, gates.json,
                                     attack.json, answers/, probes/ and the panel trials
    candidates/<task_id>/status.json the candidate's outcome: accepted or dropped, at which version and gate
    dataset/                         package (S10): the final selection, packaged, with dataset.toml
    review/                          review: index.md, one page per question, verdicts.csv
    eval/                            evaluate: summary.json and <task_id>/<agent>/<NN>/ trial folders

The candidate loop (docs/pipeline.md §4). One candidate per kept seed. Version 1 is the architect's recipe
(S2); the gates of `GATES` run on the version folder in order, cheapest first, and the first failure stops
the version. A failure with feedback that is not fatal earns a revision until `candidate.max_revisions` are
used. A revision starts from the version that got furthest through `GATES` (the latest on a tie), with that
version's failing feedback in full and one line per other failed version, oldest first
(`revision_feedback`). Any other
outcome drops the candidate: a fatal result, a result without feedback (a refused or unusable model reply,
`StageError`), the architect withdrawing or failing, or a spend cap. An API error (`llm.LLMError`) ends only
that candidate, with no status.json, so a resume retries it. `candidate.max_usd` caps one candidate's spend,
`budget_usd` the whole run's.

Resume: pass an existing run folder as `hydra.run.dir`. `facts` skips a paper with its material and
facts.json, `select` is skipped once seeds.jsonl exists, a candidate once it has status.json, a version's
recipe once recipe.json exists, and a gate once that version's gates.json holds its result; `package` and
`review` are cheap and rewritten each time (review keeps the verdicts already written). The files resume
reads back are written atomically (`records.write_atomic`). The ledger reloads calls.jsonl, so the budget
covers every attempt. The config must match config.json, except the settings that change no output
(`RESUMABLE`), so one folder never mixes two configurations. A config.json written before a key existed
is read as holding the value that run behaved under (`ADDED_KEYS`).
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from p2c_task_re import llm
from p2c_task_re.config import Config, Pilot, roster_warnings
from p2c_task_re.context import Context, StageError
from p2c_task_re.evaluate import BUILTIN_AGENTS, Agent, evaluate, find_tasks
from p2c_task_re.gates import derivability, difficulty, provenance, separation, uniqueness, wellposed
from p2c_task_re.ledger import BudgetExceeded, Ledger
from p2c_task_re.records import Candidate, FactSheet, GateName, GateResult, Recipe, Seed, write_atomic
from p2c_task_re.stages import adversary, architect, build, critic, facts, package, review, select

log = logging.getLogger(__name__)

# Config keys that may change when a run folder is resumed: they decide what runs and how fast, not what
# any output contains. Raise budget_usd to finish a run that stopped at its cap.
RESUMABLE = ("run_name", "run_stages", "budget_usd", "concurrency")

# Config keys introduced after run folders existed, each with the value under which the older runs behaved.
# A config.json that lacks the key is read as holding this value (`with_added_keys`), so such a folder
# resumes under that value and under no other.
ADDED_KEYS: dict[str, Any] = {
    "stages.build.rationale_ask": False,
    "stages.critic.stem_blocking": False,
    "models.roles.bench": None,
}

# The candidate gates in docs/pipeline.md §3 order, cheapest first: each is `(ctx, cand) -> GateResult`.
GATES: tuple[tuple[GateName, Callable[[Context, Candidate], GateResult]], ...] = (
    ("S3", build.run),
    ("leak", build.leak_gate),
    ("V1", provenance.run),
    ("V3", derivability.run),
    ("S6", adversary.run),
    ("S5", critic.run),
    ("V4", uniqueness.run),
    ("V5", separation.run),
    ("V2", wellposed.run),
    ("D", difficulty.run),
)

# What a version folder hands to dataset/: the task folder, without the gates' working files.
TASK_FILES = ("instruction.md", "task.toml", "solution", "tests", "environment")


class PipelineError(Exception):
    """The run cannot start or continue as configured; the message says what to change."""


class SpendCap(Exception):
    """The candidate has spent `candidate.max_usd`; it is dropped before `step` runs."""

    def __init__(self, step: str, spent: float, cap: float) -> None:
        super().__init__(f"spend cap: ${spent:.2f} of ${cap:.2f} spent before {step}")
        self.step = step


# ------------------------------------------------------------------------------- S1 and S0 stages


def facts_stage(ctx: Context) -> None:
    """S1 over `pilot.papers`: the paper material and facts.json (stages/facts.py skips a paper whose
    facts.json exists)."""
    facts.facts_stage(ctx)


def select_stage(ctx: Context) -> None:
    """S0 over `pilot.papers` with S1's fact sheets: seeds.jsonl (stages/select.py)."""
    if select.seeds_path(ctx.run_dir).exists():
        log.info("select: %s exists, skipping", select.seeds_path(ctx.run_dir))
        return
    papers = require_pilot(ctx.cfg).papers
    if missing := [paper_id for paper_id in papers if not facts.facts_path(ctx.run_dir, paper_id).exists()]:
        raise PipelineError(
            f"{ctx.run_dir} has no facts.json for {', '.join(missing)}: run the facts stage before select"
        )
    select.select_stage(ctx, {paper_id: facts.read_facts(ctx.run_dir, paper_id) for paper_id in papers})


# --------------------------------------------------------------------- the candidate loop (S2-S8)


def candidates_stage(ctx: Context) -> None:
    """Every kept seed through the candidate loop, `concurrency` candidates at a time.

    The budget or Ctrl-C stops the stage at once: no further candidate starts. A bug in one candidate
    stops only that one; it is logged, and the first such error is raised once the others are done."""
    jobs = candidate_seeds(read_seeds(ctx))
    log.info("candidates: %d, up to %d at a time", len(jobs), ctx.cfg.concurrency)
    statuses: list[dict[str, Any]] = []
    errors: list[Exception] = []
    interrupted = 0  # candidates an API error left without a status.json
    with ThreadPoolExecutor(max_workers=ctx.cfg.concurrency) as pool:
        futures = {pool.submit(run_candidate, ctx, task_id, seed): task_id for task_id, seed in jobs.items()}
        try:
            for future in as_completed(futures):
                try:
                    status = future.result()
                except BudgetExceeded:
                    raise
                except Exception as exc:
                    log.error("%s: stopped by an error", futures[future], exc_info=exc)
                    errors.append(exc)
                    continue
                if status is None:
                    interrupted += 1
                else:
                    statuses.append(status)
        except BaseException:  # BudgetExceeded or KeyboardInterrupt: start no further candidate
            for future in futures:
                future.cancel()
            raise
    drops = Counter(status["gate"] or "-" for status in statuses if status["status"] == "dropped")
    log.info(
        "candidates: %d accepted, %d dropped (%s), $%.2f",
        sum(status["status"] == "accepted" for status in statuses),
        sum(drops.values()),
        ", ".join(f"at {gate} {n}" for gate, n in drops.most_common()) or "none",
        sum(status["cost_usd"] for status in statuses),
    )
    if interrupted:
        log.warning("candidates: %d interrupted by API errors, left for a resume to retry", interrupted)
    if errors:
        raise errors[0]


def candidate_seeds(seeds: list[Seed]) -> dict[str, Seed]:
    """task_id → seed for every kept seed (docs/pipeline.md §4): `<paper_id>-<family>-<fwd|bwd>-<NN>`, F5
    and F7 without the direction, NN counting within (paper, family, direction) in seed order."""
    counts: Counter[tuple[str, str, str | None]] = Counter()
    jobs = {}
    for seed in seeds:
        if seed.status != "kept":
            continue
        counts[seed.paper_id, seed.family, seed.direction] += 1
        parts = [seed.paper_id, seed.family.lower()]
        if seed.direction is not None:
            parts.append("fwd" if seed.direction == "forward" else "bwd")
        jobs["-".join([*parts, f"{counts[seed.paper_id, seed.family, seed.direction]:02d}"])] = seed
    return jobs


def run_candidate(ctx: Context, task_id: str, seed: Seed) -> dict[str, Any] | None:
    """One candidate from its seed to accepted or dropped; writes and returns its status.json.

    Returns None, writing nothing, when an API call fails (`llm.LLMError`): the candidate is left
    unfinished, so a resume picks it up at the step that failed."""
    if (candidate_dir(ctx, task_id) / "status.json").exists():
        return read_status(ctx, task_id)
    sheet = facts.read_facts(ctx.run_dir, seed.paper_id)
    max_revisions = ctx.cfg.stages.candidate.max_revisions
    failed: list[Attempt] = []  # every version that failed with feedback, oldest first
    for version in range(1, max_revisions + 2):
        base = best_attempt(failed)
        try:
            cand = open_version(
                ctx,
                task_id,
                seed,
                sheet,
                version,
                previous=base.recipe if base else None,
                feedback=revision_feedback(failed, base) if base else [],
            )
            results = run_gates(ctx, cand)
        except architect.Withdrawn as exc:
            return finish(ctx, task_id, "dropped", version, "S2", str(exc))
        except StageError as exc:  # only the architect's; a gate's is already a failed result
            return finish(ctx, task_id, "dropped", version, "S2", f"architect: {exc}")
        except SpendCap as exc:
            return finish(ctx, task_id, "dropped", version, exc.step, str(exc))
        except llm.LLMError as exc:
            log.warning("%s v%d: API error, left unfinished for a resume: %s", task_id, version, exc)
            return None
        last = results[-1]
        if last.passed:  # run_gates stops at the first failure, so every gate passed
            return finish(ctx, task_id, "accepted", version, None, None)
        if last.fatal or last.feedback is None:
            return finish(ctx, task_id, "dropped", version, last.gate, last.summary)
        failed.append(Attempt(version, cand.recipe, last))
    reason = f"{max_revisions} revision(s) used; last: {last.summary}"
    return finish(ctx, task_id, "dropped", version, last.gate, reason)


# How `revision_feedback` labels another failed version: FIXED only when the recipe being revised is a later
# version that got past that version's failing gate; AVOID for a tie or a later regression.
FIXED = "already fixed in the recipe below; do not reintroduce it"
AVOID = "another attempt's failure; avoid it too"


@dataclass(frozen=True)
class Attempt:
    """A version that failed a gate with feedback: one a revision may start from."""

    version: int
    recipe: Recipe
    failure: GateResult  # the gate that stopped it


def best_attempt(failed: list[Attempt]) -> Attempt | None:
    """The version a revision starts from: the one that got furthest through `GATES`, the latest on a tie."""
    order = [name for name, _ in GATES]
    return max(failed, key=lambda attempt: (order.index(attempt.failure.gate), attempt.version), default=None)


def revision_feedback(failed: list[Attempt], base: Attempt) -> list[str]:
    """What the architect is told when revising `base`, oldest version first, as the revision prompt lists
    them: base's failing feedback in full, and one line per other failed version. That line says FIXED
    only for an older version whose failing gate comes before base's, which base got past; a tie or a
    later version's regression is labelled AVOID."""
    order = [name for name, _ in GATES]
    passed_by_base = set(order[: order.index(base.failure.gate)])
    items = []
    for attempt in sorted(failed, key=lambda attempt: attempt.version):
        if attempt is base:
            items.append(base.failure.feedback or "")
            continue
        gate, summary = attempt.failure.gate, " ".join(attempt.failure.summary.split())
        label = FIXED if attempt.version < base.version and gate in passed_by_base else AVOID
        items.append(f"v{attempt.version} failed {gate}: {summary} ({label})")
    return items


def open_version(
    ctx: Context,
    task_id: str,
    seed: Seed,
    sheet: FactSheet,
    version: int,
    *,
    previous: Recipe | None,
    feedback: list[str],
) -> Candidate:
    """Version N of a candidate: the recipe already in its folder (resume), else a new one from S2."""
    folder = candidate_dir(ctx, task_id) / f"v{version}"
    paper_dir = select.paper_dir(ctx.run_dir, seed.paper_id)
    if (folder / "recipe.json").exists():
        recipe = Recipe.model_validate_json((folder / "recipe.json").read_text(encoding="utf-8"))
    else:
        check_spend(ctx, task_id, version, "S2")
        recipe = architect.write_recipe(
            ctx,
            seed,
            sheet,
            paper_dir,
            task_id=task_id,
            version=version,
            previous=previous,
            feedback=feedback,
        )
        write_json(folder / "recipe.json", recipe.model_dump(mode="json"))
    return Candidate(
        task_id=task_id,
        version=version,
        dir=folder,
        seed=seed,
        recipe=recipe,
        facts=sheet,
        paper_dir=paper_dir,
    )


def run_gates(ctx: Context, cand: Candidate) -> list[GateResult]:
    """The gates in order on one version, stopping at the first failure; gates.json grows as they run and a
    gate it already holds is not run again. Returns gates.json's results."""
    results = read_gates(cand.dir)
    done = {result.gate: result for result in results}
    for name, gate in GATES:
        result = done.get(name)
        if result is None:
            check_spend(ctx, cand.task_id, cand.version, name)
            try:
                result = gate(ctx, cand)
            except StageError as exc:  # not a task defect: no feedback, so no revision is spent
                result = GateResult(
                    gate=name,
                    passed=False,
                    summary=f"no usable model reply: {exc}"[:300],
                    details={"error": str(exc)},
                    cost_usd=ctx.ledger.spent(tag=f"{cand.tag}/{name}"),
                )
            results.append(result)
            write_json(cand.dir / "gates.json", [result.model_dump(mode="json") for result in results])
            verdict = "pass" if result.passed else "FATAL" if result.fatal else "fail"
            log.info("%s %-4s %-5s %s ($%.2f)", cand.tag, name, verdict, result.summary, result.cost_usd)
        if not result.passed:
            break
    return results


def check_spend(ctx: Context, task_id: str, version: int, step: str) -> None:
    """Raise SpendCap once the candidate has spent `candidate.max_usd`."""
    cap = ctx.cfg.stages.candidate.max_usd
    if (spent := candidate_cost(ctx, task_id, version)) >= cap:
        raise SpendCap(step, spent, cap)


def candidate_cost(ctx: Context, task_id: str, versions: int) -> float:
    """What a candidate has spent over versions 1..N: its architect calls plus every gate's cost."""
    return sum(
        ctx.ledger.spent(tag=f"{task_id}/v{n}/S2")
        + sum(result.cost_usd for result in read_gates(candidate_dir(ctx, task_id) / f"v{n}"))
        for n in range(1, versions + 1)
    )


def finish(
    ctx: Context, task_id: str, status: str, version: int, gate: str | None, reason: str | None
) -> dict[str, Any]:
    """Write candidates/<task_id>/status.json (docs/pipeline.md §4) and return it."""
    record = {
        "status": status,
        "version": version,
        "gate": gate,
        "reason": reason,
        "cost_usd": round(candidate_cost(ctx, task_id, version), 4),
        "revisions": version - 1,
    }
    write_json(candidate_dir(ctx, task_id) / "status.json", record)
    where = f" at {gate}" if gate else ""
    log.info("%s: %s v%d%s ($%.2f) %s", task_id, status, version, where, record["cost_usd"], reason or "")
    return record


# ----------------------------------------------------------------------- package (S10) and review


def package_stage(ctx: Context) -> None:
    """The final selection (docs/pipeline.md §5) copied into dataset/ and packaged with its paper's split.

    dataset/ is derived from candidates/, so it is rebuilt from scratch each time."""
    chosen, notes = final_selection(ctx)
    for note in notes:
        log.warning("final selection: %s", note)
    dataset = ctx.run_dir / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)
    dataset.mkdir(parents=True)
    profile = ctx.cfg.stages.package
    image = {"local": None, "singularity": profile.image_sif, "cloud": profile.image_oci}[profile.environment]
    rows = []
    for task_id, seed in chosen.items():
        status = read_status(ctx, task_id)
        source, target = candidate_dir(ctx, task_id) / f"v{status['version']}", dataset / task_id
        for name in TASK_FILES:
            if (source / name).is_dir():
                shutil.copytree(source / name, target / name)
            elif (source / name).exists():
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, target / name)
        split = build.paper_split(ctx, seed.paper_id)
        try:
            package.package_task(
                target,
                split=split,
                provenance="pipeline",
                environment=profile.environment,
                image=None if image is None else str(image),
            )
        except package.PackageError as exc:  # e.g. a container profile without its image
            raise PipelineError(f"package {task_id}: {exc}") from exc
        rows.append({"task_id": task_id, "seed": seed, "split": split, **status})
    (dataset / "dataset.toml").write_text(dataset_toml(ctx.cfg, rows, notes), encoding="utf-8")
    log.info("package: %d task(s) in %s", len(rows), dataset)


def review_stage(ctx: Context) -> None:
    """The hand-review bundle for the final selection (stages/review.py)."""
    chosen, shortfalls = final_selection(ctx)
    folder = review.write_review(ctx, list(chosen), shortfalls)
    log.info("review: %d question page(s) and index.md in %s", len(chosen), folder)


def final_selection(ctx: Context) -> tuple[dict[str, Seed], list[str]]:
    """The accepted candidates `select.choose_final` keeps (task_id → seed, in its order), and one note per
    quota the accepted pool could not meet (`select.shortfalls`)."""
    pilot = require_pilot(ctx.cfg)
    jobs = candidate_seeds(read_seeds(ctx))
    outcomes = [
        {
            "task_id": task_id,
            "paper_id": seed.paper_id,
            "family": seed.family,
            "direction": seed.direction,
            **read_status(ctx, task_id),
        }
        for task_id, seed in jobs.items()
        if (candidate_dir(ctx, task_id) / "status.json").exists()
    ]
    chosen = select.choose_final(outcomes, pilot)
    return {task_id: jobs[task_id] for task_id in chosen}, select.shortfalls(chosen, outcomes, pilot)


def dataset_toml(cfg: Config, rows: list[dict[str, Any]], notes: list[str]) -> str:
    """dataset/dataset.toml: the dataset's name, the selection's shortfalls, and one entry per task."""
    lines = [
        "# The final selection of this run (docs/pipeline.md §5), written by the package stage (run.py).",
        "",
        "[dataset]",
        f"name = {toml_string('p2c/' + cfg.run_name)}",
        f"description = {toml_string(f'{len(rows)} task(s) chosen from the accepted candidates')}",
        "",
        "[metadata]",
        f"shortfalls = [{', '.join(toml_string(note) for note in notes)}]",
    ]
    for row in rows:
        seed: Seed = row["seed"]
        fields = {
            "name": f"p2c/{row['task_id']}",
            "paper_id": seed.paper_id,
            "family": seed.family,
            "direction": seed.direction,
            "split": row["split"],
            "seed_id": seed.seed_id,
            "version": row["version"],
            "revisions": row["revisions"],
        }
        lines += ["", "[[tasks]]"]
        lines += [
            f"{key} = {toml_string(value) if isinstance(value, str) else value}"
            for key, value in fields.items()
            if value is not None  # TOML has no null: F5/F7 have no direction
        ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- evaluate


def evaluate_stage(ctx: Context) -> None:
    """Run `eval.agents` over the task folders in `eval.dataset` with the in-process runner, into eval/."""
    cfg = ctx.cfg
    out_dir = ctx.run_dir / "eval"
    if (out_dir / "summary.json").exists():
        stored = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        invalid = sum(row["n_invalid"] for row in stored["rows"])
        if not invalid:
            log.info("evaluate: %s exists, skipping", out_dir / "summary.json")
            return
        # A trial a transient failure left invalid is run again; every finished one is read back unpaid.
        log.info("evaluate: %d invalid trial(s) in %s: running those again", invalid, out_dir)
    tasks = eval_tasks(cfg)
    agents = eval_agents(cfg)
    judging = ctx.judging()
    log.info(
        "evaluate: %d tasks from %s x %d agents x k=%d, judge %s (regrade %s)",
        len(tasks),
        cfg.eval.dataset.resolve(),
        len(agents),
        cfg.eval.k,
        judging.model,
        judging.regrade_model,
    )
    summary = evaluate(
        tasks, agents, out_dir, k=cfg.eval.k, judging=judging, ledger=ctx.ledger, concurrency=cfg.concurrency
    )
    for row in summary["rows"]:
        log.info(
            "  %-32s %-20s valid %d/%d  refusals %d  mean s %s  pass rate %s",
            row["task_id"],
            row["agent"],
            row["n_valid"],
            row["n"],
            row["n_refusals"],
            _fmt(row["mean_s"]),
            _fmt(row["pass_rate"]),
        )
        if row["n_invalid"]:
            log.warning(
                "  %s %s: %d invalid trial(s); the cause is in %s/<NN>/error.txt",
                row["task_id"],
                row["agent"],
                row["n_invalid"],
                out_dir / row["task_id"] / row["agent"],
            )


def eval_tasks(cfg: Config) -> list[Path]:
    """The task folders `evaluate` runs on. Raises PipelineError when eval.dataset names none."""
    dataset = cfg.eval.dataset
    if dataset is None:
        raise PipelineError("the evaluate stage needs eval.dataset, a folder of task folders")
    if not dataset.is_dir():
        raise PipelineError(f"eval.dataset {dataset} is not a folder")
    # Absolute, because the oracle runs solution/solve.sh from inside its trial folder.
    tasks = find_tasks(dataset.resolve())
    if not tasks:
        raise PipelineError(f"eval.dataset {dataset} holds no task folders (none has tests/rubric.json)")
    return tasks


def eval_agents(cfg: Config) -> list[Agent]:
    """`eval.agents` as runner agents: oracle and nop as named, a role as its RoleSpec (panel: each model)."""
    agents: list[Agent] = []
    for name in cfg.eval.agents:
        role = name if name in BUILTIN_AGENTS else getattr(cfg.models.roles, name)
        for agent in role if isinstance(role, list) else [role]:
            if agent not in agents:
                agents.append(agent)
    return agents


# ------------------------------------------------------------------------------------- the stages


@dataclass(frozen=True)
class Stage:
    name: str  # the name run_stages uses
    job: str  # S-number and what it does (PLAN §3)
    milestone: str  # the milestone that builds it (PLAN §11)
    run: Callable[[Context], None] | None = None  # None until it is built


STAGES = (
    Stage("facts", "S1 fact sheets (before S0, whose leak gate votes on them)", "M1", facts_stage),
    Stage("select", "S0 seed selection and the entailment leak gate", "M1", select_stage),
    Stage("candidates", "S2-S8 each kept seed through the gates, with revisions", "M1", candidates_stage),
    Stage("audit", "S9 trace auditor", "M2"),
    Stage("package", "S10 the final selection, packaged into dataset/", "M1", package_stage),
    Stage("review", "the review/ pages for hand review", "M1", review_stage),
    Stage("evaluate", "in-process runner over a finished dataset", "M0", evaluate_stage),
)


def planned_stages(names: list[str]) -> list[Stage]:
    """The requested stages in pipeline order. Raises PipelineError for an unknown or unbuilt stage."""
    known = {stage.name: stage for stage in STAGES}
    if not names:
        raise PipelineError("run_stages is empty: pick an experiment, e.g. `+experiment=eval`")
    if unknown := [name for name in names if name not in known]:
        raise PipelineError(
            f"unknown stage(s) in run_stages: {', '.join(unknown)}. The stages, in order: {', '.join(known)}"
        )
    stages = [stage for stage in STAGES if stage.name in names]
    unbuilt = [stage for stage in stages if stage.run is None]
    if unbuilt:
        by_milestone: dict[str, list[str]] = {}
        for stage in unbuilt:
            by_milestone.setdefault(stage.milestone, []).append(stage.name)
        later = "; ".join(f"{ms} adds {', '.join(group)}" for ms, group in sorted(by_milestone.items()))
        built = ", ".join(stage.name for stage in STAGES if stage.run is not None)
        raise PipelineError(
            f"run_stages asks for stages that are not built yet ({later}); built so far: {built}"
        )
    return stages


# -------------------------------------------------------------------------------------------- run


def run_pipeline(cfg: Config, run_dir: Path) -> None:
    """Run the configured stages in order inside `run_dir`, skipping what is already done."""
    stages = planned_stages(cfg.run_stages)
    if any(stage.name == "evaluate" for stage in stages):
        eval_tasks(cfg)  # a bad dataset fails here, before anything is written
    if any(stage.name in ("facts", "select", "package", "review") for stage in stages):
        require_pilot(cfg)
    for warning in roster_warnings(cfg.models.roles):
        log.warning("roster: %s", warning)

    run_dir.mkdir(parents=True, exist_ok=True)
    write_snapshot(cfg, run_dir / "config.json")
    ctx = Context(cfg=cfg, run_dir=run_dir, ledger=Ledger(run_dir / "calls.jsonl", budget_usd=cfg.budget_usd))
    log.info("run folder %s, stages: %s", run_dir, ", ".join(stage.name for stage in stages))
    for stage in stages:
        stage.run(ctx)
    log.info("done; ledger spend $%.4f", ctx.ledger.spent())


def require_pilot(cfg: Config) -> Pilot:
    if cfg.pilot is None:
        raise PipelineError(
            "facts, select, package and review need the `pilot` block: run with `+experiment=pilot`"
        )
    return cfg.pilot


def read_seeds(ctx: Context) -> list[Seed]:
    if not select.seeds_path(ctx.run_dir).exists():
        raise PipelineError(f"{ctx.run_dir} has no seeds.jsonl: run the facts and select stages first")
    return select.read_seeds(ctx.run_dir)


def write_snapshot(cfg: Config, path: Path) -> None:
    """Write config.json; on resume, first check that only RESUMABLE settings changed."""
    new = cfg.model_dump(mode="json")
    if path.exists():
        old = with_added_keys(json.loads(path.read_text(encoding="utf-8")))
        if changed := [key for key in changed_keys(old, new) if key.split(".")[0] not in RESUMABLE]:
            raise PipelineError(
                f"{path.parent} was run with a different config (changed: {', '.join(changed)}). "
                "Start a new run folder, or resume with the original settings."
            )
    write_json(path, new)


def with_added_keys(old: dict[str, Any]) -> dict[str, Any]:
    """A stored config.json with each ADDED_KEYS key it lacks set to the value its run behaved under."""
    old = copy.deepcopy(old)
    for dotted, value in ADDED_KEYS.items():
        *parents, leaf = dotted.split(".")
        block: Any = old
        for parent in parents:
            block = block.setdefault(parent, {}) if isinstance(block, dict) else None
        if isinstance(block, dict):
            block.setdefault(leaf, value)
    return old


def changed_keys(old: dict[str, Any], new: dict[str, Any], prefix: str = "") -> list[str]:
    """The dotted keys whose values differ between two nested dicts."""
    keys = []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            keys += changed_keys(a, b, f"{prefix}{key}.")
        elif a != b:
            keys.append(prefix + key)
    return keys


# ------------------------------------------------------------------------------------- run folder


def candidate_dir(ctx: Context, task_id: str) -> Path:
    return ctx.run_dir / "candidates" / task_id


def read_status(ctx: Context, task_id: str) -> dict[str, Any]:
    return json.loads((candidate_dir(ctx, task_id) / "status.json").read_text(encoding="utf-8"))


def read_gates(version_dir: Path) -> list[GateResult]:
    path = version_dir / "gates.json"
    if not path.exists():
        return []
    return [GateResult.model_validate(result) for result in json.loads(path.read_text(encoding="utf-8"))]


def write_json(path: Path, value: Any) -> None:
    """A run-folder JSON file, written atomically: resume reads recipe.json, gates.json and status.json."""
    write_atomic(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def toml_string(value: str) -> str:
    """A TOML basic string. JSON's string escapes are a subset of TOML's, so json.dumps writes one."""
    return json.dumps(value, ensure_ascii=False)


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"
