"""D, the difficulty panel, and the probe tasks it shares with V2 (PLAN §3 S8, §6 Difficulty D and Probes,
§11 M1 reduced D; docs/pipeline.md §3 row D).

`run(ctx, cand)` solves the task closed-book with each `panel` model × `stages.gates.difficulty.k`, and the
prior-only probe with each panel model × `prior_only.k`, through the in-process runner (`evaluate.evaluate`,
graded with the gating judge samples). In the version folder:

    difficulty/closed_book/<version>/<model>/<NN>/   the closed-book trials (evaluate's layout)
    difficulty/prior_only/prior/<model>/<NN>/        the prior-only trials
    probes/prior/                                    the probe task: the same tests/, and a Background
                                                     cut to one setup line from the seed's target triplets

It records p̂ — the unweighted mean of the per-model pass rates, not a binomial CI, since the trials cluster
by model — with the per-model rates, a descriptive class (a class holds only when every model falls on
the same side of its boundary), the prior-only rates and the `textbook` flag (pooled Wilson lower bound
≥ prior_only.textbook_wilson_lb), and the first valid closed-book trial of each model, which the review page
shows. D always passes in M1: reduced D (k = 3) is descriptive and never caps anything.

Shared with V2 (gates/wellposed.py): `write_probe` copies the task folder with a new instruction.md, and
`run_panel` runs the panel through `evaluate`, retrying invalid trials once (PLAN §3). Probes are never
packaged (PLAN §3).
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from p2c_task_re import evaluate
from p2c_task_re.context import Context
from p2c_task_re.data.extraction import PaperExtraction, Triplet
from p2c_task_re.ledger import CallRecord, Ledger
from p2c_task_re.records import Candidate, GateResult

log = logging.getLogger(__name__)

TASK_FILES = ("instruction.md", "task.toml", "solution", "tests", "environment")  # docs/task_format.md §1
WILSON_Z = 1.96  # 95%: over 12 prior-only trials the 0.25 bound is first reached at 6 passes (PLAN §6)

# The Background body: from its heading up to the `# Question` heading (stages/build.py writes both).
_BACKGROUND = re.compile(
    r"^# Background[ \t]*\n(?P<body>.*?)(?=^# Question[ \t]*$)", re.MULTILINE | re.DOTALL
)


# --------------------------------------------------------------------------------------------- D


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Closed-book panel and prior-only probe; always passes in M1 (docs/pipeline.md §3 row D)."""
    gates = ctx.cfg.stages.gates
    tag = f"{cand.tag}/D"
    closed = run_panel(ctx, cand.dir, cand.dir / "difficulty" / "closed_book", k=gates.difficulty.k, tag=tag)
    setup = setup_line(cand)
    probe = write_probe(cand, "prior", replace_background(read_instruction(cand.dir), setup))
    prior = run_panel(ctx, probe, cand.dir / "difficulty" / "prior_only", k=gates.prior_only.k, tag=tag)

    per_model = {model: trial_stats(paths) for model, paths in closed.items()}
    rates = [stats["pass_rate"] for stats in per_model.values() if stats["pass_rate"] is not None]
    p_hat = round(fmean(rates), 4) if rates else None
    label = difficulty_class(rates, easy=gates.difficulty.easy, hard=gates.difficulty.hard) if rates else None

    prior_models = {model: trial_stats(paths) for model, paths in prior.items()}
    passes = sum(stats["passes"] for stats in prior_models.values())
    valid = sum(stats["valid"] for stats in prior_models.values())
    lower = round(wilson_lower(passes, valid), 4)
    textbook = valid > 0 and lower >= gates.prior_only.textbook_wilson_lb

    samples = {}  # the review page shows one closed-book answer per model: its first valid trial
    for model, paths in closed.items():
        if (path := first_valid(paths)) is not None:
            samples[model] = path.relative_to(cand.dir).as_posix()
    details: dict[str, Any] = {
        "k": gates.difficulty.k,
        "p_hat": p_hat,
        "class": label,
        "per_model": per_model,
        "prior_only": {
            "k": gates.prior_only.k,
            "setup": setup,
            "per_model": prior_models,
            "passes": passes,
            "valid": valid,
            "wilson_lb": lower,
            "textbook": textbook,
        },
        "samples": samples,
        "trials": "difficulty/closed_book",
        "probe": "probes/prior",
    }
    return GateResult(
        gate="D",
        passed=True,
        summary=_summary(p_hat, label, per_model, passes, valid, lower, textbook),
        details=details,
        cost_usd=panel_cost(ctx, tag, closed) + panel_cost(ctx, tag, prior),
    )


def difficulty_class(rates: list[float], *, easy: float, hard: float) -> str:
    """PLAN §6's descriptive class. Two models give one degree of freedom between clusters, so a class
    other than medium holds only when every model falls on the same side of its boundary."""
    if all(rate == 0 for rate in rates):
        return "unsolved"
    if all(rate >= easy for rate in rates):
        return "easy"
    if all(rate < hard for rate in rates):
        return "hard"
    return "medium"


def wilson_lower(successes: int, n: int, z: float = WILSON_Z) -> float:
    """The Wilson score interval's lower bound for `successes` of `n` (0 when there are no trials)."""
    if n == 0:
        return 0.0
    p = successes / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z * z / n))


def _summary(
    p_hat: float | None,
    label: str | None,
    per_model: dict[str, dict[str, Any]],
    passes: int,
    valid: int,
    lower: float,
    textbook: bool,
) -> str:
    if p_hat is None:
        closed = "no valid closed-book trial"
    else:
        rates = ", ".join(f"{model} {_rate(stats['pass_rate'])}" for model, stats in per_model.items())
        closed = f"p̂ {p_hat:.2f} ({rates}), {label}"
    flag = "textbook" if textbook else "not textbook"
    return f"{closed}; prior-only {passes}/{valid} passed, {flag} (Wilson lb {lower:.2f}); indicative only"


def _rate(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.2f}"


# ------------------------------------------------------------------------------------------ probes


def write_probe(cand: Candidate, name: str, instruction: str) -> Path:
    """probes/<name>/: a copy of the task folder with `instruction` as its instruction.md.

    tests/ is the task's own, so a probe is graded exactly as the task is; only what the solver reads
    changes (PLAN §3: `<task_id>--openbook` / `--prior`, same tests/, different instruction.md)."""
    probe = cand.dir / "probes" / name
    probe.mkdir(parents=True, exist_ok=True)
    for entry in TASK_FILES:
        source = cand.dir / entry
        if source.is_dir():
            shutil.copytree(source, probe / entry, dirs_exist_ok=True)
        elif source.exists():
            shutil.copy2(source, probe / entry)
    (probe / "instruction.md").write_text(instruction, encoding="utf-8")
    return probe


def read_instruction(task_dir: Path) -> str:
    return (task_dir / "instruction.md").read_text(encoding="utf-8")


def replace_background(instruction: str, background: str) -> str:
    """instruction.md with the body of `# Background` replaced; every other section unchanged."""
    match = _background(instruction)
    return f"{instruction[: match.start('body')]}\n{background.strip()}\n\n{instruction[match.end() :]}"


def add_section(instruction: str, heading: str, body: str) -> str:
    """instruction.md with a `# <heading>` section inserted after the Background, before `# Question`."""
    match = _background(instruction)
    return f"{instruction[: match.end()]}# {heading}\n\n{body.strip()}\n\n{instruction[match.end() :]}"


def _background(instruction: str) -> re.Match[str]:
    match = _BACKGROUND.search(instruction)
    if match is None:
        raise ValueError("instruction.md has no `# Background` section followed by `# Question`")
    return match


def setup_line(cand: Candidate) -> str:
    """The prior-only probe's whole Background: one line built from the seed's target triplets.

    The start cell type and species, then forward (and F5) the context and the perturbation, backward the
    observed outcome. Backward and F7 withhold the perturbation — F7's is the decisive experiment the
    solver must propose — and a triplet's `context` often names it ("exposed to Api5-OE conditioned media",
    "NSG-me4J/me4J mice", "BV2-CD22 vs BV2-miR9T": review finding 4), so neither shows the context.

    The backward outcome is `recipe.revealed_outcome`, the outcome exactly as the Background states it,
    which S3 already lints: the triplet's `delta` often names the perturbation ("SGC3027 did NOT promote
    CD8+ expansion"), and open_book.redacted can keep an interpretive clause that points at it ("... leading
    to its elevated secretion"). A recipe without one falls back to open_book.redacted, with a warning."""
    rows = target_triplets(cand)
    withheld = cand.recipe.direction == "backward" or cand.recipe.family == "F7"
    fields = [
        ("start cell type", _unique(row.starting_cell_state for row in rows)),
        ("species", _unique(row.species for row in rows)),
        ("context", "" if withheld else _unique(row.context for row in rows)),
    ]
    line = "Setup: " + "; ".join(f"{name} {value}" for name, value in fields if value) + "."
    if cand.recipe.direction == "backward":
        return f"{line} Observed outcome: {observed_outcome(cand)}"
    if cand.recipe.family == "F7":
        return line
    return f"{line} Perturbation: {_unique(row.description_of_perturbation for row in rows)}."


def observed_outcome(cand: Candidate) -> str:
    """A backward probe's observed outcome: `revealed_outcome`, else open_book.redacted (logged)."""
    outcome = cand.recipe.revealed_outcome
    if outcome is None:
        log.warning(
            "%s: the recipe has no revealed_outcome; the prior-only probe shows open_book.redacted instead",
            cand.tag,
        )
        outcome = cand.recipe.open_book.redacted
    return " ".join(outcome.split())  # the setup is one line


def target_triplets(cand: Candidate) -> list[Triplet]:
    """The seed's target rows of table_2, from papers/<paper_id>/extraction.json."""
    extraction = PaperExtraction.model_validate_json(
        (cand.paper_dir / "extraction.json").read_text(encoding="utf-8")
    )
    rows = {row.index: row for row in extraction.triplets}
    return [rows[index] for index in cand.seed.target]


def _unique(values: Iterable[str]) -> str:
    """The distinct non-empty values, in order, joined with "; "."""
    seen: list[str] = []
    for value in values:
        if value.strip() and value.strip() not in seen:
            seen.append(value.strip())
    return "; ".join(seen)


# ------------------------------------------------------------------------------------------- panel


@dataclass
class GateLedger:
    """The run's ledger as `evaluate` is handed it: every call it records is tagged under the gate's tag.

    evaluate tags a trial `<task folder name>/<model>/<NN>`, and here the folder is `v1`, `openbook` or
    `prior`, which names neither the candidate nor the gate; this puts the gate's tag
    (`<task_id>/v<N>/<gate>`, docs/pipeline.md §2) in front, so the run's spend per candidate and per gate
    stays readable from calls.jsonl. Budget checks go to the run's ledger unchanged."""

    ledger: Ledger
    prefix: str

    def record(self, call: CallRecord) -> None:
        self.ledger.record(call.model_copy(update={"tag": f"{self.prefix}/{call.tag}"}))

    def check_budget(self) -> None:
        self.ledger.check_budget()


def run_panel(ctx: Context, task_dir: Path, out_dir: Path, *, k: int, tag: str) -> dict[str, list[Path]]:
    """Each `panel` model × k on `task_dir` through `evaluate`, graded with the gating judge samples.

    Trials land in <out_dir>/<task_dir name>/<model>/<NN>/. A trial left invalid by a transient failure is
    retried once (PLAN §3) — evaluate resumes the finished ones. Returns each model's trial folders in
    sample order; `evaluate.finished_grading` of a folder is None for a trial still invalid."""
    panel = ctx.cfg.models.roles.panel
    folders = {
        spec.model: [out_dir / task_dir.name / spec.model / f"{n:02d}" for n in range(1, k + 1)]
        for spec in panel
    }
    judging = ctx.judging(samples=ctx.cfg.stages.gates.judge_samples)
    ledger = GateLedger(ctx.ledger, tag)
    for _attempt in range(2):
        evaluate.evaluate(
            [task_dir],
            panel,
            out_dir,
            k=k,
            judging=judging,
            ledger=ledger,  # duck-typed: evaluate only records and checks the budget
            concurrency=ctx.cfg.concurrency,
        )
        if all(evaluate.finished_grading(path) is not None for paths in folders.values() for path in paths):
            break
    return folders


def panel_cost(ctx: Context, tag: str, folders: dict[str, list[Path]]) -> float:
    """What the trials cost, solver and judges, read back from the ledger by their tags."""
    return sum(
        ctx.ledger.spent(tag=f"{tag}/{'/'.join(path.parts[-3:])}")
        for paths in folders.values()
        for path in paths
    )


def trial_stats(paths: list[Path]) -> dict[str, Any]:
    """One model's trials: how many ran, were valid, refused and passed; pass rate and mean s over valid."""
    gradings = [evaluate.finished_grading(path) for path in paths]
    valid = [grading for grading in gradings if grading is not None]
    passes = sum(bool(grading["passed"]) for grading in valid)
    return {
        "n": len(paths),
        "valid": len(valid),
        "refusals": sum(refused(path) for path in paths),
        "passes": passes,
        "pass_rate": round(passes / len(valid), 4) if valid else None,
        "mean_s": round(fmean(float(grading["s"]) for grading in valid), 4) if valid else None,
    }


def refused(trial_dir: Path) -> bool:
    """Whether the model refused in this trial (evaluate's solver.json); a refusal grades as a valid 0."""
    solver = trial_dir / "solver.json"
    if not solver.exists():
        return False
    try:
        return bool(json.loads(solver.read_text(encoding="utf-8")).get("refusal"))
    except ValueError:
        return False


def first_valid(paths: list[Path]) -> Path | None:
    return next((path for path in paths if evaluate.finished_grading(path) is not None), None)
