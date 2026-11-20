"""S0 seed selection: triplet tiers, seed specs, the two leak screens, and the pilot's choices.

PLAN §1 (direction, reveal/withhold), §7 (the family table), §8 (seed tiers, the entailment gate, the
sibling-echo screen); docs/pipeline.md §1-§3 and §5.

S1 (stages/facts.py) runs first: it writes each pilot paper's material (`write_papers`) and its fact
sheet. Then, one paper at a time:

    extraction.json + paper.txt + facts.json
      -> tier_of()            every triplet: A, A', C, or excluded with its reason
      -> build_seeds()        every seed spec per family x direction (no cap yet), then the token screens
      -> fact_drop()          the fact sheet's verdict: target_unverified, not_replicated
      -> leak_vote()          the checker vote, one target fact at a time: "does the title+abstract
                              already state this?" (the claim the candidate leak gate will see)
      -> cap_seeds()          at most SEEDS_PER_SPEC live seeds per family and direction, best ranked first
      -> choose_candidates()  the seeds that enter the candidate loop

Everything except `leak_vote` is pure code over the extraction, the paper text and the fact sheet, so the
tiers, the family builders, the screens, the fact drops and the cap are tested without a model call.
`entailment` is the only model call of this stage; `stages/build.py`'s leak gate calls the same function
on a candidate's target facts and, with `kind="graded"`, on what an F5 or F7 task grades (its gold sentence
and its core criteria), which it saves per candidate with `vote_claims(..., binding=vote_binding(...))`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from p2c_task_re.config import Config, Pilot, Select
from p2c_task_re.context import Context, StageError, fill, load_prompt, parse_json_object
from p2c_task_re.data.extraction import PaperExtraction, Triplet, load_corpus
from p2c_task_re.data.jats import PaperText, parse_jats
from p2c_task_re.data.meca import MecaIndex
from p2c_task_re.llm import RoleSpec
from p2c_task_re.records import Entailment, FactSheet, Seed, strict_schema, write_atomic
from p2c_task_re.text import normalize

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).parent / "prompts"
FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F7")  # F6 (two-hop chains) is deferred to M2 (PLAN §11)

# Two live seeds per paper, family and direction: enough supply for pilot.candidates_per_paper (6 per
# paper) without one family filling a paper's slots. The cap applies after the leak vote, so a seed the
# abstract gives away never takes a place another seed could have had.
SEEDS_PER_SPEC = 2
# How many sibling triplets a seed may offer the architect as context or distractors.
SIBLINGS_PER_SEED = 3


# ----------------------------------------------------------------------------- seed tiers (PLAN §8)

# "A quantitative value" = a number with a unit, a percentage or a fold change (PLAN §8 rich delta (c)).
# The look-behind drops digits inside a name (CD8, IL-6, DC50): the number may not follow a letter.
_UNITS = r"%|-?\s?fold|[nµμupm]?M|[nµμupmk]?g|[mµμu]?[lL]|kDa|min|h|hr|hrs|hours|days?|dpi|wks?|weeks?|°C"
_QUANTITY = re.compile(rf"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?\s*(?:{_UNITS})(?![A-Za-z0-9])")
_FOLD = re.compile(r"\bfold[- ](?:change|increase|decrease|higher|lower|more|less)\b", re.IGNORECASE)

# A named marker: a token carrying a digit (CD22, lhx1a, IL-6) or an internal capital (pAkt, IFNγ).
# Units, assay names and bookkeeping abbreviations are not markers.
_TOKEN = re.compile(r"[A-Za-zα-ωΑ-Ω][A-Za-z0-9α-ωΑ-Ω]*(?:[-/.][A-Za-z0-9α-ωΑ-Ω]+)*")
_NON_MARKER_WORDS = """
    dna rna mrna cdna pcr qpcr rt-qpcr rt rna-seq snrna-seq scrna-seq elisa facs ihc em mri pla
    wt ko oe ns sd sem ci ic50 ec50 dc50 dmax kda nm mm um ng mg ug pg ml ul dpi
"""
_NON_MARKERS = frozenset(_NON_MARKER_WORDS.split())

# PLAN §8 rich delta (a): the null-phenotype exclusion is a *family* of phrasings, not one literal
# string. A delta carrying any of them reports no phenotype, so it is never A'.
_NO_PHENOTYPE = re.compile(
    r"no (?:distinct|detectable|new|other|overt|observable|apparent|measurable)[^.;]{0,80}phenotype"
    r"|no phenotype|no (?:state|phenotypic) change|without a distinct"
    r"|abundance[- ]only change|failed induction|negative result",
    re.IGNORECASE,
)
# Explicit abolish / no-change language: what makes a self-loop a Tier C null arm, and what marks one
# clause of a delta as reporting an absence rather than a result.
_NO_CHANGE = re.compile(
    r"\bno (?:change|significant change|difference|effect|increase|decrease|detectable|observable)\b"
    r"|\bnot (?:significantly |observably |detectably )?(?:change|changed|altered|alter|affected|"
    r"induce|induced|promote|promoted|reduce|reduced|increase|increased|suppress|suppressed|detected|"
    r"detectable|significant)\b"
    r"|\b(?:did|does|do|was|were) not\b|\bfail(?:ed|s) to\b|\bunchanged\b|\bunaffected\b"
    r"|\babolish(?:ed|es)?\b|\bblock(?:ed|s|ing)\b|\bprevent(?:ed|s)\b|\bsuppress(?:ed|ion|es)\b"
    r"|\brestor(?:ed|ing) (?:it |them )?to control\b|\bremained\b|\bnone of\b|\bno longer\b",
    re.IGNORECASE,
)
# PLAN §8 exclusions: a perturbation that states its own intended outcome leaks the answer.
_INTENT = re.compile(
    r"\b(?:in order to|designed to|so as to)\b"
    r"|\bto (?:induce|activate|block|deplete|abolish|suppress|drive|promote|mimic|trigger|prevent|"
    r"rescue|restore|enhance|impair)\b",
    re.IGNORECASE,
)

# Direction words: F1 needs a panel with mixed directions, and F4's distractors need a different reported
# outcome. Each stem starts a word ("increase" matches "increased"); none matches inside a compound such as
# "LPS-induced", and the flat words are whole words ("normal", never "normalized").
_UP_WORDS = """
    increase elevated elevation upregulat higher enhanced gain rise expanded expansion induced
    induction restored greater accumulation enriched
"""
_DOWN_WORDS = """
    decrease reduced reduction lower loss lost downregulat impaired diminished fewer depleted
    abolished blocked prevented suppress attenuated
"""
_FLAT_WORDS = (
    "unchanged",
    "no change",
    "not changed",
    "no significant",
    "comparable",
    "unaffected",
    "normal",
)


def _stems(words: Iterable[str]) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-])(?:{'|'.join(map(re.escape, words))})", re.IGNORECASE)


_UP = _stems(_UP_WORDS.split())
_DOWN = _stems(_DOWN_WORDS.split())
_FLAT = re.compile(rf"(?<![\w-])(?:{'|'.join(map(re.escape, _FLAT_WORDS))})(?![\w-])", re.IGNORECASE)
# A fragment that negates its verb ("did NOT promote CD8+ expansion") states no up or down direction.
_NEGATION = re.compile(r"\b(?:not|fail(?:s|ed)? to|without)\b", re.IGNORECASE)

Tier = Literal["A", "A'", "C"]
_TIER_RANK = {"A": 0, "A'": 1, "C": 2}


@dataclass(frozen=True)
class TierVerdict:
    """What `tier_of` found: the tier (None = excluded), its flags, and why it was excluded."""

    tier: Tier | None
    flags: tuple[str, ...] = ()
    reason: str = ""


def clauses(delta: str) -> list[str]:
    """A delta is written as statements separated by `;`, `.` or a dash; this splits them."""
    parts = re.split(r"[;.]\s+|\s+[-–—]+\s+|\.$", delta)
    return [part.strip() for part in parts if part and part.strip()]


def markers(text: str) -> set[str]:
    """The named markers in `text`, case-folded (`cd22`, `pakt`, `lhx1a`, `ifnγ`)."""
    found: set[str] = set()
    for token in _TOKEN.findall(text):
        name = token.strip("-/.")
        if len(name) < 2 or name.casefold() in _NON_MARKERS:
            continue
        if any(ch.isdigit() for ch in name) or any(ch.isupper() for ch in name[1:]):
            found.add(name.casefold())
    return found


def has_quantity(text: str) -> bool:
    """A number with a unit, a percentage or a fold change — not a digit inside a gene name (PLAN §8)."""
    return bool(_QUANTITY.search(text) or _FOLD.search(text))


def directions(text: str) -> set[str]:
    """Which direction classes the text states: `up`, `down`, `unchanged`."""
    found = set()
    if _UP.search(text):
        found.add("up")
    if _DOWN.search(text):
        found.add("down")
    if _FLAT.search(text):
        found.add("unchanged")
    return found


def stated_directions(fragment: str) -> set[str]:
    """`directions`, except that a negated fragment states no up or down ("did not promote expansion")."""
    found = directions(fragment)
    return found - {"up", "down"} if _NEGATION.search(fragment) else found


def canonical(name: str) -> str:
    """One spelling per readout: case-folded, without hyphens, slashes or dots (IL-6, Il6 → il6)."""
    return re.sub(r"[-/.]", "", name.casefold())


_PHOSPHO = re.compile(r"^(?:phospho-|p-(?=[A-Z])|p(?=[A-Z]))")
# A plain word glued to a name ("LPS-induced", "cKO-driven", "CD22R130A-expressing") is not part of it.
_WORD_SUFFIX = re.compile(r"(?:-[a-z]{4,})+$")
# Capitalised words that `markers` takes for names ("NOT", "OR") and assay abbreviations: not readouts.
_NOT_READOUT_WORDS = """
    not no nor and or all did qpcr rtqpcr qrtpcr rtpcr pcr elisa facs ihc if wb rnaseq scrnaseq snrnaseq
    chipseq atacseq mri ko wt oe cko ngml μgml ugml mgml mgkg μm um nm mm μl ml
"""
_NOT_READOUTS = frozenset(_NOT_READOUT_WORDS.split())


def readouts(text: str) -> set[str]:
    """The readouts `text` names, canonical: its markers with a phospho prefix folded in (pFGFR1, p-FGFR1,
    phospho-FGFR1 and FGFR1 are one readout; pAkt gives akt)."""
    found: set[str] = set()
    for token in _TOKEN.findall(text):
        name = _WORD_SUFFIX.sub("", token.strip("-/."))
        stripped = _PHOSPHO.sub("", name)
        names = {stripped.casefold()} if stripped != name and len(stripped) >= 2 else markers(name)
        found |= {canonical(each) for each in names}
    return found - _NOT_READOUTS


def marker_directions(delta: str) -> dict[str, set[str]]:
    """Each readout the delta names, with the directions stated about it.

    A direction word qualifies the readouts of its own fragment (a clause cut at commas and parentheses).
    A fragment that names readouts but no direction takes the direction of the previous fragment of its
    clause that names readouts and states one ("Increased IL-6, IL-8 and TNFα"), or else of the next
    fragment that states one ("IL-6, IL-8 and TNFα were all reduced"). A fragment with no readout gives
    nothing to its neighbours, so "(unchanged size)" leaves the readouts after it alone.
    """
    found: dict[str, set[str]] = {}
    for clause in clauses(delta):
        fragments = [(readouts(part), stated_directions(part)) for part in re.split(r"[(),]", clause)]
        last: set[str] = set()
        for position, (names, stated) in enumerate(fragments):
            if not names:
                continue
            if not stated:
                later = (each for _, each in fragments[position + 1 :] if each)
                stated = last or next(later, set())
            else:
                last = stated
            for name in names:
                found.setdefault(name, set()).update(stated)
    return found


def informative(clause: str) -> bool:
    """A clause states a result: a quantitative value, or at least two named markers (PLAN §8 (c))."""
    return has_quantity(clause) or len(markers(clause)) >= 2


def rich_delta(delta: str) -> bool:
    """At least one informative clause that is not a no-change clause."""
    return any(informative(clause) and not _NO_CHANGE.search(clause) for clause in clauses(delta))


def null_delta(delta: str) -> bool:
    """The delta reports no phenotype: the exclusion family fires, or nothing informative is left."""
    return bool(_NO_PHENOTYPE.search(delta)) or not rich_delta(delta)


def tier_of(triplet: Triplet) -> TierVerdict:
    """The triplet's seed tier (PLAN §8): A, A', C, or excluded with the reason.

    A'  primary + rich delta + `validated`, or `single_experiment` under the carve-out (flagged
        `needs_replication`, which S1 then has to see replicated).
    A   A' + `mechanism_source = explicitly_described`; the only tier F5 and F7 may use.
    C   a self-loop with explicit abolish / no-change language, exempt from the rich-delta rule. It
        never carries a gold alone, only as the null half of a pair.
    A' and C are mutually exclusive: a delta matching null language is C, never A' (PLAN §8 (b)).
    """
    if triplet.evidence_source != "primary":
        return TierVerdict(None, reason=f"evidence_source {triplet.evidence_source or 'unset'}")
    if triplet.experiment_confidence in ("preliminary", "speculated", ""):
        return TierVerdict(None, reason=f"confidence {triplet.experiment_confidence or 'unset'}")
    if _INTENT.search(triplet.description_of_perturbation):
        return TierVerdict(None, reason="intent-leaking perturbation")
    if null_delta(triplet.delta):
        null_language = _NO_CHANGE.search(triplet.delta) or _NO_PHENOTYPE.search(triplet.delta)
        if triplet.is_self_loop and null_language:
            return TierVerdict("C")
        return TierVerdict(None, reason="null or thin delta")
    flags = ("needs_replication",) if triplet.experiment_confidence == "single_experiment" else ()
    tier: Tier = "A" if triplet.mechanism_source == "explicitly_described" else "A'"
    return TierVerdict(tier, flags=flags)


def meets(tier: Tier | None, required: Tier) -> bool:
    """Whether `tier` satisfies a family's requirement; A satisfies A' (it is A' plus a mechanism)."""
    if tier is None:
        return False
    return tier in ("A", "A'") if required == "A'" else tier == required


# ------------------------------------------------------------- seed specs per family (PLAN §1, §7)

# The triplet fields a solver is given and the ones it must predict (PLAN §1's direction table). F5
# withholds only the mechanism; F7 withholds the decisive arm entirely, its design included.
REVEAL_FIELDS: dict[str, list[str]] = {
    "forward": [
        "species",
        "starting_cell_state",
        "description_of_perturbation",
        "perturbation_modality",
        "cell_assay",
        "context",
    ],
    "backward": ["species", "starting_cell_state", "ending_cell_state", "delta", "cell_assay", "context"],
    "F5": [
        "species",
        "starting_cell_state",
        "ending_cell_state",
        "description_of_perturbation",
        "perturbation_modality",
        "delta",
        "cell_assay",
        "context",
    ],
    "F7": ["species", "starting_cell_state", "cell_assay", "context"],
}
WITHHOLD_FIELDS: dict[str, list[str]] = {
    "forward": ["ending_cell_state", "delta", "mechanism"],
    "backward": ["description_of_perturbation", "perturbation_modality", "mechanism"],
    "F5": ["mechanism"],
    "F7": ["description_of_perturbation", "perturbation_modality", "ending_cell_state", "delta", "mechanism"],
}

# F7's decisive arm, and the control / blockade / rescue vocabulary that finds it. "control" alone is
# not in the list: nearly every perturbation names its own empty-vector or untreated control.
_CONTROL_ARM = re.compile(
    r"\b(?:inhibitor|inhibition|antagonist|blockade|blocking|neutralizing|rescue|rescued|mutant|"
    r"catalytically dead|dominant[- ]negative|deficient|knockout|deletion|vehicle|isotype)\b|-/-",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Spec:
    """One seed before its screens: which triplets it uses and how (docs/pipeline.md §1)."""

    family: str
    direction: str | None
    target: tuple[int, ...]
    context: tuple[int, ...] = ()
    distractors: tuple[int, ...] = ()
    flags: tuple[str, ...] = ()
    rank: tuple[int, ...] = ()  # within one family and direction, lower first (after the tier)
    reject: str | None = None  # built only to be recorded as dropped with this reason


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def _siblings(triplet: Triplet, rows: Sequence[Triplet], tiers: dict[int, TierVerdict]) -> list[Triplet]:
    """Every other tiered triplet on the same start state, in row order.

    Uncapped on purpose: each family filters these down to the arms it needs and only then keeps the
    first SIBLINGS_PER_SEED, so row order cannot hide the arm that makes a question work.
    """
    return [
        row
        for row in rows
        if row.index != triplet.index
        and tiers[row.index].tier is not None
        and _fold(row.starting_cell_state) == _fold(triplet.starting_cell_state)
    ]


def _non_null_arms(triplet: Triplet, rows: Sequence[Triplet], tiers: dict[int, TierVerdict]) -> list[Triplet]:
    """The A'/A arms on the same start state: an F2 pair's non-null half, F7's competing results."""
    return [row for row in _siblings(triplet, rows, tiers) if meets(tiers[row.index].tier, "A'")]


def _distinct_perturbations(arms: Sequence[Triplet]) -> list[Triplet]:
    """One arm per intervention, the first in `arms`: a paper measures several readouts of one
    intervention, and a closed choice must not offer the same intervention twice (PLAN §1 "a closed
    choice, always"). Two arms are one intervention when `_same_perturbation` says so."""
    kept: list[Triplet] = []
    for arm in arms:
        if not any(_same_perturbation(arm, other) for other in kept):
            kept.append(arm)
    return kept


def _groups(rows: Sequence[Triplet], tiers: dict[int, TierVerdict]) -> dict[tuple[str, str], list[Triplet]]:
    """A'/A arms grouped by start state and assay — one group is one comparable readout (F3).

    An arm with no assay named joins no group: "a comparable readout" has to be stated to be checked.
    """
    groups: dict[tuple[str, str], list[Triplet]] = {}
    for row in rows:
        if meets(tiers[row.index].tier, "A'") and row.cell_assay.strip():
            key = (_fold(row.starting_cell_state), _fold(row.cell_assay))
            groups.setdefault(key, []).append(row)
    return groups


def _null_arm(triplet: Triplet, tiers: dict[int, TierVerdict]) -> bool:
    """A Tier C arm whose delta really reports nothing — what F2 asks the solver to predict.

    Tier C admits a self-loop whose delta also carries a result clause (an abundance change, a
    target-engagement measurement). Such an arm is not a null control arm, so F2 skips it: a
    quantitative value anywhere in the delta, or any informative non-null clause, disqualifies it.
    """
    return (
        tiers[triplet.index].tier == "C" and not has_quantity(triplet.delta) and not rich_delta(triplet.delta)
    )


# How a readout is measured, not what is measured: two arms that share only these do not share a readout.
def _same_perturbation(arm: Triplet, row: Triplet) -> bool:
    """One intervention: the same description, or the same named agents once the setup's names are set
    aside ("Prmt7 cKO (CD4-Cre)" and "Prmt7fl/fl;CD4-Cre, sorted CD8+ T cells"; "IL-1α + IL-15 at 3 h"
    and "IL-1α + IL-15 dose-response"). Doses, timepoints and assays do not make a new intervention."""
    if _fold(arm.description_of_perturbation) == _fold(row.description_of_perturbation):
        return True
    mine, theirs = _agent_names(arm), _agent_names(row)
    return bool(mine) and mine == theirs


def _perturbation_names(triplet: Triplet) -> set[str]:
    return {canonical(key) for key in name_keys(_field_text(triplet, ["description_of_perturbation"]))}


_SETUP_FIELDS = ["starting_cell_state", "species", "context", "cell_assay"]


def _agent_names(triplet: Triplet) -> set[str]:
    """The named agents of a perturbation: its names less those of its setup (CD8+ T cells, B16-F10)."""
    setup = {canonical(key) for key in name_keys(_field_text(triplet, _SETUP_FIELDS))}
    return _perturbation_names(triplet) - setup


def shared_readouts(null: Triplet, arm: Triplet) -> set[str]:
    """The named readouts both arms measure (their deltas' and assays' readouts), not counting a name of
    either arm's own perturbation: the perturbed gene in a delta is not a measured readout. Assay
    abbreviations and capitalised plain words never count (`readouts`)."""
    measured = (readouts(null.delta) | readouts(null.cell_assay)) & (
        readouts(arm.delta) | readouts(arm.cell_assay)
    )
    return measured - _perturbation_names(null) - _perturbation_names(arm)


# Every text field of a triplet: where null_licence looks for an agent elsewhere in the paper.
TRIPLET_TEXT_FIELDS = (
    "starting_cell_state",
    "ending_cell_state",
    "species",
    "description_of_perturbation",
    "perturbation_modality",
    "cell_assay",
    "context",
    "delta",
    "mechanism",
)


def name_keys(text: str) -> set[str]:
    """The name-like words of `text` (markers) in each form another field may write them: whole, without
    hyphens, without a phospho prefix, and each name-like part of a hyphen compound (CD22R130A-expressing
    gives cd22r130a-expressing, cd22r130aexpressing and cd22r130a)."""
    keys: set[str] = set()
    for token in _TOKEN.findall(normalize(text)):
        whole = token.strip("-/.")
        for form in (whole, *(part for part in re.split(r"[-/.]", whole) if len(part) >= 3)):
            for name in readouts(form) | markers(form):
                keys |= {name, canonical(name)}
    return {key for key in keys if canonical(key) not in _NOT_READOUTS}


def null_licence(null: Triplet, pairs: Sequence[Triplet], rows: Sequence[Triplet]) -> tuple[int, str | None]:
    """Whether the facts a question may reveal can license an F2 null arm, and how well (PLAN §7 F2).

    Two tests, both on the extraction alone:
    (i) same-readout positive: a paired non-null arm measures at least one readout the null arm
        measures, so a solver can see the readout respond to something else;
    (ii) the agent is characterised: every name in the null arm's perturbation that the shared setup
         and the pairs' perturbations do not already give appears in some other triplet of the paper,
         so the paper says what the agent does. Only name-like words count (IL-9, CD22R130A, IRAK4):
         plain words ("alone", "pre-treatment") are not an agent.
    Returns (the best pair's readout overlap, None) or (0, "null_not_licensable").
    """
    overlap = max((len(shared_readouts(null, arm)) for arm in pairs), default=0)
    if not overlap:
        return 0, "null_not_licensable"
    shared = name_keys(_field_text(null, ["starting_cell_state", "species", "context", "cell_assay"]))
    for arm in pairs:
        shared |= name_keys(_field_text(arm, ["description_of_perturbation", "perturbation_modality"]))
    elsewhere: set[str] = set()
    for row in rows:
        if row.index != null.index:
            elsewhere |= name_keys(_field_text(row, TRIPLET_TEXT_FIELDS))
    for token in _TOKEN.findall(normalize(null.description_of_perturbation)):
        keys = name_keys(token)
        if keys and not keys & shared and not keys & elsewhere:
            return 0, "null_not_licensable"
    return overlap, None


def separable(target: Triplet, arm: Triplet) -> bool:
    """Can the reported data tell `arm` from the backward target, given the target's outcome? (PLAN §1)

    Only when the arm reports one of the target's own readouts moving another way. An arm that reports
    the same readout the same way, or with no direction, could have produced the outcome; an arm that
    never reports the target's readout is told apart only by which assay the paper happened to run on
    it, which a solver cannot reason about (the first pilot's architects withdrew every such seed).
    """
    mine, theirs = marker_directions(target.delta), marker_directions(arm.delta)
    shared = mine.keys() & theirs.keys()
    return any(mine[name] and theirs[name] and not mine[name] & theirs[name] for name in shared)


def mixed_panel(delta: str) -> bool:
    """F1's discordance test: ≥3 readouts, two of which move in different directions (each readout's
    stated directions known and disjoint), so the panel has a discordant marker."""
    stated = [found for found in marker_directions(delta).values() if found]
    discordant = any(not a & b for i, a in enumerate(stated) for b in stated[i + 1 :])
    return len(readouts(delta)) >= 3 and discordant


def family_specs(
    rows: Sequence[Triplet],
    tiers: dict[int, TierVerdict],
    family: str,
    excluded: Collection[int] = (),
) -> list[Spec]:
    """Every seed spec a family can build from one paper's triplets (PLAN §7 and its backward variants).

    No spec targets a triplet in `excluded` (what the hand-built M0 examples withhold); an F3 group
    drops the excluded arm and stays a spec while three arms remain.
    """
    if family not in FAMILIES:
        raise ValueError(f"family {family!r} is not one of {FAMILIES}")
    specs: list[Spec] = []
    targets = [row for row in rows if row.index not in excluded]

    if family == "F1":  # marker panel: >=3 markers in mixed directions, so a discordant marker exists
        for row in targets:
            if meets(tiers[row.index].tier, "A'") and mixed_panel(row.delta):
                siblings = _siblings(row, rows, tiers)[:SIBLINGS_PER_SEED]
                specs.append(Spec("F1", "forward", (row.index,), tuple(s.index for s in siblings)))

    elif family == "F2":  # a Tier C null arm paired with a non-null arm on the same start state
        for row in targets:
            if not _null_arm(row, tiers):
                continue
            # Never the null arm's own intervention: in a backward choice two outcomes would share it.
            others = [arm for arm in _non_null_arms(row, rows, tiers) if not _same_perturbation(arm, row)]
            # Each intervention is represented by its arm on the null arm's own readouts, and those come
            # first: they are what licenses "no change" (null_licence (i)).
            others.sort(key=lambda arm: (-len(shared_readouts(row, arm)), arm.index))
            pairs = _distinct_perturbations(others)[:SIBLINGS_PER_SEED]
            if not pairs:
                continue
            overlap, reject = null_licence(row, pairs, rows)
            arms = tuple(arm.index for arm in pairs)
            rank = (-overlap, -len(arms))
            flags = ("paired_null",)
            specs.append(Spec("F2", "forward", (row.index,), arms, flags=flags, rank=rank, reject=reject))
            # Backward assigns outcomes to interventions, so each option must report the null arm's readout:
            # otherwise only the assay the paper ran on it tells the options apart.
            options = tuple(arm.index for arm in pairs if shared_readouts(row, arm))
            if options:
                specs.append(
                    Spec("F2", "backward", (row.index,), options, options, flags, rank=rank, reject=reject)
                )

    elif family == "F3":  # >=3 arms on one start state with a comparable readout
        for group in _groups(rows, tiers).values():
            arms = [row for row in group if row.index not in excluded]
            if len(arms) >= 3:
                specs.append(Spec("F3", "forward", tuple(row.index for row in arms)))

    elif family == "F4":  # which of the paper's own arms on this start state produced the outcome
        for row in targets:
            if not meets(tiers[row.index].tier, "A'") or row.is_self_loop:
                continue
            # An option is an intervention, and every one of its arms must be separable from the target:
            # one arm on the target's readout moving the same way makes it a second right answer.
            by_perturbation: dict[str, list[Triplet]] = {}
            for arm in _non_null_arms(row, rows, tiers):
                if not _same_perturbation(arm, row):
                    by_perturbation.setdefault(_fold(arm.description_of_perturbation), []).append(arm)

            # An arm measured on the target's own readout is the better distractor: the question then
            # compares like with like instead of asking about another assay's endpoint.
            def like_first(arm: Triplet, target: Triplet = row) -> tuple[bool, int]:
                return _fold(arm.cell_assay) != _fold(target.cell_assay), arm.index

            options = [
                min(group, key=like_first)
                for group in by_perturbation.values()
                if all(separable(row, arm) for arm in group)
            ]
            options.sort(key=like_first)
            distractors = tuple(arm.index for arm in options[:SIBLINGS_PER_SEED])
            if len(distractors) >= 2:
                specs.append(Spec("F4", "backward", (row.index,), distractors, distractors))

    elif family == "F5":  # the paper's explicit mechanism: Tier A only
        for row in targets:
            if tiers[row.index].tier == "A":
                siblings = _siblings(row, rows, tiers)[:SIBLINGS_PER_SEED]
                specs.append(Spec("F5", None, (row.index,), tuple(s.index for s in siblings)))

    elif family == "F7":  # the control / blockade / rescue arm that discriminates the explanations
        for row in targets:
            verdict = tiers[row.index]
            if verdict.tier is None or row.mechanism_source != "explicitly_described":
                continue
            if not _CONTROL_ARM.search(row.description_of_perturbation):
                continue
            arms = _distinct_perturbations(_non_null_arms(row, rows, tiers))[:SIBLINGS_PER_SEED]
            if len(arms) < 2:  # at least two competing explanations for the control to discriminate
                continue
            flags = ("paired_null",) if verdict.tier == "C" else ()
            specs.append(Spec("F7", None, (row.index,), tuple(arm.index for arm in arms), flags=flags))

    return specs


# -------------------------------------------------------------- the two token screens (PLAN §1, §8)

# Function words only: a direction word and a marker both have to count towards a leak, since that is
# what a title or abstract gives away (PLAN §1: "token means are a cheap pre-filter").
_STOPWORD_LIST = """
    and the for with without from this that these those its their not nor but you our use used using
    via per versus also only same both each other all any some more most less least into onto over
    under after before during between within when where which while who whom whose than then there
    here very much many such been being was were are is
"""
_STOPWORDS = frozenset(_STOPWORD_LIST.split())


def tokens(text: str) -> set[str]:
    """The content tokens of `text`, case-folded: the unit both token screens count in."""
    found = set()
    for token in _TOKEN.findall(normalize(text)):
        name = token.strip("-/.").casefold()
        if len(name) >= 3 and name not in _STOPWORDS:
            found.add(name)
    return found


def _field_text(triplet: Triplet, fields: Sequence[str]) -> str:
    return " ".join(getattr(triplet, name) for name in fields)


def token_leak(withheld: str, revealed: str, title_abstract: str) -> float:
    """The fraction of the withheld text's distinctive tokens that title+abstract recovers.

    Distinctive = a token of the withheld fields the solver is not given anyway. A cheap pre-filter and
    a reported statistic; the gate that decides is `entailment` (PLAN §1, §8).
    """
    distinctive = tokens(withheld) - tokens(revealed)
    if not distinctive:
        return 0.0
    return len(distinctive & tokens(title_abstract)) / len(distinctive)


def sibling_echo(target: Triplet, siblings: Sequence[Triplet], *, include_mechanism: bool = True) -> float:
    """The fraction of the target's distinctive perturbation tokens a revealed sibling already states.

    PLAN §8: 48% of triplets cross-mention one another, and 119 put a control's outcome verbatim in a
    sibling's `mechanism`. Distinctive = tokens of the target's perturbation that are neither in the
    shared setup (start state, species, context, assay) nor in another arm's own perturbation.
    `include_mechanism` is False for a seed that bans the siblings' mechanism from P: a field that is
    never revealed cannot echo.
    """
    if not siblings:
        return 0.0
    shared = tokens(_field_text(target, ["starting_cell_state", "species", "context", "cell_assay"]))
    for sibling in siblings:
        shared |= tokens(_field_text(sibling, ["description_of_perturbation", "perturbation_modality"]))
    distinctive = tokens(_field_text(target, ["description_of_perturbation", "perturbation_modality"]))
    distinctive -= shared
    if not distinctive:
        return 0.0
    fields = ["delta", "mechanism"] if include_mechanism else ["delta"]
    revealed: set[str] = set()
    for sibling in siblings:
        revealed |= tokens(_field_text(sibling, fields))
    return len(distinctive & revealed) / len(distinctive)


# ---------------------------------------------------------------- the entailment leak gate (PLAN §8)


class _Vote(BaseModel):
    """One checker's verdict: a small fixed shape, so it goes through strict structured output."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["entailed", "not_entailed"]
    evidence: str


def checker_specs(ctx: Context, votes: int) -> list[RoleSpec]:
    """`votes` checker models: each model once, then the non-generator model again (PLAN §3)."""
    checkers = ctx.spec("checker")
    if not isinstance(checkers, list) or not checkers:
        raise ValueError("models.roles.checker must be a non-empty list of models")
    generator = ctx.spec("generator")
    generator_model = generator.model if isinstance(generator, RoleSpec) else ""
    others = [spec for spec in checkers if spec.model != generator_model] or checkers
    order = list(checkers)
    while len(order) < votes:
        order.append(others[(len(order) - len(checkers)) % len(others)])
    return order[:votes]


class _GradedVote(BaseModel):
    """One checker's verdict on a graded claim (prompts/entailment_graded.md). The fields are in the order
    the checker writes them: the split into stated and missing parts comes before the verdict it decides.
    `missing_is_general_knowledge` is recorded for the review page and decides nothing."""

    model_config = ConfigDict(extra="forbid")

    stated: list[str]
    missing: str
    verdict: Literal["entailed", "partial", "not_entailed"]
    missing_is_general_knowledge: bool


# What a claim is: a reported result (S0, and a candidate's target facts), or something the task grades
# (an F5/F7 candidate's gold sentence and core criteria). Each kind has its prompt and its vote shape.
ENTAILMENT_KINDS: dict[str, tuple[str, type[BaseModel]]] = {
    "result": ("entailment.md", _Vote),
    "graded": ("entailment_graded.md", _GradedVote),
}
USABLE_VERDICTS = ("entailed", "partial", "not_entailed")  # `partial` only from a graded vote
# A `missing` field that names nothing: an `entailed` graded vote may carry it. Matched whole: a bare
# "None", "Nothing", "N/A" or "Not applicable", alone or with a comment after a punctuation mark ("None; all
# required parts are stated."), or a sentence that says no part is missing ("Nothing is missing.", "No
# parts missing", "All required parts are stated."). A text that opens with a negation and names a part
# ("No statement that ...", "Nothing about ...", "None, except ...") still names a missing part.
NOTHING_MISSING = re.compile(
    r"\W*(?:"
    r"(?:none|nothing|n/a|na|null|not applicable)\b"
    r"(?:\W*|(?:\s*[.;,:(—–]|\s+-\s)(?!.*\b(?:except|but|other than|apart from|aside from|only|however)\b).*)"
    r"|(?:none|nothing)(?: of the (?:required )?parts)?(?: (?:is|are))? (?:missing|unstated|identified"
    r"|left out)\W*"
    r"|no (?:required )?parts?(?: (?:is|are))?(?: (?:missing|unstated))?\W*"
    r"|no (?:missing|unstated)(?: required)? parts?\W*"
    r"|(?:all|every) (?:required )?parts? (?:is|are) stated\W*"
    r")?",
    re.I | re.S,
)


def entailment(
    ctx: Context, claim: str, title: str, abstract: str, *, tag: str, kind: str = "result", role: str = ""
) -> Entailment:
    """Do the title and abstract already state this claim? (PLAN §8's leak gate.)

    `stages.select.entailment_votes` checker votes, each a strict structured object; a majority of
    "entailed" votes among the usable ones means this claim is already public. `kind` picks the prompt and
    the vote shape (`ENTAILMENT_KINDS`):

        result   prompts/entailment.md, {verdict, evidence}: a reported result, read for its own system.
                 S0's seeds (`leak_verdict`) and a candidate's target facts (`build.leak_gate`).
        graded   prompts/entailment_graded.md, {stated, missing, verdict, missing_is_general_knowledge}:
                 what an F5/F7 task grades, read whatever system the text states it for; `role` says what
                 the claim is ("the reference answer", "a grading criterion"). `partial` is a usable vote
                 that never counts towards the majority, and an `entailed` vote that itself names a
                 missing part is recorded as `partial` (with `"sent": "entailed"`).

    A vote that refuses or comes back unusable is recorded and does not count; with no usable vote this
    raises `StageError`, because a leak gate that did not run must not read as a pass.
    """
    file, vote_model = ENTAILMENT_KINDS[kind]
    prompt = load_prompt(PROMPTS / file)
    user = fill(
        prompt["user"], TITLE=title.strip(), ABSTRACT=abstract.strip(), CLAIM=claim.strip(), ROLE=role
    )
    schema = strict_schema(vote_model)
    votes: list[dict] = []
    for spec in checker_specs(ctx, ctx.cfg.stages.select.entailment_votes):
        answer = ctx.call("checker", user, system=prompt["system"], spec=spec, schema=schema, tag=tag)
        try:
            if answer.refusal:
                raise ValueError(f"refused ({answer.refusal_category or 'no category'})")
            vote = vote_model.model_validate(answer.parsed or parse_json_object(answer.text))
        except (ValueError, ValidationError) as error:
            votes.append({"model": spec.model, "verdict": "unusable", "evidence": str(error)[:300]})
            continue
        votes.append(_consistent({"model": spec.model, **vote.model_dump()}))
    usable = [vote for vote in votes if vote["verdict"] in USABLE_VERDICTS]
    if not usable:
        raise StageError(f"entailment {tag}: no usable checker vote ({votes})")
    hits = sum(vote["verdict"] == "entailed" for vote in usable)
    return Entailment(entailed=hits * 2 > len(usable), votes=votes)


def _consistent(vote: dict[str, Any]) -> dict[str, Any]:
    """A graded vote that says `entailed` and still names a missing part is a `partial` vote: the verdict
    it sent is kept under "sent"."""
    missing = vote.get("missing")
    if vote["verdict"] == "entailed" and isinstance(missing, str) and not NOTHING_MISSING.fullmatch(missing):
        return vote | {"verdict": "partial", "sent": "entailed"}
    return vote


def claim_of(rows: dict[int, Triplet], seed: Seed) -> str:
    """The withheld result, stated concretely — what the entailment gate is given (PLAN §8).

    Forward: the perturbation on its start state, and the outcome it produced. Backward: the revealed
    outcome paired with the perturbation that produced it. F5: the mechanism. F7: the decisive arm.
    One line per target triplet.
    """
    lines = []
    for index in seed.target:
        row = rows[index]
        label = row.starting_cell_state
        species_known = not row.species or row.species.casefold() in label.casefold()
        setup = label if species_known else f"{label} ({row.species})"
        outcome = row.delta or row.ending_cell_state
        if seed.family == "F5":
            lines.append(f"In {setup}, {row.description_of_perturbation}: {row.mechanism}")
        elif seed.direction == "backward":
            lines.append(
                f"In {setup}, this result — {outcome} — was produced by {row.description_of_perturbation}."
            )
        elif seed.family == "F7":
            lines.append(
                f"In {setup}, the experiment that settles the explanation is "
                f"{row.description_of_perturbation}, which showed: {outcome}"
            )
        else:
            lines.append(f"In {setup}, {row.description_of_perturbation} produced: {outcome}")
    return "\n".join(lines)


# ------------------------------------------------------------------------- seeds of one paper (S0)


def _fields_of(family: str, direction: str | None) -> tuple[list[str], list[str]]:
    key = family if family in REVEAL_FIELDS else str(direction)
    return REVEAL_FIELDS[key], WITHHOLD_FIELDS[key]


def seed_tier(spec: Spec, tiers: dict[int, TierVerdict]) -> Tier:
    """The seed's tier: the weakest tier among its target triplets (A is strongest, C weakest)."""
    found = [tiers[index].tier for index in spec.target if tiers[index].tier]
    return max(found, key=lambda tier: _TIER_RANK[tier])  # type: ignore[arg-type,return-value]


def seed_id(paper_id: str, family: str, direction: str | None, number: int) -> str:
    """`<paper_id>-<family>-<fwd|bwd>-s<NN>`; F5 and F7 drop the direction (records.Seed)."""
    parts = [paper_id, family.lower()]
    if direction is not None:
        parts.append("fwd" if direction == "forward" else "bwd")
    return "-".join([*parts, f"s{number:02d}"])


def build_seeds(
    extraction: PaperExtraction, paper: PaperText, cfg: Select, excluded: Collection[int] = ()
) -> list[Seed]:
    """Every seed one paper offers, with the token screens applied (PLAN §1, §7, §8).

    A seed a screen rejects is returned dropped, with reason "token_leak", "sibling_echo" or
    "null_not_licensable"; the rest stay `candidate` for the fact drops and the leak vote. No seed
    targets a triplet in `excluded`. Deterministic: families in order and, within one (family,
    direction), best ranked first (`_spec_order`), numbered in that order; `cap_seeds` keeps the first
    SEEDS_PER_SPEC that survive.
    """
    rows = {row.index: row for row in extraction.triplets}
    tiers = {row.index: tier_of(row) for row in extraction.triplets}
    title_abstract = f"{paper.title}\n{paper.abstract}"
    seeds: list[Seed] = []
    for family in FAMILIES:
        specs = family_specs(extraction.triplets, tiers, family, excluded)
        for direction in ("forward", "backward", None):
            of_direction = [spec for spec in specs if spec.direction == direction]
            of_direction.sort(key=lambda spec: _spec_order(spec, tiers))
            for number, spec in enumerate(of_direction, start=1):
                seeds.append(_seed(spec, extraction.paper_id, rows, tiers, number, title_abstract, cfg))
    return seeds


def _spec_order(spec: Spec, tiers: dict[int, TierVerdict]) -> tuple:
    """Strongest tier first, then arms the paper validated, then the family's own rank, then row order."""
    needs_replication = any("needs_replication" in tiers[index].flags for index in spec.target)
    return _TIER_RANK[seed_tier(spec, tiers)], needs_replication, spec.rank, spec.target


def _seed(
    spec: Spec,
    paper_id: str,
    rows: dict[int, Triplet],
    tiers: dict[int, TierVerdict],
    number: int,
    title_abstract: str,
    cfg: Select,
) -> Seed:
    reveal, withhold = _fields_of(spec.family, spec.direction)
    target = rows[spec.target[0]]
    siblings = [rows[index] for index in dict.fromkeys((*spec.context, *spec.distractors))]
    revealed = " ".join(
        [
            *(_field_text(rows[index], reveal) for index in spec.target),
            *(_field_text(sibling, reveal) for sibling in siblings),
        ]
    )
    withheld = " ".join(_field_text(rows[index], withhold) for index in spec.target)

    flags = list(spec.flags)
    for index in spec.target:
        flags += [flag for flag in tiers[index].flags if flag not in flags]
    # PLAN §8: a sibling's `mechanism` is banned from P when the target is a control or blockade arm,
    # because 119 triplets put a control's outcome in that field verbatim.
    bans_mechanism = spec.family in ("F2", "F7") or bool(
        _CONTROL_ARM.search(target.description_of_perturbation)
    )
    if bans_mechanism:
        flags.append("no_sibling_mechanism")

    leak = token_leak(withheld, revealed, title_abstract)
    echo = sibling_echo(target, siblings, include_mechanism=not bans_mechanism)
    status: Literal["candidate", "kept", "dropped"] = "candidate"
    reason: str | None = None
    if spec.reject:
        status, reason = "dropped", spec.reject
    elif leak > cfg.token_prefilter:
        status, reason = "dropped", "token_leak"
    elif echo >= cfg.sibling_echo:
        status, reason = "dropped", "sibling_echo"
    return Seed(
        seed_id=seed_id(paper_id, spec.family, spec.direction, number),
        paper_id=paper_id,
        family=spec.family,  # type: ignore[arg-type]
        direction=spec.direction,  # type: ignore[arg-type]
        target=list(spec.target),
        context=list(spec.context),
        distractors=list(spec.distractors),
        reveal=reveal,
        withhold=withhold,
        tier=seed_tier(spec, tiers),
        flags=flags,
        token_leak=round(leak, 4),
        status=status,
        reason=reason,
    )


def select_seeds(
    ctx: Context,
    paper_ids: Sequence[str],
    sheets: dict[str, FactSheet],
    exclude_targets: Collection[tuple[str, int]] = (),
) -> list[Seed]:
    """Every seed of every paper, screened, checked against its fact sheet, leak-voted and capped
    (docs/pipeline.md §1, §2).

    Reads `papers/<paper_id>/` (S1 wrote the material and `sheets`, its facts.json) and returns all
    seeds, each `candidate` or `dropped` with its reason. No seed targets an `exclude_targets`
    (paper_id, triplet). The fact drops come first. The leak vote then runs in waves, in rank order within
    each (family, direction), on only as many seeds as the cap could still keep, so a seed the cap would
    drop is never voted; it ends `over_cap` with no entailment. Each distinct claim is voted once, and its
    verdict is saved to `papers/<paper_id>/leak_votes.json`, which a resume reads back.
    """
    seeds: list[Seed] = []
    for paper_id in paper_ids:
        extraction, paper = read_paper(ctx.run_dir, paper_id)
        rows = {row.index: row for row in extraction.triplets}
        tiers = Counter(tier_of(row).tier or "excluded" for row in extraction.triplets)
        excluded = {index for paper, index in exclude_targets if paper == paper_id}
        found = build_seeds(extraction, paper, ctx.cfg.stages.select, excluded)
        sheet = sheets[paper_id]
        for seed in found:
            if seed.status != "dropped" and (reason := fact_drop(seed, sheet, rows)):
                seed.status, seed.reason = "dropped", reason

        path = leak_votes_path(ctx.run_dir, paper_id)
        verdicts: dict[str, Entailment | None] = dict(read_leak_votes(path))
        known = len(verdicts)
        claims = {seed.seed_id: leak_claims(seed, rows, sheet) for seed in found if seed.status != "dropped"}
        groups: dict[tuple[str, str | None], list[Seed]] = {}
        for seed in found:
            if seed.status != "dropped":
                groups.setdefault((seed.family, seed.direction), []).append(seed)
        passed: Counter[tuple[str, str | None]] = Counter()
        while wave := _next_wave(groups, passed):
            asked = [claim for seed in wave for _, claim in claims[seed.seed_id]]
            vote_claims(ctx, asked, paper, verdicts, path=path, tag=f"select/{paper_id}")
            joints = {seed.seed_id: joint_claim(claims[seed.seed_id], verdicts) for seed in wave}
            vote_claims(
                ctx, [c for c in joints.values() if c], paper, verdicts, path=path, tag=f"select/{paper_id}"
            )
            for seed in wave:
                seed.entailment = leak_verdict(seed, claims[seed.seed_id], verdicts, joints[seed.seed_id])
                if seed.entailment is None:
                    seed.status, seed.reason = "dropped", "leak_unvoted"
                elif seed.entailment.entailed:
                    seed.status, seed.reason = "dropped", "abstract_entails"
                else:
                    passed[seed.family, seed.direction] += 1
        cap_seeds(found)
        seeds += found
        log.info(
            "select %s: %d triplets, tiers %s, %d seeds, %d leak claims voted, %d read back (%s)",
            paper_id,
            len(extraction.triplets),
            dict(sorted(tiers.items())),
            len(found),
            len(verdicts) - known,
            known,
            _reasons(found),
        )
    return seeds


def _next_wave(groups: dict[tuple[str, str | None], list[Seed]], passed: Counter) -> list[Seed]:
    """From each (family, direction) group, the next seeds in rank order, as many as the cap still has
    room for; they are taken out of the group."""
    wave: list[Seed] = []
    for key, group in groups.items():
        room = max(SEEDS_PER_SPEC - passed[key], 0)
        wave += group[:room]
        del group[:room]
    return wave


def cap_seeds(seeds: Sequence[Seed]) -> None:
    """Keep the first SEEDS_PER_SPEC live seeds per paper, family and direction, in build order (best
    ranked first); drop the rest as "over_cap". Runs after the leak vote, so the cap counts live seeds."""
    live: Counter[tuple[str, str, str | None]] = Counter()
    for seed in seeds:
        if seed.status == "dropped":
            continue
        key = (seed.paper_id, seed.family, seed.direction)
        live[key] += 1
        if live[key] > SEEDS_PER_SPEC:
            seed.status, seed.reason = "dropped", "over_cap"


# Families whose withheld answer is a panel of results: one public result does not give the panel away.
PANEL_FAMILIES = ("F1", "F3")


def leak_claims(seed: Seed, rows: dict[int, Triplet], sheet: FactSheet) -> list[tuple[str, str]]:
    """The withheld result as the candidate leak gate will state it: one (fact_id, claim) per target fact.

    `build.leak_claim` joins the recipe's target facts' statements, and for backward appends the
    perturbation that produced the result. S0 has no recipe yet, so it takes the facts S1 tied to the
    target triplets: their result and control facts, or for F5 the mechanism facts that cite a target.
    S1's triplet-to-fact map is noisy, so a fact is kept only if it names the target's perturbation or a
    readout of its delta — by name (IL-6, PD173074), or by its content words when the perturbation has no
    name-like word (irreversible electroporation). With no such fact, the claim falls back to `claim_of`'s
    one line per target.
    """
    checks = {check.index: check for check in sheet.triplets}
    known = {fact.fact_id: fact for fact in sheet.facts}
    if seed.family == "F5":
        ids = [f.fact_id for f in sheet.facts if f.kind == "mechanism" and set(f.triplets) & set(seed.target)]
    else:
        linked = [fact_id for index in seed.target for fact_id in checks[index].fact_ids]
        ids = [
            fact_id for fact_id in linked if fact_id in known and known[fact_id].kind in ("result", "control")
        ]
    anchor: set[str] = set()
    for index in seed.target:
        row = rows[index]
        setup = _field_text(row, ["starting_cell_state", "species", "context"])
        named = _perturbation_names(row) - {canonical(key) for key in name_keys(setup)}
        anchor |= named or (tokens(row.description_of_perturbation) - tokens(setup))
        anchor |= readouts(row.delta)

    def names(text: str) -> set[str]:
        return {canonical(key) for key in name_keys(text)} | readouts(text) | tokens(text)

    facts = [known[fact_id] for fact_id in dict.fromkeys(ids)]
    facts = [fact for fact in facts if names(fact.statement) & anchor]
    if not facts:
        return [("", claim_of(rows, seed))]
    produced_by = ""
    if seed.direction == "backward":
        perturbations = "; ".join(rows[index].description_of_perturbation for index in seed.target)
        produced_by = f"{PRODUCED_BY}{perturbations}."
    return [(fact.fact_id, f"{fact.statement}{produced_by}") for fact in facts]


PRODUCED_BY = "\nThis result was produced by: "  # what a backward claim appends, as build.leak_claim does


def vote_claims(
    ctx: Context,
    claims: Sequence[str],
    paper: PaperText,
    verdicts: dict[str, Entailment | None],
    *,
    path: Path,
    tag: str,
    kind: str = "result",
    role: str = "",
    binding: dict[str, Any] | None = None,
) -> None:
    """`entailment` of each claim not yet in `verdicts`, against the title and abstract, `ctx.cfg.concurrency`
    claims at a time; every verdict goes into `verdicts`, and the voted ones are saved to `path`.

    A claim with no usable vote (`StageError`: every checker refused) gets None, and is not saved, so a
    resume asks again. The file is written once, after the batch. Any other error (an API error, the
    budget) stops the stage once the verdicts already collected are saved; the claims still queued are
    voted, and billed, but their verdicts are dropped, so a resume votes those again. `kind` and `role` go to
    `entailment` (only when they are not its defaults); `binding` is saved with the verdicts
    (`write_leak_votes`).
    """
    missing = [claim for claim in dict.fromkeys(claims) if claim not in verdicts]
    if not missing:
        return
    how = {} if (kind, role) == ("result", "") else {"kind": kind, "role": role}
    try:
        with ThreadPoolExecutor(max_workers=ctx.cfg.concurrency) as pool:
            futures = {
                pool.submit(entailment, ctx, claim, paper.title, paper.abstract, tag=tag, **how): claim
                for claim in missing
            }
            for future in as_completed(futures):
                try:
                    verdicts[futures[future]] = future.result()
                except StageError as error:
                    log.warning("%s: leak claim not voted: %s", tag, error)
                    verdicts[futures[future]] = None
    finally:
        write_leak_votes(path, verdicts, binding)


JOINT = "joint"  # the fact_id a vote on the joint claim carries


def joint_claim(claims: Sequence[tuple[str, str]], verdicts: dict[str, Entailment | None]) -> str | None:
    """The statements of the seed's facts that no vote found public, joined as `build.leak_claim` joins the
    recipe's target facts (an abstract can state two facts together that it states neither of alone).
    None when fewer than two such facts are left: there is nothing new to vote on."""
    left = [
        claim for _, claim in claims if (verdict := verdicts.get(claim)) is not None and not verdict.entailed
    ]
    if len(left) < 2:
        return None
    statements = [claim.partition(PRODUCED_BY)[0] for claim in left]
    _, marker, perturbations = left[0].partition(PRODUCED_BY)
    return " ".join(statements) + marker + perturbations


def leak_verdict(
    seed: Seed,
    claims: Sequence[tuple[str, str]],
    verdicts: dict[str, Entailment | None],
    joint: str | None = None,
) -> Entailment | None:
    """The seed's leak verdict from its claims' `verdicts`: entailed when any claim is (the abstract states
    part of the withheld answer), or for a panel family when most of its claims are, or when the `joint`
    claim of the facts left is. A panel seed may keep a public fact: the architect is told which facts
    are public (`public_facts`) and never makes one a target fact. None when a claim has no verdict: a
    leak check that did not run must never read as a pass. Every vote is kept, with the fact id it was
    about (`JOINT` for the joint claim)."""
    votes: list[dict] = []
    hits = 0
    for fact_id, claim in claims:
        verdict = verdicts.get(claim)
        if verdict is None:
            return None
        hits += verdict.entailed
        votes += [vote | {"fact_id": fact_id} for vote in verdict.votes]
    entailed = hits * 2 > len(claims) if seed.family in PANEL_FAMILIES else hits > 0
    if joint is not None:
        if (together := verdicts.get(joint)) is None:
            return None
        entailed = entailed or together.entailed
        votes += [vote | {"fact_id": JOINT} for vote in together.votes]
    return Entailment(entailed=entailed, votes=votes)


def public_facts(seed: Seed) -> set[str]:
    """The fact ids S0's leak vote found the title or abstract to state (a majority of their usable votes):
    public already, so never a target fact (stages/architect.py)."""
    if seed.entailment is None:
        return set()
    tally: dict[str, list[bool]] = {}
    for vote in seed.entailment.votes:
        fact_id = vote.get("fact_id")
        if fact_id and fact_id != JOINT and vote.get("verdict") in USABLE_VERDICTS:
            tally.setdefault(fact_id, []).append(vote["verdict"] == "entailed")
    return {fact_id for fact_id, hits in tally.items() if sum(hits) * 2 > len(hits)}


def leak_votes_path(run_dir: Path, paper_id: str) -> Path:
    return paper_dir(run_dir, paper_id) / "leak_votes.json"


VERDICTS = "verdicts"  # the key a bound file keeps its verdicts under


def vote_binding(ctx: Context, kind: str) -> dict[str, Any]:
    """What a verdict saved for a candidate depends on besides its claim text: the prompt file that asked
    for it and the number of votes. A file saved under another binding is not read back."""
    file, _ = ENTAILMENT_KINDS[kind]
    return {
        "prompt_sha256": hashlib.sha256((PROMPTS / file).read_bytes()).hexdigest(),
        "entailment_votes": ctx.cfg.stages.select.entailment_votes,
    }


def read_leak_votes(path: Path, binding: dict[str, Any] | None = None) -> dict[str, Entailment]:
    """The saved leak verdicts by claim text, or none if the file is missing.

    S0's file (papers/<paper_id>/leak_votes.json) is the bare {claim: verdict} map. A candidate's files
    (`build.leak_votes_path`) are `binding` plus {"verdicts": {claim: verdict}}: with `binding` given, a
    file saved under a different one (an edited prompt, another vote count) holds nothing to read."""
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if binding is not None:
        if not isinstance(saved, dict) or {key: saved.get(key) for key in binding} != binding:
            log.warning("%s was saved with another prompt or vote count: its verdicts are not reused", path)
            return {}
        saved = saved.get(VERDICTS, {})
    return {claim: Entailment.model_validate(verdict) for claim, verdict in saved.items()}


def write_leak_votes(
    path: Path, verdicts: dict[str, Entailment | None], binding: dict[str, Any] | None = None
) -> None:
    voted = {
        claim: verdict.model_dump(mode="json") for claim, verdict in verdicts.items() if verdict is not None
    }
    _write_json(path, voted if binding is None else {**binding, VERDICTS: voted})


def fact_drop(seed: Seed, sheet: FactSheet, rows: dict[int, Triplet]) -> str | None:
    """Why the fact sheet kills a seed, or None (PLAN §8, docs/pipeline.md §2).

    "target_unverified": a target triplet S1 did not verify as reported. "not_replicated": a target
    that is a `single_experiment` (the carve-out that flags `needs_replication`) which S1 did not find
    replicated, unless the seed is the null half of a pair (`paired_null`), which the carve-out allows.
    Only the carved-out targets need replication; a validated target of the same seed does not."""
    checks = {check.index: check for check in sheet.triplets}
    if not all(index in checks and checks[index].verified for index in seed.target):
        return "target_unverified"
    if "needs_replication" not in seed.flags or "paired_null" in seed.flags:
        return None
    carved_out = [index for index in seed.target if rows[index].experiment_confidence == "single_experiment"]
    if not all(checks[index].replicated for index in carved_out):
        return "not_replicated"
    return None


# ------------------------------------------------------- choosing seeds and tasks (docs/pipeline.md §5)


@dataclass(frozen=True)
class _Item:
    """One thing a chooser picks: a seed, or an accepted candidate's outcome."""

    key: str  # seed_id or task_id
    paper_id: str
    family: str
    direction: str | None
    order: tuple  # the deterministic tie-break


def _pick(
    items: Sequence[_Item],
    *,
    total: int,
    per_paper: int,
    per_family: int | None = None,
    min_backward: int = 0,
    min_forward: int = 0,
    families: Sequence[str] = (),
) -> list[str]:
    """Greedy, deterministic choice under the caps: cover the families, then meet the direction minima.

    Each round takes the best remaining item: one whose family is not covered yet, then one whose
    direction is furthest below its minimum, then the least-used family and paper, then `order`.
    """
    chosen: list[_Item] = []
    remaining = sorted(items, key=lambda item: item.order)
    while len(chosen) < total:
        papers = Counter(item.paper_id for item in chosen)
        per_family_count = Counter(item.family for item in chosen)
        covered = set(per_family_count)
        deficit = {
            "backward": min_backward - sum(item.direction == "backward" for item in chosen),
            "forward": min_forward - sum(item.direction == "forward" for item in chosen),
        }
        allowed = [
            item
            for item in remaining
            if papers[item.paper_id] < per_paper
            and (per_family is None or per_family_count[item.family] < per_family)
            and (not families or item.family in families)
        ]
        if not allowed:
            break
        best = min(
            allowed,
            key=lambda item: (
                item.family in covered,
                -max(deficit.get(item.direction or "", 0), 0),
                per_family_count[item.family],
                papers[item.paper_id],
                item.order,
            ),
        )
        chosen.append(best)
        remaining.remove(best)
    return [item.key for item in chosen]


def choose_candidates(seeds: Sequence[Seed], pilot: Pilot) -> list[Seed]:
    """The seeds that enter the candidate loop (docs/pipeline.md §5).

    Only `pilot.families`, never a seed a screen, the fact sheet, the leak vote or the cap dropped (no
    seed targets one of `pilot.exclude_targets`: `select_seeds` never builds one), at most
    `pilot.candidates_per_paper` per paper, balanced towards `pilot.min_backward` backward seeds and
    towards covering every pilot family. Deterministic in seed order.
    """
    eligible = [seed for seed in seeds if seed.status != "dropped" and seed.family in pilot.families]
    by_id = {seed.seed_id: seed for seed in eligible}
    items = [
        _Item(seed.seed_id, seed.paper_id, seed.family, seed.direction, (seed.seed_id,)) for seed in eligible
    ]
    # No per-family cap here: `max_per_family` caps the final dataset (§5), and the loop wants spare
    # candidates of every family, since gates drop some.
    picked = _pick(
        items,
        total=pilot.candidates_per_paper * len({seed.paper_id for seed in eligible}),
        per_paper=pilot.candidates_per_paper,
        min_backward=pilot.min_backward,
        min_forward=pilot.min_forward,
        families=pilot.families,
    )
    return [by_id[key] for key in picked]


def choose_final(outcomes: Sequence[dict], pilot: Pilot) -> list[str]:
    """The task_ids that go into `dataset/` (docs/pipeline.md §5).

    `outcomes` is one dict per finished candidate, as `candidates/<task_id>/status.json` and the seed
    give it: `{"task_id", "paper_id", "family", "direction", "status", "revisions"}`. Only `accepted`
    candidates are eligible. At most `pilot.max_tasks`, `max_tasks_per_paper` per paper and
    `max_per_family` per family, covering as many of `pilot.families` as possible and reaching
    `min_backward` / `min_forward` where the accepted pool allows; ties break on fewer revisions, then
    task_id. It never fabricates a quota it cannot meet — `shortfalls` says which one fell short.

    The greedy `_pick` covers families before directions and never backtracks, so it can miss a
    direction minimum a different choice meets; one-for-one swaps then repair that (`_improve`).
    """
    items = [
        _Item(
            row["task_id"],
            row["paper_id"],
            row["family"],
            row.get("direction"),
            (int(row.get("revisions", 0)), row["task_id"]),
        )
        for row in outcomes
        if row.get("status") == "accepted" and row["family"] in pilot.families
    ]
    picked = _pick(
        items,
        total=pilot.max_tasks,
        per_paper=pilot.max_tasks_per_paper,
        per_family=pilot.max_per_family,
        min_backward=pilot.min_backward,
        min_forward=pilot.min_forward,
        families=pilot.families,
    )
    by_key = {item.key: item for item in items}
    return [item.key for item in _improve([by_key[key] for key in picked], items, pilot)]


def _improve(chosen: list[_Item], pool: Sequence[_Item], pilot: Pilot) -> list[_Item]:
    """Add one unchosen item, swap one chosen item for one unchosen item, or swap and then add, while that
    makes the selection strictly better, taking the best such move each round.

    Better, in order: more tasks, more families covered, a smaller direction shortfall, then fewer
    revisions and task_id (the items' `order`). Every cap stays a hard limit; swap-and-add is the move
    that fills a paper or family slot a swap frees. The pool is a pilot's accepted candidates (tens), so
    trying every move each round is cheap; the score falls strictly, so it ends.
    """

    def fits(selection: Sequence[_Item]) -> bool:
        papers = Counter(item.paper_id for item in selection)
        families = Counter(item.family for item in selection)
        return (
            len(selection) <= pilot.max_tasks
            and max(papers.values(), default=0) <= pilot.max_tasks_per_paper
            and max(families.values(), default=0) <= pilot.max_per_family
        )

    def score(selection: Sequence[_Item]) -> tuple:
        backward = sum(item.direction == "backward" for item in selection)
        forward = sum(item.direction == "forward" for item in selection)
        shortfall = max(pilot.min_backward - backward, 0) + max(pilot.min_forward - forward, 0)
        families = len({item.family for item in selection})
        return -len(selection), -families, shortfall, sorted(item.order for item in selection)

    best = list(chosen)
    while True:
        outside = [item for item in pool if item not in best]
        moves = [[*best, new] for new in outside]
        for old in best:
            for new in outside:
                swapped = [new if item is old else item for item in best]
                moves.append(swapped)
                moves += [[*swapped, extra] for extra in outside if extra is not new]
        better = [move for move in moves if fits(move) and score(move) < score(best)]
        if not better:
            return best
        best = min(better, key=score)


def shortfalls(chosen: Sequence[str], outcomes: Sequence[dict], pilot: Pilot) -> list[str]:
    """One line per quota the accepted pool could not meet, for the run summary and `review/index.md`."""
    rows = [row for row in outcomes if row["task_id"] in set(chosen)]
    notes = []
    if len(rows) < pilot.max_tasks:
        notes.append(f"{len(rows)} of {pilot.max_tasks} tasks: not enough accepted candidates")
    backward = sum(row.get("direction") == "backward" for row in rows)
    forward = sum(row.get("direction") == "forward" for row in rows)
    if backward < pilot.min_backward:
        notes.append(f"{backward} of {pilot.min_backward} backward tasks")
    if forward < pilot.min_forward:
        notes.append(f"{forward} of {pilot.min_forward} forward tasks")
    if missing := [family for family in pilot.families if family not in {row["family"] for row in rows}]:
        notes.append(f"no task for {', '.join(missing)}")
    return notes


# ------------------------------------------------------------------- the run folder and the stage


PAPER_FILES = ("paper.txt", "paper.json", "extraction.json")  # what `write_paper_material` writes


def paper_dir(run_dir: Path, paper_id: str) -> Path:
    return run_dir / "papers" / paper_id


def write_papers(ctx: Context, paper_ids: Sequence[str]) -> None:
    """Write the material of every paper whose `papers/<paper_id>/` lacks any of PAPER_FILES (S1 calls
    this first, so the corpus is read only for a paper not yet in the run folder)."""
    missing = [
        paper_id
        for paper_id in paper_ids
        if not all((paper_dir(ctx.run_dir, paper_id) / name).exists() for name in PAPER_FILES)
    ]
    for extraction, paper in load_papers(ctx.cfg, missing) if missing else []:
        write_paper_material(ctx.run_dir, extraction, paper)


def load_papers(cfg: Config, paper_ids: Sequence[str]) -> list[tuple[PaperExtraction, PaperText]]:
    """Each paper's extraction from the corpus and its parsed JATS, in `paper_ids` order."""
    index = MecaIndex(cfg.data.meca_root)
    corpus = load_corpus(cfg.data.extraction_dirs, cfg.data.corpus_priority, index)
    papers = []
    for paper_id in paper_ids:
        if paper_id not in corpus:
            raise ValueError(f"paper {paper_id} is not in the corpus")
        extraction = corpus[paper_id]
        papers.append((extraction, parse_jats(index.open_jats(extraction.uuid).xml)))
    return papers


def write_paper_material(run_dir: Path, extraction: PaperExtraction, paper: PaperText) -> Path:
    """`papers/<paper_id>/{paper.txt, paper.json, extraction.json}` (docs/pipeline.md §1), each written
    atomically."""
    folder = paper_dir(run_dir, extraction.paper_id)
    write_atomic(folder / "paper.txt", paper.text)
    _write_json(folder / "paper.json", paper.model_dump(mode="json"))
    _write_json(folder / "extraction.json", extraction.model_dump(mode="json"))
    return folder


def read_paper(run_dir: Path, paper_id: str) -> tuple[PaperExtraction, PaperText]:
    """The material `write_paper_material` wrote, as the records the stages pass around."""
    folder = paper_dir(run_dir, paper_id)
    extraction = PaperExtraction.model_validate_json((folder / "extraction.json").read_text("utf-8"))
    paper = PaperText.model_validate_json((folder / "paper.json").read_text("utf-8"))
    return extraction, paper


def seeds_path(run_dir: Path) -> Path:
    return run_dir / "seeds.jsonl"


def write_seeds(run_dir: Path, seeds: Iterable[Seed]) -> Path:
    """Rewrite `seeds.jsonl` atomically: every seed of the run, in build order, with its status and reason."""
    path = seeds_path(run_dir)
    write_atomic(path, "\n".join(seed.model_dump_json() for seed in seeds) + "\n")
    return path


def read_seeds(run_dir: Path) -> list[Seed]:
    text = seeds_path(run_dir).read_text(encoding="utf-8")
    return [Seed.model_validate_json(line) for line in text.splitlines() if line.strip()]


def select_stage(ctx: Context, sheets: dict[str, FactSheet]) -> list[Seed]:
    """Run S0 over `pilot.papers` and write `seeds.jsonl` (docs/pipeline.md §1); `sheets` are S1's fact
    sheets, by paper id.

    Every seed is written: the chosen ones `kept`, the rest `dropped` with their reason — a screen's, the
    fact sheet's, the leak gate's, or "not_chosen" for a seed the pilot's quotas left out. The fact drops
    come before the choice, so a seed S1 cannot support never takes a candidate slot.
    """
    pilot = _pilot(ctx.cfg)
    seeds = select_seeds(ctx, pilot.papers, sheets, pilot.exclude_targets)
    chosen = {seed.seed_id for seed in choose_candidates(seeds, pilot)}
    for seed in seeds:
        if seed.status == "dropped":
            continue
        if seed.seed_id in chosen:
            seed.status = "kept"
        else:
            seed.status, seed.reason = "dropped", "not_chosen"
    write_seeds(ctx.run_dir, seeds)
    log.info(
        "select: %d seeds over %d papers, %d kept (%s)",
        len(seeds),
        len(pilot.papers),
        len(chosen),
        _reasons(seeds),
    )
    return seeds


def _reasons(seeds: Sequence[Seed]) -> str:
    counts = Counter(seed.reason or seed.status for seed in seeds)
    return ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))


def _pilot(cfg: Config) -> Pilot:
    if cfg.pilot is None:
        raise ValueError("the select stage needs the `pilot` block: run with `+experiment=pilot`")
    return cfg.pilot


def _write_json(path: Path, value: object) -> None:
    write_atomic(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


__all__ = [
    "Spec",
    "TierVerdict",
    "build_seeds",
    "cap_seeds",
    "choose_candidates",
    "choose_final",
    "claim_of",
    "entailment",
    "fact_drop",
    "family_specs",
    "leak_claims",
    "leak_verdict",
    "public_facts",
    "read_paper",
    "read_seeds",
    "select_seeds",
    "select_stage",
    "shortfalls",
    "tier_of",
    "vote_binding",
    "vote_claims",
    "write_papers",
    "write_seeds",
]
