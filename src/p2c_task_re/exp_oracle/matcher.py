"""The matcher: a proposed experiment -> the closest experiments that were really done, graded and ranked.

    matcher = Matcher(view, profile.index, profile.oracle)     # one per trial, over the trial's View
    proposal = Proposal.from_arguments({"agents": ["JQ1"], "cell": "AsPC-1", "readouts": ["BRD2"]})
    resolved = matcher.resolve(proposal)       # names -> keys, the cell, the readouts; `asked`, `unresolved`
    result = matcher.match(resolved)           # .matches (best first, one per paper), .pool, .relaxed
    matcher.ranked(resolved)                   # the whole graded pool, best first (no one-per-paper rule)

A class rather than the free functions `resolve(view, ...)` / `match(view, ...)`: it holds what one trial
has read (outcome texts, a line's profile), and the index's setup-only lists are kept per process.

It is categorical and lexicographic (docs/experiment_oracle_plan.md, section 4.1): no weighted sum and no
number is shown. Every record, experiment and outcome it uses comes through the View, so it sees visible
rows only. Outcomes are read with `View.outcomes` and `View.search_outcomes` and nothing else. The store
itself is read for names and for setup-only lists of the whole index: the alias table (a name -> keys, a
gene's other symbols) and the experiments' cell types and cancer types, the vocabulary a cell is matched
against. What those give is always checked against visible rows before it is shown or counted.

THE STEPS.

1. The perturbation. Each name goes to a key by its slot: `knockdown` gene|lof|S, `overexpress`
   gene|gof|S, `mutate` gene|mut|S, `agents` the key a name of the atlas gives it, exactly or once
   punctuation is dropped, as written or in a normal form (`_normal_forms`: without a dose, "rh" or a
   position prefix, a species, a common short name or drug name as the atlas's own name, "PD-1 blockade"
   as "anti-PD-1"), or a short name the visible records define ("temozolomide (TMZ)": it must abbreviate
   the long name, and an HGNC name is never defined: "p38 (SB203580)" is a drug of a target). An HGNC
   name counts only when the HGNC names it matches are of one gene ("PD-1" is PDCD1's and SNCA's:
   neither). An agent string with action words in it ("shBRD4", "MGMT OE", "KRAS G12V") is read as a gene
   change when it is not a name of the atlas, and one that writes a combination ("LPS+IFNg",
   "PMA/ionomycin", "IL-4/13") as its parts, each read as the name alone is but never as a guess; a part
   that is no name ("13", "β", "F" of "IL-17A/F") takes the stem before it, a dose's "/" joins units, and
   a name read whole is never split. A longer name of the atlas that holds an agent's name as whole words
   ("UV radiation" for "UV") is a guess: matched on, never labelled close. What the records that mention
   a name carry is never a key: the name is `unresolved`, and a note names those keys, each by a name
   that reads as it exactly. A symbol whose key in its slot no visible record carries is kept as a symbol
   when a visible record acts on it another way; otherwise the name is `unresolved`.
2. The background. `disease_state|*` keys and the proposal's `background` are left out on both sides (a
   disease_state key that is all the proposal asks is matched on). The carrier keys
   (`OracleSettings.carrier_keys`: T-cell activation, IL2 in T-cell culture, vehicle) are left out on both
   sides too: extra on a record, they are listed in the match as `background`; named in the proposal
   beside another perturbation, they are taken as background. Named alone, they are what is asked. IL2
   is one in T-cell culture: a record of T cells or of a T-cell therapy (CAR-T, TILs), a proposal whose
   words name T cells (not T cells taken away: "CD8 depletion"), or beside anti-CD3/anti-CD28.
3. The cell: the first of (1) a cell-line name of the alias table with a visible holder (a name of one or
   two letters and digits, "M1", only when no longer name of a line is there; a stem-cell word, "hESC",
   never, unless written "HESC" or said endometrial), (2) a line name written as a whole word in a visible
   record's context or perturbation text (no marker, stage or culture word: "CD8+", "E18", "3D"; no
   agent's name, genotype or mutation), (3) a token-set match to the experiments' cell types (with a
   cancer-type fallback for synonyms such as "PDAC"; "iPSC-derived neuron" as such, else what was
   derived), (4) the majority species, lineage and cancer status of the visible records whose setup text
   holds every word kept (not a bare number, a tag, a genotype or a roman numeral). An agent joined to
   the cell by a qualifier ("IL-2-activated NK cells", "Dox-induced HEK293T") is no part of the cell, nor
   is the qualifier; an "h" or "m" before a stem-cell word says the species.
4. The pool: the visible records holding any key of the proposal, and those acting on one of its symbols
   another way (gene|lof|S, gene|gof|S, gene|mut|S, biologic|S, biologic|ANTI-S). With no perturbation
   (readout mode) the records whose outcome reports a named readout in any of its forms, narrowed by the
   cell.
5. Grades: perturbation (same, contains, partial, same_target with a direction), cell (same_line,
   named_in_text, same_cell_type, same_lineage, same_species, other), setting, readouts (reported or
   not_reported, read in `delta` only, by whole token: `readout_reported`).
6. The label (close, related, distant) and the rank, label first, so that order and labels never
   disagree; then one record per paper, k of them.

Readouts are matched by whole token, never inside a longer word: "ERK" is not found in "PERK", "IL-6" is
found in "IL6" and "IL-6" and not in "IL-6R". A Greek letter, its spelled-out name and the Latin letter
gene symbols use for it are one ("NFκB", "NF-κB", "NF-kB", "NFkB", "IL-1β", "IL-1beta"), and a Greek
letter after a symbol names a member of its family ("PKCδ" for "PKC"). A symbol is matched case-sensitively in
the one way that matters: a text word in lower case is no symbol, and a lower-case "p" before a capital
is a phosphorylation ("pERK" is phospho-ERK, "PERK" is EIF2AK3). A readout that names one gene also
matches that gene's other symbols (HGNC), except a symbol that also names another key.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from p2c_task_re.atlas.store import GREEK_LETTERS, AtlasStore, Experiment, Filters, Outcome, Record, Ref
from p2c_task_re.atlas.view import Candidate, View, words_pattern
from p2c_task_re.exp_oracle.config import OracleSettings

__all__ = [
    "AGENT_KINDS",
    "CELL_GRADES",
    "LABELS",
    "OUTCOME_READ_CAP",
    "PERTURBATION_GRADES",
    "CellTarget",
    "Match",
    "MatchResult",
    "Matcher",
    "Proposal",
    "Readout",
    "Resolved",
    "Wanted",
    "key_sign",
    "key_symbol",
    "parse_readout",
    "readout_reported",
    "text_chunks",
]

LABELS = ("close", "related", "distant")
PERTURBATION_GRADES = ("same", "contains", "partial", "same_target")
CELL_GRADES = ("same_line", "named_in_text", "same_cell_type", "same_lineage", "same_species", "other")
# The order perturbation grades rank in: same_target by its direction.
_PERTURBATION_RANK = {
    ("same", None): 0,
    ("contains", None): 1,
    ("partial", None): 2,
    ("same_target", "same"): 3,
    ("same_target", "unclear"): 4,
    ("same_target", "opposite"): 5,
}
_CELL_RANK = {grade: place for place, grade in enumerate(CELL_GRADES)}
_CELL_GOOD = _CELL_RANK["same_cell_type"]  # this grade or better makes a match close
_CONFIDENCE_RANK = {"validated": 0, "multiple_experiments": 1, "single_experiment": 2, "preliminary": 3}
AGENT_KINDS = (
    "compound",
    "biologic",
    "pathogen",
    "microbial_product",
    "environmental",
    "diet",
    "cell",
    "other",
)
BACKGROUND_KIND = "disease_state"
_GENE_SLOTS = {"knockdown": "lof", "overexpress": "gof", "mutate": "mut"}
_SLOT_WORDS = {"knockdown": "knockdown", "overexpress": "overexpression", "mutate": "mutant"}
_STRONG = ("exact", "squashed")
OUTCOME_READ_CAP = 2000  # pool records whose outcome is read for the readout counts and the rank
_READOUT_FETCH = 300  # hits asked of each outcome search in readout mode
_LINE_SEARCH = 200  # setup hits read to find a line named in text
_PROFILE_SAMPLE = 50  # setup hits read for a cell's majority profile (step 4)
_CANCER_SHARE = 0.1  # a cell type stands for a cancer type when it holds this share of its experiments
_LINE_TYPE_SHARE = 0.25  # ... and for a cell line likewise
_MAX_TEXTS = 60_000  # outcome text forms kept per index

_WORD = re.compile(r"[^\W_]+")
_LATIN_OF = {letter: latin for _, letter, latin in GREEK_LETTERS}
_GREEK_NAME_LATIN = {name: latin for name, _, latin in GREEK_LETTERS}
_GREEK_NAMES = "|".join(sorted(_GREEK_NAME_LATIN, key=len, reverse=True))
_GREEK_LATIN = frozenset(_LATIN_OF.values())
_TO_LATIN = str.maketrans(_LATIN_OF)
_SPELLED_ANYWHERE = re.compile(_GREEK_NAMES)
_NOT_ALNUM = re.compile(r"[\W_]+")
# A stem of one digit ("1beta" of "IL-1beta") or of two or more characters ("TNFalpha"), then a spelled-out
# Greek letter and digits. The digit is tried first, so that "1beta" is not read as "1b" + "eta".
_SPELLED_AT_END = re.compile(rf"(\d|.{{2,}}?)({_GREEK_NAMES})(\d*)", re.IGNORECASE)
_SPELLED_AT_START = re.compile(rf"((?i:{_GREEK_NAMES}))([A-Z0-9].*)")
# What ends a chunk of text: a blank, and the signs that list or bracket names ("IL-6/IL-10", "(NF-κB)").
_CHUNK_BREAK = re.compile(r"[\s/,;:()\[\]{}<>\"'`|+=~]+")
_PHOSPHO_WORDS = ("p", "phospho")
_PHOSPHO_NEAR = ("phosphorylated", "phospho", "phosphorylation", "phosphorylations")
# fmt: off
_ACTION_LOF = (
    "knockout", "knock-out", "ko", "knockdown", "knock-down", "kd", "deletion", "deleted", "null", "loss",
    "silencing", "silenced", "depletion", "depleted", "deficient", "deficiency", "-/-", "lof", "inhibition",
)
_ACTION_GOF = ("overexpression", "over-expression", "overexpressed", "oe", "gof", "gain", "upregulation")
_ACTION_MUT = ("mutant", "mutation", "mutated", "mut")
# fmt: on
_FILLER_WORDS = ("of", "the", "gene", "in", "by", "with", "a", "an")
# What joins the agents of a combination written as one name: "LPS+IFNg", "PMA/ionomycin", "LPS and IFN-γ".
# A "+" after a digit at the end of a word is a charge or a marker ("Ca2+ ionophore", "CD8+ T cell
# transfer"), not a join.
_AGENT_JOIN = re.compile(r"\s*(?:(?<!\d)\+|\+(?!\s|$)|/|;|,\s|&)\s*|\s+(?:and|plus|with)\s+", re.IGNORECASE)
# Words that, added to a name, make it something else: "estrogen deprivation" is no estrogen, "serum
# starvation" no serum, "anti-IFNG" no IFNG. A longer name holding one is never a guess for the shorter.
# fmt: off
_TURNING_WORDS = frozenset({
    "deprivation", "deprived", "withdrawal", "withdrawn", "starvation", "starved", "depletion", "depleted",
    "deficiency", "deficient", "free", "inhibitor", "inhibitors", "inhibition", "antagonist", "antagonists",
    "blockade", "blocker", "blockers", "blocking", "knockout", "loss", "removal", "resistant", "resistance",
    "anti", "neutralizing", "neutralization",
})
# fmt: on
_GUESS_VIAS = ("prefix", "token")  # View.resolve's looser name matches, which may give a guess
_CANDIDATES_NAMED = 4  # keys a note names for a name that is not read as any
_LOF_PREFIX = re.compile(r"^(?:sh|si|sg)(?:rna)?[-_ ]?([A-Z0-9][A-Za-z0-9-]*)$")
_MUTATION_CODE = re.compile(r"^[A-Z]\d+(?:[A-Z]|\*|fs\w*|del)?$")
# A mutation written as a word of a cell's text: "G12D", "V600E", "R175H" (not a line name: "P815", "N2A").
_MUTATION_WORD = re.compile(r"^[A-Z]\d{2,4}(?:[A-Z]|\*|fs\w*|del)$")
_SYMBOL_LIKE = re.compile(r"^[A-Za-z][A-Za-z0-9-]{1,15}$")
# Words of a cell's text that say nothing about which cell it is.
# fmt: off
_CELL_GENERIC = frozenset({
    "cell", "line", "primary", "derived", "cultured", "culture", "human", "mouse", "murine", "rat", "the",
    "of", "in", "and", "from", "a", "an", "with", "like", "type", "vitro", "vivo", "model", "patient",
})
# fmt: on
_SPECIES_WORDS = {"human": "human", "mouse": "mouse", "murine": "mouse", "mice": "mouse"}
# A qualifier joined to a cell's name by a hyphen or a dash ("THP-1-derived", "THP-1–derived"), split off
# before the name is read. An agent qualifier and what it follows say what the cells were given, not
# which cell ("IL-2-activated NK cells", "H2O2-treated fibroblasts", "Dox-induced HEK293T"): both are
# dropped, so that "activated" or "induced" is never read as a cell type ("activated B cell").
_KEPT_QUALIFIERS = ("derived", "differentiated", "like")
_AGENT_QUALIFIERS = (
    "polarized", "polarised", "activated", "stimulated", "primed", "treated", "pulsed", "exposed", "induced",
    "challenged", "infected", "transfected", "transduced", "conditioned", "expanded", "educated", "matured",
)  # fmt: skip
_CELL_QUALIFIER = re.compile(
    rf"(?P<before>\S*?)[-–—](?P<qualifier>{'|'.join((*_KEPT_QUALIFIERS, *_AGENT_QUALIFIERS))})\b",
    re.IGNORECASE,
)
# Words of letters and digits that say a marker, a stage, a culture or a state, not which line: "CD8"
# (and "CD8+"), "E18", "P7", "E14.5", "3D", "Th17", "M1", "M2". A line name of three or more letters and
# digits wins over it ("E0771", "P815" are no embryonic or postnatal day).
_STATE_WORD = re.compile(r"^(?:CD\d+[a-z]*|E\d{1,2}(?:\.\d+)?|P\d{1,2}|\d+D|Th\d+|M[12])\+*$", re.IGNORECASE)
# A word for embryonic or pluripotent stem cells: no line name ("hESC" is also the alias of the
# endometrial stromal line HESC), unless the text says endometrial (`_endometrial`) or writes the line's
# own name in capitals ("HESC", "T HESCs"). An "h" or "m" before it says the species.
_STEM_CELL_WORD = re.compile(r"^(?:h|m)?(?:esc|ipsc|ips|psc|es)s?$", re.IGNORECASE)
_ENDOMETRIAL_LINE = re.compile(r"^HESCs?$")
_ENDOMETRIAL_TEXT = re.compile(r"endometri|\bT[-\s]?HESCs?\b", re.IGNORECASE)
_STEM_CELL_TYPES = {
    "esc": "embryonic stem cell", "es": "embryonic stem cell", "ipsc": "induced pluripotent stem cell",
    "ips": "induced pluripotent stem cell", "psc": "pluripotent stem cell",
}  # fmt: skip
# Words that say how a cell was changed or which copy it is, not which cell: genotypes and qualifiers,
# roman numerals, short letter-digit tags ("7b", "A1"). Step 4 leaves them out.
_GENOTYPE_WORD = re.compile(
    r"^(?:ko|wt|het|hom|null|cre|flox|fl|mut|sh\d*|si\d*|sg\d*|[ivx]+|[a-z]\d|\d[a-z]|[a-z])$", re.IGNORECASE
)
_SHORT_LINE = 2  # a line name of at most this many letters and digits gives way to a longer one


# ------------------------------------------------------------------------------------- keys


def key_symbol(key: str) -> str | None:
    """The gene or protein symbol a key acts on, when it has one: gene|lof|S, gene|gof|S, gene|mut|S,
    biologic|S and biologic|ANTI-S give S; a compound or a named biologic ("biologic|factor f9") none."""
    parts = key.split("|")
    if parts[0] == "gene" and len(parts) == 3:
        return parts[2]
    if parts[0] == "biologic" and len(parts) == 2:
        name = parts[1].removeprefix("ANTI-")
        if name and name == name.upper() and " " not in name and any(ch.isalpha() for ch in name):
            return name
    return None


def key_sign(key: str) -> int:
    """The way a key moves its symbol: -1 for a loss of function and an antibody (ANTI-), +1 for a gain of
    function and a protein added, 0 (unclear) for a mutation and everything else."""
    parts = key.split("|")
    if parts[0] == "gene" and len(parts) == 3:
        return {"lof": -1, "gof": 1}.get(parts[1], 0)
    if parts[0] == "biologic" and key_symbol(key) is not None:
        return -1 if parts[1].startswith("ANTI-") else 1
    return 0


def _guess_holds(written: str, name: str) -> bool:
    """Whether a longer name of the atlas may stand for what was written, as a guess: it holds it as whole
    words ("UV" in "UV radiation", "radiation" in "ionizing radiation", "anti-CD3" in "anti-CD3-epsilon",
    "IFN" in "IFN-gamma") and adds no word that makes it something else (`_TURNING_WORDS`: "estrogen
    deprivation"). A hyphen before a number joins one name: "ZX" is not a word of "ZX-17", nor "IL" of
    "IL-6". "PBS" is not a word of "pbs57", nor "the" of "therapeutic"."""
    wanted, name = written.strip().lower(), name.strip().lower()
    if not wanted:
        return False
    found = re.search(rf"(?<![^\W_]){re.escape(wanted)}(?![^\W_]|[^\w\s]\d)", name)
    if found is None:
        return False
    added = _WORD.findall(f"{name[: found.start()]} {name[found.end() :]}")
    return not _TURNING_WORDS.intersection(added)


_GREEK_CHARS = "".join(_LATIN_OF)
_GREEK_WORD = rf"(?:[{_GREEK_CHARS}]|(?i:{_GREEK_NAMES}))"
# A part of a combination that is no name of its own: digits ("2" of "TGF-β1/2", "13" of "IL-4/13"), a
# Greek letter with or without digits ("β" of "IFN-α/β", "β2" of "TGF-β1/β2"), digits and a Greek letter
# ("1β" of "IL-1α/1β"), or one Latin letter ("R" of "OGD/R"). It takes the stem of the part before it.
_FRAGMENT = re.compile(rf"^(?:\d+|{_GREEK_WORD}\d*|\d+{_GREEK_WORD}|[A-Za-z])$")
_STEM_OF = (
    (re.compile(r"^[A-Za-z]$"), re.compile(r"^(.*\d)[A-Za-z]$")),  # "F" of "IL-17A/F"
    (re.compile(r"^\d+$"), re.compile(r"^(.*\D)\d+$")),
    (re.compile(rf"^{_GREEK_WORD}\d*$"), re.compile(rf"^(.*?){_GREEK_WORD}\d*$")),
    (re.compile(rf"^\d+{_GREEK_WORD}$"), re.compile(rf"^(.*?\D)\d+{_GREEK_WORD}$")),
)
# T-cell activation written as one name: "CD3/CD28 beads", "Dynabeads CD3/CD28", "anti-CD3/CD28",
# "anti-mouse CD3/CD28".
_ANTI_OF = r"(?:anti[-\s]?(?:(?:human|mouse|murine|hu|ms)[-\s])?|α-?)"
_T_ACTIVATION = re.compile(
    rf"(?<![\w-]){_ANTI_OF}?CD3(?:e|ε|epsilon)?\s*(?:/|\+|,|&|\band\b|\bplus\b)\s*{_ANTI_OF}?(?:CD)?28\b",
    re.IGNORECASE,
)
_BEAD_WORDS = re.compile(
    r"\b(?:dynabeads|beads?|microbeads|coated|plate-bound|soluble|transact|immunocult|activator|"
    r"t-activator|human|mouse|antibod(?:y|ies)|mabs?|abs?|activation|stimulation)\b",
    re.IGNORECASE,
)
# Words that make a name an antibody against what they follow: "PD-1 blockade", "IL-6 neutralizing
# antibody", "CTLA-4 mAb".
_ANTIBODY_TAIL = re.compile(
    r"^(?:an?\s+)?(?P<target>.+?)[\s-]+(?:checkpoint\s+)?(?:blockade|blocking(?:\s+(?:antibody|antibodies|mab|ab))?|"
    r"(?:(?:neutralizing|neutralising|blocking|monoclonal|function-blocking)\s+)?(?:antibody|antibodies|mab|ab))$",
    re.IGNORECASE,
)
_ANTIBODY_WORDS = re.compile(
    r"\b(?:blockade|blocking|antibod(?:y|ies)|mab|checkpoint|neutrali[sz]ing)\b", re.I
)
_ALPHA_ANTI = re.compile(rf"^(?:α|alpha)-?(?P<target>[A-Z][A-Za-z0-9{_GREEK_CHARS}-]*)$")
# A dose, a concentration or a time written with a name: "LPS (100 ng/mL)", "JQ1 500 nM", "for 24 h".
_PER = r"(?:/(?:m?l|kg|day|d|h|min|well))*"  # "ng/ml", "mg/kg/day"
_UNIT = (
    rf"(?:[pnµμu]?M|mM|[pnµμumk]?g{_PER}|[mµμ]?l|U{_PER}|IU{_PER}|"
    r"%|Gy|MOI|h|hr|hrs|hours?|min|mins|minutes?|d|days?|wk|weeks?|x)"
)
_DOSE = rf"(?:\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*{_UNIT})"
# A dose in brackets: "(100 ng/mL)", "(500 nM, 24 h)"; a number in brackets is no dose ("BE(2)-C").
_DOSE_PAREN = re.compile(rf"\s*[(\[](?=[^()\[\]]*{_DOSE}(?![\w]))[^()\[\]]*[)\]]", re.IGNORECASE)
# A dose inside a combination's name, whose "/" joins units, not agents ("LPS 100 ng/ml + IFN-γ").
_DOSE_SPAN = re.compile(rf"(?<![\w.]){_DOSE}(?![\w])", re.IGNORECASE)
_DOSE_TAIL = re.compile(rf"(?:[\s,;]+(?:at|@|for|x|of)?\s*{_DOSE}(?![\w/]))+\s*$", re.IGNORECASE)
# How a dose was given, after it: "JQ1 50 mg/kg i.p.", "50 mg/kg/day orally".
_ROUTE_TAIL = re.compile(
    r"(?:[\s,;]+(?:i\.?p\.?|p\.?o\.?|i\.?v\.?|s\.?c\.?|i\.?t\.?|orally|daily|by gavage|"
    r"intraperitoneal(?:ly)?|intravenous(?:ly)?|subcutaneous(?:ly)?|intratumou?ral(?:ly)?|qd|bid))+\s*$",
    re.IGNORECASE,
)
# The species of a protein written with it: "IFN-γ, murine", "murine IFN-γ", "human TNF-α".
_SPECIES_TAIL = re.compile(r"\s*,?\s+\(?(?:human|mouse|murine|rat)\)?\s*$", re.IGNORECASE)
_SPECIES_HEAD = re.compile(r"^(?:human|mouse|murine|rat)\s+(?=\S)", re.IGNORECASE)
# A share of oxygen that is hypoxia: "1% O2", "0.5 % O2".
_LOW_OXYGEN = re.compile(r"^(?:0?\.\d+|[0-5](?:\.\d+)?)\s*%\s*O(?:2|₂)$", re.IGNORECASE)
_DOSE_HEAD = re.compile(rf"^(?!\d+(?:[.,]\d+)?\s*%){_DOSE}(?![\w/])\s+(?:of\s+)?", re.IGNORECASE)
_PAREN = re.compile(r"^(?P<outer>[^()]+?)\s*\((?P<inner>[^()]+)\)$")
# A protein given as such: "recombinant IL-2", "rhIL-2", "rmIFN-γ", "hTGF-β1".
_RECOMBINANT = re.compile(
    r"^(?:(?:recombinant\s+(?:human\s+|mouse\s+|murine\s+)?|(?:human|mouse|murine)\s+recombinant\s+)(?=\w)"
    r"|(?:rh|rm|r|h|m)(?=[A-Z]))"
)
# A position or isomer prefix: "17β-estradiol", "17-beta-estradiol", "5-fluorouracil", "L-glutamine". An
# enantiomer or isomer the plain name is not is never one: "D-serine", "β-alanine", "L-glucose" (an amino
# acid's plain name is its L form, a sugar's its D form).
_POSITION = re.compile(
    rf"^(?:\d+-{_GREEK_WORD}|\d+(?:,\d+)*(?:{_GREEK_WORD}|[a-z])?|L(?!-[\w-]*ose\b)|N|\([+\-±RS]\)"
    r"|all-trans|trans|cis)-"
    rf"(?=[^\W\d_]{{3}})"
)
_BINOMIAL = re.compile(r"^(?P<genus>[A-Z])\.\s*(?P<species>[a-z]{3,})(?P<rest>.*)$")
# fmt: off
# Common short names and drug names the atlas files under another of its names: written (lower case) ->
# a name that resolves exactly (an entry whose name does not is never used).
_COMMON_NAMES = {
    "5-fu": "fluorouracil", "5fu": "fluorouracil", "atra": "all-trans retinoic acid",
    "2-dg": "2-deoxyglucose", "2dg": "2-deoxyglucose", "ir": "ionizing radiation",
    "h2o2": "hydrogen peroxide", "cddp": "cisplatin", "cocl2": "cobalt chloride",
    "ire": "irreversible electroporation",
    "tmz": "temozolomide", "e2": "estradiol", "4-oht": "4-hydroxytamoxifen", "iono": "ionomycin",
    "ogd/r": "oxygen-glucose deprivation/reoxygenation", "h/r": "hypoxia/reoxygenation",
    "ogd": "oxygen-glucose deprivation", "nac": "acetylcysteine", "n-acetylcysteine": "acetylcysteine",
    "okt3": "anti-CD3", "muromonab": "anti-CD3", "muromonab-cd3": "anti-CD3",
    "pembrolizumab": "anti-PD-1", "nivolumab": "anti-PD-1", "cemiplimab": "anti-PD-1",
    "spartalizumab": "anti-PD-1", "tislelizumab": "anti-PD-1", "sintilimab": "anti-PD-1",
    "camrelizumab": "anti-PD-1", "toripalimab": "anti-PD-1", "atezolizumab": "anti-PD-L1",
    "durvalumab": "anti-PD-L1", "avelumab": "anti-PD-L1", "ipilimumab": "anti-CTLA-4",
    "tremelimumab": "anti-CTLA-4", "relatlimab": "anti-LAG-3", "cetuximab": "anti-EGFR",
    "panitumumab": "anti-EGFR", "trastuzumab": "anti-ERBB2", "rituximab": "anti-CD20",
    "daratumumab": "anti-CD38", "bevacizumab": "anti-VEGFA", "tocilizumab": "anti-IL6R",
    "infliximab": "anti-TNF", "adalimumab": "anti-TNF",
    "saha": "vorinostat", "gsh": "glutathione", "nab": "butyrate",
}
# fmt: on


def _attach_fragment(fragment: str, before: str) -> str | None:
    """A fragment of a combination (`_FRAGMENT`) on the stem of the part before it: "2" after "TGF-β1" is
    "TGF-β2", "13" after "IL-4" "IL-13", "β" after "IFN-α" "IFN-β", "1β" after "IL-1α" "IL-1β"; None when
    the part before has no such stem (a single letter never has: "R" of "OGD/R")."""
    for kind, stem in _STEM_OF:
        if kind.match(fragment):
            found = stem.match(before)
            if found is not None and _WORD.search(found.group(1)):
                return found.group(1) + fragment
            return None
    return None


def _agent_parts(written: str) -> list[tuple[str, bool]]:
    """The agents of a name that writes a combination ("LPS+IFNg" -> "LPS", "IFNg"), else the name alone,
    each with whether it was made on the stem of the part before it ("IL-4/13" -> "IL-4", "IL-13").
    After "anti-X/" a part without "anti" is an antibody too ("anti-CD3/CD28" -> "anti-CD3", "anti-CD28").
    A part that is no name of its own and takes no stem ("R" of "OGD/R") keeps the name whole. T-cell
    activation written as one name ("CD3/CD28 beads", "Dynabeads CD3/CD28") is anti-CD3 and anti-CD28."""
    # "anti" written once before a list of targets is the antibody of each ("anti-PD-1/PD-L1",
    # "CD3/CD28/CD137"); written again on a later part, each part is as written ("anti-CD3/anti-CD28/IL-2":
    # IL-2 is IL-2).
    spread = not any(part.strip().lower().startswith("anti") for part in _AGENT_JOIN.split(written)[1:])
    activation = _T_ACTIVATION.search(written)
    if activation is not None:
        rest = written[: activation.start()] + " " + written[activation.end() :]
        rest = _BEAD_WORDS.sub(" ", rest)
        rest = re.sub(r"(?<!\w)(?:anti|α)?[-\s]*(?=\s|$)", " ", rest)  # an "anti-" left with no target
        written = f"anti-CD3 + anti-CD28 {rest}".strip()
        written = re.sub(r"\s*\+\s*([+,;&/]\s*)+", " + ", written).strip(" +,;&/-")
    # A "/" inside a dose joins units ("100 ng/ml", "50 mg/kg/day"): it is hidden while the name is split.
    masked = _DOSE_SPAN.sub(lambda found: found.group(0).replace("/", "\0"), written)
    parts: list[str] = []
    joins: list[str] = []
    place = 0
    for found in _AGENT_JOIN.finditer(masked):
        parts.append(masked[place : found.start()].replace("\0", "/").strip())
        joins.append(found.group(0).strip())
        place = found.end()
    parts.append(masked[place:].replace("\0", "/").strip())
    if len(parts) < 2 or not all(_WORD.search(part) for part in parts):
        return [(written, False)]
    attached = [False] * len(parts)
    for index in range(1, len(parts)):
        if _FRAGMENT.match(parts[index]):
            whole = _attach_fragment(parts[index], parts[index - 1])
            if whole is None:
                return [(written, False)]
            parts[index], attached[index] = whole, True
        before = parts[index - 1].lower()
        if (
            spread
            and joins[index - 1] == "/"
            and before.startswith("anti")
            and not parts[index].lower().startswith("anti")
        ):
            parts[index] = f"anti-{parts[index]}"
    if _FRAGMENT.match(parts[0]):
        return [(written, False)]
    return list(zip(parts, attached, strict=True))


def _normal_forms(written: str) -> list[tuple[str, str]]:
    """Other ways to write an agent's name that may be how the atlas names it, each with what was changed,
    in the order they are tried: without a dose or a time ("LPS (100 ng/mL)" -> "LPS"); the name in or
    before brackets ("R848 (resiquimod)"); a common short name (`_COMMON_NAMES`: "5-FU" -> "fluorouracil");
    an antibody written by its target ("PD-1 blockade", "αPD-1" -> "anti-PD-1"); without "recombinant",
    "rh", "rm", "h" or "m" ("rhIL-2" -> "IL-2"); without a position or isomer prefix ("17β-estradiol" ->
    "estradiol"). Which of them counts is the caller's (`Matcher._exact_agent`)."""
    forms: list[tuple[str, str]] = []

    def add(form: str, why: str) -> None:
        form = form.strip(" ,;")
        if form and form != written and all(form != seen for seen, _ in forms):
            forms.append((form, why))

    bases = [written.strip()]
    plain = _DOSE_PAREN.sub("", written).strip()
    plain = _DOSE_HEAD.sub("", plain)
    routed = _ROUTE_TAIL.sub("", plain)
    plain = _DOSE_TAIL.sub("", routed if _DOSE_TAIL.search(routed) else plain).strip()
    dosed = plain and _WORD.search(plain) and not re.fullmatch(_DOSE, plain, re.IGNORECASE)
    if dosed and plain != bases[0]:
        add(plain, "dose")
        bases.append(plain)
    for base in list(bases):
        bracket = _PAREN.match(base)
        if bracket is not None:
            for piece in (bracket["outer"], bracket["inner"]):
                add(piece, "brackets")
                bases.append(piece.strip())
    if re.fullmatch(r"\d+(?:[.,]\d+)?\s*Gy", written.strip(), re.IGNORECASE):
        add("ionizing radiation", "common")  # a dose of radiation alone: "10 Gy"
    if _LOW_OXYGEN.match(written.strip()):
        add("hypoxia", "common")
    for base in list(dict.fromkeys(bases)):
        oligo = re.match(r"^(?P<name>\S.*?)[\s-]+ODN[\s-]*[\w-]*$", base, re.IGNORECASE)
        if oligo is not None:
            add(oligo["name"], "dose")  # an oligonucleotide by its code: "CpG ODN 1826"
        lowered = base.lower()
        if lowered in _COMMON_NAMES:
            add(_COMMON_NAMES[lowered], "common")
        antibody = _ANTIBODY_TAIL.match(base) or _ALPHA_ANTI.match(base)
        if antibody is not None and not antibody["target"].lower().startswith("anti"):
            add(f"anti-{antibody['target'].strip()}", "antibody")
        if re.match(r"^anti\s+\S", base, re.IGNORECASE):
            add("anti-" + base[5:].strip(), "antibody")
        recombinant = _RECOMBINANT.match(base)
        if recombinant is not None and recombinant.end() < len(base):
            add(base[recombinant.end() :], "recombinant")
        species = _SPECIES_HEAD.sub("", _SPECIES_TAIL.sub("", base))
        if species and species != base and _WORD.search(species):
            add(species, "recombinant")  # a protein of a species: it must be a biologic key
        position = _POSITION.match(base)
        if position is not None:
            add(base[position.end() :], "position")
    return forms


def _abbreviates(short: str, long: str) -> bool:
    """Whether a short name can be the abbreviation of a long one: the long name starts with its first
    letter or digit and holds all of them, in any order ("TMZ" of "temozolomide", "5-FU" of
    "5-fluorouracil", "DAC" of "decitabine", "6-OHDA" of "6-hydroxydopamine"). A target and its drug are
    no such pair ("p38 (SB203580)", "ERK1/2 (temuterkib)", "TAK1 (takinib)")."""
    wanted = _NOT_ALNUM.sub("", short.lower().translate(_TO_LATIN))
    within = _NOT_ALNUM.sub("", long.lower().translate(_TO_LATIN))
    if not wanted or not within or wanted[0] != within[0]:
        return False
    return not Counter(wanted) - Counter(within)


def _symbol_keys(symbol: str) -> tuple[str, ...]:
    return (
        f"gene|lof|{symbol}",
        f"gene|gof|{symbol}",
        f"gene|mut|{symbol}",
        f"biologic|{symbol}",
        f"biologic|ANTI-{symbol}",
    )


def _is_background(key: str) -> bool:
    return key.startswith(f"{BACKGROUND_KIND}|")


# Carrier keys that are carriers in one culture only (plan section 4.1, step 2: "IL2 in T-cell culture"):
# key -> (the lineage, the keys that make a culture of another lineage one of that kind). IL2 keeps T cells
# growing; given to NK cells or B cells it is part of what is tested.
_CARRIER_ONLY_IN: dict[str, tuple[str, tuple[str, ...]]] = {
    "biologic|IL2": ("T cell", ("biologic|ANTI-CD3E", "biologic|ANTI-CD28")),
}


# T cells named in a proposal's words, or a T-cell therapy in a record's: "CD8+ T cells", "CAR-T", "TILs",
# "Tregs", "Jurkat", "adoptive transfer of OT-I T cells". T cells taken away are none ("CD8 depletion",
# "CD3+ T-cell depletion", "T cell-depleted").
_T_CELL_WORDS = re.compile(
    r"(?<![\w-])(?:t[- ]?cells?|t[- ]lymphocytes?|cd[48]\+?|car[- ]?t(?:[- ]cells?)?|tils?|"
    r"tumou?r[- ]infiltrating lymphocytes?|tregs?|th\d+|cd3/cd28|ot-?i+|pmel|jurkat)(?![\w-])",
    re.IGNORECASE,
)
_TAKEN_AWAY = frozenset({
    "depletion", "depleted", "deficient", "deficiency", "knockout", "ko", "ablation", "ablated", "null",
})  # fmt: skip


def _names_t_cells(text: str) -> bool:
    """Whether a text names T cells that are there (`_T_CELL_WORDS`), not T cells taken away: no word of
    `_TAKEN_AWAY` among the three words after the name ("CD8+ T cell depletion")."""
    for found in _T_CELL_WORDS.finditer(text):
        after = _WORD.findall(text[found.end() :].lower())[:3]
        if not _TAKEN_AWAY.intersection(after):
            return True
    return False


# Lymphocytes a proposal's words name that are no T cells: "NK cells", "NK-92", "B cells", "ILC2s".
_OTHER_LYMPHOCYTES = re.compile(
    r"(?<![\w-])(?:nk|natural killer|b[- ]cells?|b[- ]lymphocytes?|ilc\d?s?|nk-?92|yts?)(?![\w])",
    re.IGNORECASE,
)


def _is_carrier(
    key: str, carriers: Iterable[str], lineage: str | None, keys: Iterable[str], t_cells: bool | None = None
) -> bool:
    """Whether a key is a carrier where it is found, among `keys`, in cells of `lineage`: one of `carriers`,
    and for a key of _CARRIER_ONLY_IN, in that lineage or beside one of the keys it lists. `t_cells`, when
    given, says whether the culture is one of T cells in place of the lineage (IL2 given with a T-cell
    therapy to tumor cells, or named for NK cells that the lineage of the cell's text misreads)."""
    if key not in carriers:
        return False
    only = _CARRIER_ONLY_IN.get(key)
    if only is None or any(other in keys for other in only[1]):
        return True
    if t_cells is not None and only[0] == "T cell":
        return t_cells
    return lineage == only[0]


def _record_t_cells(record: Record) -> bool:
    """Whether a record is of T cells: of that lineage, or a T-cell therapy (a transfer of cells whose key
    or setup names T cells, CAR-T or TILs)."""
    if record.lineage == "T cell":
        return True
    transfer = [key for key in record.perturbagen_keys if key.startswith("cell|")]
    return any(_names_t_cells(key) for key in transfer) or (
        bool(transfer) and _names_t_cells(record.pert_text)
    )


# ------------------------------------------------------------------------------------ readouts


def _fold_part(part: str, inside: bool) -> str:
    """One part of a name with its Greek letters as gene symbols write them: "κB" -> "kB", "TNFalpha" ->
    "TNFa", "kappaB" -> "kB", and a part that is only a spelled-out letter ("alpha" of "TNF-alpha") -> "a"
    when it stands inside a name of several parts (`inside`)."""
    part = part.translate(_TO_LATIN)
    lowered = part.lower()
    if lowered in _GREEK_NAME_LATIN:
        return _GREEK_NAME_LATIN[lowered] if inside else part
    at_end = _SPELLED_AT_END.fullmatch(part)
    if at_end is not None:
        stem, name, digits = at_end.groups()
        return stem + _GREEK_NAME_LATIN[name.lower()] + digits
    at_start = _SPELLED_AT_START.fullmatch(part)
    if at_start is not None and inside:
        name, rest = at_start.groups()
        return _GREEK_NAME_LATIN[name.lower()] + rest
    return part


@dataclass(frozen=True, slots=True)
class Chunk:
    """A run of text between blanks and listing signs, as its parts (runs of letters and digits, Greek
    letters folded). `phospho` marks the parts written with a phosphorylation prefix: the chunk starts with
    "p-" or "phospho-", or the part was written "pERK" (a small p before a capital). `greek` marks the parts
    whose last letter (before any digits) was written as a Greek letter or its name ("PKCδ", "GSK3beta"),
    so that such a letter can name a member of a family and a Latin one cannot ("ERK" is no "ER")."""

    parts: tuple[str, ...]
    phospho: tuple[bool, ...]
    lowered: str  # the whole chunk lower-cased, for the words that say phosphorylation
    greek: tuple[bool, ...] = ()


def text_chunks(text: str) -> list[Chunk]:
    """The chunks of a text, in order (see `Chunk`)."""
    chunks: list[Chunk] = []
    lowered = text.lower()
    spelled = _SPELLED_ANYWHERE.search(lowered) is not None  # else no part needs `_fold_part`'s names
    greek = any(letter in text for letter in _LATIN_OF)
    for piece in _CHUNK_BREAK.split(text):
        raw = _WORD.findall(piece)
        if not raw:
            continue
        inside = len(raw) > 1
        parts: list[str] = []
        phospho: list[bool] = []
        greek_end: list[bool] = []
        lead = False
        for place, word in enumerate(raw):
            if place == 0 and inside and word.lower() in _PHOSPHO_WORDS:
                lead = True
                continue
            if spelled:
                folded = _fold_part(word, inside)
            elif greek:
                folded = word.translate(_TO_LATIN)
            else:
                folded = word
            marked = lead and not parts
            if len(folded) >= 3 and folded[0] == "p" and folded[1].isupper():
                folded, marked = folded[1:], True
            parts.append(folded)
            phospho.append(marked)
            stem = word.rstrip("0123456789")
            greek_end.append(
                (greek and stem[-1:] in _LATIN_OF)
                or (spelled and _SPELLED_AT_END.fullmatch(word) is not None)
            )
        if parts:
            chunks.append(Chunk(tuple(parts), tuple(phospho), piece.lower(), tuple(greek_end)))
    return chunks


def _fold_text(text: str) -> str:
    """The text lower-cased, Greek letters and their spelled-out names as Latin letters, and only letters
    and digits kept: a quick test that a readout may be in it at all."""
    lowered = text.lower().translate(_TO_LATIN)
    lowered = _SPELLED_ANYWHERE.sub(lambda found: _GREEK_NAME_LATIN[found.group(0)], lowered)
    return _NOT_ALNUM.sub("", lowered)


@dataclass(frozen=True, slots=True)
class Readout:
    """One readout as the oracle looks for it. `variants` are the forms it may be written in, each a tuple
    of chunk strings (one for "IL-6", two for "NF-κB p65"); `symbol` says it is written like a gene or a
    protein (matched with the case rule) and not like a word; `phospho` that it asks for the phosphorylated
    form; `gene` the one gene symbol it names, when it names one (its other HGNC symbols are variants)."""

    written: str
    variants: tuple[tuple[str, ...], ...]
    symbol: bool
    phospho: bool = False
    gene: str | None = None
    folded: tuple[str, ...] = ()  # each variant as `_fold_text` writes it, for a quick first test
    whole: frozenset[tuple[str, ...]] = frozenset()  # variants never matched by a member ("ERK" of ERK1/2)


def parse_readout(written: str, symbols: Iterable[str] = ()) -> Readout:
    """A readout as written, with the other symbols of the gene it names (`symbols`, already checked)."""
    text = written.strip()
    phospho = False
    lowered = text.lower()
    for prefix in ("phospho-", "phospho ", "p-"):
        if lowered.startswith(prefix) and len(text) > len(prefix):
            text, phospho = text[len(prefix) :], True
            break
    else:
        if len(text) >= 3 and text[0] == "p" and text[1].isupper():
            text, phospho = text[1:], True
    if text.lower().endswith(" phosphorylation"):
        text, phospho = text[: -len(" phosphorylation")], True
    chunks = text_chunks(text)
    base = tuple("".join(chunk.parts) for chunk in chunks)
    symbol = any(ch.isupper() or ch.isdigit() for ch in "".join(base))
    variants = [base] if base else []
    for other in symbols:
        form = tuple("".join(chunk.parts) for chunk in text_chunks(other))
        if form and form not in variants:
            variants.append(form)
    gene = next(iter(symbols), None) if symbols else None
    folded = tuple(_fold_text("".join(variant)) for variant in variants)
    return Readout(written, tuple(variants), symbol, phospho, gene, folded)


# A readout that names two members of a family: "ERK1/2", "pERK1/2", "p-ERK1/2", "SMAD2/3".
_MEMBERS = re.compile(r"^(?P<head>(?:p-?|phospho-)?[A-Za-z][A-Za-z0-9-]*?[A-Za-z])(?P<numbers>\d+(?:/\d+)+)$")
_GREEK_OF_LATIN = {latin: letter for _, letter, latin in GREEK_LETTERS}
_GREEK_NAME_OF_LATIN = {latin: name for name, _, latin in GREEK_LETTERS}
# A gene symbol whose last letter before any digits stands for a Greek letter: "IL1B", "HIF1A", "IFNG",
# "TGFB1", "GSK3B".
_LATIN_GREEK_END = re.compile(
    rf"^(?P<stem>[A-Z][A-Z0-9]*?[A-Z])(?P<digits>\d*)(?P<letter>[{''.join(_GREEK_OF_LATIN).upper()}])(?P<end>\d*)$"
)


def _greek_spellings(symbol: str) -> list[str]:
    """How texts write a symbol with its Greek letter: "IL1B" -> "IL-1β", "IL1β", "IL-1beta"; "HIF1A" ->
    "HIF-1α", ...; "IFNG" -> "IFN-γ", "IFNγ", "IFN-gamma". A search for these finds what one for the
    symbol does not; whether a text names the readout is still `readout_reported`'s to say."""
    found = _LATIN_GREEK_END.match(symbol)
    if found is None:
        return []
    stem, digits, latin, end = found["stem"], found["digits"], found["letter"].lower(), found["end"]
    letter, name = _GREEK_OF_LATIN[latin], _GREEK_NAME_OF_LATIN[latin]
    return [f"{stem}-{digits}{letter}{end}", f"{stem}{digits}{letter}{end}", f"{stem}-{digits}{name}{end}"]


def _same_name(found: str, wanted: str, symbol: bool) -> bool:
    if symbol:
        # A symbol: the same letters in any case, but never a text word of small letters alone ("was").
        if found.lower() != wanted.lower():
            return False
        return any(ch.isupper() or ch.isdigit() for ch in found)
    found, wanted = found.lower(), wanted.lower()
    return found in (wanted, wanted + "s", wanted + "es") or wanted in (found + "s", found + "es")


def _isoform(found: str, wanted: str, symbol: bool, greek: bool = False) -> bool:
    """A member of a family the symbol names: "ERK1" for "ERK" (a symbol that ends in a letter, then only
    digits), and "PKCδ" for "PKC", "p38γ" for "p38", "GSK3β" for "GSK3" (one letter written as a Greek
    letter, `greek`, then only digits). A Latin letter names no member: "ERK" is not one of "ER"."""
    if not symbol or len(found) <= len(wanted) or not _same_name(found[: len(wanted)], wanted, symbol):
        return False
    suffix = found[len(wanted) :]
    if suffix.isdigit():
        return wanted[-1:].isalpha()
    return (
        greek
        and wanted[-1:].isalnum()
        and suffix[0] in _GREEK_LATIN
        and (suffix[1:].isdigit() or len(suffix) == 1)
    )


def _runs(
    chunk: Chunk, wanted: str, symbol: bool, *, start: bool = False, end: bool = False, isoform: bool = True
) -> list[int]:
    """Where in a chunk a run of whole parts spells `wanted`: the index of each run's first part. With
    `start` the run must open the chunk, with `end` close it; with `isoform` a member of the family the
    symbol names counts too ("ERK1" for "ERK")."""
    found = []
    parts = chunk.parts
    for first in range(1 if start else len(parts)):
        joined = ""
        for last in range(first, len(parts)):
            joined += parts[last]
            if len(joined) > len(wanted) + 4:
                break
            if end and last != len(parts) - 1:
                continue
            greek = bool(chunk.greek) and chunk.greek[first]
            if _same_name(joined, wanted, symbol) or (
                isoform and last == first and _isoform(joined, wanted, symbol, greek)
            ):
                found.append(first)
                break
    return found


def _phosphorylated(chunks: Sequence[Chunk], at: int, part: int, last: int | None = None) -> bool:
    """Whether the readout found at part `part` of chunk `at` (running to chunk `last`) is written as
    phosphorylated: with its prefix, or next to a word that says so ("ERK1/2 phosphorylation")."""
    chunk = chunks[at]
    if chunk.phospho[part]:
        return True
    last = at if last is None else last
    before = chunks[at - 1].lowered if at > 0 else ""
    before2 = chunks[at - 2].lowered if at > 1 else ""
    after = chunks[last + 1].lowered if last + 1 < len(chunks) else ""
    return (
        before in _PHOSPHO_NEAR
        or (before == "of" and before2.startswith("phosphorylation"))
        or after.startswith("phosphorylat")
        or any(word.startswith("phosphorylat") for word in chunk.lowered.split("-")[1:])
    )


def readout_reported(readout: Readout, chunks: Sequence[Chunk]) -> bool:
    """True when a text (cut into `text_chunks`) names the readout: one of its variants as whole parts of
    one chunk (or of consecutive chunks, for a readout of several words), phosphorylated when it asks for
    the phosphorylated form."""
    for variant in readout.variants:
        if not variant:
            continue
        isoform = variant not in readout.whole
        for at in range(len(chunks) - len(variant) + 1):
            if len(variant) == 1:
                places = _runs(chunks[at], variant[0], readout.symbol, isoform=isoform)
            else:
                places = _runs(chunks[at], variant[0], readout.symbol, end=True, isoform=isoform)
                if places and not all(
                    _runs(
                        chunks[at + step],
                        variant[step],
                        readout.symbol,
                        start=True,
                        end=step < len(variant) - 1,
                        isoform=isoform,
                    )
                    for step in range(1, len(variant))
                ):
                    places = []
            if not places:
                continue
            last = at + len(variant) - 1
            if not readout.phospho or any(_phosphorylated(chunks, at, part, last) for part in places):
                return True
    return False


# ------------------------------------------------------------------------------------ cells


def _singular(word: str) -> str:
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


@lru_cache(maxsize=20_000)
def cell_tokens(text: str) -> frozenset[str]:
    """The words of a cell's text that say which cell it is: lower-cased, singular, Greek letters folded,
    without "cell", "primary", "human", ... (_CELL_GENERIC)."""
    words = (_singular(word.lower().translate(_TO_LATIN)) for word in _WORD.findall(text))
    return frozenset(word for word in words if word not in _CELL_GENERIC)


@lru_cache(maxsize=20_000)
def _context_cell_type(context_key: str) -> frozenset[str] | None:
    """The cell type part of a non-line context key ("hs|epithelial|melanoma cell|tumor")."""
    parts = context_key.split("|")
    return cell_tokens(parts[2]) if len(parts) == 4 else None


def _alnum(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def _line_like(words: Iterable[str], line_alias: Any = None) -> list[str]:
    """The words step 2 looks for as a line name written in a record: a word of letters and digits
    ("U373") of at least three of them, that is no marker, stage or culture word (`_STATE_WORD`) unless
    `line_alias` (a word -> whether it is a cell-line name of the alias table) says it is a line ("E14"),
    and no genotype tag ("sh2"). A word of two ("H4") only when it is all the cell's text says."""
    words = [word.strip(".,;()") for word in words]
    alone = len([word for word in words if cell_tokens(word)]) == 1
    found = []
    for word in words:
        if word.endswith("+") or _GENOTYPE_WORD.match(word) and _alnum(word) > 2:
            continue
        if word.endswith(("-/-", "+/-", "+/+", "-/+")) or _MUTATION_WORD.match(word):
            continue  # a genotype ("p53-/-") or a mutation ("G12D"), not which line
        if _alnum(word) < 3 and not (alone and _alnum(word) == 2):
            continue
        if _STATE_WORD.match(word) and not (
            _alnum(word) >= 3 and line_alias is not None and line_alias(word)
        ):
            continue
        if any(ch.isdigit() for ch in word) and any(ch.isalpha() for ch in word):
            found.append(word)
    return found


def _endometrial(text: str) -> bool:
    """Whether a cell's text names the endometrial stromal line HESC: it says endometrial, or "T HESC"."""
    return _ENDOMETRIAL_TEXT.search(text) is not None


def _is_stem_cell_word(word: str, text: str = "") -> bool:
    """Whether a word of a cell's text (`text`) is a stem-cell word (`_STEM_CELL_WORD`) and not the
    endometrial line: "HESC" in capitals, or any form when the text says endometrial."""
    return (
        _STEM_CELL_WORD.match(word) is not None
        and _ENDOMETRIAL_LINE.match(word) is None
        and not _endometrial(text)
    )


def _stem_species(word: str) -> str | None:
    """The species an "h" or an "m" before a stem-cell word says ("hESC" human, "mESCs" mouse), else None."""
    if not _is_stem_cell_word(word) or _stem_cell_type(word[1:]) is None:
        return None
    return {"h": "human", "m": "mouse"}.get(word[0].lower())


def _stem_cell_type(word: str) -> str | None:
    """The cell type a stem-cell word names ("hESCs" -> "embryonic stem cell"), else None."""
    if not _STEM_CELL_WORD.match(word):
        return None
    lowered = word.lower()
    for form in (lowered, lowered[:-1], lowered[1:], lowered[1:-1]):
        if form in _STEM_CELL_TYPES:
            return _STEM_CELL_TYPES[form]
    return None


def _cell_words(text: str, *, origin: bool = False) -> list[str]:
    """A cell's text as words, each qualifier joined by a hyphen or a dash split off. An agent qualifier
    and the agent before it are dropped ("IL-2-activated NK cells" -> "NK cells"), and so is the stem cell
    a cell was derived from ("hESC-derived hepatocytes" -> "derived hepatocytes"), unless `origin`
    ("iPSC-derived neurons" -> "iPSC derived neurons", for a cell type of the atlas that names it)."""

    def split(found: re.Match[str]) -> str:
        qualifier = found["qualifier"]
        if qualifier.lower() in _AGENT_QUALIFIERS:
            return " "
        if not origin and _is_stem_cell_word(found["before"], text):
            return f" {qualifier}"
        return f"{found['before']} {qualifier}"

    return _CELL_QUALIFIER.sub(split, text).split()


def _typed_text(words: Sequence[str], text: str = "", *, stem: bool = True) -> str:
    """The words step 3 reads cell types from: a stem-cell word as the cell type it names ("hESC" ->
    "embryonic stem cell"; with `stem` false, as the word without its species letter, "hiPSC" ->
    "iPSC"), and a single letter only before "cell(s)" or "lymphocyte(s)" ("T cells", "B-cell"; not the
    "b" of "Zorblax 7 b")."""

    def typed(word: str) -> str:
        if not _is_stem_cell_word(word, text):
            return word
        if stem:
            return _stem_cell_type(word) or word
        return word[1:] if _stem_species(word) else word

    pieces = [typed(word) for word in words]
    pieces = [piece for word in pieces for piece in _WORD.findall(word)]
    kept = []
    for place, piece in enumerate(pieces):
        after = pieces[place + 1].lower() if place + 1 < len(pieces) else ""
        if len(piece) == 1 and piece.isalpha() and not after.startswith(("cell", "lymphocyte")):
            continue
        kept.append(piece)
    return " ".join(kept)


@dataclass(frozen=True, slots=True)
class CellTarget:
    """What the proposal's cell resolved to. `step` is the step that held (1 line, 2 named_in_text,
    3 cell_type, 4 profile; 0 when only a species was given). `phrase` is how the observation names it."""

    written: str | None
    step: int
    phrase: str | None = None
    line_keys: frozenset[str] = frozenset()
    line_names: tuple[str, ...] = ()
    cell_types: frozenset[frozenset[str]] = frozenset()
    cell_type_names: tuple[str, ...] = ()
    species: str | None = None
    lineage: str | None = None
    is_cancer: bool | None = None


# ------------------------------------------------------------------------------------ the proposal


def _strings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    return tuple(item.strip() for item in value if isinstance(item, str) and item.strip())


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


@dataclass(frozen=True, slots=True)
class Proposal:
    """An experiment the agent would run, as query_experiment takes it (after its arguments are checked)."""

    agents: tuple[str, ...] = ()
    knockdown: tuple[str, ...] = ()
    overexpress: tuple[str, ...] = ()
    mutate: tuple[str, ...] = ()
    background: tuple[str, ...] = ()
    cell: str | None = None
    species: str | None = None
    setting: str | None = None
    readouts: tuple[str, ...] = ()
    conditions: str | None = None
    expect: str | None = None

    @classmethod
    def from_arguments(cls, args: dict[str, Any]) -> Proposal:
        return cls(
            agents=_strings(args.get("agents")),
            knockdown=_strings(args.get("knockdown")),
            overexpress=_strings(args.get("overexpress")),
            mutate=_strings(args.get("mutate")),
            background=_strings(args.get("background")),
            cell=_text(args.get("cell")),
            species=_text(args.get("species")),
            setting=_text(args.get("setting")),
            readouts=tuple(dict.fromkeys(_strings(args.get("readouts")))),
            conditions=_text(args.get("conditions")),
            expect=_text(args.get("expect")),
        )

    @property
    def has_perturbation(self) -> bool:
        return bool(self.agents or self.knockdown or self.overexpress or self.mutate)


@dataclass(frozen=True, slots=True)
class Wanted:
    """One perturbation name of the proposal, resolved: to a key that visible records carry, or only to a
    symbol (`key` None) that visible records act on another way."""

    slot: str
    written: str
    key: str | None
    symbol: str | None
    sign: int
    how: str  # exact | squashed | guess | action_words | symbol

    @property
    def phrase(self) -> str:
        word = _SLOT_WORDS.get(self.slot)
        if word and word not in self.written.lower():
            return f"{self.written} {word}"
        return self.written


@dataclass(frozen=True, slots=True)
class Resolved:
    """A proposal resolved against the visible index: the keys matched on (`keys`), the symbols matched by
    target only, the background, the cell and the readouts; `asked` is the block the observation echoes."""

    proposal: Proposal
    wanted: tuple[Wanted, ...]
    keys: frozenset[str]
    symbols: dict[str, int]  # symbol -> its sign in the proposal (by target matching)
    background: frozenset[str]
    carriers: frozenset[str]
    cell: CellTarget | None
    readouts: tuple[Readout, ...]
    unresolved: tuple[str, ...]
    notes: tuple[str, ...]
    names: str  # the agents as the relaxed lines name them ("JQ1", "TNF-alpha + BRD4 knockdown")

    @property
    def readout_mode(self) -> bool:
        return not self.keys and not self.symbols

    @property
    def asked(self) -> dict[str, Any]:
        asked: dict[str, Any] = {"perturbation": sorted(self.keys)}
        if self.symbols:
            asked["by_target"] = sorted(self.symbols)
        asked["unresolved"] = list(self.unresolved)
        asked["background"] = sorted(self.background)
        asked["cell"] = self.cell.phrase if self.cell is not None else None
        if self.proposal.species:
            asked["species"] = self.proposal.species
        if self.proposal.setting:
            asked["setting"] = self.proposal.setting
        asked["readouts"] = [readout.written for readout in self.readouts]
        if self.readout_mode:
            asked["mode"] = "readouts"
        return asked


@dataclass(slots=True)
class Match:
    """One graded record. `perturbation` is None in readout mode, `cell` None when no cell or species was
    asked, `setting` None when no setting was asked."""

    record: Record
    experiment: Experiment
    label: str
    perturbation: str | None
    extra: list[str]
    missing: list[str]
    background: list[str]
    direction: str | None
    cell: str | None
    setting: str | None
    readouts: dict[str, str]
    differs: list[str]
    outcome: Outcome | None = None

    @property
    def rid(self) -> int:
        return self.record.rid

    @property
    def eid(self) -> int:
        return self.record.eid

    @property
    def pid(self) -> int:
        return self.record.pid


@dataclass(slots=True)
class MatchResult:
    matches: list[Match]
    pool: dict[str, Any]
    relaxed: list[str]
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------ the index


@dataclass(slots=True)
class _IndexData:
    """What one index holds that no question changes, kept once per process: its experiments (setup
    rows, read only for experiments the View has shown to be visible, through a visible record), the cell
    types and cancer types of its experiments by their token sets, what the alias table says of readouts,
    and the text forms of outcomes (`texts`, filled only from outcomes the View returned, and read only
    for an outcome the View has just returned again)."""

    experiments: dict[int, Experiment]
    cell_types: dict[frozenset[str], dict[str, list[int]]]  # tokens -> cell type as written -> eids
    cancer_types: dict[frozenset[str], list[int]]  # tokens -> eids
    readouts: dict[str, Readout] = field(default_factory=dict)  # as written -> parsed, with its other symbols
    texts: dict[int, tuple[str, list[Chunk]]] = field(default_factory=dict)  # rid -> folded delta, chunks


_INDEXES: dict[tuple[str, str], _IndexData] = {}
_INDEXES_LOCK = threading.Lock()


def _index_data(store: AtlasStore) -> _IndexData:
    ident = (str(store.path), store.index_id)
    with _INDEXES_LOCK:
        found = _INDEXES.get(ident)
    if found is not None:
        return found
    n_experiments = store.counts().get("experiments", 0)
    cell_types: dict[frozenset[str], dict[str, list[int]]] = {}
    cancer_types: dict[frozenset[str], list[int]] = {}
    experiments = {
        experiment.eid: experiment for experiment in store.experiments(range(1, n_experiments + 1))
    }
    for experiment in experiments.values():
        if experiment.cell_type:
            tokens = cell_tokens(experiment.cell_type)
            if tokens:
                cell_types.setdefault(tokens, {}).setdefault(experiment.cell_type, []).append(experiment.eid)
        if experiment.cancer_type:
            tokens = cell_tokens(experiment.cancer_type)
            if tokens:
                cancer_types.setdefault(tokens, []).append(experiment.eid)
    data = _IndexData(experiments, cell_types, cancer_types)
    with _INDEXES_LOCK:
        return _INDEXES.setdefault(ident, data)


def _majority(values: Iterable[Any]) -> Any:
    counts = Counter(value for value in values if value is not None and value != "")
    if not counts:
        return None
    return min(counts, key=lambda value: (-counts[value], str(value)))


def _profile_phrase(name: str, species: str | None, cell_type: str | None, is_cancer: bool | None) -> str:
    said = [part for part in (species, cell_type) if part]
    if is_cancer is not None:
        said.append("tumor" if is_cancer else "normal")
    return f"{name} ({', '.join(said)})" if said else name


# ------------------------------------------------------------------------------------ the matcher


class Matcher:
    """The oracle's matcher for one trial: resolves proposals and matches them over the trial's View. It
    keeps what it read of the index (text forms of outcomes, the profile of a cell line) for the trial."""

    def __init__(
        self, view: View, index: Path | str | AtlasStore, settings: OracleSettings | None = None
    ) -> None:
        self.view = view
        self.store = index if isinstance(index, AtlasStore) else AtlasStore.open(index)
        self.settings = settings or OracleSettings()
        self.carriers = frozenset(self.settings.carrier_keys)
        self._index = _index_data(self.store)
        self._outcomes: dict[int, Outcome] = {}
        self._visible_eids: dict[frozenset[str], dict[str, list[int]]] = {}
        self._lines: dict[str, CellTarget] = {}
        self._exact: dict[tuple[str, bool, bool], tuple[str, str | None, str | None] | None] = {}

    # --- step 1: the perturbation -----------------------------------------------------------------

    def _visible_symbol(self, symbol: str) -> bool:
        return any(self.view.refs_by_key("perturbagen", key) for key in _symbol_keys(symbol))

    def _gene_symbol(self, text: str) -> tuple[str | None, str | None, str]:
        """(symbol, the action the words said, how): a gene name with its action words taken off."""
        action: str | None = None
        how = "exact"
        name = text.strip()
        prefixed = _LOF_PREFIX.match(name)
        if prefixed is not None:
            name, action, how = prefixed.group(1), "lof", "action_words"
        words = [word for word in re.split(r"[\s_]+", name) if word]
        kept: list[str] = []
        for word in words:
            lowered = word.lower().strip("().,")
            if lowered.endswith("-/-") and len(lowered) > 3:
                kept.append(word[:-3])
                action, how = "lof", "action_words"
            elif lowered in _ACTION_LOF:
                action, how = "lof", "action_words"
            elif lowered in _ACTION_GOF:
                action, how = "gof", "action_words"
            elif lowered in _ACTION_MUT or _MUTATION_CODE.match(word):
                action, how = "mut", "action_words"
            elif lowered in _FILLER_WORDS:
                continue
            else:
                kept.append(word)
        candidates = [" ".join(kept)] if kept else []
        if text.strip() not in candidates:
            candidates.insert(0, text.strip())
        for candidate in candidates:
            for kind_of_match in _STRONG:
                for alias in self.store.alias_lookup(
                    candidate, kind_of_match, key_type="perturbagen", kind="gene"
                ):
                    symbol = key_symbol(alias.key)
                    if symbol and self._visible_symbol(symbol):
                        return symbol, action, how
        if len(kept) == 1 and _SYMBOL_LIKE.match(kept[0]):
            symbol = kept[0].upper()
            if self._visible_symbol(symbol):
                return symbol, action, "symbol"
        return None, action, how

    def _wanted_gene(self, slot: str, written: str, notes: list[str], where: str) -> Wanted | None:
        symbol, said, how = self._gene_symbol(written)
        if symbol is None:
            return None
        action = _GENE_SLOTS.get(slot) or said or "lof"
        key = f"gene|{action}|{symbol}"
        sign = {"lof": -1, "gof": 1}.get(action, 0)
        if slot == "agents":
            notes.append(f"{where} {written!r} read as {key}")
        if self.view.refs_by_key("perturbagen", key):
            return Wanted(slot, written, key, symbol, sign, how)
        notes.append(
            f"{where} {written!r}: no visible record carries {key}; matched by its target {symbol} only"
        )
        return Wanted(slot, written, None, symbol, sign, "symbol")

    def _hgnc_symbols(self, written: str) -> set[str]:
        """The symbols of every HGNC name that matches `written` exactly or once punctuation is dropped."""
        return {
            symbol
            for kind_of_match in _STRONG
            for alias in self.store.alias_lookup(written, kind_of_match, key_type="perturbagen")
            if alias.source == "hgnc" and (symbol := key_symbol(alias.key)) is not None
        }

    def _strong_name(self, written: str, *, hgnc: bool = True) -> tuple[str, str | None] | None:
        """(key, the HGNC name that matched or None) for an agent's name, without View.resolve's text
        search: a name of the atlas itself, exactly or once punctuation is dropped, whose key a visible
        record carries (a key that is not a gene first, then the most visible records, then by key);
        else (with `hgnc`) an HGNC name of a protein added as such (a biologic key: "TNF-alpha" for
        biologic|TNF), when the HGNC names it matches name one gene only ("PD-1" is an HGNC name of PDCD1
        and, once punctuation is dropped, of SNCA: neither). An HGNC name that only names a gene is left
        to View.resolve."""
        for source in ("atlas", "hgnc") if hgnc else ("atlas",):
            if source == "hgnc" and len(self._hgnc_symbols(written)) > 1:
                return None
            for kind_of_match in _STRONG:
                found = [
                    alias
                    for alias in self.store.alias_lookup(written, kind_of_match, key_type="perturbagen")
                    if alias.source == source and (source == "atlas" or alias.kind == "biologic")
                ]
                visible = {alias.key: len(self.view.refs_by_key("perturbagen", alias.key)) for alias in found}
                ranked = sorted(
                    (key for key, n in visible.items() if n),
                    key=lambda key: (key.startswith("gene|"), -visible[key], key),
                )
                if ranked:
                    name = next(alias.name for alias in found if alias.key == ranked[0])
                    return ranked[0], (name if source == "hgnc" else None)
        return None

    def _anti_family(self, written: str) -> str | None:
        """biologic|ANTI-S for "anti-X" when X names no gene and S, X with one more letter, is the one such
        key a visible record carries ("anti-CD3" -> biologic|ANTI-CD3E)."""
        found = re.match(r"^anti-?(?P<target>[A-Za-z][A-Za-z0-9-]{1,10})$", written.strip(), re.IGNORECASE)
        if found is None:
            return None
        stem = _NOT_ALNUM.sub("", found["target"].translate(_TO_LATIN)).upper()
        keys = [
            key
            for letter in "ABCDEGHKZ"
            if self.view.refs_by_key("perturbagen", key := f"biologic|ANTI-{stem}{letter}")
        ]
        return keys[0] if len(keys) == 1 else None

    def _binomial(self, written: str) -> str | None:
        """The key of a pathogen written with its genus cut to a letter ("S. pneumoniae"), when one name of
        the atlas has that genus letter and species."""
        found = _BINOMIAL.match(written.strip())
        if found is None or found["rest"].strip():
            return None
        pattern = re.compile(rf"^{found['genus']}[a-z]+\s+{found['species']}$", re.IGNORECASE)
        keys = {
            alias.key
            for alias in self.store.alias_lookup(found["species"], "token", key_type="perturbagen", limit=200)
            if alias.source == "atlas"
            and pattern.match(alias.name)
            and self.view.refs_by_key("perturbagen", alias.key)
        }
        return keys.pop() if len(keys) == 1 else None

    def _exact_agent(
        self, written: str, *, hgnc: bool = True, defined: bool = True
    ) -> tuple[str, str | None, str | None] | None:
        """(key, the HGNC name that matched or None, the form that matched when it is not `written`): an
        agent's name read exactly, as written (`_strong_name`), else in one of its normal forms
        (`_normal_forms`), else as a pathogen with its genus cut short, else as an antibody of a family
        ("anti-CD3"), else (with `defined`) as a short name the visible records define. A form without
        "recombinant" must name a protein (a biologic key), and one without a position prefix a name of
        the atlas that is not a gene's."""
        cached = (written, hgnc, defined)
        if cached not in self._exact:
            self._exact[cached] = self._read_exactly(written, hgnc=hgnc, defined=defined)
        return self._exact[cached]

    def _read_exactly(
        self, written: str, *, hgnc: bool, defined: bool
    ) -> tuple[str, str | None, str | None] | None:
        strong = self._strong_name(written, hgnc=hgnc)
        if strong is not None:
            return strong[0], strong[1], None
        forms = _normal_forms(written)
        for form, why in forms:
            strong = self._strong_name(form, hgnc=hgnc or why in ("common", "antibody"))
            if strong is None:
                family = (
                    self._anti_family(form)
                    if why in ("antibody", "common") or form.lower().startswith("anti")
                    else None
                )
                if family is not None:
                    return family, None, form
                continue
            key, name = strong
            if why == "recombinant" and not key.startswith("biologic|"):
                continue
            if why == "position" and (name is not None or key.startswith("gene|")):
                continue
            return key, name, form
        for form in [written, *(form for form, why in forms if why == "dose")]:
            found = self._binomial(form) or self._anti_family(form)
            if found is not None:
                return found, None, (form if form != written else None)
        if defined and not self._hgnc_symbols(written):
            # A gene's name is never defined as a drug ("CBP": CREBBP, though "carboplatin (CBP)").
            for form in [written, *(form for form, why in forms if why == "dose")]:
                found = self._defined(form)
                if found is not None:
                    return found[0], None, found[1]
        return None

    def _defined(self, written: str) -> tuple[str, str] | None:
        """(key, the name it stands for) for a short name that the visible records define as a name of the
        atlas: "5-fluorouracil (5-FU)", "TMZ (temozolomide)", "irreversible electroporation (IRE)". The
        short name must abbreviate the long one (`_abbreviates`): "p38 (SB203580)" names a drug of a
        target, no definition. A record's definition counts when the record carries the key (a gene's key
        never: an agent's name says no action). Each paper votes once for each key it defines the name
        as, and once for "none" when it defines it as words that are no name of the atlas ("palmitic acid
        (PA)"); the key needs two thirds of the papers that define the name. A name that is an HGNC name
        is never defined (`_read_exactly`)."""
        name = written.strip()
        if not (2 <= _alnum(name) <= 12) or len(name.split()) > 2:
            return None
        escaped = re.escape(name)
        after = re.compile(rf"\(\s*{escaped}\s*[),;]", re.IGNORECASE)
        before = re.compile(rf"(?<![\w-]){escaped}\s*\((?P<inner>[^()]{{3,80}})\)", re.IGNORECASE)
        hits, _ = self.view.search_setup(name, limit=_LINE_SEARCH)
        said: dict[int, set[str | None]] = {}
        names: dict[str, str] = {}

        def read(long: str, carried: set[str]) -> str | None:
            if _alnum(long) <= _alnum(name) or not _abbreviates(name, long):
                return None
            exact = self._exact_agent(long, defined=False)
            if exact is None or exact[0] not in carried or exact[0].startswith("gene|"):
                return None
            names.setdefault(exact[0], long)
            return exact[0]

        for record in self.view.records([hit.rid for hit in hits]):
            carried = set(record.perturbagen_keys)
            for text in (record.pert_text, record.context):
                for found in after.finditer(text):
                    words = text[: found.start()].split()[-6:]
                    keys = [
                        read(" ".join(words[-size:]).strip(" ,;:(["), carried)
                        for size in range(len(words), 0, -1)
                    ]
                    said.setdefault(record.pid, set()).add(next((key for key in keys if key), None))
                for found in before.finditer(text):
                    key = read(re.split(r"[,;]", found["inner"])[0].strip(), carried)
                    if key is not None:
                        said.setdefault(record.pid, set()).add(key)
        votes = Counter(key for keys in said.values() for key in keys)
        ranked = sorted((key for key in votes if key is not None), key=lambda key: (-votes[key], key))
        if not ranked or votes[ranked[0]] * 3 < 2 * len(said):
            return None
        return ranked[0], names[ranked[0]]

    def _name_of(self, key: str) -> str | None:
        """A name of a key that, written as an agent, is read as that key exactly: the atlas's own names
        first, then HGNC's."""
        for alias in self.store.aliases_of_key("perturbagen", key)[:12]:
            exact = self._exact_agent(alias.name, defined=False)
            if exact is not None and exact[0] == key:
                return alias.name
        return None

    def _named(self, keys: Iterable[str]) -> list[str]:
        """Keys as a note names them: by a name that resolves to the key exactly, then the key."""
        named = []
        for key in keys:
            name = self._name_of(key)
            named.append(f"{name!r} ({key})" if name is not None else key)
        return named

    def _wanted_agent(
        self, slot: str, written: str, notes: list[str], where: str, *, part: bool = False, stem: bool = False
    ) -> Wanted | None:
        """What one agent's name resolves to (see the module's step 1). A `part` of a combination is read
        as the name alone is, by the atlas's names and by an HGNC name of one gene, but it is never a
        guess: a split leaves pieces ("2 inhibitor" of "JAK1/2 inhibitor", "murine") that a longer name
        holds by chance. `stem`: the part was made on the stem of the part before it ("IL-13" of
        "IL-4/13")."""
        exact = self._exact_agent(written)
        if exact is not None:
            key, hgnc, form = exact
            if form is not None:
                notes.append(f"{where} {written!r} read as {key} (written as {form!r})")
            elif hgnc is not None:
                notes.append(
                    f"{where} {written!r} read as {key} ({hgnc} is an HGNC name of {key_symbol(key) or key})"
                )
            return Wanted(slot, written, key, key_symbol(key), key_sign(key), "exact")
        candidates = [c for c in self.view.resolve(written, "any", limit=8) if c.key_type == "perturbagen"]
        genes = self._hgnc_symbols(written)
        if any(c.alias is not None for c in candidates) and len(genes) > 1:
            # HGNC names of more than one gene ("PD-1": PDCD1, and SNCA once squashed) say nothing.
            candidates = [c for c in candidates if c.alias is None]
            if len(genes) > 1:
                notes.append(
                    f"{where} {written!r} is an HGNC name of more than one gene ({', '.join(sorted(genes))}) "
                    "and is read as none of them; name the gene, or the agent by its own name"
                )
        strong = [c for c in candidates if c.via in _STRONG]
        preferred = [c for c in strong if c.kind != "gene"] or strong
        if preferred and not (_ANTIBODY_WORDS.search(written) and preferred[0].alias is not None):
            chosen = preferred[0]
            if chosen.alias is not None:
                notes.append(
                    f"{where} {written!r} read as {chosen.key} "
                    f"({chosen.alias} is a name of {key_symbol(chosen.key) or chosen.key})"
                )
            return Wanted(slot, written, chosen.key, key_symbol(chosen.key), key_sign(chosen.key), chosen.via)
        has_words = _LOF_PREFIX.match(written.strip()) is not None or any(
            word.lower().strip("().,") in (*_ACTION_LOF, *_ACTION_GOF, *_ACTION_MUT)
            or _MUTATION_CODE.match(word)
            for word in written.split()[1:]
        )
        if has_words:
            gene = self._wanted_gene("agents", written, notes, where)
            if gene is not None:
                return gene
        # The best of the longer names of the atlas that start with the name or hold its words is a
        # guess when it holds the name as whole words (`_guess_holds`): matched on, and no match of it is
        # close. When the best does not, the name is ambiguous ("anti-PD": anti-PD-1 or anti-PD-L1), and
        # a disease model is taken from its own name only. A name that is only digits, a Greek letter or
        # one letter ("2", "β") is a guess for nothing. What the records that mention the name carry
        # (View.resolve's text guesses) is never a key. A name that is not read as any key is
        # unresolved, and the keys it may mean are named, each by a name that reads as it exactly.
        agents = [c for c in candidates if c.kind in (*AGENT_KINDS, BACKGROUND_KIND)]
        best = next((c for c in agents if c.via in _GUESS_VIAS), None)
        if best is not None and best.kind != BACKGROUND_KIND and not part and not _FRAGMENT.match(written):
            name = self._guess_name(written, best)
            if name is not None:
                notes.append(
                    f"{where} {written!r} read as {best.key}, a guess (the atlas name {name!r} holds it)"
                )
                return Wanted(slot, written, best.key, key_symbol(best.key), key_sign(best.key), "guess")
        named = list(dict.fromkeys(candidate.key for candidate in agents))[:_CANDIDATES_NAMED]
        if named:
            notes.append(
                f"{where} {written!r} is no name of the atlas and is not matched on; the keys that longer "
                f"names or the records that mention it point to: {', '.join(self._named(named))}. Write "
                "one of these names as the agent to match on it"
            )
        return None

    def _guess_name(self, written: str, candidate: Candidate) -> str | None:
        """The name of the atlas that lets a candidate of View.resolve's looser matches stand for
        `written` as a guess (`_guess_holds`), or None."""
        for alias in self.store.alias_lookup(written, candidate.via, key_type="perturbagen", limit=500):
            if alias.key == candidate.key and _guess_holds(written, alias.name):
                return alias.name
        return None

    def _wanted_agents(
        self, slot: str, written: str, notes: list[str], where: str
    ) -> tuple[list[Wanted], list[str]]:
        """(what an agent's name resolves to, the names left unresolved). A name that is read exactly as a
        whole is never split. One that writes a combination ("LPS+IFNg", "IL-4/13") is read as its parts
        when one of them resolves; each part that does not is unresolved. A blockade or an antibody of
        several targets ("PD-1/PD-L1 blockade") is no combination: it is read whole."""
        # A blockade of several targets ("PD-1/PD-L1 blockade", "IL-4/IL-13 blockade"); a target read as
        # an agent that no antibody is against ("LPS" of "LPS/PD-1 antibody") makes it a combination.
        targets = [
            target.strip() for target in re.split(r"\s*/\s*", _ANTIBODY_WORDS.sub(" ", written).strip())
        ]
        several_targets = (
            _ANTIBODY_WORDS.search(written) is not None
            and "/" in written
            and not written.lower().startswith("anti")
            and _T_ACTIVATION.search(written) is None
            and not any(
                (exact := self._exact_agent(target, defined=False)) is not None
                and not exact[0].startswith(("biologic|", "gene|"))
                for target in targets[:-1]
            )
        )
        if self._exact_agent(written) is None and not several_targets:
            parts = _agent_parts(written)
            if len(parts) > 1:
                said: list[str] = []
                found = [
                    (part, self._wanted_agent(slot, part, said, where, part=True, stem=stem))
                    for part, stem in parts
                ]
                if any(item is not None for _, item in found):
                    notes.append(
                        f"{where} {written!r} read as {len(parts)} agents: "
                        f"{', '.join(repr(part) for part, _ in parts)}"
                    )
                    notes.extend(said)
                    return [item for _, item in found if item is not None], [
                        part for part, item in found if item is None
                    ]
        found_one = self._wanted_agent(slot, written, notes, where)
        if found_one is None and several_targets:
            keys = [
                exact[0]
                for target in targets
                if (exact := self._exact_agent(f"anti-{target.strip().removeprefix('anti-')}", defined=False))
            ]
            if keys:
                notes.append(
                    f"{where} {written!r} names more than one target and is not matched on; one antibody "
                    f"each: {', '.join(self._named(dict.fromkeys(keys)))}"
                )
        return ([found_one], []) if found_one is not None else ([], [written])

    def resolve(self, proposal: Proposal) -> Resolved:
        """Resolve every name of a proposal against the visible index."""
        notes: list[str] = []
        unresolved: list[str] = []
        wanted: list[Wanted] = []
        background: set[str] = set()
        for slot in ("agents", "knockdown", "overexpress", "mutate"):
            for place, written in enumerate(getattr(proposal, slot)):
                where = f"{slot}[{place}]"
                if slot == "agents":
                    found, missed = self._wanted_agents(slot, written, notes, where)
                else:
                    gene = self._wanted_gene(slot, written, notes, where)
                    found, missed = ([gene], []) if gene is not None else ([], [written])
                wanted.extend(found)
                unresolved.extend(missed)
        for place, written in enumerate(proposal.background):
            found, missed = self._wanted_agents("background", written, notes, f"background[{place}]")
            unresolved.extend([*missed, *(item.written for item in found if item.key is None)])
            background.update(item.key for item in found if item.key is not None)
        keys = {item.key for item in wanted if item.key is not None}
        model_keys = {key for key in keys if _is_background(key)}
        if model_keys and keys - model_keys:
            for key in sorted(model_keys):
                notes.append(f"{key} is a disease model: matched as background, not as the perturbation")
            background |= model_keys
            keys -= model_keys
        keys -= background
        cell = self._cell(proposal, notes)
        if proposal.cell and cell is not None and cell.step == 0:
            unresolved.append(proposal.cell)
        # A carrier key named beside another perturbation is background, as on a record; named alone (or
        # with other carriers only), it is what is asked.
        lineage = cell.lineage if cell is not None else None
        words = " ".join([proposal.cell or "", *proposal.agents])
        t_cells = True if _names_t_cells(words) else (False if _OTHER_LYMPHOCYTES.search(words) else None)
        carried = {
            key for key in keys if _is_carrier(key, self.carriers, lineage, keys | background, t_cells)
        }
        if carried and (keys - carried or any(item.key is None for item in wanted)):
            for key in sorted(carried):
                notes.append(
                    f"{key} is a carrier (it says how the cells were kept): matched as background, not as "
                    "the perturbation"
                )
            background |= carried
            keys -= carried
        guessed = sorted({item.key for item in wanted if item.how == "guess" and item.key in keys})
        if guessed:
            said = "is a guess" if len(guessed) == 1 else "are guesses"
            notes.append(f"{', '.join(guessed)} {said}: no match is close")
        symbols: dict[str, int] = {}
        for item in wanted:
            if item.symbol is not None and (item.key is None or item.key in keys):
                symbols.setdefault(item.symbol, item.sign)
        names = " + ".join(
            dict.fromkeys(item.phrase for item in wanted if item.key in keys or item.key is None)
        )
        readouts = tuple(self._readout(written) for written in proposal.readouts)
        return Resolved(
            proposal=proposal,
            wanted=tuple(wanted),
            keys=frozenset(keys),
            symbols=dict(sorted(symbols.items())),
            background=frozenset(background),
            carriers=self.carriers,
            cell=cell,
            readouts=readouts,
            unresolved=tuple(dict.fromkeys(unresolved)),
            notes=tuple(notes),
            names=names,
        )

    # --- readouts ---------------------------------------------------------------------------------

    def _readout(self, written: str) -> Readout:
        """A readout as the oracle looks for it. "X1/2" names two members of a family: "pERK1/2" is
        phospho-ERK1 or phospho-ERK2, written as such, by the members' other symbols (MAPK3, MAPK1), or as
        "ERK" when that is a name of one of them (HGNC) or no member's gene is known. The family's name is
        matched as written only: "ERK5" and "STAT5" are other members, and "STAT" (an HGNC name of SOAT1)
        or "JAK" names none of these."""
        cache = self._index.readouts
        if written not in cache:
            readout = parse_readout(written, self._other_symbols(written))
            members = _MEMBERS.match(written.strip())
            if members is not None:
                variants = list(readout.variants)
                names = [f"{members['head']}{number}" for number in members["numbers"].split("/")]
                genes = {symbols[0] for name in names if (symbols := self._other_symbols(name))}
                for name in names:
                    for variant in parse_readout(name, self._other_symbols(name)).variants:
                        if variant and variant not in variants:
                            variants.append(variant)
                whole: set[tuple[str, ...]] = set()
                head = members["head"]
                bare = re.sub(r"^(?:p-?|phospho-)(?=[A-Za-z])", "", head)
                if _alnum(bare) >= 3 and (not genes or genes & set(self._head_genes(bare))):
                    # "ERK" of "ERK1/2", not "CD" of "CD3/28"
                    for variant in parse_readout(head).variants:
                        if variant and variant not in variants:
                            variants.append(variant)
                            whole.add(variant)
                readout = Readout(
                    written,
                    tuple(variants),
                    readout.symbol,
                    readout.phospho,
                    None,
                    tuple(_fold_text("".join(variant)) for variant in variants),
                    frozenset(whole),
                )
            cache[written] = readout
        return cache[written]

    def _head_genes(self, name: str) -> tuple[str, ...]:
        """The genes an HGNC name of a family names ("ERK": MAPK1, EPHB2; "JAK": none)."""
        return tuple(
            sorted(
                {
                    symbol
                    for kind_of_match in _STRONG
                    for alias in self.store.alias_lookup(name, kind_of_match, key_type="perturbagen")
                    if alias.source == "hgnc" and (symbol := key_symbol(alias.key)) is not None
                }
            )
        )

    def _other_symbols(self, written: str) -> tuple[str, ...]:
        """The gene a readout names, when it names exactly one, and that gene's other symbols that name no
        other key. Names only: no record is read."""
        probe = parse_readout(written)
        if not probe.symbol or len(probe.variants[0] if probe.variants else ()) != 1:
            return ()
        name = written.strip()
        if probe.phospho:
            name = probe.variants[0][0]
        genes: set[str] = set()
        for kind_of_match in _STRONG:
            for alias in self.store.alias_lookup(name, kind_of_match, key_type="perturbagen"):
                symbol = key_symbol(alias.key)
                if symbol and (alias.kind == "gene" or alias.key.startswith("biologic|")):
                    genes.add(symbol)
            if genes:
                break
        if len(genes) != 1:
            return ()
        (gene,) = genes
        others: list[str] = [gene]
        for key in _symbol_keys(gene)[:4]:
            for alias in self.store.aliases_of_key("perturbagen", key):
                other = alias.name
                if other in others or " " in other or not _SYMBOL_LIKE.match(other.replace(".", "")):
                    continue
                squashed = "".join(ch for ch in other if ch.isalnum())
                has_digit = any(ch.isdigit() for ch in squashed)
                if squashed.isdigit() or len(squashed) < 3:
                    continue
                if not has_digit and (len(squashed) < 4 or not any(ch.isupper() for ch in squashed)):
                    continue
                named = {key_symbol(row.key) for row in self.store.alias_lookup(other, "exact")}
                if named == {gene}:
                    others.append(other)
        return tuple(others)

    def _text_of(self, rid: int) -> tuple[str, list[Chunk]]:
        """The folded delta of an outcome the View returned to this trial, and its chunks."""
        found = self._index.texts.get(rid)
        if found is None:
            delta = self._outcomes[rid].delta
            found = (_fold_text(delta), text_chunks(delta))
            if len(self._index.texts) < _MAX_TEXTS:
                self._index.texts[rid] = found
        return found

    def _reports(self, rid: int, readout: Readout) -> bool:
        folded, chunks = self._text_of(rid)
        if not any(form and form in folded for form in readout.folded):
            return False
        return readout_reported(readout, chunks)

    def _read_outcomes(self, rids: Sequence[int]) -> None:
        missing = [rid for rid in rids if rid not in self._outcomes]
        if missing:
            self._outcomes.update(self.view.outcomes(missing))

    # --- step 3: the cell -------------------------------------------------------------------------

    def _visible_types(self, tokens: frozenset[str]) -> dict[str, list[int]]:
        """cell type as written -> its visible experiments, for one token set of the vocabulary."""
        if tokens not in self._visible_eids:
            visible: dict[str, list[int]] = {}
            for written, eids in sorted(self._index.cell_types.get(tokens, {}).items()):
                seen = [experiment.eid for experiment in self.view.experiments(eids)]
                if seen:
                    visible[written] = seen
            self._visible_eids[tokens] = visible
        return self._visible_eids[tokens]

    def _types_of(self, eids: Sequence[int], share: float, *, visible: bool = False) -> list[frozenset[str]]:
        """The cell types that hold at least `share` of these experiments, most first: of those the View
        lets through, or of all of them when they are known to be `visible` (each is the experiment of a
        visible record)."""
        if visible:
            experiments = [self._index.experiments[eid] for eid in eids if eid in self._index.experiments]
        else:
            experiments = self.view.experiments(eids)
        counts = Counter(
            cell_tokens(experiment.cell_type) for experiment in experiments if experiment.cell_type
        )
        counts.pop(frozenset(), None)
        total = sum(counts.values())
        return [
            tokens
            for tokens in sorted(counts, key=lambda tokens: (-counts[tokens], sorted(tokens)))
            if counts[tokens] >= share * total
        ]

    def _cell_types(self, tokens: frozenset[str], *, loose: bool = True) -> list[frozenset[str]]:
        """Step 3: the cell types a cell's words name, best first: the same token set; then a cancer type
        with the same token set ("PDAC"); then the largest cell types whose words the text holds; then the
        largest cancer types likewise; then (with `loose`) the cell types that hold all the text's words
        (the three with the most visible experiments). Only cell types with a visible experiment count."""
        if not tokens:
            return []
        if self._visible_types(tokens):
            return [tokens]
        cancer = self._index.cancer_types.get(tokens)
        if cancer:
            found = self._types_of(cancer, _CANCER_SHARE)
            if found:
                return found
        held = [entry for entry in self._index.cell_types if entry <= tokens and self._visible_types(entry)]
        if held:
            largest = max(len(entry) for entry in held)
            return sorted((entry for entry in held if len(entry) == largest), key=sorted)
        held_cancer = [entry for entry in self._index.cancer_types if entry <= tokens]
        if held_cancer:
            largest = max(len(entry) for entry in held_cancer)
            eids = sorted(
                {
                    eid
                    for entry in held_cancer
                    if len(entry) == largest
                    for eid in self._index.cancer_types[entry]
                }
            )
            found = self._types_of(eids, _CANCER_SHARE)
            if found:
                return found
        if not loose:
            return []
        holding = []
        for entry in self._index.cell_types:
            if tokens <= entry:
                visible = self._visible_types(entry)
                if visible:
                    holding.append((-sum(len(eids) for eids in visible.values()), sorted(entry), entry))
        return [entry for *_, entry in sorted(holding)[:3]]

    def _type_names(self, types: Iterable[frozenset[str]]) -> tuple[str, ...]:
        names = []
        for tokens in types:
            visible = self._visible_types(tokens)
            if visible:
                names.append(max(visible, key=lambda written: (len(visible[written]), written)))
        return tuple(names)

    def _line_target(self, key: str, written: str) -> CellTarget:
        if key not in self._lines:
            # The experiments of the line's visible records, one per record.
            refs = self.view.refs_by_key("cell_line", key)
            records = [self._index.experiments[ref.eid] for ref in refs if ref.eid in self._index.experiments]
            types = self._types_of(sorted({ref.eid for ref in refs}), _LINE_TYPE_SHARE, visible=True)
            species = _majority(record.species_group for record in records)
            is_cancer = _majority(record.is_cancer for record in records)
            names = self._type_names(types[:1])
            self._lines[key] = CellTarget(
                written=written,
                step=1,
                phrase=_profile_phrase(key, species, names[0] if names else None, is_cancer),
                line_keys=frozenset({key}),
                line_names=tuple(dict.fromkeys([written, key])),
                cell_types=frozenset(types),
                cell_type_names=self._type_names(types),
                species=species,
                lineage=_majority(record.lineage for record in records),
                is_cancer=is_cancer,
            )
        return self._lines[key]

    def _line_alias(self, span: str) -> str | None:
        """Step 1: the cell-line key a span of the cell's text names, when a visible record holds it."""
        if len("".join(ch for ch in span if ch.isalnum())) < 2:
            return None
        for kind_of_match in _STRONG:
            keys = list(
                dict.fromkeys(
                    alias.key for alias in self.store.alias_lookup(span, kind_of_match, key_type="cell_line")
                )
            )
            visible = [key for key in keys if self.view.refs_by_key("cell_line", key)]
            if visible:
                return visible[0]
        if re.search(r"[A-Z0-9]s$", span):  # a plural of a name in capitals: "HESCs", "T HESCs"
            return self._line_alias(span[:-1])
        return None

    def _is_line_name(self, word: str) -> bool:
        """Whether a word is a cell-line name of the alias table as written (any holder)."""
        return bool(self.store.alias_lookup(word, "exact", key_type="cell_line", limit=1))

    def _agent_word(self, word: str) -> bool:
        """Whether a word of a cell's text is an agent's name ("IL-2", "H2O2"): read exactly as one, and no
        cell transferred as such."""
        exact = self._exact_agent(word, defined=False)
        return exact is not None and not exact[0].startswith("cell|")

    def _named_in_text(self, names: Sequence[str]) -> tuple[list[str], list[Record]]:
        """Step 2: the names written as a whole word in some visible record's context or perturbation text,
        and those records."""
        found_names: list[str] = []
        records: dict[int, Record] = {}
        for name in names:
            pattern = re.compile(
                words_pattern(tuple(word.lower() for word in _WORD.findall(name))), re.IGNORECASE
            )
            hits, _ = self.view.search_setup(name, limit=_LINE_SEARCH)
            naming = [
                record
                for record in self.view.records([hit.rid for hit in hits])
                if pattern.search(record.context) or pattern.search(record.pert_text)
            ]
            if naming:
                found_names.append(name)
                records.update((record.rid, record) for record in naming)
        return found_names, [records[rid] for rid in sorted(records)]

    def _cell(self, proposal: Proposal, notes: list[str]) -> CellTarget | None:
        species = proposal.species
        text = proposal.cell
        if text is None:
            return CellTarget(None, 0, None, species=species) if species else None
        words = _cell_words(text)
        if species is None:
            said = {_SPECIES_WORDS[word.lower()] for word in words if word.lower() in _SPECIES_WORDS}
            said |= {found for word in _cell_words(text, origin=True) if (found := _stem_species(word))}
            species = said.pop() if len(said) == 1 else None
        # 1. a cell-line name: the whole text, then its spans, longest and leftmost first. A name of
        # _SHORT_LINE letters and digits or fewer ("M1") is taken only when no longer span names a line,
        # and not at all when it is a state word next to other words of a cell ("M1 macrophages").
        spans = [
            (start, start + size)
            for size in range(len(words), 0, -1)
            for start in range(len(words) - size + 1)
        ]
        chosen: tuple[int, int, str, str] | None = None
        short: tuple[int, int, str, str] | None = None
        for start, end in spans:
            span = " ".join(words[start:end]).strip(".,;()")
            if not span or (not cell_tokens(span) and not any(ch.isdigit() for ch in span)):
                continue
            if _is_stem_cell_word(span, text):
                continue
            key = self._line_alias(span)
            if key is None:
                continue
            if _alnum(span) <= _SHORT_LINE:
                others = cell_tokens(" ".join(words[:start] + words[end:]))
                if short is None and not (_STATE_WORD.match(span) and others):
                    short = (start, end, span, key)
                continue
            chosen = (start, end, span, key)
            break
        chosen = chosen or short
        if chosen is not None:
            start, end, span, key = chosen
            target = self._line_target(key, span)
            # The rest of the text may name what the line was made into ("as neuron"); only a cell type
            # its words name, never a longer one that holds them ("activated" is no "activated B cell").
            rest = cell_tokens(" ".join(words[:start] + words[end:]))
            extra = (
                [tokens for tokens in self._cell_types(rest, loose=False) if tokens not in target.cell_types]
                if rest
                else []
            )
            if extra:
                names = self._type_names(extra)
                target = CellTarget(
                    written=text,
                    step=1,
                    phrase=f"{target.phrase} as {' / '.join(names)}",
                    line_keys=target.line_keys,
                    line_names=target.line_names,
                    cell_types=target.cell_types | frozenset(extra),
                    cell_type_names=target.cell_type_names + names,
                    species=target.species,
                    lineage=target.lineage,
                    is_cancer=target.is_cancer,
                )
            return self._with_species(target, species)
        # 2. a line name (a word of letters and digits: "U373") written as a whole word in a visible
        # record. A word of letters alone ("PDAC", "HeLa") is a cell type or cancer type, or step 1's.
        line_like = [
            word
            for word in _line_like(words, self._is_line_name)
            if not _is_stem_cell_word(word, text) and not self._agent_word(word)
        ]
        if line_like:
            names, naming = self._named_in_text(line_like)
            if naming:
                types = self._types_of(
                    sorted({record.eid for record in naming}), _LINE_TYPE_SHARE, visible=True
                )
                type_names = self._type_names(types)
                majority_species = _majority(record.species_group for record in naming)
                is_cancer = _majority(record.is_cancer for record in naming)
                profile = _profile_phrase(
                    "", majority_species, type_names[0] if type_names else None, is_cancer
                )
                target = CellTarget(
                    written=text,
                    step=2,
                    phrase=f"{' / '.join(names)} (named in text{'; ' + profile[2:-1] if profile else ''})",
                    line_names=tuple(names),
                    cell_types=frozenset(types),
                    cell_type_names=type_names,
                    species=majority_species,
                    lineage=_majority(record.lineage for record in naming),
                    is_cancer=is_cancer,
                )
                return self._with_species(target, species)
        # 3. the cell types its words name: first an atlas type that names the stem cell a cell was
        # derived from ("iPSC-derived neuron"), else the type of what was derived, a stem-cell word as the
        # type it names.
        origin = cell_tokens(_typed_text(_cell_words(text, origin=True), text, stem=False))
        if origin and self._visible_types(origin):
            types = [origin]
        else:
            types = self._cell_types(cell_tokens(_typed_text(words, text)))
        if types:
            eids = [eid for tokens in types for eids in self._visible_types(tokens).values() for eid in eids]
            experiments = self.view.experiments(sorted(set(eids)))
            type_names = self._type_names(types)
            majority_species = _majority(experiment.species_group for experiment in experiments)
            is_cancer = _majority(experiment.is_cancer for experiment in experiments)
            target = CellTarget(
                written=text,
                step=3,
                phrase=_profile_phrase(" / ".join(type_names), species or majority_species, None, is_cancer),
                cell_types=frozenset(types),
                cell_type_names=type_names,
                species=majority_species,
                lineage=_majority(experiment.lineage for experiment in experiments),
                is_cancer=is_cancer,
            )
            return self._with_species(target, species)
        # 4. the majority profile of the visible records whose setup text holds its words ("cell" and
        # the other words of _CELL_GENERIC left out: they are in most records; a bare number, a single
        # letter, a roman numeral, a genotype or a short tag too: they say nothing of the cell, "7" and
        # "b" of "Zorblax-7b", "KO" of "Zorblax-7 KO"). Some visible record must hold every word kept:
        # a name no record holds is not made a profile by a word of a construct or a culture written
        # with it ("Zorblax-7 GFP", "Zorblax-7 spheroids"). Else the cell matched nothing.
        kept = sorted(
            word
            for word in cell_tokens(" ".join(words))
            if len(word) > 1
            and any(ch.isalpha() for ch in word)
            and (not _GENOTYPE_WORD.match(word) or _STATE_WORD.match(word))
        )
        # A stage or a marker beside other words says when or which part, not which cell ("E14.5" of
        # "E14.5 MEFs"); alone it is all there is ("M2").
        named = [word for word in kept if not _STATE_WORD.match(word)]
        kept = named or kept
        query = " ".join(kept)
        hits, _ = self.view.search_setup(query, limit=_LINE_SEARCH) if query else ([], 0)
        records = [
            record
            for record in self.view.records([hit.rid for hit in hits])
            if set(kept)
            <= cell_tokens(" ".join((record.context, record.pert_text, *record.perturbagen_keys)))
        ][:_PROFILE_SAMPLE]
        if records:
            lineage = _majority(record.lineage for record in records)
            is_cancer = _majority(record.is_cancer for record in records)
            majority_species = _majority(record.species_group for record in records)
            notes.append(
                f"cell {text!r} names no cell line or cell type of the atlas; read as {lineage} cells"
            )
            target = CellTarget(
                written=text,
                step=4,
                phrase=_profile_phrase(
                    f"{text} (read as {lineage})", species or majority_species, None, is_cancer
                ),
                species=majority_species,
                lineage=lineage,
                is_cancer=is_cancer,
            )
            return self._with_species(target, species)
        notes.append(f"cell {text!r} matched nothing in the atlas")
        return CellTarget(text, 0, None, species=species)

    @staticmethod
    def _with_species(target: CellTarget, species: str | None) -> CellTarget:
        if species is None or species == target.species:
            return target
        return CellTarget(
            written=target.written,
            step=target.step,
            phrase=target.phrase,
            line_keys=target.line_keys,
            line_names=target.line_names,
            cell_types=target.cell_types,
            cell_type_names=target.cell_type_names,
            species=species,
            lineage=target.lineage,
            is_cancer=target.is_cancer,
        )

    # --- grades -----------------------------------------------------------------------------------

    def _cell_grade(
        self,
        target: CellTarget | None,
        record: Record,
        experiment: Experiment,
        patterns: list[re.Pattern[str]],
    ) -> str | None:
        if target is None:
            return None
        if target.line_keys and (
            record.cell_line_key in target.line_keys or target.line_keys & set(record.cell_line_keys)
        ):
            return "same_line"
        if patterns and any(
            pattern.search(record.context) or pattern.search(record.pert_text) for pattern in patterns
        ):
            return "named_in_text"
        if target.cell_types and (
            cell_tokens(experiment.cell_type) in target.cell_types
            or _context_cell_type(record.context_key) in target.cell_types
        ):
            return "same_cell_type"
        if (
            target.lineage
            and record.lineage == target.lineage
            and (target.is_cancer is None or record.is_cancer == target.is_cancer)
        ):
            return "same_lineage"
        if target.species and record.species_group == target.species:
            return "same_species"
        return "other"

    def _perturbation_grade(
        self, resolved: Resolved, record: Record
    ) -> tuple[str, list[str], list[str], list[str], str | None]:
        """(grade, extra, missing, background carriers, direction) of a record against the proposal.
        A disease_state key the proposal asks for (when it is all it asks) is matched on; any other is
        background."""
        carried = set(record.perturbagen_keys)
        listed = sorted(
            key
            for key in carried
            if key not in resolved.keys
            and _is_carrier(
                key,
                resolved.carriers,
                record.lineage,
                carried,
                _record_t_cells(record) if key in _CARRIER_ONLY_IN else None,
            )
        )
        core = {
            key
            for key in carried
            if key in resolved.keys
            or not (_is_background(key) or key in resolved.background or key in listed)
        }
        wanted = set(resolved.keys)
        shared = wanted & core
        if wanted and core == wanted:
            return "same", [], [], listed, None
        if wanted and wanted <= core:
            return "contains", sorted(core - wanted), [], listed, None
        if shared:
            return "partial", sorted(core - wanted), sorted(wanted - core), listed, None
        signs: list[int] = []
        for key in sorted(core):
            symbol = key_symbol(key)
            if symbol is not None and symbol in resolved.symbols:
                signs.append(resolved.symbols[symbol] * key_sign(key))
        if not signs:
            return "none", sorted(core), sorted(wanted), listed, None
        if all(sign > 0 for sign in signs):
            direction = "same"
        elif all(sign < 0 for sign in signs):
            direction = "opposite"
        else:
            direction = "unclear"
        return "same_target", sorted(core), sorted(wanted), listed, direction

    @staticmethod
    def _label(
        perturbation: str | None, direction: str | None, cell: str | None, *, guessed: bool = False
    ) -> str:
        """The label of a graded record (plan section 4.1, step 6). A cell grade of None (no cell and no
        species asked) holds nothing back; same_species (only a species asked, or a cell that matched
        nothing) is below same_cell_type, as any other grade. `guessed`: a key of the proposal is a guess
        from a longer name of the atlas, so no match of it is close."""
        cell_ok = cell is None or _CELL_RANK[cell] <= _CELL_GOOD
        if perturbation is None:  # readout mode
            return "related" if cell_ok else "distant"
        if perturbation in ("same", "contains"):
            return "close" if cell_ok and not guessed else "related"
        if cell_ok and (perturbation == "partial" or (perturbation == "same_target" and direction == "same")):
            return "related"
        return "distant"

    # --- the pool and the match -------------------------------------------------------------------

    def _pool(self, resolved: Resolved) -> list[Ref]:
        keys = set(resolved.keys)
        for symbol in resolved.symbols:
            keys.update(_symbol_keys(symbol))
        found: dict[int, Ref] = {}
        for key in sorted(keys):
            for ref in self.view.refs_by_key("perturbagen", key):
                found.setdefault(ref.rid, ref)
        return [found[rid] for rid in sorted(found)]

    def _readout_pool(self, resolved: Resolved) -> tuple[list[int], bool]:
        target = resolved.cell
        capped = False
        found: set[int] = set()
        filters: list[Filters | None] = []
        if target is not None:
            filters += [Filters(cell_line_key=key) for key in sorted(target.line_keys)]
            if target.lineage:
                filters.append(Filters(lineage=target.lineage))
        filters.append(None)
        for readout in resolved.readouts:
            # The readout as written and each of its forms (the phosphorylation prefix taken off, its
            # gene's other symbols): the text search finds what is written, and `readout_reported`,
            # applied to the pool afterwards, decides what counts.
            # A symbol is also asked as texts write it with its Greek letter ("IL1B": "IL-1β"), which a
            # full-text search does not find for the Latin letter.
            forms = [" ".join(form) for form in readout.variants if form]
            queries = dict.fromkeys(
                [readout.written, *forms, *(other for form in forms for other in _greek_spellings(form))]
            )
            for query in queries:
                for where in filters:
                    hits = self.view.search_outcomes(query, where, limit=_READOUT_FETCH)
                    capped = capped or len(hits) >= _READOUT_FETCH
                    found.update(hit.rid for hit in hits)
        return sorted(found), capped

    def ranked(self, resolved: Resolved) -> list[Match]:
        """Every graded record of the pool, best first (the one-per-paper rule not applied)."""
        return self._ranked(resolved)[0]

    def _ranked(self, resolved: Resolved) -> tuple[list[Match], bool]:
        """(the graded pool, best first; whether a read was capped)."""
        if resolved.readout_mode:
            if not resolved.readouts:
                return [], False
            rids, capped = self._readout_pool(resolved)
        else:
            rids = [ref.rid for ref in self._pool(resolved)]
            capped = False
        records = self.view.records(rids)
        # The experiment of a visible record is visible: its row is the index's.
        experiments = {record.eid: self._index.experiments[record.eid] for record in records}
        target = resolved.cell
        patterns = [
            re.compile(words_pattern(tuple(word.lower() for word in _WORD.findall(name))), re.IGNORECASE)
            for name in (target.line_names if target is not None else ())
            if _WORD.findall(name)
        ]
        guessed = any(item.how == "guess" and item.key in resolved.keys for item in resolved.wanted)
        graded: list[Match] = []
        for record in records:
            experiment = experiments.get(record.eid)
            if experiment is None:
                continue
            if resolved.readout_mode:
                perturbation, extra, missing, listed, direction = None, [], [], [], None
            else:
                perturbation, extra, missing, listed, direction = self._perturbation_grade(resolved, record)
                if perturbation == "none":
                    continue
            cell = self._cell_grade(target, record, experiment, patterns)
            setting = None
            if resolved.proposal.setting:
                setting = "same" if record.setting == resolved.proposal.setting else "differs"
            graded.append(
                Match(
                    record=record,
                    experiment=experiment,
                    label=self._label(perturbation, direction, cell, guessed=guessed),
                    perturbation=perturbation,
                    extra=extra,
                    missing=missing,
                    background=listed,
                    direction=direction,
                    cell=cell,
                    setting=setting,
                    readouts={},
                    differs=[],
                )
            )

        def before_readouts(item: Match) -> tuple:
            return (
                LABELS.index(item.label),
                _PERTURBATION_RANK.get((item.perturbation, item.direction), 0) if item.perturbation else 0,
                _CELL_RANK[item.cell] if item.cell else 0,
                item.setting == "differs",
                item.rid,
            )

        graded.sort(key=before_readouts)
        if resolved.readouts:
            read = graded[:OUTCOME_READ_CAP]
            capped = capped or len(graded) > OUTCOME_READ_CAP
            self._read_outcomes([item.rid for item in read])
            for item in graded:
                if item.rid in self._outcomes:
                    item.readouts = {
                        readout.written: "reported" if self._reports(item.rid, readout) else "not_reported"
                        for readout in resolved.readouts
                    }
                else:
                    item.readouts = {readout.written: "not_reported" for readout in resolved.readouts}
            if resolved.readout_mode:
                graded = [item for item in graded if "reported" in item.readouts.values()]
                if target is not None and target.step:
                    near = [
                        item
                        for item in graded
                        if item.cell is not None and _CELL_RANK[item.cell] <= _CELL_RANK["same_lineage"]
                    ]
                    graded = near or graded

        def rank(item: Match) -> tuple:
            reported = sum(value == "reported" for value in item.readouts.values())
            confidence = _CONFIDENCE_RANK.get(item.record.experiment_confidence, len(_CONFIDENCE_RANK))
            head = before_readouts(item)
            return (*head[:-1], -reported, confidence, item.rid)

        graded.sort(key=rank)
        return graded, capped

    def match(self, resolved: Resolved, k: int | None = None) -> MatchResult:
        """The best k visible records for a resolved proposal (one per paper), the pool counts and what had
        to give."""
        k = self.settings.k if k is None else k
        if resolved.readout_mode and not resolved.readouts:
            return MatchResult([], {"records": 0, "papers": 0}, self._relaxed_empty(resolved))
        graded, capped = self._ranked(resolved)
        matches: list[Match] = []
        papers: set[int] = set()
        for item in graded:
            if item.pid in papers:
                continue
            papers.add(item.pid)
            matches.append(item)
            if len(matches) == k:
                break
        self._read_outcomes([item.rid for item in matches])
        for item in matches:
            item.outcome = self._outcomes.get(item.rid)
            item.differs = self._differs(resolved, item)
        pool: dict[str, Any] = {"records": len(graded), "papers": len({item.pid for item in graded})}
        if resolved.readouts:
            pool["readout_reported"] = {
                readout.written: sum(item.readouts.get(readout.written) == "reported" for item in graded)
                for readout in resolved.readouts
            }
        if capped:
            pool["capped"] = True
        return MatchResult(matches, pool, self._relaxed(resolved, graded))

    # --- what had to give, and how a match differs ------------------------------------------------

    def _relaxed_empty(self, resolved: Resolved) -> list[str]:
        if resolved.unresolved:
            return [f"perturbation: nothing in the atlas matched {', '.join(resolved.unresolved)}"]
        return []

    def _relaxed(self, resolved: Resolved, graded: list[Match]) -> list[str]:
        relaxed: list[str] = []
        names = resolved.names or "such"
        if resolved.readout_mode:
            asked = " or ".join(readout.written for readout in resolved.readouts)
            if not graded:
                return [
                    f"readout: no visible record reports {readout.written}" for readout in resolved.readouts
                ]
            target = resolved.cell
            if (
                target is not None
                and target.phrase
                and not any(item.cell is not None and _CELL_RANK[item.cell] <= _CELL_GOOD for item in graded)
            ):
                relaxed.append(f"cell: no visible record reporting {asked} in {self._cell_words(target)}")
            elif target is not None and not target.step:
                relaxed.append(self._no_cell_line(target, graded, f"record reporting {asked}"))
            for readout in resolved.readouts:
                if not any(item.readouts.get(readout.written) == "reported" for item in graded):
                    relaxed.append(f"readout: no visible record reports {readout.written}")
            return relaxed
        if not graded:
            return self._relaxed_empty(resolved) or [f"perturbation: no visible record has {names}"]
        tier = [item for item in graded if item.perturbation in ("same", "contains")]
        if not tier:
            if resolved.keys:
                relaxed.append(f"perturbation: no visible record has {names} together")
            else:
                relaxed.append(f"perturbation: no visible record has {names}; matched by target only")
            tier = graded
        target = resolved.cell
        if (
            target is not None
            and target.phrase
            and not any(item.cell is not None and _CELL_RANK[item.cell] <= _CELL_GOOD for item in tier)
        ):
            relaxed.append(f"cell: no visible {names} record in {self._cell_words(target)}")
        elif target is not None and not target.step:
            relaxed.append(self._no_cell_line(target, graded, f"{names} record"))
        for readout in resolved.readouts:
            if not any(item.readouts.get(readout.written) == "reported" for item in tier):
                relaxed.append(f"readout: no visible {names} record reports {readout.written}")
        return relaxed

    @staticmethod
    def _no_cell_line(target: CellTarget, graded: Sequence[Match], what: str) -> str:
        """What gave when no cell was resolved (only a species was asked, or the cell matched nothing): no
        match is close by the cell, and the pool (`graded`, records of `what`) is graded by species only;
        when no record of the pool is of that species, it says so. It never says the matches are all of
        the species: a match of another species may be shown beside them."""
        said = (
            "cell: no cell was asked" if target.written is None else f"cell: {target.written} matched nothing"
        )
        if not target.species:
            return said
        if any(item.cell == "same_species" for item in graded):
            return f"{said}; matched by species only"
        return f"{said}; no visible {what} is {target.species}"

    @staticmethod
    def _cell_words(target: CellTarget) -> str:
        """The cell as a relaxed line names it: "ASPC1 or another pancreatic ductal adenocarcinoma cell"."""
        lines = sorted(target.line_keys) or list(target.line_names)
        types = list(target.cell_type_names)
        if lines and types:
            return f"{' / '.join(lines)} or another {' / '.join(types)}"
        if lines:
            return " / ".join(lines)
        if types:
            return " / ".join(types)
        return f"{target.lineage} cells" if target.lineage else (target.written or "that cell")

    def _differs(self, resolved: Resolved, item: Match) -> list[str]:
        differs: list[str] = []
        if item.perturbation == "same_target":
            hit = [key for key in item.extra if key_symbol(key) in resolved.symbols]
            differs.append(
                f"acts on {', '.join(sorted({key_symbol(key) or key for key in hit}))} another way: "
                f"{', '.join(hit)}"
            )
            rest = [key for key in item.extra if key not in hit]
            if rest:
                differs.append(f"adds {', '.join(rest)}")
        elif item.extra:
            differs.append(f"adds {', '.join(item.extra)}")
        if item.missing and item.perturbation != "same_target":
            differs.append(f"lacks {', '.join(item.missing)}")
        target = resolved.cell
        experiment = item.experiment
        if target is not None and item.cell not in (None, "same_line", "named_in_text") and target.step:
            described = experiment.cell_line or experiment.cell_type
            if experiment.cancer_type and experiment.cancer_type.lower() not in described.lower():
                described = f"{described}, {experiment.cancer_type}"
            differs.append(f"cell: {described}")
        if target is not None and target.species and item.record.species_group != target.species:
            differs.append(f"species: {item.record.species_group}")
        if item.setting == "differs":
            differs.append(f"setting: {item.record.setting}")
        return differs
