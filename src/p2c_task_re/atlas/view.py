"""The View: the one gate between an atlas index and what a solver may see of it for one question.

    store = AtlasStore.open(profile.index)
    view = View(store, profile, TaskRef(task_id="t-012", paper_id="2026.02.17.000004"))
    view = View.open(profile, task)             # the same, and it checks the profile's pinned index_id
    hits, n_matching = view.search_setup("ZX-17 in ALPHA-1 cells", limit=8)
    view.outcomes([hit.rid for hit in hits])    # the only way an outcome leaves the View (with
    view.search_outcomes("marker M3 down")      # this one); both raise OutcomesHidden when hidden

Every read the actions make (atlas/tools.py) goes through a View; nothing else holds the store. The View
works out once, when it is made, which records the question may not see (`leakage.rules` of the profile):

    source_paper                 every record of the paper the question was written from
    dated_on_or_after_question   every record of a paper dated on or after that paper
    blocklist                    the row_ids a JSON file lists for the task, and every experiment that
                                 one of those records ends in, with all its records

and then guarantees:

1. A hidden record is never returned, and neither is an experiment or a paper all of whose records are
   hidden; every count (matches, arms, experiments of a paper, records of a key) is taken after hiding.
2. A hidden thing and a thing that does not exist look the same: the reader returns None or leaves it out.
3. What happened in a record (`delta`, `ending_cell_state`, `end_text`, and the link to the experiment
   that starts from the end state) leaves the View through `outcomes()` and `search_outcomes()` and
   through nothing else. (`outcome_term()` reads how many visible outcomes hold each piece of a query,
   to say which of them a search is about; it returns a piece of the query, nothing of a record.)
4. `audit()` counts how much of a result belongs to the question's own paper, whether or not a rule hides
   that paper. It is for the run's log and is never shown to the solver.

END STATES THAT ARE EXPERIMENTS. Guarantee 3 is about a record's own outcome fields. For one record in six
the end state is also the starting state of another experiment of the same paper, and that experiment's
`state_name` and `state_text` are the record's end state and its description word for word. They are setup
of that experiment: search and inspect show them, uncharged, also under `outcomes: hidden`. So:

- `outcomes: hidden` alone is not outcome-blind for those records. `leakage.end_state_experiments: hide`
  hides every experiment that some record ends in, with all its records, whatever the outcome mode.
- The blocklist rule hides the experiments its records end in (one step: what the records of such an
  experiment end in is not followed). A visible record that ends in the same state still shows that
  state through `outcomes()`.
- With outcomes revealable and the experiments shown, reading such an experiment is not charged a reveal;
  `audit()` counts it for the question's own paper: `own_paper_end_states` when its state was shown in
  full, `own_paper_end_states_named` whenever a result named it (its name is the end state's name).

Which experiments are end states is read from the store's two link readers (`end_links`,
`end_state_eids`) when the View is made, for the hidden set and the audit, and by nothing an action calls.

NAMES. `resolve()` matches a name against the alias table of the whole index, hidden papers included: a
name that only hidden records use still finds its key when a visible record carries that key. The keys,
the counts, the order within a kind of match and the names shown are taken over visible records only
(keys with the same visible count are listed by key).

OUTCOME SEARCH. `search_outcomes()` chooses the one term of a query that a record must hold by how many
outcomes hold each term. The count is always taken the same way: the VISIBLE records among those a search
of the term finds (`_holders`), whether the View hides anything or not, so that two profiles read the same
query the same way wherever no hidden record is concerned, and so that the choice, and with it what a
search returns, says nothing of the outcome text of a hidden record. (Counted over the whole index, a
query of a word from a hidden outcome and a rare visible word would tell, by which of the two it was read
as being about, whether hidden outcomes hold the first.) The counts stay inside the View: they decide
which term is searched and are never returned. The ranking score is another matter: it comes from the
statistics of the whole index, as for the setup search. Where the View compares words itself (does a
record write the words of a phrase next to each other, are two words of the query forms of one word) it
compares them as the index does, by stem: the stems come from SQLite's own stemmer run on a table in
memory (`index_stems`), from no index, so they say nothing of any record. The words that are never what
a search is about (GENERIC_OUTCOME_WORDS) are another matter: those are looked up as written.

A profile or task the rules cannot be applied to (an unknown rule, a rule that needs the task's paper id
when there is none, a blocklist without an entry for the task) raises LeakageError: the run stops rather
than go on with nothing hidden.

`TaskRef.paper_id` is the benchmark's paper id: the DOI suffix (e.g. "2026.02.17.000004"), not the atlas
uuid. `paper_key` says how two ids are compared: a trailing version ("...v2") and what a preprint server's
page link adds after it (".full", ".abstract", ".full.pdf") are ignored on both sides, and a full DOI or
DOI link is cut to its suffix. Every rule reads the task's paper id through it.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from p2c_task_re.atlas.build import _TEXT_INDEX, doi_parts
from p2c_task_re.atlas.config import AtlasProfile, ProfileError
from p2c_task_re.atlas.store import (
    FILTER_COLUMNS,
    GREEK_LETTERS,
    Alias,
    AtlasStore,
    Experiment,
    Filters,
    Hit,
    Outcome,
    Paper,
    Perturbagen,
    Record,
    Ref,
    greek_folds,
    query_tokens,
    squash,
)

EntityKind = Literal[
    "gene",
    "compound",
    "biologic",
    "cell_line",
    "microbial_product",
    "pathogen",
    "environmental",
    "diet",
    "cell",
    "disease_state",
    "other",
    "any",
]
# The kinds `resolve` knows: the perturbagen kinds of the index, a cell line, and "any".
ENTITY_KINDS: tuple[str, ...] = (
    "gene",
    "compound",
    "biologic",
    "cell_line",
    "microbial_product",
    "pathogen",
    "environmental",
    "diet",
    "cell",
    "disease_state",
    "other",
    "any",
)
ALIAS_MATCHES = ("exact", "squashed", "prefix", "token")  # the kinds of name match, best first
TEXT_MATCH = "text"  # `Candidate.via` of a key guessed from the setup text of records
_ALIAS_FETCH = 50  # names read per kind of match before hiding and de-duplication
_NAME_SAMPLE = 300  # visible records read to find the names a key goes by
# A name of the atlas itself found this way needs no guess beside it. An HGNC alias found this way does:
# a short abbreviation is often an alias of some gene and, in the records, the usual name of a compound.
_STRONG_MATCHES = ("exact", "squashed")
_TEXT_SAMPLE = 60  # best visible records holding every word of a name, read to guess its key
_TEXT_SHARE = 0.25  # a key is guessed from them when at least this share of their papers carries it
_TEXT_VOTES = 3  # ... and at least this many papers: one or two say nothing about what a name means
_TEXT_CANDIDATES = 3
# What may follow the DOI suffix in a preprint server's link: a version ("v2"), then the page.
_PAGE_TAIL = re.compile(r"(?:v\d+)?(?:\.full\.pdf(?:\+html)?|\.full-text|\.full|\.abstract)?$")
# The registrant prefix of a DOI ("10.1101/"), wherever it stands: after it comes the suffix.
_DOI_PREFIX = re.compile(r"(?<![0-9a-z.])10\.\d{4,9}/")
_WORD = re.compile(r"[^\W_]+")
# Words that say nothing about WHICH outcome a query is after: most outcomes hold some of them, and the
# rest are grammar. A record that matches an outcome query on these alone is filler. Used by
# `View.search_outcomes` only; setup search and name lookup keep them. The list is for what frequency
# cannot tell: a direction verb, a function word, a word of time or of how a thing was read out can be
# rare in outcome text ("had" is in under 1% of outcomes, "day" in 3.7%, "release" in 2%) and would pass
# for the specific word of a query: "migration day 7" was read as being about "day". Common nouns that
# are not listed (protein, proliferation) are told by their frequency, see `View.outcome_term`.
_DIRECTION_VERBS = (
    "increase",
    "decrease",
    "reduce",
    "elevate",
    "enhance",
    "raise",
    "lower",
    "induce",
    "suppress",
    "inhibit",
    "activate",
    "upregulate",
    "downregulate",
    "regulate",
    "change",
    "express",
    "gain",
    "abolish",
    "abrogate",
    "affect",
    "alter",
    "attenuate",
    "augment",
    "block",
    "boost",
    "cause",
    "diminish",
    "exhibit",
    "impair",
    "improve",
    "modulate",
    "observe",
    "prevent",
    "promote",
    "remain",
    "report",
    "rescue",
    "restore",
    "result",
    "stimulate",
    "treat",
    "trigger",
)
# How a thing was read out, and that something happened at all: staining, release, production, secretion.
_READOUT_VERBS = ("stain", "release", "produce", "secrete", "happen")
# fmt: off
_DIRECTION_WORDS = (
    "up", "down", "high", "higher", "low", "more", "less", "fewer", "no", "not", "unchanged", "reduction",
    "elevation", "enhancement", "induction", "suppression", "inhibition", "activation", "upregulation",
    "downregulation", "regulation", "expression", "loss", "lost", "level", "levels", "activity", "marker",
    "markers", "effect", "effects", "fold", "significantly", "cell", "cells", "state", "phenotype",
    # how much, and beside what
    "significant", "markedly", "strongly", "strong", "slightly", "modestly", "modest", "robustly", "robust",
    "greatly", "dramatically", "substantially", "partially", "partial", "completely", "complete", "highly",
    "greater", "highest", "lowest", "treatment", "untreated", "control", "controls", "compared", "relative",
    "versus", "vs", "baseline", "outcome", "outcomes", "led", "shown", "became", "become", "becomes",
    "rise", "rises", "rising", "rose", "risen", "fall", "falls", "falling", "fell", "fallen", "drop",
    "drops", "dropped", "dropping", "go", "goes", "going", "went", "gone", "double", "vehicle", "mock",
    # how it was counted
    "amount", "amounts", "abundance", "count", "counts", "fraction", "fractions", "frequency",
    "frequencies", "number", "numbers", "percent", "percentage", "percentages", "proportion", "proportions",
)
# English function words the store's stoplist keeps (it is short on purpose: a name can look like one).
_FUNCTION_WORDS = (
    "about", "above", "across", "after", "again", "against", "all", "also", "among", "any", "because",
    "been", "before", "being", "below", "between", "both", "but", "can", "could", "did", "do", "does",
    "due", "during", "each", "either", "had", "has", "have", "having", "how", "however", "if", "into",
    "its", "may", "might", "most", "much", "must", "neither", "nor", "only", "onto", "other", "others",
    "over", "per", "same", "should", "so", "some", "such", "than", "their", "then", "there", "these",
    "they", "this", "those", "through", "thus", "under", "upon", "very", "via", "what", "when", "where",
    "whereas", "which", "while", "who", "why", "will", "within", "without", "would",
)
# When, and the readout words that are no verb form. Every form that counts is written out here, and a
# word of a query is looked up as it is written, lower-cased. (Looked up by the index's stem, "position"
# was a form of "positive", "product" of "production", "dependence" of "dependent" and the name "DAI" a
# form of "day".) "secretory" is not listed: a secretory phenotype and secretory cells are what an outcome
# is about.
_TIME_UNITS = (
    "day", "days", "hour", "hours", "hr", "hrs", "minute", "minutes", "min", "mins", "week", "weeks", "wk",
    "wks", "month", "months",
)
_TIME_AND_READOUT_WORDS = (
    *_TIME_UNITS, "daily", "hourly", "weekly", "monthly", "time", "times", "timed", "timing", "timings",
    "timepoint", "timepoints", "timecourse", "timecourses", "course", "courses", "earlier", "later",
    "onset", "onsets", "duration", "durations", "overnight", "production", "productions", "secretion",
    "secretions", "stainings", "immunostaining", "immunostainings", "treatments",
    "pretreated", "pretreatment", "pretreatments", "cotreated", "cotreatment", "assay", "assays", "rate",
    "rates", "vitro", "vivo", "dose", "doses", "dosed", "dosing", "dependent", "dependently", "depend",
    "depends", "depended", "depending", "assayed", "positive", "positives", "positively", "positivity",
    "negative", "negatives", "negatively", "negativity",
)
# What stands before a listed word ("pre-treated", "post-treatment", "co-treated", "non-treated"). Written
# in capitals these are names ("PrE", "PRE-084", "CO-treated"), see `_in_capitals`.
_HELPER_WORDS = ("pre", "post", "co", "non")
# fmt: on
# The hyphenated pieces of listed words that say when, how much or beside what, and nothing else. They
# are written out: "every part is a listed word" also held for "cell-cell", "activation-induced",
# "double-negative", "double-positive", "co-expression" and "high-frequency", which a search can be
# about. A hyphenated piece with a unit of time in it ("per-day", "day-7") needs no entry
# (`QueryPiece.generic`, `.filler`). An entry counts only while each of its words is a listed word.
_TREAT_FORMS = ("treat", "treated", "treating", "treatment", "treatments")
_HYPHENATED_FILLER = frozenset(
    {
        # when
        *((first, "dependent") for first in ("time", "dose")),
        *((first, "dependently") for first in ("time", "dose")),
        ("time", "course"),
        ("time", "courses"),
        ("over", "time"),
        ("post", "onset"),
        ("pre", "onset"),
        # beside what
        *((before, form) for before in (*_HELPER_WORDS, "vehicle", "mock") for form in _TREAT_FORMS),
        ("control", "treated"),
        *((kind, "control") for kind in ("positive", "negative", "vehicle", "untreated")),
        # how much
        *((size, "dose") for size in ("low", "high", "higher", "post", "pre", "per")),
        *((size, "level") for size in ("low", "high", "higher")),
        *(("fold", what) for what in ("change", "changes", "increase", "induction", "reduction")),
        *(("no", what) for what in ("effect", "change", "reduction")),
        ("non", "significant"),
        ("non", "significantly"),
    }
)


def _verb_forms(verb: str) -> set[str]:
    """increase -> increase, increases, increased, increasing."""
    stem = verb.removesuffix("e")
    return {verb, verb + ("es" if verb.endswith(("s", "sh")) else "s"), stem + "ed", stem + "ing"}


GENERIC_OUTCOME_WORDS = frozenset(_DIRECTION_WORDS).union(
    _FUNCTION_WORDS,
    _TIME_AND_READOUT_WORDS,
    _HELPER_WORDS,
    *map(_verb_forms, _DIRECTION_VERBS + _READOUT_VERBS),
)
# A query is cut into pieces at blanks and at "/", "," and ";" ("IL-6/IL-10" is two names). The three
# signs also end a stretch: a piece joins the word after it (`outcome_pieces`) only across a blank.
_STRETCH_BREAK = re.compile(r"[/,;]+")
_MAX_PIECE_WORDS = 4  # as the index: a name written in 2 to 4 parts is also filed as one word
# A number with a unit ("24h", "10μm", "2fold", "37c"): a dose or a time, never what an outcome is about.
_MEASURE = re.compile(
    r"\d+(?:h|hr|hrs|hours?|d|days?|min|mins|s|sec|wk|wks|weeks?|mo|months?|m|mm|cm|μm|µm|um|nm|pm|mg|μg|µg"
    r"|ug|ng|pg|g|kg|ml|μl|µl|ul|l|x|fold|gy|c|k|th|st|nd|rd)?"
)
# A unit of time of two letters or more with its number after it ("day7", "week2", "hr24"): a time point.
# One letter and a number is a name far more often than a time ("H19", "H1299", "D3"; "H3.3" is "h3", "3").
_TIME_POINT = re.compile(r"(?:days?|weeks?|wks?|months?|hours?|hrs?)\d+")
_GREEK_WORDS = frozenset(name for name, _, _ in GREEK_LETTERS)
# A term in more than this share of the outcomes is not taken for a name, however it is written. On the
# real index (44,523 outcomes) the terms above 5% that are written like names are "mRNA" (7.5%), "IL"
# (8.6%), "CD4" and "CD8" (5.4%, 5.3%), "WT" (5.2%) and single letters and digits: readouts and
# populations that stand beside what an outcome is about. The commonest markers stand at 3 to 5%
# ("TNF-α", "IL-6", "Ki-67" 3.5%; "IFN-γ" 4.2%; "ROS" 4.8%), and of the 100,705 terms of outcome text
# all but 126 are under the line.
_NAME_CEILING = 0.05
# Two words the query writes next to each other are one expression when the outcomes write them so: next
# to each other in at least this share of the outcomes that hold either word. On the real index that is
# "DNA damage" (40% of the outcomes with "DNA", 69% of those with "damage"), "cycle arrest" (24%, 40%),
# "oxidative stress" (32%, 35%), "colony formation", "membrane potential", "glucose uptake", "wound
# healing"; it is not two things a text lists ("migration invasion" 10%, "apoptosis proliferation" under
# 0.1%) nor a marker beside what was measured of it ("AKT phosphorylation", "collagen deposition" 10%).
_PHRASE_SHARE = 0.2
# Written in capitals, but a kind of molecule and no marker: what an outcome says of it is in the word
# after it ("DNA damage", "DNA methylation"), and the records that hold it some other way say another
# thing. A marker's other records mostly say the same ("cleaved PARP" for "PARP cleavage").
_NO_MARKER = frozenset({"dna", "rna"})
# The work of one search has a bound. Of the pairs of a query that could be one expression, the first
# _MAX_PAIRS are looked at (an ordinary query has one or two; counting one reads the outcomes that hold
# both words), and the outcomes are read _READ_AT_ONCE at a time, so that the reading stops when too
# few are left for the pair to be an expression.
_MAX_PAIRS = 8
_READ_AT_ONCE = 250

_STEMS: dict[str, tuple[str, ...]] = {}  # word -> what the index's tokenizer files it under
_MAX_STEMS = 200_000
_STEMMER = threading.local()  # one table in memory per thread, with the tokenizer of the index


def index_stems(words: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """word -> the stems an atlas index files it under: one for a word its tokenizer does not cut
    (("polar",) for "polarization" and for "polarized", ("treatment",) for "treatments"). Asked of
    SQLite itself, which holds the stemmer the index was built with (`build._TEXT_INDEX`), through a
    table of its own in memory: nothing of an index is read, and a word always has the same stems.
    The table is emptied whatever happens, and a call that raises (a word SQLite cannot take) leaves
    nothing behind: no row for the next call to read, no stem remembered."""
    stems: dict[str, tuple[str, ...]] = {}
    fresh: list[str] = []
    for word in dict.fromkeys(words):
        known = _STEMS.get(word)
        if known is None:
            fresh.append(word)
        else:
            stems[word] = known
    if fresh:
        table = getattr(_STEMMER, "table", None)
        if table is None:
            table = _STEMMER.table = sqlite3.connect(":memory:", isolation_level=None)
            table.execute(f"CREATE VIRTUAL TABLE word USING fts5(text, content = '', {_TEXT_INDEX})")
            table.execute("CREATE VIRTUAL TABLE stem USING fts5vocab(word, 'instance')")
        found: dict[int, list[str]] = {}
        try:
            table.executemany("INSERT INTO word(rowid, text) VALUES (?, ?)", enumerate(fresh, 1))
            for place, stem in table.execute("SELECT doc, term FROM stem ORDER BY doc, offset"):
                found.setdefault(place, []).append(stem)
        finally:
            table.execute("INSERT INTO word(word) VALUES ('delete-all')")
        # Only now, when every word of the call was read: a call that raised stores nothing.
        if len(_STEMS) > _MAX_STEMS:
            _STEMS.clear()
        for place, word in enumerate(fresh, 1):
            stems[word] = _STEMS[word] = tuple(found.get(place, ()))
    return stems


def _in_capitals(part: str) -> bool:
    """True for a part of a piece that is written the way a name is and not the way a word is: two
    characters or more and no small letter ("VS", "PRE", "NO", "HR", "DAI", "D3"), or a capital after
    its first character ("PrE", "hRS7"). "Day", "Time" and "7" are not."""
    return (
        len(part) >= 2
        and any(ch.isalpha() for ch in part)
        and (not any(ch.islower() for ch in part) or any(ch.isupper() for ch in part[1:]))
    )


def _part_kind(written: str, word: str, shouted: bool) -> str | None:
    """What one part of a hyphenated piece is, when it is nothing a search can be about: "count" (a
    number, a number with its unit: "7", "24h"), "unit" (a listed word of time: "day", "wks"), "point"
    (a time point: "day7"), "word" (another listed word: "dependent", "pre", "cell"); else None. A
    listed word is looked up as written, lower-cased. A part written in capitals (`_in_capitals`) is
    no listed word and no time point, unless the whole query is in capitals (`shouted`): "VS-6063",
    "NO-producing", "HR-dependent" and "HRS-3" are names."""
    if _MEASURE.fullmatch(word) is not None:
        return "count"
    if not shouted and _in_capitals(written):
        return None
    if word in _TIME_UNITS:
        return "unit"
    if _TIME_POINT.fullmatch(word) is not None:
        return "point"
    return "word" if word in GENERIC_OUTCOME_WORDS else None


@dataclass(frozen=True, slots=True)
class QueryPiece:
    """One piece of an outcome query: what stands between two blanks (or "/", ",", ";"), as its words.
    A piece of 2 to 4 words is a name written in parts ("PD-L1", "TNF-α", "Ki-67") and is ONE term: it
    is searched under its one-word spelling, which the index files for every such name, and never as
    its separate words ("il" and "6" are each in 6 to 9% of outcomes).

        QueryPiece("PD-L1,", ("pd", "l1")).spellings == ("pdl1",)
        QueryPiece("TNF-α", ("tnf", "α")).spellings == ("tnfα", "tnfa", "tnfalpha")

    A `phrase` is the other kind of piece of more than one word: words the query writes with a blank
    between them and that are one term all the same, because the first is too short to be searched
    alone ("M2 polarization", "G1 arrest": `outcome_pieces`). A record holds it when its outcome writes
    the words next to each other; no one-word spelling is filed for it.

        QueryPiece("M2 polarization", ("m2", "polarization"), phrase=True).spellings == ("m2 polarization",)

    `alone` is set on a phrase that opens with a name the search is about ("PARP cleavage", "NLRP3
    inflammasome": `View.outcome_term`): the name as a piece of its own. The records that hold the
    phrase are listed first and those that hold the name some other way ("cleaved PARP") after them.

    `shouted` says that the whole query the piece is from is written in capitals, so that a capital
    tells no name from a word ("MIGRATION DAY-7"). It is no part of what a piece is: two pieces that
    differ in it alone are equal, and it is not printed.
    """

    written: str
    words: tuple[str, ...]  # lower-cased
    phrase: bool = False
    alone: QueryPiece | None = None
    shouted: bool = field(default=False, compare=False, repr=False)

    @property
    def joined(self) -> str:
        """The one-word spelling; of a phrase, its words with a blank between them."""
        return (" " if self.phrase else "").join(self.words)

    @property
    def spellings(self) -> tuple[str, ...]:
        """What the piece is searched under: the one-word spelling, and its other forms when it holds
        a Greek letter or ends in a spelled-out one (`greek_folds`). Of a phrase, the phrase: a
        spelling with a blank in it is words next to each other (`View._holders`)."""
        if self.phrase:
            return (self.joined,)
        return tuple(dict.fromkeys([self.joined, *greek_folds(self.joined)]))

    @property
    def _parts(self) -> list[str]:
        """The words of the piece as the query wrote them, capitals kept."""
        parts = _WORD.findall(self.written)
        return parts if len(parts) == len(self.words) else list(self.words)

    @property
    def _kinds(self) -> list[str | None]:
        return [
            _part_kind(part, word, self.shouted) for part, word in zip(self._parts, self.words, strict=True)
        ]

    @property
    def generic(self) -> bool:
        """True for a direction, readout, time or function word (GENERIC_OUTCOME_WORDS: looked up as
        written, in any case, "treatments", "Timing", "DAYS") and for a hyphenated piece every part of
        which is one, when it is written out in `_HYPHENATED_FILLER` ("time-dependent", "pre-treated",
        "dose-dependent", "fold-change", "non-significant") or has a unit of time in it ("per-day"). Any
        other hyphenated piece of listed words can be what a search is about ("cell-cell",
        "activation-induced", "double-negative").
        Not for what is written in capitals there (`_in_capitals`): a part of a hyphenated piece
        ("NO-producing", "HR-dependent") or one of "pre", "post", "co", "non", by itself or first
        ("PrE", "POST", "CO-treated")."""
        if self.phrase:
            return False
        kinds = self._kinds
        if self.joined in GENERIC_OUTCOME_WORDS and not (self.words[0] in _HELPER_WORDS and kinds[0] is None):
            return True
        return (
            len(self.words) > 1
            and all(kind in ("word", "unit") for kind in kinds)
            and ("unit" in kinds or self.words in _HYPHENATED_FILLER)
        )

    @property
    def filler(self) -> bool:
        """True for a piece that never tells by itself which outcome is meant: a `generic` piece, a bare
        number, a number with a unit, a word of 1 or 2 characters, a time point ("day7", "week2") and
        a hyphenated piece that has a unit of time or a time point in it and otherwise only listed
        words, numbers and measures ("day-7", "7-day", "week-2", "post-day-2"), or nothing but numbers
        and measures ("24-48h"). A number beside any other listed word is not: "16-cell", "3-positive",
        "VS-6063" and "PRE-084" can be what a search is about. Neither is one letter with a number
        ("H19", "D3", "H1299", "H3.3"), nor a part written in capitals (`_part_kind`)."""
        if self.generic or len(self.joined) <= 2 or _MEASURE.fullmatch(self.joined) is not None:
            return True
        if self.phrase:
            return False
        kinds = self._kinds
        if None in kinds:
            return False
        return "unit" in kinds or "point" in kinds or all(kind == "count" for kind in kinds)

    @property
    def named(self) -> bool:
        """True for a piece written the way a gene, a marker or a compound is: with a digit, a capital
        after its first letter, a Greek letter, or in parts one of which spells a Greek letter out
        ("IL6", "mTOR", "FOXP3", "TNF-α", "tnf-alpha"; not "Apoptosis", not "dose-dependent"). Never
        a phrase: "M2 polarization" and "DNA damage" say what happened, they do not name a marker."""
        core = "".join(ch for ch in self.written if ch.isalnum())
        return not self.phrase and (
            any(ch.isdigit() for ch in core)
            or any(ch.isupper() for ch in core[1:])
            or any(ch.isalpha() and not ch.isascii() for ch in core)
            or (len(self.words) > 1 and any(word in _GREEK_WORDS for word in self.words))
        )


def _runs(query: str) -> list[list[QueryPiece]]:
    """The pieces of an outcome query, in order, in runs: the pieces of a run stand next to each other
    in the query with only a blank between them. A run ends at "/", "," and ";", at a word that is
    left out (a stopword) and at a piece that is taken apart (more than 4 parts)."""
    kept = set(query_tokens(query))
    shouted = not any(ch.islower() for ch in query)  # all in capitals: a capital then marks no name
    runs: list[list[QueryPiece]] = []
    for stretch in _STRETCH_BREAK.split(query):
        run: list[QueryPiece] = []
        for written in stretch.split():
            words = tuple(word.lower() for word in _WORD.findall(written))
            if not any(word in kept for word in words) or len(words) > _MAX_PIECE_WORDS:
                runs += [
                    run,
                    *([QueryPiece(word, (word,), shouted=shouted)] for word in words if word in kept),
                ]
                run = []
                continue
            piece = QueryPiece(written, words, shouted=shouted)
            if run and _too_short_alone(run[-1]) and _plain_word(piece):
                run[-1] = QueryPiece(
                    f"{run[-1].written} {written}", run[-1].words + words, phrase=True, shouted=shouted
                )
            else:
                run.append(piece)
        runs.append(run)
    return [run for run in runs if run]


def _too_short_alone(piece: QueryPiece) -> bool:
    """True for one word of 2 characters, a letter and a digit: "M2", "G1", "S6", "3D"."""
    word = piece.joined
    return len(piece.words) == 1 and len(word) == 2 and not word.isdigit() and not word.isalpha()


def _plain_word(piece: QueryPiece) -> bool:
    """True for one word that can be a term and is not written like a name: "polarization", "arrest"."""
    return len(piece.words) == 1 and not piece.filler and not piece.named


def outcome_pieces(query: str) -> list[QueryPiece]:
    """The pieces of an outcome query, in order, each once. A stopword is left out as the search leaves
    it out (`query_tokens`); what is written in more than 4 parts is taken apart into its words.

    A piece of 2 characters that holds a digit and a letter ("M1", "M2", "G1", "S6") is too short to
    say by itself what an outcome is about, and the word after it would be searched without it ("M2
    polarization" as any polarization). So the two are ONE piece, a phrase (`QueryPiece.phrase`), when
    that word stands right after it across a blank and is a plain word: one word, not `filler`, not
    written like a name ("M2 markers", "M2 CD206" and "M1/M2" stay apart)."""
    pieces: dict[tuple[tuple[str, ...], bool], QueryPiece] = {}
    for run in _runs(query):
        for piece in run:
            pieces.setdefault((piece.words, piece.phrase), piece)
    return list(pieces.values())


def outcome_pairs(query: str) -> list[tuple[QueryPiece, QueryPiece]]:
    """The pairs of pieces of an outcome query that may be one expression ("DNA damage", "cycle
    arrest", "oxidative stress"), in order: two pieces next to each other across a blank, each one word
    that can be a term, the second a plain word (not written like a name: "CD80 CD86" and "phospho
    AKT" are two things). Two forms of one word ("tumor tumors", by the index's stem) are no pair: no
    outcome writes them as an expression, and every record that holds the one holds the other. Whether
    a pair IS one expression is for the outcomes to say (`View.outcome_term`)."""
    pairs = [
        (first, second)
        for run in _runs(query)
        for first, second in zip(run, run[1:], strict=False)
        if len(first.words) == 1 and not first.filler and _plain_word(second)
    ]
    stems = index_stems(word for pair in pairs for piece in pair for word in piece.words)
    return [
        (first, second)
        for first, second in pairs
        if not stems[first.joined] or stems[first.joined] != stems[second.joined]
    ]


def _all_words_query(pieces: list[QueryPiece]) -> str:
    """The query for the all-words pass: every piece as it was written, except that a piece written
    like a name, in parts one of which is a number or 1 or 2 characters long ("IL-6", "PD-L1",
    "c-Myc"), goes in as its one-word spelling. The search then asks for the name ("il6", which the
    index files for "IL-6", and the phrase "il 6"), not for "il" and "6" anywhere in the outcome. A
    compound of words ("T-cell", "dose-dependent") stays as written: the text mostly writes it apart."""

    def as_one_word(piece: QueryPiece) -> bool:
        short = any(len(word) <= 2 or word.isdigit() for word in piece.words)
        return len(piece.words) > 1 and not piece.phrase and piece.named and short

    return " ".join(piece.joined if as_one_word(piece) else piece.written for piece in pieces)


# A Greek letter in a query word, or a word that spells one out, as an outcome text may write it: the
# letter or its name, and inside a name also the Latin letter gene symbols use for it.
_GREEK_ALONE = {form: f"(?:{letter}|{name})" for name, letter, _ in GREEK_LETTERS for form in (name, letter)}
_GREEK_IN_NAME = {
    form: f"(?:{letter}|{name}|{latin})" for name, letter, latin in GREEK_LETTERS for form in (name, letter)
}
_IN_A_NAME = r"[^\w\s]*"  # what a text may put inside a name the query writes as one word: "-", "/", "."
# A Greek letter spelled out at the end of a word, before any final digits: "tnfalpha", "1beta", "tgfbeta1".
_SPELLED_LAST = re.compile(rf"(.*?)({'|'.join(name for name, _, _ in GREEK_LETTERS)})(\d*)")


def words_pattern(words: Sequence[str]) -> str:
    """A pattern for the words of one query piece where an outcome text writes them next to each other,
    with nothing or punctuation between them ("PD-L1", "PD L1" and "PDL1" for pd, l1), from the start of
    a word. The index matches word stems, so a last word of four or more letters is looked for by its
    start ("cells" finds "cell", "senescence" finds "senescent"); a shorter one, or one with a digit,
    must end where the word in the text ends ("il" is not found in "IL10", nor "il", "6" in "IL-6R").
    A Greek letter, its spelled-out name and the Latin letter gene symbols use for it stand for each
    other ("TNF-α", "TNF-alpha", "TNFA"), also where the query fuses the spelled-out name into the end
    of a word, as the index reads it (`greek_folds`: after two characters of the name or more, before
    any final digits): "TNFalpha", "HIF1alpha" and "IL-1beta" find "TNF-α", "HIF-1α" and "IL1-β".

    The text may also cut a name where the query does not: the index files "pdl1" for "PD-L1", so the
    query "PDL1" finds that outcome, and "IL-1β" finds "IL1-β". So between any two characters of a
    word the text may put punctuation, though no blank ("MMP9" is found in "MMP-9", "Ecadherin" in
    "E-cadherin")."""
    *first, last = words
    if not first and last in _GREEK_ALONE:  # the letter by itself is no part of a name
        return rf"(?<![^\W_]){_GREEK_ALONE[last]}(?![^\W_])"
    fused = _SPELLED_LAST.fullmatch(last)
    if fused is not None and sum(map(len, first)) + len(fused[1]) >= 2:
        # What stands before the letter, then the letter or its name (which the text may write apart:
        # "TNF alpha") or the Latin letter, then the digits.
        stem, name, digits = fused.groups()
        letter = rf"(?:[\W_]*{_GREEK_ALONE[name]}|{_IN_A_NAME}{_GREEK_IN_NAME[name]})"
        last_spelled = _IN_A_NAME.join(map(_spell, stem)) + _IN_A_NAME.join([letter, *digits])
        whole = True
    else:
        whole = len(last) < 4 or not last.isalpha() or last in _GREEK_IN_NAME
        last_spelled = _spell_part(last if whole else last[: max(4, len(last) - 2)])
    spelled = [*map(_spell_part, first), last_spelled]
    return r"(?<![^\W_])" + r"[\W_]*".join(spelled) + (r"(?![^\W_])" if whole else "")


def _spell(character: str) -> str:
    return _GREEK_IN_NAME.get(character) or re.escape(character)


def _spell_part(part: str) -> str:
    """One part of a name as a text may write it: punctuation allowed between any two characters."""
    return _GREEK_IN_NAME.get(part) or _IN_A_NAME.join(map(_spell, part))


def phrase_place(words: Sequence[str]) -> Callable[[str], int | None]:
    """A reader of outcome texts: where a text first writes the words of a phrase next to each other,
    with nothing or punctuation between them, or None when it does not. Either as `words_pattern`
    spells them, or each word in a form the index takes for it: a word of four letters or more is
    matched by its stem (`index_stems`), as the search that found the record matched it, so "M2
    polarization" is held where the text says "M2-polarized" and "DNA damage" where it says
    "DNA-damaging"; a shorter word, or one with a digit or a Greek letter, has to be written as the
    query writes it."""
    spelled = re.compile(words_pattern(words), re.IGNORECASE)
    stems = index_stems(words)
    wanted: list[tuple[str, ...]] = []
    parts: list[str] = []
    for word in words:
        if len(word) >= 4 and word.isascii() and word.isalpha() and len(stems[word]) == 1:
            # Every form of a stem starts as the stem does, up to its last letter ("happi": "happy").
            (stem,) = stems[word]
            start = os.path.commonprefix([word, stem])[: len(stem) - 1]
            parts.append(rf"({re.escape(start)}[^\W_]*)")
            wanted.append(stems[word])
        else:
            parts.append(words_pattern((word,)))
    # A place where a word starts and the words follow; looked ahead, so that every place is tried.
    by_stem = re.compile(r"(?<![^\W_])(?=" + r"[\W_]*".join(parts) + ")", re.IGNORECASE)

    def place(text: str) -> int | None:
        as_spelled = spelled.search(text)
        first = None if as_spelled is None else as_spelled.start()
        for found in by_stem.finditer(text) if wanted else ():
            if first is not None and found.start() >= first:
                break
            forms = [form.lower() for form in found.groups()]
            stems_found = index_stems(forms)
            if [stems_found[form] for form in forms] == wanted:
                return found.start()
        return first

    return place


# (index file, index id) -> the categorical value lists of that index; four table scans, done once.
_VOCABULARIES: dict[tuple[str, str], dict[str, list[str]]] = {}


class LeakageError(ValueError):
    """The leakage rules cannot be applied to this profile and task."""


class OutcomesHidden(Exception):
    """An outcome was asked for under a profile with `leakage.outcomes: hidden`."""


@dataclass(frozen=True, slots=True)
class TaskRef:
    """The question being answered: its task id and the paper it was written from (the DOI suffix)."""

    task_id: str
    paper_id: str | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    """A key a name may mean. The counts and the names are taken over visible records only.

    `via` says how the name led to the key: one of ALIAS_MATCHES, or TEXT_MATCH for a guess (no name
    of the atlas matched exactly; the key is carried by the records whose setup text holds the words).
    `alias` is set when the name that matched is one only HGNC gives the key (an alias symbol, previous
    symbol, gene name, alias name or previous name): no record of the atlas writes it, and it can be a
    name of more than one gene."""

    key: str
    key_type: str  # "perturbagen" | "cell_line"
    kind: str
    action: str
    names: tuple[str, ...]
    n_records: int
    n_papers: int
    via: str = "exact"
    alias: str | None = None


def paper_key(paper_id: str) -> str:
    """A paper id or DOI suffix in the form two of them are compared in: lower-cased, cut to the DOI
    suffix (what follows the last registrant prefix, "10.1101/", also inside a link such as
    https://doi.org/10.1101/..., else what follows the first "/"), and without what a preprint server
    adds after the suffix: a version ("v1", "v2", ...) and the page of a bioRxiv or medRxiv link
    (".full", ".abstract", ".full.pdf", also ".full-text" and ".full.pdf+html").

        paper_key("https://www.biorxiv.org/content/10.1101/2026.02.17.000004v2.full.pdf")
        == paper_key("2026.02.17.000004") == "2026.02.17.000004"
    """
    text = paper_id.strip().lower()
    prefixes = list(_DOI_PREFIX.finditer(text))
    if prefixes:
        text = text[prefixes[-1].end() :]
    elif "/" in text:
        text = text.split("/", 1)[1]
    return _PAGE_TAIL.sub("", text, count=1) or text


class View:
    """What one question may see of the atlas. Cheap to make (one pass over the papers); make one per
    trial. It holds no per-trial state beyond the hidden set (and a memo of word counts taken over it),
    so it is safe to share between threads."""

    def __init__(self, store: AtlasStore, profile: AtlasProfile, task: TaskRef) -> None:
        self._store = store
        self.task = task
        self.rules: tuple[str, ...] = tuple(profile.leakage.rules)
        self.outcomes_hidden = profile.leakage.outcomes == "hidden"
        self.hide_paper_identity = profile.leakage.hide_paper_identity
        self.audit_enabled = profile.leakage.audit
        # What the rules did, for the run's log; never shown to the solver.
        self.notes: list[str] = []

        papers = store.papers()
        self._n_index_records = sum(paper.n_records for paper in papers)  # hidden ones included
        self._visible_holding: dict[str, int] = {}  # spelling -> visible outcomes that hold it
        # phrase -> (a share it was found to fall short of, the holders found until that was clear)
        self._short_of: dict[str, tuple[float, int]] = {}
        if task.paper_id is None:
            self.own_pids: frozenset[int] = frozenset()
            self.notes.append("the task has no paper_id: the own-paper audit counts nothing")
        else:
            own = paper_key(task.paper_id)
            self.own_pids = frozenset(paper.pid for paper in papers if paper_key(paper.doi_suffix) == own)

        hidden_pids: set[int] = set()
        blocked: set[int] = set()
        for rule in self.rules:
            if rule == "source_paper":
                hidden_pids |= self._source_paper()
            elif rule == "dated_on_or_after_question":
                hidden_pids |= self._dated_on_or_after(papers, profile.leakage.undated)
            elif rule == "blocklist":
                blocked |= self._blocklisted(profile.leakage.blocklist_path)
            else:
                raise LeakageError(f"unknown leakage rule {rule!r}")
        self._hidden_pids = frozenset(hidden_pids)
        self.hide_end_states = profile.leakage.end_state_experiments == "hide"
        # Experiments hidden whole, because a record ends in them (outside the papers hidden whole).
        ended_in = self._end_state_experiments(blocked)
        self._hidden_eids = frozenset(ended_in)
        blocked_refs = [
            ref
            for ref in store.refs(sorted(blocked))
            if ref.pid not in self._hidden_pids and ref.eid not in self._hidden_eids
        ]
        self._blocked = frozenset(ref.rid for ref in blocked_refs)
        self._blocked_in_eid = Counter(ref.eid for ref in blocked_refs)
        # Records of each paper that are not visible although the paper is not hidden whole.
        self._gone_in_pid = Counter(ref.pid for ref in blocked_refs)
        for experiment in ended_in.values():
            self._gone_in_pid[experiment.pid] += experiment.n_records
        self._n_hidden_records = sum(self._gone_in_pid.values()) + sum(
            paper.n_records for paper in papers if paper.pid in self._hidden_pids
        )
        # The experiments that a record of the question's own paper ends in, for the audit.
        own_rids = [ref.rid for ref in store.refs_of_papers(sorted(self.own_pids))]
        self._own_end_states = frozenset(self._store.end_links(own_rids).values())

    @classmethod
    def open(cls, profile: AtlasProfile, task: TaskRef) -> View:
        """A View over the profile's index (opened once per process). Raises ProfileError when the
        profile pins an `index_id` and the index carries another."""
        store = AtlasStore.open(profile.index)
        if profile.index_id is not None and profile.index_id != store.index_id:
            raise ProfileError(
                f"atlas profile {profile.name} pins index_id {profile.index_id}, "
                f"but {store.path} is {store.index_id}"
            )
        return cls(store, profile, task)

    # --- the hidden set ---------------------------------------------------------------------------

    def _need_paper_id(self, rule: str) -> str:
        if self.task.paper_id is None:
            raise LeakageError(
                f"leakage rule {rule} needs the task's paper_id; task {self.task.task_id} has none"
            )
        return self.task.paper_id

    def _source_paper(self) -> set[int]:
        self._need_paper_id("source_paper")
        if not self.own_pids:
            self.notes.append("source_paper: no atlas paper has the task's paper_id; the rule hides nothing")
        return set(self.own_pids)

    def _dated_on_or_after(self, papers: list[Paper], undated: str) -> set[int]:
        # Read through paper_key, as source_paper reads it: both rules take the same id for the same paper.
        cutoff = doi_parts(paper_key(self._need_paper_id("dated_on_or_after_question")))[1]
        if cutoff is None:
            self.notes.append(
                "dated_on_or_after_question: the task's paper_id carries no date; the rule hides nothing"
            )
            return set()
        hidden = {
            paper.pid
            for paper in papers
            if (paper.doi_date is None and undated == "drop")
            or (paper.doi_date is not None and paper.doi_date >= cutoff)
        }
        self.notes.append(
            f"dated_on_or_after_question: {len(hidden)} papers dated {cutoff} or later, or dropped as undated"
        )
        return hidden

    def _blocklisted(self, path: Path | None) -> set[int]:
        if path is None:
            raise LeakageError("the blocklist rule needs leakage.blocklist_path")
        try:
            listed = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise LeakageError(f"cannot read the blocklist {path}: {error}") from error
        if not isinstance(listed, dict) or self.task.task_id not in listed:
            raise LeakageError(
                f"the blocklist {path} has no entry for task {self.task.task_id} "
                "(an empty list says that nothing is blocked)"
            )
        row_ids = listed[self.task.task_id]
        if not isinstance(row_ids, list) or not all(isinstance(row_id, str) for row_id in row_ids):
            raise LeakageError(f"the blocklist entry of task {self.task.task_id} must be a list of row_ids")
        found = self._store.rids_of_row_ids(row_ids)
        unknown = sorted(set(row_ids) - set(found))
        if unknown:
            raise LeakageError(
                f"the blocklist entry of task {self.task.task_id} names {len(unknown)} row_ids the index "
                f"does not have (first: {unknown[0]}); it was written for another index"
            )
        return set(found.values())

    def _end_state_experiments(self, blocked: set[int]) -> dict[int, Experiment]:
        """eid -> the experiments to hide because a record ends in them: under the blocklist rule those
        its records end in, under `end_state_experiments: hide` those any record ends in. One step: what
        the records of such an experiment end in is not followed. Experiments of a paper that is hidden
        whole are left out (they are hidden already)."""
        linked = set(self._store.end_links(sorted(blocked)).values()) if blocked else set()
        every = self._store.end_state_eids() if self.hide_end_states else set()
        found = {
            experiment.eid: experiment
            for experiment in self._store.experiments(sorted(linked | every))
            if experiment.pid not in self._hidden_pids
        }
        for what, eids in (
            ("blocklist: {n} experiments that a blocked record ends in are", linked),
            ("end_state_experiments hide: {n} experiments that some record ends in are", every),
        ):
            mine = [found[eid] for eid in sorted(eids) if eid in found]
            if mine:
                self.notes.append(
                    f"{what.format(n=len(mine))} hidden with their "
                    f"{sum(experiment.n_records for experiment in mine)} records"
                )
        return found

    @property
    def hides_anything(self) -> bool:
        return bool(self._hidden_pids or self._blocked or self._hidden_eids)

    def describe(self) -> dict[str, Any]:
        """What this View hides, for the run's log (never for the solver)."""
        return {
            "task_id": self.task.task_id,
            "paper_id": self.task.paper_id,
            "rules": list(self.rules),
            "own_papers": len(self.own_pids),
            "hidden_papers": len(self._hidden_pids),
            "hidden_end_state_experiments": len(self._hidden_eids),
            "hidden_records": self._n_hidden_records,
            "outcomes": "hidden" if self.outcomes_hidden else "revealable",
            "end_state_experiments": "hide" if self.hide_end_states else "show",
            "notes": list(self.notes),
        }

    def _sees(self, row: Ref | Hit | Record) -> bool:
        return (
            row.pid not in self._hidden_pids
            and row.eid not in self._hidden_eids
            and row.rid not in self._blocked
        )

    def _sees_experiment(self, experiment: Experiment) -> bool:
        return (
            experiment.pid not in self._hidden_pids
            and experiment.eid not in self._hidden_eids
            and self._blocked_in_eid[experiment.eid] < experiment.n_records
        )

    def _sees_paper(self, paper: Paper) -> bool:
        return paper.pid not in self._hidden_pids and self._gone_in_pid[paper.pid] < paper.n_records

    def _visible_rids(self, rids: Iterable[int]) -> list[int]:
        return [ref.rid for ref in self._store.refs(rids) if self._sees(ref)]

    # --- setup readers ----------------------------------------------------------------------------

    def records(self, rids: Iterable[int]) -> list[Record]:
        """The visible records among these ids, in the order given."""
        return [record for record in self._store.records(rids) if self._sees(record)]

    def record(self, rid: int) -> Record | None:
        return next(iter(self.records([rid])), None)

    def experiments(self, eids: Iterable[int]) -> list[Experiment]:
        """The experiments among these ids that have a visible record, in the order given."""
        return [found for found in self._store.experiments(eids) if self._sees_experiment(found)]

    def experiment(self, eid: int) -> Experiment | None:
        return next(iter(self.experiments([eid])), None)

    def papers(self, pids: Iterable[int]) -> list[Paper]:
        """The papers among these ids that have a visible record, in the order given."""
        return [paper for paper in self._store.papers(pids) if self._sees_paper(paper)]

    def paper(self, pid: int) -> Paper | None:
        return next(iter(self.papers([pid])), None)

    def perturbagens(self, rids: Iterable[int]) -> dict[int, list[Perturbagen]]:
        """The perturbagens of each visible record among these ids."""
        return self._store.perturbagens(self._visible_rids(rids))

    def arms(self, eid: int) -> list[Ref]:
        """The visible records of an experiment, by rid."""
        return [ref for ref in self._store.refs_of_experiment(eid) if self._sees(ref)]

    def n_arms(self, experiment: Experiment) -> int:
        """How many records of the experiment are visible."""
        if not self._sees_experiment(experiment):
            return 0
        return experiment.n_records - self._blocked_in_eid[experiment.eid]

    def experiments_of_paper(self, pid: int) -> list[Experiment]:
        """The experiments of a paper that have a visible record, by eid."""
        return [found for found in self._store.experiments_of_paper(pid) if self._sees_experiment(found)]

    def n_experiments(self, paper: Paper) -> int:
        """How many experiments of the paper have a visible record."""
        if not self._sees_paper(paper):
            return 0
        if not self._gone_in_pid[paper.pid]:
            return paper.n_experiments
        return len(self.experiments_of_paper(paper.pid))

    def refs_by_key(self, key_type: Literal["perturbagen", "cell_line", "context"], key: str) -> list[Ref]:
        """The visible records that carry a perturbagen key, a cell-line key or a context key."""
        return [ref for ref in self._store.refs_by_key(key_type, key) if self._sees(ref)]

    def search_setup(
        self, query: str, filters: Filters | None = None, *, limit: int = 8, offset: int = 0
    ) -> tuple[list[Hit], int]:
        """One page of the visible records that match a text query on the setup (state, perturbation,
        context, entity names), best first, and how many visible records match in all. A record matches
        when it holds any word of the query (`n_all_words` counts those that hold every word)."""
        hits = [hit for hit in self._store.search_setup_text(query, filters) if self._sees(hit)]
        return hits[offset : offset + limit], len(hits)

    def n_all_words(self, query: str, filters: Filters | None = None) -> int:
        """How many visible records hold EVERY word of a setup query (the store's all-words match)."""
        return sum(1 for ref in self._store.match_setup_text(query, filters) if self._sees(ref))

    def resolve(self, text: str, kind: EntityKind = "any", *, limit: int = 10) -> list[Candidate]:
        """The keys a name may mean, best first. A key with no visible record is left out.

        The kinds of match, in order: exact (lower-case), then once punctuation is dropped (with Greek
        letters folded), then names that start with the text, then names that hold its words. Within one
        kind of match: names the atlas itself uses before HGNC aliases, then the key with the most VISIBLE
        records, then the key string (so that a tie says nothing of records that are hidden). `kind` is
        a preference, not a filter: keys of that kind come first within each kind of match and the
        others follow, so a wrong guess of the kind hides nothing.

        When no name THE ATLAS USES matches exactly or once punctuation is dropped, the keys carried in
        the most papers by the visible records whose setup text holds every word of `text` are added as
        guesses (`via` TEXT_MATCH; one paper, one vote). A common name the atlas files under another
        one (a spelled-out name, a trade name, an abbreviation) is found this way or not at all. An
        HGNC alias that matches exactly does not stop the guess: "NAC" is an alias of a gene and, in
        the records, acetylcysteine. The list is then: the keys of names matched exactly or once
        punctuation is dropped (HGNC aliases); cell lines whose name starts with the text or holds its
        words (the records vote on perturbagens, so they say nothing for or against these; only with
        kind "any"); the keys the records carry, the key of the most papers first, each a guess or,
        when a name that starts with the text or holds its words also led to it, with that `via`; the
        other keys of such names.
        """
        if kind not in ENTITY_KINDS:
            raise ValueError(f"unknown entity kind {kind!r}")
        found: list[Candidate] = []
        seen: set[tuple[str, str]] = set()
        for match in ALIAS_MATCHES:
            for alias, refs in self._alias_stage(text, match, kind, seen)[: limit - len(found)]:
                found.append(
                    Candidate(
                        key=alias.key,
                        key_type=alias.key_type,
                        kind=alias.kind,
                        action=alias.action,
                        names=self._names(alias.key_type, alias.key, refs),
                        n_records=len(refs),
                        n_papers=len({ref.pid for ref in refs}),
                        via=match,
                        alias=alias.name if alias.source == "hgnc" else None,
                    )
                )
            if len(found) >= limit:
                break
        if any(candidate.via in _STRONG_MATCHES and candidate.alias is None for candidate in found):
            return found
        # What the records say comes after the names found exactly (here HGNC aliases only) and before
        # the names that merely start with the text or hold its words. Of those names, the ones whose
        # key the records carry are moved up with the guesses, and the ones the records could have
        # vouched for and did not go last. A name of the other type of key (a cell line when the
        # records vote on perturbagens) is neither: it keeps its place before the guesses, unless a
        # kind was asked for.
        voted = "cell_line" if kind == "cell_line" else "perturbagen"
        by_key = {(candidate.key_type, candidate.key): candidate for candidate in found}
        exact = [candidate for candidate in found if candidate.via in _STRONG_MATCHES]
        carried = [
            by_key.get((guess.key_type, guess.key), guess)
            for guess in self._resolve_by_text(text, kind)
            if by_key.get((guess.key_type, guess.key)) not in exact
        ]
        if not carried:
            return found
        loose = [candidate for candidate in found if candidate not in exact and candidate not in carried]
        apart = [candidate for candidate in loose if kind == "any" and candidate.key_type != voted]
        last = [candidate for candidate in loose if candidate not in apart]
        guesses = sum(candidate.via == TEXT_MATCH for candidate in carried)
        return ((exact + apart)[: limit - guesses] + carried + last)[:limit]

    def _alias_stage(
        self, text: str, match: str, kind: str, seen: set[tuple[str, str]]
    ) -> list[tuple[Alias, list[Ref]]]:
        """The keys one kind of match finds that are not in `seen` yet (they are added to it), each with
        its visible records, in the order `resolve` lists them."""
        key_type, agent_kind = ("cell_line", None) if kind == "cell_line" else ("perturbagen", kind)
        aliases: list[Alias] = []
        if kind != "any":
            # Asked for first on their own, so that the fetch limit cannot crowd the wanted kind out.
            aliases += self._store.alias_lookup(
                text, match, key_type=key_type, kind=agent_kind, limit=_ALIAS_FETCH
            )
        aliases += self._store.alias_lookup(text, match, limit=_ALIAS_FETCH)
        forms: list[str] = []
        if match == "squashed":
            forms = [squash(text.strip().lower())]
            forms += greek_folds(forms[0])
        rows: list[tuple[tuple[bool, bool, int, int, str, str], Alias, list[Ref]]] = []
        visible: dict[tuple[str, str], list[Ref]] = {}
        for alias in aliases:
            ident = (alias.key_type, alias.key)
            if ident in seen:
                continue
            if ident not in visible:
                visible[ident] = self.refs_by_key(alias.key_type, alias.key)
            refs = visible[ident]
            if not refs:
                continue
            wanted = kind == "any" or (alias.key_type == key_type and agent_kind in (None, alias.kind))
            written = squash(alias.name_lc)
            place = forms.index(written) if written in forms else len(forms)
            rank = (not wanted, alias.source != "atlas", place, -len(refs), alias.key, alias.key_type)
            rows.append((rank, alias, refs))
        # The count is the visible one and a tie on it goes by the key, so the order of keys tells
        # nothing of hidden records: the store's own order (the key with the most records of the whole
        # index first) only decides between two names of ONE key, which is not shown.
        rows.sort(key=lambda row: row[0])
        stage: list[tuple[Alias, list[Ref]]] = []
        for _, alias, refs in rows:
            ident = (alias.key_type, alias.key)
            if ident not in seen:
                seen.add(ident)
                stage.append((alias, refs))
        seen.update(visible)  # a key with no visible record is not looked at again
        return stage

    def _resolve_by_text(self, text: str, kind: str) -> list[Candidate]:
        """Guesses for a name: the keys carried, among the best visible records whose setup text holds
        every word of it, in at least a quarter of the PAPERS those records come from and in at least
        _TEXT_VOTES of them, the key of the most papers first. One paper is one vote, however many of
        its records hold the words: counted by record, a single paper with many arms outvotes the rest
        and its commonest co-treatment is taken for what the name means. Two keys with the same votes
        are told apart by how much of the key those papers are: the share of the key's own visible
        papers that voted. (By size, the commonest co-treatment of the atlas would stand before the
        key the name means.) Read through the View's own filter, so a hidden record does not vote and
        a key with no visible record cannot come back."""
        fetch = None if self.hides_anything else _TEXT_SAMPLE
        hits = self._store.search_setup_text(text, limit=fetch, mode="all")
        sample = [hit for hit in hits if self._sees(hit)][:_TEXT_SAMPLE]
        if not sample:
            return []
        paper_of = {hit.rid: hit.pid for hit in sample}
        voters: dict[tuple[str, str], set[int]] = {}  # key -> the papers of the sample that carry it
        described: dict[tuple[str, str], tuple[str, str]] = {}
        if kind == "cell_line":
            for record in self._store.records(list(paper_of)):
                if record.cell_line_key:
                    voters.setdefault(("cell_line", record.cell_line_key), set()).add(record.pid)
                    described["cell_line", record.cell_line_key] = ("cell_line", "")
        else:
            for rid, agents in self._store.perturbagens(list(paper_of)).items():
                for agent in agents:
                    voters.setdefault(("perturbagen", agent.perturbagen_key), set()).add(paper_of[rid])
                    described.setdefault(("perturbagen", agent.perturbagen_key), (agent.kind, agent.action))
        needed = max(_TEXT_VOTES, math.ceil(_TEXT_SHARE * len(set(paper_of.values()))))
        guesses = []
        for ident, papers in voters.items():
            if len(papers) >= needed:
                refs = self.refs_by_key(*ident)
                wanted = kind in ("any", "cell_line", described[ident][0])
                share = len(papers) / len({ref.pid for ref in refs})
                guesses.append(((not wanted, -len(papers), -share, ident[1]), ident, refs))
        return [
            Candidate(
                key=ident[1],
                key_type=ident[0],
                kind=described[ident][0],
                action=described[ident][1],
                names=self._names(ident[0], ident[1], refs),
                n_records=len(refs),
                n_papers=len({ref.pid for ref in refs}),
                via=TEXT_MATCH,
            )
            for _, ident, refs in sorted(guesses)[:_TEXT_CANDIDATES]
        ]

    def _names(self, key_type: str, key: str, refs: list[Ref], most: int = 3) -> tuple[str, ...]:
        """The names a key goes by in visible records (the first _NAME_SAMPLE of them), most used first."""
        sample = refs[:_NAME_SAMPLE]
        if key_type == "perturbagen":
            agents = self._store.perturbagens([ref.rid for ref in sample])
            used = Counter(
                agent.name for found in agents.values() for agent in found if agent.perturbagen_key == key
            )
        else:
            lines = {
                found.eid: found.cell_line for found in self._store.experiments({ref.eid for ref in sample})
            }
            used = Counter(lines[ref.eid] for ref in sample if lines.get(ref.eid))
        ranked = sorted(used, key=lambda name: (-used[name], name))
        return tuple(ranked[:most]) or (key,)

    def vocabulary(self) -> dict[str, list[str]]:
        """The values the categorical filters can take (species_group, modality_group, setting, lineage),
        most frequent first. Taken over the whole index: a value list says nothing about a record."""
        index = (str(self._store.path), self._store.index_id)
        if index not in _VOCABULARIES:
            _VOCABULARIES[index] = {column: self._store.distinct_values(column) for column in FILTER_COLUMNS}
        return {column: list(values) for column, values in _VOCABULARIES[index].items()}

    def row_ids(self, rids: Iterable[int]) -> dict[int, str]:
        """rid -> the source row_id of each visible record, for the run's log."""
        return {record.rid: record.row_id for record in self.records(rids)}

    # --- outcomes: the only two ways out ----------------------------------------------------------

    def _need_outcomes(self) -> None:
        if self.outcomes_hidden:
            raise OutcomesHidden("outcomes are hidden in this run")

    def outcomes(self, rids: Iterable[int]) -> dict[int, Outcome]:
        """What happened in each visible record among these ids. `end_eid` is kept only when the
        experiment it names is visible. Raises OutcomesHidden under `outcomes: hidden`."""
        self._need_outcomes()
        found = self._store.outcomes(self._visible_rids(rids))
        linked = {outcome.end_eid for outcome in found.values() if outcome.end_eid is not None}
        visible = {experiment.eid for experiment in self.experiments(sorted(linked))}
        return {
            rid: outcome
            if outcome.end_eid is None or outcome.end_eid in visible
            else replace(outcome, end_eid=None)
            for rid, outcome in found.items()
        }

    def search_outcomes(self, query: str, filters: Filters | None = None, *, limit: int = 3) -> list[Hit]:
        """The best visible records for a text query on what happened (delta, end state and its
        description). A hit tells that the outcome matches, so the caller must count it as revealed.

        First the records that hold EVERY word of the query. When they are fewer than `limit`, then the
        records that hold the ONE term of the query that says most what it is about
        (`outcome_term`), in any of its spellings. A record that only shares a direction, readout or
        time word, a number or a part of a hyphenated name with the query is never returned, so the
        list can be shorter than `limit`, or empty. Raises OutcomesHidden under `outcomes: hidden`."""
        self._need_outcomes()
        pieces = outcome_pieces(query)
        # With nothing hidden the first matches are the answer; otherwise hidden ones are among them.
        fetch = None if self.hides_anything else limit
        every_word = self._store.search_outcome_text(
            _all_words_query(pieces), filters, limit=fetch, mode="all"
        )
        hits = [hit for hit in every_word if self._sees(hit)][:limit]
        term = self.outcome_term(query) if len(hits) < limit else None
        if term is None:
            return hits
        have = {hit.rid for hit in hits}
        holding = self._holders(term.joined, filters) if term.phrase else []
        # After a phrase that opens with a name, the records that hold the name some other way.
        name = term.alone if term.phrase else term
        if name is not None and len(have.union(hit.rid for hit in holding)) < limit:
            # The first `limit` of these hold at least as many new records as are still wanted. Every
            # spelling is one word, so the search adds no part of it as a word of its own.
            holding += self._store.search_outcome_text(
                " ".join(name.spellings), filters, limit=fetch, mode="any"
            )
        for hit in holding:
            if hit.rid not in have and self._sees(hit):
                have.add(hit.rid)
                hits.append(hit)
        return hits[:limit]

    def outcome_term(self, query: str) -> QueryPiece | None:
        """The term of an outcome query that a record must hold to be listed without holding every
        word, or None when nothing will do (every piece is `filler`).

        Of the pieces written like a name (`QueryPiece.named`) that stand in at most _NAME_CEILING of
        the outcomes, the rarest; when there is none, the rarest piece of all, so that a piece above
        that ceiling is never the term while another piece is below it. Rarity is the number of
        visible outcomes that hold the piece, under its most used spelling (`_outcomes_holding`): in
        "MYC protein reduced" it is what tells the marker from the readout word, and in "IL-6 release
        decreased" the way IL-6 is written does, the name being the commoner of the two. A piece that
        no outcome holds is the rarest there is: the search then finds nothing, which is the answer.
        Ties go to the piece written first.

        A phrase of `outcome_pieces` ("M2 polarization") that no visible outcome writes is taken apart
        first: the word after the short piece then stands alone, as it did before the two were joined.

        Two pieces that the query writes next to each other (`outcome_pairs`) count as ONE piece, a
        phrase, when the outcomes write them as one expression: next to each other in at least
        _PHRASE_SHARE of the outcomes that hold the one and of those that hold the other. "DNA damage"
        is then about DNA damage, not about any DNA, and "cell cycle arrest" about "cycle arrest", not
        about any arrest; "apoptosis proliferation" stays two words, which outcomes hardly ever write
        together. The term can so be a phrase that is no single piece of `outcome_pieces(query)`.

        A pair that opens with a name (written like one and under the ceiling: "PARP cleavage", "NLRP3
        inflammasome", "FOXP3 Tregs") does not take the name's place in that choice: the name is
        chosen or not as if it stood alone, by its own count, so "NLRP3 inflammasome IL-1β" is about
        NLRP3 where NLRP3 is the rarer of the two names. When it is chosen, the term is the phrase
        with the name as its `alone`: the search lists what holds the phrase and then what holds the
        name, and so never less than the name alone would find. Not so after "DNA" and "RNA"
        (_NO_MARKER): "DNA damage" is one piece like "cycle arrest", and a record that only holds
        "DNA" is not listed for it.

        The work is bounded: only the first _MAX_PAIRS pairs that could be an expression are counted
        (a query of some fifty common words has as many pairs, and counting one reads thousands of
        outcomes), and a count stops when it cannot reach its share (`_written_together`).

        It says something about the words of the query, nothing about a record. Raises OutcomesHidden
        under `outcomes: hidden`, like the search it belongs to."""
        self._need_outcomes()
        candidates: list[QueryPiece] = []
        for piece in outcome_pieces(query):
            if piece.phrase and not self._outcomes_holding([piece.joined])[piece.joined]:
                # No visible outcome writes "M2" and the word after it together: the word stands alone,
                # as it would without the short piece before it.
                piece = QueryPiece(piece.written.split()[-1], piece.words[-1:])
            if not piece.filler and piece not in candidates:
                candidates.append(piece)
        if not candidates:
            return None
        counts = self._outcomes_holding(
            list(dict.fromkeys(spelling for piece in candidates for spelling in piece.spellings))
        )
        held = {piece: max(counts[spelling] for spelling in piece.spellings) for piece in candidates}
        ceiling = _NAME_CEILING * (self._n_index_records - self._n_hidden_records)
        opened: dict[QueryPiece, QueryPiece] = {}  # a name -> the phrase it opens
        counted = 0
        for first, second in outcome_pairs(query):
            # Each piece joins once, the earlier pair first. The phrase is in no more outcomes than the
            # rarer of its words, so it is only counted when that could be enough.
            if first not in candidates or second not in candidates:
                continue
            needed = _PHRASE_SHARE * max(held[first], held[second])
            if not 0 < needed <= min(held[first], held[second]):
                continue
            if counted == _MAX_PAIRS:
                break  # a query of many common words: the later pairs stay two words each
            counted += 1
            phrase = QueryPiece(f"{first.written} {second.written}", first.words + second.words, phrase=True)
            together = self._written_together(phrase.joined, needed)
            if together < needed:
                continue
            if first.named and held[first] <= ceiling and first.joined not in _NO_MARKER:
                opened[first] = replace(phrase, alone=first)
            else:
                candidates[candidates.index(first)] = phrase
                candidates.remove(second)
                held[phrase] = together
        names = [piece for piece in candidates if piece.named and held[piece] <= ceiling]
        term = min(names or candidates, key=lambda piece: held[piece])
        return opened.get(term, term)

    def _outcomes_holding(self, spellings: list[str]) -> dict[str, int]:
        """spelling -> the number of visible outcomes that hold it: the visible records a search of it
        finds (`_holders`), counted once per spelling and View. Counted this one way whether or not the
        View hides anything, so a profile that hides something reads a query as one that hides nothing
        does, up to what the hidden records themselves hold. (The store has a count of its own,
        `outcome_word_counts`, over the whole index and of the word alone; the search also takes the
        other spellings of a word, "il 6" for "il6", so the two differ by a few records, and near a
        tie that was enough to change the term.) 2 ms for a word in 500 outcomes of the real index, 30
        ms for one in 7,000."""
        for spelling in spellings:
            if spelling not in self._visible_holding:
                self._visible_holding[spelling] = len(self._holders(spelling))
        return {spelling: self._visible_holding[spelling] for spelling in spellings}

    def _holders(self, spelling: str, filters: Filters | None = None, *, needed: float = 0) -> list[Hit]:
        """The visible records whose outcome holds one spelling of a term, best first: a word, or, with
        a blank in it, a phrase. A phrase is held where one of the three outcome fields writes its
        words next to each other, each as the index matches it (`phrase_place`: by stem, "M2-polarized"
        for "M2 polarization"); the index is asked for the records that hold every word and the fields
        of those are read here, _READ_AT_ONCE records at a time. With `needed`, the reading stops once
        the holders found and the records still unread are fewer than that together: the list is then
        shorter than `needed`, as the whole list would be, and that is all it says. Nothing of the
        records leaves this method but which they are: call it only where a hit counts as revealed, or
        for a count that stays in the View."""
        found = [
            hit for hit in self._store.search_outcome_text(spelling, filters, mode="all") if self._sees(hit)
        ]
        words = spelling.split()
        if len(words) < 2:
            return found
        together = phrase_place(words)
        holding: list[Hit] = []
        for start in range(0, len(found), _READ_AT_ONCE):
            if len(holding) + len(found) - start < needed:
                break
            some = found[start : start + _READ_AT_ONCE]
            texts = self._store.outcomes([hit.rid for hit in some])
            holding += [
                hit
                for hit in some
                if any(
                    together(text) is not None
                    for text in (
                        texts[hit.rid].delta,
                        texts[hit.rid].ending_cell_state,
                        texts[hit.rid].end_text,
                    )
                )
            ]
        return holding

    def _written_together(self, phrase: str, needed: float) -> int:
        """How many visible outcomes write the words of `phrase` next to each other, when they are
        `needed` or more (the count of `_outcomes_holding`, kept like it). When they are fewer, what
        is returned is only some number below `needed`: `_holders` then stops reading early. Whether
        the answer reaches `needed` is the same with and without the early stop, and nothing else is
        asked of it: only the work differs. That a phrase fell short is kept too, so that asking
        again (a search asks for its term twice) reads nothing."""
        known = self._visible_holding.get(phrase)
        if known is not None:
            return known
        short_of, found = self._short_of.get(phrase, (math.inf, 0))
        if needed >= short_of:
            return found
        together = len(self._holders(phrase, needed=needed))
        if together >= needed:
            self._visible_holding[phrase] = together
        else:
            self._short_of[phrase] = (needed, together)
        return together

    # --- audit ------------------------------------------------------------------------------------

    def audit(
        self,
        returned_rids: Iterable[int],
        revealed_rids: Iterable[int] = (),
        *,
        returned_eids: Iterable[int] = (),
        state_eids: Iterable[int] = (),
    ) -> dict[str, Any]:
        """How much of one result belongs to the question's own paper. Counted whether or not a rule
        hides that paper (then everything is 0). Never shown to the solver.

        own_paper_records       the records returned (`returned_rids`)
        own_paper_outcomes      the outcomes newly revealed (`revealed_rids`)
        own_paper_experiments   the experiments named (`returned_eids`): an experiment's state name and
                                description can be read without any of its records on the page
        own_paper_end_states    of the experiments whose state was shown in full (`state_eids`), those
                                that a record of the own paper ends in: that state is the record's end
                                state and its description, read without a reveal. A LOWER BOUND of what
                                was readable: the name of such an experiment is the end state's name,
                                and it is also on every card of its records and in sibling lists
        own_paper_end_states_named
                                of the experiments named (`returned_eids`), those that a record of the
                                own paper ends in: counted wherever the handle stands (a record card and
                                a sibling list show the state name beside it, inspect the whole state)
        """
        returned, revealed = list(dict.fromkeys(returned_rids)), list(dict.fromkeys(revealed_rids))
        named, shown = list(dict.fromkeys(returned_eids)), list(dict.fromkeys(state_eids))
        own_returned: list[int] = []
        own_revealed: list[int] = []
        own_named: list[int] = []
        if self.own_pids and (returned or revealed):
            own = {ref.rid for ref in self._store.refs({*returned, *revealed}) if ref.pid in self.own_pids}
            own_returned = [rid for rid in returned if rid in own]
            own_revealed = [rid for rid in revealed if rid in own]
        if self.own_pids and named:
            own_named = [
                experiment.eid
                for experiment in self._store.experiments(named)
                if experiment.pid in self.own_pids
            ]
        # A record ends in an experiment of its own paper, so these are experiments of the own paper.
        own_end_states = [eid for eid in shown if eid in self._own_end_states]
        own_end_states_named = [eid for eid in named if eid in self._own_end_states]
        return {
            "own_paper_records": len(own_returned),
            "own_paper_outcomes": len(own_revealed),
            "own_paper_experiments": len(own_named),
            "own_paper_end_states": len(own_end_states),
            "own_paper_end_states_named": len(own_end_states_named),
            "own_paper_rids": own_returned,
            "own_paper_outcome_rids": own_revealed,
            "own_paper_eids": own_named,
            "own_paper_end_state_eids": own_end_states,
            "own_paper_end_state_named_eids": own_end_states_named,
        }
