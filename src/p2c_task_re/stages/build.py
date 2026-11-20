"""S3 context builder, the recipe lints and the leak gate (PLAN §1, §2, §4, §7, §8; docs/pipeline.md §3 rows
S3 and leak).

`run(ctx, cand)` writes the task folder from the recipe into the version folder (docs/task_format.md §1):

    instruction.md      the canary line, # Background (the premises in order, one block each),
                        # Question, # Answer format (families.example_answer, the word cap and, when
                        config stages.build.rationale_ask is on, `RATIONALE_ASK`)
    tests/question.md   instruction.md as the solver receives it (package.strip_canary)
    tests/rubric.json   tau 0.70, w_core and the cap from configs/families, the recipe's core and criteria
    tests/gold.json     the recipe's gold answer and rationale

then packages it with the paper's frozen split (`package.package_task`, provenance "pipeline") and runs the
lints. It passes when grade.py --check accepts the folder and every lint holds; the feedback lists each
failure in words the architect can act on.

`recipe_lints(ctx, recipe, facts, seed, paper_dir)` is the same check on a recipe alone: it renders the four
files into a temporary folder and returns the problems, so S2's repair round can clear them before a
version is spent; S3 still runs them as the gate. Neither raises on a malformed core or gold (an
LLM-written `core` missing a key, a non-string option, an invalid F3 gold ranking): that is a problem in the
list, so S3 fails with feedback and a revision can repair it.

The lints (PLAN §2, §4, §7), one actionable sentence per failure; the rubric lints come first, so the
summary line of a failed S3 carries the points line:

    derivation   at least one DP; every step has licensed_by entries, each a revealed fact or a K-premise,
                 and a DP rests on at least one revealed fact; no K-premise licensing a DP puts a direction
                 word on an entity that DP concludes about (`k_direction_problems`); F1/F2: a marker or arm
                 a DP's claim names is in core.critical; the last step's claim names the gold's core values
                 (F4 the choice, F1/F2 every critical marker or arm with its value, F3 the top tie set)
    text         no premise cites a withheld fact; question.md uses no withheld term (`withheld_terms_in`);
                 no state_labels value in question.md; no cue words in the Background; no figure, table or
                 panel reference in question.md; no criterion or gold rationale that mentions the paper,
                 its authors or figures; no premise or criterion that speaks about the premise set ("no
                 revealed observation links ..."); every core name is defined above '# Answer format'
    stem         the Question carries the family's fixed request and no clause that itemises what the
                 reasoning settles (`stem_problems`): F5/F7 end with `FIXED_REQUEST` verbatim and hold no
                 other request, itemiser, answer-shape clause, sub-question or (F5) table before it, and an
                 F5 premise always cites a fact; F1-F4/F6 ask for the reasoning in the closed form
                 (`CLOSED_ASK`, the contract's `REASONING_ASK`) and use no itemiser anywhere
    abstract     question.md shares no run of `COPIED_WORDS` or more words with the paper's title or
                 abstract, case and punctuation folded and a compound name counted as one word
                 (`abstract_copy_problems`): an F5/F7 architect is shown them as the public baseline and
                 words the Background from the fact sheet
    rubric       at least `MIN_SCORING` judge criteria carry points and none more than 30% of them
                 (`rubric_problems`); a limits criterion carries 0 points and is never core
                 (`limits_problems`); a scoring criterion says what is concluded from what and is not
                 grounded in the Question's own wording (`scoring_problems`); a criterion with refutation
                 wording sits on a DP step (`refutation_problems`); whenever one of those three lints
                 offers to set a criterion to 0 points, one line gives the points that keep the rubric
                 valid (`points_advice`); the gold rationale fits the word cap
    open book    backward: revealed_outcome is set and a premise states it verbatim; open_book.redacted
                 carries the family's marker(s) and no other (`WITHHELD_MARKS`, `marks_for`), keeps
                 target_quote's own text in order around each marker, each marker standing for a non-blank
                 span, never keeps the whole quote; backward and F7, it keeps no distinctive token of the
                 target's perturbation (`perturbation_tokens`); F5, it keeps no MECHANISM_SHARED content
                 tokens of the target's mechanism that question.md does not show (`mechanism_tokens`)

`leak_gate(ctx, cand)` is the candidate's own entailment check (PLAN §8), against the paper's title and
abstract. It votes the claims of `leak_claims(cand)`:

    target       the target facts' statements — backward, paired with the perturbation that produced them
                 (`leak_claim`), with prompts/entailment.md. Entailed is fatal, and nothing else is voted:
                 no revision can unpublish a result.
    gold         F5: `gold_answer.mechanism_primary`                    } with prompts/entailment_graded.md,
    core:<id>    F5 and F7: the text of each `core: true` criterion     } read whatever system states it

A graded claim is public when most of its usable votes are `entailed`, partly stated when it is not public
and most are `entailed` or `partial` (`claim_state`). A public core criterion fails the version with
feedback (`leak_feedback`) and is never fatal; a public gold sentence alone, or partly stated claims, pass
and are recorded in `details` (`claims`, `public`, `partial`, `decision`) for the review page. Every verdict
is saved as it is cast in candidates/<task_id>/leak_votes.json and leak_votes_graded.json
(`leak_votes_path`), by claim text and bound to its prompt file's hash and the vote count
(`select.vote_binding`), so a later version or a resume votes only the claims still missing; a graded claim
that returns with only its case or spacing changed keeps its saved verdict.
`public_core_problems` tells S2's repair round when a recipe brings back a core criterion already voted
public. A paper without an abstract raises `StageError`: the gate has nothing to compare with.
"""

from __future__ import annotations

import json
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from p2c_task_re import families
from p2c_task_re.context import Context, StageError
from p2c_task_re.data.extraction import PaperExtraction, Triplet
from p2c_task_re.data.jats import PaperText
from p2c_task_re.data.splits import load_split_manifest, split_of
from p2c_task_re.grading import grade
from p2c_task_re.records import (
    Candidate,
    Entailment,
    Fact,
    FactSheet,
    GateResult,
    Recipe,
    Seed,
    write_atomic,
)
from p2c_task_re.stages import package, select
from p2c_task_re.text import normalize

TAU = 0.70  # PLAN §5: fixed, never tuned
MAX_CRITERION_PERCENT = 30  # no judge criterion carries more of the judge points (yield plan B7, C3)

# What a malformed LLM-written core or gold raises while it is rendered or scored (review findings 0, 12).
MALFORMED = (KeyError, TypeError, ValueError, IndexError, grade.TestsDirError)

INSTRUCTION = """\
<!-- {canary} -->

# Background

{background}

# Question

{question}

# Answer format

Reply with exactly one JSON object in this schema; it is saved verbatim to /app/output/answer.json and \
graded, including the rationale (at most {cap} words; text beyond the cap is ignored).{rationale_ask}

```json
{example}
```
"""

CUE_WORDS = re.compile(r"\b(?:note that|notably|importantly|interestingly|consider|surprisingly)\b", re.I)
FIGURE_REF = re.compile(
    r"\b(?:figs?|figures?)\b|\btables?\s+S?\d|\bpanels?\s+[A-Z]\b|\bextended\s+data\b"
    r"|\bsupplementa(?:l|ry)\s+(?:fig|table|data|information|material)",
    re.I,
)
PAPER_REF = re.compile(r"\b(?:paper|authors?|manuscript|preprint|publication|this study|the study)\b", re.I)
# A sentence about the premise set rather than the biology (yield plan C4-iii): the Background states
# observations, never what it leaves out.
META_STATEMENT = re.compile(
    r"\bno (?:revealed|given) (?:observations?|facts?|results?|evidence|data)\b"
    r"|\bnothing (?:given|shown|revealed|stated|in the background)\b"
    r"|\bthe background (?:does not|doesn't|never) (?:state|show|say|report|reveal|mention)",
    re.I,
)
QUANTITY = re.compile(r"\d+(?:\.\d+)?(?:\s?%|-fold)|\b\d+\.\d+\b")
LIST_ITEM = re.compile(r"(?:[-*+]|\d+[.)])\s")
# A question.md line that introduces an answer key: a list item, table row or bold line led by `<id>`.
KEY_LINE = re.compile(r"\s*(?:[-*+]|\d+[.)]|\|)?\s*(?:\*\*)?`([^`]+)`")

# --- the withheld-term definition (`_terms`)
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")  # letters and digits; every other character splits words
# Each Greek letter becomes its usual Latin letter: α → a, κ → k, γ → g, φ → f, Δ → D.
_GREEK, _LATIN = "αβγδεζηθικλμνξοπρστυφχψω", "abgdezetiklmnxoprstufcpo"
GREEK = str.maketrans(_GREEK + _GREEK.upper() + "ς", _LATIN + _LATIN.upper() + "s")
# Assay, reporter and reagent words every task may use: never a withheld term.
GENERIC_TERMS = frozenset(
    {
        *("rna", "dna", "mrna", "cdna", "qpcr", "rtqpcr", "elisa", "facs", "dapi", "pbs", "dmso"),
        *("gfp", "egfp", "yfp", "rfp", "mcherry", "tdtomato", "edu", "brdu"),
        *("sirna", "shrna", "sgrna", "crispr", "cas9", "scrna"),
    }
)

# open_book.redacted's markers (findings 5, 6, 14); `marks_for` says which one each task uses.
WITHHELD_MARKS = {
    "result": "[result withheld]",
    "perturbation": "[perturbation withheld]",
    "mechanism": "[mechanism withheld]",
    "experiment": "[experiment withheld]",
}
MARK = re.compile("|".join(re.escape(mark) for mark in WITHHELD_MARKS.values()))
# The target's setup that a backward or F7 redaction may keep: not its context, which there often names the
# perturbation (review finding 4).
SETUP_FIELDS = ("starting_cell_state", "species", "cell_assay")
COMPOUND = re.compile(r"[-/.]")  # what joins the parts of one `select.tokens` token (CD22R130A-expressing)
# An F5 redaction that keeps this many content tokens of the target's mechanism that question.md does not
# show still states the mechanism (pilot 706358-f5-01 v5).
MECHANISM_SHARED = 3

# Direction wording (yield plan C4-i): a K-premise may not put one on an entity its DP step concludes about.
DIRECTION_WORDS = {
    "up": re.compile(
        r"\b(?:increas\w*|rais(?:e|es|ed|ing)|ris(?:e|es|ing)|rose|elevat\w*|higher|greater|enhanc\w*"
        r"|promot\w*|upregulat\w*|amplif\w*)\b",
        re.I,
    ),
    "down": re.compile(
        r"\b(?:decreas\w*|reduc\w*|lower(?:s|ed|ing)?|diminish\w*|suppress\w*|downregulat\w*|attenuat\w*"
        r"|impair\w*|fewer)\b",
        re.I,
    ),
    "unchanged": re.compile(
        r"\b(?:unchanged|unaltered|unaffected|no (?:change|effect|difference)|not (?:change[sd]?|alter\w*"
        r"|affect\w*)|changes? little|little change)\b",
        re.I,
    ),
}
SENTENCE = re.compile(r"(?<=[.;])\s+")
_JOINS = r"(?:so|whereas|while|because|but)"
CLAUSE = re.compile(rf"[;:.]\s+|,\s+(?:and|{_JOINS})\s+|\s+{_JOINS}\s+")

# --- the Question's fixed texts (docs/pipeline.md §2 recipe conventions, §3 row S3 *Text*). build owns
# them: architect.md and critic.md quote them verbatim, S5 imports them.
# The reasoning request each family's contract gives; `reasoning_ask` adds the direction (F2 backward).
REASONING_ASK = {
    "F1": "Give the reasoning that fixes each value.",
    "F2": "Give the reasoning that fixes each value.",
    "F3": "Give the reasoning that fixes each arm's position.",
    "F4": "Give the reasoning that excludes each other option.",
    "F5": "Give the reasoning that supports each link of the mechanism.",
    "F6": "Give the reasoning that fixes each value.",
    "F7": "Give the reasoning that fixes each design choice.",
}
REASONING_ASK_BACKWARD = {"F2": "Give the reasoning that fixes each assignment."}
# Judged families: the Question's tail, verbatim (whitespace-normalised). The F5 Question is therefore
# "State the primary mechanism by which <phenomenon>, in one sentence. " + FIXED_REQUEST["F5"].
FIXED_REQUEST = {
    "F5": "Then list 3 to 6 key entities the mechanism requires. " + REASONING_ASK["F5"],
    "F7": (
        "State what is manipulated, the comparison and what the comparator receives, the readout, and the "
        "result each hypothesis predicts. Do not report an observed result. " + REASONING_ASK["F7"]
    ),
}
# How a scoring criterion is worded so that only the rationale can meet it (F1-F5, where V5 fails a rubric
# that pays an answer with no rationale): architect.md quotes it, and V5's feedback asks for the same form.
REASONED_FORM = "In its reasoning, cites <observation> and uses it to conclude <claim>"
# The optional Answer-format sentence (config stages.build.rationale_ask, off by default).
RATIONALE_ASK = (
    "In the rationale, where the Background could be read as supporting a different conclusion, say which "
    "reading you reject and why."
)

# --- the stem lint (`stem_problems`)
SENTENCE_END = re.compile(r"(?<=[.?!])\s+|\n+")
ASKS_REASONING = re.compile(
    r"\b(?:reasoning|rationale|justify|justification)\b|(?:^|,\s*|\band\s+|\bthen\s+)explain\b", re.I
)
_COUNT = r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)"
# An enum family's request ends "reasoning that fixes <object>", the object from a closed vocabulary: a
# free object names what the reasoning must settle ("the pathway engaged and the source of the trigger").
CLOSED_ASK = re.compile(
    r"\breasoning that (?:fixes|supports|excludes|justifies) "
    rf"(?:(?:each|every)(?: of the {_COUNT})? (?:values?|assignments?|arm['’]s position|other option)"
    r"|the position of (?:each|every) (?:arm|readout)"
    rf"|the other (?:{_COUNT}|options?))"
    r"(?:, citing the (?:specific )?(?:observations|evidence|results|data) you rely on)?$",
    re.I,
)
ITEMISER = re.compile(
    r"\b(?:including|in particular|particularly|especially|namely|specifically|such as|for example"
    r"|for instance)\b|\be\.g\.",
    re.I,
)
# A clause that tells the solver what to weigh ("Decide first whether ...", "Keep in mind where ..."): one
# of a few deliberation verbs, never an estimand's own ("report whether", "determine which"), directly
# before a question word.
DIRECTIVE = re.compile(
    r"\b(?:consider(?:ing)?|keep(?:ing)? in mind|bear(?:ing)? in mind|tak(?:e|ing) into account"
    r"|think(?:ing)? about|decide first|first decide|ask yourself)\s+(?:whether|where|why|what|how)\b",
    re.I,
)
# F5: a clause that says what the mechanism sentence must contain. "State in one sentence the primary
# mechanism that accounts for <phenomenon>" is the estimand, so no "mechanism" sits before the "that".
# One or two words may stand between the relative and its verb ("that also accounts for", "that must
# cover"), and the participle may be the pilot's own verb ("in one sentence accounting for ...").
_SHAPE_SUBJECT = r"\b(?:sentence|statement|answer|mechanism_primary)\b(?:(?!\bmechanism\b)[^.]){0,40}?"
SHAPE = re.compile(
    rf"{_SHAPE_SUBJECT}\b(?:that|which)\s+(?:says|states|accounts? for|explains|covers|addresses|names"
    r"|identifies|specifies|captures|reconciles|includes|reflects|mentions|describes)\b"
    rf"|{_SHAPE_SUBJECT}\b(?:that|which)\s+(?:(?!mechanism\b)\w+\s+){{1,2}}(?:says?|states?|accounts? for"
    r"|explains?|covers?|address(?:es)?|names?|identif(?:y|ies)|specif(?:y|ies)|captures?|reconciles?"
    r"|includes?|reflects?|mentions?|describes?)\b"
    r"|\b(?:sentence|statement)\s+(?:covering|addressing|saying|stating|naming|identifying|specifying"
    r"|explaining|with)\b"
    r"|\b(?:sentence|statement),?\s+(?:accounting for|reflecting|capturing|reconciling)\b"
    r"|\b(?:answer|sentence|statement|mechanism)\s+(?:should|must|needs to|has to)\s+\w+",
    re.I,
)
# F5: an embedded question ("whether X is involved", "where Y acts"). "by which" and "in which" are
# relatives, and "the mechanism that explains why <phenomenon>" is the estimand.
EMBEDDED = re.compile(r"\b(\w+)\s+(whether|where|why|what|which)\b", re.I)
PREPOSITIONS = frozenset(
    {"by", "in", "through", "for", "of", "to", "on", "from", "at", "with", "under", "via", "into"}
)
# More prepositions that open a relative clause before "which" ("during which", "after which"). Before
# another question word they open a sub-question ("deciding between whether ..."), so only "which" is exempt.
WHICH_PREPOSITIONS = frozenset(
    {"during", "after", "before", "within", "among", "between", "over", "upon", "against", "across"}
    | {"around", "above", "below", "beyond", "until", "without", "onto", "towards"}
)
ESTIMAND_RELATIVE = re.compile(  # one adverb may stand before the verb: "mechanism that best explains why"
    r"\bmechanism\s+(?:that|which)\s+(?:\w+\s+){1,2}(?=(?:whether|where|why|what|which)\b)", re.I
)
# A question word no word stands directly before: at the start of a sentence or list item, after an opening
# bracket, a colon, a semicolon or a dash, or after a list number. After a comma only whether/why/what
# count, so a non-restrictive ", which ..." or ", where ..." relative stays legal.
BARE_QUESTION = re.compile(
    r"(?:^\W*(?:(?:\d+|[ivx]+|[a-z])[.)]\W*)?|[(\[:;–—]\W*|\s-\s+|\((?:\d+|[ivx]+|[a-z])\)\s*)"
    r"(whether|where|why|what|which)\b"
    r"|,\s*(whether|why|what)\b",
    re.I,
)
# The estimand asked as a question ("What is the primary mechanism of ...?") is no sub-question.
ESTIMAND_QUESTION = re.compile(
    r"\W*(?:(?:by|through|via)\s+)?(?:what|which)\s+(?:\w+\s+){0,4}mechanism\b", re.I
)
DIRECT_QUESTION = "a direct question"  # how the feedback names a "?" sentence that holds no question word
BACKTICKED = re.compile(r"`([^`]+)`")
TABLE_RULE = re.compile(r"\s*\|?\s*:?-{2,}[\s:|-]*$")
# A table's rule row with or without its outer pipes ("---|---"): how an F5 Question's table is recognised
# when its rows do not start with "|". A bare "---" is a markdown rule, not a table.
PIPED_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$")
# A table's header row is left unread only while it names columns: every cell at most this many words, with
# no question word, `DIRECTIVE` or reasoning request (`_names_columns`).
HEADER_CELL_WORDS = 6
QUESTION_WORD = re.compile(r"\b(?:whether|where|why|what|which|how)\b", re.I)
SHOWN_CHARS = 240  # a quoted Question sentence is cut to this in the feedback
# Ends every stem problem that has a clause deleted (not the F5 table, the F5 premise-without-fact and the
# never-asks problems): where the deleted clause may not go, and what to do with a criterion that needed it.
NO_MOVE = (
    "do not move the clause into the Background, a key definition, a table or the entity list; if a core "
    "criterion needs what the clause asked for, narrow that criterion to what the premises settle or make "
    "it a non-core hedged criterion"
)

# --- the rubric lints (`rubric_problems`, `limits_problems`, `scoring_problems`, `refutation_problems`)
MIN_SCORING = 4  # ceil(100 / MAX_CRITERION_PERCENT): with fewer scoring criteria one always exceeds the cap
MAX_POINTS = 10  # a criterion's points stay in 1..MAX_POINTS in a suggested assignment
MAX_POINT_MOVES = 6  # how far `nearest_points` looks, in ±1 changes
WIDE_RUBRIC, WIDE_RUBRIC_MOVES = 10, 4  # above this many scoring criteria it looks this far only
QUOTED_WORDS = 15  # a premise or grounding quote is cut to this many words in the feedback
# A scoring criterion says what is concluded from what (PLAN §4 notice/act: only "uses X to conclude Y"
# scores).
INFERENCE_FORM = re.compile(
    r"\b(?:us(?:es?|ing)|cit(?:es?|ing)|links?|ties|deriv(?:es?|ing)|draws?|argu(?:es?|ing)|explains?"
    r"|justif(?:y|ies|ying)|rejects?|rules? out|excludes?|attributes?|predicts?|infers?|conclud\w+)\b"
    r"|\b(?:because|since|therefore|hence|thus|so that|rather than|instead of)\b|,\s*so\b|\bthe reason\b"
    r"|\bby \w+ing\b",
    re.I,
)
# A limits statement, whatever its opener or capability: an evidence noun as subject with a mandatory
# negation or openness word ("the evidence does not settle ...", "the data leave ... open"), or a bare
# "is not settled / unknown / an open question". A verb that also reports an ordinary null result (show,
# establish, determine, tell, allow) counts only with an open complement after it ("does not show whether
# ..."), and a bare "is not determined / established / resolved" only at the end of its clause or before
# one ("is not determined by PRMT7's catalytic activity" states biology).
_EVIDENCE = (
    r"(?:evidence|data|background|results?|observations?|experiments?|measurements?|premises|findings)"
)
_NOT = r"\b(?:(?:does|do|did|can|could)\s*not|cannot)\s+(?:by (?:itself|themselves)\s+)?"
_OPEN = r"(?:whether|how|which|if|why|what|that)\b"
LIMITS_KEY = re.compile(
    rf"\b{_EVIDENCE}\b[^.;]{{0,60}}?{_NOT}"
    r"(?:(?:settle|resolve|distinguish|separate|apportion|prove|directly measure)\b"
    rf"|(?:establish|show|determine)\s+{_OPEN}|tell\s+(?:us\s+)?{_OPEN}"
    rf"|allow\s+(?:{_OPEN}|\w+ing\b|(?:us|one)\s+to\b|a\s+(?:conclusion|distinction)\b))"
    rf"|\b{_EVIDENCE}\b[^.;]{{0,60}}?\b(?:leaves?|left)\s+(?:\w+\s+){{0,3}}"
    r"(?:open|unresolved|undetermined|unsettled|untested)\b"
    r"|\b(?:is|are|remains?)\s+(?:not\s+(?:settled|proven)|unresolved"
    r"|unknown|uncertain|undetermined|unproven|an open question|untested)\b"
    rf"|\b(?:is|are|remains?)\s+not\s+(?:resolved|established|determined)(?=\s*(?:[.,;:)]|$)|\s+{_OPEN})"
    rf"|\b{_EVIDENCE}\b[^.;]{{0,60}}?\b(?:is|are)\s+(?:insufficient|silent)\b|\bsettles? only\b"
    r"|\brather than directly (?:measured|traced|shown|tested)\b|\bnot measured directly\b",
    re.I,
)
# The evidence clause of an inference criterion ("Uses the observation that <...> to conclude"): it reports
# what was observed, so the limits key does not read it (`limit_phrase`).
EVIDENCE_CLAUSE = re.compile(
    rf"\b(?:us(?:es|ing)|cit(?:es|ing))\b.{{0,40}}?\b{_EVIDENCE}\b\s*(?:that|showing|,\s*which)\b.*?"
    r"\bto (?:conclude|argue|place|justify)\b",
    re.I,
)
# Explicit refutation wording: such a criterion grades the rejection of a DP's wrong alternative. Active
# verb forms only: "allografts are rejected", "tumor rejection" and "excluded from the nucleus" are biology.
REFUTATION = re.compile(
    r"\b(?:rejects?|rejecting|excludes?|excluding|refut(?:es?|ing))\b|\brul(?:e|es|ed|ing) out\b"
    r"|\bargu\w+ against\b|\bnot the best account\b",
    re.I,
)
# How `_scoring_hits` opens the problem of a criterion that states and does not infer (`criteria_problems`
# reads it to name those criteria in the points line).
STATEMENT = "pays for a statement, not an inference"

# --- the abstract-copy lint (`abstract_copy_problems`) and the leak gate (docs/pipeline.md §3 row leak)
# question.md may share no run of this many words with the title or abstract (the pilot's longest: 5),
# counted in whitespace-separated words: a compound name is one word (`shared_runs`).
COPIED_WORDS = 8
PLAIN_WORD = re.compile(r"[^\W_]+")  # a word once case and punctuation are folded (`_words`)
ABSTRACT_HEADING = re.compile(r"\s*(?:abstract|summary)?\s*", re.I)  # an abstract with no text of its own
MECHANISM_FAMILIES = ("F5", "F7")  # the judged families: the leak gate also votes what they grade
GOLD_ROLE, CORE_ROLE = "the reference answer", "a grading criterion"  # {{ROLE}} of a graded vote
LEAK_FILES = {"result": "leak_votes.json", "graded": "leak_votes_graded.json"}  # per candidate, by kind
SUMMARY_QUOTE_CHARS = 160  # the public sentence(s) a failed leak's summary line quotes are cut to this
UNSTATED_LINES = 6  # how many unstated parts the feedback lists
LEAK_FEEDBACK = """\
leak: the paper's title and abstract already state part of what this task's core grades, so a solver who \
knows them earns core credit without the Background.

Public (a majority of checker votes: an answer repeating the title and abstract would satisfy it):
{public}

Not stated by the title or abstract, according to the votes on the other graded claims:
{unstated}

Rewrite the core so that each `core: true` criterion grades a distinct inference that needs a part of the \
answer the title and abstract do not state, and that part is one a step of your derivation concludes from \
revealed facts. Do not repeat one unstated part across criteria; if only one such part exists, use one \
core criterion. What the title and abstract state may be a premise or a 0-point `core: false` criterion.\
{gold} Keep the target facts and the withheld facts as they are unless the fix needs another.
Not a fix: naming the cell type, cell line, species or assay in a criterion (the vote ignores where a \
relation was shown), or adding a clause that only asks the answer to cite an observation.
If no part of the answer is both absent from the title and abstract and derivable from the Background, \
withdraw."""
RESTATE_GOLD = " Restate gold_answer.mechanism_primary so that it includes such a part."


# ------------------------------------------------------------------------------------------- S3


def run(ctx: Context, cand: Candidate) -> GateResult:
    """Write and package the task folder, then lint it (docs/pipeline.md §3 row S3)."""
    recipe = cand.recipe
    family = getattr(ctx.cfg.families, recipe.family.lower())
    try:
        files = task_files(
            recipe,
            ctx.cfg.stages.package.canary,
            family.w_core,
            family.rationale_word_cap,
            rationale_ask=ctx.cfg.stages.build.rationale_ask,
        )
    except MALFORMED as exc:
        return _verdict([_unrenderable(exc)])
    for name, text in files.items():
        write_atomic(cand.dir / name, text)

    problems = tests_dir_problems(cand.dir / "tests")
    if not problems:
        try:
            package_version(cand, split=paper_split(ctx, cand.seed.paper_id))
        except package.PackageError as exc:
            problems.append(f"the packager refused the folder: {exc}")
    question = files["tests/question.md"]
    problems += _lints(recipe, cand.facts, cand.seed, cand.paper_dir, question, family.rationale_word_cap)
    return _verdict(problems)


def recipe_lints(ctx: Context, recipe: Recipe, facts: FactSheet, seed: Seed, paper_dir: Path) -> list[str]:
    """S3's checks on a recipe alone — grade.py --check and every lint — without touching the run folder.

    For S2's repair round (architect.write_recipe): it renders the task into a temporary folder and
    returns the problems, one sentence each; [] when S3's lints would hold. Never raises on a malformed
    core or gold. Packaging is not run: beyond grade.py --check it checks only what code sets (the
    task id, the split)."""
    family = getattr(ctx.cfg.families, recipe.family.lower())
    try:
        files = task_files(
            recipe,
            ctx.cfg.stages.package.canary,
            family.w_core,
            family.rationale_word_cap,
            rationale_ask=ctx.cfg.stages.build.rationale_ask,
        )
    except MALFORMED as exc:
        return [_unrenderable(exc)]
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in files.items():
            write_atomic(Path(tmp) / name, text)
        problems = tests_dir_problems(Path(tmp) / "tests")
    question = files["tests/question.md"]
    return problems + _lints(recipe, facts, seed, paper_dir, question, family.rationale_word_cap)


def task_files(
    recipe: Recipe, canary: str, w_core: float, cap: int, *, rationale_ask: bool = False
) -> dict[str, str]:
    """The four files S3 writes, by path in the task folder. Raises one of MALFORMED on a bad core.
    `rationale_ask` is config stages.build.rationale_ask (`render_instruction`)."""
    instruction = render_instruction(recipe, canary, cap, rationale_ask=rationale_ask)
    return {
        "instruction.md": instruction,
        "tests/question.md": package.strip_canary(instruction),
        "tests/rubric.json": _json(rubric_of(recipe, w_core, cap)),
        "tests/gold.json": _json(gold_of(recipe)),
    }


def tests_dir_problems(tests_dir: Path) -> list[str]:
    """grade.py --check on a tests dir, its exceptions reported as problems."""
    try:
        return [f"grade.py --check: {problem}" for problem in grade.check_tests_dir(tests_dir)]
    except MALFORMED as exc:
        return [f"grade.py --check cannot score the gold against the core: {_describe(exc)}"]


def render_instruction(recipe: Recipe, canary: str, cap: int, *, rationale_ask: bool = False) -> str:
    """instruction.md (docs/task_format.md §1). With `rationale_ask` (config stages.build.rationale_ask,
    off by default) the Answer format gains `RATIONALE_ASK` as its own paragraph after the word-cap
    sentence; without it the file is what it was before the flag existed."""
    example = families.example_answer(recipe.family, recipe.core)
    return INSTRUCTION.format(
        canary=canary,
        background=render_background(recipe),
        question=recipe.question.strip(),
        cap=cap,
        rationale_ask=f"\n\n{RATIONALE_ASK}" if rationale_ask else "",
        example=json.dumps(example, indent=2, ensure_ascii=False),
    )


def render_background(recipe: Recipe) -> str:
    """The premises in order, one block each, separated by a blank line — except between two list items,
    so consecutive bullets or numbered arms stay one tight list."""
    blocks = [premise.text.strip() for premise in recipe.premises]
    parts = blocks[:1]
    for before, block in zip(blocks, blocks[1:], strict=False):
        both_items = LIST_ITEM.match(before) and LIST_ITEM.match(block)
        parts.append(("\n" if both_items else "\n\n") + block)
    return "".join(parts)


def rubric_of(recipe: Recipe, w_core: float, cap: int) -> dict[str, Any]:
    """tests/rubric.json (docs/task_format.md §4)."""
    return {
        "task_id": recipe.task_id,
        "family": recipe.family,
        "direction": recipe.direction,
        "tau": TAU,
        "w_core": w_core,
        "rationale_word_cap": cap,
        "core": recipe.core,
        "criteria": recipe.criteria,
    }


def gold_of(recipe: Recipe) -> dict[str, Any]:
    """tests/gold.json (docs/task_format.md §3)."""
    return {"task_id": recipe.task_id, "answer": recipe.gold_answer, "rationale": recipe.gold_rationale}


def package_version(cand: Candidate, *, split: str) -> None:
    """`package.package_task` on the version folder.

    The packager takes a task's id from its folder's name, and a version folder is `v<N>`, so it packages
    a link named `<task_id>` that points at the version folder; every file lands in the version folder."""
    with tempfile.TemporaryDirectory() as tmp:
        link = Path(tmp) / cand.task_id
        link.symlink_to(cand.dir.resolve(), target_is_directory=True)
        package.package_task(link, split=split, provenance="pipeline")


def paper_split(ctx: Context, paper_id: str) -> str:
    """The paper's assignment in the frozen split manifest (PLAN §8), recorded in task.toml."""
    return split_of(paper_id, _manifest(ctx.cfg.data.split_manifest))


@cache
def _manifest(path: Path) -> dict[str, str]:
    return load_split_manifest(path)


def _verdict(problems: list[str]) -> GateResult:
    if not problems:
        return GateResult(
            gate="S3", passed=True, summary="task folder written and packaged; every lint holds"
        )
    return GateResult(
        gate="S3",
        passed=False,
        summary=f"{len(problems)} problem(s): {problems[0]}",
        feedback="S3 build and lints:\n" + "\n".join(f"- {problem}" for problem in problems),
        details={"problems": problems},
    )


def _unrenderable(exc: Exception) -> str:
    return (
        f"the answer contract cannot be rendered ({_describe(exc)}): write `core` exactly as the family "
        "contract gives it (its keys, each list a list of strings) and `gold_answer` in its shape"
    )


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _lints(
    recipe: Recipe, facts: FactSheet, seed: Seed, paper_dir: Path, question: str, cap: int
) -> list[str]:
    distinctive: set[str] = set()
    if recipe.direction == "backward" or recipe.family == "F7":
        distinctive = perturbation_tokens(seed, paper_dir)
        if recipe.family == "F7":  # a genotype or setup the question itself names is no leak
            distinctive -= _token_keys(question)
    elif recipe.family == "F5":
        distinctive = mechanism_tokens(recipe, facts, seed, paper_dir) - _token_keys(question)
    paper = _paper(paper_dir)
    try:
        return lint(
            recipe, facts, question, cap, distinctive=distinctive, public=(paper.title, paper.abstract)
        )
    except MALFORMED as exc:  # a lint reading a core shape that grade.py --check did not reject
        return [f"the lints cannot read the recipe ({_describe(exc)}): check `core` against the contract"]


# ------------------------------------------------------------------------------------------ lints


def lint(
    recipe: Recipe,
    facts: FactSheet,
    question: str,
    cap: int,
    *,
    distinctive: Set[str] = frozenset(),
    public: Sequence[str] = (),
) -> list[str]:
    """Every S3 lint that fails, one actionable sentence each (docs/pipeline.md §3 row S3).

    `question` is tests/question.md; `distinctive` the tokens open_book.redacted may not keep outside its
    markers: backward and F7 the target perturbation's (`perturbation_tokens`), F5 the target mechanism's
    that question.md does not show (`mechanism_tokens`); `public` the paper's (title, abstract), whose
    wording question.md may not copy (`abstract_copy_problems`; nothing is checked without it). The rubric
    lints come first, so the summary line of a failed S3 (its first problem) carries the points line
    (`criteria_problems`)."""
    return (
        criteria_problems(recipe, facts, cap)
        + derivation_problems(recipe)
        + text_problems(recipe, facts, question)
        + stem_problems(recipe)
        + abstract_copy_problems(recipe, question, public)
        + open_book_problems(recipe, distinctive)
    )


def derivation_problems(recipe: Recipe) -> list[str]:
    """The steps: a DP exists, every step is licensed, the forks are graded, the last step is the gold."""
    revealed = recipe.revealed_fact_ids()
    k_ids = {k.id for k in recipe.k_premises}
    problems = []
    if not any(step.is_dp for step in recipe.steps):
        problems.append(
            "no derivation step is a DP: mark at least one step is_dp, with a plausible wrong alternative "
            "that would change the answer"
        )
    for step in recipe.steps:
        if not step.licensed_by:
            problems.append(
                f"step {step.n} has an empty licensed_by: list the revealed facts and K-premises it rests on"
            )
        elif unlicensed := [name for name in step.licensed_by if name not in revealed and name not in k_ids]:
            problems.append(
                f"step {step.n} is licensed by {', '.join(unlicensed)}, which is neither a fact revealed in "
                "the premises nor a K-premise"
            )
        elif step.is_dp and not revealed & set(step.licensed_by):
            problems.append(
                f"step {step.n} is a DP licensed by K-premises alone: a decision point must rest on at least "
                "one revealed fact, or it is not derivable from the Background"
            )
    problems += k_direction_problems(recipe)
    problems += _critical_problems(recipe)
    if recipe.steps and (missing := _gold_values_missing(recipe)):
        problems.append(
            f"the last step's claim does not name {', '.join(repr(name) for name in missing)}: the last "
            "step concludes the gold, so it names the gold's answer keys and their values as written"
        )
    return problems


def k_direction_problems(recipe: Recipe) -> list[str]:
    """Yield plan C4(i): a K-premise in a DP step's licensed_by may not put a direction word on an entity the
    step concludes about, or the K-premise, not the revealed facts, carries the fork.

    An entity is a name-like term (`_terms`) the step's claim and one K-premise sentence share. The step's
    direction for it is the gold value of a marker or arm the term names (F1/F2), else the direction words of
    the claim's clauses that name it; the K-premise sentence fails when it carries one of those."""
    k_text = {k.id: k.text for k in recipe.k_premises}
    gold = _gold_directions(recipe)
    problems = []
    for step in recipe.steps:
        if not step.is_dp:
            continue
        concluded: dict[str, set[str]] = {}
        for clause in CLAUSE.split(step.claim):
            for term in _terms(clause):
                concluded.setdefault(term, set()).update(gold.get(term) or _directions(clause))
        for kid in step.licensed_by:
            for sentence in SENTENCE.split(k_text.get(kid, "")):
                directions = _directions(sentence)
                if loaded := sorted(t for t in _terms(sentence) if concluded.get(t, set()) & directions):
                    problems.append(
                        f"K-premise {kid} gives a direction for {', '.join(loaded)}, which DP step "
                        f"{step.n} concludes about: a K-premise states general background, never the "
                        "direction a decision point settles; rest that direction on a revealed fact"
                    )
                    break
    return problems


def _gold_directions(recipe: Recipe) -> dict[str, set[str]]:
    """F1/F2: each name-like term of a marker or arm id → the directions its gold value states."""
    kind = recipe.core.get("type")
    values = recipe.gold_answer.get({"marker_directions": "markers", "arm_enum": "arms"}.get(kind, ""))
    if not isinstance(values, dict):
        return {}
    found: dict[str, set[str]] = {}
    for key, value in values.items():
        word = str(value).replace("_", " ")
        classes = _directions(word) | ({word.casefold()} & {"up", "down"})
        for term in _terms(str(key).replace("_", " ")):
            found.setdefault(term, set()).update(classes)
    return found


def _directions(text: str) -> set[str]:
    return {name for name, pattern in DIRECTION_WORDS.items() if pattern.search(text)}


def _critical_problems(recipe: Recipe) -> list[str]:
    """F1/F2 (yield plan C1): the markers or arms a DP settles are critical, so a wrong fork fails s_core."""
    field = {"marker_directions": "markers", "arm_enum": "arms"}.get(recipe.core.get("type"))
    names, critical = _strings(recipe.core.get(field)), _strings(recipe.core.get("critical"))
    if field is None or names is None or critical is None:
        return []
    critical_keys = {grade.fold(name) for name in critical}
    problems = []
    for step in recipe.steps:
        if step.is_dp and (
            loose := [n for n in names if _mentions(step.claim, n) and grade.fold(n) not in critical_keys]
        ):
            problems.append(
                f"DP step {step.n} concludes about {', '.join(loose)}, which core.critical leaves out: "
                f"every {field[:-1]} a decision point settles is critical, so a wrong fork fails the core"
            )
    return problems


def _gold_values_missing(recipe: Recipe) -> list[str]:
    """The gold's core values the last step's claim does not name (review finding 10); F5/F7 are judged."""
    core, gold = recipe.core, recipe.gold_answer
    kind = core.get("type")
    needed: list[Any] = []
    if kind == "choice":
        needed = [gold.get("choice")]
    elif kind in ("marker_directions", "arm_enum"):
        values = gold.get("markers" if kind == "marker_directions" else "arms")
        if isinstance(values, dict):
            by_key = {grade.fold(key): value for key, value in values.items()}
            for name in _strings(core.get("critical")) or []:
                needed += [name, by_key.get(grade.fold(name))]
    elif kind == "ranking":
        ranking = gold.get("ranking")
        if isinstance(ranking, list) and ranking and isinstance(ranking[0], list):
            needed = ranking[0]
    claim = recipe.steps[-1].claim
    names = [name for name in needed if isinstance(name, str)]
    return [name for name in dict.fromkeys(names) if not _mentions(claim, name)]


def text_problems(recipe: Recipe, facts: FactSheet, question: str) -> list[str]:
    """What the solver reads, and what a criterion or the gold rationale says about it."""
    withheld = set(recipe.withheld_fact_ids)
    background = "\n\n".join(premise.text for premise in recipe.premises)
    problems = []
    for n, premise in enumerate(recipe.premises, 1):
        if cited := sorted(withheld & set(premise.fact_ids)):
            problems.append(f"premise {n} cites withheld fact(s) {', '.join(cited)}")

    for fact_id, terms in withheld_terms_in(question, recipe, facts).items():
        problems.append(
            f"the instruction uses {', '.join(repr(term) for term in terms)} from withheld fact {fact_id}, "
            "which no revealed fact contains: reword it without the term; never reveal a fact only to "
            "introduce a word: a fact enters P only if a step uses it"
        )
    folded_question = _fold(question)
    for state, label in recipe.state_labels.items():
        if _fold(label) in folded_question:
            problems.append(f"the instruction names the real end state {label!r}; write {state} instead")
    for cue in sorted({match.group(0).casefold() for match in CUE_WORDS.finditer(background)}):
        problems.append(f"the Background uses the cue {cue!r}: state the evidence neutrally")
    for ref in sorted({match.group(0) for match in FIGURE_REF.finditer(question)}):
        problems.append(f"the instruction refers to a figure, table or panel ({ref!r}): remove the reference")
    for criterion in recipe.criteria:
        text = str(criterion.get("text", ""))
        if match := PAPER_REF.search(text) or FIGURE_REF.search(text):
            problems.append(
                f"criterion {criterion.get('id')} mentions {match.group(0)!r}: a criterion is graded from "
                "the response alone, so it names the biology, not the paper, its authors or figures"
            )
    if match := PAPER_REF.search(recipe.gold_rationale) or FIGURE_REF.search(recipe.gold_rationale):
        problems.append(
            f"the gold rationale mentions {match.group(0)!r}: write it as a solver would, from the "
            "Background alone"
        )

    meta = [(f"premise {n}", premise.text) for n, premise in enumerate(recipe.premises, 1)]
    meta += [(f"criterion {c.get('id')}", str(c.get("text", ""))) for c in recipe.criteria]
    for where, text in meta:
        if match := META_STATEMENT.search(text):
            problems.append(
                f"{where} speaks about the premise set ({match.group(0)!r}): the Background states "
                "observations and a criterion grades an inference, never what the Background leaves out"
            )

    defined = grade.fold(question.split("\n# Answer format", 1)[0])
    for name in core_ids(recipe.core):
        if grade.fold(name) not in defined:
            problems.append(
                f"core names {name!r}, which the Background and Question never define (only the Answer "
                "format shows it): define it there, with its treatment and readout"
            )
    return problems


# ---------------------------------------------------------------------------------- the Question stem


def reasoning_ask(family: str, direction: str | None = None) -> str:
    """The reasoning request the family's contract gives (`REASONING_ASK`); F2 backward asks for each
    assignment."""
    if direction == "backward" and family in REASONING_ASK_BACKWARD:
        return REASONING_ASK_BACKWARD[family]
    return REASONING_ASK[family]


def stem_prose(question: str, core: dict[str, Any]) -> str:
    """The Question (`recipe.question`) as the stem checks read it — `stem_problems` here, the stem check in
    S5: all of it. Only a table's rule rows and a header row that names columns are left out, and only when
    `core` declares answer keys (F1-F4, F6). A header is the first row of its table, followed by a rule row;
    it names columns when every cell is short and asks nothing (`_names_columns`), and is read like any
    other row otherwise. Key-definition lines and table rows stay, so a gloss or an itemising clause cannot
    hide in one; F5 and F7 declare no key and lose nothing."""
    if not core_ids(core):
        return question
    lines = question.splitlines()
    kept = []
    for n, line in enumerate(lines):
        if _piped(line):
            if TABLE_RULE.match(line):
                continue
            first = n == 0 or not _piped(lines[n - 1])
            ruled = n + 1 < len(lines) and TABLE_RULE.match(lines[n + 1]) is not None
            if first and ruled and _names_columns(line):
                continue
        kept.append(line)
    return "\n".join(kept)


def _piped(line: str) -> bool:
    return line.lstrip().startswith("|")


def _names_columns(row: str) -> bool:
    """Does a table's header row only name its columns? Every cell holds at most `HEADER_CELL_WORDS` words
    and no question word, `DIRECTIVE` or reasoning request; a header that holds a clause is read."""
    return all(
        len(cell.split()) <= HEADER_CELL_WORDS
        and not QUESTION_WORD.search(cell)
        and not DIRECTIVE.search(cell)
        and not ASKS_REASONING.search(cell.strip())
        for cell in row.strip().strip("|").split("|")
    )


def _table_row(text: str) -> str | None:
    """The first row of a markdown table in `text`: a line that starts with "|", or the line above a
    pipe-separated rule row (`PIPED_RULE`) when the table is written without its outer pipes."""
    lines = text.splitlines()
    for n, line in enumerate(lines):
        if _piped(line):
            return line
        if PIPED_RULE.match(line):
            return lines[n - 1] if n and "|" in lines[n - 1] else line
    return None


def stem_sentences(text: str) -> list[str]:
    """`text` split at sentence ends and line breaks (`SENTENCE_END`), blanks dropped, and each sentence's
    runs of whitespace (a double space, a tab, a no-break space) folded to one space, so the patterns read
    the words and not their spacing."""
    return [" ".join(part.split()) for part in SENTENCE_END.split(text) if part.strip()]


def stem_problems(recipe: Recipe) -> list[str]:
    """The Question carries the family's fixed request and nothing that itemises what the reasoning settles
    (docs/pipeline.md §3 row S3, *Text*).

    F5/F7: the Question ends with `FIXED_REQUEST[family]` verbatim (whitespace-normalised); the text before
    it holds no reasoning request, no `ITEMISER`, no `DIRECTIVE`, and for F5 no `SHAPE` clause, no embedded
    question and no table; an F5 premise always cites a fact. F1-F4, F6: at least one sentence asks for the
    reasoning, each such sentence ends in `CLOSED_ASK`, and no sentence — the request's own prefix, a key
    definition and a table row included — uses an `ITEMISER` or a `DIRECTIVE`; only a backticked answer key
    and a table header that names columns are not read (`stem_prose`)."""
    if recipe.family not in FIXED_REQUEST:
        return _closed_stem_problems(recipe)
    problems = _fixed_stem_problems(recipe)
    if recipe.family == "F5":
        problems += [
            f"premise {n} cites no fact: an F5 Background block states a revealed fact and cites it (join a "
            "heading to the block it introduces), so nothing the Question may not say sits in the Background "
            "instead"
            for n, premise in enumerate(recipe.premises, 1)
            if not premise.fact_ids
        ]
    return problems


def _fixed_stem_problems(recipe: Recipe) -> list[str]:
    """F5/F7: the verbatim tail, and what the text before it may not hold."""
    family, canon = recipe.family, reasoning_ask(recipe.family, recipe.direction)
    tail = FIXED_REQUEST[family]
    question = recipe.question.strip()
    found = re.search(r"\s+".join(re.escape(word) for word in tail.split()) + "$", question)
    problems = []
    if found is None:
        shape = (
            'the F5 Question is "State the primary mechanism by which <phenomenon>, in one sentence. " '
            "followed by that text, and says nothing about what the sentence covers or which kinds of "
            "entity to list"
            if family == "F5"
            else "it is the same on every F7 task, so add no slot of this task's own (a dose range, a time "
            "window, a cell source)"
        )
        problems.append(
            f"the Question does not end with the {family} contract's fixed request: end it with exactly "
            f"{tail!r}, pasted as written, in place of its own entity, slot and reasoning requests; {shape}; "
            f"{NO_MOVE}"
        )
    head = question[: found.start()] if found else question
    if family == "F5" and (row := _table_row(head)) is not None:
        problems.append(
            f"the F5 Question holds a table ({_shown(row)!r}): an F5 Question is the phenomenon and the "
            "fixed request, nothing else; state arms and their results as Background premises that cite "
            "their facts"
        )
    for sentence in stem_sentences(head):
        if found and ASKS_REASONING.search(sentence):
            problems.append(
                f"the Question asks for reasoning before its fixed request ({_shown(sentence)!r}): the "
                f"contract's request ({canon!r}) is the only one; delete that sentence; {NO_MOVE}"
            )
            continue
        problems += _hint_problems(sentence, recipe.core, canon)
        if family != "F5":
            continue
        asked = _embedded_questions(sentence)
        if shape := SHAPE.search(sentence):
            problems.append(
                f"the Question says what the mechanism sentence must contain ({shape.group(0)!r} in "
                f"{_shown(sentence)!r}): ask for the primary mechanism of the one phenomenon in one sentence "
                f"and for 3 to 6 key entities, and say nothing about what the sentence covers; {NO_MOVE}"
            )
        elif asked:
            problems.append(
                f"the Question asks sub-questions ({', '.join(asked)} in {_shown(sentence)!r}) that name "
                "what the mechanism must decide: ask only for the primary mechanism by which the one "
                "phenomenon arises, in one sentence, and for 3 to 6 key entities (if the word only opens a "
                f"relative clause, write 'that' or 'in which'); {NO_MOVE}"
            )
    return problems


def _closed_stem_problems(recipe: Recipe) -> list[str]:
    """F1-F4, F6: a closed reasoning request, and no itemising clause anywhere in the Question."""
    canon = reasoning_ask(recipe.family, recipe.direction)
    problems = []
    asked = False
    for sentence in stem_sentences(stem_prose(recipe.question, recipe.core)):
        read = _unkeyed(sentence, recipe.core)
        before = None
        if ASKS_REASONING.search(read):
            asked = True
            closed = CLOSED_ASK.search(read.rstrip(". "))
            if closed is None or ASKS_REASONING.search(read[: closed.start()]):
                problems.append(
                    f"the Question's reasoning request is not the contract's closed form "
                    f"({_shown(sentence)!r}): a solver finds the decision points, the Question never lists "
                    f"them. Write exactly {canon!r} and delete the rest of that request; a point the answer "
                    "must settle is settled by a revealed fact in the Background, never by a clause of the "
                    f"Question; {NO_MOVE}"
                )
                continue
            before = closed.start()
        problems += _hint_problems(sentence, recipe.core, canon, before=before)
    if not asked:
        problems.append(f"the Question never asks for the reasoning: end it with {canon!r}")
    return problems


def _hint_problems(
    sentence: str, core: dict[str, Any], canon: str, *, before: int | None = None
) -> list[str]:
    """The `ITEMISER` and `DIRECTIVE` checks on one sentence (on its first `before` characters when it ends
    in the closed request); a backticked answer key is not read."""
    read = _unkeyed(sentence, core)[:before]
    problems = []
    if item := ITEMISER.search(read):
        problems.append(
            f"the Question itemises what the answer must cover ({item.group(0)!r} in {_shown(sentence)!r}): "
            f"keep the estimand and the contract's request ({canon!r}), and delete the itemised clause (if "
            "the word only describes the estimand or the comparator, say that without it); a constraint "
            "the experiment needs (a dose range, a time window) is revealed as a Background premise that "
            f"cites its fact; {NO_MOVE}"
        )
    if hint := DIRECTIVE.search(read):
        problems.append(
            f"the Question tells the solver what to weigh ({hint.group(0)!r} in {_shown(sentence)!r}): a "
            f"solver finds the decision points; delete that sentence; {NO_MOVE}"
        )
    return problems


def _embedded_questions(sentence: str) -> list[str]:
    """The question words of `sentence` that open a sub-question, in order: one after a word that is no
    preposition (`EMBEDDED`; "by which", "during which" and "mechanism which" are relatives, and "the
    mechanism that explains why ..." is the estimand), or one no word stands before (`BARE_QUESTION`: a
    direct question, a list item, after a colon, bracket or dash). A sentence that ends in "?" and holds
    neither is `DIRECT_QUESTION` ("Is catalysis needed?"). The estimand asked as a question
    (`ESTIMAND_QUESTION`) is exempt from the last two."""
    estimand = {match.end() for match in ESTIMAND_RELATIVE.finditer(sentence)}
    found: dict[int, str] = {}
    for match in EMBEDDED.finditer(sentence):
        before, word = match.group(1).casefold(), match.group(2).casefold()
        relative = before in PREPOSITIONS or (
            word == "which" and (before in WHICH_PREPOSITIONS or before == "mechanism")
        )
        if not relative and match.start(2) not in estimand:
            found[match.start(2)] = match.group(2)
    if ESTIMAND_QUESTION.match(sentence) is None:
        for match in BARE_QUESTION.finditer(sentence):
            group = 1 if match.group(1) else 2
            found.setdefault(match.start(group), match.group(group))
        if not found and sentence.rstrip(" \"')”’").endswith("?"):
            return [DIRECT_QUESTION]
    return [found[at] for at in sorted(found)]


def _unkeyed(text: str, core: dict[str, Any]) -> str:
    """`text` with each backticked answer key the core declares blanked: the id cell is never read."""
    ids = {grade.fold(name) for name in core_ids(core)}
    return BACKTICKED.sub(lambda match: "``" if grade.fold(match.group(1)) in ids else match.group(0), text)


def _shown(text: str) -> str:
    return text if len(text) <= SHOWN_CHARS else text[: SHOWN_CHARS - 3] + "..."


# ------------------------------------------------------------------------ the title and abstract


def abstract_copy_problems(recipe: Recipe, question: str, public: Sequence[str]) -> list[str]:
    """question.md shares no run of `COPIED_WORDS` or more words with the paper's title or abstract, case
    and punctuation folded (docs/pipeline.md §3 row S3 *Text*). `public` is (title, abstract). An F5/F7
    architect is shown both as what is already public, and their prose often states a step's conclusion:
    the Background is worded from the facts. One problem per copied run, naming the premise that holds it,
    or every premise that holds a piece of it (`COPIED_WORDS // 2` folded words or more) when the run
    crosses from one premise into the next."""
    parts = [(f"premise {n}", premise.text) for n, premise in enumerate(recipe.premises, 1)]
    parts.append(("the Question", recipe.question))
    problems = []
    for source, name in zip(public, ("title", "abstract"), strict=False):
        for run in shared_runs(question, source, COPIED_WORDS):
            piece = COPIED_WORDS // 2
            holders = [part for part, text in parts if _holds_run(text, run)][:1] or [
                part for part, text in parts if _fragment_runs(_words(text), run.split(), piece)
            ]
            if len(holders) > 1:
                where = f"{_named(holders)} together copy"
                fix = "state each observation from the fact its premise cites, in your own words"
            else:
                where = f"{holders[0] if holders else 'the instruction'} copies"
                fix = (
                    "word it from the fact sheet, never from the title or abstract"
                    if holders == ["the Question"]
                    else "state the observation from the fact it cites, in your own words"
                )
            problems.append(f'{where} the paper\'s {name} ("{run}"): {fix}')
    return problems


def _named(parts: list[str]) -> str:
    """["premise 13", "premise 14"] → "premises 13 and 14"; any other names are joined as they are."""
    if all(part.startswith("premise ") for part in parts):
        parts = [part.removeprefix("premise ") for part in parts]
        return f"premises {', '.join(parts[:-1])} and {parts[-1]}"
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def shared_runs(text: str, source: str, length: int) -> list[str]:
    """The maximal runs of consecutive words of `text` that `source` also holds in that order, as folded
    words (`_words`), in text order. A run is matched on the folded words, so "6-sulfo LacNAc" matches
    "6-sulfo-LacNAc", and counts when it holds `length` or more of them over `length` or more
    whitespace-separated words of `text`: the pieces of one compound name ("α2,6-sialylated-6-sulfo-LacNAc")
    are one word, so naming an entity as the source names it is no copy."""
    words, spans = _spanned_words(text)
    return [
        " ".join(words[start:end])
        for start, end in _fragment_runs(words, _words(source), length)
        if len(set(spans[start:end])) >= length
    ]


def _fragment_runs(words: list[str], known: list[str], length: int) -> list[tuple[int, int]]:
    """The maximal runs of `length` or more consecutive entries of `words` that `known` also holds in that
    order, as (start, end) index pairs."""
    grams = {tuple(known[i : i + length]) for i in range(len(known) - length + 1)}
    runs, start = [], 0
    while start + length <= len(words):
        if tuple(words[start : start + length]) not in grams:
            start += 1
            continue
        end = start + length
        while end < len(words) and tuple(words[end - length + 1 : end + 1]) in grams:
            end += 1
        runs.append((start, end))
        start = end
    return runs


def _spanned_words(text: str) -> tuple[list[str], list[int]]:
    """`_words(text)`, and for each folded word the index of the whitespace-separated word of `text` it is
    a piece of."""
    words, spans = [], []
    for n, token in enumerate(_plain(text).casefold().split()):
        pieces = PLAIN_WORD.findall(token)
        words += pieces
        spans += [n] * len(pieces)
    return words, spans


def _holds_run(text: str, run: str) -> bool:
    return f" {run} " in f" {' '.join(_words(text))} "


def _words(text: str) -> list[str]:
    """`text` as the words a copied run is matched on: `_plain` (accents dropped, Greek letters
    transliterated), case-folded, every character but a letter or a digit a word break."""
    return PLAIN_WORD.findall(_plain(text).casefold())


def has_abstract(paper: PaperText) -> bool:
    """Does the paper have abstract text beyond a heading? Without it nothing can be compared."""
    return ABSTRACT_HEADING.fullmatch(paper.abstract) is None


def _paper(paper_dir: Path) -> PaperText:
    """papers/<paper_id>/paper.json: the paper's text with its sections (title, abstract)."""
    return PaperText.model_validate_json((paper_dir / "paper.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------- the rubric


def criteria_problems(recipe: Recipe, facts: FactSheet, cap: int) -> list[str]:
    """Every rubric lint, in the order the feedback gives them (docs/pipeline.md §3 row S3, *Rubric*).

    The points line comes first and once: `rubric_problems` computes it over the union of the criteria
    `limits_problems`, `scoring_problems` and `refutation_problems` offer to set to 0, so one feedback
    never holds two point assignments, taking any 0-point fix it offers leaves a valid rubric, and the S3
    summary line (its first problem) carries it. A criterion the limits lint flags is not reported again as
    a statement."""
    core_limits, limits = _limits_hits(recipe)
    scoring = _scoring_hits(recipe, facts, skip={cid for cid, _ in limits})
    refuting = _refutation_hits(recipe)
    flagged = limits + scoring
    return (
        rubric_problems(
            recipe,
            cap,
            zero=[cid for cid, _ in flagged + refuting],
            statements=[cid for cid, message in scoring if STATEMENT in message],
        )
        + core_limits
        + [message for _, message in flagged + refuting]
    )


def rubric_problems(
    recipe: Recipe, cap: int, zero: Iterable[str] = (), *, statements: Iterable[str] = ()
) -> list[str]:
    """The judge points' spread (yield plan B7/C3) and the gold rationale's length.

    At least `MIN_SCORING` non-core criteria carry points, and none carries more than
    `MAX_CRITERION_PERCENT` of them. `zero` names the criteria another rubric lint asks to set to 0 points:
    the feedback's one points line (`points_advice`) is computed with them at 0 and folded into the cap
    line, or stands alone when nothing is over the cap yet. `statements` names those of them flagged as a
    statement, which may be rewritten instead."""
    points = {str(c.get("id")): c["points"] for c in recipe.criteria if _scores(c)}
    zero = [cid for cid in dict.fromkeys(map(str, zero)) if cid in points]
    total = sum(points.values())
    over = [cid for cid, share in points.items() if share * 100 > total * MAX_CRITERION_PERCENT]
    problems = []
    if 0 < len(points) < MIN_SCORING:
        problems.append(points_advice(recipe, zero, statements=statements))
    elif over:
        first, rest = over[0], over[1:]
        also = f", as {'does' if len(rest) == 1 else 'do'} {', '.join(rest)}" if rest else ""
        problems.append(
            f"criterion {first} carries {points[first]} of the {total} judge points "
            f"({points[first] / total:.0%}), over the {MAX_CRITERION_PERCENT}% cap{also}: "
            + _points_sentence(recipe, zero, state=bool(zero), statements=statements)
        )
    elif zero:
        advice = points_advice(recipe, zero, statements=statements)
        problems.append(f"judge points after the criterion fixes below: {advice}")
    words = len(recipe.gold_rationale.split())
    if words > cap:
        problems.append(f"the gold rationale has {words} words, over the {cap}-word cap: shorten it")
    return problems


def points_advice(recipe: Recipe, zero_ids: Iterable[str] = (), *, statements: Iterable[str] = ()) -> str:
    """One sentence: the points that keep the rubric valid once the criteria in `zero_ids` carry 0 points
    (S3's rubric lints and V5's feedback share it; docs/pipeline.md §2 interfaces).

    It says that the other points can stay, or gives the nearest assignment under which no criterion
    exceeds the cap and the criteria on DP steps keep more than half (`nearest_points`), or — when fewer
    than `MIN_SCORING` scoring criteria would remain — how to reach four without padding the rubric.
    `statements` names the criteria of `zero_ids` that S3 flagged as a statement: only for those does the
    last case offer a rewrite as an inference, and it names them."""
    return _points_sentence(recipe, zero_ids, state=True, statements=statements)


def _points_sentence(
    recipe: Recipe, zero_ids: Iterable[str], *, state: bool, statements: Iterable[str] = ()
) -> str:
    """`points_advice`; `state=False` leaves out the clause that restates the points and what is over the
    cap (the cap line has just said it)."""
    zero = set(map(str, zero_ids))
    scoring = [c for c in recipe.criteria if _scores(c)]
    keep = [c for c in scoring if str(c.get("id")) not in zero]
    zeroed = [str(c.get("id")) for c in scoring if str(c.get("id")) in zero]
    ids, points = [str(c.get("id")) for c in keep], [c["points"] for c in keep]
    dp_steps = {step.n for step in recipe.steps if step.is_dp}
    dp_ids = {str(c.get("id")) for c in keep if type(c.get("step")) is int and c["step"] in dp_steps}
    lead = f"with {', '.join(zeroed)} at 0 points " if zeroed else ""
    listed = _listed(ids, points) or "none"
    cap = f"{MAX_CRITERION_PERCENT}% cap"
    if len(keep) < MIN_SCORING:
        uses = [c for c in keep if str(c.get("text", "")).lstrip().casefold().startswith("uses")]
        largest = max(uses, key=lambda c: c["points"], default=None)
        named = (
            f" ({largest.get('id')}, {largest['points']} point{'' if largest['points'] == 1 else 's'}, is "
            "the largest)"
            if largest
            else ""
        )
        carry = "criterion carries" if len(keep) == 1 else "criteria carry"
        stated = [cid for cid in zeroed if cid in set(map(str, statements))]
        rewrite = (
            f"rewrite a criterion flagged as a statement ({', '.join(stated)}) as the inference it grades, "
            "or "
            if stated
            else ""
        )
        return (
            f"{lead}only {len(keep)} judged {carry} points ({listed}), and fewer than {MIN_SCORING} "
            f'can never keep each within the {cap}: {rewrite}split a two-claim "Uses" '
            f"criterion{named} into its atomic inferences, then give {MIN_SCORING} or more criteria "
            "near-equal points (for example 3 each); never add a caveat, a restated premise or a citation "
            f"criterion to reach {MIN_SCORING}"
        )
    total = sum(points)
    stay = f"{listed}: {total} points, largest {max(points) / total:.0%}"
    if _fits(ids, points, dp_ids):
        return f"{lead}the {'other ' if zeroed else ''}points can stay ({stay})"
    limit = total * MAX_CRITERION_PERCENT
    over = [cid for cid, share in zip(ids, points, strict=True) if share * 100 > limit]
    why = f"puts {', '.join(over)} over the {cap}" if over else "leaves the criteria on DP steps half or less"
    described = f"{lead}the judged points are {listed} ({total}), which {why}: " if state else ""
    new = nearest_points(ids, points, dp_ids)
    if new is not None:
        dp_share = f", criteria on DP steps {_on_dp(ids, new, dp_ids):.0%}" if dp_ids else ""
        return (
            f"{described}change the points to {_listed(ids, new)} ({sum(new)} points, largest "
            f"{max(new) / sum(new):.0%}{dp_share}), or split a criterion into atomic criteria"
        )
    # No assignment within reach keeps the DP steps above half: meet the cap, and say what the DP steps need.
    new = nearest_points(ids, points) if over else points
    if new is None:
        return f"{described}re-spread the points so that none exceeds {MAX_CRITERION_PERCENT}%"
    change = (
        f"{described}change the points to {_listed(ids, new)} ({sum(new)} points, largest "
        f"{max(new) / sum(new):.0%})"
        if over
        else f"{lead}the {'other ' if zeroed else ''}points stay within the {cap} ({stay})"
    )
    return (
        f"{change}; the criteria on DP steps then hold {_on_dp(ids, new, dp_ids):.0%}, and they should hold "
        'more than half, so split a DP step\'s "Uses" criterion into its atomic inferences'
    )


def _on_dp(ids: list[str], points: list[int], dp_ids: Set[str]) -> float:
    """The share of `points` that sits on DP steps."""
    return sum(share for cid, share in zip(ids, points, strict=True) if cid in dp_ids) / sum(points)


def nearest_points(
    ids: list[str], points: list[int], dp_ids: Set[str] = frozenset(), max_moves: int = MAX_POINT_MOVES
) -> list[int] | None:
    """The closest points to `points` — fewest ±1 moves, each criterion staying in 1..MAX_POINTS — under
    which no criterion exceeds the cap and the criteria on DP steps (`dp_ids`) keep more than half; among
    those, the smallest change of the total, raising before lowering. None for fewer than `MIN_SCORING`
    criteria, or when `max_moves` moves reach no such assignment.

    Advice only: the DP share reads each criterion's `step`, which the architect sets and no lint checks."""
    if len(points) < MIN_SCORING:
        return None
    if len(points) > WIDE_RUBRIC:  # the search grows fast with the number of criteria
        max_moves = min(max_moves, WIDE_RUBRIC_MOVES)
    for moves in range(max_moves + 1):
        spreads = _spreads(len(points), moves)
        moved = ([p + d for p, d in zip(points, deltas, strict=True)] for deltas in spreads)
        moved = (cand for cand in moved if all(1 <= share <= MAX_POINTS for share in cand))
        fits = [cand for cand in moved if _fits(ids, cand, dp_ids)]
        if fits:
            return min(
                fits,
                key=lambda cand: (
                    abs(sum(cand) - sum(points)),
                    [p - c for c, p in zip(cand, points, strict=True)],
                ),
            )
    return None


def _spreads(n: int, moves: int) -> Iterable[tuple[int, ...]]:
    """Every way to spread exactly `moves` unit changes, up or down, over `n` criteria."""
    if n == 0:
        if moves == 0:
            yield ()
        return
    for delta in range(-moves, moves + 1):
        for rest in _spreads(n - 1, moves - abs(delta)):
            yield (delta, *rest)


def _fits(ids: list[str], points: list[int], dp_ids: Set[str]) -> bool:
    """No criterion over the cap, and the criteria on DP steps (when any is known) above half."""
    total = sum(points)
    on_dp = sum(share for cid, share in zip(ids, points, strict=True) if cid in dp_ids)
    return (
        total > 0
        and all(share * 100 <= total * MAX_CRITERION_PERCENT for share in points)
        and (not dp_ids or 2 * on_dp > total)
    )


def _listed(ids: list[str], points: list[int]) -> str:
    return ", ".join(f"{cid} {share}" for cid, share in zip(ids, points, strict=True))


def _scores(criterion: dict[str, Any]) -> bool:
    """A scoring criterion: non-core, with points above 0 (a judge criterion that can change s_judge)."""
    return not criterion.get("core") and type(criterion.get("points")) is int and criterion["points"] > 0


def is_limits(criterion: dict[str, Any], recipe: Recipe) -> bool:
    """A limits criterion: capability `uncertainty`, or a text that states a limit of the evidence
    (`limit_phrase`) whatever its capability. Structural exception: in F3 a criterion whose text names two
    or more arms of one gold tie set grades the answer, not a limit."""
    text = str(criterion.get("text", ""))
    if criterion.get("capability") != "uncertainty" and limit_phrase(text) is None:
        return False
    ranking = recipe.gold_answer.get("ranking") if recipe.family == "F3" else None
    return not any(
        isinstance(tie, list) and sum(isinstance(arm, str) and _mentions(text, arm) for arm in tie) >= 2
        for tie in (ranking if isinstance(ranking, list) else [])
    )


def limit_phrase(text: str) -> str | None:
    """The words of a criterion text that state a limit of the evidence (`LIMITS_KEY`), None when it states
    none. The evidence clause of an inference criterion (`EVIDENCE_CLAUSE`) is not read: "Uses the
    observation that the dead mutant does not show weaker repression to conclude ..." reports a result."""
    match = LIMITS_KEY.search(EVIDENCE_CLAUSE.sub(" to conclude", text))
    return " ".join(match.group(0).split()) if match else None


def limits_problems(recipe: Recipe) -> list[str]:
    """Limits criteria carry no points (docs/pipeline.md §3 row S3, *Rubric*): a non-core limits criterion
    (`is_limits`) has 0 points, and no core criterion is a limits criterion. No Question may ask for limits
    and no share of the score is set aside for them."""
    core, scoring = _limits_hits(recipe)
    return core + [message for _, message in scoring]


def _limits_hits(recipe: Recipe) -> tuple[list[str], list[tuple[str, str]]]:
    """(the core problems, [(criterion id, problem)] for each scoring non-core limits criterion)."""
    core, scoring = [], []
    for criterion in recipe.criteria:
        if not is_limits(criterion, recipe):
            continue
        cid, text = str(criterion.get("id")), str(criterion.get("text", ""))
        if criterion.get("core"):
            core.append(
                f"criterion {cid} is a core criterion that grades a statement of what the evidence leaves "
                "open: the core grades the essential elements of the answer the Question asks for; make it "
                "a non-core 0-point criterion, or reword it to the element it should grade"
            )
        elif _scores(criterion):
            if (phrase := limit_phrase(text)) is None:
                retag = (
                    "; if its text names no limit of the evidence it is mis-tagged: give it the capability "
                    "that names what it grades (direction, comparison, control-logic, mechanism or design)"
                )
            elif criterion.get("capability") != "uncertainty":
                retag = (
                    f'; its text states a limit of the evidence ("{phrase}") whatever its capability says, '
                    "so a new tag clears nothing"
                )
            else:
                retag = ""
            scoring.append(
                (
                    cid,
                    f"criterion {cid} ({criterion['points']} points, capability "
                    f"{criterion.get('capability')}) grades a statement of what the evidence leaves open, "
                    "which no Question asks for: set its points to 0 or delete it; a limits statement never "
                    f"carries points{retag}",
                )
            )
    return core, scoring


def shown_grounding(
    criterion: dict[str, Any], recipe: Recipe, facts: FactSheet
) -> tuple[str, int | None, str | None] | None:
    """Where the solver is shown what grounds a criterion: ("question", None, None) when its `instruction`
    quote lies in the Question, ("premise", n, fact id) when the quote lies in premise n or in the quote of
    a fact premise n cites (n is None for an `instruction` quote no premise holds), None for a K-premise, a
    withheld fact or no quote."""
    grounding = criterion.get("grounding")
    if not isinstance(grounding, dict) or not (quote := normalize(str(grounding.get("quote") or ""))):
        return None
    if grounding.get("source") == "instruction":
        if quote in normalize(recipe.question):
            return ("question", None, None)
        held = (n for n, premise in enumerate(recipe.premises, 1) if quote in normalize(premise.text))
        return ("premise", next(held, None), None)
    if grounding.get("source") == "paper":
        by_id = {fact.fact_id: fact for fact in facts.facts}
        for n, premise in enumerate(recipe.premises, 1):
            for fact_id in premise.fact_ids:
                if fact_id in by_id and quote in normalize(by_id[fact_id].quote):
                    return ("premise", n, fact_id)
    return None


def scoring_problems(recipe: Recipe, facts: FactSheet) -> list[str]:
    """Points pay for inference only (docs/pipeline.md §3 row S3, *Rubric*): every scoring non-core
    criterion says what is concluded from what (`INFERENCE_FORM`), whatever grounds it, and none is grounded
    in the Question's own wording. A criterion `limits_problems` flags is not reported again. Structural
    exception: F6's `state` is an answer field the core does not score, so the criterion that names the gold
    state grades the answer (the F6 contract) and may state it.

    A wording test: a premise restated in inference form ("Uses X to conclude X") passes it."""
    skip = {cid for cid, _ in _limits_hits(recipe)[1]}
    return [message for _, message in _scoring_hits(recipe, facts, skip)]


def _scoring_hits(recipe: Recipe, facts: FactSheet, skip: Set[str]) -> list[tuple[str, str]]:
    """[(criterion id, problem)] for `scoring_problems`, leaving out the ids in `skip`."""
    hits = []
    state = recipe.gold_answer.get("state") if recipe.family == "F6" else None
    state = state if isinstance(state, str) else ""
    for criterion in recipe.criteria:
        cid, text = str(criterion.get("id")), str(criterion.get("text", ""))
        if not _scores(criterion) or cid in skip:
            continue
        shown = shown_grounding(criterion, recipe, facts)
        paid = f"criterion {cid} ({criterion['points']} points)"
        if shown is not None and shown[0] == "question":
            quote = " ".join(str(criterion["grounding"]["quote"]).split()[:QUOTED_WORDS])
            hits.append(
                (
                    cid,
                    f'{paid} is grounded in the Question\'s own wording ("{quote}"), so it pays for '
                    "repeating the task statement: set it to 0 points, or replace it with a criterion for "
                    "an inference the Question does not already state, grounded in the fact or K-premise "
                    "that licenses that inference (the same text under a new grounding is not a fix)",
                )
            )
        elif not INFERENCE_FORM.search(text) and not _names_state(text, state):
            where = ""
            if shown is not None and shown[1] is not None:
                fact = f", fact {shown[2]}" if shown[2] else ""
                opening = " ".join(recipe.premises[shown[1] - 1].text.split()[:QUOTED_WORDS])
                where = (
                    f"; its grounding quote lies in premise {shown[1]}{fact} (the premise that opens "
                    f'"{opening}")'
                )
            step = criterion.get("step")
            claim = f"the claim of step {step}" if type(step) is int else "a step's claim"
            hits.append(
                (
                    cid,
                    f"{paid} {STATEMENT}: its text names no evidence used and "
                    f'no conclusion drawn{where}. Write it as the inference it grades ("Uses <observation> '
                    f'to conclude <{claim}>" or "Rejects <the wrong alternative> because <observation>"), '
                    'or set it to 0 points as a "Recognizes ..." notice criterion',
                )
            )
    return hits


def _names_state(text: str, state: str) -> bool:
    """F6: does `text` name the gold `state` as whole words, singular or plural? ("Th1" is not named by
    "Th17 cells"; "regulatory T cell" is named by "regulatory T cells".)"""
    folded, key = (_fold(part).replace("_", " ") for part in (text, state))
    return bool(key) and re.search(rf"(?<![^\W_]){re.escape(key)}(?:e?s)?(?![^\W_])", folded) is not None


def refutation_problems(recipe: Recipe) -> list[str]:
    """A scoring criterion with explicit refutation wording (`REFUTATION`: Rejects, Rules out, Excludes ...)
    grades the rejection of a decision point's wrong alternative, so its `step` is a DP step
    (docs/pipeline.md §3 row S3, *Rubric*)."""
    return [message for _, message in _refutation_hits(recipe)]


def _refutation_hits(recipe: Recipe) -> list[tuple[str, str]]:
    """[(criterion id, problem)] for `refutation_problems`: the problem offers 0 points, so
    `criteria_problems` counts the criterion in its points line."""
    dp_steps = [step.n for step in recipe.steps if step.is_dp]
    hits = []
    for criterion in recipe.criteria:
        step = criterion.get("step")
        if not _scores(criterion) or (type(step) is int and step in dp_steps):
            continue
        if wording := REFUTATION.search(str(criterion.get("text", ""))):
            graded = f"step {step}" if step is not None else "no step"
            hits.append(
                (
                    str(criterion.get("id")),
                    f"criterion {criterion.get('id')} requires rejecting an alternative "
                    f"({wording.group(0)!r}) but grades {graded}, which is not a decision point: attach it "
                    "to the DP whose wrong_alternative it rejects "
                    f"(DP steps: {', '.join(map(str, dp_steps)) or 'none'}), or set it to 0 points; if the "
                    "word describes the biology and not an alternative being rejected, reword it",
                )
            )
    return hits


def open_book_problems(recipe: Recipe, distinctive: Set[str]) -> list[str]:
    """The backward revealed outcome, and open_book.redacted (review findings 5, 6, 14)."""
    problems = []
    if recipe.direction == "backward":
        outcome = normalize(recipe.revealed_outcome or "")
        if not outcome:
            problems.append(
                "revealed_outcome is empty: a backward recipe sets it to the observed outcome exactly as "
                "the outcome premise states it"
            )
        elif not any(outcome in normalize(premise.text) for premise in recipe.premises):
            problems.append("no premise states revealed_outcome verbatim: copy it from the outcome premise")

    redacted, quote = normalize(recipe.open_book.redacted), normalize(recipe.open_book.target_quote)
    need = marks_for(recipe)
    for key in need:
        if WITHHELD_MARKS[key] not in redacted:
            problems.append(
                f"open_book.redacted must replace the withheld {key} with {WITHHELD_MARKS[key]!r}"
            )
    if wrong := [mark for key, mark in WITHHELD_MARKS.items() if key not in need and mark in redacted]:
        problems.append(
            f"open_book.redacted uses {', '.join(wrong)}, which this task does not withhold: use only "
            + " and ".join(WITHHELD_MARKS[key] for key in need)
        )
    if quote and quote in redacted:
        problems.append(
            "open_book.redacted still contains the whole target_quote: replace the withheld part of it "
            "with the marker instead of adding one"
        )
    elif MARK.search(redacted) and not _replaces_spans(redacted, quote):
        problems.append(
            "open_book.redacted is not target_quote with spans replaced: keep the quote's own text, in "
            "order, around each marker, and let each marker stand for a non-empty part of it"
        )
    kept = MARK.sub(" ", redacted)
    leaked = sorted(token for token in distinctive if _has_token(kept, token))
    if recipe.family == "F5":
        if len(leaked) >= MECHANISM_SHARED:
            problems.append(
                f"open_book.redacted still states the withheld mechanism ({', '.join(leaked)}): put the "
                "clause that explains the result inside [mechanism withheld]"
            )
    elif leaked:
        problems.append(
            f"open_book.redacted still names the withheld perturbation ({', '.join(leaked)}): put it "
            "inside the marker"
        )
    return problems


def marks_for(recipe: Recipe) -> list[str]:
    """The WITHHELD_MARKS keys a recipe's redaction uses: what its target withholds from the evidence."""
    if recipe.family == "F5":
        return ["mechanism"]
    if recipe.family == "F7":
        return ["experiment", "result"]
    return ["perturbation"] if recipe.direction == "backward" else ["result"]


def perturbation_tokens(seed: Seed, paper_dir: Path) -> set[str]:
    """The token keys (`_token_keys`) of the target triplets' perturbation that the other arms' perturbations
    (backward: the distractors; F7: the context arms) and the target's start state, species and assay do not
    share — what names the withheld perturbation. The target's context is not subtracted: backward and F7,
    it often names the perturbation (review finding 4)."""
    rows = _triplets(paper_dir)
    targets = [rows[index] for index in seed.target]
    others = [rows[index] for index in seed.distractors or seed.context]
    shared = _token_keys(" ".join(row.description_of_perturbation for row in others))
    shared |= _token_keys(" ".join(getattr(row, name) for row in targets for name in SETUP_FIELDS))
    return _token_keys(" ".join(row.description_of_perturbation for row in targets)) - shared


def mechanism_tokens(recipe: Recipe, facts: FactSheet, seed: Seed, paper_dir: Path) -> set[str]:
    """F5: the content tokens (`select.tokens`, whole, so a compound counts once) of the target triplets'
    `mechanism` and the target facts' statements — what states the withheld mechanism."""
    rows = _triplets(paper_dir)
    sheet = {fact.fact_id: fact for fact in facts.facts}
    texts = [rows[index].mechanism for index in seed.target if index in rows]
    texts += [sheet[fact_id].statement for fact_id in recipe.target_fact_ids if fact_id in sheet]
    return select.tokens(" ".join(texts))


def _token_keys(text: str) -> set[str]:
    """`select.tokens` of `text`, each also without its hyphens, slashes and dots (over-expression →
    overexpression) and split into its parts of three characters or more (CD22R130A-expressing →
    cd22r130a, expressing), so a name matches however the redaction writes the compound."""
    keys = set()
    for token in select.tokens(text):
        parts = COMPOUND.split(token)
        keys |= {token, "".join(parts), *(part for part in parts if len(part) >= 3)}
    return keys


def _replaces_spans(redacted: str, quote: str) -> bool:
    """Is `redacted` the quote's own text in order, with each marker standing for a non-blank span of it?"""
    parts = [re.escape(part.strip()) for part in MARK.split(redacted)]
    return re.search(r"\s*\S.*?\s*".join(parts), quote) is not None


def _has_token(text: str, token: str) -> bool:
    """Is `token` a whole word of `text`, as written or with the text's hyphens removed (CD22
    over-expression keeps "overexpression")?"""
    folded = text.casefold()
    return any(
        re.search(rf"(?<![^\W_]){re.escape(token)}(?![^\W_])", variant) is not None
        for variant in (folded, folded.replace("-", ""))
    )


def core_ids(core: dict[str, Any]) -> list[str]:
    """Every name the answer contract declares: markers, arms, options, and their classes or values."""
    return [
        name
        for key in ("markers", "arms", "options", "classes", "values")
        for name in _strings(core.get(key)) or []
    ]


def _strings(value: Any) -> list[str] | None:
    """`value` when it is a list of strings, else None (a malformed core field)."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


def _mentions(text: str, name: str) -> bool:
    """Does `text` name `name` as a whole word, case-folded, with '_' and a space interchangeable?"""
    folded, key = (_fold(part).replace("_", " ") for part in (text, name))
    return bool(key) and re.search(rf"(?<![^\W_]){re.escape(key)}(?![^\W_])", folded) is not None


# ---------------------------------------------------------------------------------- withheld terms


def withheld_terms_in(
    text: str, recipe: Recipe, facts: FactSheet, *, exempt_text: str = ""
) -> dict[str, list[str]]:
    """withheld fact id → its distinctive terms that `text` (question.md, or a K-premise) uses.

    A term is a name-like word or a quantity (`_terms`). Distinctive = in no revealed fact (statement or
    quote), not declared by the answer contract (`core`), and not on a line of `text` whose first token is
    a backticked id the core declares (the line "1. `ms54_protac` — MS54, a PROTAC ..." defines a key;
    its quantities stay distinctive). Backward, the solver is shown the observed outcome, so the terms of
    `revealed_outcome` are exempt too (PLAN §1, backward rule 2); a premise that cites no fact is not, or
    dropping a premise's fact ids would launder a withheld fact.
    `exempt_text` exempts its terms as well: V3 passes question.md, so a K-premise may use a word the
    solver already reads."""
    revealed = recipe.revealed_fact_ids()
    sheet = {fact.fact_id: fact for fact in facts.facts}
    exempt = _terms(json.dumps(recipe.core, ensure_ascii=False)) | _terms(exempt_text)
    exempt |= _key_terms(text, recipe)
    exempt |= _union(_fact_terms(fact) for fact_id, fact in sheet.items() if fact_id in revealed)
    if recipe.direction == "backward":
        exempt |= _terms(recipe.revealed_outcome or "")
    used = _terms(text)
    found = {}
    for fact_id in recipe.withheld_fact_ids:
        if fact_id in sheet and (terms := sorted((_fact_terms(sheet[fact_id]) - exempt) & used)):
            found[fact_id] = terms
    return found


def _fact_terms(fact: Fact) -> set[str]:
    return _terms(f"{fact.statement} {fact.quote}")


def _key_terms(text: str, recipe: Recipe) -> set[str]:
    """The name-like terms of every line of `text` whose first token is a backticked id the core declares;
    a quantity on such a line is not exempt."""
    ids = {grade.fold(name) for name in core_ids(recipe.core)}
    return _union(
        _terms(line) - _quantities(_plain(line))
        for line in text.splitlines()
        if (match := KEY_LINE.match(line)) and grade.fold(match.group(1)) in ids
    )


def _terms(text: str) -> set[str]:
    """The name-like words and the quantities of `text`, case-folded (yield plan B1).

    Greek letters are transliterated (NF-κB → NF-kB) and accents dropped. Words split at every character
    but a letter, a digit or a hyphen, so a slash, underscore or colon joins two names (FGF2/FGFR1, the arm
    id Il1b_LPS) and an arm the contract declares exempts the names it is built from. A hyphen joins the
    short parts of one name (`_glue`: IL-9 → il9, COX-2 → cox2) and separates the others (PD173074-treated
    → pd173074, treated), and a plural `s` after a capital or a digit is dropped (EVs → ev, MSCs → msc).
    A word is name-like when it has three characters or more, does not start with a digit, and holds a
    digit or an inner capital (CD8, RelA, SGC3027); plain words are left to the critic, since common words
    would fire on every task, and the GENERIC_TERMS (qPCR, EdU, eGFP, ...) never count."""
    text = _plain(text)
    found = _quantities(text)
    for chunk in WORD.findall(text):
        for word in _glue(chunk.split("-")):
            if word.endswith("s") and len(word) > 1 and (word[-2].isupper() or word[-2].isdigit()):
                word = word[:-1]
            if len(word) < 3 or word[0].isdigit():
                continue
            if any(char.isdigit() for char in word) or any(char.isupper() for char in word[1:]):
                found.add(word.casefold())
    return found - GENERIC_TERMS


def _plain(text: str) -> str:
    """`text` normalized, accents dropped and Greek letters transliterated, as `_terms` reads it."""
    text = "".join(c for c in unicodedata.normalize("NFKD", normalize(text)) if not unicodedata.combining(c))
    return text.translate(GREEK)


def _quantities(plain: str) -> set[str]:
    return {match.replace(" ", "") for match in QUANTITY.findall(plain)}


def _glue(parts: list[str]) -> list[str]:
    """The words of one hyphenated chunk. A short part (under three characters, or starting with a digit)
    joins the short parts next to it (anti-PD-1 → anti, PD1), and one left alone joins the part before it
    (COX-2 → COX2, TGF-b-induced → TGFb, induced), or the part after it when it comes first (T-cell)."""
    merged: list[str] = []
    for part in parts:
        if merged and _short(part) and _short(merged[-1]):
            merged[-1] += part
        else:
            merged.append(part)
    words: list[str] = []
    carry = ""
    for part in merged:
        part, carry = carry + part, ""
        if not _short(part):
            words.append(part)
        elif words:
            words[-1] += part
        else:
            carry = part
    return [*words, carry] if carry else words


def _short(part: str) -> bool:
    return len(part) < 3 or part[0].isdigit()


def _union(sets: Iterable[set[str]]) -> set[str]:
    return set().union(*sets)


# ------------------------------------------------------------------------------------------- leak


@dataclass(frozen=True)
class LeakClaim:
    """One claim the leak gate votes. `id` is "target", "gold" or "core:<criterion id>"; `kind` picks the
    prompt and vote shape (`select.ENTAILMENT_KINDS`); `role` tells a graded vote what the claim is."""

    id: str
    kind: str
    role: str
    text: str


def leak_gate(ctx: Context, cand: Candidate) -> GateResult:
    """Do the title and abstract already state this candidate's target, or what its core grades?
    (docs/pipeline.md §3 row leak.)

    The target claim is voted first: entailed is fatal, and nothing else is voted. F5 and F7 then vote the
    gold sentence and every core criterion as graded claims. A public core criterion fails the version
    with feedback, never fatally; anything else passes, and what the votes found is in `details`. A graded
    claim is looked up in the saved verdicts by its text, case and whitespace folded (`_fold`, as
    `public_core_problems` matches it), so a criterion that returns with only its case or spacing changed
    keeps its verdict and is not voted again. Raises
    `StageError` when the paper has no abstract or a claim got no usable vote: a leak gate that did not
    run must not read as a pass."""
    tag = f"{cand.tag}/leak"
    paper = _paper(cand.paper_dir)
    if not has_abstract(paper):
        raise StageError(
            f"leak {tag}: papers/{cand.seed.paper_id}/paper.json has no abstract text, so there is "
            "nothing to compare the task with"
        )
    claims = leak_claims(cand)
    bindings = {kind: select.vote_binding(ctx, kind) for kind in LEAK_FILES}
    paths = {kind: leak_votes_path(cand.dir.parent, kind) for kind in LEAK_FILES}
    saved: dict[str, dict[str, Entailment | None]] = {
        kind: dict(select.read_leak_votes(paths[kind], bindings[kind]))
        for kind in {claim.kind for claim in claims}
    }
    for claim in claims:  # the same graded text under another case or spacing is the same claim
        verdicts = saved[claim.kind]
        if claim.kind == "graded" and claim.text not in verdicts:
            same = next((v for text, v in verdicts.items() if _fold(text) == _fold(claim.text)), None)
            if same is not None:
                verdicts[claim.text] = same
    known = {kind: set(verdicts) for kind, verdicts in saved.items()}

    def cast(batch: list[LeakClaim]) -> None:
        groups: dict[tuple[str, str], list[str]] = {}
        for claim in batch:
            groups.setdefault((claim.kind, claim.role), []).append(claim.text)
        for (kind, role), texts in groups.items():
            # the defaults are left unsaid, so a target vote is called exactly as S0's are
            how = {} if (kind, role) == ("result", "") else {"kind": kind, "role": role}
            select.vote_claims(
                ctx, texts, paper, saved[kind], path=paths[kind], tag=tag, binding=bindings[kind], **how
            )
        if unvoted := [claim.id for claim in batch if saved[claim.kind].get(claim.text) is None]:
            raise StageError(f"leak {tag}: no usable checker vote on {', '.join(unvoted)}")

    cast(claims[:1])
    target = saved["result"][claims[0].text]
    assert target is not None
    voted = claims[:1]
    if not target.entailed and len(claims) > 1:
        cast(claims[1:])
        voted = claims
    public_text = f"{paper.title}\n{paper.abstract}"
    rows = [
        _claim_row(claim, saved[claim.kind][claim.text], claim.text in known[claim.kind], public_text)
        for claim in voted
    ]
    decision = leak_decision({row["id"]: row["state"] for row in rows})
    hits = sum(vote.get("verdict") == "entailed" for vote in target.votes)
    summary = f"{hits}/{len(target.votes)} checker votes find the target in the title or abstract"
    if decision == "feedback":
        summary = leak_summary(rows)
    elif decision == "pass" and len(rows) > 1:
        summary += f"; {_graded_counts(rows)}"
    return GateResult(
        gate="leak",
        passed=decision == "pass",
        summary=summary,
        feedback=leak_feedback(rows) if decision == "feedback" else None,
        fatal=decision == "fatal",
        details={
            "claim": claims[0].text,
            "votes": target.votes,
            "claims": rows,
            "public": [row["id"] for row in rows if row["state"] == "public"],
            "partial": [row["id"] for row in rows if row["state"] == "partial"],
            "decision": decision,
        },
        cost_usd=ctx.ledger.spent(tag=tag),
    )


def leak_claims(cand: Candidate) -> list[LeakClaim]:
    """What the leak gate votes, the target first: `leak_claim`, then for F5 the gold sentence and for F5
    and F7 the text of each `core: true` criterion. F7's `experiment` is not voted: it is a protocol whose
    elements the core criteria already split up. S3 has passed, so the rubric is valid; the type checks
    only keep a malformed recipe from raising."""
    recipe = cand.recipe
    claims = [LeakClaim("target", "result", "", leak_claim(cand))]
    if recipe.family not in MECHANISM_FAMILIES:
        return claims
    gold = recipe.gold_answer.get("mechanism_primary") if isinstance(recipe.gold_answer, dict) else None
    if recipe.family == "F5" and isinstance(gold, str) and gold.strip():
        claims.append(LeakClaim("gold", "graded", GOLD_ROLE, gold.strip()))
    for criterion in recipe.criteria:
        text = criterion.get("text")
        if criterion.get("core") is True and isinstance(text, str) and text.strip():
            claims.append(LeakClaim(f"core:{criterion.get('id')}", "graded", CORE_ROLE, text.strip()))
    return claims


def claim_state(verdict: Entailment) -> str:
    """One claim's votes as a state: "public" when most usable votes are `entailed` (`Entailment.entailed`),
    "partial" (partly stated) when it is not public and most are `entailed` or `partial`, else "clear"."""
    if verdict.entailed:
        return "public"
    usable = [vote for vote in verdict.votes if vote.get("verdict") in select.USABLE_VERDICTS]
    stated = sum(vote["verdict"] in ("entailed", "partial") for vote in usable)
    return "partial" if stated * 2 > len(usable) else "clear"


def leak_decision(states: Mapping[str, str]) -> str:
    """The gate's decision from its claims' states (`claim_state`), by claim id:

    "fatal"     the target is public: no revision can unpublish a result
    "feedback"  a core criterion is public: a revision can re-scope the core, or withdraw
    "pass"      otherwise — a public gold sentence alone (the criteria are what the judge grades) and
                partly stated claims are recorded, not failed"""
    if states.get("target") == "public":
        return "fatal"
    if any(state == "public" for claim_id, state in states.items() if claim_id.startswith("core:")):
        return "feedback"
    return "pass"


def leak_summary(rows: Sequence[Mapping[str, Any]]) -> str:
    """The one line of a failed leak, which `run.revision_feedback` shows beside a later version's recipe
    (AVOID / FIXED): it quotes what the title and abstract state, cut to about `SUMMARY_QUOTE_CHARS`, and
    never a criterion id, because ids change text between versions."""
    sentences = dict.fromkeys(
        " ".join(sentence.split())
        for row in rows
        if row["state"] == "public" and row["id"].startswith("core:")
        for sentence in row["stated"]
    )
    shown, room = [], SUMMARY_QUOTE_CHARS
    for sentence in sentences:
        if shown and len(sentence) > room:
            break
        shown.append(sentence if len(sentence) <= room else sentence[:room].rstrip() + "...")
        room -= len(sentence)
    if not shown:
        return "the title and abstract already state what a core criterion grades"
    quoted = ", ".join(f'"{sentence}"' for sentence in shown)
    return (
        f"the title and abstract already state {quoted}; no core criterion may be satisfiable from that alone"
    )


def leak_feedback(rows: Sequence[Mapping[str, Any]]) -> str:
    """What the architect is told when a core criterion is public (`LEAK_FEEDBACK`): each public claim with
    its text and the title or abstract sentence(s) that state it, then the parts the votes on the other
    graded claims found unstated (at most `UNSTATED_LINES`), on which the core must then rest. Criterion
    ids appear only here, beside the recipe they belong to."""
    public = []
    for row in rows:
        if row["state"] != "public":
            continue
        name = (
            "the gold sentence (gold_answer.mechanism_primary)"
            if row["id"] == "gold"
            else f"core criterion {row['id'].removeprefix('core:')}"
        )
        stated = " / ".join(f'"{" ".join(sentence.split())}"' for sentence in row["stated"]) or "(not quoted)"
        public.append(f'- {name}: "{row["text"]}"\n  title/abstract: {stated}')
    unstated = [
        f"- {_claim_name(row['id'])}: {row['missing']}"
        for row in rows
        if row["kind"] == "graded" and row["state"] != "public" and row["missing"]
    ]
    return LEAK_FEEDBACK.format(
        public="\n".join(public),
        unstated="\n".join(unstated[:UNSTATED_LINES]) or "- (the votes named none)",
        gold=RESTATE_GOLD if any(row["id"] == "gold" and row["state"] == "public" for row in rows) else "",
    )


def leak_votes_path(candidate_dir: Path, kind: str) -> Path:
    """candidates/<task_id>/leak_votes.json (target claims) or leak_votes_graded.json (graded claims): one
    candidate's verdicts by claim text, shared by its versions (`cand.dir.parent`)."""
    return candidate_dir / LEAK_FILES[kind]


def public_core_problems(ctx: Context, task_id: str, recipe: Recipe, paper_dir: Path) -> list[str]:
    """S2's repair round only (architect.write_recipe), never a hard problem: an F5/F7 recipe whose
    `core: true` criterion repeats, case and whitespace folded, a text the leak gate already voted public
    for this candidate (candidates/<task_id>/leak_votes_graded.json, read only under the current prompt
    and vote count). Each problem carries the unstated parts the saved votes named. A recipe that still
    carries the text after the repair is returned, and fails the leak gate again on the saved verdict for
    that criterion, with the full feedback; the gate votes only the graded claims whose text is new."""
    if recipe.family not in MECHANISM_FAMILIES:
        return []
    path = leak_votes_path(ctx.run_dir / "candidates" / task_id, "graded")
    saved = select.read_leak_votes(path, select.vote_binding(ctx, "graded"))
    public = {_fold(text): verdict for text, verdict in saved.items() if verdict.entailed}
    if not public:
        return []
    paper = _paper(paper_dir)
    public_text = f"{paper.title}\n{paper.abstract}"
    parts = dict.fromkeys(
        " ".join(missing.split())
        for verdict in saved.values()
        if not verdict.entailed and (missing := _missing(verdict))
    )
    named = "; ".join(list(parts)[:UNSTATED_LINES])
    build_on = f" (the checker votes named as unstated: {named})" if named else ""
    problems = []
    for criterion in recipe.criteria:
        text = criterion.get("text")
        if criterion.get("core") is not True or not isinstance(text, str) or _fold(text) not in public:
            continue
        stated = " / ".join(f'"{sentence}"' for sentence in _stated(public[_fold(text)], public_text))
        problems.append(
            f"core criterion {criterion.get('id')} repeats text the leak gate already found public for this "
            f"question (the title or abstract states it: {stated or 'see the public block'}): make it "
            f"require a part of the answer the title and abstract do not state{build_on}, or make it "
            "`core: false` with 0 points"
        )
    return problems


def _claim_row(
    claim: LeakClaim, verdict: Entailment | None, cached: bool, public_text: str
) -> dict[str, Any]:
    """One entry of `details.claims`: the claim, its state, whether its verdict was read back, its votes,
    the title or abstract sentences that state it and what the votes found missing."""
    assert verdict is not None  # `leak_gate` raised on an unvoted claim
    state = claim_state(verdict)
    return {
        "id": claim.id,
        "kind": claim.kind,
        "text": claim.text,
        "state": state,
        "cached": cached,
        "votes": verdict.votes,
        "stated": [] if state == "clear" else _stated(verdict, public_text),
        "missing": "" if state == "public" else _missing(verdict),
        "missing_is_general_knowledge": None if state == "public" else _general(verdict),
    }


def _stated(verdict: Entailment, public_text: str) -> list[str]:
    """The title or abstract sentences the verdict rests on: the `stated` entries of its first `entailed`
    vote (else its first `partial` vote) that are found in the title or abstract, case and whitespace
    folded; the entries as written when none is found (a checker may join two sentences). A target vote
    has one `evidence` string instead."""
    folded = _fold(public_text)
    for wanted in ("entailed", "partial"):
        for vote in verdict.votes:
            if vote.get("verdict") != wanted:
                continue
            entries = vote.get("stated") if "stated" in vote else [vote.get("evidence")]
            entries = [entry.strip() for entry in entries or [] if isinstance(entry, str) and entry.strip()]
            if entries:
                return [entry for entry in entries if _fold(entry) in folded] or entries
    return []


def _unstated_vote(verdict: Entailment) -> dict[str, Any]:
    """The first usable graded vote that is not `entailed` and names a missing part, else {}."""
    for vote in verdict.votes:
        missing = vote.get("missing")
        if (
            vote.get("verdict") in ("partial", "not_entailed")
            and isinstance(missing, str)
            and missing.strip()
        ):
            return vote
    return {}


def _missing(verdict: Entailment) -> str:
    return str(_unstated_vote(verdict).get("missing", "")).strip()


def _general(verdict: Entailment) -> bool | None:
    """Record-only: did that vote say a specialist would supply every missing part from general biology?"""
    return _unstated_vote(verdict).get("missing_is_general_knowledge")


def _claim_name(claim_id: str) -> str:
    return "the gold sentence" if claim_id == "gold" else f"core criterion {claim_id.removeprefix('core:')}"


def _graded_counts(rows: Sequence[Mapping[str, Any]]) -> str:
    """The graded half of a passing summary: how many core criteria are public and claims partly stated."""
    core = [row for row in rows if row["id"].startswith("core:")]
    public = sum(row["state"] == "public" for row in core)
    partial = sum(row["state"] == "partial" for row in rows)
    text = f"graded core: {public} of {len(core)} criteria public, {partial} claim(s) partly stated"
    if any(row["id"] == "gold" and row["state"] == "public" for row in rows):
        text += "; the gold sentence is public (recorded)"
    return text


def leak_claim(cand: Candidate) -> str:
    """The target facts' statements; backward, followed by the perturbation that produced the result."""
    claim = " ".join(cand.facts.fact(fact_id).statement for fact_id in cand.recipe.target_fact_ids)
    if cand.recipe.direction != "backward":
        return claim
    rows = _triplets(cand.paper_dir)
    perturbations = "; ".join(rows[index].description_of_perturbation for index in cand.seed.target)
    return f"{claim}\nThis result was produced by: {perturbations}."


def _triplets(paper_dir: Path) -> dict[int, Triplet]:
    """The paper's table_2 rows by index (papers/<paper_id>/extraction.json)."""
    extraction = PaperExtraction.model_validate_json(
        (paper_dir / "extraction.json").read_text(encoding="utf-8")
    )
    return {row.index: row for row in extraction.triplets}


# ------------------------------------------------------------------------------------------- files


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def _fold(text: str) -> str:
    return " ".join(normalize(text).casefold().split())
