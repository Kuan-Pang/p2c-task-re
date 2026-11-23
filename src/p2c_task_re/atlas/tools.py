"""The actions a solver has on the atlas: their schemas, what they return and what they cost.

    view = View.open(profile, TaskRef(task_id, paper_id))
    toolbox = Toolbox(view, profile)            # one per trial: it holds the budget and what was revealed
    system = toolbox.guide()                    # the tool guide for the system message; "" with no action
    reply = llm.complete(spec, history, role="solver", system=system, tools=toolbox.specs())
    for call in reply.tool_calls:
        result = toolbox.call(call.name, call.arguments)
        result.text                             # the observation as JSON text, what the model is sent
        result.log                              # one line for atlas_actions.jsonl (never for the model)

Try the actions by hand on an index (reads only; prints the observation and the log line):

    uv run python -m p2c_task_re.atlas.tools configs/atlas/poc_none.yaml search_evidence '{"query": "ZX-17"}'

Eight actions, each a read-only query through the View (atlas/view.py); none takes a path or runs anything
a model wrote. The model names things by handle: `R12` a record, `E3` an experiment, `P1` a paper.

    resolve_entity             a name -> keys                                  1 action
    search_evidence            text search over setups                         1 action
    search_outcomes            text search over outcomes                       1 action + 1 reveal per new hit
    inspect_experiment         one starting state, its arms, sibling states    1 action
    compare_interventions      records side by side                            1 action (+ reveals)
    find_related_experiments   same perturbagen / context in other records     1 action
    reveal_outcome             what happened in records                        1 action + 1 reveal per record
    record_hypothesis          a note in the log                               free

Every observation is a JSON object whose last key is `budget: {actions_left, reveals_left}`. A refused call
is `{error: {code, message}, budget}`, costs nothing and is no longer than any other observation (unknown
keys are named in part, a message too long is cut); `Toolbox.call` never raises, whatever a model
wrote (characters that cannot be written as UTF-8 are replaced on the way in, a list or object nested
deeper than `llm.MAX_NESTING` is cut off there, and the log holds the arguments as cleaned). A record's
outcome is "revealed" the first time it is shown (in full, as a snippet or in a comparison) and is free to
show again. An observation longer than `budgets.max_result_chars` loses trailing list items (`dropped`
says how many) and nothing is charged for an item that was dropped.

A record card says nothing twice (`Toolbox._cards`, `agent_entry`): a perturbagen is its `key`, with
`name` only when the record writes it differently from the key and `action` only when it is not the one
the key implies; `revealed` is there only when true; an arm of `inspect_experiment` leaves out what the
experiment's own header says. One call returns at most 12 hits or arms (MAX_HITS, ARMS_PAGE). Measured on
the real index at the default 6000 characters: a page of 12 arms comes back whole for 24 of 25 large
experiments; a search asked for 12 hits returns 11 at the median, and 8, the default, always fit.

With `leakage.outcomes: hidden` the two actions that only show outcomes are not offered (`Toolbox.offered`,
`specs()`, `guide()`), and `compare_interventions` is offered without `with_outcomes`; a call that asks for
an outcome anyway is answered `outcomes_hidden`.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from p2c_task_re.atlas.config import ACTIONS, AtlasProfile, ProfileError, load_profile, resolve_profile
from p2c_task_re.atlas.store import (
    Experiment,
    Filters,
    Outcome,
    Paper,
    Perturbagen,
    Record,
    Ref,
    query_tokens,
    squash,
)
from p2c_task_re.atlas.view import (
    ENTITY_KINDS,
    TEXT_MATCH,
    LeakageError,
    OutcomesHidden,
    QueryPiece,
    TaskRef,
    View,
    outcome_pieces,
    phrase_place,
    words_pattern,
)
from p2c_task_re.llm import MAX_NESTING, ToolSpec

logger = logging.getLogger(__name__)

ERROR_CODES = (
    "unknown_handle",
    "bad_argument",
    "budget_exhausted",
    "reveals_exhausted",
    "outcomes_hidden",
    "hypothesis_required",
    "action_disabled",
)
FREE_ACTIONS = frozenset({"record_hypothesis"})
OUTCOME_ONLY_ACTIONS = ("search_outcomes", "reveal_outcome")  # not offered under `outcomes: hidden`
MAX_TEXT = 240  # characters of a text field, except a state description in inspect and a revealed outcome
SNIPPET = 200  # characters of outcome text a search_outcomes hit shows
MAX_AGENTS = 8  # perturbagens listed on one record card
MAX_HITS = 12  # the most hits a search or a related-records call returns: what fits in 6000 characters
ARMS_PAGE = 12
FOCUS_KEPT = 5  # arms that stay on a page until the sibling list has gone
TOO_DEEP = "(nested too deep)"  # what `clean` puts for a list or object inside MAX_NESTING others
COMPARE_MAX = 8
MAX_KEYS_NAMED = 5  # unknown argument or filter keys a refusal names; it counts the rest
MAX_KEY_NAMED = 40  # characters of each
MAX_HYPOTHESIS_WORDS = 80
BACKGROUND_KIND = "disease_state"  # a perturbagen of this kind is the model the test ran in, not the test
# Last resorts, in order, when an observation is too long with its lists cut down to their floors: cut
# every text to this many characters, or list this many perturbagens per card.
_RELIEF = (("texts", 600), ("texts", MAX_TEXT), ("agents", 2), ("texts", 120))
_HANDLE = re.compile(r"\s*([A-Za-z])\s*(\d{1,12})\s*")
_HANDLE_NAMES = {"R": "record", "E": "experiment", "P": "paper"}
_HANDLE_KEYS = {"record": "R", "experiment": "E", "paper": "P", "leads_to_experiment": "E"}
_ARTICLES = {"R": "a", "E": "an", "P": "a"}
# The action a key implies: the middle part of a gene key, else the usual action of the kind (the first
# part). `agent_entry` lists the action of a perturbagen only when it is another one.
_KEY_ACTIONS = {"lof": "loss_of_function", "gof": "gain_of_function", "mut": "mutation"}
_KIND_ACTIONS = {
    "compound": "treatment",
    "biologic": "treatment",
    "cell": "treatment",
    "microbial_product": "treatment",
    "environmental": "exposure",
    "diet": "exposure",
    "pathogen": "infection",
    "disease_state": "other",
}
# The key filters of a search: filter name -> (the View's key type, where a model gets such a key).
_KEY_FILTERS = {
    "perturbagen_key": (
        "perturbagen",
        "keys look like compound|name or gene|lof|SYMBOL: take one from resolve_entity or a record card",
    ),
    "context_key": (
        "context",
        "take one from a record card (context_key), or use a cell_line key from resolve_entity",
    ),
    "cell_line_key": ("cell_line", "take a cell_line key from resolve_entity"),
}
FINAL_ANSWER = (
    "reply with exactly the one JSON object the instruction's Answer format asks for, and nothing before "
    "or after it"
)

DESCRIPTIONS = {
    "resolve_entity": (
        "Find the atlas key of a gene, compound, biologic, cell line or other perturbagen from a name. "
        "Keys use official gene symbols and generic compound names. A protein added to cells is kind "
        "biologic (biologic|IFNG); a change to the gene itself is kind gene, with one key per kind of "
        "change (gene|lof|IFNG loss of function, gene|gof|IFNG gain of function, gene|mut|IFNG mutation), "
        "so one name can return several keys. Returns up to 10 candidate keys, best match first, each with "
        "the names it goes by, how many records and papers carry it, and via: how the name matched "
        "(exact, squashed, prefix, token). alias is set when the match is a gene alias or former symbol "
        "that the atlas itself does not use: check that the key is the gene you mean. When no name the "
        "atlas itself uses matches exactly, the keys that most papers carry on the records whose text "
        "holds the words are added as guesses (via: text), ahead of names that only start with the text or "
        "hold its words: an abbreviation can be an alias of a gene and the usual name of a compound. "
        "Use a key as the perturbagen_key, cell_line_key or context_key filter of the search actions. "
        "Costs 1 action, also when nothing is found."
    ),
    "search_evidence": (
        "Search the SETUP of records by text: starting cell state, perturbation, context and entity names "
        "(never a record's own outcome). Returns record cards ranked by text match, at most 12 per call, "
        "with next_offset for paging. A record matches when it holds any word of the query: n_matching "
        "counts those and n_all_words the records that hold every word, so narrow with filters. Words "
        "match by stem (cells finds cell); a short symbol that ends in s also matches the symbol without "
        "the s, so search it together with a second word, or use resolve_entity and a perturbagen_key "
        "filter. A key filter that no record carries is refused. Costs 1 action and shows no outcome."
    ),
    "search_outcomes": (
        "Search the OUTCOME of records by text: what changed and the end state. Returns up to 5 record "
        "cards (3 unless limit says otherwise), each with the part of its outcome that matched "
        "(outcome_snippet, at most 200 characters; reveal_outcome shows the whole outcome at no further "
        "reveal). Records that hold every word of the query come first; after them only records that hold "
        "its most specific term: a name written with capitals, digits or a Greek letter (IL-6, FOXP3, "
        "TNF-α; a hyphenated name is one term, found in its other spellings too), else its rarest word, "
        "or two words that outcomes write as one expression (DNA damage, M2 polarization). Direction, "
        "readout and time words (increased, reduced, expression, level, secretion, day), numbers and "
        "words of 1 or 2 letters never count as that term. So a search, above all one with filters, can "
        "return fewer hits than asked for, or none: name the marker or the phenotype you look for. Every "
        "hit counts as a revealed outcome: costs 1 action plus 1 reveal per hit not revealed before, and "
        "returns only as many new hits as reveals are left. A search with no hit still costs the action."
    ),
    "inspect_experiment": (
        "Show one experiment (one paper x one starting cell state): its paper, the full description of the "
        "starting state, its arms (the records that start from it, at most 12 per page) and the paper's "
        "other experiments. An arm leaves out what the experiment already says: its experiment, paper and "
        "state_name, and its context_key and species when they are the experiment's. Give experiment, or "
        "record to see the experiment a record belongs to: the page shown then holds that record (offset "
        "says where the page starts). Outcomes are listed only for arms already revealed. Costs 1 action."
    ),
    "compare_interventions": (
        "Put 2 to 8 records side by side (give records), or the first 8 arms of one experiment (give "
        "experiment): what they share (context key, perturbagen keys, species, setting) and how each "
        "differs. Rows are never merged: two rows with the same keys differ in dose, timing or readout. "
        "With with_outcomes true each row also shows the start of its outcome (240 characters of what "
        "changed and of the end state; reveal_outcome shows the whole outcome at no further reveal), at 1 "
        "reveal per row not revealed before. Costs 1 action."
    ),
    "find_related_experiments": (
        "From one record, find other records with the same perturbagen (same_perturbagen), the same cell "
        "context (same_context) or both (same_both). Records of other papers come first, one per paper "
        "before a second from any paper; at most 12 per call, with n_matching and next_offset for paging. "
        "Perturbagens of kind disease_state are background (the model the test ran in) and are not used "
        "for matching. Costs 1 action and shows no outcome."
    ),
    "reveal_outcome": (
        "Show the full outcome of 1 to 5 records: what changed (delta), the end state and its description, "
        "and the experiment that starts from the end state when the paper has one. Costs 1 action plus 1 "
        "reveal per record not revealed before. prediction is optional: what you expect to see, kept in "
        "the run log only."
    ),
    "record_hypothesis": (
        "Write down a hypothesis or an intermediate conclusion (at most 80 words). It is kept in the run "
        "log; nothing checks it, the handles it names included, and nothing is returned about it. Free: "
        "costs no action. Send it in the same reply as another call, not as a reply of its own."
    ),
}
# `compare_interventions` as it is offered under `outcomes: hidden`: no word of `with_outcomes`.
_COMPARE_SETUPS_ONLY = (
    "Put 2 to 8 records side by side (give records), or the first 8 arms of one experiment (give "
    "experiment): what they share (context key, perturbagen keys, species, setting) and how each differs. "
    "Rows are never merged: two rows with the same keys differ in dose, timing or readout. Costs 1 action."
)
_GUIDE_LINES = {
    "resolve_entity": "a name (gene, compound, biologic, cell line) -> the keys the atlas files it under",
    "search_evidence": "text search over setups; filters narrow by species, setting, lineage or key",
    "search_outcomes": "text search over outcomes; every hit is a revealed outcome, shown in part",
    "inspect_experiment": "one starting state in full, its arms and the paper's other experiments",
    "compare_interventions": "records side by side: what they share and how each differs",
    "find_related_experiments": "other records with the same perturbagen or cell context, other papers first",
    "reveal_outcome": "the full outcome of up to 5 records",
    "record_hypothesis": (
        "a note of what you expect or conclude; free, and nothing is returned about it. Send it in the "
        "same reply as another call"
    ),
}


class _Refused(Exception):
    """A call that is answered with an error observation and costs nothing."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _bad(message: str) -> _Refused:
    return _Refused("bad_argument", message)


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What one call gave: the observation for the model (`text` is its JSON encoding, the thing whose
    length `max_result_chars` limits) and the log line for the run."""

    observation: dict[str, Any]
    log: dict[str, Any]
    text: str


@dataclass(slots=True)
class _Draft:
    """An action's answer before it is fitted to the size limit and paid for.

    `trim` names the lists that give up trailing items when the answer is too long, in order, each down
    to a floor. `tidy` recomputes whatever depends on the items left. `reveals` are the outcomes this
    answer shows for the first time; only those still in the fitted answer are charged and remembered.
    `instead` makes another draft of the same answer, to be fitted in place of this one when this one
    is still too long with every list at its floor (before any text is cut).
    """

    body: dict[str, Any]
    trim: tuple[tuple[str, int], ...] = ()
    tidy: Callable[[dict[str, Any]], None] | None = None
    reveals: dict[int, Outcome] = field(default_factory=dict)
    commit: Callable[[], None] | None = None
    states: tuple[int, ...] = ()  # the experiments whose state description the answer shows in full
    instead: Callable[[], _Draft] | None = None


def encode(observation: dict[str, Any]) -> str:
    """The JSON text of an observation, as the model is sent it."""
    return json.dumps(observation, ensure_ascii=False, separators=(",", ":"))


def cut(text: str, limit: int = MAX_TEXT) -> str:
    """`text`, or its first characters and an ellipsis when it is longer than `limit`."""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def handle(letter: str, number: int) -> str:
    return f"{letter}{number}"


def clean(value: Any, _inside: int = 0) -> Any:
    """`value` (a decoded JSON value) made safe to check, to log and to send back:

    - every character that cannot be written as UTF-8 is replaced by "?", in strings and in dict keys.
      A lone surrogate is what `json.loads` makes of an unpaired \\ud8xx escape: it cannot be bound to a
      query, written to a log file or sent back to a model. Text that encodes (Greek letters, emoji)
      comes back unchanged.
    - a list or object inside `llm.MAX_NESTING` others is replaced by the string TOO_DEEP. No action
      takes arguments more than three levels deep, so such a value is refused by the argument check
      whatever it held; cut off, it cannot run the checks, the log writer or this function itself out of
      stack (`json.loads` accepts thousands of levels).
    """
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict | list):
        if _inside >= MAX_NESTING:
            return TOO_DEEP
        if isinstance(value, dict):
            return {clean(key, MAX_NESTING): clean(item, _inside + 1) for key, item in value.items()}
        return [clean(item, _inside + 1) for item in value]
    return value


def _parse_handle(text: str, letter: str) -> int:
    match = _HANDLE.fullmatch(text)
    if match is None or match.group(1).upper() != letter:
        if match is not None and match.group(1).upper() == "P":
            raise _bad(
                f'"{cut(text, 40)}" is a paper handle, which no action takes: a paper is a label. To see '
                "a paper, inspect one of its experiments and read sibling_experiments"
            )
        raise _bad(
            f'"{cut(text, 40)}" is not {_ARTICLES[letter]} {_HANDLE_NAMES[letter]} handle; '
            f'one looks like "{letter}12" ({letter} and a number)'
        )
    return int(match.group(2))


def _unknown(letter: str, numbers: Iterable[int]) -> _Refused:
    # One message for a thing that is hidden and a thing that does not exist.
    return _Refused("unknown_handle", f"no such handle: {', '.join(handle(letter, n) for n in numbers)}")


def _handles_in(node: Any, found: dict[str, list[int]] | None = None) -> dict[str, list[int]]:
    """Every handle an observation names, by letter, in order of appearance."""
    found = {"R": [], "E": [], "P": []} if found is None else found
    if isinstance(node, dict):
        for key, value in node.items():
            letter = _HANDLE_KEYS.get(key)
            if letter and isinstance(value, str) and (match := _HANDLE.fullmatch(value)):
                if int(match.group(2)) not in found[letter]:
                    found[letter].append(int(match.group(2)))
            else:
                _handles_in(value, found)
    elif isinstance(node, list):
        for value in node:
            _handles_in(value, found)
    return found


def _cut_texts(node: Any, limit: int) -> Any:
    """`node` with every string longer than `limit` cut, in place for lists and dicts."""
    if isinstance(node, str):
        return cut(node, limit)
    if isinstance(node, dict):
        for key, value in node.items():
            node[key] = _cut_texts(value, limit)
    elif isinstance(node, list):
        node[:] = [_cut_texts(value, limit) for value in node]
    return node


def _cut_agents(node: Any, most: int) -> None:
    """Every record card under `node` with at most `most` perturbagens listed, in place."""
    if isinstance(node, dict):
        listed = node.get("perturbagens")
        if isinstance(listed, list) and len(listed) > most:
            node["more_perturbagens"] = node.get("more_perturbagens", 0) + len(listed) - most
            del listed[most:]
        for value in node.values():
            _cut_agents(value, most)
    elif isinstance(node, list):
        for value in node:
            _cut_agents(value, most)


def agent_entry(agent: Perturbagen) -> dict[str, str]:
    """A perturbagen as a record card lists it: its `key`, and what the key does not already say. A key
    is `kind|name`, or `gene|lof|SYMBOL` (also gof, mut) for a change to a gene. `name` is added when the
    record writes the name differently from the key (beyond case and punctuation: an older symbol, a
    particular mutant); `action` when it is not the action the key implies (_KEY_ACTIONS for a gene key,
    else _KIND_ACTIONS for the kind); `kind` when it is not the key's first part."""
    parts = agent.perturbagen_key.split("|")
    entry = {"key": agent.perturbagen_key}
    if squash(agent.name) != squash(parts[-1]):
        entry["name"] = cut(agent.name, 100)
    if agent.kind != parts[0]:
        entry["kind"] = agent.kind
    implied = _KEY_ACTIONS.get(parts[1]) if len(parts) == 3 else _KIND_ACTIONS.get(parts[0])
    if agent.action != implied:
        entry["action"] = agent.action
    return entry


def _places(text: str, pieces: Iterable[QueryPiece], *, apart: bool = False) -> list[int]:
    """Where each piece of a query first stands in `text`, for those found: its words next to each other
    (`view.words_pattern`, which also finds a name the text cuts where the query does not; a phrase
    as the search holds it, `view.phrase_place`: "M2-polarized" for "M2 polarization"). With `apart`,
    the words of a piece are looked for one by one instead, wherever they stand."""
    places = []
    for piece in pieces:
        if piece.phrase and not apart:
            found_at = phrase_place(piece.words)(text)
            if found_at is not None:
                places.append(found_at)
            continue
        for words in [(word,) for word in piece.words] if apart else [piece.words]:
            found = re.search(words_pattern(words), text, re.IGNORECASE)
            if found is not None:
                places.append(found.start())
    return places


def _outcome_snippet(
    outcome: Outcome, pieces: Sequence[QueryPiece], term: QueryPiece | None = None
) -> tuple[str, str]:
    """(the field, a snippet of it) for a search_outcomes hit: the first of what changed, the end state
    and its description that holds a piece of the query. `term`, the piece the search is about
    (`View.outcome_term`), is looked for first, then the other pieces that can tell which outcome is
    meant, then short names and numbers ("M1"), then direction and readout words; and each as a whole
    (its words next to each other) in all three fields before any of its words alone. The match may be
    in any of the three, so the snippet is not always of `delta`.

    A term that is a phrase opened by a name (`QueryPiece.alone`: "PARP cleavage") is looked for as
    the phrase, then as the name, before anything else: a record listed for the name alone ("cleaved
    PARP" in its end state) shows the name, not the word "cleavage" that its delta happens to hold."""
    fields = (
        ("delta", outcome.delta),
        ("ending_cell_state", outcome.ending_cell_state),
        ("end_state_description", outcome.end_text),
    )
    specific = [piece for piece in pieces if not piece.filler]
    said = [piece for piece in pieces if not piece.generic]
    about: list[tuple[list[QueryPiece], tuple[bool, ...]]] = []
    if term is not None and term.alone is not None:
        about = [([term], (False,)), ([term.alone], (False, True)), ([term], (True,))]
    elif term is not None:
        about = [([term], (False, True))]
    for wanted, ways in (*about, *((some, (False, True)) for some in (specific, said, pieces))):
        for apart in ways:
            for name, text in fields:
                places = _places(text, wanted, apart=apart)
                if places:
                    return name, _snippet(text, min(places))
    return "delta", _snippet(outcome.delta, 0)


def _snippet(text: str, at: int, limit: int = SNIPPET) -> str:
    """At most `limit` characters of `text`, around the place `at`."""
    if len(text) <= limit:
        return text
    start = max(0, at - limit // 4)
    if start:
        start = text.find(" ", start) + 1 or start
    start = min(start, len(text) - limit + 2)
    piece = text[start : start + limit - 2].strip()
    return ("…" if start else "") + piece + ("…" if start + limit - 2 < len(text) else "")


# ------------------------------------------------------------------------------- argument schemas


def _string(description: str, *, limit: int = 300, enum: list[str] | None = None, default: str | None = None):
    schema: dict[str, Any] = {"type": "string", "description": description}
    if enum is not None:
        schema["enum"] = enum
    else:
        schema |= {"minLength": 1, "maxLength": limit}
    if default is not None:
        schema["default"] = default
    return schema


def _integer(description: str, low: int, high: int, default: int | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "integer", "minimum": low, "maximum": high, "description": description}
    if default is not None:
        schema["default"] = default
    return schema


def _handle_list(description: str, low: int, high: int) -> dict[str, Any]:
    return {
        "type": "array",
        "items": {"type": "string", "minLength": 1, "maxLength": 20},
        "minItems": low,
        "maxItems": high,
        "description": description,
    }


def _object(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


def argument_schemas(vocabulary: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    """The JSON schema of each action's arguments. `vocabulary` gives the values the categorical filters
    take in this index (`View.vocabulary()`)."""

    def category(name: str, description: str) -> dict[str, Any]:
        return _string(description, enum=vocabulary.get(name) or None)

    filters = _object(
        {
            "species_group": category("species_group", "Species of the cells."),
            "modality_group": category("modality_group", "Kind of perturbation."),
            "setting": category("setting", "Where the experiment ran."),
            "lineage": category(
                "lineage",
                "Cell lineage of the starting state. An automatic label that can split one cell type "
                "over several values: to pin a cell line use context_key or cell_line_key.",
            ),
            "is_cancer": {"type": "boolean", "description": "Whether the starting state is a cancer."},
            "perturbagen_key": _string("Records that have this perturbagen key (from resolve_entity)."),
            "context_key": _string("Records in this cell context (a context_key shown on a record)."),
            "cell_line_key": _string("Records in this cell line (a cell_line key from resolve_entity)."),
        }
    )
    filters["description"] = "Optional. Every filter given must hold."
    record = _string('A record handle such as "R1042".', limit=20)
    experiment = _string('An experiment handle such as "E371".', limit=20)
    return {
        "resolve_entity": _object(
            {
                "text": _string(
                    "The name to look up. An official gene symbol, a generic compound name or a cell "
                    "line name matches best; aliases, former symbols and Greek-letter spellings are "
                    "tried as well.",
                    limit=200,
                ),
                "kind": _string(
                    "What the name is, if you know: keys of this kind are listed first, the others "
                    "after them. Default any.",
                    enum=list(ENTITY_KINDS),
                    default="any",
                ),
            },
            ("text",),
        ),
        "search_evidence": _object(
            {
                "query": _string("Words that describe the setup: cells, perturbation, context.", limit=500),
                "filters": filters,
                "limit": _integer(
                    "Hits to return, fewer when they do not fit in a result. Default 8.", 1, MAX_HITS, 8
                ),
                "offset": _integer("Hits to skip, for paging. Default 0.", 0, 1_000_000, 0),
            },
            ("query",),
        ),
        "search_outcomes": _object(
            {
                "query": _string("Words that describe the outcome looked for.", limit=500),
                "filters": filters,
                "limit": _integer("Hits to return at most; each new one costs a reveal. Default 3.", 1, 5, 3),
            },
            ("query",),
        ),
        "inspect_experiment": _object(
            {
                "experiment": experiment,
                "record": record,
                "offset": _integer(
                    "Arms to skip, for paging. Default 0; with record, a page that holds that record "
                    "(offset in the result says where it starts).",
                    0,
                    10_000,
                ),
            }
        ),
        "compare_interventions": _object(
            {
                "records": _handle_list("2 to 8 record handles.", 2, COMPARE_MAX),
                "experiment": experiment,
                "with_outcomes": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also show each row's outcome (1 reveal per new row). Default false.",
                },
            }
        ),
        "find_related_experiments": _object(
            {
                "record": record,
                "relation": _string(
                    "What a related record must share with this one.",
                    enum=["same_perturbagen", "same_context", "same_both"],
                ),
                "limit": _integer(
                    "Hits to return, fewer when they do not fit in a result. Default 8.", 1, MAX_HITS, 8
                ),
                "offset": _integer("Hits to skip, for paging. Default 0.", 0, 1_000_000, 0),
            },
            ("record", "relation"),
        ),
        "reveal_outcome": _object(
            {
                "records": _handle_list("1 to 5 record handles.", 1, 5),
                "prediction": _string("Optional: what you expect the outcome to be.", limit=1000),
            },
            ("records",),
        ),
        "record_hypothesis": _object(
            {
                "statement": _string("The hypothesis or conclusion, at most 80 words.", limit=2000),
                "confidence": _string("Optional.", enum=["low", "medium", "high"]),
                "records": _handle_list("Optional: the handles it rests on (noted, not checked).", 0, 20),
            },
            ("statement",),
        ),
    }


def wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A schema as a provider is sent it: without `default`, `additionalProperties` and an empty
    `required`, which not every provider's tool format accepts. Defaults are stated in the descriptions
    and `check_arguments` refuses unknown keys whatever the provider let through."""
    sent = {key: value for key, value in schema.items() if key not in ("default", "additionalProperties")}
    if not sent.get("required", True):
        del sent["required"]
    if "properties" in sent:
        sent["properties"] = {key: wire_schema(sub) for key, sub in sent["properties"].items()}
    if "items" in sent:
        sent["items"] = wire_schema(sent["items"])
    return sent


def check_arguments(schema: dict[str, Any], value: Any, where: str = "") -> Any:
    """`value` checked against `schema` (the subset of JSON schema the actions use: objects with known
    keys, strings, integers, booleans, arrays), with defaults filled in. An optional key given as null
    counts as not given. Raises a bad_argument refusal that says what is wrong."""
    name = where or "arguments"
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict):
            raise _bad(f"{name} must be an object")
        properties = schema["properties"]
        unknown = sorted(str(key) for key in value if key not in properties)
        if unknown:
            # A key is the model's own text, as long and as many as it sent: named in part, and counted.
            named = ", ".join(cut(key, MAX_KEY_NAMED) for key in unknown[:MAX_KEYS_NAMED])
            more = f" and {len(unknown) - MAX_KEYS_NAMED} more" if len(unknown) > MAX_KEYS_NAMED else ""
            raise _bad(f"unknown key in {name}: {named}{more}; the keys are {', '.join(properties)}")
        checked: dict[str, Any] = {}
        for key, sub in properties.items():
            path = f"{where}.{key}" if where else key
            given = value.get(key)
            if given is None:
                if key in schema["required"]:
                    raise _bad(f"{path} is required")
                if "default" in sub:
                    checked[key] = sub["default"]
                continue
            checked[key] = check_arguments(sub, given, path)
        return checked
    if kind == "string":
        if not isinstance(value, str):
            raise _bad(f"{name} must be a string")
        if "enum" in schema:
            if value not in schema["enum"]:
                raise _bad(f"{name} must be one of: {', '.join(schema['enum'])}")
        elif not schema["minLength"] <= len(value) <= schema["maxLength"]:
            raise _bad(f"{name} must be {schema['minLength']} to {schema['maxLength']} characters long")
        return value
    if kind == "integer":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise _bad(f"{name} must be an integer")
        if not schema["minimum"] <= value <= schema["maximum"]:
            raise _bad(f"{name} must be from {schema['minimum']} to {schema['maximum']}")
        return value
    if kind == "boolean":
        if not isinstance(value, bool):
            raise _bad(f"{name} must be true or false")
        return value
    if kind == "array":
        if not isinstance(value, list):
            raise _bad(f"{name} must be a list")
        if not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise _bad(f"{name} must hold {schema['minItems']} to {schema['maxItems']} items")
        return [check_arguments(schema["items"], item, f"{name}[{i}]") for i, item in enumerate(value)]
    raise AssertionError(f"schema type {kind!r} is not handled")


# ---------------------------------------------------------------------------------------- Toolbox


class Toolbox:
    """The actions of one trial: budget, what was revealed, hypotheses and the action log."""

    def __init__(self, view: View, profile: AtlasProfile) -> None:
        self._view = view
        self._profile = profile
        self._enabled = tuple(name for name in ACTIONS if name in profile.actions.enabled)
        self._schemas = argument_schemas(view.vocabulary()) if self._enabled else {}
        self._max_chars = profile.budgets.max_result_chars
        self._actions_used = 0
        self._reveals_used = 0
        self._revealed: dict[int, Outcome] = {}
        self._own_records: set[int] = set()
        self._own_outcomes: set[int] = set()
        self._own_experiments: set[int] = set()
        self._own_end_states: set[int] = set()
        self._own_end_states_named: set[int] = set()
        self._errors: Counter[str] = Counter()
        self.hypotheses: list[dict[str, Any]] = []
        self.log: list[dict[str, Any]] = []

    # --- what the loop reads ----------------------------------------------------------------------

    @property
    def view(self) -> View:
        return self._view

    @property
    def enabled(self) -> tuple[str, ...]:
        """The actions the profile enables."""
        return self._enabled

    @property
    def offered(self) -> tuple[str, ...]:
        """The actions the model is offered (`specs()`, `guide()`): the enabled ones, without the two
        that only show outcomes when outcomes are hidden. A call of one of those two is still answered
        `outcomes_hidden`, not `action_disabled`."""
        if not self._view.outcomes_hidden:
            return self._enabled
        return tuple(name for name in self._enabled if name not in OUTCOME_ONLY_ACTIONS)

    @property
    def actions_left(self) -> int:
        return self._profile.budgets.max_actions - self._actions_used

    @property
    def reveals_left(self) -> int:
        return self._profile.budgets.max_reveals - self._reveals_used

    @property
    def revealed(self) -> list[int]:
        """The rids whose outcome was shown, in the order they were revealed."""
        return list(self._revealed)

    def counters(self) -> dict[str, Any]:
        """Totals of the trial so far. The five `own_paper_*` numbers count distinct things of the
        question's own paper (`View.audit`): records returned, outcomes revealed, experiments named,
        experiments read in full that a record of that paper ends in (`own_paper_end_states`: a lower
        bound of the end states that could be read), and experiments named anywhere that a record of
        that paper ends in (`own_paper_end_states_named`: a card and a sibling list show the name of
        such an experiment, which is the end state's name)."""
        return {
            "calls": len(self.log),
            "actions": self._actions_used,
            "reveals": self._reveals_used,
            "actions_left": self.actions_left,
            "reveals_left": self.reveals_left,
            "hypotheses": len(self.hypotheses),
            "errors": dict(self._errors),
            "own_paper_records": len(self._own_records),
            "own_paper_outcomes": len(self._own_outcomes),
            "own_paper_experiments": len(self._own_experiments),
            "own_paper_end_states": len(self._own_end_states),
            "own_paper_end_states_named": len(self._own_end_states_named),
        }

    def specs(self) -> list[ToolSpec]:
        """The offered actions as tool definitions, in a fixed order."""
        specs = []
        for name in self.offered:
            schema, description = self._schemas[name], DESCRIPTIONS[name]
            if name == "compare_interventions" and self._view.outcomes_hidden:
                shown = {key: sub for key, sub in schema["properties"].items() if key != "with_outcomes"}
                schema, description = schema | {"properties": shown}, _COMPARE_SETUPS_ONLY
            specs.append(ToolSpec(name=name, description=description, parameters=wire_schema(schema)))
        return specs

    def guide(self) -> str:
        """The tool guide for the system message, as text; "" when no action is offered. The control
        run (no action enabled) then sends no system message at all, so its request is the single-shot
        agent's request and a difference between the two is the loop's doing, not a sentence's."""
        offered = self.offered
        if not offered:
            return ""
        budgets = self._profile.budgets
        outcome_actions = [
            name for name in ("reveal_outcome", "search_outcomes", "compare_interventions") if name in offered
        ]
        lines = [
            "You can query the p2c atlas while you work on the question.",
            "",
            "What the atlas is",
            "- A table of perturbation records extracted automatically from biology preprints. One record "
            "is one finding: a starting cell state, what was done to it (the perturbation) and what "
            "happened (the outcome).",
            "- Records are grouped into experiments (one paper x one starting cell state) and papers. "
            "Handles name them: R<number> is a record, E<number> an experiment. P<number> on a card "
            "names the paper: it is a label that no action takes (to see a paper, inspect one of its "
            "experiments and read sibling_experiments).",
            "- The extraction is automatic, so a record can be wrong, incomplete or worded differently "
            "from the question, and the atlas may hold nothing on it. Weigh what you find as evidence "
            "together with what you know.",
            "",
            "Setup and outcome",
            "- The setup of a record (state, perturbation, perturbagen keys, context) is shown by every "
            "search and inspect action.",
            "- A perturbagen is listed by its key: kind|name, or gene|lof|SYMBOL, gene|gof|SYMBOL, "
            "gene|mut|SYMBOL for a loss of function, gain of function or mutation of a gene. Keys use "
            "official gene symbols and generic compound names. A protein added to cells is kind biologic; "
            "a knockout, overexpression or mutation of its gene is kind gene. A card adds name when the "
            "record writes it differently, and action when it is not the usual one for the kind.",
        ]
        if self._view.outcomes_hidden or not outcome_actions:
            lines.append("- Outcomes are not available in this run: you can read setups only.")
        else:
            names = ", ".join(
                f"{name} (with_outcomes)" if name == "compare_interventions" else name
                for name in outcome_actions
            )
            lines.append(
                f"- The outcome of a record is shown only by: {names}. Showing a record's outcome for the "
                "first time costs 1 reveal; a record already revealed is free to show again."
            )
            in_part = [name for name in outcome_actions if name != "reveal_outcome"]
            if "reveal_outcome" in offered and in_part:
                lines.append(
                    f"- {' and '.join(in_part)} show{'s' if len(in_part) == 1 else ''} the start of an "
                    "outcome; reveal_outcome shows it in full, at no further reveal for a record already "
                    "revealed."
                )
            if self._profile.actions.reveal_requires_hypothesis:
                lines.append(
                    "- Before the first outcome you must call record_hypothesis once, stating what you "
                    "expect; until then the outcome actions return hypothesis_required."
                )
        lines += [
            "",
            "Budget",
            f"- {budgets.max_actions} actions and {budgets.max_reveals} reveals for this question. Every "
            "call costs 1 action, also a search or a lookup that finds nothing, except record_hypothesis "
            "and a call that returns an error. Every result ends with what is left.",
            "- When the actions are used up the tools return budget_exhausted: give your final answer then.",
            f"- You have at most {budgets.max_turns} replies in all, the final answer included. One reply "
            "may hold several tool calls.",
            "- Every reply re-sends the whole conversation: put calls that do not depend on each other in "
            "one reply.",
            "- The run also has time and size limits. When one is reached you are asked for your final "
            "answer at once, so do not leave what the answer needs to the last action.",
            f"- A result is at most {budgets.max_result_chars} characters; a longer one loses its last "
            "items and says how many (`dropped`).",
            "",
            "Actions",
            *(f"- {name}: {_GUIDE_LINES[name]}" for name in offered),
            "",
            "Final answer",
            f"- When you are ready, {FINAL_ANSWER}. Send it with no tool call: that reply is your final "
            "answer. You do not have to use the tools or the budget.",
        ]
        return "\n".join(lines)

    # --- one call ---------------------------------------------------------------------------------

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one action. Never raises: a call that cannot be run is answered with an error observation
        and costs nothing. Characters that cannot be written as UTF-8 are replaced first and a value
        nested too deep to be an argument is cut off (`clean`), in the name and the arguments; the log
        line holds the arguments as cleaned."""
        started = time.perf_counter()
        given, name, arguments = (name, arguments), "?", {}  # what is logged should `clean` itself fail
        cost = 0
        error: str | None = None
        kept: list[int] = []
        dropped: dict[str, int] = {}
        states: tuple[int, ...] = ()
        try:
            name, arguments = clean(given[0]), clean(given[1])
            cost = 0 if isinstance(name, str) and name in FREE_ACTIONS else 1
            draft = self._prepare(name, arguments, cost)
            draft, observation, text, kept, dropped = self._fit(draft, cost)
        except _Refused as refusal:
            error = refusal.code
            observation, text = self._refusal(refusal.code, refusal.message)
        except Exception:
            # The last resort: a fault of the harness or the index, not of the model. The trial goes on
            # and the traceback is in the log, where a broken index shows as the same error every call.
            logger.exception("task %s: %s raised; answered as bad_argument", self._view.task.task_id, name)
            error = "bad_argument"
            observation, text = self._refusal(error, "the call could not be run; try other arguments")
        else:
            self._actions_used += cost
            self._reveals_used += len(kept)
            self._revealed.update((rid, draft.reveals[rid]) for rid in kept)
            states = draft.states
            if draft.commit is not None:
                draft.commit()
        if error is not None:
            self._errors[error] += 1
            cost, kept, dropped = 0, [], {}

        returned = _handles_in(observation)
        row_ids = self._view.row_ids(returned["R"])
        audit = self._view.audit(returned["R"], kept, returned_eids=returned["E"], state_eids=states)
        self._own_records.update(audit["own_paper_rids"])
        self._own_outcomes.update(audit["own_paper_outcome_rids"])
        self._own_experiments.update(audit["own_paper_eids"])
        self._own_end_states.update(audit["own_paper_end_state_eids"])
        self._own_end_states_named.update(audit["own_paper_end_state_named_eids"])
        entry: dict[str, Any] = {
            "seq": len(self.log) + 1,
            "action": name,
            "arguments": arguments,
            "error": error,
            "returned": {
                "records": {handle("R", rid): row_ids.get(rid) for rid in returned["R"]},
                "experiments": [handle("E", eid) for eid in returned["E"]],
                "papers": [handle("P", pid) for pid in returned["P"]],
            },
            "revealed": [handle("R", rid) for rid in kept],
            "dropped": dropped,
            "chars": len(text),
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "charged": {"actions": cost, "reveals": len(kept)},
            "left": {"actions": self.actions_left, "reveals": self.reveals_left},
            "own_paper_records": audit["own_paper_records"],
            "own_paper_outcomes": audit["own_paper_outcomes"],
            "own_paper_experiments": audit["own_paper_experiments"],
            "own_paper_end_states": audit["own_paper_end_states"],
            "own_paper_end_states_named": audit["own_paper_end_states_named"],
        }
        if self._view.audit_enabled and (audit["own_paper_records"] or audit["own_paper_experiments"]):
            if audit["own_paper_records"]:
                entry["own_paper_handles"] = [handle("R", rid) for rid in audit["own_paper_rids"]]
            entry["own_paper_experiment_handles"] = [handle("E", eid) for eid in audit["own_paper_eids"]]
            logger.info(
                "task %s: %s returned %d records and %d experiments of the question's own paper "
                "(%d outcomes revealed, %d end states read in full, %d named)",
                self._view.task.task_id,
                name,
                audit["own_paper_records"],
                audit["own_paper_experiments"],
                audit["own_paper_outcomes"],
                audit["own_paper_end_states"],
                audit["own_paper_end_states_named"],
            )
        self.log.append(entry)
        return ToolResult(observation=observation, log=entry, text=text)

    def _refusal(self, code: str, message: str) -> tuple[dict[str, Any], str]:
        """An error observation and its text. It is at most `max_result_chars` long, like every other
        observation: a message that would make it longer keeps as much of its start as fits."""
        observation = {"error": {"code": code, "message": message}, "budget": self._budget()}
        text = encode(observation)
        if len(text) > self._max_chars:
            fits, too_long = 1, len(message)  # characters of the message: `fits` always does
            while fits < too_long - 1:
                middle = (fits + too_long) // 2
                observation["error"]["message"] = cut(message, middle)
                if len(encode(observation)) <= self._max_chars:
                    fits = middle
                else:
                    too_long = middle
            observation["error"]["message"] = cut(message, fits)
            text = encode(observation)
        return observation, text

    def _budget(self, actions: int = 0, reveals: int = 0) -> dict[str, int]:
        return {"actions_left": self.actions_left - actions, "reveals_left": self.reveals_left - reveals}

    def _prepare(self, name: str, arguments: Any, cost: int) -> _Draft:
        if not isinstance(name, str) or name not in self._enabled:
            available = ", ".join(self.offered) or "none"
            raise _Refused(
                "action_disabled",
                f"{cut(str(name), 60)} is not an action of this run; there are: {available}",
            )
        if cost and self.actions_left < cost:
            raise _Refused("budget_exhausted", f"no actions left; {FINAL_ANSWER}")
        checked = check_arguments(self._schemas[name], arguments)
        try:
            return getattr(self, f"_{name}")(checked)
        except OutcomesHidden:
            raise self._outcomes_hidden() from None

    def _fit(self, draft: _Draft, cost: int) -> tuple[_Draft, dict[str, Any], str, list[int], dict[str, int]]:
        """The observation of a draft, short enough: (the draft that was fitted, the observation, its
        text, the rids it reveals for the first time, how many items each list lost). The draft is the
        one given, or the one its `instead` made when the given one was too long with every list at its
        floor."""
        body = draft.body
        full = {key: len(body[key]) for key, _ in draft.trim}
        relief = list(_RELIEF)
        text_cut = False
        while True:
            if draft.tidy is not None:
                draft.tidy(body)
            kept = [rid for rid in _handles_in(body)["R"] if rid in draft.reveals]
            dropped = {key: n - len(body[key]) for key, n in full.items() if n > len(body[key])}
            observation = dict(body)
            if dropped:
                observation["dropped"] = dropped
            if text_cut:
                observation["text_cut"] = True
            observation["budget"] = self._budget(cost, len(kept))
            text = encode(observation)
            if len(text) <= self._max_chars:
                return draft, observation, text, kept, dropped
            for key, floor in draft.trim:
                if len(body[key]) > floor:
                    body[key].pop()
                    break
            else:
                if draft.instead is not None:
                    return self._fit(draft.instead(), cost)
                if not relief:
                    raise _bad(f"the result does not fit in {self._max_chars} characters; ask for less")
                what, limit = relief.pop(0)
                if what == "texts":
                    _cut_texts(body, limit)
                else:
                    _cut_agents(body, limit)
                text_cut = True

    # --- lookups and cards ------------------------------------------------------------------------

    def _record(self, text: str) -> Record:
        return self._records([text])[0]

    def _records(self, texts: Iterable[str]) -> list[Record]:
        """The records these handles name, in order, each once. A hidden or unknown one is refused."""
        rids = list(dict.fromkeys(_parse_handle(text, "R") for text in texts))
        found = self._view.records(rids)
        if len(found) != len(rids):
            raise _unknown("R", sorted(set(rids) - {record.rid for record in found}))
        return found

    def _experiment(self, text: str) -> Experiment:
        eid = _parse_handle(text, "E")
        experiment = self._view.experiment(eid)
        if experiment is None:
            raise _unknown("E", [eid])
        return experiment

    def _query(self, text: str) -> str:
        if not query_tokens(text):
            raise _bad("query holds no word (letters or digits)")
        return text

    def _outcomes_hidden(self) -> _Refused:
        return _Refused("outcomes_hidden", "outcomes are not available in this run; work from setups")

    def _need_outcomes(self) -> None:
        if self._view.outcomes_hidden:
            raise self._outcomes_hidden()
        if self._profile.actions.reveal_requires_hypothesis and not self.hypotheses:
            raise _Refused(
                "hypothesis_required",
                "call record_hypothesis once, stating what you expect, before any outcome",
            )

    def _new_outcomes(self, rids: list[int]) -> dict[int, Outcome]:
        """The outcomes of the first of these records that are not revealed yet and that the reveals left
        pay for, read through the View. Refused when a reveal is needed and none is left."""
        need = [rid for rid in rids if rid not in self._revealed]
        if need and self.reveals_left <= 0:
            raise _Refused(
                "reveals_exhausted", "no reveals left; outcomes already revealed can still be shown"
            )
        return self._view.outcomes(need[: self.reveals_left])

    def _filters(self, args: dict[str, Any]) -> Filters:
        """The filters of a search. A key filter that no visible record carries is refused: such a
        search can only come back empty, which reads as "the atlas has nothing" when it is a slip of
        the key. A key that only hidden records carry gets the same answer as one that does not exist."""
        given = args.get("filters", {})
        for name, (key_type, hint) in _KEY_FILTERS.items():
            key = given.get(name)
            if key is not None and not self._view.refs_by_key(key_type, key):
                raise _bad(f'no record carries {name} "{cut(key, 80)}"; {hint}')
        return Filters(**given)

    def _cards(
        self, rids: Iterable[int], revealing: Iterable[int] = (), *, within: Experiment | None = None
    ) -> list[dict[str, Any]]:
        """The record cards of the visible records among `rids`, in order. A card holds setup only, and
        `revealed` only when the record's outcome was shown. `within`: the cards are the arms listed
        under that experiment, and leave out what its header says (experiment, paper, state_name, and
        context_key and species where they are the experiment's)."""
        records = self._view.records(rids)
        states = {found.eid: found for found in self._view.experiments({record.eid for record in records})}
        agents = self._view.perturbagens([record.rid for record in records])
        revealed = {*self._revealed, *revealing}
        cards = []
        for record in records:
            listed = agents[record.rid]
            card: dict[str, Any] = {"record": handle("R", record.rid)}
            if within is None:
                card |= {
                    "experiment": handle("E", record.eid),
                    "paper": handle("P", record.pid),
                    "state_name": cut(states[record.eid].state_name),
                }
            card |= {
                "perturbation": cut(record.pert_text),
                "perturbagens": [agent_entry(agent) for agent in listed[:MAX_AGENTS]],
            }
            if len(listed) > MAX_AGENTS:
                card["more_perturbagens"] = len(listed) - MAX_AGENTS
            card["context"] = cut(record.context)
            if within is None or record.context_key != within.context_key:
                card["context_key"] = record.context_key
            if within is None or record.species != within.species:
                card["species"] = record.species
            card |= {
                "setting": record.setting,
                "modality_group": record.modality_group,
                "confidence": record.experiment_confidence,
            }
            if record.rid in revealed:
                card["revealed"] = True
            cards.append(card)
        return cards

    def _paper_card(self, paper: Paper) -> dict[str, Any]:
        card: dict[str, Any] = {"paper": handle("P", paper.pid)}
        if not self._view.hide_paper_identity:
            card |= {"title": cut(paper.title), "doi": paper.doi}
        card |= {
            "year": int(paper.doi_date[:4]) if paper.doi_date else None,
            "n_experiments": self._view.n_experiments(paper),
        }
        return card

    # --- the actions ------------------------------------------------------------------------------

    def _resolve_entity(self, args: dict[str, Any]) -> _Draft:
        text = args["text"].strip()
        if not text:
            raise _bad("text is empty")
        candidates = []
        for found in self._view.resolve(text, args["kind"]):
            candidate = {
                "key": found.key,
                "key_type": found.key_type,
                "kind": found.kind,
                "action": found.action,
                "names": [cut(name, 100) for name in found.names],
                "n_records": found.n_records,
                "n_papers": found.n_papers,
                "via": found.via,
            }
            if found.alias is not None:
                candidate["alias"] = cut(found.alias, 100)
            candidates.append(candidate)
        body: dict[str, Any] = {"candidates": candidates}
        if any(candidate["via"] == TEXT_MATCH for candidate in candidates):
            body["note"] = (
                "via text marks a guess: no name the atlas itself uses matched exactly, and these keys "
                "are the ones that most papers carry on the records whose text holds the words. Check names "
                "and kind before using one"
            )
        return _Draft(body, trim=(("candidates", 1),))

    def _search_evidence(self, args: dict[str, Any]) -> _Draft:
        offset = args["offset"]
        query, filters = self._query(args["query"]), self._filters(args)
        hits, n_matching = self._view.search_setup(query, filters, limit=args["limit"], offset=offset)
        cards = self._cards(hit.rid for hit in hits)
        for card, hit in zip(cards, hits, strict=True):
            card["score"] = round(hit.score, 3)

        def tidy(body: dict[str, Any]) -> None:
            following = offset + len(body["hits"])
            body["next_offset"] = following if following < n_matching else None

        body = {
            "hits": cards,
            "n_matching": n_matching,
            "n_all_words": self._view.n_all_words(query, filters),
            "next_offset": None,
        }
        return _Draft(body, trim=(("hits", 1),), tidy=tidy)

    def _search_outcomes(self, args: dict[str, Any]) -> _Draft:
        self._need_outcomes()
        query, filters = self._query(args["query"]), self._filters(args)
        if self.reveals_left <= 0:
            raise _Refused("reveals_exhausted", "no reveals left; search_outcomes shows outcomes")
        hits = self._view.search_outcomes(query, filters, limit=args["limit"])
        # Best first, each new hit against the reveals left; the list stops at the first one not paid for.
        shown: list[int] = []
        affordable = self.reveals_left
        for hit in hits:
            if hit.rid not in self._revealed:
                if not affordable:
                    break
                affordable -= 1
            shown.append(hit.rid)
        fresh = self._view.outcomes([rid for rid in shown if rid not in self._revealed])
        cards = self._cards(shown, revealing=fresh)
        pieces, term = outcome_pieces(query), self._view.outcome_term(query)
        for card, rid in zip(cards, shown, strict=True):
            part, snippet = _outcome_snippet(fresh.get(rid) or self._revealed[rid], pieces, term)
            card["outcome_snippet"] = snippet
            if part != "delta":
                card["snippet_of"] = part
        body: dict[str, Any] = {"hits": cards}
        if len(shown) < len(hits):
            # No count: how many more records match is something about outcomes that was not paid for.
            body["warnings"] = ["more records may match; no reveals left"]
        return _Draft(body, trim=(("hits", 1),), reveals=fresh)

    def _inspect_experiment(self, args: dict[str, Any]) -> _Draft:
        if ("experiment" in args) == ("record" in args):
            raise _bad("give exactly one of experiment, record")
        focus: Record | None = None
        if "record" in args:
            focus = self._record(args["record"])
            experiment = self._view.experiment(focus.eid)
            if experiment is None:
                raise _unknown("R", [focus.rid])
        else:
            experiment = self._experiment(args["experiment"])
        paper = self._view.paper(experiment.pid)
        if paper is None:
            raise _unknown("E", [experiment.eid])
        rids = [ref.rid for ref in self._view.arms(experiment.eid)]
        siblings = [
            {
                "experiment": handle("E", other.eid),
                "state_name": cut(other.state_name),
                "n_arms": self._view.n_arms(other),
            }
            for other in self._view.experiments_of_paper(experiment.pid)
            if other.eid != experiment.eid
        ]

        def page_from(offset: int, kept: int, instead: Callable[[], _Draft] | None = None) -> _Draft:
            """The page of arms that starts at `offset`, whose first `kept` arms are the last to go."""
            page = rids[offset : offset + ARMS_PAGE]
            known = [
                {
                    "record": handle("R", rid),
                    "delta": cut(self._revealed[rid].delta),
                    "ending_cell_state": cut(self._revealed[rid].ending_cell_state),
                }
                for rid in page
                if rid in self._revealed
            ]

            def tidy(body: dict[str, Any]) -> None:
                following = offset + len(body["arms"])
                body["next_offset"] = following if following < len(rids) else None
                on_page = {arm["record"] for arm in body["arms"]}
                body["revealed"] = [item for item in known if item["record"] in on_page]

            body = {
                "experiment": handle("E", experiment.eid),
                "paper": self._paper_card(paper),
                "state": {
                    "state_name": experiment.state_name,
                    "state_text": experiment.state_text,
                    "cell_type": experiment.cell_type,
                    "lineage": experiment.lineage,
                    "is_cancer": experiment.is_cancer,
                    "cancer_type": experiment.cancer_type,
                    "cell_line": experiment.cell_line,
                    "species": experiment.species,
                    "context_key": experiment.context_key,
                    "cluster_label": experiment.state_cluster_label,
                },
                "n_arms": len(rids),
                "offset": offset,
                "arms": self._cards(page, within=experiment),
                "next_offset": None,
                "sibling_experiments": [dict(sibling) for sibling in siblings],
                "revealed": known,
            }
            trim = (("arms", max(FOCUS_KEPT, kept)), ("sibling_experiments", 0), ("arms", kept))
            return _Draft(body, trim=trim, tidy=tidy, states=(experiment.eid,), instead=instead)

        offset = args.get("offset")
        if offset is not None or focus is None:
            return page_from(offset or 0, 1)
        # By record: the page of ARMS_PAGE that holds the record, from its own start, so that the arms
        # listed before the record (controls, lower doses) are shown with it. The record is the last
        # arm of that page to be dropped. Only when the page is too long even so does it start at the
        # record instead, with as many of the arms after it as fit: an answer is never refused as too
        # long while one arm fits.
        at = rids.index(focus.rid)
        aligned = at // ARMS_PAGE * ARMS_PAGE
        if at == aligned:
            return page_from(at, 1)
        return page_from(aligned, at - aligned + 1, instead=lambda: page_from(at, 1))

    def _compare_interventions(self, args: dict[str, Any]) -> _Draft:
        if ("experiment" in args) == ("records" in args):
            raise _bad("give exactly one of records, experiment")
        with_outcomes = args["with_outcomes"]
        if with_outcomes:
            self._need_outcomes()
        warnings: list[str] = []
        if "experiment" in args:
            experiment = self._experiment(args["experiment"])
            rids = [ref.rid for ref in self._view.arms(experiment.eid)]
            if len(rids) > COMPARE_MAX:
                warnings.append(
                    f"{handle('E', experiment.eid)} has {len(rids)} arms; the first {COMPARE_MAX} are "
                    "compared, give records to choose others"
                )
            records = self._view.records(rids[:COMPARE_MAX])
        else:
            records = self._records(args["records"])
        if len(records) < 2:
            raise _bad("a comparison needs at least 2 different records")
        rids = [record.rid for record in records]
        names = {record.rid: handle("R", record.rid) for record in records}
        agents = self._view.perturbagens(rids)

        fresh: dict[int, Outcome] = {}
        if with_outcomes:
            fresh = self._new_outcomes(rids)
            without = [names[rid] for rid in rids if rid not in fresh and rid not in self._revealed]
            if without:
                warnings.append(f"{', '.join(without)}: outcome not shown, no reveals left")

        if len({record.eid for record in records}) > 1:
            warnings.append(
                f"the rows come from {len({record.eid for record in records})} experiments in "
                f"{len({record.pid for record in records})} paper(s): their starting states differ"
            )
        if len({record.species for record in records}) > 1:
            warnings.append("the rows mix species")
        same_keys: dict[tuple[str, ...], list[str]] = {}
        for record in records:
            same_keys.setdefault(record.perturbagen_keys, []).append(names[record.rid])
        for keys, group in same_keys.items():
            if len(group) > 1 and keys:
                warnings.append(
                    f"{', '.join(group)} have the same perturbagen keys: they differ in dose, timing, "
                    "context or readout (read perturbation)"
                )
        if () in same_keys:
            warnings.append(f"{', '.join(same_keys[()])}: no perturbagen key (nothing was added)")
        background = sorted(
            {
                agent.perturbagen_key
                for found in agents.values()
                for agent in found
                if agent.kind == BACKGROUND_KIND
            }
        )
        if background:
            warnings.append(
                f"background, not a tested agent: {', '.join(cut(key, 80) for key in background[:4])}"
            )

        def outcome_of(rid: int) -> dict[str, str] | None:
            outcome = fresh.get(rid) or self._revealed.get(rid)
            if not with_outcomes or outcome is None:
                return None
            return {"delta": cut(outcome.delta), "ending_cell_state": cut(outcome.ending_cell_state)}

        rows = [
            {
                "record": names[record.rid],
                "experiment": handle("E", record.eid),
                "perturbation": cut(record.pert_text),
                "differs": {},
                "outcome": outcome_of(record.rid),
            }
            for record in records
        ]

        def tidy(body: dict[str, Any]) -> None:
            # What is shared is shared by the rows shown, so it is worked out again when rows are dropped.
            left = records[: len(body["rows"])]

            def one(values: set[str]) -> str | None:
                return next(iter(values)) if len(values) == 1 else None

            common = set(left[0].perturbagen_keys).intersection(
                *(record.perturbagen_keys for record in left[1:])
            )
            shared = {
                "context_key": one({record.context_key for record in left}),
                "perturbagen_keys": sorted(common),
                "species": one({record.species for record in left}),
                "setting": one({record.setting for record in left}),
            }
            body["shared"] = shared
            for row, record in zip(body["rows"], left, strict=True):
                row["differs"] = {
                    "perturbagens": sorted(set(record.perturbagen_keys) - common),
                    "context": None if shared["context_key"] is not None else record.context_key,
                    "setting": None if shared["setting"] is not None else record.setting,
                }

        body = {"shared": {}, "rows": rows, "warnings": warnings}
        return _Draft(body, trim=(("rows", 2),), tidy=tidy, reveals=fresh)

    def _find_related_experiments(self, args: dict[str, Any]) -> _Draft:
        anchor = self._record(args["record"])
        relation = args["relation"]
        agents = self._view.perturbagens([anchor.rid])[anchor.rid]
        core = list(dict.fromkeys(a.perturbagen_key for a in agents if a.kind != BACKGROUND_KIND))
        background = list(dict.fromkeys(a.perturbagen_key for a in agents if a.kind == BACKGROUND_KIND))
        by_key = {key: {ref.rid: ref for ref in self._view.refs_by_key("perturbagen", key)} for key in core}
        with_agent = {rid: ref for refs in by_key.values() for rid, ref in refs.items()}
        if relation == "same_perturbagen":
            pool = with_agent
        else:
            in_context = {ref.rid: ref for ref in self._view.refs_by_key("context", anchor.context_key)}
            if relation == "same_context":
                pool = in_context
            else:
                pool = {rid: ref for rid, ref in in_context.items() if rid in with_agent}
        pool.pop(anchor.rid, None)
        n_shared = Counter(rid for refs in by_key.values() for rid in refs)
        ranked = _by_paper_in_turn(pool.values(), anchor.pid, n_shared)
        offset = args["offset"]
        top = ranked[offset : offset + args["limit"]]
        cards = self._cards(ref.rid for ref in top)
        for card, ref in zip(cards, top, strict=True):
            card["shared_keys"] = [key for key in core if ref.rid in by_key[key]]
            card["other_paper"] = ref.pid != anchor.pid

        def tidy(body: dict[str, Any]) -> None:
            following = offset + len(body["hits"])
            body["next_offset"] = following if following < len(ranked) else None

        body: dict[str, Any] = {
            "anchor": {"context_key": anchor.context_key, "core_keys": core, "background_keys": background},
            "hits": cards,
            "n_matching": len(pool),
            "next_offset": None,
        }
        if not core and relation != "same_context":
            body["warnings"] = [
                "the record has no perturbagen key to match on (background keys are not used)"
            ]
        return _Draft(body, trim=(("hits", 1),), tidy=tidy)

    def _reveal_outcome(self, args: dict[str, Any]) -> _Draft:
        self._need_outcomes()
        records = self._records(args["records"])
        rids = [record.rid for record in records]
        fresh = self._new_outcomes(rids)
        unpaid = [handle("R", rid) for rid in rids if rid not in fresh and rid not in self._revealed]
        items = []
        for rid in rids:
            outcome = fresh.get(rid) or self._revealed.get(rid)
            if outcome is None:
                continue
            item = {
                "record": handle("R", rid),
                "delta": outcome.delta,
                "ending_cell_state": outcome.ending_cell_state,
                "end_state_description": outcome.end_text,
            }
            if outcome.end_eid is not None:
                item["leads_to_experiment"] = handle("E", outcome.end_eid)
            items.append(item)

        def tidy(body: dict[str, Any]) -> None:
            shown = {item["record"] for item in body["outcomes"]}
            missing = [name for rid in rids if (name := handle("R", rid)) not in shown]
            body.pop("not_revealed", None)
            body.pop("warnings", None)
            if missing:
                body["not_revealed"] = missing
                reasons = (["no reveals left"] if unpaid else []) + (
                    ["the result was too long, ask for these again"] if len(missing) > len(unpaid) else []
                )
                body["warnings"] = [f"{', '.join(missing)} not shown: {'; '.join(reasons)}"]

        return _Draft({"outcomes": items}, trim=(("outcomes", 1),), tidy=tidy, reveals=fresh)

    def _record_hypothesis(self, args: dict[str, Any]) -> _Draft:
        statement = args["statement"].strip()
        words = len(statement.split())
        if not words:
            raise _bad("statement is empty")
        if words > MAX_HYPOTHESIS_WORDS:
            raise _bad(f"statement has {words} words; the limit is {MAX_HYPOTHESIS_WORDS}")
        # The handles are noted and never looked up: that would tell, for free and twenty at a time,
        # which records the question may not see. Nor are they refused for their form: the note is the
        # model's own, and a lost note would block the next outcome under reveal_requires_hypothesis.
        # A record, experiment or paper handle is kept in its plain spelling, anything else as written.
        named: dict[str, None] = {}
        for text in args.get("records", []):
            found = _HANDLE.fullmatch(text)
            if found is not None and found.group(1).upper() in _HANDLE_NAMES:
                named[handle(found.group(1).upper(), int(found.group(2)))] = None
            elif text.strip():
                named[text.strip()] = None
        entry = {"statement": statement, "confidence": args.get("confidence"), "records": list(named)}
        return _Draft({"recorded": len(self.hypotheses) + 1}, commit=lambda: self.hypotheses.append(entry))


def _by_paper_in_turn(refs: Iterable[Ref], own_pid: int, n_shared: Counter[int]) -> list[Ref]:
    """Related records in the order they are listed: other papers before the anchor's own, and among
    the other papers one record of each (its best: most shared keys, then lowest rid) before a second of
    any, so that the first page spans papers. The records of a turn, and the own paper's, are ordered by
    shared keys and then rid."""

    def best_first(ref: Ref) -> tuple[int, int]:
        return -n_shared[ref.rid], ref.rid

    by_paper: dict[int, list[Ref]] = {}
    own: list[Ref] = []
    for ref in sorted(refs, key=best_first):
        (own if ref.pid == own_pid else by_paper.setdefault(ref.pid, [])).append(ref)
    turns: list[list[Ref]] = []
    for group in by_paper.values():
        for turn, ref in enumerate(group):
            if turn == len(turns):
                turns.append([])
            turns[turn].append(ref)
    return [ref for turn in turns for ref in sorted(turn, key=best_first)] + own


def open_toolbox(profile: AtlasProfile, task: TaskRef) -> Toolbox:
    """A Toolbox over the profile's index for one task (the store is opened once per process)."""
    return Toolbox(View.open(profile, task), profile)


def main(argv: list[str] | None = None) -> int:
    """Run one action by hand: PROFILE ACTION ARGUMENTS_JSON [TASK_ID [PAPER_ID]]."""
    args = sys.argv[1:] if argv is None else argv
    if not 3 <= len(args) <= 5:
        print(
            "usage: python -m p2c_task_re.atlas.tools PROFILE.yaml ACTION 'ARGUMENTS_JSON' "
            "[TASK_ID [PAPER_ID]]",
            file=sys.stderr,
        )
        return 2
    try:
        profile = resolve_profile(load_profile(args[0]))
        task = TaskRef(
            task_id=args[3] if len(args) > 3 else "by-hand", paper_id=args[4] if len(args) > 4 else None
        )
        toolbox = open_toolbox(profile, task)
        arguments = json.loads(args[2])
    except (ProfileError, LeakageError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    result = toolbox.call(args[1], arguments)
    print(json.dumps(result.observation, ensure_ascii=False, indent=1))
    print(json.dumps(result.log, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
