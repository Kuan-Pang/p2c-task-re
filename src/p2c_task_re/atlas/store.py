"""Read-only access to an atlas index built by `p2c_task_re.atlas.build`.

    store = AtlasStore.open("outputs/atlas/p2c_v2_r3")      # the folder, or its atlas.sqlite
    hits = store.search_setup_text("ZX-17 in ALPHA-1 cells", Filters(species_group="human"), limit=8)
    cards = store.records([hit.rid for hit in hits])

The store returns what the index holds and knows nothing about what a solver may see: hiding rows, budgets
and audit are the caller's job (atlas/view.py). Two things it does guarantee:

- The file is opened immutable and read-only, one connection per thread, so no call can change it.
- What happened in a record (the `outcome` and `fts_outcome` tables) is read by the five OUTCOME READERS
  `outcomes()`, `search_outcome_text()`, `outcome_word_counts()`, `end_links()` and `end_state_eids()`
  and by nothing else. `Record` has no outcome field.

A text query is never passed to SQLite's full-text syntax as written: it is cut into words and every word
is quoted, so operators, column filters and wildcards in model-written text are plain words. By default a
record matches when it holds ANY word of the query and BM25 does the ranking, so a query of common words
matches most of the atlas: on the real index (44,523 records) such a search takes 0.1 to 0.35 s, every
other call a few milliseconds or less. Four things to know about what matches (`fts_query` has the
details):

- Matching is by word STEM (the index uses SQLite's Porter stemmer), which is what makes "macrophages"
  find "macrophage". It also makes a short symbol that ends in "s" the same term as the symbol without
  it, so search such a name together with a second word, or go through `alias_lookup` and a key filter.
- A name written with punctuation ("IL-2") is searched as its words AND as the phrase and the one-word
  spelling ("il2"); a letters-then-digits word ("PD1") also as the split phrase ("pd 1").
- The other way round is done by the index: each text table has one more column, `joined`, that no result
  ever shows. It holds the one-word spelling of what the text writes in several parts
  (`joined_spellings`: "MDA-MB-231" is also indexed as "mdamb231", "PD-L1" as "pdl1", the cell line
  "HEK 293T" as "hek293t"), so a query that writes the name as one word finds it.
- A Greek letter and its spelled-out name ("γ", "gamma") find each other, alone or at the end of a word.

A name is looked up in the `alias` table (`alias_lookup`). Its rows come from two places, told apart by
`Alias.source`: "atlas" names are what the atlas's own tables call a key, "hgnc" names are the HGNC alias
symbols, previous symbols, gene names, alias names and previous names of a gene or protein key (the last
two are names in words, "stem cell factor"; HGNC also files the name of a disorder of the gene there).
Atlas names always rank first.

Empty source cells are "" in text columns; `cell_line`, `cancer_type`, `cell_line_key`, `doi_date`,
`state_cluster`, `state_cluster_label` and `end_eid` are None when absent.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple
from urllib.parse import quote

from p2c_task_re.atlas import MANIFEST_NAME, SCHEMA_VERSION, SQLITE_NAME

KeyType = Literal["perturbagen", "cell_line", "context"]
AliasMatch = Literal["exact", "squashed", "prefix", "token"]
AliasSource = Literal["atlas", "hgnc"]
ALIAS_SOURCES: tuple[str, ...] = ("atlas", "hgnc")  # in rank order
QueryMode = Literal["any", "all"]
FilterColumn = Literal["species_group", "modality_group", "setting", "lineage"]
FILTER_COLUMNS: tuple[str, ...] = ("species_group", "modality_group", "setting", "lineage")

MAX_QUERY_TOKENS = 48  # quoted terms in one full-text expression: the words, then their other spellings
# Words that match most rows and only blur the count of matches; dropped from queries, not from the index.
# fmt: off
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or",
    "that", "the", "to", "was", "were", "with",
})
# fmt: on

# A stopword the query wrote in capitals is a name ("WAS", the "BE" of "BE(2)-C", the "A" of "vitamin A")
# and is kept. Not these two, which a model writes in capitals as search operators.
_OPERATOR_WORDS = frozenset({"and", "or"})

# (spelled-out name, Greek letter, the ONE Latin letter gene symbols use for it: IFN-γ is IFNG).
GREEK_LETTERS: tuple[tuple[str, str, str], ...] = (
    ("alpha", "α", "a"),
    ("beta", "β", "b"),
    ("gamma", "γ", "g"),
    ("delta", "δ", "d"),
    ("epsilon", "ε", "e"),
    ("zeta", "ζ", "z"),
    ("kappa", "κ", "k"),
    ("lambda", "λ", "l"),
    ("omega", "ω", "w"),
)
_GREEK_NAMES = "|".join(name for name, _, _ in GREEK_LETTERS)
_LETTER_OF = {name: letter for name, letter, _ in GREEK_LETTERS}
_NAME_OF = {letter: name for name, letter, _ in GREEK_LETTERS}
_LATIN_OF = {letter: latin for _, letter, latin in GREEK_LETTERS}
_TO_LATIN = str.maketrans(_LATIN_OF)
# A spelled-out letter at the end of a squashed name, after at least two characters and before any final
# digits: "ifngamma", "tgfbeta1". Not a name that only starts with one ("alpha1", "betaine").
_SPELLED_END = re.compile(rf"(.{{2,}}?)({_GREEK_NAMES})(\d*)")
_ENDS_SPELLED = re.compile(rf"(.{{2,}})({_GREEK_NAMES})")
_ONLY_SPELLED = re.compile(rf"(?:{_GREEK_NAMES}){{2,}}")
_LETTERS_DIGITS = re.compile(r"([^\W\d_]{2,})(\d+)")
_DIGITS_LETTERS = re.compile(r"(\d+)([^\W\d_]{2,})")

_WORD = re.compile(r"[^\W_]+")
_MAX_JOINED_PARTS = 4  # as `fts_query`: a piece of the query of 2 to 4 words is also asked as one word
_MAX_CACHED_COUNTS = 50_000  # outcome word counts kept per store
_CHUNK = 500  # ids per IN (...) list
_SQLITE_INTEGER = range(-(2**63), 2**63)


class Ref(NamedTuple):
    """A record and what owns it; enough for a caller to filter and count without loading the record."""

    rid: int
    eid: int
    pid: int


class Hit(NamedTuple):
    """A text-search hit. `score` is BM25 with the sign turned so that higher is better."""

    rid: int
    eid: int
    pid: int
    score: float


@dataclass(frozen=True, slots=True)
class Paper:
    pid: int
    paper_uuid: str
    doi: str
    doi_suffix: str
    # "YYYY-MM-DD" when the DOI suffix starts with a date. It is the day the DOI was first registered: a
    # preprint keeps its DOI through later versions, so the version in the atlas can be newer than this.
    doi_date: str | None
    title: str
    source: str
    n_records: int
    n_experiments: int


@dataclass(frozen=True, slots=True)
class Experiment:
    """One paper x one starting state."""

    eid: int
    state_key: str
    pid: int
    state_name: str
    starting_cell_state: str
    state_text: str
    species: str
    species_group: str
    cell_type: str
    lineage: str
    is_cancer: bool | None
    cancer_type: str | None
    cell_line: str | None
    context_key: str
    state_cluster: int | None
    state_cluster_label: str | None
    n_records: int


@dataclass(frozen=True, slots=True)
class Record:
    """One triplet's setup: what was done to what. The outcome is not here (see `AtlasStore.outcomes`)."""

    rid: int
    row_id: str
    eid: int
    pid: int
    pert_text: str
    context: str
    modality: str
    modality_group: str
    species: str
    species_group: str
    setting: str
    context_key: str
    cell_line_key: str | None
    lineage: str
    is_cancer: bool | None
    experiment_confidence: str
    source: str
    n_perturbagens: int
    perturbagen_keys: tuple[str, ...]
    cell_line_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Outcome:
    """What happened in a record. `end_eid` is the experiment that starts from the end state, when the
    same paper has one and it is not the record's own experiment."""

    rid: int
    delta: str
    ending_cell_state: str
    end_text: str
    end_key: str
    end_eid: int | None


@dataclass(frozen=True, slots=True)
class Perturbagen:
    rid: int
    name: str
    kind: str
    action: str
    perturbagen_key: str


@dataclass(frozen=True, slots=True)
class Alias:
    """A name for a key. `n_records` / `n_papers` count the KEY over the whole index (not this name, and
    not after any hiding); `name_records` counts the records that use this name for the key (0 for a name
    no record uses: a cell-line key under its own spelling, and every "hgnc" name)."""

    name_lc: str
    key: str
    key_type: str  # "perturbagen" | "cell_line"
    kind: str  # the perturbagen kind, or "cell_line"
    action: str  # "" for a cell line
    name: str
    n_records: int
    n_papers: int
    name_records: int
    # "atlas": a name the atlas's own tables give the key. "hgnc": an HGNC alias symbol, previous symbol,
    # gene name, alias name or previous name of the key's gene (for an antibody key, with "anti-" in
    # front); no record wrote it.
    source: str = "atlas"


@dataclass(frozen=True, slots=True)
class Filters:
    """Equality filters on a record. `perturbagen_key` matches a record that has that perturbagen."""

    species_group: str | None = None
    modality_group: str | None = None
    setting: str | None = None
    lineage: str | None = None
    is_cancer: bool | None = None
    perturbagen_key: str | None = None
    context_key: str | None = None
    cell_line_key: str | None = None

    _COLUMNS: ClassVar[tuple[str, ...]] = (
        "species_group",
        "modality_group",
        "setting",
        "lineage",
        "context_key",
        "cell_line_key",
    )

    def where(self) -> tuple[list[str], list[Any]]:
        """SQL conditions on the `record` table aliased `r`, and their parameters."""
        clauses: list[str] = []
        params: list[Any] = []
        for column in self._COLUMNS:
            value = getattr(self, column)
            if value is not None:
                clauses.append(f"r.{column} = ?")
                params.append(value)
        if self.is_cancer is not None:
            clauses.append("r.is_cancer = ?")
            params.append(int(self.is_cancer))
        if self.perturbagen_key is not None:
            clauses.append("r.rid IN (SELECT rid FROM perturbagen WHERE perturbagen_key = ?)")
            params.append(self.perturbagen_key)
        return clauses, params


def squash(text: str) -> str:
    """Lower-cased letters and digits only: "MDA-MB-231" and "mdamb231" squash to the same string."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def joined_spellings(text: str, *, name: bool = False) -> list[str]:
    """The one-word spellings of what `text` writes in several parts, lower-cased and each once: what the
    build puts in the `joined` column of the two text tables.

    A part is a run of letters and digits (a word of the index). Where parts stand together with no blank
    between them, every 2, 3 or 4 parts that follow each other are joined: "MDA-MB-231" gives "mdamb",
    "mdamb231" and "mb231"; "anti-PD-L1," gives "antipd", "antipdl1" and "pdl1"; "C57BL/6" gives
    "c57bl6"; "BE(2)-C" gives "be2", "be2c" and "2c". A spelling without a letter is left out (the "15"
    of "1.5" would make a search for the number 15 match), and a part that stands alone has none. With
    `name` the whole text is taken as one name, so its blanks join too: "HEK 293T" gives "hek293t", and
    "RAW 264.7" gives "raw264" and "raw2647"."""
    lowered = text.lower()
    found: dict[str, None] = {}
    for piece in [lowered] if name else lowered.split():
        if piece.isalnum():
            continue  # one part: most of a text, and nothing to join
        parts = _WORD.findall(piece)
        for start in range(len(parts) - 1):
            for end in range(start + 2, min(start + _MAX_JOINED_PARTS, len(parts)) + 1):
                spelling = "".join(parts[start:end])
                if not spelling.isdigit() and any(ch.isalpha() for ch in spelling):
                    found[spelling] = None
    return list(found)


def greek_folds(squashed: str) -> list[str]:
    """The other ways a squashed name with a Greek letter in it may be filed, most likely first; [] when
    it has none. A Greek letter becomes the ONE Latin letter gene symbols use ("ifnγ" -> "ifng", not
    "ifngamma") and also its spelled-out name; a spelled-out letter at the end of the name (before any
    final digits) becomes the Latin letter and the Greek one ("ifngamma" -> "ifng", "ifnγ"; "tgfbeta1" ->
    "tgfb1", "tgfβ1"). The name itself is never in the list."""
    folds: list[str] = []
    if any(ch in _LATIN_OF for ch in squashed):
        folds.append(squashed.translate(_TO_LATIN))
        folds.append("".join(_NAME_OF.get(ch, ch) for ch in squashed))
    spelled = _SPELLED_END.fullmatch(squashed)
    if spelled is not None:
        stem, name, digits = spelled.groups()
        folds.append(stem.translate(_TO_LATIN) + _LATIN_OF[_LETTER_OF[name]] + digits)
        folds.append(stem + _LETTER_OF[name] + digits)
    return [fold for fold in dict.fromkeys(folds) if fold != squashed]


def query_tokens(text: str, *, stopwords: bool = True) -> list[str]:
    """The distinct words of a query in order, lower-cased, at most MAX_QUERY_TOKENS. A word is a run of
    letters and digits, as the index tokenizer cuts.

    With `stopwords` (the default) the words of STOPWORDS are left out unless nothing else is left. A
    stopword the query wrote in capitals is kept, because it is then a name ("WAS knockout", "BE(2)-C",
    "vitamin A"); "AND" and "OR" are not, nor a one-letter word that opens the query. `stopwords=False`
    keeps every word: a name lookup has no use for a stoplist."""
    written = _WORD.findall(text)
    words = list(dict.fromkeys(word.lower() for word in written))
    if stopwords:
        names = {
            word.lower()
            for place, word in enumerate(written)
            if word.isupper() and (len(word) > 1 or place > 0)
        } - _OPERATOR_WORDS
        words = [word for word in words if word not in STOPWORDS or word in names] or words
    return words[:MAX_QUERY_TOKENS]


def _other_spellings(word: str) -> list[str]:
    """Other ways the text may write one query word; an entry with a space in it is a phrase.

    A Greek letter and its spelled-out name stand for each other, as the whole word ("γ", "gamma"; "γδ",
    "gammadelta") or at its end ("ifnγ", "ifngamma", which the text may also write in two words). A word
    of letters then digits, or digits then letters, may be written in two ("pd1" / "pd 1", "5fu" /
    "5 fu")."""
    if word in _LETTER_OF:
        return [_LETTER_OF[word]]
    if word in _NAME_OF:
        return [_NAME_OF[word]]
    if all(ch in _NAME_OF for ch in word):
        names = [_NAME_OF[ch] for ch in word]
        return ["".join(names), " ".join(names)]
    if _ONLY_SPELLED.fullmatch(word):
        names = re.findall(_GREEK_NAMES, word)
        return ["".join(_LETTER_OF[name] for name in names), " ".join(names)]
    spelled = _ENDS_SPELLED.fullmatch(word)
    if spelled is not None:
        stem, name = spelled.groups()
        return [stem + _LETTER_OF[name], f"{stem} {_LETTER_OF[name]}", f"{stem} {name}"]
    if len(word) > 2 and word[-1] in _NAME_OF:
        stem, name = word[:-1], _NAME_OF[word[-1]]
        return [stem + name, f"{stem} {name}", f"{stem} {word[-1]}"]
    for pattern in (_LETTERS_DIGITS, _DIGITS_LETTERS):
        split = pattern.fullmatch(word)
        if split is not None:
            return [" ".join(split.groups())]
    return []


def _swap_greek(word: str) -> str:
    return _LETTER_OF.get(word) or _NAME_OF.get(word) or word


def fts_query(
    text: str, mode: QueryMode = "any", *, stopwords: bool = True, variants: bool = True
) -> str | None:
    """The FTS5 expression for a free-text query, or None when it has no word. Every term is a quoted
    string, so nothing in `text` is read as FTS5 syntax.

    The terms are the words of `query_tokens(text, stopwords=stopwords)` and, with `variants`, other
    spellings that are ADDED to the words, never put in their place:

    - of one word: `_other_spellings` (Greek letter / spelled-out name, letters-digits split);
    - of a blank-separated piece of the query that is 2 to 4 words ("IL-2", "MDA-MB-231", "TNF-alpha"):
      the piece as a phrase ("il 2": the words next to each other) and as one word ("il2"), and both
      again with a Greek letter / name swapped ("tnf α", "tnfα").

    mode "any": a record matches when it holds any term; a phrase match ranks a record higher than its
    words apart. mode "all": a record must hold every word, where another spelling of a word stands for
    the word and the one-word spelling of a piece stands for the words of the piece. Words and other
    spellings together are at most MAX_QUERY_TOKENS terms; the words come first."""
    words = query_tokens(text, stopwords=stopwords)
    if not words:
        return None
    joiner = " OR " if mode == "any" else " AND "
    if not variants:
        return joiner.join(f'"{word}"' for word in words)
    kept = set(words)
    room = MAX_QUERY_TOKENS - len(words)
    used = set(words)  # a term is given once in mode "any"

    def take(spellings: list[str]) -> list[str]:
        nonlocal room
        fresh = [spelling for spelling in dict.fromkeys(spellings) if spelling not in used][: max(room, 0)]
        room -= len(fresh)
        if mode == "any":
            used.update(fresh)
        return fresh

    extras: list[str] = []  # mode "any": every other spelling, in query order
    pieces: dict[str, None] = {}  # mode "all": one bracketed expression per piece of the query
    for piece in text.split():
        written = [word.lower() for word in _WORD.findall(piece)]
        mine = list(dict.fromkeys(word for word in written if word in kept))
        if not mine:
            continue
        per_word = {word: take(_other_spellings(word)) for word in mine}
        joined: list[str] = []
        if 2 <= len(written) <= 4:
            swapped = [_swap_greek(word) for word in written]
            joined = [" ".join(written), "".join(written), " ".join(swapped), "".join(swapped)]
            # In mode "all" the phrase adds nothing to its own words; the one-word spellings stand for
            # the piece only when no word of it was dropped.
            if mode == "all":
                joined = [joined[1], joined[3]] if len(mine) == len(set(written)) else []
            joined = take(joined)
        if mode == "any":
            extras += [spelling for word in mine for spelling in per_word[word]] + joined
            continue
        groups = [
            f'("{word}" OR ' + " OR ".join(f'"{other}"' for other in per_word[word]) + ")"
            if per_word[word]
            else f'"{word}"'
            for word in mine
        ]
        whole = " AND ".join(groups)
        if joined:
            whole = f"(({whole}) OR " + " OR ".join(f'"{other}"' for other in joined) + ")"
        pieces[whole] = None
    if mode == "any":
        return " OR ".join(f'"{term}"' for term in [*words, *extras])
    return " AND ".join(pieces)


def index_file(path: Path | str) -> Path:
    """`path` itself when it names the SQLite file, else the atlas.sqlite inside the folder `path`."""
    path = Path(path)
    return path / SQLITE_NAME if path.is_dir() or path.suffix != ".sqlite" else path


def read_manifest(path: Path | str) -> dict[str, Any]:
    """The manifest.json beside an index (`path` is the index folder or its SQLite file)."""
    return json.loads((index_file(path).parent / MANIFEST_NAME).read_text(encoding="utf-8"))


def _chunks(ids: Sequence[Any]) -> Iterator[Sequence[Any]]:
    for start in range(0, len(ids), _CHUNK):
        yield ids[start : start + _CHUNK]


def _marks(n: int) -> str:
    return ",".join("?" * n)


_PAPER = "pid, paper_uuid, doi, doi_suffix, doi_date, title, source, n_records, n_experiments"
_EXPERIMENT = (
    "eid, state_key, pid, state_name, starting_cell_state, state_text, species, species_group, cell_type, "
    "lineage, is_cancer, cancer_type, cell_line, context_key, state_cluster, state_cluster_label, n_records"
)
_RECORD = (
    "rid, row_id, eid, pid, pert_text, context, modality, modality_group, species, species_group, setting, "
    "context_key, cell_line_key, lineage, is_cancer, experiment_confidence, source, n_perturbagens, "
    "perturbagen_keys, cell_line_keys"
)
_ALIAS = "name_lc, key, key_type, kind, action, name, n_records, n_papers, name_records, source"
# Atlas names before HGNC names, then the most used key, then the most used name.
_ALIAS_RANK = "(source != 'atlas')"
_ALIAS_ORDER = "n_records DESC, name_records DESC, name_lc, key, aid"


def _flag(value: int | None) -> bool | None:
    return None if value is None else bool(value)


def _keys(value: str) -> tuple[str, ...]:
    return tuple(key for key in value.split(";") if key)


def _experiment(row: tuple) -> Experiment:
    return Experiment(*row[:10], _flag(row[10]), *row[11:])


def _record(row: tuple) -> Record:
    return Record(*row[:14], _flag(row[14]), *row[15:18], _keys(row[18]), _keys(row[19]))


class AtlasStore:
    """One atlas index, read-only. Safe to share between threads: each thread gets its own connection."""

    _opened: ClassVar[dict[Path, AtlasStore]] = {}
    _opened_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self, path: Path | str) -> None:
        self.path = index_file(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"no atlas index at {self.path}; build one with `python -m p2c_task_re.atlas.build`"
            )
        # immutable=1 also skips locking, which a network file system may not support.
        self._uri = f"file:{quote(str(self.path))}?mode=ro&immutable=1"
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._word_counts: dict[str, int] = {}  # outcome_word_counts; the index never changes
        self._meta = dict(self._all("SELECT key, value FROM meta"))
        if self._meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"{self.path} has schema version {self._meta.get('schema_version')!r}, "
                f"this code reads version {SCHEMA_VERSION!r}"
            )

    @classmethod
    def open(cls, path: Path | str) -> AtlasStore:
        """The store for `path`, created once per process."""
        key = index_file(path).resolve()
        with cls._opened_lock:
            if key not in cls._opened:
                cls._opened[key] = cls(key)
            return cls._opened[key]

    def close(self) -> None:
        """Close every thread's connection and forget the store in the per-process cache."""
        with self._lock:
            for connection in self._connections:
                connection.close()
            self._connections.clear()
        self._local = threading.local()
        with self._opened_lock:
            if self._opened.get(self.path) is self:
                del self._opened[self.path]

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            # check_same_thread is off only so close() can run from another thread.
            connection = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
            self._local.connection = connection
            with self._lock:
                self._connections.append(connection)
        return connection

    def _all(self, sql: str, params: Sequence[Any] = ()) -> list[tuple]:
        return self._connection().execute(sql, params).fetchall()

    def _by_ids(self, sql: str, ids: Iterable[int]) -> list[tuple]:
        """Rows of `sql` (which holds one `{ids}` placeholder) for every id, in chunks. A number SQLite
        cannot hold is an id nothing has, and is skipped like any other unknown id."""
        wanted = [one for one in dict.fromkeys(ids) if not isinstance(one, int) or one in _SQLITE_INTEGER]
        rows: list[tuple] = []
        for chunk in _chunks(wanted):
            rows.extend(self._all(sql.format(ids=_marks(len(chunk))), chunk))
        return rows

    # --- the index itself -------------------------------------------------------------------------

    @property
    def index_id(self) -> str:
        return self._meta["index_id"]

    def meta(self) -> dict[str, str]:
        """The `meta` table: index_id, schema_version, source_name and the n_* row counts."""
        return dict(self._meta)

    def counts(self) -> dict[str, int]:
        """Row counts by table: papers, experiments, records, perturbagens, aliases."""
        return {key[2:]: int(value) for key, value in self._meta.items() if key.startswith("n_")}

    # --- papers, experiments, records -------------------------------------------------------------

    def papers(self, pids: Iterable[int] | None = None) -> list[Paper]:
        """The papers with these ids in the order given (unknown ids are skipped), or every paper."""
        if pids is None:
            return [Paper(*row) for row in self._all(f"SELECT {_PAPER} FROM paper ORDER BY pid")]
        pids = list(pids)
        found = {
            row[0]: Paper(*row)
            for row in self._by_ids(f"SELECT {_PAPER} FROM paper WHERE pid IN ({{ids}})", pids)
        }
        return [found[pid] for pid in pids if pid in found]

    def paper(self, pid: int) -> Paper | None:
        return next(iter(self.papers([pid])), None)

    def experiments(self, eids: Iterable[int]) -> list[Experiment]:
        """The experiments with these ids in the order given; unknown ids are skipped."""
        eids = list(eids)
        sql = f"SELECT {_EXPERIMENT} FROM experiment WHERE eid IN ({{ids}})"
        found = {row[0]: _experiment(row) for row in self._by_ids(sql, eids)}
        return [found[eid] for eid in eids if eid in found]

    def experiment(self, eid: int) -> Experiment | None:
        return next(iter(self.experiments([eid])), None)

    def experiments_of_paper(self, pid: int) -> list[Experiment]:
        rows = self._all(f"SELECT {_EXPERIMENT} FROM experiment WHERE pid = ? ORDER BY eid", (pid,))
        return [_experiment(row) for row in rows]

    def records(self, rids: Iterable[int]) -> list[Record]:
        """The records with these ids in the order given; unknown ids are skipped."""
        rids = list(rids)
        found = {
            row[0]: _record(row)
            for row in self._by_ids(f"SELECT {_RECORD} FROM record WHERE rid IN ({{ids}})", rids)
        }
        return [found[rid] for rid in rids if rid in found]

    def record(self, rid: int) -> Record | None:
        return next(iter(self.records([rid])), None)

    def refs(self, rids: Iterable[int]) -> list[Ref]:
        """(rid, eid, pid) of these records in the order given; unknown ids are skipped."""
        rids = list(rids)
        found = {
            row[0]: Ref(*row)
            for row in self._by_ids("SELECT rid, eid, pid FROM record WHERE rid IN ({ids})", rids)
        }
        return [found[rid] for rid in rids if rid in found]

    def refs_of_experiment(self, eid: int) -> list[Ref]:
        return [
            Ref(*row)
            for row in self._all("SELECT rid, eid, pid FROM record WHERE eid = ? ORDER BY rid", (eid,))
        ]

    def refs_of_papers(self, pids: Iterable[int]) -> list[Ref]:
        """Every record of these papers, by rid."""
        rows = self._by_ids("SELECT rid, eid, pid FROM record WHERE pid IN ({ids})", pids)
        return sorted(Ref(*row) for row in rows)

    def rids_of_row_ids(self, row_ids: Iterable[str]) -> dict[str, int]:
        """Source `row_id` -> rid, for the row ids the index knows."""
        return dict(self._by_ids("SELECT row_id, rid FROM record WHERE row_id IN ({ids})", row_ids))

    def perturbagens(self, rids: Iterable[int]) -> dict[int, list[Perturbagen]]:
        """The perturbagens of each record in source order; a record without any maps to []."""
        rids = list(rids)
        found: dict[int, list[Perturbagen]] = {rid: [] for rid in rids}
        sql = (
            "SELECT rid, name, kind, action, perturbagen_key, rowid FROM perturbagen "
            "WHERE rid IN ({ids}) ORDER BY rowid"
        )
        for row in sorted(self._by_ids(sql, rids), key=lambda row: row[5]):
            found[row[0]].append(Perturbagen(*row[:5]))
        return found

    def refs_by_key(self, key_type: KeyType, key: str) -> list[Ref]:
        """The records that carry a perturbagen key, a cell-line key or a context key, by rid. A record
        that names several cell lines has no `cell_line_key` and is not found under either line."""
        if key_type == "perturbagen":
            sql = (
                "SELECT r.rid, r.eid, r.pid FROM perturbagen p JOIN record r ON r.rid = p.rid "
                "WHERE p.perturbagen_key = ? ORDER BY r.rid"
            )
        elif key_type == "cell_line":
            sql = "SELECT rid, eid, pid FROM record WHERE cell_line_key = ? ORDER BY rid"
        elif key_type == "context":
            sql = "SELECT rid, eid, pid FROM record WHERE context_key = ? ORDER BY rid"
        else:
            raise ValueError(f"unknown key type {key_type!r}")
        return [Ref(*row) for row in self._all(sql, (key,))]

    def select(self, filters: Filters) -> list[Ref]:
        """Every record that passes `filters`, by rid."""
        clauses, params = filters.where()
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return [
            Ref(*row)
            for row in self._all(f"SELECT r.rid, r.eid, r.pid FROM record r{where} ORDER BY r.rid", params)
        ]

    def distinct_values(self, column: FilterColumn) -> list[str]:
        """The values a categorical record column takes, most frequent first (ties by value); "" is
        left out. These are the values the equality filters of `Filters` can match."""
        if column not in FILTER_COLUMNS:
            raise ValueError(f"no value list for column {column!r}; one of {FILTER_COLUMNS}")
        sql = f"SELECT {column} FROM record WHERE {column} != '' GROUP BY 1 ORDER BY COUNT(*) DESC, 1"
        return [row[0] for row in self._all(sql)]

    # --- names -> keys ----------------------------------------------------------------------------

    def alias_lookup(
        self,
        text: str,
        match: AliasMatch = "exact",
        *,
        key_type: Literal["perturbagen", "cell_line"] | None = None,
        kind: str | None = None,
        limit: int = 50,
    ) -> list[Alias]:
        """Names that match `text`: atlas names before HGNC names (`Alias.source`), then the most used
        key first.

        exact: the lower-cased name equals the lower-cased text. squashed: equal once both are cut down to
        letters and digits ("IL-2" finds "IL2"); a text that writes a Greek letter, or spells one out at
        its end, is also tried in its other forms (`greek_folds`: "IFN-γ" and "IFN-gamma" find "IFNG"),
        the text as written first. prefix: the name starts with the text. token: the name holds every
        word of the text as a whole word (every word: no stoplist, no other spellings).
        """
        needle = text.strip().lower()
        params: list[Any]
        order: list[str] = [_ALIAS_RANK]
        order_params: list[Any] = []
        if match == "exact":
            clauses, params = ["name_lc = ?"], [needle]
        elif match == "squashed":
            forms = [squash(needle)]
            forms += greek_folds(forms[0])
            clauses, params = [f"name_sq IN ({_marks(len(forms))})"], forms
            if len(forms) > 1:
                order.append(f"CASE name_sq {'WHEN ? THEN ? ' * len(forms)}END")
                order_params = [value for place, form in enumerate(forms) for value in (form, place)]
        elif match == "prefix":
            # The range is what the index on name_lc serves; the substr test is the exact condition.
            clauses = ["substr(name_lc, 1, ?) = ?", "name_lc >= ?", "name_lc < ?"]
            params = [len(needle), needle, needle, needle + "\U0010ffff"]
        elif match == "token":
            clauses = ["aid IN (SELECT rowid FROM fts_alias WHERE fts_alias MATCH ?)"]
            params = [fts_query(needle, "all", stopwords=False, variants=False)]
        else:
            raise ValueError(f"unknown alias match {match!r}")
        if not params[0]:
            return []
        if key_type is not None:
            clauses.append("key_type = ?")
            params.append(key_type)
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        sql = (
            f"SELECT {_ALIAS} FROM alias WHERE {' AND '.join(clauses)} "
            f"ORDER BY {', '.join([*order, _ALIAS_ORDER])} LIMIT ?"
        )
        return [Alias(*row) for row in self._all(sql, [*params, *order_params, limit])]

    def aliases_of_key(self, key_type: Literal["perturbagen", "cell_line"], key: str) -> list[Alias]:
        """Every name of a key: atlas names before HGNC names, then the most used name first."""
        sql = (
            f"SELECT {_ALIAS} FROM alias WHERE key_type = ? AND key = ? "
            f"ORDER BY {_ALIAS_RANK}, name_records DESC, name_lc, aid"
        )
        return [Alias(*row) for row in self._all(sql, (key_type, key))]

    # --- text search ------------------------------------------------------------------------------

    def search_setup_text(
        self,
        query: str,
        filters: Filters | None = None,
        *,
        limit: int | None = None,
        mode: QueryMode = "any",
    ) -> list[Hit]:
        """Records ranked by BM25 over the setup text (state, perturbation, context, entity names, and
        the one-word spellings of the `joined` column), best first, ties by rid. No outcome text is
        searched. `limit=None` returns every match."""
        return self._search("fts_setup", query, filters, limit, mode)

    def match_setup_text(
        self, query: str, filters: Filters | None = None, *, mode: QueryMode = "all"
    ) -> list[Ref]:
        """The records `search_setup_text(query, filters, mode=mode)` finds, by rid and without a score:
        for counting matches. By default the records that hold EVERY word of the query. Nothing is
        ranked, so this costs a fraction of the search (about a millisecond when few records match)."""
        expression = fts_query(query, mode)
        if expression is None:
            return []
        clauses, params = (filters or Filters()).where()
        where = "".join(f" AND {clause}" for clause in clauses)
        sql = (
            "SELECT r.rid, r.eid, r.pid FROM fts_setup JOIN record r ON r.rid = fts_setup.rowid "
            f"WHERE fts_setup MATCH ?{where} ORDER BY r.rid"
        )
        return [Ref(*row) for row in self._all(sql, [expression, *params])]

    def _search(
        self, table: str, query: str, filters: Filters | None, limit: int | None, mode: QueryMode
    ) -> list[Hit]:
        expression = fts_query(query, mode)
        if expression is None:
            return []
        clauses, params = (filters or Filters()).where()
        where = "".join(f" AND {clause}" for clause in clauses)
        sql = (
            f"SELECT r.rid, r.eid, r.pid, -bm25({table}) FROM {table} JOIN record r ON r.rid = {table}.rowid "
            f"WHERE {table} MATCH ?{where} ORDER BY bm25({table}), r.rid"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [Hit(*row) for row in self._all(sql, [expression, *params])]

    # --- outcomes: the only five readers of `outcome` and `fts_outcome` ----------------------------

    def outcomes(self, rids: Iterable[int]) -> dict[int, Outcome]:
        """What happened in each of these records; unknown ids are absent from the result."""
        columns = "rid, delta, ending_cell_state, end_text, end_key, end_eid"
        sql = f"SELECT {columns} FROM outcome WHERE rid IN ({{ids}})"
        return {row[0]: Outcome(*row) for row in self._by_ids(sql, rids)}

    def search_outcome_text(
        self,
        query: str,
        filters: Filters | None = None,
        *,
        limit: int | None = None,
        mode: QueryMode = "any",
    ) -> list[Hit]:
        """Records ranked by BM25 over the outcome text (delta, end state, end-state description, and
        their one-word spellings in the `joined` column), best first, ties by rid. A hit says that the
        outcome matches, so treat hits as revealed outcomes."""
        return self._search("fts_outcome", query, filters, limit, mode)

    def outcome_word_counts(self, words: Iterable[str]) -> dict[str, int]:
        """word -> the number of outcome rows of the WHOLE index whose indexed text holds it: how common
        a word is in outcome text, for telling a specific query word from a filler word. Every given
        word is a key; 0 when no outcome holds it (or it has no letter or digit).

        The word itself is counted, after the table's stemming ("macrophages" and "macrophage" have one
        count), in any of delta, end state and end-state description, and in the `joined` column: "pdl1"
        counts the outcomes that write "PDL1" or "PD-L1". The other spellings `fts_query` adds to a
        search are not counted ("pd1" does not count "PD 1"; "tnfα" does not count "TNF-alpha"). A word
        with a blank in it is counted as that phrase ("pd l1": the words next to each other, whatever
        stands between them in the text). Pass words as `query_tokens` returns them.

        The count is over every record, hidden ones included, and comes from outcome text: use it to
        choose between words, never show it. One count is a walk of the word's row list (about 3 ms for
        "cells", the most common stem of the real index; under 0.5 ms for a word in fewer than 5,000
        outcomes) and is kept by the store, so asking again costs nothing."""
        counts: dict[str, int] = {}
        for word in dict.fromkeys(words):
            count = self._word_counts.get(word)
            if count is None:
                phrase = " ".join(_WORD.findall(word))  # the index folds the letter case itself
                count = 0
                if phrase:
                    sql = "SELECT count(*) FROM fts_outcome WHERE fts_outcome MATCH ?"
                    count = self._all(sql, (f'"{phrase}"',))[0][0]
                if len(self._word_counts) < _MAX_CACHED_COUNTS:
                    self._word_counts[word] = count
            counts[word] = count
        return counts

    def end_links(self, rids: Iterable[int]) -> dict[int, int]:
        """record -> the experiment that starts from its end state (`Outcome.end_eid`), for those of
        these records that have one; the others, and unknown ids, are absent. This is part of what
        happened in a record: a caller that shows it, or acts on it visibly, gives an outcome away."""
        sql = "SELECT rid, end_eid FROM outcome WHERE end_eid IS NOT NULL AND rid IN ({ids})"
        return dict(self._by_ids(sql, rids))

    def end_state_eids(self) -> set[int]:
        """Every experiment that some record of the index ends in (the `end_eid` of any outcome). The
        state such an experiment starts from is another record's end state, word for word, so its card
        and its text are outcome text of that record."""
        return {row[0] for row in self._all("SELECT DISTINCT end_eid FROM outcome WHERE end_eid IS NOT NULL")}
