"""Build the atlas index: the source tables of the p2c atlas -> one SQLite file a solver's tools query.

    uv run python -m p2c_task_re.atlas.build --sources configs/atlas/sources/p2c_v2.yaml \\
        --out outputs/atlas/p2c_v2_r3

writes `<out>/atlas.sqlite` and `<out>/manifest.json`. An existing non-empty `<out>` is refused (a rebuild
goes to a new folder); the files are written under a temporary name beside `<out>` and renamed when the
build has passed its checks. The same source files give the same ids and rows (and, with the same SQLite
library, the same bytes): ids follow first appearance in triplets.csv and nothing in the SQLite file
depends on the time or the machine. Times and paths are in the manifest only.

Tables (read them through `p2c_task_re.atlas.store.AtlasStore`):

    meta         index_id, schema_version, source_name, n_papers / n_experiments / n_records / ...
    paper        one per source paper; doi_suffix is what a benchmark task calls paper_id, doi_date the
                 date in it: the day the DOI was first registered (see below)
    experiment   one paper x one starting state (state_key)
    record       one triplet's SETUP: no outcome column
    outcome      what happened: delta, ending_cell_state, end_text, end_key, end_eid
    perturbagen  the normalized agents of a record, one row per (record, key)
    alias        lower-cased names -> perturbagen keys and cell-line keys; `source` says where a name is
                 from: "atlas" (the source tables) or "hgnc" (the optional HGNC file)
    fts_setup    full text of state, perturbation, context and entity names (rowid = rid), and `joined`
    fts_outcome  full text of delta, ending_cell_state and end_text (rowid = rid), and `joined`
    fts_alias    full text of alias names (rowid = alias.aid)

The `joined` column of the two text tables is never shown: it holds the one-word spelling of every name
the record's text writes in several parts (`store.joined_spellings`), so that "MDAMB231" finds the records
written "MDA-MB-231" and "PDL1" the outcomes written "PD-L1". In fts_setup it is made from the state,
perturbation and context text, from each perturbagen name and the cell type, and from the cell-line name
taken as one name (there a blank joins too: "RAW 264.7" -> "raw2647"; perturbagen names and cell types
are mostly phrases, "breast carcinoma cell", so their blanks do not join). It also holds the record's
cell-line keys, the form a card shows. In fts_outcome it is made from the three outcome texts and from
nothing else.

What the build does with the source tables' known quirks:

- A `state_key` is used whole and never split (some hold extra colons); the paper comes from `paper_id`.
- Repeated `(row_id, perturbagen_key)` rows keep the first row; the other names stay findable through
  `alias` and `fts_setup`. A triplet with no perturbagen is a record with `n_perturbagens = 0`.
- A starting state's species and context key can differ between its rows: the experiment gets the most
  frequent value (the earliest on a tie) and every record keeps its own.
- A starting state's rows can name different cell lines (some name one, some none): the experiment then
  shows no `cell_line`, and each record is found under the line of its own row. No state of p2c_v2 is
  such a case; 141 of the states p2c_v2_ext adds are.
- A `row_id` that appears twice in triplets.csv, triplets_norm.csv or trajectories.csv stops the build:
  the expected counts could not show which of the two rows a record was built from.
- A row with fewer or more cells than its file's header stops the build, in any of the four CSV files and
  in the HGNC file: a cut-off row would otherwise become a record with empty fields that no count shows.
  The error names the file and the row (its `row_id` when it has one, and the line).
- `doi_date` is read from the DOI suffix, so it is the day the DOI was FIRST registered. A preprint keeps
  its DOI through later versions: the version the atlas was extracted from can be newer than `doi_date`
  (in p2c_v2, 99 of the 447 papers of source `post_jan_2026`, all taken from the February and March 2026
  content drops, have a `doi_date` before 2026-02-01). The manifest repeats this under `source_notes`.
- The normalized names in perturbagens_norm.csv are HGNC symbols for genes and proteins, which is not how
  papers or people write them. When the sources name an `hgnc` file (HGNC's hgnc_complete_set.txt), every
  `gene|...|SYMBOL`, `biologic|SYMBOL` and `biologic|ANTI-SYMBOL` key whose SYMBOL is an approved HGNC
  symbol also gets that gene's alias symbols, previous symbols, gene name, alias names and previous
  names (HGNC columns alias_symbol, prev_symbol, name, alias_name, prev_name) as `alias` rows with
  `source = "hgnc"` ("anti-" in front for an antibody key). They are added after every atlas name, so a
  build with and without the file gives the atlas names the same rows.
- `index_id` is the first 16 hex digits of the SHA-256 over the bytes of the source files, in the order
  triplets, triplets_norm, perturbagens_norm, trajectories, cluster_labels and then, when named, hgnc.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from p2c_task_re.atlas import MANIFEST_NAME, SCHEMA_VERSION, SQLITE_NAME
from p2c_task_re.atlas.store import joined_spellings, squash

SOURCE_FILES = ("triplets", "triplets_norm", "perturbagens_norm", "trajectories", "cluster_labels")
OPTIONAL_SOURCE_FILES = ("hgnc",)  # hashed after the five, when the sources name them

TRIPLET_COLUMNS = [
    "row_id",
    "paper_id",
    "doi",
    "title",
    "state_key",
    "starting_cell_state",
    "state_name",
    "ending_cell_state",
    "state_text",
    "pert_text",
    "modality",
    "modality_group",
    "species",
    "species_group",
    "context",
    "delta",
    "experiment_confidence",
    "source",
    "state_cluster",
]
NORM_COLUMNS = [
    "row_id",
    "setting",
    "perturbagen_keys",
    "cell_type",
    "lineage",
    "is_cancer",
    "cancer_type",
    "cell_line",
    "cell_line_keys",
    "cell_line_key",
    "context_key",
]
PERTURBAGEN_COLUMNS = ["row_id", "name", "kind", "action", "perturbagen_key"]
TRAJECTORY_COLUMNS = ["row_id", "end_key", "end_text"]
# Tab-separated file. The columns the build reads:
HGNC_COLUMNS = ["symbol", "name", "status", "alias_symbol", "prev_symbol", "alias_name", "prev_name"]
# Which HGNC columns give a gene's other names, in the order their alias rows are written. All but `name`
# hold several values joined by "|".
HGNC_NAME_COLUMNS = ("alias_symbol", "prev_symbol", "name", "alias_name", "prev_name")
DOI_DATE_NOTE = (
    "paper.doi_date is the date in the DOI suffix: the day the DOI was first registered. A preprint keeps "
    "its DOI through later versions, so the version in the atlas can be newer than its doi_date."
)

_DOI_DATE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})\.")
_TEXT_INDEX = "tokenize = 'porter unicode61 remove_diacritics 2'"

SCHEMA = f"""
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE paper(
    pid INTEGER PRIMARY KEY, paper_uuid TEXT NOT NULL UNIQUE, doi TEXT NOT NULL, doi_suffix TEXT NOT NULL,
    doi_date TEXT, title TEXT NOT NULL, source TEXT NOT NULL, n_records INTEGER NOT NULL,
    n_experiments INTEGER NOT NULL);
CREATE INDEX paper_doi_suffix ON paper(doi_suffix);
CREATE TABLE experiment(
    eid INTEGER PRIMARY KEY, state_key TEXT NOT NULL UNIQUE, pid INTEGER NOT NULL REFERENCES paper(pid),
    state_name TEXT NOT NULL, starting_cell_state TEXT NOT NULL, state_text TEXT NOT NULL,
    species TEXT NOT NULL, species_group TEXT NOT NULL, cell_type TEXT NOT NULL, lineage TEXT NOT NULL,
    is_cancer INTEGER, cancer_type TEXT, cell_line TEXT, context_key TEXT NOT NULL, state_cluster INTEGER,
    state_cluster_label TEXT, n_records INTEGER NOT NULL);
CREATE INDEX experiment_pid ON experiment(pid);
CREATE TABLE record(
    rid INTEGER PRIMARY KEY, row_id TEXT NOT NULL UNIQUE, eid INTEGER NOT NULL REFERENCES experiment(eid),
    pid INTEGER NOT NULL REFERENCES paper(pid), pert_text TEXT NOT NULL, context TEXT NOT NULL,
    modality TEXT NOT NULL, modality_group TEXT NOT NULL, species TEXT NOT NULL,
    species_group TEXT NOT NULL, setting TEXT NOT NULL, context_key TEXT NOT NULL, cell_line_key TEXT,
    lineage TEXT NOT NULL, is_cancer INTEGER, experiment_confidence TEXT NOT NULL, source TEXT NOT NULL,
    n_perturbagens INTEGER NOT NULL, perturbagen_keys TEXT NOT NULL, cell_line_keys TEXT NOT NULL);
CREATE INDEX record_eid ON record(eid);
CREATE INDEX record_pid ON record(pid);
CREATE INDEX record_context_key ON record(context_key);
CREATE INDEX record_cell_line_key ON record(cell_line_key);
CREATE TABLE outcome(
    rid INTEGER PRIMARY KEY REFERENCES record(rid), delta TEXT NOT NULL, ending_cell_state TEXT NOT NULL,
    end_text TEXT NOT NULL, end_key TEXT NOT NULL, end_eid INTEGER REFERENCES experiment(eid));
CREATE INDEX outcome_end_eid ON outcome(end_eid) WHERE end_eid IS NOT NULL;
CREATE TABLE perturbagen(
    rid INTEGER NOT NULL REFERENCES record(rid), name TEXT NOT NULL, kind TEXT NOT NULL,
    action TEXT NOT NULL, perturbagen_key TEXT NOT NULL, UNIQUE(rid, perturbagen_key));
CREATE INDEX perturbagen_by_key ON perturbagen(perturbagen_key, rid);
CREATE TABLE alias(
    aid INTEGER PRIMARY KEY, name_lc TEXT NOT NULL, name_sq TEXT NOT NULL, key TEXT NOT NULL,
    key_type TEXT NOT NULL, kind TEXT NOT NULL, action TEXT NOT NULL, name TEXT NOT NULL,
    n_records INTEGER NOT NULL, n_papers INTEGER NOT NULL, name_records INTEGER NOT NULL,
    source TEXT NOT NULL, UNIQUE(key_type, name_lc, key));
CREATE INDEX alias_name_lc ON alias(name_lc);
CREATE INDEX alias_name_sq ON alias(name_sq);
CREATE INDEX alias_key ON alias(key_type, key);
CREATE VIRTUAL TABLE fts_setup USING fts5(
    state, perturbation, context, entities, joined, content = '', {_TEXT_INDEX});
CREATE VIRTUAL TABLE fts_outcome USING fts5(
    delta, ending_cell_state, end_text, joined, content = '', {_TEXT_INDEX});
CREATE VIRTUAL TABLE fts_alias USING fts5(
    name, content = '', tokenize = 'unicode61 remove_diacritics 2');
"""


class AtlasSources(BaseModel):
    """configs/atlas/sources/*.yaml: where the source files are, and the counts to expect."""

    model_config = ConfigDict(extra="forbid")

    name: str
    triplets: Path
    triplets_norm: Path
    perturbagens_norm: Path
    trajectories: Path
    cluster_labels: Path
    # Optional: HGNC's hgnc_complete_set.txt, for the alias names with source "hgnc".
    hgnc: Path | None = None
    # Counts the build must reach, by any of papers / experiments / records; a mismatch fails the build.
    expect: dict[str, int] = {}

    def files(self) -> dict[str, Path]:
        """Name -> path of the five source files and of each optional one that is named."""
        optional = [name for name in OPTIONAL_SOURCE_FILES if getattr(self, name) is not None]
        return {name: getattr(self, name) for name in (*SOURCE_FILES, *optional)}


def load_sources(path: Path | str) -> AtlasSources:
    """Read a sources YAML; a relative file path in it is relative to the YAML's folder."""
    path = Path(path)
    sources = AtlasSources.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    resolved = {name: (path.parent / file).resolve() for name, file in sources.files().items()}
    return sources.model_copy(update=resolved)


def doi_parts(doi: str) -> tuple[str, str | None]:
    """A DOI's suffix (what follows the first "/") and the date the suffix starts with, if it is one."""
    suffix = doi.split("/", 1)[1] if "/" in doi else doi
    match = _DOI_DATE.match(suffix)
    if match is None:
        return suffix, None
    try:
        return suffix, date(*map(int, match.groups())).isoformat()
    except ValueError:
        return suffix, None


def index_id_of(files: dict[str, Path]) -> tuple[str, dict[str, dict[str, Any]]]:
    """The index id of a set of source files (`AtlasSources.files()`), and each file's path, size and
    SHA-256. An optional file changes the id only when it is among `files`."""
    combined = hashlib.sha256()
    described: dict[str, dict[str, Any]] = {}
    for name in (*SOURCE_FILES, *(name for name in OPTIONAL_SOURCE_FILES if name in files)):
        digest, size = hashlib.sha256(), 0
        with files[name].open("rb") as handle:
            while block := handle.read(1 << 20):
                combined.update(block)
                digest.update(block)
                size += len(block)
        described[name] = {"path": str(files[name]), "bytes": size, "sha256": digest.hexdigest()}
    return combined.hexdigest()[:16], described


def _rows(path: Path, columns: Sequence[str], delimiter: str = ",") -> Iterator[dict[str, str]]:
    """The rows of a delimited file as dicts by its header. A row that does not have exactly the header's
    number of cells is refused (a blank line is no row)."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, [])
        missing = [column for column in columns if column not in header]
        if missing:
            raise ValueError(f"{path} has no column {', '.join(missing)}")
        id_at = header.index("row_id") if "row_id" in header else None
        for cells in reader:
            if not cells:
                continue
            if len(cells) != len(header):
                named = id_at is not None and len(cells) > id_at and cells[id_at].strip()
                where = (
                    f"row_id {cells[id_at]} (line {reader.line_num})" if named else f"line {reader.line_num}"
                )
                raise ValueError(f"{path}: {where} has {len(cells)} cells, the header has {len(header)}")
            yield dict(zip(header, cells, strict=True))


def _flag(text: str) -> int | None:
    return {"true": 1, "1": 1, "false": 0, "0": 0}.get(text.strip().lower())


def _number(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _most_frequent(values: list[str]) -> str:
    return Counter(values).most_common(1)[0][0]  # most_common keeps first-seen order on a tie


def _by_row_id(path: Path, columns: Sequence[str]) -> dict[str, dict[str, str]]:
    """The rows of a one-row-per-record table by `row_id`, in file order; a repeated `row_id` is refused."""
    table: dict[str, dict[str, str]] = {}
    for row in _rows(path, columns):
        if row["row_id"] in table:
            raise ValueError(f"{path}: row_id {row['row_id']} appears twice")
        table[row["row_id"]] = row
    return table


def hgnc_names(path: Path) -> dict[str, list[str]]:
    """Approved HGNC symbol (upper case) -> the symbol as HGNC writes it, then the gene's alias symbols,
    previous symbols, name, alias names and previous names (`HGNC_NAME_COLUMNS`), each once. Entries that
    are not approved (withdrawn symbols) are left out."""
    names: dict[str, list[str]] = {}
    for row in _rows(path, HGNC_COLUMNS, delimiter="\t"):
        if row["status"] != "Approved" or not row["symbol"].strip():
            continue
        listed = [row["symbol"]]
        for column in HGNC_NAME_COLUMNS:
            listed += row[column].split("|") if column != "name" else [row[column]]
        cleaned = dict.fromkeys(name.strip() for name in listed)
        names.setdefault(row["symbol"].strip().upper(), []).extend(name for name in cleaned if name)
    return names


def hgnc_symbol_of(key: str) -> tuple[str, str] | None:
    """(prefix for the gene's names, the symbol) of a perturbagen key that names one gene or protein:
    `gene|<action>|SYMBOL`, `biologic|SYMBOL`, and `biologic|ANTI-SYMBOL` (an antibody: prefix "anti-")."""
    parts = key.split("|")
    if parts[0] == "gene" and len(parts) == 3:
        return "", parts[2]
    if parts[0] == "biologic" and len(parts) == 2:
        if parts[1].upper().startswith("ANTI-"):
            return "anti-", parts[1][5:]
        return "", parts[1]
    return None


def _fill(connection: sqlite3.Connection, sources: AtlasSources, index_id: str) -> tuple[dict, dict]:
    """Create and fill every table; returns (row counts, counts of the source quirks met)."""
    files = sources.files()
    labels = json.loads(files["cluster_labels"].read_text(encoding="utf-8"))
    state_label = {int(entry["cluster"]): str(entry["label"]) for entry in labels.get("state", [])}
    norm = _by_row_id(files["triplets_norm"], NORM_COLUMNS)
    ends = {
        row_id: (row["end_key"], row["end_text"])
        for row_id, row in _by_row_id(files["trajectories"], TRAJECTORY_COLUMNS).items()
    }
    notes: Counter[str] = Counter()
    changing_papers: set[str] = set()

    papers: dict[str, list[Any]] = {}  # paper uuid -> its row, pid first
    experiments: dict[str, dict[str, Any]] = {}  # state_key -> first-row fields and per-record values
    records: list[tuple] = []
    outcomes: list[list[Any]] = []
    rid_of: dict[str, int] = {}
    setup_text: list[list[str]] = []  # per record: state, perturbation, context (entities come later)
    for row in _rows(files["triplets"], TRIPLET_COLUMNS):
        row_id = row["row_id"]
        if row_id in rid_of:
            raise ValueError(f"{files['triplets']}: row_id {row_id} appears twice")
        rid = rid_of[row_id] = len(rid_of) + 1
        extra = norm.get(row_id)
        if extra is None:
            notes["records_without_norm_row"] += 1
            extra = dict.fromkeys(NORM_COLUMNS, "")
        if row_id not in ends:
            notes["records_without_trajectory_row"] += 1
        end_key, end_text = ends.get(row_id, ("", ""))

        paper = papers.get(row["paper_id"])
        if paper is None:
            suffix, dated = doi_parts(row["doi"])
            paper = [
                len(papers) + 1,
                row["paper_id"],
                row["doi"],
                suffix,
                dated,
                row["title"],
                row["source"],
                0,
                0,
            ]
            papers[row["paper_id"]] = paper
        elif (paper[2], paper[5], paper[6]) != (row["doi"], row["title"], row["source"]):
            changing_papers.add(row["paper_id"])  # the paper keeps what its first row says
        pid = paper[0]
        paper[7] += 1

        experiment = experiments.get(row["state_key"])
        if experiment is None:
            cluster = _number(row["state_cluster"])
            experiment = experiments[row["state_key"]] = {
                "eid": len(experiments) + 1,
                "pid": pid,
                "first": (
                    row["state_name"],
                    row["starting_cell_state"],
                    row["state_text"],
                ),
                "norm": (
                    extra["cell_type"],
                    extra["lineage"],
                    _flag(extra["is_cancer"]),
                    extra["cancer_type"] or None,
                ),
                "cell_lines": set(),
                "cluster": (cluster, state_label.get(cluster) if cluster is not None else None),
                "species": [],
                "context_key": [],
            }
            paper[8] += 1
            if row["state_key"].count(":") > 1:
                notes["state_keys_with_extra_colons"] += 1
        elif experiment["pid"] != pid:
            raise ValueError(f"state_key {row['state_key']!r} belongs to two papers")
        eid = experiment["eid"]
        experiment["species"].append((row["species"], row["species_group"]))
        experiment["context_key"].append(extra["context_key"])
        if row_id in norm:
            experiment["cell_lines"].add(extra["cell_line"])

        records.append(
            (
                rid,
                row_id,
                eid,
                pid,
                row["pert_text"],
                row["context"],
                row["modality"],
                row["modality_group"],
                row["species"],
                row["species_group"],
                extra["setting"],
                extra["context_key"],
                extra["cell_line_key"] or None,
                extra["lineage"],
                _flag(extra["is_cancer"]),
                row["experiment_confidence"],
                row["source"],
                0,  # n_perturbagens, set once the perturbagen rows are de-duplicated
                extra["perturbagen_keys"],
                extra["cell_line_keys"],
            )
        )
        outcomes.append([rid, row["delta"], row["ending_cell_state"], end_text, end_key, None])
        setup_text.append([row["state_text"], row["pert_text"], row["context"]])
        if row["ending_cell_state"] == row["starting_cell_state"]:
            notes["records_ending_in_their_start_state"] += 1

    for outcome, record in zip(outcomes, records, strict=True):
        target = experiments.get(outcome[4])
        if target is not None and target["eid"] != record[2]:
            outcome[5] = target["eid"]
            notes["records_leading_to_another_experiment"] += 1

    # Perturbagens: first row per (record, key); every name feeds the aliases and the text index.
    perturbagens: list[tuple] = []
    seen: set[tuple[int, str]] = set()
    names_of: dict[int, dict[str, None]] = {}
    key_records: dict[str, set[int]] = {}
    key_papers: dict[str, set[int]] = {}
    key_kinds: dict[str, list[str]] = {}
    key_actions: dict[str, list[str]] = {}
    spellings: dict[tuple[str, str], dict[str, Any]] = {}  # (name_lc, key) -> how the name is written
    for row in _rows(files["perturbagens_norm"], PERTURBAGEN_COLUMNS):
        rid = rid_of.get(row["row_id"])
        if rid is None:
            notes["perturbagen_rows_of_unknown_records"] += 1
            continue
        name, key = row["name"].strip(), row["perturbagen_key"]
        if name:
            names_of.setdefault(rid, {})[name] = None
            spelling = spellings.setdefault(
                (name.lower(), key), {"names": [], "kinds": [], "actions": [], "rids": set()}
            )
            spelling["names"].append(name)
            spelling["kinds"].append(row["kind"])
            spelling["actions"].append(row["action"])
            spelling["rids"].add(rid)
        if (rid, key) in seen:
            notes["repeated_perturbagen_rows_dropped"] += 1
            continue
        seen.add((rid, key))
        perturbagens.append((rid, name, row["kind"], row["action"], key))
        key_records.setdefault(key, set()).add(rid)
        key_papers.setdefault(key, set()).add(records[rid - 1][3])
        key_kinds.setdefault(key, []).append(row["kind"])
        key_actions.setdefault(key, []).append(row["action"])
    per_record = Counter(rid for rid, *_ in perturbagens)
    records = [(*record[:17], per_record.get(record[0], 0), *record[18:]) for record in records]
    notes["records_without_perturbagen"] = sum(1 for record in records if record[17] == 0)
    perturbagens.sort(key=lambda row: row[0])  # by record; the sort is stable, so source order within one

    aliases: list[tuple] = []
    for (name_lc, key), spelling in spellings.items():
        aliases.append(
            (
                name_lc,
                squash(name_lc),
                key,
                "perturbagen",
                _most_frequent(spelling["kinds"]),
                _most_frequent(spelling["actions"]),
                _most_frequent(spelling["names"]),
                len(key_records[key]),
                len(key_papers[key]),
                len(spelling["rids"]),
                "atlas",
            )
        )
    # Cell lines: the names the normalizer gave (`cell_line`) for a record's single key, then each key
    # under its own spelling, so that a line known only from the text scan can still be looked up.
    line_records: Counter[str] = Counter()
    line_papers: dict[str, set[int]] = {}
    line_names: dict[tuple[str, str], list[str]] = {}
    for record in records:
        line_key = record[12]
        if line_key is None:
            continue
        line_records[line_key] += 1
        line_papers.setdefault(line_key, set()).add(record[3])
        name = norm[record[1]]["cell_line"].strip() if record[1] in norm else ""
        if name:
            line_names.setdefault((name.lower(), line_key), []).append(name)
    for line_key in line_records:
        line_names.setdefault((line_key.lower(), line_key), [])
    for (name_lc, line_key), written in line_names.items():
        aliases.append(
            (
                name_lc,
                squash(name_lc),
                line_key,
                "cell_line",
                "cell_line",
                "",
                _most_frequent(written) if written else line_key,
                line_records[line_key],
                len(line_papers[line_key]),
                len(written),
                "atlas",
            )
        )
    # Names from HGNC come after every atlas name, so the atlas names keep their row ids.
    if "hgnc" in files:
        gene_names = hgnc_names(files["hgnc"])
        atlas_names: dict[str, set[str]] = {}
        for name_lc, key in spellings:
            atlas_names.setdefault(key, set()).add(name_lc)
        for key in key_records:
            named = hgnc_symbol_of(key)
            if named is None or named[1].upper() not in gene_names:
                continue
            notes["keys_with_hgnc_names"] += 1
            known = atlas_names.get(key, set())
            for name in gene_names[named[1].upper()]:
                name = named[0] + name
                if name.lower() in known:
                    continue
                known.add(name.lower())
                aliases.append(
                    (
                        name.lower(),
                        squash(name),
                        key,
                        "perturbagen",
                        _most_frequent(key_kinds[key]),
                        _most_frequent(key_actions[key]),
                        name,
                        len(key_records[key]),
                        len(key_papers[key]),
                        0,
                        "hgnc",
                    )
                )
                notes["alias_rows_from_hgnc"] += 1
    notes["records_naming_a_cell_line_without_key"] = sum(
        1
        for row_id, extra in norm.items()
        if row_id in rid_of and extra["cell_line"] and not extra["cell_line_key"]
    )
    notes["records_with_several_cell_line_keys"] = sum(1 for record in records if ";" in record[19])

    experiment_rows = []
    for state_key, experiment in experiments.items():
        species, species_group = Counter(experiment["species"]).most_common(1)[0][0]
        notes["experiments_with_mixed_species"] += len(set(experiment["species"])) > 1
        notes["experiments_with_mixed_context_key"] += len(set(experiment["context_key"])) > 1
        notes["experiments_with_mixed_cell_line"] += len(experiment["cell_lines"]) > 1
        cell_type, lineage, is_cancer, cancer_type = experiment["norm"]
        cell_line = experiment["cell_lines"].pop() if len(experiment["cell_lines"]) == 1 else ""
        experiment_rows.append(
            (
                experiment["eid"],
                state_key,
                experiment["pid"],
                *experiment["first"],
                species,
                species_group,
                cell_type,
                lineage,
                is_cancer,
                cancer_type,
                cell_line or None,
                _most_frequent(experiment["context_key"]),
                *experiment["cluster"],
                len(experiment["species"]),
            )
        )
    notes["papers_without_doi_date"] = sum(1 for paper in papers.values() if paper[4] is None)
    notes["papers_with_changing_doi_title_or_source"] = len(changing_papers)

    counts = {
        "papers": len(papers),
        "experiments": len(experiments),
        "records": len(records),
        "perturbagens": len(perturbagens),
        "aliases": len(aliases),
    }
    meta = {"index_id": index_id, "schema_version": SCHEMA_VERSION, "source_name": sources.name}
    meta.update({f"n_{name}": str(count) for name, count in counts.items()})

    def many(table: str, rows: list, columns: str = "") -> None:
        if rows:
            connection.executemany(
                f"INSERT INTO {table}{columns} VALUES ({','.join('?' * len(rows[0]))})", rows
            )

    connection.executescript(SCHEMA)
    connection.execute("BEGIN")
    many("meta", list(meta.items()))
    many("paper", [tuple(paper) for paper in papers.values()])
    many("experiment", experiment_rows)
    many("record", records)
    many("outcome", [tuple(outcome) for outcome in outcomes])
    many("perturbagen", perturbagens)
    many("alias", [(aid, *alias) for aid, alias in enumerate(aliases, start=1)])
    # The text tables. `joined` is the one-word spelling of every name written in several parts; for the
    # setup also the record's cell-line keys, lower-cased. A text many records share is cut up once.
    spellings_of: dict[str, list[str]] = {}

    def joined(texts: Sequence[str], name: str = "", keys: Sequence[str] = ()) -> str:
        """`texts` are read as text; `name` as one name, whose blanks join too."""
        found: dict[str, None] = {}
        for text in texts:
            if text not in spellings_of:
                spellings_of[text] = joined_spellings(text)
            found.update(dict.fromkeys(spellings_of[text]))
        found.update(dict.fromkeys(joined_spellings(name, name=True)))
        found.update(dict.fromkeys(key.lower() for key in keys if key))
        return " ".join(found)

    setup_rows = []
    for record, texts in zip(records, setup_text, strict=True):
        cell_type, cell_line = experiment_rows[record[2] - 1][8], norm.get(record[1], {}).get("cell_line")
        names = (*names_of.get(record[0], ()), cell_type, cell_line)
        entities = " ; ".join(part for part in (*names, record[13]) if part)
        spellings = joined((*texts, *names[:-1]), cell_line or "", record[19].split(";"))
        setup_rows.append((record[0], *texts, entities, spellings))
    many("fts_setup", setup_rows, "(rowid, state, perturbation, context, entities, joined)")
    many(
        "fts_outcome",
        [(outcome[0], *outcome[1:4], joined(outcome[1:4])) for outcome in outcomes],
        "(rowid, delta, ending_cell_state, end_text, joined)",
    )
    many("fts_alias", [(aid, alias[6]) for aid, alias in enumerate(aliases, start=1)], "(rowid, name)")
    connection.execute("COMMIT")
    for table in ("fts_setup", "fts_outcome", "fts_alias"):
        connection.execute(f"INSERT INTO {table}({table}) VALUES ('optimize')")
    connection.execute("ANALYZE")
    return counts, {name: int(count) for name, count in sorted(notes.items())}


def build_index(sources: AtlasSources, out: Path | str) -> dict[str, Any]:
    """Build the index of `sources` into the folder `out` and return its manifest."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not empty; build into a new folder")
    started = time.monotonic()
    files = sources.files()
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"source file {name} not found: {path}")
    index_id, described = index_id_of(files)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", suffix=".building", dir=out.parent))
    try:
        connection = sqlite3.connect(staging / SQLITE_NAME, isolation_level=None)
        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            counts, notes = _fill(connection, sources, index_id)
            problems = connection.execute("PRAGMA integrity_check").fetchall()
        finally:
            connection.close()
        if problems != [("ok",)]:
            raise RuntimeError(f"the built index fails SQLite's integrity check: {problems[:3]}")
        wrong = {
            name: (counts.get(name), want)
            for name, want in sources.expect.items()
            if counts.get(name) != want
        }
        if wrong:
            listed = ", ".join(f"{name}: built {got}, expected {want}" for name, (got, want) in wrong.items())
            raise ValueError(f"the index does not have the expected counts ({listed})")
        sqlite_file = staging / SQLITE_NAME
        manifest = {
            "index_id": index_id,
            "schema_version": SCHEMA_VERSION,
            "source_name": sources.name,
            "counts": counts,
            "source_notes": {**notes, "doi_date": DOI_DATE_NOTE},
            "sources": described,
            "atlas_sqlite": {
                "bytes": sqlite_file.stat().st_size,
                "sha256": hashlib.sha256(sqlite_file.read_bytes()).hexdigest(),
            },
            "sqlite_version": sqlite3.sqlite_version,
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "build_seconds": round(time.monotonic() - started, 2),
        }
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.chmod(0o755)
        staging.rename(out)  # replaces `out` only if it is an empty folder
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sources", type=Path, required=True, help="configs/atlas/sources/<name>.yaml")
    parser.add_argument(
        "--out", type=Path, required=True, help="a new folder for atlas.sqlite + manifest.json"
    )
    args = parser.parse_args(argv)
    try:
        manifest = build_index(load_sources(args.sources), args.out)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
