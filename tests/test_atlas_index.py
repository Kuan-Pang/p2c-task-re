"""The atlas index build and its read-only store, on the synthetic mini atlas and its quirks variant (no
model, no /lfs).

Run with `uv run pytest tests/test_atlas_index.py -q`.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import re
import shutil
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from datetime import date
from pathlib import Path

import pytest
from atlas_fixtures import (  # noqa: F401  (the two pytest fixtures)
    CHAINS,
    EID_EXTRA_COLONS,
    EID_MIXED_CONTEXT,
    EID_TEXT_SCAN_LINE,
    HGNC_LONG_NAMES,
    HGNC_NAMES,
    MINI_ALIASES,
    MINI_COUNTS,
    MINI_DIR,
    MINI_SOURCES,
    ONE_WORD_OUTCOME,
    ONE_WORD_SETUP,
    OUTCOME_ONLY_WORDS,
    PAPER_SUFFIX,
    PID_UNDATED,
    PIDS_2026,
    QUIRKS_CHAINS,
    QUIRKS_COUNTS,
    QUIRKS_EID_CHAIN_BACK,
    QUIRKS_EID_MINORITY_FIRST,
    QUIRKS_EID_TIE,
    QUIRKS_KEY_ONLY_SPELLING,
    QUIRKS_LINE_NAME,
    QUIRKS_LINE_WITHOUT_KEY,
    QUIRKS_RID_END_TEXT_ONLY_WORD,
    QUIRKS_RID_KEY_ONLY_SPELLING,
    QUIRKS_RID_NAME_ONLY_WORD,
    QUIRKS_RID_NO_NORM,
    QUIRKS_RID_NO_TRAJECTORY,
    QUIRKS_RID_SPECIES_MINORITY_FIRST,
    RID_MIXED_LINES,
    RID_NO_PERTURBAGEN,
    RID_REPEATED_PERTURBAGEN,
    RID_SAME_END,
    RIDS_DISEASE_BACKGROUND,
    SHARED_K2_MACROPHAGE,
    SHARED_ZX17_ALPHA1,
    atlas_mini_index_fixture,
    atlas_mini_store_fixture,
    build_mini_index,
    fixture_generator,
    mini_index,
    mini_sources,
    mini_store,
    paper_uuid,
    quirks_index,
    quirks_sources,
    quirks_store,
    row_id,
    write_quirks_sources,
)

from p2c_task_re.atlas import MANIFEST_NAME, SCHEMA_VERSION, SQLITE_NAME
from p2c_task_re.atlas.build import (
    DOI_DATE_NOTE,
    HGNC_COLUMNS,
    HGNC_NAME_COLUMNS,
    OPTIONAL_SOURCE_FILES,
    SOURCE_FILES,
    build_index,
    doi_parts,
    hgnc_names,
    hgnc_symbol_of,
    index_id_of,
    load_sources,
    main,
)
from p2c_task_re.atlas.store import (
    MAX_QUERY_TOKENS,
    STOPWORDS,
    Alias,
    AtlasStore,
    Experiment,
    Filters,
    Outcome,
    Paper,
    Perturbagen,
    Record,
    Ref,
    fts_query,
    greek_folds,
    joined_spellings,
    query_tokens,
    read_manifest,
    squash,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTCOME_COLUMNS = {"delta", "ending_cell_state", "end_text", "end_key", "end_eid"}
ALL_RIDS = range(1, MINI_COUNTS["records"] + 1)

# The real column layout (build contract, section 2).
SOURCE_COLUMNS = {
    "triplets.csv": (
        "row_id,paper_id,doi,title,state_key,starting_cell_state,state_name,ending_cell_state,state_text,"
        "pert_text,modality,modality_group,species,species_group,context,delta,experiment_confidence,"
        "source,pert_umap1,pert_umap2,pert_cluster,joint_umap1,joint_umap2,joint_cluster,state_cluster"
    ),
    "triplets_norm.csv": (
        "row_id,paper_id,source,state_key,species,starting_cell_state,triplet_cell_line,setting,"
        "n_perturbagens,perturbagen_keys,cell_type,lineage,is_cancer,cancer_type,cell_line,"
        "cell_line_source,cell_line_keys,cell_line_key,context_key,parse_types"
    ),
    "perturbagens_norm.csv": "row_id,name,kind,model_kind,action,perturbagen_key",
    "trajectories.csv": (
        "row_id,paper_id,source,state_cluster,pert_cluster,final_cluster,change,final_method,"
        "final_vote_share,end_key,end_text"
    ),
}
# Table -> the columns the contract names (section 3).
CONTRACT_COLUMNS = {
    "meta": "key value",
    "paper": "pid paper_uuid doi doi_suffix doi_date title source n_records n_experiments",
    "experiment": (
        "eid state_key pid state_name starting_cell_state state_text species species_group cell_type "
        "lineage is_cancer cancer_type cell_line context_key state_cluster state_cluster_label n_records"
    ),
    "record": (
        "rid row_id eid pid pert_text context modality modality_group species species_group setting "
        "context_key cell_line_key lineage is_cancer experiment_confidence source n_perturbagens"
    ),
    "outcome": "rid delta ending_cell_state end_text end_key end_eid",
    "perturbagen": "rid name kind action perturbagen_key",
    "alias": "name_lc key key_type kind action name n_records n_papers source",
    "fts_setup": "state perturbation context entities joined",
    "fts_outcome": "delta ending_cell_state end_text joined",
}
HOSTILE_QUERIES = [
    '"unbalanced',
    "NEAR(zx 17, 2)",
    "state : zx* OR delta:quorvex",
    "-zx17 AND NOT (alpha",
    "^ * + {a b} ~",
    "'; DROP TABLE record; --",
    "fts_setup MATCH rank",
    "\x00\x1f​",
    'IL-2" OR "x',
    'a-b-c-d-e f"-"g α-β-γ 12abc-abc12',
    "TNF-alpha) OR (zx",
    "-".join(["zx"] * 300),
]


TEXT_TOKENIZER = "porter unicode61 remove_diacritics 2"
ATLASES = pytest.mark.parametrize("atlas", ["mini", "quirks"])


def raw(index: Path) -> sqlite3.Connection:
    return sqlite3.connect(index / SQLITE_NAME)


def copy_sources(tmp_path: Path) -> Path:
    """A private copy of the fixture folder, for tests that damage a source file."""
    folder = tmp_path / "sources"
    shutil.copytree(MINI_DIR, folder, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    return folder


def an_atlas(name: str) -> tuple[Path, Path, AtlasStore]:
    """(the sources.yaml, the index folder, the shared store) of the mini or the quirks atlas."""
    if name == "mini":
        return MINI_SOURCES, mini_index(), mini_store()
    return quirks_sources(), quirks_index(), quirks_store()


def read_table(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def first_most_frequent(values: list) -> object:
    counts = Counter(values)
    return next(value for value in values if counts[value] == max(counts.values()))


def one_word_spellings(text: str, whole_name: bool = False) -> set[str]:
    """What `joined_spellings` must give, worked out another way: in every run of words that stand
    together with no blank between them (in the whole text, for a name), each 2, 3 or 4 neighbouring
    words glued into one, unless the result has no letter."""
    runs = [text] if whole_name else re.findall(r"[^\W_]+(?:(?:[^\w\s]|_)+[^\W_]+)+", text)
    glued: set[str] = set()
    for run in runs:
        words = re.findall(r"[^\W_]+", run.lower())
        for size in (2, 3, 4):
            glued.update("".join(words[at : at + size]) for at in range(len(words) - size + 1))
    return {one for one in glued if any(ch.isalpha() for ch in one)}


def expected_index(sources: Path) -> dict[str, list[tuple]]:
    """What every table of the index must hold, worked out from the source files beside `sources` with
    none of the build's code: table -> rows in id order (alias rows without their id, the two text
    tables as lists of text columns by record)."""
    folder = sources.parent
    triplets = read_table(folder / "triplets.csv")
    norm = {row["row_id"]: row for row in read_table(folder / "triplets_norm.csv")}
    ends = {row["row_id"]: row for row in read_table(folder / "trajectories.csv")}
    agents = read_table(folder / "perturbagens_norm.csv")
    labels = json.loads((folder / "cluster_labels.json").read_text(encoding="utf-8"))
    label_of = {entry["cluster"]: entry["label"] for entry in labels["state"]}
    blank: dict[str, str] = defaultdict(str)
    flag = {"True": 1, "False": 0}
    rid_of = {row["row_id"]: rid for rid, row in enumerate(triplets, start=1)}
    pid_of = {uuid: pid for pid, uuid in enumerate(dict.fromkeys(row["paper_id"] for row in triplets), 1)}
    eid_of = {key: eid for eid, key in enumerate(dict.fromkeys(row["state_key"] for row in triplets), 1)}

    papers = []
    for uuid, pid in pid_of.items():
        rows = [row for row in triplets if row["paper_id"] == uuid]
        suffix = rows[0]["doi"].split("/", 1)[1]
        dated = re.match(r"(\d{4})\.(\d{2})\.(\d{2})\.", suffix)
        try:
            day = date(*map(int, dated.groups())).isoformat() if dated else None
        except ValueError:
            day = None
        states = {row["state_key"] for row in rows}
        papers.append(
            (
                pid,
                uuid,
                rows[0]["doi"],
                suffix,
                day,
                rows[0]["title"],
                rows[0]["source"],
                len(rows),
                len(states),
            )
        )

    experiments = []
    for key, eid in eid_of.items():
        rows = [row for row in triplets if row["state_key"] == key]
        first, extra = rows[0], norm.get(rows[0]["row_id"], blank)
        species = first_most_frequent([(row["species"], row["species_group"]) for row in rows])
        context_key = first_most_frequent([norm.get(row["row_id"], blank)["context_key"] for row in rows])
        cluster = int(first["state_cluster"])
        lines = {norm[row["row_id"]]["cell_line"] for row in rows if row["row_id"] in norm}
        experiments.append(
            (
                eid, key, pid_of[first["paper_id"]], first["state_name"], first["starting_cell_state"],
                first["state_text"], *species, extra["cell_type"], extra["lineage"],
                flag.get(extra["is_cancer"]), extra["cancer_type"] or None,
                (lines.pop() or None) if len(lines) == 1 else None,
                context_key, cluster, label_of[cluster], len(rows),
            )
        )  # fmt: skip

    # The first row of a (record, key) pair is the record's perturbagen; every row's name is a name.
    kept: dict[tuple[int, str], dict[str, str]] = {}
    names_of: dict[int, list[str]] = defaultdict(list)
    for row in agents:
        rid = rid_of[row["row_id"]]
        kept.setdefault((rid, row["perturbagen_key"]), row)
        if row["name"] not in names_of[rid]:
            names_of[rid].append(row["name"])
    perturbagens = sorted(
        ((rid, row["name"], row["kind"], row["action"], key) for (rid, key), row in kept.items()),
        key=lambda found: found[0],
    )
    key_rids: dict[str, set[int]] = defaultdict(set)
    for rid, key in kept:
        key_rids[key].add(rid)
    pid_of_rid = {rid_of[row["row_id"]]: pid_of[row["paper_id"]] for row in triplets}

    records, outcomes, setup_text, outcome_text = [], [], [], []
    for row in triplets:
        rid, extra = rid_of[row["row_id"]], norm.get(row["row_id"], blank)
        eid = eid_of[row["state_key"]]
        records.append(
            (
                rid, row["row_id"], eid, pid_of[row["paper_id"]], row["pert_text"], row["context"],
                row["modality"], row["modality_group"], row["species"], row["species_group"],
                extra["setting"], extra["context_key"], extra["cell_line_key"] or None, extra["lineage"],
                flag.get(extra["is_cancer"]), row["experiment_confidence"], row["source"],
                sum(1 for found, _ in kept if found == rid), extra["perturbagen_keys"],
                extra["cell_line_keys"],
            )
        )  # fmt: skip
        end = ends.get(row["row_id"], blank)
        target = eid_of.get(end["end_key"])
        outcomes.append(
            (
                rid, row["delta"], row["ending_cell_state"], end["end_text"], end["end_key"],
                target if target != eid else None,
            )
        )  # fmt: skip
        experiment = experiments[eid - 1]
        entities = [*names_of[rid], experiment[8], extra["cell_line"], extra["lineage"]]
        # The hidden column: one-word spellings of the texts, of the names, of the cell-line name with
        # its blanks, and the record's cell-line keys.
        setup_texts = (row["state_text"], row["pert_text"], row["context"])
        glued = set().union(*map(one_word_spellings, (*setup_texts, *names_of[rid], experiment[8])))
        glued |= one_word_spellings(extra["cell_line"], whole_name=True)
        glued |= {key.lower() for key in extra["cell_line_keys"].split(";") if key}
        setup_text.append((*setup_texts, " ; ".join(entities), " ".join(sorted(glued))))
        outcome_texts = (row["delta"], row["ending_cell_state"], end["end_text"])
        glued = set().union(*map(one_word_spellings, outcome_texts))
        outcome_text.append((*outcome_texts, " ".join(sorted(glued))))

    def key_counts(rids: set[int]) -> tuple[int, int]:
        return len(rids), len({pid_of_rid[rid] for rid in rids})

    aliases = []
    written: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in agents:
        written[row["name"].lower(), row["perturbagen_key"]].append(row)
    for (name_lc, key), rows in written.items():
        aliases.append(
            (
                name_lc, key, "perturbagen", first_most_frequent([row["kind"] for row in rows]),
                first_most_frequent([row["action"] for row in rows]),
                first_most_frequent([row["name"] for row in rows]), *key_counts(key_rids[key]),
                len({row["row_id"] for row in rows}), "atlas",
            )
        )  # fmt: skip
    line_rids: dict[str, set[int]] = defaultdict(set)
    line_names: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in triplets:
        extra = norm.get(row["row_id"], blank)
        if extra["cell_line_key"]:
            line_rids[extra["cell_line_key"]].add(rid_of[row["row_id"]])
            if extra["cell_line"]:
                line_names[extra["cell_line"].lower(), extra["cell_line_key"]].append(extra["cell_line"])
    for key in line_rids:
        line_names.setdefault((key.lower(), key), [])
    for (name_lc, key), spelled in line_names.items():
        name = first_most_frequent(spelled) if spelled else key
        aliases.append(
            (
                name_lc,
                key,
                "cell_line",
                "cell_line",
                "",
                name,
                *key_counts(line_rids[key]),
                len(spelled),
                "atlas",
            )
        )
    genes = {
        row["symbol"]: row for row in read_table(folder / "hgnc.txt", "\t") if row["status"] == "Approved"
    }
    for key, rids in key_rids.items():
        kind, *_, symbol = key.split("|")
        antibody = kind == "biologic" and symbol.startswith("ANTI-")
        gene = genes.get(symbol.removeprefix("ANTI-") if antibody else symbol)
        if kind not in ("gene", "biologic") or gene is None:
            continue
        others = [
            gene["symbol"],
            *gene["alias_symbol"].split("|"),
            *gene["prev_symbol"].split("|"),
            gene["name"],
            *gene["alias_name"].split("|"),
            *gene["prev_name"].split("|"),
        ]
        mine = {name_lc for name_lc, other in written if other == key}
        for name in dict.fromkeys(("anti-" if antibody else "") + other for other in others if other):
            if name.lower() not in mine:
                mine.add(name.lower())
                rows = [row for (_, other), row in kept.items() if other == key]
                aliases.append(
                    (
                        name.lower(), key, "perturbagen", rows[0]["kind"],
                        first_most_frequent([row["action"] for row in rows]), name, *key_counts(rids), 0,
                        "hgnc",
                    )
                )  # fmt: skip
    return {
        "paper": papers,
        "experiment": experiments,
        "record": records,
        "outcome": outcomes,
        "perturbagen": perturbagens,
        "alias": aliases,
        "fts_setup": setup_text,
        "fts_outcome": outcome_text,
    }


def indexed_words(connection: sqlite3.Connection, table: str, schema: str = "main") -> set[tuple]:
    """Every word a full-text table indexed: (stem, rowid, column, position in the column)."""
    connection.execute(
        f"CREATE VIRTUAL TABLE temp.words_{schema}_{table} USING fts5vocab('{schema}', '{table}', 'instance')"
    )
    return set(connection.execute(f"SELECT term, doc, col, offset FROM temp.words_{schema}_{table}"))


# --- the fixture itself ---------------------------------------------------------------------------


def test_fixture_has_the_real_column_layout():
    for name, columns in SOURCE_COLUMNS.items():
        with (MINI_DIR / name).open(newline="", encoding="utf-8") as handle:
            assert next(csv.reader(handle)) == columns.split(","), name
    labels = json.loads((MINI_DIR / "cluster_labels.json").read_text(encoding="utf-8"))
    assert set(labels) == {"state", "pert", "joint"}
    assert set(labels["state"][0]) == {"cluster", "label", "description", "paper_dominated", "confidence"}


def test_fixture_files_are_what_the_generator_writes():
    rendered = fixture_generator().render()
    assert set(rendered) == {
        path.name for path in MINI_DIR.iterdir() if path.suffix in (".csv", ".json", ".txt")
    }
    for name, text in rendered.items():
        assert (MINI_DIR / name).read_text(encoding="utf-8") == text, name
    with (MINI_DIR / "hgnc.txt").open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
    assert header[:3] == ["hgnc_id", "symbol", "name"]
    assert set(HGNC_COLUMNS) <= set(header)
    assert {"status", "alias_symbol", "prev_symbol", "alias_name", "prev_name"} <= set(HGNC_COLUMNS)


def test_quirks_atlas_is_the_mini_atlas_plus_two_papers_in_another_row_order():
    generator = fixture_generator()
    mini, quirks = generator.rows(), generator.rows(quirks=True)
    assert quirks["triplets"][:60] == mini["triplets"]
    assert len(quirks["triplets"]) == QUIRKS_COUNTS["records"]
    order = [row["row_id"] for row in quirks["triplets"]]
    for name in ("triplets_norm", "trajectories"):
        side = [row["row_id"] for row in quirks[name]]
        assert side != [found for found in order if found in side], name
        assert sorted(side) == sorted(set(side)) and len(side) == len(order) - 1, name
    agents = list(dict.fromkeys(row["row_id"] for row in quirks["perturbagens_norm"]))
    assert agents != [found for found in order if found in agents]
    # The rows of one starting state are not all next to each other.
    states = [row["state_key"] for row in quirks["triplets"]]
    assert len([1 for before, after in zip(states, states[1:], strict=False) if before != after]) >= len(
        set(states)
    )
    manifest = read_manifest(quirks_index())
    assert {name: manifest["counts"][name] for name in QUIRKS_COUNTS} == QUIRKS_COUNTS
    notes = manifest["source_notes"]
    assert (notes["records_without_norm_row"], notes["records_without_trajectory_row"]) == (1, 1)
    assert (notes["experiments_with_mixed_species"], notes["experiments_with_mixed_context_key"]) == (2, 4)
    assert notes["experiments_with_mixed_cell_line"] == 2  # one of each atlas
    assert notes["records_naming_a_cell_line_without_key"] == 3
    assert notes["papers_without_doi_date"] == 2  # the old-style DOI and the one that is not a date
    # The mini records keep their ids, so the mini landmarks hold in the quirks index too.
    mini_records = mini_store().records(ALL_RIDS)
    assert quirks_store().records(ALL_RIDS) == mini_records
    assert quirks_store().outcomes(ALL_RIDS) == mini_store().outcomes(ALL_RIDS)


def test_real_sources_config_names_the_six_files_and_the_expected_counts():
    sources = load_sources(REPO_ROOT / "configs" / "atlas" / "sources" / "p2c_v2.yaml")
    assert sources.name == "p2c_v2"
    assert all(path.is_absolute() for path in sources.files().values())
    assert list(sources.files()) == [*SOURCE_FILES, *OPTIONAL_SOURCE_FILES] == [*SOURCE_FILES, "hgnc"]
    assert sources.hgnc.name == "hgnc_complete_set.txt"
    assert sources.expect == {"records": 44523, "experiments": 14994, "papers": 3445}


# --- the build ------------------------------------------------------------------------------------


def test_build_writes_the_index_and_a_manifest(atlas_mini_index):
    assert sorted(path.name for path in atlas_mini_index.iterdir()) == [SQLITE_NAME, MANIFEST_NAME]
    manifest = read_manifest(atlas_mini_index)
    assert {name: manifest["counts"][name] for name in MINI_COUNTS} == MINI_COUNTS
    assert manifest["schema_version"] == SCHEMA_VERSION == "3"
    assert manifest["source_name"] == "atlas_mini"
    assert list(manifest["sources"]) == [*SOURCE_FILES, "hgnc"]
    assert manifest["counts"]["aliases"] == sum(MINI_ALIASES.values())
    assert manifest["source_notes"]["alias_rows_from_hgnc"] == MINI_ALIASES["hgnc"]
    assert manifest["source_notes"]["keys_with_hgnc_names"] == len(HGNC_NAMES)
    # The one note that is a sentence: what doi_date is the date of.
    assert manifest["source_notes"]["doi_date"] == DOI_DATE_NOTE
    assert "first registered" in DOI_DATE_NOTE and "later versions" in DOI_DATE_NOTE
    counts = {name: note for name, note in manifest["source_notes"].items() if name != "doi_date"}
    assert all(type(note) is int for note in counts.values())
    assert manifest["source_notes"]["repeated_perturbagen_rows_dropped"] == 1
    assert manifest["source_notes"]["records_without_perturbagen"] == 2
    assert manifest["source_notes"]["state_keys_with_extra_colons"] == 1
    assert manifest["source_notes"]["records_leading_to_another_experiment"] == len(CHAINS)
    sqlite_file = atlas_mini_index / SQLITE_NAME
    assert manifest["atlas_sqlite"]["bytes"] == sqlite_file.stat().st_size
    assert manifest["atlas_sqlite"]["sha256"] == hashlib.sha256(sqlite_file.read_bytes()).hexdigest()


def test_tables_have_the_contract_columns_and_record_has_no_outcome(atlas_mini_index):
    connection = raw(atlas_mini_index)
    for table, columns in CONTRACT_COLUMNS.items():
        present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        assert set(columns.split()) <= present, table
    for table in ("record", "experiment", "paper", "perturbagen", "alias", "fts_setup"):
        present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        assert not present & OUTCOME_COLUMNS, table
    assert not {field.name for field in fields(Record)} & OUTCOME_COLUMNS
    # The one-word spellings are a column of the two text tables only: no row type carries them.
    for table in ("record", "experiment", "paper", "perturbagen", "alias", "outcome"):
        assert "joined" not in {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    for row_type in (Record, Experiment, Outcome, Paper, Perturbagen, Alias):
        assert "joined" not in {field.name for field in fields(row_type)}


def test_meta_holds_index_id_schema_version_and_counts(atlas_mini_index, atlas_mini_store):
    meta = atlas_mini_store.meta()
    assert meta["schema_version"] == "3"
    assert meta["index_id"] == atlas_mini_store.index_id == read_manifest(atlas_mini_index)["index_id"]
    assert {name: atlas_mini_store.counts()[name] for name in MINI_COUNTS} == MINI_COUNTS
    connection = raw(atlas_mini_index)
    for table, key in (("paper", "papers"), ("experiment", "experiments"), ("record", "records"),
                       ("outcome", "records"), ("perturbagen", "perturbagens"), ("alias", "aliases"),
                       ("fts_setup", "records"), ("fts_outcome", "records")):  # fmt: skip
        assert connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == int(meta[f"n_{key}"])


def test_index_id_is_the_hash_of_the_source_bytes(atlas_mini_index):
    sources = mini_sources()
    five = b"".join(sources.files()[name].read_bytes() for name in SOURCE_FILES)
    digest = hashlib.sha256(five + sources.hgnc.read_bytes())
    assert read_manifest(atlas_mini_index)["index_id"] == digest.hexdigest()[:16]
    # Without the optional file the id is the hash of the five, as it was before the file could be named.
    without = sources.model_copy(update={"hgnc": None})
    assert list(without.files()) == list(SOURCE_FILES)
    index_id, described = index_id_of(without.files())
    assert index_id == hashlib.sha256(five).hexdigest()[:16] != read_manifest(atlas_mini_index)["index_id"]
    assert list(described) == list(SOURCE_FILES)


def test_ids_follow_first_appearance_in_the_triplets_file(atlas_mini_store):
    with (MINI_DIR / "triplets.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records = atlas_mini_store.records(ALL_RIDS)
    assert [record.row_id for record in records] == [row["row_id"] for row in rows]
    assert [record.rid for record in records] == list(ALL_RIDS)
    paper_order = list(dict.fromkeys(row["paper_id"] for row in rows))
    state_order = list(dict.fromkeys(row["state_key"] for row in rows))
    assert [paper.paper_uuid for paper in atlas_mini_store.papers()] == paper_order
    experiments = atlas_mini_store.experiments(range(1, 21))
    assert [experiment.state_key for experiment in experiments] == state_order
    for record, row in zip(records, rows, strict=True):
        assert record.pid == paper_order.index(row["paper_id"]) + 1
        assert record.eid == state_order.index(row["state_key"]) + 1
        assert (record.pert_text, record.context) == (row["pert_text"], row["context"])


@ATLASES
def test_every_stored_row_is_what_the_source_files_say(atlas):
    """Every column of every row, against values worked out from the source files by other code."""
    sources, index, store = an_atlas(atlas)
    expected = expected_index(sources)
    connection = raw(index)
    for table in ("paper", "experiment", "record", "outcome"):
        stored = connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
        assert len(stored) == len(expected[table]) > 0, table
        for found, wanted in zip(stored, expected[table], strict=True):
            assert found == wanted, table
    stored = connection.execute(
        "SELECT rid, name, kind, action, perturbagen_key FROM perturbagen ORDER BY rid, rowid"
    ).fetchall()
    assert stored == expected["perturbagen"]

    columns = "name_lc, key, key_type, kind, action, name, n_records, n_papers, name_records, source"
    stored = connection.execute(f"SELECT {columns} FROM alias ORDER BY aid").fetchall()
    assert len(stored) == len(set(stored))
    assert sorted(stored) == sorted(expected["alias"])
    sources_in_order = [row[-1] for row in stored]
    assert sources_in_order == sorted(sources_in_order), "every atlas name before the first hgnc name"
    for name_lc, name_sq, name in connection.execute("SELECT name_lc, name_sq, name FROM alias"):
        assert name_lc == name.lower()
        assert name_sq == "".join(ch for ch in name_lc if ch.isalnum())

    # The two text tables keep no text, only the words: compare them with a table filled from the
    # expected text. A perturbation, state or context word is in its place; an entity word and a
    # one-word spelling of the hidden column are there.
    reference = sqlite3.connect(":memory:")
    for table, names in (("fts_setup", "state, perturbation, context, entities, joined"),
                         ("fts_outcome", "delta, ending_cell_state, end_text, joined")):  # fmt: skip
        reference.execute(f"CREATE VIRTUAL TABLE {table} USING fts5({names}, tokenize = '{TEXT_TOKENIZER}')")
        marks = ", ".join("?" * (len(expected[table][0]) + 1))
        reference.executemany(
            f"INSERT INTO {table}(rowid, {names}) VALUES ({marks})",
            [(rid, *texts) for rid, texts in enumerate(expected[table], start=1)],
        )

        def placed(words: set[tuple]) -> set[tuple]:
            return {word if word[2] not in ("entities", "joined") else word[:3] for word in words}

        found, wanted = indexed_words(connection, table), indexed_words(reference, table)
        assert placed(found) == placed(wanted), table
        assert {word[2] for word in found} == set(names.split(", ")), table
    names_indexed = {(term, doc) for term, doc, _, _ in indexed_words(connection, "fts_alias")}
    aids = dict(connection.execute("SELECT aid, name FROM alias"))
    assert {doc for _, doc in names_indexed} == set(aids)
    for term, aid in names_indexed:
        assert term in aids[aid].lower()


@ATLASES
def test_typed_rows_of_the_store_are_the_stored_rows(atlas):
    """The store's row types carry the table columns under their own names (no column swapped on the
    way out)."""
    sources, _, store = an_atlas(atlas)
    expected = expected_index(sources)
    names = {"paper": store.papers(), "experiment": store.experiments(range(1, 100))}
    names["record"] = store.records(range(1, 100))
    names["outcome"] = list(store.outcomes(range(1, 100)).values())
    for table, rows in names.items():
        assert len(rows) == len(expected[table])
        rows = sorted(rows, key=lambda row: getattr(row, fields(row)[0].name))
        for row, wanted in zip(rows, expected[table], strict=True):
            got = {field.name: getattr(row, field.name) for field in fields(row)}
            if got.get("is_cancer") is not None:
                got["is_cancer"] = int(got["is_cancer"])
            for joined in ("perturbagen_keys", "cell_line_keys"):
                if joined in got:
                    got[joined] = ";".join(got[joined])
            assert tuple(got.values()) == wanted, table
    perturbagens = store.perturbagens(range(1, 100))
    flat = [
        (agent.rid, agent.name, agent.kind, agent.action, agent.perturbagen_key)
        for rid in sorted(perturbagens)
        for agent in perturbagens[rid]
    ]
    assert flat == expected["perturbagen"]


def test_two_builds_of_the_same_sources_are_byte_identical(atlas_mini_index, tmp_path):
    again = build_mini_index(tmp_path / "again")
    assert (again / SQLITE_NAME).read_bytes() == (atlas_mini_index / SQLITE_NAME).read_bytes()
    first, second = read_manifest(atlas_mini_index), read_manifest(again)
    assert first["index_id"] == second["index_id"]
    assert first["atlas_sqlite"] == second["atlas_sqlite"]
    # No time and no path inside the SQLite file: the meta table is the only free-form place.
    assert set(AtlasStore(again).meta()) == {
        "index_id", "schema_version", "source_name", "n_papers", "n_experiments", "n_records",
        "n_perturbagens", "n_aliases",
    }  # fmt: skip


@pytest.mark.parametrize("changed", ["cluster_labels.json", "hgnc.txt"])
def test_a_changed_source_byte_changes_the_index_id(atlas_mini_index, tmp_path, changed):
    folder = copy_sources(tmp_path)
    with (folder / changed).open("a", encoding="utf-8") as handle:
        handle.write(" " if changed.endswith(".json") else "\n")
    manifest = build_index(load_sources(folder / "sources.yaml"), tmp_path / "changed")
    assert manifest["index_id"] != read_manifest(atlas_mini_index)["index_id"]
    assert manifest["counts"] == read_manifest(atlas_mini_index)["counts"]


def test_build_refuses_a_non_empty_folder_and_accepts_an_empty_one(atlas_mini_index, tmp_path):
    with pytest.raises(FileExistsError, match="not empty"):
        build_index(mini_sources(), atlas_mini_index)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "note.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_index(mini_sources(), occupied)
    assert [path.name for path in occupied.iterdir()] == ["note.txt"]
    a_file = tmp_path / "a_file"
    a_file.write_text("", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_index(mini_sources(), a_file)
    empty = tmp_path / "empty"
    empty.mkdir()
    build_index(mini_sources(), empty)
    assert (empty / SQLITE_NAME).is_file()


def test_a_failed_build_leaves_nothing_behind(tmp_path):
    out = tmp_path / "work" / "index"
    wrong = mini_sources().model_copy(update={"expect": {"records": 61, "papers": 8}})
    with pytest.raises(ValueError, match="records: built 60, expected 61"):
        build_index(wrong, out)
    assert not out.exists()
    assert list((tmp_path / "work").iterdir()) == []

    folder = copy_sources(tmp_path)
    text = (folder / "trajectories.csv").read_text(encoding="utf-8")
    (folder / "trajectories.csv").write_text(text.replace("end_text", "end_words", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="no column end_text"):
        build_index(load_sources(folder / "sources.yaml").model_copy(update={"expect": {}}), out)
    assert list((tmp_path / "work").iterdir()) == []

    (folder / "trajectories.csv").unlink()
    with pytest.raises(FileNotFoundError, match="trajectories"):
        build_index(load_sources(folder / "sources.yaml"), out)


@pytest.mark.parametrize(
    ("name", "changed"),
    [
        ("triplets_norm.csv", {"setting": "in_vivo", "context_key": "ANOTHER"}),
        ("trajectories.csv", {"end_text": "another end state"}),
    ],
)
def test_a_repeated_row_id_in_a_side_table_is_refused(tmp_path, name, changed):
    """A second row for a record must not quietly replace the first: the counts could not show it."""
    folder = copy_sources(tmp_path)
    rows = read_table(folder / name)
    with (folder / name).open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n").writerow(rows[0] | changed)
    out = tmp_path / "work" / "index"
    with pytest.raises(ValueError, match=rf"{name}: row_id {re.escape(row_id(1, 0))} appears twice"):
        build_index(load_sources(folder / "sources.yaml"), out)
    assert list((tmp_path / "work").iterdir()) == []
    assert main(["--sources", str(folder / "sources.yaml"), "--out", str(out)]) == 1


def rewrite_cells(path: Path, change, delimiter: str = ",") -> list[list[str]]:
    """Rewrite a delimited file after `change(rows)` (rows as lists of cells, the header first)."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    change(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, delimiter=delimiter, lineterminator="\n").writerows(rows)
    return rows


@pytest.mark.parametrize(
    "name", ["triplets.csv", "triplets_norm.csv", "perturbagens_norm.csv", "trajectories.csv"]
)
@pytest.mark.parametrize("cells", [-2, +1])
def test_a_row_with_fewer_or_more_cells_than_the_header_is_refused(tmp_path, capsys, name, cells):
    """A cut-off row must not become a record with empty fields that every expected count still passes."""
    folder = copy_sources(tmp_path)

    def damage(rows: list[list[str]]) -> None:
        rows[2] = rows[2][:cells] if cells < 0 else [*rows[2], "one more"]

    rows = rewrite_cells(folder / name, damage)
    width = len(rows[0])
    where = rf"{name}: row_id {re.escape(rows[2][0])} \(line 3\)"
    message = rf"{where} has {width + cells} cells, the header has {width}$"
    out = tmp_path / "work" / "index"
    with pytest.raises(ValueError, match=message):
        build_index(load_sources(folder / "sources.yaml"), out)
    assert list((tmp_path / "work").iterdir()) == []
    assert main(["--sources", str(folder / "sources.yaml"), "--out", str(out)]) == 1
    assert "cells, the header has" in capsys.readouterr().err and not out.exists()


def test_a_short_row_without_its_row_id_and_a_short_hgnc_row_are_named_by_line(tmp_path):
    folder = copy_sources(tmp_path)
    rewrite_cells(folder / "trajectories.csv", lambda rows: rows.__setitem__(4, [""]))
    with pytest.raises(ValueError, match=r"trajectories\.csv: line 5 has 1 cells, the header has 11$"):
        build_index(load_sources(folder / "sources.yaml"), tmp_path / "index")

    folder = copy_sources(tmp_path / "second")
    lines = (folder / "hgnc.txt").read_text(encoding="utf-8").split("\n")
    assert lines[2].startswith("HGNC:90002\tGENEB\t") and lines[2].endswith("\t\t")
    lines[2] = lines[2].rstrip("\t")  # GENEB's row without its trailing empty cells
    (folder / "hgnc.txt").write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=r"hgnc\.txt: line 3 has 9 cells, the header has 11$"):
        build_index(load_sources(folder / "sources.yaml"), tmp_path / "index")
    assert not (tmp_path / "index").exists()


def test_a_blank_line_is_no_row(tmp_path):
    """Only a row with cells is held to the header: an empty line, at the end or in between, is skipped."""
    folder = copy_sources(tmp_path)
    for name in ("triplets_norm.csv", "perturbagens_norm.csv"):
        lines = (folder / name).read_text(encoding="utf-8").split("\n")
        (folder / name).write_text("\n".join([*lines[:3], "", *lines[3:], "", ""]), encoding="utf-8")
    manifest = build_index(load_sources(folder / "sources.yaml"), tmp_path / "index")
    assert manifest["counts"] == read_manifest(mini_index())["counts"]
    rows = "SELECT * FROM record ORDER BY rid"
    assert raw(tmp_path / "index").execute(rows).fetchall() == raw(mini_index()).execute(rows).fetchall()


def test_command_line_reports_a_csv_error_as_an_error_line(tmp_path, capsys):
    folder = copy_sources(tmp_path)
    rows = read_table(folder / "triplets.csv")
    with (folder / "triplets.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writerow(rows[0] | {"row_id": "long", "delta": "x" * (csv.field_size_limit() + 1)})
    out = tmp_path / "work" / "index"
    assert main(["--sources", str(folder / "sources.yaml"), "--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and "field larger than field limit" in captured.err
    assert captured.out == "" and list((tmp_path / "work").iterdir()) == []


def test_a_paper_whose_rows_disagree_keeps_its_first_row_and_is_counted(tmp_path):
    folder = copy_sources(tmp_path)
    rows = read_table(folder / "triplets.csv")
    rows[11]["title"] = "Another title on the last row of the first paper"
    rows[14]["doi"] = "10.1101/2031.01.01.999999"
    with (folder / "triplets.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest = build_index(load_sources(folder / "sources.yaml"), tmp_path / "index")
    assert manifest["source_notes"]["papers_with_changing_doi_title_or_source"] == 2
    store = AtlasStore(tmp_path / "index")
    assert [(paper.title, paper.doi) for paper in store.papers([1, 2])] == [
        (paper.title, paper.doi) for paper in mini_store().papers([1, 2])
    ]
    store.close()
    assert read_manifest(mini_index())["source_notes"]["papers_with_changing_doi_title_or_source"] == 0


def test_a_repeated_row_id_is_refused_and_a_stray_perturbagen_row_is_skipped(tmp_path):
    folder = copy_sources(tmp_path)
    with (folder / "perturbagens_norm.csv").open("a", encoding="utf-8") as handle:
        handle.write(
            "ffffffff-0000-4000-8000-000000000000:0,ZX-17,compound,compound,treatment,compound|zx17\n"
        )
    manifest = build_index(load_sources(folder / "sources.yaml"), tmp_path / "stray")
    assert manifest["source_notes"]["perturbagen_rows_of_unknown_records"] == 1
    assert (
        manifest["counts"]["perturbagens"]
        == read_manifest(tmp_path / "stray")["counts"]["perturbagens"]
        == 69
    )

    lines = (folder / "triplets.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    (folder / "triplets.csv").write_text("".join([*lines, lines[1]]), encoding="utf-8")
    with pytest.raises(ValueError, match="appears twice"):
        build_index(load_sources(folder / "sources.yaml"), tmp_path / "twice")


def test_command_line_builds_and_reports_errors(tmp_path, capsys):
    out = tmp_path / "cli"
    assert main(["--sources", str(MINI_SOURCES), "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == read_manifest(out)
    assert main(["--sources", str(MINI_SOURCES), "--out", str(out)]) == 1
    assert "not empty" in capsys.readouterr().err


# --- papers ---------------------------------------------------------------------------------------


def test_papers_carry_doi_suffix_date_and_counts(atlas_mini_store):
    papers = atlas_mini_store.papers()
    assert {paper.pid: paper.doi_suffix for paper in papers} == PAPER_SUFFIX
    assert {paper.doi.split("/")[0] for paper in papers} == {"10.1101", "10.64898"}
    by_pid = {paper.pid: paper for paper in papers}
    assert by_pid[PID_UNDATED].doi_date is None
    assert by_pid[1].doi_date == "2025-03-14"
    assert {pid for pid, paper in by_pid.items() if (paper.doi_date or "") >= "2026-01-01"} == set(PIDS_2026)
    assert by_pid[1].paper_uuid == paper_uuid(1)
    assert sum(paper.n_records for paper in papers) == MINI_COUNTS["records"]
    assert sum(paper.n_experiments for paper in papers) == MINI_COUNTS["experiments"]
    for paper in papers:
        assert paper.n_records == len(atlas_mini_store.refs_of_papers([paper.pid]))
        assert paper.n_experiments == len(atlas_mini_store.experiments_of_paper(paper.pid))
    assert atlas_mini_store.paper(3) == by_pid[3]
    assert atlas_mini_store.paper(99) is None
    assert [paper.pid for paper in atlas_mini_store.papers([8, 99, 2])] == [8, 2]


@pytest.mark.parametrize(
    ("doi", "expected"),
    [
        ("10.1101/2026.02.17.706358", ("2026.02.17.706358", "2026-02-17")),
        ("10.64898/2026.02.17.706358v2", ("2026.02.17.706358v2", "2026-02-17")),
        ("10.1101/654321", ("654321", None)),
        ("10.1101/2026.13.45.000001", ("2026.13.45.000001", None)),  # not a date
        ("10.1101/a/b", ("a/b", None)),
        ("no-slash", ("no-slash", None)),
    ],
)
def test_doi_parts(doi, expected):
    assert doi_parts(doi) == expected


# --- experiments and records ----------------------------------------------------------------------


def test_a_state_key_with_extra_colons_is_one_experiment_of_its_paper(atlas_mini_store):
    experiment = atlas_mini_store.experiment(EID_EXTRA_COLONS)
    assert experiment.state_key == f"{paper_uuid(1)}:ALPHA-1 cells: resting (Homo sapiens)"
    assert experiment.pid == 1
    assert experiment.state_name == "ALPHA-1 cells: resting"
    assert experiment.n_records == len(atlas_mini_store.refs_of_experiment(EID_EXTRA_COLONS)) == 2


def test_experiment_fields_come_from_its_rows(atlas_mini_store):
    experiment = atlas_mini_store.experiment(1)
    assert experiment.is_cancer is True
    assert (experiment.cell_line, experiment.cancer_type) == ("ALPHA-1", "alpha carcinoma")
    assert (experiment.state_cluster, experiment.state_cluster_label) == (0, "Carcinoma lines")
    assert experiment.state_text.startswith("ALPHA-1 cells: ")
    primary = atlas_mini_store.experiment(7)
    assert primary.is_cancer is False
    assert (primary.cell_line, primary.cancer_type) == (None, None)
    assert primary.context_key == "hs|T cell|delta t cell|normal"
    # The same state name in two papers is two experiments.
    assert atlas_mini_store.experiment(5).state_name == experiment.state_name
    assert atlas_mini_store.experiment(5).pid != experiment.pid
    assert atlas_mini_store.experiment(999) is None
    assert [e.eid for e in atlas_mini_store.experiments_of_paper(1)] == [1, 2, 3, 4]


def test_an_experiment_with_mixed_context_keys_gets_the_most_frequent(atlas_mini_store):
    refs = atlas_mini_store.refs_of_experiment(EID_MIXED_CONTEXT)
    records = atlas_mini_store.records(ref.rid for ref in refs)
    assert [record.context_key for record in records] == [
        "BETA2",
        "BETA2",
        "hs|epithelial|beta carcinoma cell|tumor",
    ]
    assert atlas_mini_store.experiment(EID_MIXED_CONTEXT).context_key == "BETA2"
    mixed = atlas_mini_store.record(RID_MIXED_LINES)
    assert mixed.cell_line_key is None
    assert mixed.cell_line_keys == ("ALPHA1", "BETA2")
    scanned = atlas_mini_store.experiment(EID_TEXT_SCAN_LINE)
    assert scanned.cell_line is None
    assert {r.cell_line_key for r in atlas_mini_store.records(range(34, 37))} == {"BETA2"}


def test_an_experiment_takes_the_most_frequent_species_and_context_not_the_first_rows():
    store = quirks_store()
    refs = store.refs_of_experiment(QUIRKS_EID_MINORITY_FIRST)
    records = store.records(ref.rid for ref in refs)
    assert records[0].rid == QUIRKS_RID_SPECIES_MINORITY_FIRST
    assert [(record.species, record.species_group) for record in records] == [
        ("Rattus norvegicus", "other"),
        ("Homo sapiens", "human"),
        ("Homo sapiens", "human"),
    ]
    assert [record.context_key for record in records] == ["rn|muscle|rho myoblast|normal", "RS911", "RS911"]
    experiment = store.experiment(QUIRKS_EID_MINORITY_FIRST)
    assert (experiment.species, experiment.species_group, experiment.context_key) == (
        "Homo sapiens",
        "human",
        "RS911",
    )
    # One row each: the earliest wins, for the species and for the context key.
    tied = store.records(ref.rid for ref in store.refs_of_experiment(QUIRKS_EID_TIE))
    assert [record.species for record in tied] == ["Homo sapiens", "Mus musculus"]
    assert len({record.context_key for record in tied}) == 2
    experiment = store.experiment(QUIRKS_EID_TIE)
    assert (experiment.species, experiment.context_key) == (tied[0].species, tied[0].context_key)


def test_rows_of_one_state_need_not_be_adjacent_and_side_tables_join_on_row_id():
    store = quirks_store()
    refs = store.refs_of_papers([9])
    assert [ref.eid for ref in refs] == [21, 22, 23, 21, 22, 23, 21]  # interleaved in the triplets file
    assert [store.experiment(eid).n_records for eid in (21, 22, 23)] == [3, 2, 2]
    # Each record got its own side rows although those files are in another order.
    outcomes = store.outcomes(ref.rid for ref in refs)
    for record in store.records(ref.rid for ref in refs):
        paper_uuid_, _, state = outcomes[record.rid].end_key.partition(":")
        assert paper_uuid_ == paper_uuid(9)
        assert outcomes[record.rid].ending_cell_state == state
        assert outcomes[record.rid].end_text.startswith(f"{state}: ")
    assert {rid: found.end_eid for rid, found in store.outcomes(range(1, 70)).items() if found.end_eid} == (
        QUIRKS_CHAINS
    )
    assert store.outcomes([61])[61].end_eid == QUIRKS_EID_CHAIN_BACK
    assert store.record(QUIRKS_RID_SPECIES_MINORITY_FIRST).setting == "in_vitro"


def test_a_record_without_a_side_row_is_kept_with_empty_fields():
    store = quirks_store()
    bare = store.record(QUIRKS_RID_NO_NORM)
    assert (bare.setting, bare.context_key, bare.lineage, bare.cell_line_key) == ("", "", "", None)
    assert (bare.is_cancer, bare.perturbagen_keys, bare.cell_line_keys) == (None, (), ())
    assert bare.pert_text.startswith("medium change only") and bare.species == "Homo sapiens"
    outcome = store.outcomes([QUIRKS_RID_NO_TRAJECTORY])[QUIRKS_RID_NO_TRAJECTORY]
    assert (outcome.end_key, outcome.end_text, outcome.end_eid) == ("", "", None)
    assert outcome.delta == "marker M5 up 5%"
    assert store.outcomes([QUIRKS_RID_NO_NORM])[QUIRKS_RID_NO_NORM].end_text.startswith("TAU-7 cells: ")


def test_a_cell_line_name_is_never_split_and_a_name_without_key_is_no_alias():
    store = quirks_store()
    names = [alias.name for alias in store.aliases_of_key("cell_line", "RS911")]
    assert names == [QUIRKS_LINE_NAME, "RS911"]
    assert [alias.key for alias in store.alias_lookup(QUIRKS_LINE_NAME)] == ["RS911"]
    for part in ("RS-9", "11", "subline Yarrow"):
        assert store.alias_lookup(part) == []
    assert store.experiment(store.record(63).eid).cell_line == QUIRKS_LINE_NAME
    # TAU-7 is the `cell_line` of three records and the key of none.
    assert store.experiment(QUIRKS_EID_TIE).cell_line == QUIRKS_LINE_WITHOUT_KEY
    for match in ("exact", "squashed", "prefix", "token"):
        assert store.alias_lookup(QUIRKS_LINE_WITHOUT_KEY, match, key_type="cell_line") == []
    assert store.refs_by_key("cell_line", "TAU7") == []


def test_an_experiment_whose_rows_name_different_lines_shows_none():
    """The line of one row is not the line of the others (a state can pool lines)."""
    store = quirks_store()
    records = store.records(ref.rid for ref in store.refs_of_experiment(QUIRKS_EID_MINORITY_FIRST))
    rows = read_table(quirks_sources().parent / "triplets_norm.csv")
    own = {row["row_id"]: row["cell_line"] for row in rows}
    assert [own[record.row_id] for record in records] == [QUIRKS_LINE_NAME, "", QUIRKS_LINE_NAME]
    assert store.experiment(QUIRKS_EID_MINORITY_FIRST).cell_line is None


def test_every_text_field_is_searched_in_its_own_table():
    """A word that only one field holds finds its record, in the setup or in the outcome table."""
    store = quirks_store()

    def setup(word: str) -> list[int]:
        return [hit.rid for hit in store.search_setup_text(word)]

    def outcome(word: str) -> list[int]:
        return [hit.rid for hit in store.search_outcome_text(word)]

    rho = [ref.rid for eid in (21, 23) for ref in store.refs_of_experiment(eid)]
    assert sorted(setup("myoblast")) == sorted(rho)  # the experiment's cell_type only
    # The record's own cell_line only: one row of E21 names none.
    assert sorted(setup("yarrow")) == sorted(set(rho) - {QUIRKS_RID_KEY_ONLY_SPELLING})
    assert sorted(setup("muscle")) == sorted(rho)  # the record's lineage (and one context key, unindexed)
    assert setup("zymphor") == [QUIRKS_RID_NAME_ONLY_WORD]  # a perturbagen name the dropped row gave
    # State text. E23 starts where R61 ends, so the same words are R61's end-state description.
    assert sorted(setup("multinucleate")) == [63, 66]
    assert sorted(outcome("multinucleate")) == [61, 63]  # and of R63, which ends where it started
    assert setup("withdrawal") == [63]  # perturbation text
    assert sorted(setup("cohort")) == [33, 60]  # context
    for word in ("myoblast", "yarrow", "muscle", "zymphor", "withdrawal", "cohort"):
        assert outcome(word) == [], word
    assert outcome("vantrome") == [QUIRKS_RID_END_TEXT_ONLY_WORD]  # the end-state description only
    assert outcome("stalled") == [QUIRKS_RID_END_TEXT_ONLY_WORD]  # the end state's name
    assert outcome("collapse") == [66]  # delta
    for word in ("vantrome", "stalled", "collapse"):
        assert setup(word) == [], word


def test_records_are_returned_in_the_order_asked_and_unknown_ids_are_skipped(atlas_mini_store):
    assert [record.rid for record in atlas_mini_store.records([7, 999, 3, 7])] == [7, 3, 7]
    assert atlas_mini_store.record(0) is None
    assert atlas_mini_store.refs([60, 1, 0]) == [(60, 20, 8), (1, 1, 1)]
    assert atlas_mini_store.rids_of_row_ids([row_id(2, 0), row_id(1, 11), "nope"]) == {
        row_id(2, 0): 13,
        row_id(1, 11): 12,
    }
    record = atlas_mini_store.record(1)
    assert (record.species_group, record.setting, record.modality_group) == ("human", "in_vitro", "chemical")
    assert record.is_cancer is True and record.cell_line_key == "ALPHA1"
    assert record.perturbagen_keys == ("compound|zx17",)
    assert len(atlas_mini_store.records(range(-700, 700))) == MINI_COUNTS["records"]  # several id chunks
    # A number SQLite cannot hold is one more unknown id.
    assert [record.rid for record in atlas_mini_store.records([2**63, 3, -(2**63) - 1, 10**30])] == [3]
    assert atlas_mini_store.record(2**63) is None and atlas_mini_store.experiment(2**64) is None
    assert atlas_mini_store.outcomes([2**63, 1]).keys() == {1}
    assert atlas_mini_store.refs([2**63 - 1]) == []


# --- perturbagens and aliases ---------------------------------------------------------------------


def test_repeated_perturbagen_rows_are_dropped_but_both_names_stay_findable(
    atlas_mini_index, atlas_mini_store
):
    rid = RID_REPEATED_PERTURBAGEN
    perturbagens = atlas_mini_store.perturbagens([rid])[rid]
    assert [(p.name, p.perturbagen_key) for p in perturbagens] == [("ZX-17", "compound|zx17")]
    assert atlas_mini_store.record(rid).n_perturbagens == 1
    duplicates = raw(atlas_mini_index).execute(
        "SELECT count(*) FROM (SELECT 1 FROM perturbagen GROUP BY rid, perturbagen_key HAVING count(*) > 1)"
    )
    assert duplicates.fetchone()[0] == 0
    names = [alias.name for alias in atlas_mini_store.aliases_of_key("perturbagen", "compound|zx17")]
    assert names == ["ZX-17", "ZX17 mesylate"]
    # Both names count the KEY's records and papers; only name_records is about the name.
    by_name = {alias.name: alias for alias in atlas_mini_store.aliases_of_key("perturbagen", "compound|zx17")}
    assert (by_name["ZX17 mesylate"].n_records, by_name["ZX17 mesylate"].n_papers) == (16, 8)
    assert (by_name["ZX17 mesylate"].name_records, by_name["ZX-17"].name_records) == (1, 16)
    assert [hit.rid for hit in atlas_mini_store.search_setup_text("mesylate")] == [rid]


def test_a_record_without_perturbagen_is_kept(atlas_mini_store):
    record = atlas_mini_store.record(RID_NO_PERTURBAGEN)
    assert (record.n_perturbagens, record.perturbagen_keys) == (0, ())
    assert atlas_mini_store.perturbagens([RID_NO_PERTURBAGEN, 999]) == {RID_NO_PERTURBAGEN: [], 999: []}


def test_perturbagen_counts_agree_everywhere(atlas_mini_store):
    perturbagens = atlas_mini_store.perturbagens(ALL_RIDS)
    for record in atlas_mini_store.records(ALL_RIDS):
        keys = [p.perturbagen_key for p in perturbagens[record.rid]]
        assert record.n_perturbagens == len(keys)
        assert sorted(keys) == list(record.perturbagen_keys)
    assert [(p.name, p.kind, p.action) for p in perturbagens[24]] == [
        ("omega syndrome model", "disease_state", "other"),
        ("ZX-17", "compound", "treatment"),
    ]


def test_records_by_key_span_papers(atlas_mini_store):
    by_agent = atlas_mini_store.refs_by_key("perturbagen", "compound|zx17")
    by_context = {ref.rid for ref in atlas_mini_store.refs_by_key("context", "ALPHA1")}
    both: dict[int, list[int]] = {}
    for ref in by_agent:
        if ref.rid in by_context:
            both.setdefault(ref.pid, []).append(ref.rid)
    assert {pid: tuple(both[pid]) for pid in SHARED_ZX17_ALPHA1} == SHARED_ZX17_ALPHA1
    macrophage = {
        ref.rid for ref in atlas_mini_store.refs_by_key("context", atlas_mini_store.record(22).context_key)
    }
    shared = [
        ref
        for ref in atlas_mini_store.refs_by_key("perturbagen", "pathogen|microbe k2")
        if ref.rid in macrophage
    ]
    assert {
        pid: tuple(r.rid for r in shared if r.pid == pid) for pid in SHARED_K2_MACROPHAGE
    } == SHARED_K2_MACROPHAGE
    background = atlas_mini_store.refs_by_key("perturbagen", "disease_state|omega syndrome model")
    assert tuple(ref.rid for ref in background) == RIDS_DISEASE_BACKGROUND
    lines = atlas_mini_store.refs_by_key("cell_line", "BETA2")
    assert [ref.rid for ref in lines] == [10, 11, 34, 35, 36, 55, 56, 57]  # not the two-line record 12
    assert atlas_mini_store.refs_by_key("perturbagen", "compound|nothing") == []
    with pytest.raises(ValueError):
        atlas_mini_store.refs_by_key("paper", "x")


def test_alias_lookup_exact_squashed_prefix_and_token(atlas_mini_store):
    exact = atlas_mini_store.alias_lookup("  ZX-17 ")
    assert [(a.name, a.key, a.key_type, a.kind, a.action, a.source) for a in exact] == [
        ("ZX-17", "compound|zx17", "perturbagen", "compound", "treatment", "atlas")
    ]
    assert (exact[0].n_records, exact[0].n_papers, exact[0].name_records) == (16, 8, 16)
    assert atlas_mini_store.alias_lookup("zx17") == []
    assert [a.name for a in atlas_mini_store.alias_lookup("zx17", "squashed")] == ["ZX-17"]
    assert [a.name for a in atlas_mini_store.alias_lookup("zx", "prefix")] == ["ZX-17", "ZX17 mesylate"]
    # Whatever character comes next, and nothing that merely sorts near the text.
    assert [a.name for a in atlas_mini_store.alias_lookup("ligand l4-", "prefix")] == ["ligand L4-β"]
    assert [a.name for a in atlas_mini_store.alias_lookup("LIGAND L4-Β", "prefix")] == ["ligand L4-β"]
    assert atlas_mini_store.alias_lookup("zx-18", "prefix") == []
    assert atlas_mini_store.alias_lookup("zx-", "prefix")[0].name == "ZX-17"
    assert [a.key for a in atlas_mini_store.alias_lookup("f9", "token")] == ["biologic|factor f9"]
    assert [a.key for a in atlas_mini_store.alias_lookup("L4 ligand", "token")] == ["other|ligand l4-β"]
    assert [a.name for a in atlas_mini_store.alias_lookup("LIGAND L4-Β")] == ["ligand L4-β"]
    assert atlas_mini_store.alias_lookup("mesylate zx-17", "token") == []
    for match in ("exact", "squashed", "prefix", "token"):
        assert atlas_mini_store.alias_lookup("", match) == []
        assert atlas_mini_store.alias_lookup(" -- ", match) == []
    with pytest.raises(ValueError):
        atlas_mini_store.alias_lookup("zx", "fuzzy")


def test_one_name_can_mean_two_keys_most_used_first(atlas_mini_store):
    found = atlas_mini_store.alias_lookup("genea")
    assert [(a.key, a.action, a.n_records, a.n_papers) for a in found] == [
        ("gene|lof|GENEA", "loss_of_function", 5, 3),
        ("gene|gof|GENEA", "gain_of_function", 2, 2),
    ]
    assert [a.key for a in atlas_mini_store.alias_lookup("genea", limit=1)] == ["gene|lof|GENEA"]
    # A name written in two ways is one alias, under its most frequent spelling.
    assert [a.name for a in atlas_mini_store.alias_lookup("GENEB")] == ["Geneb"]


def test_hgnc_gives_gene_keys_the_names_the_atlas_does_not_use(atlas_mini_index, atlas_mini_store):
    for key, names in HGNC_NAMES.items():
        aliases = atlas_mini_store.aliases_of_key("perturbagen", key)
        from_hgnc = [alias for alias in aliases if alias.source == "hgnc"]
        assert [alias.name for alias in from_hgnc] == sorted(names, key=str.lower), key
        assert [alias.source for alias in aliases] == sorted(alias.source for alias in aliases), key
        refs = atlas_mini_store.refs_by_key("perturbagen", key)
        kind, action = {(p.kind, p.action) for p in atlas_mini_store.perturbagens([refs[0].rid])[refs[0].rid]
                        if p.perturbagen_key == key}.pop()  # fmt: skip
        for alias in from_hgnc:
            assert (alias.key_type, alias.kind, alias.action) == ("perturbagen", kind, action)
            assert (alias.n_records, alias.n_papers) == (len(refs), len({ref.pid for ref in refs}))
            assert alias.name_records == 0, "no record wrote this name"
    connection = raw(atlas_mini_index)
    by_source = dict(connection.execute("SELECT source, count(*) FROM alias GROUP BY source"))
    assert by_source == MINI_ALIASES
    # Only gene and protein keys get them, and only names the key does not already have.
    kinds = {row[0] for row in connection.execute("SELECT DISTINCT kind FROM alias WHERE source = 'hgnc'")}
    assert kinds == {"gene"}
    assert [a.source for a in atlas_mini_store.alias_lookup("genea")] == ["atlas", "atlas"]
    # The symbol of a key the atlas knows under another name ("GENEC V12D") is a name of it too.
    assert [(a.key, a.source) for a in atlas_mini_store.alias_lookup("GENEC")] == [("gene|mut|GENEC", "hgnc")]
    # A gene no key names gives nothing, whatever its aliases say ("ZX-17" and "GENEA" in hgnc.txt).
    assert all("UNUSED9" not in alias.name for alias in atlas_mini_store.alias_lookup("unused", "prefix"))
    assert [a.key for a in atlas_mini_store.alias_lookup("zx-17")] == ["compound|zx17"]


def test_hgnc_alias_names_and_previous_names_are_names_of_the_key(atlas_mini_index, atlas_mini_store):
    """HGNC's alias_name and prev_name columns hold the names in words ("stem cell factor" for KITLG)."""
    for name, keys in HGNC_LONG_NAMES.items():
        found = atlas_mini_store.alias_lookup(name.upper())
        assert [(alias.key, alias.name, alias.source, alias.name_records) for alias in found] == [
            (key, name, "hgnc", 0) for key in keys
        ], name
        first, *_, last = name.split()
        assert [alias.key for alias in atlas_mini_store.alias_lookup(f"{last} {first}", "token")] == list(
            keys
        )
        assert [alias.key for alias in atlas_mini_store.alias_lookup(name[:-3], "prefix")] == list(keys)
        squashed = atlas_mini_store.alias_lookup(name.replace(" ", "-"), "squashed")
        assert [alias.name for alias in squashed] == [name] * len(keys)
        for key in keys:
            names = [alias.name for alias in atlas_mini_store.aliases_of_key("perturbagen", key)]
            assert name in names and names.index(name) >= 1, "after the key's atlas name"
    # They come last among a key's rows from HGNC, so the names of the three older columns keep their
    # order; a gene no key names gives none ("unused organizer").
    stored = raw(atlas_mini_index).execute(
        "SELECT name FROM alias WHERE key = 'gene|lof|GENEB' AND source = 'hgnc' ORDER BY aid"
    )
    assert tuple(row[0] for row in stored) == HGNC_NAMES["gene|lof|GENEB"]
    assert atlas_mini_store.alias_lookup("unused organizer") == []
    assert atlas_mini_store.alias_lookup("organizer", "token")[0].key == "gene|lof|GENEB"
    # A name is cut at "|" and nowhere else; one that repeats another column's name is given once.
    store = quirks_store()
    long_name = "Q relay ligand (long form, type 2)"
    assert [a.key for a in store.alias_lookup(long_name)] == ["biologic|LIGQ"]
    assert [a.key for a in store.alias_lookup(f"anti-{long_name}")] == ["biologic|ANTI-LIGQ"]
    assert store.alias_lookup("long form") == [] == store.alias_lookup("type 2)")
    for repeated in ("relay A", "OLDQ"):
        assert [a.key for a in store.alias_lookup(repeated)] == ["biologic|LIGQ"], repeated
    assert [a.key for a in store.alias_lookup("quaternary ligand")] == ["biologic|LIGQ"]


def test_a_name_from_hgnc_is_found_at_every_stage(atlas_mini_store):
    lof, gof, mut = "gene|lof|GENEA", "gene|gof|GENEA", "gene|mut|GENEC"
    # One alias symbol of two genes: every key it may mean, the most used first.
    assert [a.key for a in atlas_mini_store.alias_lookup("krn7")] == [lof, gof, mut]
    assert [a.key for a in atlas_mini_store.alias_lookup("P-88", "squashed")] == [lof, gof]
    assert [a.key for a in atlas_mini_store.alias_lookup("olda", "prefix")] == [lof, gof]
    assert [a.key for a in atlas_mini_store.alias_lookup("assembly kernel", "token")] == [lof, gof]
    assert [a.name for a in atlas_mini_store.alias_lookup("cascade kinase c")] == ["cascade kinase C"]
    assert {a.source for a in atlas_mini_store.alias_lookup("krn7")} == {"hgnc"}
    assert atlas_mini_store.alias_lookup("krn7", kind="compound") == []
    assert atlas_mini_store.alias_lookup("krn7", key_type="cell_line") == []


def test_atlas_names_rank_before_hgnc_names_at_every_stage():
    """compound|tauk has one record and the atlas name "TAUK"; biologic|LIGQ has three records and
    "TAUK" as an HGNC alias. The atlas name comes first although its key is used less."""
    store = quirks_store()
    assert len(store.refs_by_key("perturbagen", "biologic|LIGQ")) > len(
        store.refs_by_key("perturbagen", "compound|tauk")
    )
    for text, match in (("tauk", "exact"), ("T-A-U-K", "squashed"), ("tau", "prefix"), ("TAUK", "token")):
        found = store.alias_lookup(text, match, key_type="perturbagen")
        assert [alias.source for alias in found] == sorted(alias.source for alias in found), match
        assert (found[0].key, found[0].source) == ("compound|tauk", "atlas"), match
        assert "biologic|LIGQ" in [alias.key for alias in found if alias.source == "hgnc"], match
    assert [(a.name, a.source) for a in store.aliases_of_key("perturbagen", "biologic|LIGQ")] == [
        ("LIGQ", "atlas"),
        ("ligand Q precursor", "hgnc"),
        ("LQ-1", "hgnc"),
        ("LQ-γ", "hgnc"),
        ("LQG", "hgnc"),
        ("OLDQ", "hgnc"),
        ("Q relay ligand (long form, type 2)", "hgnc"),
        ("quaternary ligand", "hgnc"),
        ("relay A", "hgnc"),
        ("relay B", "hgnc"),
        ("TAUK", "hgnc"),
    ]


def test_an_antibody_key_gets_the_names_with_anti_in_front_and_a_withdrawn_gene_gives_none():
    store = quirks_store()
    antibody = store.aliases_of_key("perturbagen", "biologic|ANTI-LIGQ")
    assert [(a.name, a.source) for a in antibody] == [
        ("ANTI-LIGQ", "atlas"),
        ("anti-ligand Q precursor", "hgnc"),
        ("anti-LQ-1", "hgnc"),
        ("anti-LQ-γ", "hgnc"),
        ("anti-LQG", "hgnc"),
        ("anti-OLDQ", "hgnc"),
        ("anti-Q relay ligand (long form, type 2)", "hgnc"),
        ("anti-quaternary ligand", "hgnc"),
        ("anti-relay A", "hgnc"),
        ("anti-relay B", "hgnc"),
        ("anti-TAUK", "hgnc"),
    ]
    assert [a.key for a in store.alias_lookup("anti LQ1", "squashed")] == ["biologic|ANTI-LIGQ"]
    assert [a.key for a in store.alias_lookup("lq-1")] == ["biologic|LIGQ"]
    # GENEW's entry is withdrawn: the key keeps its atlas name and gets nothing else.
    assert [(a.name, a.source) for a in store.aliases_of_key("perturbagen", "gene|lof|GENEW")] == [
        ("GENEW", "atlas")
    ]
    assert store.alias_lookup("wdr9") == [] == store.alias_lookup("withdrawn relay")


def test_hgnc_symbol_of_reads_gene_and_protein_keys_only():
    assert hgnc_symbol_of("gene|lof|TP53") == ("", "TP53")
    assert hgnc_symbol_of("gene|mut|GENEC") == ("", "GENEC")
    assert hgnc_symbol_of("biologic|IFNG") == ("", "IFNG")
    assert hgnc_symbol_of("biologic|ANTI-PDCD1") == ("anti-", "PDCD1")
    assert hgnc_symbol_of("biologic|anti-PDCD1") == ("anti-", "PDCD1")
    for key in ("compound|TP53", "other|TP53", "gene|TP53", "gene|lof|TP53|x", "biologic|a|b", "TP53", ""):
        assert hgnc_symbol_of(key) is None, key


def test_hgnc_names_reads_the_file_as_hgnc_writes_it(tmp_path):
    names = hgnc_names(MINI_DIR / "hgnc.txt")
    assert HGNC_NAME_COLUMNS == ("alias_symbol", "prev_symbol", "name", "alias_name", "prev_name")
    assert names["GENEA"] == [
        *("GENEA", "KRN7", "p88", "OLDA1", "kernel assembly protein 7"),
        "tessera lattice binder",  # its previous name
    ]
    assert names["GENEB"] == [
        *("GENEB", "BRX2", "BRXG", "branch regulator B"),
        *("quillon spindle organizer", "nodal weave disorder"),  # its two alias names
    ]
    assert names["GENEC"] == ["GENEC", "KRN7", "p61", "cascade kinase C"]  # no alias name, no previous name
    assert set(names) == {"GENEA", "GENEB", "GENEC", "UNUSED9"}
    quirks = hgnc_names(quirks_sources().parent / "hgnc.txt")
    assert "GENEW" not in quirks  # withdrawn
    assert quirks["LIGQ"] == [
        *("LIGQ", "LQ-1", "ligq", "TAUK", "relay A", "relay B", "LQ-γ", "LQG"),  # the symbol, the aliases
        *("OLDQ", "ligand Q precursor"),  # the previous symbols without the repeated "LQ-1", the name
        # The alias names without the repeated "relay A": a name is cut at "|" only, so the comma and the
        # brackets stay in it. Then the previous names without the repeated "OLDQ".
        *("Q relay ligand (long form, type 2)", "quaternary ligand"),
    ]
    header = "symbol\tname\tstatus\talias_symbol\tprev_symbol\talias_name\tprev_name\n"
    for column in ("prev_symbol", "alias_name", "prev_name"):
        (tmp_path / "hgnc.txt").write_text(header.replace(column, "other") + "A\tb\tApproved\tc\t\t\t\n")
        with pytest.raises(ValueError, match=f"no column {column}"):
            hgnc_names(tmp_path / "hgnc.txt")
    (tmp_path / "whole.txt").write_text(
        header + 'A1\tgene a\tApproved\t"x|y"\t\t"long a|x"\tformer a\n\nB1\tgene b\tWithdrawn\t\t\t\t\n'
    )
    assert hgnc_names(tmp_path / "whole.txt") == {"A1": ["A1", "x", "y", "gene a", "long a", "former a"]}
    # A row that stops before its last cells is refused, not read as far as it goes.
    (tmp_path / "short.txt").write_text(header + 'A1\tgene a\tApproved\t"x|y"\nB1\tgene b\n')
    with pytest.raises(ValueError, match=r"short\.txt: line 2 has 4 cells, the header has 7"):
        hgnc_names(tmp_path / "short.txt")


def test_a_build_without_the_hgnc_file_has_the_same_atlas_names(atlas_mini_index, tmp_path):
    folder = copy_sources(tmp_path)
    listed = (folder / "sources.yaml").read_text(encoding="utf-8")
    (folder / "sources.yaml").write_text(listed.replace("hgnc: hgnc.txt\n", ""), encoding="utf-8")
    manifest = build_index(load_sources(folder / "sources.yaml"), tmp_path / "plain")
    assert list(manifest["sources"]) == list(SOURCE_FILES)
    assert manifest["counts"]["aliases"] == MINI_ALIASES["atlas"]
    assert "alias_rows_from_hgnc" not in manifest["source_notes"]
    rows = "SELECT * FROM alias WHERE source = 'atlas' ORDER BY aid"
    assert raw(tmp_path / "plain").execute(rows).fetchall() == raw(atlas_mini_index).execute(rows).fetchall()
    store = AtlasStore(tmp_path / "plain")
    assert store.alias_lookup("krn7") == [] and store.alias_lookup("genec") == []
    assert {alias.source for alias in store.alias_lookup("g", "prefix")} == {"atlas"}
    store.close()
    # A file that is named and missing stops the build.
    (folder / "sources.yaml").write_text(listed.replace("hgnc.txt", "nowhere.txt"), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="hgnc"):
        build_index(load_sources(folder / "sources.yaml"), tmp_path / "missing")


def test_greek_folds():
    assert greek_folds("ifnγ") == ["ifng", "ifngamma"]
    assert greek_folds("ifngamma") == ["ifng", "ifnγ"]
    assert greek_folds("tgfbeta1") == ["tgfb1", "tgfβ1"]
    assert greek_folds("nfκb") == ["nfkb", "nfkappab"]
    assert greek_folds("pkcδ") == ["pkcd", "pkcdelta"]
    assert greek_folds("ifnα2") == ["ifna2", "ifnalpha2"]
    # A name that only starts with a letter name, or holds none, has no other form.
    for plain in ("alpha1", "beta2", "gamma", "betaine", "il2", "zx17", "", "galphaq"):
        assert greek_folds(plain) == [], plain


def test_a_greek_letter_or_its_name_finds_the_symbol_with_one_latin_letter(atlas_mini_store):
    """The atlas files genes under symbols that write a Greek letter as one Latin letter."""
    for text in ("GENE-α", "GENEα", "gene-alpha", "Gene alpha"):
        found = atlas_mini_store.alias_lookup(text, "squashed")
        assert [(a.key, a.source) for a in found] == [
            ("gene|lof|GENEA", "atlas"),
            ("gene|gof|GENEA", "atlas"),
        ], text
        assert atlas_mini_store.alias_lookup(text) == [], "the exact stage does not fold"
    for text in ("BRX-γ", "BRXγ", "BRX-gamma"):
        found = atlas_mini_store.alias_lookup(text, "squashed")
        assert [(a.name, a.key, a.source) for a in found] == [("BRXG", "gene|lof|GENEB", "hgnc")], text
    # A name the atlas writes with the Greek letter is found from its spelled-out form.
    assert [a.name for a in atlas_mini_store.alias_lookup("ligand L4-beta", "squashed")] == ["ligand L4-β"]
    assert [a.name for a in atlas_mini_store.alias_lookup("ligand-l4β", "squashed")] == ["ligand L4-β"]
    # Names that start with a letter name are not folded away from themselves.
    assert {a.key for a in atlas_mini_store.alias_lookup("alpha 1", "squashed")} == {"ALPHA1"}
    assert {a.key for a in atlas_mini_store.alias_lookup("gamma3", "squashed")} == {"GAMMA3"}
    assert atlas_mini_store.alias_lookup("geneδ", "squashed") == []


def test_the_text_as_written_ranks_before_its_folded_forms():
    """HGNC lists "LQ-γ" and "LQG" for one gene. Whichever way the text writes it, the name written that
    way comes first, then the one-Latin-letter form, then the remaining one."""
    store = quirks_store()

    def names(text: str) -> list[str]:
        return [alias.name for alias in store.alias_lookup(text, "squashed")]

    assert names("LQ-γ") == ["LQ-γ", "LQG"]
    assert names("LQ-gamma") == ["LQG", "LQ-γ"]
    assert names("lqg") == ["LQG"]
    assert names("anti LQ gamma") == ["anti-LQG", "anti-LQ-γ"]
    # The source still comes first: an atlas name reached by folding beats an HGNC name as written.
    assert [a.source for a in mini_store().alias_lookup("BRX-γ", "squashed")] == ["hgnc"]


# --- outcomes -------------------------------------------------------------------------------------


def test_outcomes_and_chain_links(atlas_mini_store):
    outcomes = atlas_mini_store.outcomes(ALL_RIDS)
    assert set(outcomes) == set(ALL_RIDS)
    same = outcomes[RID_SAME_END]
    assert same.ending_cell_state == "ALPHA-1 cells"
    assert same.end_key == atlas_mini_store.experiment(1).state_key
    assert same.end_eid is None  # its own experiment is not a link
    assert same.delta == "marker M3 down 40%; viability unchanged"
    assert {rid: outcome.end_eid for rid, outcome in outcomes.items() if outcome.end_eid} == CHAINS
    for rid, eid in CHAINS.items():
        target = atlas_mini_store.experiment(eid)
        assert outcomes[rid].end_key == target.state_key
        assert target.pid == atlas_mini_store.record(rid).pid
        assert outcomes[rid].end_text.startswith(f"{target.state_name}: ")
    # An end state that starts no experiment has a description and no link.
    assert outcomes[5].end_text == "resensitized ALPHA-1 cells: ALPHA-1 cells that respond to ZX-17 again."
    assert outcomes[5].end_eid is None
    assert atlas_mini_store.outcomes([3, 999]).keys() == {3}


def test_end_links_and_end_state_experiments(atlas_mini_store):
    assert atlas_mini_store.end_links(ALL_RIDS) == CHAINS
    assert atlas_mini_store.end_links([2, 1, 999, 43, 2]) == {2: 2, 43: 16}
    assert atlas_mini_store.end_links([1, 3]) == {} == atlas_mini_store.end_links([])
    assert atlas_mini_store.end_links([2**63, 25]) == {25: 10}
    assert atlas_mini_store.end_state_eids() == set(CHAINS.values()) == {2, 10, 16}
    outcomes = atlas_mini_store.outcomes(ALL_RIDS)
    assert atlas_mini_store.end_links(ALL_RIDS) == {
        rid: outcome.end_eid for rid, outcome in outcomes.items() if outcome.end_eid is not None
    }
    store = quirks_store()
    assert store.end_links(range(1, 70)) == QUIRKS_CHAINS
    assert store.end_state_eids() == set(QUIRKS_CHAINS.values()) == {2, 10, 16, 21, 23}
    # What makes such an experiment outcome text: its state is the linking record's end state, word for word.
    for rid, eid in QUIRKS_CHAINS.items():
        outcome, experiment = store.outcomes([rid])[rid], store.experiment(eid)
        assert outcome.ending_cell_state == experiment.starting_cell_state
        assert outcome.end_text == experiment.state_text
        assert experiment.pid == store.record(rid).pid and experiment.eid != store.record(rid).eid
    plan = raw(mini_index()).execute(
        "EXPLAIN QUERY PLAN SELECT DISTINCT end_eid FROM outcome WHERE end_eid IS NOT NULL"
    )
    assert "outcome_end_eid" in " ".join(row[-1] for row in plan), "served from the index, not a table scan"


def outcome_texts(sources: Path) -> dict[str, str]:
    """row_id -> the three outcome texts of a record in one string, read from the source files."""
    folder = sources.parent
    ends = {row["row_id"]: row["end_text"] for row in read_table(folder / "trajectories.csv")}
    return {
        row["row_id"]: " \n ".join((row["delta"], row["ending_cell_state"], ends.get(row["row_id"], "")))
        for row in read_table(folder / "triplets.csv")
    }


@ATLASES
def test_outcome_word_counts_are_the_rows_whose_outcome_holds_the_word(atlas):
    sources, _, store = an_atlas(atlas)
    texts = outcome_texts(sources)

    def holding(word: str) -> int:  # as a whole word, in any letter case
        return sum(1 for text in texts.values() if re.search(rf"(?<![^\W_]){word}(?![^\W_])", text, re.I))

    # Words no stemming touches: counted from the source files.
    plain = ["m3", "m2", "m9", "quorvex", "plimsoll", "alpha", "zx", "17", "k2", "viability", "4", "fold"]
    counts = store.outcome_word_counts(plain)
    assert list(counts) == plain
    assert counts == {word: holding(word) for word in plain}
    assert counts["quorvex"] == 1 and counts["m3"] > 5 and counts["m3"] != counts["m2"]
    # After the table's stemming: one count for the forms of a word, and it is what a search finds.
    forms = store.outcome_word_counts(["marker", "markers", "Marker", "macrophage", "macrophages", "cells"])
    assert forms["marker"] == forms["markers"] == forms["Marker"] == holding("marker") > 30
    assert forms["macrophage"] == forms["macrophages"] == holding("macrophages?") > 0
    assert forms["cells"] == holding("cells?")
    for word in (*plain, "marker", "macrophages", "down", "unchanged", "re", "entry"):
        assert store.outcome_word_counts([word])[word] == len(store.search_outcome_text(word, mode="all")), (
            word
        )
    # The whole index: no filter, no hiding. A word of setup text only, or of no text, counts 0.
    assert store.outcome_word_counts(["knockout", "mesylate", "nosuchword"]) == {
        "knockout": 0,
        "mesylate": 0,
        "nosuchword": 0,
    }
    assert store.search_setup_text("knockout mesylate") != []
    # Every word asked for is a key, also one that is no word; nothing is read as query syntax.
    odd = ["", " ", "?!", '"', "*", "NOT", "delta:marker", "a OR b", "marker*", "\x00"]
    assert store.outcome_word_counts(odd) == {
        **dict.fromkeys(odd, 0),
        "NOT": holding("not"),
        "delta:marker": 0,  # the two words next to each other, in no outcome
        "marker*": forms["marker"],  # the word; the star is nothing
    }
    assert store.outcome_word_counts([]) == {} == store.outcome_word_counts(iter(()))
    assert store.outcome_word_counts(word for word in ["m3", "m3"]) == {"m3": counts["m3"]}


def test_outcome_word_counts_see_one_word_spellings_and_phrases(atlas_mini_store):
    counts = atlas_mini_store.outcome_word_counts
    for spelling, rids in ONE_WORD_OUTCOME.items():
        assert counts([spelling.lower()]) == {spelling.lower(): len(rids)}
    # "re-entry" is written with a hyphen in two deltas: the one-word spelling and the phrase count
    # those two rows, the words apart count more.
    assert counts(["reentry", "re entry", "re-entry"]) == {"reentry": 2, "re entry": 2, "re-entry": 2}
    assert counts(["marker m3"])["marker m3"] == counts(["m3"])["m3"]  # "m3" always follows "marker"
    assert counts(["into cycle", "cycle into"]) == {"into cycle": 2, "cycle into": 0}
    assert counts(["knockin"]) == {"knockin": 0}  # a spelling of setup text only


def test_outcome_word_counts_are_kept_after_the_first_call(atlas_mini_store):
    first = atlas_mini_store.outcome_word_counts(["marker", "quorvex", "nosuchword"])
    statements: list[str] = []
    atlas_mini_store._connection().set_trace_callback(statements.append)
    assert atlas_mini_store.outcome_word_counts(["quorvex", "marker", "nosuchword"]) == first
    assert statements == [], "a count already made is not asked of the index again"
    atlas_mini_store.outcome_word_counts(["m3"])
    asked = [statement for statement in statements if not statement.startswith("--")]  # not SQLite's own
    assert asked == ["SELECT count(*) FROM fts_outcome WHERE fts_outcome MATCH '\"m3\"'"]


# --- text search ----------------------------------------------------------------------------------


def test_setup_search_ranks_by_setup_text_and_never_sees_outcomes(atlas_mini_store):
    hits = atlas_mini_store.search_setup_text("heat pulse zeta organoids")
    assert hits[0].rid == 37
    assert (hits[0].eid, hits[0].pid) == (13, 5)
    assert [(-hit.score, hit.rid) for hit in hits] == sorted((-hit.score, hit.rid) for hit in hits)
    assert atlas_mini_store.search_setup_text("heat pulse zeta organoids", limit=3) == hits[:3]
    for word, rid in OUTCOME_ONLY_WORDS.items():
        assert atlas_mini_store.search_setup_text(word) == []
        assert [hit.rid for hit in atlas_mini_store.search_outcome_text(word)] == [rid]
    # Words of deltas and end states that no setup text holds.
    assert atlas_mini_store.search_setup_text("detach cleaved resensitized") == []
    assert {hit.rid for hit in atlas_mini_store.search_outcome_text("resensitized")} == {5}


def test_search_matches_word_forms_entity_names_and_any_or_all_words(atlas_mini_store):
    assert {hit.rid for hit in atlas_mini_store.search_setup_text("macrophage")} == {22, 23, 24, 49, 50, 51}
    assert {hit.rid for hit in atlas_mini_store.search_setup_text("MACROPHAGES")} == {22, 23, 24, 49, 50, 51}
    # "fibroblast/stromal" is the lineage only; "gamma fibroblast" the cell type only.
    assert {hit.rid for hit in atlas_mini_store.search_setup_text("stromal")} == {16, 17, 18, 40, 41, 42}
    either = {hit.rid for hit in atlas_mini_store.search_setup_text("knockout xenografts")}
    both = {hit.rid for hit in atlas_mini_store.search_setup_text("knockout xenografts", mode="all")}
    assert both == {35, 36} and both < either
    assert atlas_mini_store.search_setup_text("") == []
    assert atlas_mini_store.search_setup_text("?!") == []
    assert atlas_mini_store.search_setup_text("nosuchwordanywhere") == []


@ATLASES
def test_filters_select_exactly_the_matching_records(atlas):
    """What a filter must select is read from the source files, not from the store's own records."""
    sources, _, store = an_atlas(atlas)
    folder = sources.parent
    norm = {row["row_id"]: row for row in read_table(folder / "triplets_norm.csv")}
    rows = [
        row
        | {name: norm.get(row["row_id"], {}).get(name, "") for name in norm[row_id(1, 0)] if name not in row}
        for row in read_table(folder / "triplets.csv")
    ]
    agents: dict[str, set[str]] = defaultdict(set)
    for row in read_table(folder / "perturbagens_norm.csv"):
        agents[row["row_id"]].add(row["perturbagen_key"])
    rids = store.rids_of_row_ids(row["row_id"] for row in rows)
    assert len(rids) == len(rows)
    end_text = {row["row_id"]: row["end_text"] for row in read_table(folder / "trajectories.csv")}

    def outcome_of(row: dict[str, str]) -> str:
        return " ".join((row["delta"], row["ending_cell_state"], end_text.get(row["row_id"], ""))).lower()

    def cancer(row: dict[str, str], wanted: str) -> bool:
        return row["is_cancer"] == wanted

    cases = [
        (Filters(species_group="mouse"), lambda row: row["species_group"] == "mouse"),
        (Filters(species_group="other"), lambda row: row["species_group"] == "other"),
        (Filters(modality_group="combination"), lambda row: row["modality_group"] == "combination"),
        (Filters(modality_group="chemical"), lambda row: row["modality_group"] == "chemical"),
        (Filters(setting="in_vivo"), lambda row: row["setting"] == "in_vivo"),
        (Filters(setting="observational"), lambda row: row["setting"] == "observational"),
        (Filters(lineage="T cell"), lambda row: row["lineage"] == "T cell"),
        (Filters(lineage="fibroblast/stromal"), lambda row: row["lineage"] == "fibroblast/stromal"),
        (Filters(is_cancer=True), lambda row: cancer(row, "True")),
        (Filters(is_cancer=False), lambda row: cancer(row, "False")),
        (Filters(context_key="ALPHA1"), lambda row: row["context_key"] == "ALPHA1"),
        (Filters(cell_line_key="BETA2"), lambda row: row["cell_line_key"] == "BETA2"),
        (Filters(perturbagen_key="compound|qr5"), lambda row: "compound|qr5" in agents[row["row_id"]]),
        (
            Filters(
                species_group="human", setting="in_vitro", perturbagen_key="compound|zx17", is_cancer=True
            ),
            lambda row: (
                row["species_group"] == "human"
                and row["setting"] == "in_vitro"
                and cancer(row, "True")
                and "compound|zx17" in agents[row["row_id"]]
            ),
        ),
        (
            Filters(modality_group="genetic", lineage="epithelial", setting="in_vivo"),
            lambda row: (
                (row["modality_group"], row["lineage"], row["setting"])
                == ("genetic", "epithelial", "in_vivo")
            ),
        ),
    ]
    everything_words = (
        "cells neurons zx qr factor genea heat microbe ligand omega diet ligq tauk medium geneb"
    )
    everything = store.search_setup_text(everything_words)
    assert {hit.rid for hit in everything} == set(rids.values())
    assert store.select(Filters()) == store.refs(sorted(rids.values()))
    selected: dict[Filters, set[int]] = {}
    for filters, wanted in cases:
        expected = {rids[row["row_id"]] for row in rows if wanted(row)}
        assert expected and len(expected) < len(rows), f"{filters} must select some records and not all"
        selected[filters] = expected
        assert {ref.rid for ref in store.select(filters)} == expected, filters
        assert [ref.rid for ref in store.select(filters)] == sorted(expected), filters
        hits = store.search_setup_text(everything_words, filters)
        assert [hit.rid for hit in hits] == [hit.rid for hit in everything if hit.rid in expected], filters
        assert [ref.rid for ref in store.match_setup_text(everything_words, filters, mode="any")] == sorted(
            expected
        ), filters
        outcome_hits = store.search_outcome_text("marker", filters)
        with_marker = {rids[row["row_id"]] for row in rows if wanted(row) and "marker" in outcome_of(row)}
        assert {hit.rid for hit in outcome_hits} == with_marker, filters
    # Two columns that hold the same kind of value select different records.
    assert len(set(map(frozenset, selected.values()))) == len(cases)
    for filters in (Filters(lineage="no such lineage"), Filters(modality_group="chemical + genetic")):
        assert store.select(filters) == [] == store.search_setup_text(everything_words, filters)
    assert {ref.rid for ref in store.select(Filters(context_key="hs|T cell|delta t cell|normal"))} == {
        rids[row["row_id"]] for row in rows if row["lineage"] == "T cell"
    }


def test_model_written_query_syntax_is_never_executed(atlas_mini_store):
    for query in HOSTILE_QUERIES:
        for hit in atlas_mini_store.search_setup_text(query):
            assert 1 <= hit.rid <= MINI_COUNTS["records"]
        atlas_mini_store.search_outcome_text(query)
        atlas_mini_store.search_outcome_text(query, mode="all")
        every = atlas_mini_store.search_setup_text(query, mode="all")
        assert {hit.rid for hit in every} <= {hit.rid for hit in atlas_mini_store.search_setup_text(query)}
        assert [ref.rid for ref in atlas_mini_store.match_setup_text(query)] == sorted(
            hit.rid for hit in every
        )
        for mode in ("any", "all"):
            expression = fts_query(query, mode)
            if expression is not None:
                # Nothing but quoted strings, brackets and the two joining words.
                assert (
                    re.sub(r'"[^"]*"', "", expression).replace("AND", "").replace("OR", "").strip("() ") == ""
                )
                assert len(re.findall(r'"[^"]*"', expression)) <= MAX_QUERY_TOKENS
        for match in ("exact", "squashed", "prefix", "token"):
            atlas_mini_store.alias_lookup(query, match)
    # A column filter or a wildcard is only words: "delta" and "quorvex" are searched in the setup text.
    assert atlas_mini_store.search_setup_text("delta:quorvex") == atlas_mini_store.search_setup_text(
        "delta quorvex"
    )
    assert atlas_mini_store.search_setup_text("quorv*") == []
    assert len(raw(atlas_mini_store.path.parent).execute("SELECT 1 FROM record").fetchall()) == 60


def test_query_tokens_and_fts_query():
    assert query_tokens("ZX-17 in the ALPHA-1 cells, zx-17!") == ["zx", "17", "alpha", "1", "cells"]
    assert query_tokens("of the") == ["of", "the"]  # nothing but stopwords: keep them
    assert query_tokens("IFN-γ_high") == ["ifn", "γ", "high"]
    assert len(query_tokens(" ".join(f"w{i}" for i in range(200)))) == MAX_QUERY_TOKENS
    assert fts_query('a "b" OR c* NOT near') == '"b" OR "c" OR "not" OR "near"'
    assert fts_query("b c", "all") == '"b" AND "c"'
    assert fts_query(" .. ") is None and fts_query(" .. ", "all") is None
    assert squash("MDA-MB-231 (β)") == "mdamb231β"


def test_a_stopword_written_in_capitals_is_a_name():
    assert query_tokens("WAS knockout") == ["was", "knockout"]
    assert query_tokens("was knockout") == ["knockout"]
    assert query_tokens("Was knockout") == ["knockout"]
    assert query_tokens("BE(2)-C cells") == ["be", "2", "c", "cells"]
    assert query_tokens("vitamin A in BY cells") == ["vitamin", "a", "by", "cells"]
    assert query_tokens("the was WAS") == ["was"]  # written both ways: it is kept
    # Not the two search operators, and not a one-letter word that opens the query.
    assert query_tokens("TNF AND IL6 OR IFNG") == ["tnf", "il6", "ifng"]
    assert query_tokens("A kinase inhibitor") == ["kinase", "inhibitor"]
    assert query_tokens("AND OR") == ["and", "or"]  # nothing else is left
    # Without the stoplist every word stays, in order.
    assert query_tokens("vitamin a in the was", stopwords=False) == ["vitamin", "a", "in", "the", "was"]
    assert query_tokens("ZX-17 in cells") == query_tokens("ZX-17 in cells", stopwords=True)
    assert all(word == word.lower() and word.isalpha() for word in STOPWORDS)
    assert fts_query("the WAS gene", stopwords=False, variants=False) == '"the" OR "was" OR "gene"'


def test_a_search_finds_a_name_that_is_a_stopword():
    store = quirks_store()
    by_name = {hit.rid for hit in store.search_setup_text("WAS knockout")}
    by_word = {hit.rid for hit in store.search_setup_text("was knockout")}
    assert by_name - by_word == {QUIRKS_RID_NO_NORM}  # "(WAS-null line)" and no "knockout"
    assert by_word == {hit.rid for hit in store.search_setup_text("knockout")} and len(by_word) > 5
    assert [hit.rid for hit in store.search_setup_text("WAS", mode="all")] == [QUIRKS_RID_NO_NORM]
    assert [hit.rid for hit in store.search_setup_text("was")] == [QUIRKS_RID_NO_NORM]  # nothing else left


def test_a_name_lookup_by_words_keeps_every_word():
    """ "relay A" and "relay B" are two names. With a stoplist the lookup would be for "relay" alone."""
    store = quirks_store()
    assert {a.name for a in store.alias_lookup("relay A", "token")} == {"relay A", "anti-relay A"}
    assert {a.name for a in store.alias_lookup("relay a", "token")} == {"relay A", "anti-relay A"}
    assert {a.name for a in store.alias_lookup("relay", "token")} == {
        "relay A",
        "relay B",
        "anti-relay A",
        "anti-relay B",
        "Q relay ligand (long form, type 2)",
        "anti-Q relay ligand (long form, type 2)",
    }
    assert store.alias_lookup("the relay", "token") == []
    # And no other spellings: a name lookup by words is for the words as written.
    assert store.alias_lookup("LQG", "token", key_type="perturbagen")[0].name == "LQG"
    assert [a.name for a in store.alias_lookup("LQ gamma", "token")] == []


def test_a_name_in_several_words_is_also_searched_as_a_phrase_and_as_one_word():
    assert fts_query("IL-2") == '"il" OR "2" OR "il 2" OR "il2"'
    assert fts_query("MDA-MB-231 cells") == (
        '"mda" OR "mb" OR "231" OR "cells" OR "mda mb 231" OR "mdamb231"'
    )
    # A word of letters then digits (or digits then letters) may be written in two.
    assert fts_query("PD1 blockade") == '"pd1" OR "blockade" OR "pd 1"'
    assert fts_query("5FU") == '"5fu" OR "5 fu"'
    assert fts_query("m3 h3k27ac 2026") == '"m3" OR "h3k27ac" OR "2026"'
    # The words stay; the other spellings come after all of them and are given once.
    assert fts_query("zx-17 ZX-17 zx17") == '"zx" OR "17" OR "zx17" OR "zx 17"'
    # A piece of five words or more is only its words; one word has no phrase.
    assert fts_query("a-b-c-d-e") == '"b" OR "c" OR "d" OR "e"'
    assert fts_query("in-vitro kinase") == '"vitro" OR "kinase" OR "in vitro" OR "invitro"'
    # All words: the one-word spelling stands for the piece, another spelling of a word for the word.
    assert fts_query("IL-2", "all") == '(("il" AND "2") OR "il2")'
    assert fts_query("PD1 blockade", "all") == '("pd1" OR "pd 1") AND "blockade"'
    assert fts_query("in-vitro kinase", "all") == '"vitro" AND "kinase"'
    assert fts_query("ZX-17 zx-17 cells", "all") == '(("zx" AND "17") OR "zx17") AND "cells"'
    # Without the other spellings: the words alone, as a name lookup by words needs them.
    assert fts_query("IL-2 PD1", "all", variants=False) == '"il" AND "2" AND "pd1"'
    assert fts_query("IL-2 PD1", variants=False) == '"il" OR "2" OR "pd1"'


def test_a_greek_letter_and_its_name_search_for_each_other():
    assert (
        fts_query("TNF-alpha") == '"tnf" OR "alpha" OR "α" OR "tnf alpha" OR "tnfalpha" OR "tnf α" OR "tnfα"'
    )
    assert fts_query("TNF-α") == '"tnf" OR "α" OR "alpha" OR "tnf α" OR "tnfα" OR "tnf alpha" OR "tnfalpha"'
    assert fts_query("IFNγ") == '"ifnγ" OR "ifngamma" OR "ifn gamma" OR "ifn γ"'
    assert fts_query("ifngamma") == '"ifngamma" OR "ifnγ" OR "ifn γ" OR "ifn gamma"'
    assert fts_query("delta") == '"delta" OR "δ"'
    # Two letters in a row, as in the name of a T-cell subset.
    assert fts_query("γδ T cells") == '"γδ" OR "t" OR "cells" OR "gammadelta" OR "gamma delta"'
    assert fts_query("gammadelta") == '"gammadelta" OR "γδ" OR "gamma delta"'
    assert fts_query("gamma-delta") == (
        '"gamma" OR "delta" OR "γ" OR "δ" OR "gamma delta" OR "gammadelta" OR "γ δ" OR "γδ"'
    )
    assert fts_query("TGF-beta", "all") == '(("tgf" AND ("beta" OR "β")) OR "tgfbeta" OR "tgfβ")'
    # Not a word that only contains a letter name, nor one that starts with it.
    assert fts_query("alphabet betaine gammas") == '"alphabet" OR "betaine" OR "gammas"'


def test_other_spellings_find_records_and_rank_the_name_first(atlas_mini_store):
    zx17 = {ref.rid for ref in atlas_mini_store.refs_by_key("perturbagen", "compound|zx17")}
    ligand = {ref.rid for ref in atlas_mini_store.refs_by_key("perturbagen", "other|ligand l4-β")}

    def rids(query: str, mode: str = "any") -> list[int]:
        return [hit.rid for hit in atlas_mini_store.search_setup_text(query, mode=mode)]

    # One word for a name the text writes in two ("ZX-17"), and the other way round ("ZX17 mesylate").
    # (Three more records hold "ZX-17" in their state text only.)
    assert set(rids("ZX17")) == set(rids("ZX17", "all")) == set(rids("ZX-17", "all")) == zx17 | {5, 6, 7}
    assert len(zx17) == 16
    assert RID_REPEATED_PERTURBAGEN in rids("zx-17 mesylate", "all")
    assert rids("ZX17-mesylate", "all") == [RID_REPEATED_PERTURBAGEN]
    # The spelled-out letter finds the text that writes the letter, and the letter the word "delta".
    assert set(rids("L4-beta", "all")) == ligand == {20, 21, 23, 51}
    assert rids("ligand L4-beta")[:4] == rids("ligand L4-β")[:4] and set(rids("ligand L4-beta")[:4]) == ligand
    assert set(rids("δ T cells", "all")) == set(rids("delta T cells", "all")) != set()
    # Words next to each other rank above the same words apart: only R2 gives ZX-17 "at 10 uM".
    assert rids("10-uM")[0] == RID_REPEATED_PERTURBAGEN
    assert set(rids("2-h")[:3]) == {8, 42, 48}  # "for 2 h"
    assert rids("10-uM") != rids("10 uM") and set(rids("10-uM")) == set(rids("10 uM"))


def test_joined_spellings():
    assert joined_spellings("MDA-MB-231") == ["mdamb", "mdamb231", "mb231"]
    assert joined_spellings("grown as MDA-MB-231 xenografts (PD-L1 high), IL-2.") == [
        *("mdamb", "mdamb231", "mb231"),
        "pdl1",
        "il2",
    ]
    assert joined_spellings("anti-PD-L1,") == ["antipd", "antipdl1", "pdl1"]
    assert joined_spellings("C57BL/6 and BALB/c mice") == ["c57bl6", "balbc"]
    assert joined_spellings("BE(2)-C") == ["be2", "be2c", "2c"]
    assert joined_spellings("IFN-γ_high TNF-α") == ["ifnγ", "ifnγhigh", "γhigh", "tnfα"]
    assert joined_spellings("Wild-Type, wild-type; up-regulated") == ["wildtype", "upregulated"]  # each once
    # At most four parts in one spelling, however long the run.
    assert joined_spellings("a-b-c-d-e") == ["ab", "abc", "abcd", "bc", "bcd", "bcde", "cd", "cde", "de"]
    # Words apart, and a word with marks around it, have none; nor has a number.
    for plain in ("", "plain words only", "(IL2), 'cells'. -- 5%", "1.5 and 10-20% of 2,000", "p<0.05"[2:]):
        assert joined_spellings(plain) == [], plain
    assert joined_spellings("0.5 uM for 3-fold; p<0.05 at 1,25-dihydroxy") == [
        "3fold",
        *("p0", "p005"),
        *("125dihydroxy", "25dihydroxy"),
    ]
    # A name is one piece: its blanks join too.
    assert joined_spellings("HEK 293T") == []
    assert joined_spellings("HEK 293T", name=True) == ["hek293t"]
    assert joined_spellings("RAW 264.7", name=True) == ["raw264", "raw2647"]
    assert joined_spellings("MIA PaCa-2", name=True) == ["miapaca", "miapaca2", "paca2"]
    assert joined_spellings("MIA PaCa-2") == ["paca2"]
    assert joined_spellings("HeLa", name=True) == [] == joined_spellings("", name=True)
    # A digit written small is a digit: the "410⁶" of "4×10⁶" has no letter.
    assert joined_spellings("4×10⁶ cells at 5x10⁶/mL") == ["5x10⁶ml"]
    # The other code of this file reads every one of these the same way.
    for text in ("grown as MDA-MB-231 xenografts (PD-L1 high), IL-2.", "a-b-c-d-e", "1,25(OH)2-D3 x_y"):
        assert set(joined_spellings(text)) == one_word_spellings(text)
        assert set(joined_spellings(text, name=True)) == one_word_spellings(text, whole_name=True)


def test_a_name_written_in_parts_is_found_by_its_one_word_spelling(atlas_mini_store):
    """The finding: "MDAMB231" found none of the records written "MDA-MB-231"."""

    def setup(query: str, mode: str = "any") -> list[int]:
        return sorted(hit.rid for hit in atlas_mini_store.search_setup_text(query, mode=mode))

    def outcome(query: str, mode: str = "any") -> list[int]:
        return sorted(hit.rid for hit in atlas_mini_store.search_outcome_text(query, mode=mode))

    for spelling, rids in ONE_WORD_SETUP.items():
        assert setup(spelling) == setup(spelling.upper()) == setup(spelling, "all") == list(rids), spelling
        assert [ref.rid for ref in atlas_mini_store.match_setup_text(spelling)] == list(rids), spelling
    for spelling, rids in ONE_WORD_OUTCOME.items():
        assert outcome(spelling) == outcome(spelling.lower()) == outcome(spelling, "all") == list(rids), (
            spelling
        )
    # What the query side already did still holds: the name in parts finds the same records and more.
    assert set(setup("GENEA-null", "all")) == set(ONE_WORD_SETUP["GENEAnull"])
    assert set(setup("GENEA-null")) > set(ONE_WORD_SETUP["GENEAnull"])
    top = [hit.rid for hit in atlas_mini_store.search_setup_text("GENEA-null", limit=3)]
    assert sorted(top) == list(ONE_WORD_SETUP["GENEAnull"]), "the records that hold the name rank first"
    # Word forms: the spelling is stemmed like any word ("knock-ins" is not in the text, "knockins" finds it).
    assert setup("knockins") == list(ONE_WORD_SETUP["knockin"])
    assert setup("GENEAnull knockin", "all") == [] and setup("GENEAnull knockin") == [26, 45, 46, 47, 48]
    # Each table holds the spellings of its own text: nothing of an outcome is findable in the setup.
    assert setup("reentry") == [] == setup("K2primed") and outcome("knockin") == []
    # A number is never joined: "1.2-fold" is no "12", only "12-fold" and "at 12 weeks" are.
    assert 20 not in outcome("12") and outcome("12") == [22, 31, 33]
    assert outcome("12fold") == [20, 22]
    assert atlas_mini_store.outcomes([20])[20].delta.startswith("expansion 1.2-fold")


def test_a_cell_line_is_found_by_its_name_as_one_word_and_by_its_key():
    store = quirks_store()

    def setup(query: str) -> list[int]:
        return sorted(hit.rid for hit in store.search_setup_text(query))

    rho = sorted(ref.rid for eid in (21, 23) for ref in store.refs_of_experiment(eid))
    # The line's name is "RS-9;11, subline Yarrow"; its key, as a card shows it, is RS911.
    assert setup("RS911") == setup("rs911") == rho
    named = [rid for rid in rho if rid != QUIRKS_RID_KEY_ONLY_SPELLING]  # that row names no line
    assert setup("sublineYarrow") == named, "the blanks of a cell-line name join"
    assert setup("RS-9;11") == setup("RS 9 11") and set(rho) <= set(setup("RS-9;11"))
    assert sorted(ref.rid for ref in store.refs_by_key("context", "RS911")) != rho  # R61 has another key
    # A perturbagen name and a cell type are text: their blanks do not join, what else they write in
    # parts does ("tau micro-endothelial cell", "TAUK zymphor salt", "ANTI-LIGQ").
    assert setup("rhomyoblast") == [] and setup("myoblast") == rho
    tau = sorted(ref.rid for eid in (22, 24) for ref in store.refs_of_experiment(eid))
    assert setup("microendothelial") == tau == [62, 65, 68, 69] and setup("taumicro") == []
    assert setup("antiLIGQ") == sorted(
        ref.rid for ref in store.refs_by_key("perturbagen", "biologic|ANTI-LIGQ")
    )
    assert setup("ligandQ") == [] == setup("TAUKzymphor") and setup("zymphor") == [QUIRKS_RID_NAME_ONLY_WORD]
    # A key no text of the record spells is findable all the same: the keys are in the hidden column.
    record = store.record(QUIRKS_RID_KEY_ONLY_SPELLING)
    assert record.cell_line_keys == ("RS911", QUIRKS_KEY_ONLY_SPELLING) and record.cell_line_key is None
    assert "VEGA Lyr-2" in record.pert_text
    assert setup(QUIRKS_KEY_ONLY_SPELLING) == setup("vegalyr2") == [QUIRKS_RID_KEY_ONLY_SPELLING]
    assert setup("lyr2") == [QUIRKS_RID_KEY_ONLY_SPELLING] and setup("vegalyr") == []
    assert store.search_outcome_text(QUIRKS_KEY_ONLY_SPELLING) == []
    # Mini: the two keys of the record that names two lines, and a line known from the text scan only.
    mini = mini_store()
    assert RID_MIXED_LINES in {hit.rid for hit in mini.search_setup_text("BETA2", mode="all")}
    assert {34, 35, 36} <= {hit.rid for hit in mini.search_setup_text("beta2", mode="all")}


def test_words_and_other_spellings_together_stay_under_the_term_limit():
    many = " ".join(f"ab{i}-cd{i}" for i in range(40))  # 80 words, each with other spellings
    for mode in ("any", "all"):
        terms = re.findall(r'"([^"]*)"', fts_query(many, mode))
        assert len(terms) <= MAX_QUERY_TOKENS, mode
        assert [term for term in terms if " " not in term][:MAX_QUERY_TOKENS] == terms, (
            "no room left: words only"
        )
    some = " ".join(f"ab{i}-cd{i}" for i in range(20))  # 40 words: room for 8 other spellings
    terms = re.findall(r'"([^"]*)"', fts_query(some))
    assert len(terms) == MAX_QUERY_TOKENS
    assert terms[:40] == query_tokens(some) and terms[40:42] == ["ab 0", "cd 0"]


def test_match_setup_text_is_the_search_without_the_ranking(atlas_mini_store):
    for query in (
        "knockout xenografts",
        "ZX-17 in ALPHA-1 cells",
        "L4-beta",
        "marker",
        "nosuchword",
        "",
        "?!",
    ):
        for mode in ("any", "all"):
            hits = atlas_mini_store.search_setup_text(query, mode=mode)
            refs = atlas_mini_store.match_setup_text(query, mode=mode)
            assert refs == sorted(Ref(hit.rid, hit.eid, hit.pid) for hit in hits), (query, mode)
            assert all(type(ref) is Ref for ref in refs)
    assert [ref.rid for ref in atlas_mini_store.match_setup_text("knockout xenografts")] == [
        35,
        36,
    ]  # all words
    in_vivo = atlas_mini_store.match_setup_text("ZX-17 knockout", Filters(setting="in_vivo"))
    assert [ref.rid for ref in in_vivo] == [36]
    assert atlas_mini_store.match_setup_text("quorvex") == []  # an outcome word: the setup text only


# --- the store ------------------------------------------------------------------------------------


def test_store_opens_a_folder_or_a_file_and_is_cached_per_process(tmp_path):
    index = build_mini_index(tmp_path / "own")
    first = AtlasStore.open(index)
    assert AtlasStore.open(index / SQLITE_NAME) is first
    assert AtlasStore.open(str(index)) is first
    assert first.path == (index / SQLITE_NAME).resolve()
    assert AtlasStore(index) is not first  # the constructor is not cached
    first.close()
    assert first.record(1).rid == 1  # a closed store reconnects when it is used again
    reopened = AtlasStore.open(index)
    assert reopened is not first
    reopened.close()
    first.close()
    with pytest.raises(FileNotFoundError, match="atlas.build"):
        AtlasStore(tmp_path / "nowhere")


def test_helper_functions_and_fixtures_share_one_build(atlas_mini_index):
    assert atlas_mini_index == mini_index()
    assert mini_store() is mini_store()
    assert mini_store().path == (mini_index() / SQLITE_NAME).resolve()
    assert mini_store().counts()["records"] == MINI_COUNTS["records"]


def test_store_refuses_another_schema_version(atlas_mini_index, tmp_path):
    shutil.copytree(atlas_mini_index, tmp_path / "other")
    connection = raw(tmp_path / "other")
    connection.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
    connection.commit()
    connection.close()
    with pytest.raises(ValueError, match="schema version '2', this code reads version '3'"):
        AtlasStore(tmp_path / "other")


def test_store_cannot_write(atlas_mini_store):
    connection = atlas_mini_store._connection()
    for statement in (
        "DELETE FROM record",
        "UPDATE outcome SET delta = ''",
        "INSERT INTO meta VALUES ('k', 'v')",
        "CREATE TABLE scratch(x)",
    ):
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute(statement)
    assert len(atlas_mini_store.records(ALL_RIDS)) == MINI_COUNTS["records"]


def test_store_gives_each_thread_its_own_connection(atlas_mini_store):
    expected = [hit.rid for hit in atlas_mini_store.search_setup_text("zx 17 alpha")]

    def work(_: int) -> tuple[int, list[int]]:
        rids = [hit.rid for hit in atlas_mini_store.search_setup_text("zx 17 alpha")]
        return id(atlas_mini_store._connection()), rids

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(work, range(40)))
    assert all(rids == expected for _, rids in results)
    connections = {connection for connection, _ in results}
    assert id(atlas_mini_store._connection()) not in connections
    assert len(atlas_mini_store._connections) == len(connections) + 1


def test_only_the_outcome_readers_read_the_outcome_tables(atlas_mini_store):
    touched: set[str] = set()

    def watch(action: int, table: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_READ and table:
            touched.add(table)
        return sqlite3.SQLITE_OK

    atlas_mini_store._connection().set_authorizer(watch)
    setup_calls = {
        "meta": (),
        "counts": (),
        "papers": (),
        "paper": (1,),
        "experiments": ([1, 2],),
        "experiment": (1,),
        "experiments_of_paper": (1,),
        "records": (ALL_RIDS,),
        "record": (1,),
        "refs": (ALL_RIDS,),
        "refs_of_experiment": (1,),
        "refs_of_papers": ([1, 2],),
        "rids_of_row_ids": ([row_id(1, 0)],),
        "perturbagens": (ALL_RIDS,),
        "refs_by_key": ("perturbagen", "compound|zx17"),
        "select": (Filters(perturbagen_key="compound|zx17", is_cancer=True),),
        "distinct_values": ("lineage",),
        "alias_lookup": ("factor f9", "token"),
        "aliases_of_key": ("cell_line", "BETA2"),
        "search_setup_text": ("marker quorvex zx-17", Filters(setting="in_vitro")),
        "match_setup_text": ("marker quorvex zx-17", Filters(setting="in_vitro")),
    }
    outcome_calls = {
        "outcomes": ([1, 2],),
        "search_outcome_text": ("marker quorvex",),
        "outcome_word_counts": (["marker", "quorvex"],),
        "end_links": ([1, 2],),
        "end_state_eids": (),
    }
    public = {
        name
        for name, member in inspect.getmembers(AtlasStore, inspect.isfunction)
        if not name.startswith("_") and name not in ("open", "close")
    }
    assert public == set(setup_calls) | set(outcome_calls), "a new store method needs a line in this test"
    for name, arguments in setup_calls.items():
        getattr(atlas_mini_store, name)(*arguments)
    for match in ("exact", "squashed", "prefix", "token"):
        atlas_mini_store.alias_lookup("BRX-gamma", match)
    atlas_mini_store.match_setup_text("zx17 L4-beta", mode="any")
    for spelling in (*ONE_WORD_SETUP, *ONE_WORD_OUTCOME):  # the hidden column of the setup table
        atlas_mini_store.search_setup_text(spelling, mode="all")
    assert touched and not {table for table in touched if "outcome" in table}
    for name, arguments in outcome_calls.items():
        touched.clear()
        assert getattr(atlas_mini_store, name)(*arguments)
        assert {table for table in touched if "outcome" in table}, name
