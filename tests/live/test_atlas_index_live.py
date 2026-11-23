"""Live checks of the real atlas index (outputs/atlas/p2c_v2_r3) against the p2c_v2 source files on /lfs.

Calls no model. Skipped when the index has not been built on this machine:

    uv run python -m p2c_task_re.atlas.build --sources configs/atlas/sources/p2c_v2.yaml \\
        --out outputs/atlas/p2c_v2_r3
    uv run pytest -m live tests/live/test_atlas_index_live.py
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from p2c_task_re.atlas import SCHEMA_VERSION
from p2c_task_re.atlas.build import DOI_DATE_NOTE, index_id_of, load_sources
from p2c_task_re.atlas.store import AtlasStore, Filters, index_file, read_manifest

pytestmark = pytest.mark.live

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX = REPO_ROOT / "outputs" / "atlas" / "p2c_v2_r3"
# Schema version 2: no `joined` column in the text tables, no HGNC alias names and previous names.
PREVIOUS = REPO_ROOT / "outputs" / "atlas" / "p2c_v2_r2"
SOURCES = REPO_ROOT / "configs" / "atlas" / "sources" / "p2c_v2.yaml"
COUNTS = {"records": 44523, "experiments": 14994, "papers": 3445}
ALIASES = {"atlas": 14838, "hgnc": 27348}
HGNC_ROWS_BEFORE = 18413  # from the three HGNC columns the previous build read


@pytest.fixture(scope="module")
def store() -> Iterator[AtlasStore]:
    if not index_file(INDEX).is_file():
        pytest.skip(f"no index at {INDEX}; build it first (see this file's docstring)")
    store = AtlasStore(INDEX)
    yield store
    store.close()


def read_only(index: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{index_file(index)}?mode=ro&immutable=1", uri=True)


def test_real_index_has_the_expected_counts(store):
    manifest = read_manifest(INDEX)
    assert manifest["schema_version"] == SCHEMA_VERSION == store.meta()["schema_version"]
    assert {name: manifest["counts"][name] for name in COUNTS} == COUNTS
    assert {name: store.counts()[name] for name in COUNTS} == COUNTS
    assert store.index_id == manifest["index_id"]
    assert len(store.papers()) == COUNTS["papers"]
    assert len(store.select(Filters())) == COUNTS["records"]
    assert len(store.outcomes(range(1, COUNTS["records"] + 1))) == COUNTS["records"]
    assert manifest["counts"]["aliases"] == sum(ALIASES.values())
    by_source = dict(read_only(INDEX).execute("SELECT source, count(*) FROM alias GROUP BY source"))
    assert by_source == ALIASES


def test_real_index_was_built_from_the_current_source_files(store):
    sources = load_sources(SOURCES)
    assert sources.hgnc is not None, "the sources name the HGNC file"
    index_id, files = index_id_of(sources.files())
    assert index_id == store.index_id, "the source files changed since the index was built: rebuild"
    assert files == read_manifest(INDEX)["sources"]
    assert list(files)[-1] == "hgnc"


def test_real_index_handled_the_known_source_quirks(store):
    notes = read_manifest(INDEX)["source_notes"]
    assert notes["repeated_perturbagen_rows_dropped"] == 291
    assert notes["records_without_perturbagen"] == 62
    assert notes["papers_without_doi_date"] == 45
    assert notes["state_keys_with_extra_colons"] == 6  # 6 keys, on 42 records
    assert notes["records_ending_in_their_start_state"] == 18210
    assert notes["records_leading_to_another_experiment"] == 7333
    assert notes["papers_with_changing_doi_title_or_source"] == 0
    assert "records_without_norm_row" not in notes and "records_without_trajectory_row" not in notes
    assert notes["alias_rows_from_hgnc"] == ALIASES["hgnc"]
    assert notes["keys_with_hgnc_names"] == 4598
    assert notes["doi_date"] == DOI_DATE_NOTE
    prefixes = {paper.doi.split("/")[0] for paper in store.papers()}
    assert prefixes == {"10.1101", "10.64898"}
    dated = [paper for paper in store.papers() if paper.doi_date]
    assert len(dated) == COUNTS["papers"] - 45
    assert all(paper.doi_suffix.startswith(paper.doi_date.replace("-", ".")) for paper in dated)


def test_real_index_keeps_every_row_of_the_previous_build(store):
    """Version 3 of the schema adds a column to the two text tables and alias rows from two more HGNC
    columns; no paper, experiment, record, outcome, perturbagen or earlier name moved."""
    if not index_file(PREVIOUS).is_file():
        pytest.skip(f"no previous index at {PREVIOUS}")
    before, after = read_only(PREVIOUS), read_only(INDEX)
    for table in ("paper", "experiment", "record", "outcome"):
        rows = f"SELECT * FROM {table} ORDER BY 1"
        assert before.execute(rows).fetchall() == after.execute(rows).fetchall(), table
    rows = "SELECT * FROM perturbagen ORDER BY rowid"
    assert before.execute(rows).fetchall() == after.execute(rows).fetchall()
    columns = "name_lc, name_sq, key, key_type, kind, action, name, n_records, n_papers, name_records, source"
    atlas_names = f"SELECT aid, {columns} FROM alias WHERE source = 'atlas' ORDER BY aid"
    old = before.execute(atlas_names).fetchall()
    assert old == after.execute(atlas_names).fetchall() and len(old) == ALIASES["atlas"]
    assert after.execute("SELECT min(aid) FROM alias WHERE source = 'hgnc'").fetchone()[0] == len(old) + 1
    # Every HGNC name of the previous build is still there, in the same order; the new ones are added.
    hgnc_names = f"SELECT {columns} FROM alias WHERE source = 'hgnc' ORDER BY aid"
    old, new = before.execute(hgnc_names).fetchall(), after.execute(hgnc_names).fetchall()
    assert (len(old), len(new)) == (HGNC_ROWS_BEFORE, ALIASES["hgnc"])
    kept = set(old)
    assert [row for row in new if row in kept] == old
    assert all(row[9] == 0 for row in new), "no record wrote an HGNC name"
    for table, added in (("fts_setup", "joined"), ("fts_outcome", "joined")):
        was = [row[1] for row in before.execute(f"PRAGMA table_info({table})")]
        now = [row[1] for row in after.execute(f"PRAGMA table_info({table})")]
        assert now == [*was, added], table


def test_real_index_finds_a_name_by_its_one_word_spelling(store):
    """The finding behind the `joined` column: "MDAMB231", the form a card shows as context_key, found
    none of the records written "MDA-MB-231"."""
    connection = read_only(INDEX)

    def written(table: str, phrase: str) -> set[int]:
        rows = connection.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (f'"{phrase}"',))
        return {row[0] for row in rows}

    for one_word, phrase, at_least in (
        ("MDAMB231", "mda mb 231", 800),
        ("C57BL6", "c57bl 6", 4000),
        ("NIH3T3", "nih 3t3", 60),
        ("wildtype", "wild type", 2000),
    ):
        found = {hit.rid for hit in store.search_setup_text(one_word)}
        in_parts = written("fts_setup", phrase)
        assert len(in_parts) >= at_least and len(in_parts - found) <= 0.05 * len(in_parts), one_word
        assert {ref.rid for ref in store.match_setup_text(one_word)} == found, one_word
    # Every record that carries a cell-line key is found by the key as a search word.
    for key in ("MDAMB231", "HEK293T", "RAW2647", "MIAPACA2", "U87MG", "HCT116"):
        found = {hit.rid for hit in store.search_setup_text(key, mode="all")}
        keyed = {ref.rid for ref in store.refs_by_key("cell_line", key)}
        assert len(keyed) > 50 and keyed <= found, key
    # Outcome text: a marker name asked for in one word.
    for one_word, phrase, at_least in (
        ("PDL1", "pd l1", 450),
        ("HLADR", "hla dr", 250),
        ("Ecadherin", "e cadherin", 450),
        ("upregulated", "up regulated", 250),
    ):
        found = {hit.rid for hit in store.search_outcome_text(one_word)}
        in_parts = written("fts_outcome", phrase)
        assert len(in_parts) >= at_least and in_parts <= found, one_word
    # A number is no one-word spelling. The setup column holds the cell-line keys too, and a few keys
    # are numbers ("5637"); in the outcome column one text gives a stem of digits ("19.5%/s").
    spellings = "CREATE VIRTUAL TABLE temp.{0} USING fts5vocab('main', '{0}', 'col')"
    numbers = {}
    for table in ("fts_setup", "fts_outcome"):
        connection.execute(spellings.format(table))
        terms = [row[0] for row in connection.execute(f"SELECT term FROM temp.{table} WHERE col = 'joined'")]
        assert len(terms) > 50_000, table
        numbers[table] = {term for term in terms if term.isdigit()}
    keys = connection.execute("SELECT DISTINCT cell_line_keys FROM record WHERE cell_line_keys != ''")
    assert numbers["fts_setup"] <= {key for (joined,) in keys for key in joined.split(";")}
    assert len(numbers["fts_outcome"]) <= 3


def test_real_index_counts_outcome_words(store):
    words = ["cells", "expression", "increased", "marker", "il", "6", "pdl1", "mrna", "nosuchword"]
    started = time.perf_counter()
    counts = store.outcome_word_counts(words)
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5, f"nine first counts took {elapsed * 1000:.0f} ms"
    assert counts["cells"] > 30_000 > counts["increased"] > counts["expression"] > counts["marker"] > 1000
    assert 400 < counts["pdl1"] < 1000 and counts["nosuchword"] == 0
    for word in ("cells", "marker", "il", "6", "mrna"):  # words the search adds no other spelling to
        assert counts[word] == len(store.search_outcome_text(word, mode="all")), word
    started = time.perf_counter()
    for _ in range(100):
        assert store.outcome_word_counts(words) == counts
    assert time.perf_counter() - started < 0.1, "a count is kept after the first call"


def test_real_index_resolves_textbook_names_of_common_agents(store):
    """Generic names of well-known proteins, as a textbook writes them: none is an atlas name."""

    def first(text: str, match: str) -> tuple[str, str]:
        found = store.alias_lookup(text, match, key_type="perturbagen")
        assert found, (text, match)
        assert [alias.source for alias in found] == sorted(alias.source for alias in found)
        return found[0].key, found[0].source

    assert store.alias_lookup("IFN-γ") == []
    assert first("IFN-γ", "squashed") == ("biologic|IFNG", "atlas")
    assert first("IFN-gamma", "squashed") == ("biologic|IFNG", "atlas")
    assert first("interferon gamma", "exact") == ("biologic|IFNG", "hgnc")
    assert first("TNF-alpha", "exact") == ("biologic|TNF", "hgnc")
    assert first("TNF-α", "squashed") == ("biologic|TNF", "hgnc")
    assert first("IL-1β", "squashed") == ("biologic|IL1B", "atlas")
    assert first("insulin", "exact") == ("biologic|INS", "hgnc")
    assert first("anti-PD-1", "exact") == ("biologic|ANTI-PDCD1", "hgnc")
    assert first("p53", "exact") == ("gene|lof|TP53", "hgnc")
    assert first("tp53", "exact") == ("gene|lof|TP53", "atlas")
    # Names in words, from HGNC's alias_name and prev_name columns.
    assert first("stem cell factor", "exact") == ("biologic|KITLG", "hgnc")
    assert first("steel factor", "exact") == ("biologic|KITLG", "hgnc")
    assert first("fibroblast growth factor 2 (basic)", "exact") == ("biologic|FGF2", "hgnc")
    assert first("factor cell stem", "token") == ("biologic|KITLG", "hgnc")
    # HGNC also files a disorder of the gene there: the atlas's own name for the disorder comes first.
    found = store.alias_lookup("marfan syndrome", key_type="perturbagen")
    assert [(alias.key, alias.source) for alias in found] == [
        ("disease_state|marfan syndrome", "atlas"),
        ("gene|mut|FBN1", "hgnc"),
    ]
    # HGNC lists "HGF" as an alias symbol of IL6, a key with more records than the HGF protein's own: the
    # atlas name still comes first.
    found = store.alias_lookup("HGF", key_type="perturbagen", kind="biologic")
    assert [(alias.key, alias.source) for alias in found] == [
        ("biologic|HGF", "atlas"),
        ("biologic|IL6", "hgnc"),
    ]
    assert found[1].n_records > found[0].n_records
    hgnc_kinds = read_only(INDEX).execute("SELECT DISTINCT kind FROM alias WHERE source = 'hgnc'")
    assert {row[0] for row in hgnc_kinds} == {"gene", "biologic"}
    # A stopword that is a gene symbol is searched when it is written as one.
    assert store.alias_lookup("was")[0].key == "gene|lof|WAS"
    named = {hit.rid for hit in store.search_setup_text("WAS knockout")}
    plain = {hit.rid for hit in store.search_setup_text("was knockout")}
    assert plain < named


def test_real_index_knows_which_experiments_are_end_states(store):
    links = store.end_links(range(1, COUNTS["records"] + 1))
    assert len(links) == 7333
    assert store.end_state_eids() == set(links.values()) and len(store.end_state_eids()) == 3703
    sample = dict(list(links.items())[:200])
    records = {record.rid: record for record in store.records(sample)}
    targets = {experiment.eid: experiment for experiment in store.experiments(set(sample.values()))}
    outcomes = store.outcomes(sample)
    for rid, eid in sample.items():
        assert targets[eid].pid == records[rid].pid and eid != records[rid].eid
        assert outcomes[rid].end_text == targets[eid].state_text


def test_real_index_answers_a_search_quickly(store):
    started = time.perf_counter()
    hits = store.search_setup_text(
        "kinase inhibitor in a human cancer cell line", Filters(species_group="human")
    )
    elapsed = time.perf_counter() - started
    assert len(hits) > 100
    assert elapsed < 5, f"a setup search took {elapsed:.1f} s"
    records = store.records(hit.rid for hit in hits[:8])
    assert {record.species_group for record in records} == {"human"}
    assert store.alias_lookup("tp53")[0].key_type == "perturbagen"

    # A name in several words, with the phrase and the other spellings added, costs about the same.
    started = time.perf_counter()
    named = store.search_setup_text("TNF-alpha stimulation of MDA-MB-231 cells in-vitro")
    every = store.match_setup_text("TNF-alpha stimulation of MDA-MB-231 cells in-vitro")
    elapsed = time.perf_counter() - started
    assert len(named) > 100 and len(every) < len(named)
    assert elapsed < 5, f"a search with names in several words took {elapsed:.1f} s"

    # Counting the records that hold every word is far cheaper than ranking the ones that hold any.
    store.match_setup_text("cytokine stimulation of primary T cells")
    started = time.perf_counter()
    for _ in range(20):
        store.match_setup_text("cytokine stimulation of primary T cells")
        store.end_state_eids()
        for match in ("exact", "squashed", "prefix", "token"):
            store.alias_lookup("IFN-gamma", match)
    elapsed = (time.perf_counter() - started) / 20
    assert elapsed < 0.25, f"a count, the end-state set and four name lookups took {elapsed * 1000:.0f} ms"
