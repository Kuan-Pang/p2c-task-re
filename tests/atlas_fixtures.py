"""The synthetic mini atlas for atlas tests: its source files, an index built from them, and landmarks.

    from atlas_fixtures import RID_NO_PERTURBAGEN, mini_index, mini_store

    def test_something():
        store = mini_store()                 # an AtlasStore over the mini index (shared, read-only)
        assert store.record(RID_NO_PERTURBAGEN).n_perturbagens == 0
        profile_index = mini_index()         # the folder holding atlas.sqlite + manifest.json

The index is built once per process into a temporary folder that is removed at exit. The same two things
as pytest fixtures are `atlas_mini_index` and `atlas_mini_store` (a store of its own, closed after the
test); import them under their `_fixture` names so that a test's parameter does not shadow an import:

    from atlas_fixtures import atlas_mini_index_fixture, atlas_mini_store_fixture  # noqa: F401

    def test_something_else(atlas_mini_store): ...

`tests/fixtures/atlas_mini/` holds the six source files in the real column layout; every cell state,
agent and outcome in them is invented (make_fixture.py there writes them). The index has 8 papers (P1..P8),
20 experiments (E1..E20) and 60 records (R1..R60), ids in source order:

    P1  2025.03.14.000001   E1-E4    R1-R12    ALPHA-1 / BETA-2 lines, ZX-17, QR-5, GENEA
    P2  2025.11.02.000002   E5-E7    R13-R21   ALPHA-1, GAMMA-3 (mouse), delta T cells
    P3  2026.01.20.000003   E8-E10   R22-R29   epsilon macrophages (mouse), delta T cells      10.64898
    P4  2026.02.17.000004   E11-E12  R30-R36   omega-model liver (in vivo), BETA-2 xenografts  10.64898
    P5  000042 (no date)    E13-E14  R37-R42   zeta organoids (species group "other"), GAMMA-3
    P6  2026.03.05.000006   E15-E16  R43-R48   ALPHA-1, GENEA-null ALPHA-1
    P7  2025.06.30.000007   E17-E18  R49-R54   epsilon macrophages, theta neurons
    P8  2026.04.11.000008   E19-E20  R55-R60   BETA-2, theta neurons                           10.64898

The landmarks below name the rows that carry each special case. The sixth file, hgnc.txt, gives the three
genes other names (`HGNC_NAMES`): alias rows with source "hgnc", after the 19 atlas names.

Several texts write a name in parts ("GENEA-null", "knock-in", "re-entry", "K2-primed"). The index also
files such a name under its one-word spelling, in a column of the text tables that no result shows
(`ONE_WORD_SETUP`, `ONE_WORD_OUTCOME`: the spelling -> the records it finds).

A second index, the QUIRKS atlas, is for the tests of the index itself (`quirks_index()`, `quirks_store()`,
`quirks_sources()`): the same 60 records with the same ids, then two more papers written by the same
generator (P9 2026.05.09.000009 E21-E23 R61-R67, P10 E24 R68-R69) with the awkward cases of the real tables
that the mini atlas does without, and the side tables in another row order than triplets.csv. Its source
files are written to a temporary folder, never checked in. Tests of the tools should keep to the mini
atlas: its rows and counts do not move when a quirk is added.
"""

from __future__ import annotations

import atexit
import importlib.util
import shutil
import tempfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

from p2c_task_re.atlas.build import AtlasSources, build_index, load_sources
from p2c_task_re.atlas.store import AtlasStore

MINI_DIR = Path(__file__).resolve().parent / "fixtures" / "atlas_mini"
MINI_SOURCES = MINI_DIR / "sources.yaml"
MINI_COUNTS = {"papers": 8, "experiments": 20, "records": 60}

# pid -> the DOI suffix, which is what a benchmark task calls its paper_id.
PAPER_SUFFIX = {
    1: "2025.03.14.000001",
    2: "2025.11.02.000002",
    3: "2026.01.20.000003",
    4: "2026.02.17.000004",
    5: "000042",
    6: "2026.03.05.000006",
    7: "2025.06.30.000007",
    8: "2026.04.11.000008",
}
PID_UNDATED = 5  # old-style DOI: doi_date is None
PIDS_2026 = (3, 4, 6, 8)

RID_SAME_END = 1  # ends in the state it started from: the outcome is only in delta
RID_REPEATED_PERTURBAGEN = 2  # two source rows ("ZX-17", "ZX17 mesylate") for one key: one perturbagen row
RID_NO_PERTURBAGEN = 4  # also R54
RID_MIXED_LINES = 12  # names two cell lines: cell_line_key None, cell_line_keys (ALPHA1, BETA2)
EID_EXTRA_COLONS = 3  # its state_key holds a colon inside the state name
EID_MIXED_CONTEXT = 4  # R10, R11 have context_key BETA2, R12 a primary-cell key
EID_TEXT_SCAN_LINE = 12  # cell_line_key BETA2 on its records, but no cell_line name

# record -> the experiment its end state starts (same paper, another experiment).
CHAINS = {2: 2, 25: 10, 43: 16}

# P1 and P2 share the context ALPHA1 with the perturbagen compound|zx17; P3 and P7 share the epsilon
# macrophage context with pathogen|microbe k2.
SHARED_ZX17_ALPHA1 = {1: (1, 2), 2: (13, 14)}  # pid -> rids
SHARED_K2_MACROPHAGE = {3: (22,), 7: (49, 50)}
# Records that carry the disease_state key (the background model, not the tested agent).
RIDS_DISEASE_BACKGROUND = (24, 30, 31, 32, 33, 60)

# Words found in outcome text only (never in a state, perturbation or context): word -> rid.
OUTCOME_ONLY_WORDS = {"quorvex": 2, "plimsoll": 25}

# Names only hgnc.txt gives a key (alias rows with source "hgnc"), in the order of their rows: the gene's
# symbol when no record uses it as a name, its alias symbols, previous symbols, name, alias names,
# previous names. "KRN7" is a name of GENEA and of GENEC; "BRXG" is what a lookup of "BRX-γ" or
# "BRX-gamma" folds to; the atlas itself knows the GENEC key only as "GENEC V12D". GENEA has a previous
# name ("tessera lattice binder") and GENEB two alias names, one of them the name of a disorder, as HGNC
# files them.
HGNC_NAMES = {
    "gene|lof|GENEA": ("KRN7", "p88", "OLDA1", "kernel assembly protein 7", "tessera lattice binder"),
    "gene|gof|GENEA": ("KRN7", "p88", "OLDA1", "kernel assembly protein 7", "tessera lattice binder"),
    "gene|lof|GENEB": (
        "BRX2",
        "BRXG",
        "branch regulator B",
        "quillon spindle organizer",
        "nodal weave disorder",
    ),
    "gene|mut|GENEC": ("GENEC", "KRN7", "p61", "cascade kinase C"),
}
# The names among them that come from HGNC's alias_name and prev_name columns: name -> its keys.
HGNC_LONG_NAMES = {
    "tessera lattice binder": ("gene|lof|GENEA", "gene|gof|GENEA"),
    "quillon spindle organizer": ("gene|lof|GENEB",),
    "nodal weave disorder": ("gene|lof|GENEB",),
}
MINI_ALIASES = {"atlas": 19, "hgnc": 19}  # alias rows by source

# One-word spellings of names the texts write in parts, which no word and no phrase of the text gives:
# the spelling -> the records whose setup text (or outcome text) holds the name.
ONE_WORD_SETUP = {
    "GENEAnull": (46, 47, 48),  # the state "GENEA-null ALPHA-1 cells" of E16
    "knockin": (26, 45),  # "GENEC V12D knock-in"
    "serumfree": (55, 56, 57),  # E19: "adapted to serum-free medium"
    "ZX17tolerant": (5, 6, 7),  # the state "ZX-17-tolerant ALPHA-1 cells" of E2
}
ONE_WORD_OUTCOME = {
    "GENEAnull": (43, 46, 47, 48),  # R43 ends in that state; R46-R48 start in it and stay
    "reentry": (8, 9),  # "re-entry into cycle", "no re-entry into cycle"
    "K2primed": (22, 49),  # the end state "K2-primed epsilon macrophages"
    "ZX17tolerant": (2, 6),  # R2 ends in that state, R6 stays in it
}

# The quirks atlas: the mini atlas plus P9 and P10 (see the module docstring).
QUIRKS_COUNTS = {"papers": 10, "experiments": 24, "records": 69}
QUIRKS_RID_SPECIES_MINORITY_FIRST = 61  # E21: this row is rat with its own context key, R64 and R67 human
QUIRKS_EID_MINORITY_FIRST = 21  # so E21 is human with context key RS911, not what its first row says
QUIRKS_EID_TIE = 22  # R62 human, R65 mouse, a context key each: the first row's wins
QUIRKS_EID_CHAIN_BACK = 23  # R61 ends in E23 and R66 (of E23) ends in E21
QUIRKS_CHAINS = {**CHAINS, 61: 23, 66: 21}
QUIRKS_RID_END_TEXT_ONLY_WORD = 67  # "vantrome" is in its end-state description and nowhere else
QUIRKS_RID_NAME_ONLY_WORD = 62  # "zymphor" is in a perturbagen name of this record and nowhere else
QUIRKS_RID_NO_TRAJECTORY = 68  # no trajectories row: end_key and end_text are ""
QUIRKS_RID_NO_NORM = 69  # no triplets_norm row: every normalized field is empty
QUIRKS_LINE_NAME = "RS-9;11, subline Yarrow"  # one cell-line name, with ";" and "," in it; key RS911
QUIRKS_LINE_WITHOUT_KEY = "TAU-7"  # named on R62, R65, R68; no key, so no alias
# R64 names a second line its text writes "VEGA Lyr-2": cell_line_keys (RS911, VEGALYR2), no single key.
# No word, phrase or joined part of its text spells "vegalyr2"; only the key does.
QUIRKS_RID_KEY_ONLY_SPELLING = 64
QUIRKS_KEY_ONLY_SPELLING = "VEGALYR2"


def paper_uuid(pid: int) -> str:
    """The source `paper_id` of paper `pid`."""
    return f"00000000-0000-4000-8000-{pid:012d}"


def row_id(pid: int, index: int) -> str:
    """The source `row_id` of the `index`-th record (from 0) of paper `pid`."""
    return f"{paper_uuid(pid)}:{index}"


def mini_sources() -> AtlasSources:
    return load_sources(MINI_SOURCES)


@cache
def fixture_generator() -> ModuleType:
    """tests/fixtures/atlas_mini/make_fixture.py as a module (`render()`, `rows()`, the PAPERS tables)."""
    spec = importlib.util.spec_from_file_location("atlas_mini_make_fixture", MINI_DIR / "make_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_quirks_sources(folder: Path) -> Path:
    """Write the six source files of the quirks atlas and a sources.yaml into the new folder `folder`;
    returns the sources.yaml."""
    folder.mkdir(parents=True)
    for name, text in fixture_generator().render(quirks=True).items():
        (folder / name).write_text(text, encoding="utf-8")
    expect = "".join(f"  {name}: {count}\n" for name, count in QUIRKS_COUNTS.items())
    listed = (
        MINI_SOURCES.read_text(encoding="utf-8").split("expect:")[0].replace("atlas_mini", "atlas_quirks")
    )
    (folder / "sources.yaml").write_text(f"{listed}expect:\n{expect}", encoding="utf-8")
    return folder / "sources.yaml"


@cache
def _quirks() -> tuple[Path, Path]:
    folder = Path(tempfile.mkdtemp(prefix="atlas_quirks_"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    sources = write_quirks_sources(folder / "sources")
    build_index(load_sources(sources), folder / "index")
    return sources, folder / "index"


def quirks_sources() -> Path:
    """The sources.yaml of the quirks atlas; its six source files are beside it."""
    return _quirks()[0]


def quirks_index() -> Path:
    """The folder of the quirks index, built once per process."""
    return _quirks()[1]


def quirks_store() -> AtlasStore:
    """The per-process store over the quirks index. It is shared: do not close it."""
    return AtlasStore.open(quirks_index())


def build_mini_index(out: Path) -> Path:
    """Build the mini index into the new folder `out` and return `out`."""
    build_index(mini_sources(), out)
    return out


@cache
def mini_index() -> Path:
    """The folder of a mini index (atlas.sqlite + manifest.json), built once per process."""
    folder = Path(tempfile.mkdtemp(prefix="atlas_mini_"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return build_mini_index(folder / "index")


def mini_store() -> AtlasStore:
    """The per-process store over the mini index. It is shared: do not close it."""
    return AtlasStore.open(mini_index())


@pytest.fixture(scope="session", name="atlas_mini_index")
def atlas_mini_index_fixture() -> Path:
    return mini_index()


@pytest.fixture(name="atlas_mini_store")
def atlas_mini_store_fixture() -> Iterator[AtlasStore]:
    """A store over the mini index that belongs to one test and is closed after it."""
    store = AtlasStore(mini_index())
    yield store
    store.close()
