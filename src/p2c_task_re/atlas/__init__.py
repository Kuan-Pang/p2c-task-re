"""The atlas harness: read-only queries over the p2c atlas for a tool-using solver.

    build.py   source tables -> one SQLite index (atlas.sqlite + manifest.json)
    store.py   AtlasStore: read-only, typed access to that index

The index folder is the unit a run names: a rebuild goes to a new folder and gets a new `index_id` when
the source files changed. `SCHEMA_VERSION` changes when the tables or what the build puts in them change;
the store refuses an index of another version (version 2: `alias.source` and the names from HGNC;
version 3: the `joined` column of the two text tables, and HGNC's alias names and previous names).
"""

SCHEMA_VERSION = "3"
SQLITE_NAME = "atlas.sqlite"
MANIFEST_NAME = "manifest.json"
