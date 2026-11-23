"""Source files of an extended atlas: the p2c atlas (version 2) plus the question generator's papers.

The atlas (configs/atlas/sources/p2c_v2.yaml) and the question generator (configs/data/post_jan.yaml) read
different extraction runs, so most of the questions' papers are not in the atlas. This script turns the
generator's papers that the atlas lacks into atlas rows and writes NEW source files that hold the atlas's own
rows first, byte for byte, and the added rows after them. Nothing under /lfs is written.

    # 1. which papers to add (this repo's environment; free)
    uv run python scripts/atlas_extend.py select outputs/atlas_sources/p2c_v2_ext_r2
    # 2. name normalization, one GPT-5.5 request per paper chunk (411 requests, about $9; resumes; needs
    #    OPENAI_API_KEY), then 3. the source files. Both run in the papers2cells environment:
    PY=/lfs/ampere2/0/kuanpang/papers2cell/papers2cells/.venv/bin/python
    PYTHONDONTWRITEBYTECODE=1 $PY scripts/atlas_extend.py normalize outputs/atlas_sources/p2c_v2_ext_r2
    PYTHONDONTWRITEBYTECODE=1 $PY scripts/atlas_extend.py write outputs/atlas_sources/p2c_v2_ext_r2
    # 4. the index
    uv run python -m p2c_task_re.atlas.build --sources configs/atlas/sources/p2c_v2_ext.yaml \
        --out outputs/atlas/p2c_v2_ext_r2

A paper is added when the generator's loader keeps it (one file per DOI, the choice the questions were made
from), it has triplets and its DOI is not in the atlas. A paper that is in the atlas keeps the atlas's rows.

Steps 2 and 3 run the atlas's own code (papers2cells, notebook/perturbation_data_eda), imported and not
copied, so that the added rows get the keys the atlas's rules give: `flatten`, `build_requests`,
`run_request`, `finalize`, `state_text`. With the first-pass responses that code reproduces the atlas's
triplets.csv rows and all three normalized tables exactly (checked 2026-11-22). Two differences from the
original rows are left: the requests use the prompt as it is now (the first-pass prompt was not kept; this
one also names a cell line per record), and the map and cluster columns of added rows are empty (they come
from an embedding map that is not rebuilt; the index reads only `state_cluster` of them).

The prompt of now says `ex_vivo` for primary cells in culture, which the atlas's rows call `in_vitro`. `write`
puts that one label back (`atlas_setting`); added/triplets_norm.csv keeps what the model answered.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PAPERS2CELLS = Path("/lfs/ampere2/0/kuanpang/papers2cell/papers2cells")
ATLAS = PAPERS2CELLS / "outputs/perturbation_data_eda/p2c_v2"
CODE = PAPERS2CELLS / "notebook/perturbation_data_eda"
SOURCE = "post_jan_2026_top300"  # the `source` of every added row
CHUNK, CONCURRENCY, MAX_USD = 30, 24, 15.0  # chunk and concurrency are the atlas script's defaults
TABLES = {
    "triplets": ATLAS / "data/triplets.csv",
    "triplets_norm": ATLAS / "normalized/triplets_norm.csv",
    "perturbagens_norm": ATLAS / "normalized/perturbagens_norm.csv",
    "trajectories": ATLAS / "data/trajectories.csv",
}


def select(out: Path) -> None:
    """Write papers.json: the papers to add, with the extraction file each is read from."""
    import yaml

    from p2c_task_re.atlas.build import doi_parts
    from p2c_task_re.data.extraction import load_corpus
    from p2c_task_re.data.meca import MecaIndex

    cfg = yaml.safe_load(Path("configs/data/post_jan.yaml").read_text())
    folders = {name: Path(folder) for name, folder in cfg["extraction_dirs"].items()}
    corpus = load_corpus(folders, cfg["corpus_priority"], MecaIndex(Path(cfg["meca_root"])))
    with TABLES["triplets"].open(newline="", encoding="utf-8") as handle:
        present = {doi_parts(row["doi"])[0] for row in csv.DictReader(handle)}
    added = [p for pid, p in corpus.items() if pid not in present and p.triplets]
    out.mkdir(parents=True, exist_ok=True)
    (out / "papers.json").write_text(
        json.dumps(
            [
                {"paper_id": p.paper_id, "uuid": p.uuid, "corpus": p.corpus, "path": str(p.path)}
                for p in added
            ],
            indent=1,
        )
    )
    both = sum(pid in present for pid in corpus)
    print(f"{len(corpus)} papers, {both} already in the atlas, {len(added)} to add")


def atlas_code():
    """The atlas's own modules, imported from where they are."""
    sys.dont_write_bytecode = True  # nothing is written there, not even a cache
    sys.path[:0] = [str(PAPERS2CELLS), str(CODE / "p2c_atlas_v2"), str(CODE / "cancer_immune_umap")]
    import build_umaps
    import normalize_entities

    return normalize_entities, build_umaps


def added_papers(out: Path) -> list[dict]:
    """The added papers in the shape `load_run` gives."""
    papers = []
    for entry in json.loads((out / "papers.json").read_text()):
        raw = json.loads(Path(entry["path"]).read_text())
        meta = raw.get("paper_metadata") or {}
        papers.append(
            {
                "source_file": Path(entry["path"]).name,
                "doi": meta.get("doi"),
                "title": meta.get("title"),
                "table_1": raw.get("table_1") or [],
                "table_2": raw.get("table_2") or [],
            }
        )
    return papers


def added_triplets(out: Path, build_umaps):
    triplets = build_umaps.flatten(added_papers(out))
    triplets["source"] = SOURCE
    return triplets


def read_raw(path: Path) -> dict[str, dict]:
    """The stored responses that passed their check, by request id."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:  # not splitlines(), which also splits at U+2028
        records = [json.loads(line) for line in handle]
    return {record["request_id"]: record for record in records if record["ok"]}


def normalize(out: Path) -> None:
    """Send the requests that have no stored response yet (one line per response, as they come)."""
    code, build_umaps = atlas_code()
    raw_path = out / "normalize_raw.jsonl"
    requests = code.build_requests(added_triplets(out, build_umaps), CHUNK)
    done = read_raw(raw_path)
    todo = [r for r in requests if r["request_id"] not in done]
    print(f"{len(requests)} requests, {len(done)} done, {len(todo)} to run", flush=True)
    model, fallback = "gpt-5.5", "gpt-5.4"  # the atlas script's defaults
    clients = {name: code.make_client(name, "low") for name in (model, fallback)}
    spent, failed, stop, lock, started = 0.0, 0, threading.Event(), threading.Lock(), time.time()

    def run(request: dict) -> dict | None:
        return None if stop.is_set() else code.run_request(request, clients, model, fallback)

    with ThreadPoolExecutor(CONCURRENCY) as pool, raw_path.open("a") as handle:
        for i, future in enumerate(as_completed([pool.submit(run, r) for r in todo]), 1):
            record = future.result()
            if record is None:
                continue
            with lock:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            spent += record["cost_usd"]
            failed += not record["ok"]
            if spent > MAX_USD:
                stop.set()
            if i % 50 == 0 or i == len(todo):
                print(
                    f"{i}/{len(todo)} failed={failed} ${spent:.2f} {time.time() - started:.0f}s", flush=True
                )
    print("stopped at the spend limit" if stop.is_set() else "finished", flush=True)


def rows_for(header: list[str], frame) -> str:
    """`frame` as CSV lines under `header`; columns it lacks are empty."""
    return frame.reindex(columns=header).to_csv(index=False, header=False)


EX_VIVO = re.compile(r"\bex[ -]?vivo\b", re.IGNORECASE)


def atlas_setting(setting: str, context: str) -> str:
    """The `setting` in the atlas's use of the word: `ex_vivo` only where the record's own context says so.

    Measured on the 17,628 atlas records that have an answer under both prompts (all cancer_immune): the
    current prompt's label is the atlas's for 85.0% of them, this one for 98.4% (ex_vivo 15.9% and 1.3% of
    them; the atlas 2.0%)."""
    return "in_vitro" if setting == "ex_vivo" and not EX_VIVO.search(context) else setting


def write(out: Path) -> None:
    """The extended source files: the atlas's bytes, then the added rows."""
    code, build_umaps = atlas_code()
    import pandas as pd

    triplets = added_triplets(out, build_umaps)
    requests = {r["request_id"] for r in code.build_requests(triplets, CHUNK)}
    responses = read_raw(out / "normalize_raw.jsonl")
    if missing := sorted(requests - set(responses)):
        raise SystemExit(f"{len(missing)} requests have no accepted response: {missing[:5]}")
    work = out / "added"  # the added rows alone, as `finalize` writes them
    work.mkdir(exist_ok=True)
    chosen = work / "responses.jsonl"
    ordered = sorted(requests)
    chosen.write_text("".join(json.dumps(responses[r], ensure_ascii=False) + "\n" for r in ordered))
    code.finalize(triplets, chosen, work)

    described = {
        p["source_file"].removesuffix(".extraction.json"): {
            c["cell_state"]: c.get("description") or "" for c in p["table_1"]
        }
        for p in added_papers(out)
    }
    ends = triplets["ending_cell_state"].fillna("").astype(str).str.strip()
    trajectories = pd.DataFrame(
        {
            "row_id": triplets["row_id"],
            "paper_id": triplets["paper_id"],
            "source": SOURCE,
            "end_key": triplets["paper_id"] + ":" + ends,
            "end_text": [
                build_umaps.state_text(str(end).strip(), described[pid].get(str(end).strip(), ""))
                for pid, end in zip(triplets["paper_id"], triplets["ending_cell_state"], strict=True)
            ],
        }
    )
    added = {
        "triplets": triplets,
        "triplets_norm": pd.read_csv(work / "triplets_norm.csv", dtype=str, keep_default_na=False),
        "perturbagens_norm": pd.read_csv(work / "perturbagens_norm.csv", dtype=str, keep_default_na=False),
        "trajectories": trajectories,
    }
    contexts = triplets.set_index("row_id")["context"].fillna("").astype(str)
    norm = added["triplets_norm"]
    norm["setting"] = [
        atlas_setting(setting, contexts[row_id])
        for row_id, setting in zip(norm["row_id"], norm["setting"], strict=True)
    ]
    for name, original in TABLES.items():
        data = original.read_bytes()
        assert data.endswith(b"\n"), name
        header = next(csv.reader(io.StringIO(data.split(b"\n", 1)[0].decode("utf-8"))))
        unknown = set(added[name].columns) - set(header)
        assert not unknown, (name, unknown)
        target = out / f"{name}.csv"
        target.write_bytes(data + rows_for(header, added[name]).encode("utf-8"))
        print(f"{target}: {len(added[name])} rows added")
    shutil.copyfile(ATLAS / "data/cluster_labels.json", out / "cluster_labels.json")


if __name__ == "__main__":
    {"select": select, "normalize": normalize, "write": write}[sys.argv[1]](Path(sys.argv[2]))
