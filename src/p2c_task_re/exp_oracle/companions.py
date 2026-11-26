"""Blocklists of companion preprints for the M1 tasks and the atlas-native tasks: the row ids an oracle
profile's `blocklist` rule hides beside the question's own paper (docs/experiment_oracle_plan.md §6).

`source_paper` hides the paper a question was written from, not the other preprints that report the same
work. docs/atlas_harness.md keeps a hand list of such companions (the "`source_paper_ext` hides one paper,
not its relatives" bullet): pairs written "A and B" and looser ones written "A with B and C", the first DOI
of each being an M1 task's paper. This module reads that list, maps each task's `paper_id` (its
task.toml) to its companions' DOI suffixes, and those to the row ids of their records in one index. A
group relates each of its papers to the others, so a task of any dataset whose paper is in a group (an
atlas-native task written from a companion, say) gets the rows of the group's other papers:

    {task_id: [row_id, ...]}     every task of the dataset has an entry; [] when it has no companion

beside a `<out>.meta.json` that says what was listed, what the index holds of it, and the counts.

    uv run python -m p2c_task_re.exp_oracle.companions --index outputs/atlas/p2c_v2_ext_r2 \\
        --dataset outputs/datasets/m1_bench_defs_rewardkit --out outputs/exp_oracle/m1_companions_ext.json \\
        [--hand-list docs/atlas_harness.md] [--candidates FILE|-]
    uv run python -m p2c_task_re.exp_oracle.companions --index outputs/atlas/p2c_v2_r3 \\
        --dataset outputs/datasets/atlas_native_v1 --out outputs/exp_oracle/native_companions_r3.json

`--candidates` also runs the rare-key signature detector (`signature_candidates`) and writes what it finds
for review: papers that share two or more rare perturbagen keys (each held by at most RARE_PAPERS papers)
in the same context with a task's paper. It adds nothing to the blocklist; a reviewed candidate goes into
the hand list. An existing output file is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from p2c_task_re.atlas.store import AtlasStore
from p2c_task_re.atlas.view import paper_key
from p2c_task_re.exp_oracle.config import CARRIER_KEYS

__all__ = [
    "HAND_LIST_DOC",
    "RARE_PAPERS",
    "CompanionError",
    "SignatureCandidate",
    "build_blocklist",
    "candidates_text",
    "companions_of",
    "hand_list",
    "parse_hand_list",
    "signature_candidates",
    "task_papers",
    "write_blocklist",
]

HAND_LIST_DOC = Path("docs/atlas_harness.md")
# The bullet of docs/atlas_harness.md that holds the hand list: from this text to the next bullet.
HAND_LIST_MARK = "`source_paper_ext` hides one paper, not its relatives."
RARE_PAPERS = 5  # a key held by at most this many papers is rare, for the signature detector
MIN_SHARED = 2  # rare keys a candidate pair must share in the same context

_DOI = re.compile(r"\b\d{4}\.\d{2}\.\d{2}\.\d{6}\b")
_PARENS = re.compile(r"\([^()]*\)")
# A list item ends at a comma or a colon, and a sentence at a full stop before a capital (a DOI suffix's
# dots are never followed by a blank).
_CLAUSE_END = re.compile(r",\s+|:\s+|\.\s+(?=[A-Z])|;\s+")


class CompanionError(ValueError):
    """The hand list, the dataset or the target cannot be used."""


def hand_list(doc: Path | str = HAND_LIST_DOC) -> str:
    """The text of the hand-list bullet of docs/atlas_harness.md (its continuation lines joined)."""
    lines = Path(doc).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if HAND_LIST_MARK in line), None)
    if start is None:
        raise CompanionError(f"{doc} has no bullet holding {HAND_LIST_MARK!r}")
    taken = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith("  ") or not line.strip():  # the next bullet, a blank line or a heading
            break
        taken.append(line.strip())
    return " ".join(part.strip() for part in taken)


def parse_hand_list(text: str) -> list[tuple[str, ...]]:
    """The groups of the hand list, in the order written: each a tuple of DOI suffixes that report related
    work, the first one being the paper the M1 tasks were written from ("A and B", "A with B and C").
    Parenthesised notes ("(two tasks)", "(added)") are dropped first."""
    plain = text
    while (shorter := _PARENS.sub(" ", plain)) != plain:
        plain = shorter
    groups: list[tuple[str, ...]] = []
    for clause in _CLAUSE_END.split(plain):
        dois = tuple(dict.fromkeys(_DOI.findall(clause)))
        if len(dois) >= 2:
            groups.append(dois)
    return groups


def task_papers(dataset: Path | str) -> dict[str, str]:
    """task_id (the folder name) -> `[metadata].paper_id` of every task folder (*/task.toml) of a dataset."""
    found: dict[str, str] = {}
    for path in sorted(Path(dataset).glob("*/task.toml")):
        metadata = tomllib.loads(path.read_text(encoding="utf-8")).get("metadata") or {}
        paper_id = metadata.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id:
            raise CompanionError(f"{path} has no [metadata].paper_id")
        found[path.parent.name] = paper_id
    if not found:
        raise CompanionError(f"no task folders (*/task.toml) under {dataset}")
    return found


def companions_of(groups: Iterable[tuple[str, ...]], paper_id: str) -> list[str]:
    """The DOI suffixes the hand list relates to one paper: the others of every group that names it."""
    own = paper_key(paper_id)
    related: dict[str, None] = {}
    for group in groups:
        keys = [paper_key(doi) for doi in group]
        if own in keys:
            related.update((key, None) for key in keys if key != own)
    return list(related)


def build_blocklist(
    store: AtlasStore, tasks: dict[str, str], groups: Sequence[tuple[str, ...]]
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """The blocklist {task_id: [row_id, ...]} and its meta record, for the tasks {task_id: paper_id}.

    A companion is found in the index by its DOI suffix (compared as `view.paper_key` compares them). One
    the index does not hold is listed in the meta record with 0 rows. Row ids are in rid order."""
    by_key: dict[str, list[Any]] = defaultdict(list)
    for paper in store.papers():
        by_key[paper_key(paper.doi_suffix)].append(paper)
    rows_of: dict[str, list[str]] = {}
    papers_meta: dict[str, dict[str, Any]] = {}
    for group in groups:
        for doi in group:
            key = paper_key(doi)
            if key in rows_of:
                continue
            pids = sorted(paper.pid for paper in by_key.get(key, []))
            rids = [ref.rid for ref in store.refs_of_papers(pids)]
            rows_of[key] = [record.row_id for record in store.records(rids)]
            papers_meta[key] = {"pids": [f"P{pid}" for pid in pids], "rows": len(rows_of[key])}
    blocklist: dict[str, list[str]] = {}
    per_task: dict[str, Any] = {}
    for task_id, paper_id in sorted(tasks.items()):
        companions = companions_of(groups, paper_id)
        own = paper_key(paper_id)
        if own in companions:  # never block the question's own paper here: source_paper does that
            companions.remove(own)
        rows = [row_id for doi in companions for row_id in rows_of.get(doi, [])]
        blocklist[task_id] = list(dict.fromkeys(rows))
        per_task[task_id] = {
            "paper_id": paper_id,
            "companions": [
                {"doi_suffix": doi, **papers_meta.get(doi, {"pids": [], "rows": 0})} for doi in companions
            ],
            "rows": len(blocklist[task_id]),
        }
    listed_papers = sorted({doi for entry in per_task.values() for doi in _dois(entry)})
    found_papers = [doi for doi in listed_papers if papers_meta.get(doi, {}).get("rows")]
    task_keys = {paper_key(paper_id) for paper_id in tasks.values()}
    meta = {
        "index": store.path.parent.name,
        "index_id": store.index_id,
        "schema_version": store.meta().get("schema_version"),
        "groups": [list(group) for group in groups],
        "groups_without_a_task": [
            list(group) for group in groups if not task_keys & set(map(paper_key, group))
        ],
        "counts": {
            "tasks": len(blocklist),
            "tasks_with_companions": sum(bool(rows) for rows in blocklist.values()),
            "companion_papers_listed": len(listed_papers),
            "companion_papers_in_index": len(found_papers),
            "companion_papers_missing": sorted(set(listed_papers) - set(found_papers)),
            "companion_rows": len({row for doi in found_papers for row in rows_of[doi]}),
            "blocklist_entries": sum(len(rows) for rows in blocklist.values()),
        },
        "tasks": per_task,
    }
    return blocklist, meta


def _dois(entry: dict[str, Any]) -> list[str]:
    return [companion["doi_suffix"] for companion in entry["companions"]]


def write_blocklist(out: Path | str, blocklist: dict[str, list[str]], meta: dict[str, Any]) -> Path:
    """Write `out` and `<out stem>.meta.json` beside it; refuses when either exists. Returns the meta path."""
    out = Path(out)
    meta_path = out.with_name(out.stem + ".meta.json")
    for path in (out, meta_path):
        if path.exists():
            raise CompanionError(f"{path} exists; a blocklist is not rewritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blocklist, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta_path


# --- the rare-key signature detector ----------------------------------------------------------------------


@dataclass(frozen=True)
class SignatureCandidate:
    """A paper that shares rare perturbagen keys in the same context with a task's paper."""

    task_paper: str  # DOI suffix
    paper: str  # DOI suffix of the candidate
    pid: int
    title: str
    shared: tuple[tuple[str, str], ...]  # (key, context_key) pairs both papers hold
    listed: bool  # already in the hand list for this task paper
    tasks: tuple[str, ...] = field(default=())


def _core(key: str) -> bool:
    return not key.startswith("disease_state|") and key not in CARRIER_KEYS


def signature_candidates(
    store: AtlasStore,
    tasks: dict[str, str],
    groups: Sequence[tuple[str, ...]] = (),
    *,
    rare_papers: int = RARE_PAPERS,
    min_shared: int = MIN_SHARED,
) -> list[SignatureCandidate]:
    """Papers that share at least `min_shared` rare keys with a task's paper, each key held by at most
    `rare_papers` papers of the index and carried by records of the same `context_key` in both papers.
    Background keys (`disease_state|*`, the oracle's carrier keys) are not counted. For review only:
    nothing here goes into a blocklist. Sorted by task paper, then most shared keys, then pid."""
    papers = {paper.pid: paper for paper in store.papers()}
    holders: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    every = [ref.rid for ref in store.refs_of_papers(sorted(papers))]
    for start in range(0, len(every), 5000):
        for record in store.records(every[start : start + 5000]):
            for key in record.perturbagen_keys:
                if _core(key):
                    holders[key][record.pid].add(record.context_key)
    rare = {key: by_pid for key, by_pid in holders.items() if len(by_pid) <= rare_papers}
    tasks_of: dict[str, list[str]] = defaultdict(list)
    for task_id, paper_id in sorted(tasks.items()):
        tasks_of[paper_key(paper_id)].append(task_id)
    found: list[SignatureCandidate] = []
    for own_key, task_ids in sorted(tasks_of.items()):
        own_pids = {pid for pid, paper in papers.items() if paper_key(paper.doi_suffix) == own_key}
        shared: dict[int, set[tuple[str, str]]] = defaultdict(set)
        for key, by_pid in rare.items():
            mine = set().union(*(by_pid[pid] for pid in own_pids if pid in by_pid))
            if not mine:
                continue
            for pid, contexts in by_pid.items():
                if pid in own_pids:
                    continue
                for context in sorted(mine & contexts):
                    shared[pid].add((key, context))
        listed = set(companions_of(groups, own_key))
        for pid, pairs in shared.items():
            if len({key for key, _ in pairs}) < min_shared:
                continue
            paper = papers[pid]
            found.append(
                SignatureCandidate(
                    task_paper=own_key,
                    paper=paper.doi_suffix,
                    pid=pid,
                    title=paper.title,
                    shared=tuple(sorted(pairs)),
                    listed=paper_key(paper.doi_suffix) in listed,
                    tasks=tuple(task_ids),
                )
            )
    found.sort(key=lambda c: (c.task_paper, -len({key for key, _ in c.shared}), c.pid))
    return found


def candidates_text(candidates: Sequence[SignatureCandidate], groups: Sequence[tuple[str, ...]]) -> str:
    """A plain report of the detector's candidates, and how many hand-list pairs it recovers."""
    lines = [
        f"Rare-key signature candidates: {len(candidates)} paper pairs (keys held by <= {RARE_PAPERS} "
        f"papers, >= {MIN_SHARED} shared in the same context). For review; nothing was added.",
        "",
    ]
    for c in candidates:
        mark = "LISTED" if c.listed else "new"
        keys = sorted({key for key, _ in c.shared})
        lines.append(f"[{mark}] task paper {c.task_paper} ({', '.join(c.tasks)})")
        lines.append(f"    candidate {c.paper} (P{c.pid}): {c.title}")
        lines.append(f"    shared rare keys ({len(keys)}): {', '.join(keys)}")
        contexts = sorted({context for _, context in c.shared})
        lines.append(f"    contexts: {'; '.join(contexts)}")
    pairs = {(paper_key(g[0]), paper_key(other)) for g in groups for other in g[1:]}
    hit = {(c.task_paper, paper_key(c.paper)) for c in candidates} & pairs
    lines += ["", f"Hand-list pairs recovered by the detector: {len(hit)} of {len(pairs)}."]
    for task_paper, other in sorted(hit):
        lines.append(f"    {task_paper} ~ {other}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--index", type=Path, required=True, help="the atlas index folder")
    parser.add_argument(
        "--dataset", type=Path, required=True, help="the dataset, M1 or atlas-native (task folders)"
    )
    parser.add_argument("--out", type=Path, required=True, help="the blocklist JSON to write (new)")
    parser.add_argument("--hand-list", type=Path, default=HAND_LIST_DOC, help="the doc holding the hand list")
    parser.add_argument(
        "--candidates", help="also write the signature detector's candidates here (- = stdout)"
    )
    args = parser.parse_args(argv)
    try:
        groups = parse_hand_list(hand_list(args.hand_list))
        tasks = task_papers(args.dataset)
        store = AtlasStore.open(args.index)
        blocklist, meta = build_blocklist(store, tasks, groups)
        meta |= {"hand_list": str(args.hand_list), "dataset": str(args.dataset)}
        meta_path = write_blocklist(args.out, blocklist, meta)
        counts = meta["counts"]
        print(
            f"{counts['tasks']} tasks ({counts['tasks_with_companions']} with companions): "
            f"{counts['companion_papers_in_index']} of {counts['companion_papers_listed']} companion papers "
            f"in {meta['index']}, {counts['companion_rows']} rows -> {args.out} (+ {meta_path.name})"
        )
        if counts["companion_papers_missing"]:
            print(f"not in the index: {', '.join(counts['companion_papers_missing'])}")
        if args.candidates:
            text = candidates_text(signature_candidates(store, tasks, groups), groups)
            if args.candidates == "-":
                print(text, end="")
            else:
                Path(args.candidates).write_text(text, encoding="utf-8")
                print(f"signature candidates -> {args.candidates}")
    except (CompanionError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
