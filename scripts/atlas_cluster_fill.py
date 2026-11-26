"""Choose papers for question generation in given clusters of the atlas map, and pin each paper's question
targets to its triplets in that cluster.

    PYTHONPATH=scripts uv run python scripts/atlas_cluster_fill.py <out_dir> --clusters 3,7,...
        [--per-cluster N] [--batch B] [--skip-splits test]           (from the repo root)

The map is the joint (initial state + perturbation) UMAP of the P2C Perturbation Landscape run: its
triplets.csv gives each atlas row_id ("<extraction uuid>:<triplet index>") a `joint_cluster`. For each
cluster asked for, a paper qualifies when at least 2 of its triplets lie in the cluster. Papers are taken
newest date tier first, then by how many triplets they have in the cluster, then by their share of it.

Left out: papers of a frozen split named in --skip-splits (default test), and, as in
scripts/atlas_round_robin.py, papers any earlier run seeded, papers the generator's corpus
lacks, papers with no Methods section, and papers with no live seed of the run's families once every
triplet outside the cluster is withheld. A paper drawn for one cluster is not drawn again.

Writes <out_dir>/order.json (one row per paper: cluster, tier, triplets in and out of the cluster, live
seeds), <out_dir>/batches/NN.txt (the `pilot.papers=[...]` override) and <out_dir>/batches/NN.exclude.txt
(the `pilot.exclude_targets=[...]` override that withholds each paper's triplets outside its cluster, so
every seed the pipeline builds targets the cluster), and summary.json. No model call.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from atlas_round_robin import FAMILIES, TIERS, Eligibility, seeded_before, tier

from p2c_task_re.data.jats import parse_jats
from p2c_task_re.stages.select import build_seeds

MAP = Path("/lfs/ampere2/0/kuanpang/papers2cell/papers2cells/outputs/perturbation_data_eda/p2c_v2/data")
INDEX = Path("outputs/atlas/p2c_v2_r3/atlas.sqlite")


def cluster_triplets() -> tuple[dict[str, dict[int, int]], dict[int, str]]:
    """extraction uuid -> {triplet index: joint cluster}, and cluster -> label."""
    csv.field_size_limit(10**9)
    out: dict[str, dict[int, int]] = defaultdict(dict)
    with open(MAP / "triplets.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uuid, index = row["row_id"].rsplit(":", 1)
            out[uuid][int(index)] = int(row["joint_cluster"])
    labels = {
        c["cluster"]: c["label"] for c in json.loads((MAP / "cluster_labels.json").read_text())["joint"]
    }
    return out, labels


def live_in_cluster(eligible: Eligibility, paper_id: str, inside: set[int]) -> int:
    """Live seeds of the run's families whose every target lies in `inside`."""
    extraction = eligible.corpus[paper_id]
    paper = parse_jats(eligible.meca.open_jats(extraction.uuid).xml)
    n = 0
    for seed in build_seeds(extraction, paper, eligible.select):
        if seed.status == "dropped" or seed.family not in FAMILIES:
            continue
        targets = seed.target if isinstance(seed.target, list) else [seed.target]
        n += all(t in inside for t in targets)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--clusters", required=True, help="joint cluster ids, comma separated")
    parser.add_argument("--per-cluster", type=int, default=15)
    parser.add_argument("--batch", type=int, default=30)
    parser.add_argument(
        "--skip-splits", default="test", help="frozen-manifest splits to leave out (comma list)"
    )
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists: write a new folder")
    wanted = [int(c) for c in args.clusters.split(",")]
    skip = set(filter(None, args.skip_splits.split(",")))
    by_uuid, labels = cluster_triplets()
    db = sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)
    paper_of = {u: (s, d) for u, s, d in db.execute("SELECT paper_uuid, doi_suffix, doi_date FROM paper")}
    used = seeded_before()
    eligible = Eligibility()
    drawn: list[dict] = []
    taken: set[str] = set()
    rejected: Counter = Counter()
    pool_sizes = {}
    for c in wanted:
        pool = []
        for uuid, trip in by_uuid.items():
            if uuid not in paper_of:
                continue
            paper_id, day = paper_of[uuid]
            inside = {i for i, k in trip.items() if k == c}
            if len(inside) >= 2 and paper_id not in used:
                pool.append(
                    (TIERS.index(tier(day)), -len(inside), -len(inside) / len(trip), paper_id, uuid, inside)
                )
        pool.sort()
        pool_sizes[c] = len(pool)
        got = 0
        for _t, _n, _s, paper_id, uuid, inside in pool:
            if got >= args.per_cluster:
                break
            if paper_id in taken:
                continue
            taken.add(paper_id)
            if eligible.split.get(paper_id, "unassigned") in skip:
                rejected["in a skipped split"] += 1
                continue
            ok, why, _live = eligible.check(paper_id)
            if not ok:
                rejected[why] += 1
                continue
            if eligible.corpus[paper_id].uuid != uuid:
                rejected["corpus extraction differs from the map's"] += 1
                continue
            live = live_in_cluster(eligible, paper_id, inside)
            if not live:
                rejected["no live seed inside the cluster"] += 1
                continue
            trip = by_uuid[uuid]
            drawn.append(
                {
                    "paper_id": paper_id,
                    "cluster": c,
                    "label": labels[c],
                    "tier": tier(paper_of[uuid][1]),
                    "doi_date": paper_of[uuid][1],
                    "inside": sorted(inside),
                    "outside": sorted(i for i in trip if i not in inside),
                    "live_seeds": live,
                    "split": eligible.split.get(paper_id, "unassigned"),
                }
            )
            got += 1
    # batches mix the clusters, round robin, so each run holds papers of every cluster
    queues = {c: [r for r in drawn if r["cluster"] == c] for c in wanted}
    ordered = []
    while any(queues.values()):
        for c in wanted:
            if queues[c]:
                ordered.append(queues[c].pop(0))
    (args.out_dir / "batches").mkdir(parents=True)
    (args.out_dir / "order.json").write_text(json.dumps(ordered, indent=1))
    for start in range(0, len(ordered), args.batch):
        part = ordered[start : start + args.batch]
        n = start // args.batch + 1
        (args.out_dir / "batches" / f"{n:02d}.txt").write_text(
            "pilot.papers=[" + ",".join(r["paper_id"] for r in part) + "]\n"
        )
        pairs = ",".join(f"['{r['paper_id']}',{i}]" for r in part for i in r["outside"])
        (args.out_dir / "batches" / f"{n:02d}.exclude.txt").write_text(f"pilot.exclude_targets=[{pairs}]\n")
    summary = {
        "clusters": {c: labels[c] for c in wanted},
        "pool_per_cluster": pool_sizes,
        "drawn_per_cluster": dict(Counter(r["label"] for r in ordered)),
        "drawn_per_tier": dict(Counter(r["tier"] for r in ordered)),
        "drawn_per_split": dict(Counter(r["split"] for r in ordered)),
        "rejected": dict(rejected),
        "drawn": len(ordered),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
