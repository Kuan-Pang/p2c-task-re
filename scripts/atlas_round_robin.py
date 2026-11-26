"""Choose papers for question generation by round robin over the perturbation classes of the p2c atlas.

    uv run python scripts/atlas_round_robin.py <out_dir> [--papers N] [--batch B]

Reads the atlas index (outputs/atlas/p2c_v2_r3), the generator's corpus over the atlas's own extraction
runs (configs/data/p2c_atlas.yaml) and every seeds.jsonl under outputs/runs. Makes no model call and writes
only into <out_dir>: order.json (the papers in the order drawn, with why each was drawn), batches/NN.txt
(the `pilot.papers=[...]` override of each batch, in order) and summary.json. Each drawn paper records its
split in the frozen manifest (train, dev, test or unassigned); the draw does not filter on it.

Perturbation class of a record: the kind of each of its normalized perturbagens, and for a gene its action
(gene:loss_of_function, gene:gain_of_function, gene:mutation, gene:other), so 13 classes. A paper stands for
a class when at least 2 of its records and a quarter of them have it. Each round every class, rarest first,
takes its next paper. Within a class: the newest date tier first (2026, 2025 H2, 2025 H1, older or undated),
then the paper whose dominant starting-state cluster has been drawn least so far, then the paper with the
most records. A paper is drawn once.

Left out: papers any earlier run seeded (all outputs/runs/*/*/seeds.jsonl), papers the generator's corpus
does not have, papers with no parseable Methods section (PLAN §8), and papers that offer no live seed of the
run's families after the deterministic S0 screens (stages/select.build_seeds). The model-voted S0 screens
(abstract entailment, fact drops) still run in the pipeline. Because papers already seeded are left out, a
second draw after the runs continues with papers no run has used.
"""

from __future__ import annotations

import argparse
import glob
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from p2c_task_re.config import Data, Select
from p2c_task_re.data.extraction import load_corpus
from p2c_task_re.data.jats import parse_jats
from p2c_task_re.data.meca import MecaIndex
from p2c_task_re.data.splits import load_split_manifest
from p2c_task_re.stages.select import build_seeds

INDEX = Path("outputs/atlas/p2c_v2_r3/atlas.sqlite")
DATA = Path("configs/data/p2c_atlas.yaml")
FAMILIES = ("F1", "F2", "F3", "F4", "F7")  # the families of the M1 scale run g
MIN_RECORDS, MIN_SHARE = 2, 0.25
TIERS = ("2026", "2025H2", "2025H1", "older")


def perturbation_class(kind: str, action: str) -> str:
    if kind != "gene":
        return kind
    named = ("loss_of_function", "gain_of_function", "mutation")
    return f"gene:{action}" if action in named else "gene:other"


def tier(doi_date: str | None) -> str:
    day = doi_date or ""
    if day >= "2026-01-01":
        return "2026"
    if day >= "2025-07-01":
        return "2025H2"
    if day >= "2025-01-01":
        return "2025H1"
    return "older"


def atlas_papers() -> dict[str, dict]:
    """paper_id -> its classes (records per class), records, date tier and dominant state cluster."""
    db = sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)
    papers = {
        pid: {"paper_id": suffix, "doi_date": day, "tier": tier(day), "records": n, "classes": Counter()}
        for pid, suffix, day, n in db.execute("SELECT pid, doi_suffix, doi_date, n_records FROM paper")
    }
    by_pid = {p["paper_id"]: p for p in papers.values()}
    assert len(by_pid) == len(papers), "doi_suffix is not unique"
    per_record: dict[int, set[str]] = defaultdict(set)
    pid_of: dict[int, int] = {}
    for rid, pid, kind, action in db.execute(
        "SELECT r.rid, r.pid, p.kind, p.action FROM record r JOIN perturbagen p ON p.rid = r.rid"
    ):
        per_record[rid].add(perturbation_class(kind, action))
        pid_of[rid] = pid
    for rid, classes in per_record.items():
        papers[pid_of[rid]]["classes"].update(classes)
    for pid, label, _records in db.execute(
        "SELECT pid, coalesce(state_cluster_label, '(none)'), sum(n_records) FROM experiment "
        "GROUP BY pid, state_cluster_label ORDER BY pid, sum(n_records) DESC, state_cluster_label"
    ):
        papers[pid].setdefault("cluster", label)
    return by_pid


def seeded_before() -> set[str]:
    """Every paper id an earlier run put in its seeds.jsonl."""
    used: set[str] = set()
    for path in glob.glob("outputs/runs/*/*/seeds.jsonl"):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                used.add(json.loads(line)["paper_id"])
    return used


class Eligibility:
    """Whether the generator can use a paper; checked when a paper comes up, and remembered."""

    def __init__(self) -> None:
        data = Data.model_validate(yaml.safe_load(DATA.read_text()))
        stages = yaml.safe_load(Path("configs/stages/default.yaml").read_text())
        self.select = Select.model_validate(stages["select"])
        self.meca = MecaIndex(data.meca_root)
        self.corpus = load_corpus(data.extraction_dirs, data.corpus_priority, self.meca)
        self.split = load_split_manifest(data.split_manifest)  # paper_id -> train | dev | test
        self.seen: dict[str, tuple[bool, str, int]] = {}

    def check(self, paper_id: str) -> tuple[bool, str, int]:
        if paper_id not in self.seen:
            self.seen[paper_id] = self._check(paper_id)
        return self.seen[paper_id]

    def _check(self, paper_id: str) -> tuple[bool, str, int]:
        extraction = self.corpus.get(paper_id)
        if extraction is None:
            return False, "not in the generator's corpus", 0
        if extraction.uuid not in self.meca:
            return False, "no full text", 0
        paper = parse_jats(self.meca.open_jats(extraction.uuid).xml)
        if not paper.methods_text().strip():
            return False, "no Methods section", 0
        live = sum(
            1
            for seed in build_seeds(extraction, paper, self.select)
            if seed.status != "dropped" and seed.family in FAMILIES
        )
        return (live > 0, "ok" if live else "no live seed", live)


def draw(papers: dict[str, dict], used: set[str], want: int, eligible: Eligibility) -> tuple[list, dict]:
    members: dict[str, list[str]] = defaultdict(list)
    for paper_id, paper in papers.items():
        if paper_id in used:
            continue
        for label, n in paper["classes"].items():
            if n >= MIN_RECORDS and n / paper["records"] >= MIN_SHARE:
                members[label].append(paper_id)
    classes = sorted(members, key=lambda label: (len(members[label]), label))
    sizes = {label: len(members[label]) for label in classes}  # papers per class, before the draw
    drawn: list[dict] = []
    taken: set[str] = set()
    cluster_uses: Counter = Counter()
    rejected: Counter = Counter()
    rounds = 0
    while len(drawn) < want and any(members[label] for label in classes):
        rounds += 1
        for label in classes:
            if len(drawn) >= want:
                break
            while members[label]:
                pool = [paper_id for paper_id in members[label] if paper_id not in taken]
                members[label] = pool
                if not pool:
                    break
                best = min(
                    pool,
                    key=lambda paper_id: (
                        TIERS.index(papers[paper_id]["tier"]),
                        cluster_uses[papers[paper_id]["cluster"]],
                        -papers[paper_id]["records"],
                        paper_id,
                    ),
                )
                ok, why, live = eligible.check(best)
                taken.add(best)
                if not ok:
                    rejected[why] += 1
                    continue
                paper = papers[best]
                cluster_uses[paper["cluster"]] += 1
                drawn.append(
                    {
                        "paper_id": best,
                        "round": rounds,
                        "class": label,
                        "tier": paper["tier"],
                        "doi_date": paper["doi_date"],
                        "cluster": paper["cluster"],
                        "records": paper["records"],
                        "split": eligible.split.get(best, "unassigned"),
                        "live_seeds": live,
                        "classes": dict(paper["classes"].most_common()),
                    }
                )
                break
    summary = {
        "classes": sizes,
        "rounds": rounds,
        "rejected": dict(rejected),
    }
    return drawn, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--papers", type=int, default=600, help="how many papers to draw in all")
    parser.add_argument("--batch", type=int, default=30, help="papers per pipeline run")
    args = parser.parse_args()
    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} exists: write a new folder")
    papers = atlas_papers()
    used = seeded_before()
    total = Counter(label for paper in papers.values() for label in paper["classes"])
    drawn, summary = draw(papers, used, args.papers, Eligibility())
    (args.out_dir / "batches").mkdir(parents=True)
    (args.out_dir / "order.json").write_text(json.dumps(drawn, indent=1))
    for start in range(0, len(drawn), args.batch):
        ids = ",".join(row["paper_id"] for row in drawn[start : start + args.batch])
        batch = args.out_dir / "batches" / f"{start // args.batch + 1:02d}.txt"
        batch.write_text(f"pilot.papers=[{ids}]\n")
    summary |= {
        "drawn": len(drawn),
        "seeded_before_and_left_out": len(used & set(papers)),
        "papers_per_class_in_atlas": dict(total.most_common()),
        "drawn_per_class": dict(Counter(row["class"] for row in drawn).most_common()),
        "drawn_per_tier": dict(Counter(row["tier"] for row in drawn).most_common()),
        "drawn_per_split": dict(Counter(row["split"] for row in drawn).most_common()),
        "drawn_per_cluster": dict(Counter(row["cluster"] for row in drawn).most_common()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
