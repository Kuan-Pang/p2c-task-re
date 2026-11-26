"""exp_oracle.companions: the hand list of companion preprints, the blocklists made from it, and the
rare-key signature detector, on the mini atlas (and the real hand list of docs/atlas_harness.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from atlas_fixtures import mini_index, mini_store

from p2c_task_re.exp_oracle import companions
from p2c_task_re.exp_oracle.companions import (
    CompanionError,
    build_blocklist,
    companions_of,
    hand_list,
    parse_hand_list,
    signature_candidates,
    task_papers,
    write_blocklist,
)

REPO = Path(__file__).resolve().parent.parent

P1, P2, P3, P6, P7 = (
    "2025.03.14.000001",
    "2025.11.02.000002",
    "2026.01.20.000003",
    "2026.03.05.000006",
    "2025.06.30.000007",
)


def write_dataset(root: Path, papers: dict[str, str]) -> Path:
    for task_id, paper_id in papers.items():
        folder = root / task_id
        folder.mkdir(parents=True)
        (folder / "task.toml").write_text(
            f'[task]\nname = "p2c/{task_id}"\n\n[metadata]\n"family" = "F4"\n"paper_id" = "{paper_id}"\n',
            encoding="utf-8",
        )
    return root


def test_the_hand_list_reads_pairs_and_looser_groups() -> None:
    text = (
        "- **`source_paper_ext` hides one paper, not its relatives.** Closest pairs found by title, authors "
        "and text (not a complete list): 2026.02.17.706358 and 2021.11.02.466904 (two tasks), "
        "2026.04.30.721530 and 2026.04.30.721618 (added), 2026.05.07.723296 and 2025.05.09.653010 (two "
        "tasks). Looser ones (same authors, same gene or compound): 2024.04.21.590479 with 2020.10.20.347401 "
        "and 2020.10.20.347633, 2026.05.24.721255 with 2025.01.06.630457. A `blocklist` can hide them."
    )
    assert parse_hand_list(text) == [
        ("2026.02.17.706358", "2021.11.02.466904"),
        ("2026.04.30.721530", "2026.04.30.721618"),
        ("2026.05.07.723296", "2025.05.09.653010"),
        ("2024.04.21.590479", "2020.10.20.347401", "2020.10.20.347633"),
        ("2026.05.24.721255", "2025.01.06.630457"),
    ]


def test_the_real_hand_list_has_the_ten_companions() -> None:
    groups = parse_hand_list(hand_list(REPO / "docs" / "atlas_harness.md"))
    companions_listed = {doi for group in groups for doi in group[1:]}
    assert len(companions_listed) == 10
    assert ("2026.05.07.723296", "2022.04.16.488495") in groups  # a task paper with two groups
    assert companions_of(groups, "2026.05.07.723296") == ["2025.05.09.653010", "2022.04.16.488495"]
    assert companions_of(groups, "2026.03.30.715436v2") == ["2022.06.08.495273"]  # compared as paper_key
    assert companions_of(groups, "2026.01.25.698240") == []


def test_a_doc_without_the_bullet_is_refused(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# Nothing here\n", encoding="utf-8")
    with pytest.raises(CompanionError, match="no bullet"):
        hand_list(doc)


def test_the_blocklist_holds_the_companions_rows_and_an_entry_for_every_task(tmp_path: Path) -> None:
    store = mini_store()
    tasks = task_papers(write_dataset(tmp_path / "ds", {"t-a": P1, "t-a2": P1, "t-b": P2, "t-c": P3}))
    groups = [(P1, P6, "2099.01.01.999999"), (P3, P7)]
    blocklist, meta = build_blocklist(store, tasks, groups)
    rows_of = {
        paper.doi_suffix: [
            r.row_id for r in store.records(ref.rid for ref in store.refs_of_papers([paper.pid]))
        ]
        for paper in store.papers()
    }
    assert blocklist == {"t-a": rows_of[P6], "t-a2": rows_of[P6], "t-b": [], "t-c": rows_of[P7]}
    assert len(blocklist["t-a"]) == 6 and len(blocklist["t-c"]) == 6
    counts = meta["counts"]
    assert counts["tasks"] == 4 and counts["tasks_with_companions"] == 3
    assert counts["companion_papers_listed"] == 3 and counts["companion_papers_in_index"] == 2
    assert counts["companion_papers_missing"] == ["2099.01.01.999999"]
    assert counts["companion_rows"] == 12
    assert meta["tasks"]["t-a"]["companions"][1] == {"doi_suffix": "2099.01.01.999999", "pids": [], "rows": 0}
    assert meta["index_id"] == store.index_id


def test_a_native_task_from_any_paper_of_a_group_gets_the_others_rows(tmp_path: Path) -> None:
    # Atlas-native tasks are keyed by their folder name, and the dataset's manifest.json is not a task. A
    # native task written from the second paper of a hand-list group is blocked from the first one.
    store = mini_store()
    dataset = write_dataset(tmp_path / "native", {"native-ta-x-e7": P6, "native-tb-y-e8": P2})
    (dataset / "manifest.json").write_text("{}", encoding="utf-8")
    blocklist, meta = build_blocklist(store, task_papers(dataset), [(P1, P6)])
    rows_of_p1 = [r.row_id for r in store.records(ref.rid for ref in store.refs_of_papers([1]))]
    assert blocklist == {"native-ta-x-e7": rows_of_p1, "native-tb-y-e8": []}
    assert meta["counts"]["tasks_with_companions"] == 1 and meta["groups_without_a_task"] == []


def test_a_blocklist_is_never_rewritten(tmp_path: Path) -> None:
    out = tmp_path / "x.json"
    write_blocklist(out, {"t": []}, {"counts": {}})
    assert json.loads(out.read_text()) == {"t": []}
    assert (tmp_path / "x.meta.json").is_file()
    with pytest.raises(CompanionError, match="exists"):
        write_blocklist(out, {"t": ["r"]}, {})
    assert json.loads(out.read_text()) == {"t": []}


def test_a_dataset_task_without_a_paper_id_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "ds" / "t"
    folder.mkdir(parents=True)
    (folder / "task.toml").write_text("[metadata]\n", encoding="utf-8")
    with pytest.raises(CompanionError, match="paper_id"):
        task_papers(tmp_path / "ds")
    with pytest.raises(CompanionError, match="no task folders"):
        task_papers(tmp_path / "empty")


def test_the_signature_detector_finds_papers_sharing_rare_keys_in_one_context() -> None:
    store = mini_store()
    tasks = {"t3": P3, "t7": P7, "t1": P1}
    found = signature_candidates(store, tasks, [(P7, P3)])
    pairs = {(c.task_paper, c.paper): c for c in found}
    assert set(pairs) == {(P3, P7), (P7, P3)}
    candidate = pairs[P7, P3]
    assert candidate.listed and pairs[P3, P7].listed  # a group relates its papers both ways
    assert {key for key, _ in candidate.shared} == {"other|ligand l4-β", "pathogen|microbe k2"}
    assert {context for _, context in candidate.shared} == {
        "mm|monocyte/macrophage|epsilon macrophage|normal"
    }
    assert candidate.tasks == ("t7",)
    assert signature_candidates(store, tasks, min_shared=3) == []
    text = companions.candidates_text(found, [(P7, P3)])
    assert "[LISTED] task paper 2025.06.30.000007" in text and "recovered by the detector: 1 of 1" in text


def test_the_command_line_writes_the_blocklist_and_the_candidates(tmp_path: Path, capsys) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Notes\n\n- **`source_paper_ext` hides one paper, not its relatives.** Closest pairs:\n"
        f"  {P1} and {P6} (one task), {P3} with {P7}.\n- Another bullet: {P2} and {P1}.\n",
        encoding="utf-8",
    )
    dataset = write_dataset(tmp_path / "ds", {"t-a": P1, "t-b": P2, "t-c": P3})
    out = tmp_path / "out" / "blocklist.json"
    candidates = tmp_path / "candidates.txt"
    argv = [
        "--index",
        str(mini_index()),
        "--dataset",
        str(dataset),
        "--out",
        str(out),
        "--hand-list",
        str(doc),
    ]
    assert companions.main([*argv, "--candidates", str(candidates)]) == 0
    blocklist = json.loads(out.read_text())
    assert set(blocklist) == {"t-a", "t-b", "t-c"} and blocklist["t-b"] == []  # the other bullet is not read
    assert len(blocklist["t-a"]) == 6 and len(blocklist["t-c"]) == 6
    meta = json.loads((tmp_path / "out" / "blocklist.meta.json").read_text())
    assert meta["counts"]["companion_rows"] == 12 and meta["hand_list"] == str(doc)
    assert "2026.01.20.000003" in candidates.read_text()
    assert "3 tasks (2 with companions)" in capsys.readouterr().out
    assert companions.main(argv) == 1  # the output exists: refused
    assert "exists" in capsys.readouterr().err
