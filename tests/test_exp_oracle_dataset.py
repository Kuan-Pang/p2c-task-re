"""exp_oracle.dataset: the M1 variant whose task.toml carries the answer schema. Built from real M1 task
folders copied to a temporary dataset; everything but the two new metadata lines must stay byte-identical."""

from __future__ import annotations

import filecmp
import json
import shutil
import tomllib
from pathlib import Path

import pytest

from p2c_task_re.exp_oracle import dataset
from p2c_task_re.exp_oracle.dataset import DatasetError, build_variant, with_metadata
from p2c_task_re.families import answer_fields_schema

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "outputs" / "datasets" / "m1_bench_defs_rewardkit"
TASKS = ("2026.05.07.723296-f4-bwd-01", "2026.02.17.706358-f5-01", "2025.12.29.696903-f1-fwd-01")

needs_source = pytest.mark.skipif(
    not (SOURCE / TASKS[0]).is_dir(), reason="the M1 rewardkit dataset is absent"
)


def copy_fixture(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    for task in TASKS:
        shutil.copytree(SOURCE / task, src / task, symlinks=True)
    shutil.copyfile(SOURCE / "rewardkit.json", src / "rewardkit.json")
    return src


def same_tree(left: Path, right: Path, skip: set[str]) -> list[str]:
    """The relative paths whose bytes differ, or that one side lacks, outside `skip`."""
    names = {p.relative_to(left).as_posix() for p in left.rglob("*") if p.is_file()}
    names |= {p.relative_to(right).as_posix() for p in right.rglob("*") if p.is_file()}
    return sorted(
        name
        for name in names - skip
        if not ((left / name).is_file() and (right / name).is_file())
        or not filecmp.cmp(left / name, right / name, shallow=False)
    )


@needs_source
def test_the_variant_adds_the_schema_and_keeps_every_other_byte(tmp_path: Path) -> None:
    src = copy_fixture(tmp_path)
    dst = tmp_path / "dst"
    written = build_variant(src, dst)
    assert [path.name for path in written] == sorted(TASKS)
    tomls = {f"{task}/task.toml" for task in TASKS}
    assert same_tree(src, dst, tomls | {dataset.RECORD_NAME}) == []
    for task in TASKS:
        before = (src / task / "task.toml").read_text(encoding="utf-8")
        after = (dst / task / "task.toml").read_text(encoding="utf-8")
        added = [line for line in after.split("\n") if line not in before.split("\n")]
        assert len(added) == 2 and added[0].startswith('"answer_schema" = "{')
        assert [line for line in after.split("\n") if line not in added] == before.split("\n")
        rubric = json.loads((src / task / "tests" / "rubric.json").read_text(encoding="utf-8"))
        metadata = tomllib.loads(after)["metadata"]
        assert json.loads(metadata["answer_schema"]) == answer_fields_schema(rubric["family"], rubric["core"])
        assert metadata["answer_word_cap"] == rubric["rationale_word_cap"]
        assert {k: v for k, v in metadata.items() if k not in dataset.ADDED_KEYS} == tomllib.loads(before)[
            "metadata"
        ]
    schema = json.loads(
        tomllib.loads((dst / TASKS[0] / "task.toml").read_text())["metadata"]["answer_schema"]
    )
    assert schema["properties"]["choice"]["enum"] == ["acute_tmz", "chronic_tmz", "mgmt_oe"]
    record = json.loads((dst / dataset.RECORD_NAME).read_text())
    assert record["added_metadata"] == ["answer_schema", "answer_word_cap"] and set(record["tasks"]) == set(
        TASKS
    )
    assert (dst / TASKS[0] / "tests" / "test.sh").stat().st_mode & 0o111  # modes are kept
    assert not (tmp_path / "dst.building").exists()


@needs_source
def test_a_target_that_holds_files_is_refused(tmp_path: Path) -> None:
    src = copy_fixture(tmp_path)
    dst = tmp_path / "dst"
    dst.mkdir()
    (dst / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(DatasetError, match="already holds files"):
        build_variant(src, dst)
    assert [p.name for p in dst.iterdir()] == ["keep.txt"]
    with pytest.raises(DatasetError, match="outside the source"):
        build_variant(src, src / "inner")
    assert dataset.main([str(src), str(dst)]) == 1


def test_no_task_folders_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="no task folders"):
        build_variant(tmp_path, tmp_path / "out")


def test_the_metadata_lines_go_at_the_end_of_the_table() -> None:
    source = (
        '# head\nschema_version = "1.4"\n\n[metadata]\n"family" = "F4"\n"paper_id" = "x"\n\n[agent]\nt = 1\n'
    )
    text = with_metadata(source, {"answer_schema": '{"type": "object"}', "answer_word_cap": 250})
    assert text == (
        '# head\nschema_version = "1.4"\n\n[metadata]\n"family" = "F4"\n"paper_id" = "x"\n'
        '"answer_schema" = "{\\"type\\": \\"object\\"}"\n"answer_word_cap" = 250\n\n[agent]\nt = 1\n'
    )
    assert tomllib.loads(text)["metadata"]["answer_schema"] == '{"type": "object"}'
    with pytest.raises(DatasetError, match="already holds"):
        with_metadata(text, {"answer_word_cap": 1})
    with pytest.raises(DatasetError, match="no \\[metadata\\]"):
        with_metadata("[task]\nname = 'x'\n", {"answer_word_cap": 1})
