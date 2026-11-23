"""The parts of scripts/atlas_extend.py that need neither /lfs nor the papers2cells environment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "atlas_extend.py"


@pytest.fixture(scope="module")
def extend():
    spec = importlib.util.spec_from_file_location("atlas_extend_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("setting", "context", "want"),
    [
        ("ex_vivo", "primary cells, 24 h in culture", "in_vitro"),
        ("ex_vivo", "", "in_vitro"),
        ("ex_vivo", "tissue slices kept ex vivo", "ex_vivo"),
        ("ex_vivo", "Ex-vivo perfusion", "ex_vivo"),
        ("ex_vivo", "exvivo stimulation", "ex_vivo"),
        ("in_vivo", "cells taken out and stimulated ex vivo", "in_vivo"),
        ("in_vitro", "ex vivo", "in_vitro"),
        ("organoid", "primary cells in culture", "organoid"),
    ],
)
def test_ex_vivo_stays_only_where_the_context_says_so(extend, setting, context, want):
    assert extend.atlas_setting(setting, context) == want


def test_stored_responses_are_read_line_by_line_and_failed_ones_left_out(extend, tmp_path):
    path = tmp_path / "raw.jsonl"
    stored = [
        {"request_id": "a", "ok": False, "note": ""},
        {"request_id": "a", "ok": True, "note": "one\u2028line"},  # splitlines() would cut it here
        {"request_id": "b", "ok": False, "note": ""},
    ]
    lines = (json.dumps(item, ensure_ascii=False) + "\n" for item in stored)
    path.write_text("".join(lines), encoding="utf-8")
    assert extend.read_raw(path) == {"a": stored[1]}
    assert extend.read_raw(tmp_path / "absent.jsonl") == {}
