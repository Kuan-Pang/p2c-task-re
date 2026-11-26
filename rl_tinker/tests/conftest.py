from __future__ import annotations

import functools
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRAIN = REPO / "outputs" / "datasets" / "m1_atlas_rr106_defs_rewardkit"
HELD_OUT = REPO / "outputs" / "datasets" / "m1_bench_defs_rewardkit"
MODEL = "Qwen/Qwen3.8-27B"


def needs(path: Path):
    return pytest.mark.skipif(not path.is_dir(), reason=f"{path} is not built here")


@functools.cache
def tokenizer():
    """The model's tokenizer (from the Hugging Face cache after the first download)."""
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    try:
        return get_tokenizer(MODEL)
    except Exception as exc:  # no network and no cache
        pytest.skip(f"the {MODEL} tokenizer cannot be loaded: {exc}")
