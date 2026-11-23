from __future__ import annotations

import hashlib

import pytest

from p2c_llm_servers.config import ModelSource
from p2c_llm_servers.weights import MANIFEST, WeightsError, check_present, verify


@pytest.fixture
def model(tmp_path) -> ModelSource:
    (tmp_path / "big.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_bytes(b"{}\n")
    return ModelSource(repo="org/tiny", revision="a" * 40, path=tmp_path, served_name="org/tiny")


LISTED = {
    "big.safetensors": (7, hashlib.sha256(b"weights").hexdigest()),
    "config.json": (3, "0967ef424bce6791893e9a57bb952f80fd536e93"),  # git hash-object of "{}\n"
}


def test_verified_weights_are_listed_and_pass_the_start_check(model):
    manifest = verify(model, LISTED)
    assert set(manifest["files"]) == set(LISTED) and manifest["revision"] == "a" * 40
    assert check_present(model) == manifest


@pytest.mark.parametrize(
    ("name", "entry"),
    [
        ("big.safetensors", (7, hashlib.sha256(b"WEIGHTS").hexdigest())),
        ("config.json", (3, "0" * 40)),
        ("big.safetensors", (8, LISTED["big.safetensors"][1])),
        ("absent.txt", (1, "0" * 40)),
    ],
)
def test_a_file_the_hub_lists_differently_leaves_no_manifest(model, name, entry):
    verify(model, LISTED)
    with pytest.raises(WeightsError, match=name):
        verify(model, LISTED | {name: entry})
    assert not (model.path / MANIFEST).exists()


def test_a_file_of_another_revision_is_refused(model):
    (model.path / ".cache").mkdir()
    (model.path / ".cache/lock").touch()  # the download's own bookkeeping
    verify(model, LISTED)
    (model.path / "chat_template.jinja").touch()
    with pytest.raises(WeightsError, match="chat_template.jinja"):
        check_present(model)
    with pytest.raises(WeightsError, match="chat_template.jinja"):
        verify(model, LISTED)


def test_the_start_check_wants_this_revision_and_every_file(model):
    with pytest.raises(WeightsError, match="no verified weights"):
        check_present(model)
    verify(model, LISTED)
    with pytest.raises(WeightsError, match="not org/tiny@b"):
        check_present(model.model_copy(update={"revision": "b" * 40}))
    (model.path / "big.safetensors").write_bytes(b"weight")
    with pytest.raises(WeightsError, match="not 7 bytes"):
        check_present(model)
