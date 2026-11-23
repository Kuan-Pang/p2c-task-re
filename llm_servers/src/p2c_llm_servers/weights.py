"""Download a pinned model revision and check every file against the Hub's own sizes and hashes.

    .venv/bin/llm-server download configs/qwen3.8-27b.yaml

The files land in `model.path`. `WEIGHTS.json`, written there only after every file passed, names the repo,
the revision and each file's size and SHA-256. A server checks it (revision and sizes) before it starts.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from p2c_llm_servers.config import ModelSource

MANIFEST = "WEIGHTS.json"


class WeightsError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob(path: Path) -> str:
    """What git calls the file: the Hub lists this for the small files that are not in LFS."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download(model: ModelSource) -> dict:
    # A public model needs no token, and the Hub's usage reports are not wanted. Read at import.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(model.repo, revision=model.revision, files_metadata=True)
    if info.sha != model.revision:
        raise WeightsError(f"the Hub answers revision {info.sha} for {model.revision}")
    try:
        (model.path / MANIFEST).unlink(missing_ok=True)  # the folder is about to change
    except OSError as error:
        raise WeightsError(f"{model.path} is not yours to change: {error}") from error
    snapshot_download(model.repo, revision=model.revision, local_dir=model.path, max_workers=4)
    return verify(model, {f.rfilename: (f.size, f.lfs.sha256 if f.lfs else f.blob_id) for f in info.siblings})


def verify(model: ModelSource, listed: dict[str, tuple[int, str]]) -> dict:
    """Check `model.path` against {file: (size, sha256 of an LFS file | git blob id)}; write the manifest."""
    manifest_path = model.path / MANIFEST
    manifest_path.unlink(missing_ok=True)

    def check(item: tuple[str, tuple[int, str]]) -> tuple[str, dict]:
        name, (size, wanted) = item
        path = model.path / name
        if not path.is_file() or path.stat().st_size != size:
            raise WeightsError(f"{path}: missing, or not {size} bytes")
        digest = sha256(path)
        if wanted != (digest if len(wanted) == 64 else git_blob(path)):
            raise WeightsError(f"{path}: the content is not what the Hub lists")
        return name, {"bytes": size, "sha256": digest}

    refuse_extra(model.path, set(listed))
    with ThreadPoolExecutor(4) as pool:
        files = dict(pool.map(check, sorted(listed.items())))
    manifest = {"repo": model.repo, "revision": model.revision, "files": files}
    partial = manifest_path.with_suffix(".partial")
    partial.write_text(json.dumps(manifest, indent=1) + "\n")
    partial.replace(manifest_path)
    return manifest


def refuse_extra(folder: Path, wanted: set[str]) -> None:
    """A file of another revision (a template, a generation config) would be read like one of this."""
    found = {
        str(path.relative_to(folder))
        for path in folder.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(folder).parts
    }
    if extra := sorted(found - wanted - {MANIFEST}):
        raise WeightsError(f"{folder} holds files the revision does not have: {', '.join(extra[:5])}")


def check_present(model: ModelSource) -> dict:
    """The quick check at server start: the verified revision, every file there with its size."""
    path = model.path / MANIFEST
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise WeightsError(f"no verified weights at {model.path} (llm-server download): {error}") from error
    if (manifest["repo"], manifest["revision"]) != (model.repo, model.revision):
        raise WeightsError(
            f"{path} is for {manifest['repo']}@{manifest['revision']}, not {model.repo}@{model.revision}"
        )
    refuse_extra(model.path, set(manifest["files"]))
    for name, entry in manifest["files"].items():
        file = model.path / name
        if not file.is_file() or file.stat().st_size != entry["bytes"]:
            raise WeightsError(f"{file}: missing, or not {entry['bytes']} bytes")
    return manifest
