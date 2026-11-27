import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("command", ["train", "eval"])
def test_launcher_loads_current_key_file_for_each_invocation(tmp_path, command):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launch = scripts / "launch.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts/launch.sh", launch)
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    entrypoint = bin_dir / f"p2c-rl-{command}"
    entrypoint.write_text(
        '#!/bin/bash\n[[ "$1" == "verifier_backend=harbor" && "$ANTHROPIC_API_KEY" == "$2" ]]\n'
    )
    entrypoint.chmod(0o700)
    key_file = tmp_path / "keys"
    env = {**os.environ, "ANTHROPIC_API_KEY": "stale-test-value", "API_KEYS": str(key_file)}
    for value in ("test-first", "test-rotated"):
        key_file.write_text(f'ANTHROPIC_API_KEY="${{ANTHROPIC_API_KEY:-{value}}}"\necho hidden-output\n')
        done = subprocess.run(["bash", launch, command, value], env=env, capture_output=True, check=True)
        assert not done.stdout and not done.stderr
    key_file.write_text("")
    done = subprocess.run(["bash", launch, command, "stale-test-value"], env=env, capture_output=True)
    assert done.returncode != 0 and b"did not set ANTHROPIC_API_KEY" in done.stderr
