"""AnalyzeLocalEnvironment: LocalEnvironment opened to one more case, `harbor analyze` with the codex agent.

    uv run python scripts/harbor_analyze_local.py jobs/<job> -a codex -m openai/gpt-6-luna -n 32

`harbor analyze` wraps each trial in a task of its own (the trial and its task copied to /app, a prebuilt
python image, a validator under /tests) and runs an agent on it that reads the copy and writes
/app/analysis.json. LocalEnvironment refuses both halves of that: the image, and any installed agent. This
subclass allows them, and only together: the task must be such a wrapper (environment/trial/trial.log and
tests/validate.py with tests/criteria.json) and the agent must be codex. Every other task or agent still
goes to LocalEnvironment's checks.

**No isolation, as in LocalEnvironment.** Harbor runs codex with --dangerously-bypass-approvals-and-sandbox,
so the commands codex writes run on the host as the invoking user. What narrows it:

- codex is used as installed on the host; Harbor's install step finds it (`codex --version`) and installs
  nothing.
- codex's home (/installed-agent/codex-home) and its key file (/tmp/codex-secrets) map into the
  environment's own folder, which is private (mode 700) and removed when the trial stops, so the user's
  ~/.codex and the host's /tmp are left alone and concurrent trials do not share a home.
- the commands get the host's variables minus any whose name looks like a credential (KEY, TOKEN, SECRET,
  PASSWORD, CREDENTIAL); the one key Harbor passes on purpose (OPENAI_API_KEY) still arrives.
- Harbor rewrites container paths in the command string, the instruction included, so codex is told the
  host paths of its copy and works there.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath

from p2c_task_re.harbor_env import LocalEnvironment

__all__ = ["AnalyzeLocalEnvironment"]

ANALYZE_AGENTS = ("codex",)
# Folders Harbor's codex agent uses outside the container roots, mapped into the environment folder.
AGENT_ROOTS = ("/installed-agent", "/tmp/codex-secrets")
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


class AnalyzeLocalEnvironment(LocalEnvironment):
    """LocalEnvironment that also runs codex on `harbor analyze` wrapper tasks."""

    @staticmethod
    def type() -> str:
        return "p2c-local-analyze"

    def _is_analyze_task(self) -> bool:
        tests = self.environment_dir.parent / "tests"
        return (
            (self.environment_dir / "trial" / "trial.log").is_file()
            and (tests / "validate.py").is_file()
            and (tests / "criteria.json").is_file()
        )

    def _agent_name(self) -> str | None:
        config_path = self.trial_paths.config_path
        if not config_path.exists():
            return None
        agent = json.loads(config_path.read_text(encoding="utf-8")).get("agent") or {}
        return agent.get("import_path") or agent.get("name")

    def _validate_definition(self) -> None:
        if not self._is_analyze_task():
            return super()._validate_definition()
        config = self.task_env_config
        if config.mcp_servers or config.skills_dir:
            raise ValueError(f"{self.environment_name}: analyze tasks give no MCP servers or skills")
        # The wrapper names a prebuilt image only so Harbor uploads environment/ to the workdir; none runs.

    def _build_path_map(self) -> list[tuple[PurePosixPath, Path]]:
        mapping = dict(super()._build_path_map())
        for root in AGENT_ROOTS:
            mapping[PurePosixPath(root)] = self.root / root.lstrip("/")
        return sorted(mapping.items(), key=lambda pair: len(pair[0].parts), reverse=True)

    def _refuse_unsafe_agent(self) -> None:
        if self._is_analyze_task() and self._agent_name() in ANALYZE_AGENTS:
            return
        super()._refuse_unsafe_agent()

    async def start(self, force_build: bool) -> None:
        await super().start(force_build)
        if self._is_analyze_task():
            self.root.chmod(0o700)
            for root in AGENT_ROOTS:
                self.host_path(root).mkdir(parents=True, exist_ok=True)
            await self._upload_environment_dir_after_start()  # the trial and task copies, into /app

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Harbor's analyze test.sh names /tests and /logs/verifier in the file, not through the variables
        this project's tasks read, so the uploaded copy gets the host paths written in."""
        await super().upload_dir(source_dir, target_dir)
        script = self.host_path(target_dir) / "test.sh"
        is_tests = PurePosixPath(target_dir) == PurePosixPath("/tests")
        if is_tests and self._is_analyze_task() and script.is_file():
            script.write_text(self.host_command(script.read_text()))

    def _exec_env(self, env: dict[str, str] | None) -> dict[str, str]:
        merged = super()._exec_env(env)
        passed = self._merge_env(env) or {}
        # A path Harbor passes as a variable (CODEX_HOME=/installed-agent/codex-home) is mapped like one in
        # the command string.
        merged.update({name: self.host_command(v) for name, v in passed.items() if v.startswith("/")})
        return {
            name: value
            for name, value in merged.items()
            if name in passed or not (SECRET_NAME.search(name) and name in os.environ)
        }
