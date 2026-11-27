"""Run one single-turn verifier in the repository's Harbor venv. Invoked by Grader."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from harbor.environments.base import ExecResult
from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.paths import TrialPaths
from harbor.trial.network_policy import resolve_verifier_phase_policy
from harbor.verifier.verifier import Verifier
from p2c_task_re.harbor_env import LocalEnvironment


class GradingEnvironment(LocalEnvironment):
    """Treat a failed command as a failed attempt, even if it left a partial reward.json."""

    async def exec(self, *args, **kwargs) -> ExecResult:
        result = await super().exec(*args, **kwargs)
        if result.return_code != 0:
            raise RuntimeError(f"Verifier command exited {result.return_code}: {result.stderr}")
        return result


async def verify(task_dir: Path, scratch: Path) -> None:
    # The calling process owns the overall timeout. Cancelling this coroutine lets LocalEnvironment
    # kill and reap the verifier command's process group, which is separate from this process.
    current = asyncio.current_task()
    assert current is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, current.cancel)
    task = Task(task_dir)
    if task.has_steps:
        raise ValueError("The single-turn verifier requires a single-step task")
    definition = resolve_verifier_environment_definition(task.config, task.paths)
    config = definition.config if definition else task.config.environment
    baseline = config.resolve_baseline()
    policy = resolve_verifier_phase_policy(task.config, None, baseline=baseline)
    trial = TrialPaths(scratch)
    trial.mkdir()
    env = GradingEnvironment(
        environment_dir=definition.directory if definition else task.paths.environment_dir,
        environment_name=task.short_name,
        session_id="harbor-verifier-env",
        trial_paths=trial,
        task_env_config=config,
        network_policy=baseline,
        phase_network_policies=[policy],
    )
    env.validate_network_policy_support(policy)
    overrides = {"REWARDKIT_MAX_CONCURRENT_LLM": "1"}
    if judge := os.environ.get("REWARDKIT_JUDGE"):
        overrides["REWARDKIT_JUDGE"] = judge
    try:
        await env.start(force_build=False)
        await env.upload_file(scratch / "app/output/answer.json", "/app/output/answer.json")
        verifier = Verifier(task, trial, env, override_env=overrides)
        with env.with_default_user(task.config.verifier.user):
            async with asyncio.timeout(task.config.verifier.timeout_sec):
                await verifier.verify()
    finally:
        await env.stop(delete=True)


if __name__ == "__main__":
    try:
        asyncio.run(verify(Path(sys.argv[1]), Path(sys.argv[2])))
    except TimeoutError:
        print("Task verifier timeout expired", file=sys.stderr)
        sys.exit(124)
    except asyncio.CancelledError:
        sys.exit(143)
