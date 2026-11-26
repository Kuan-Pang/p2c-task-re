"""`harbor analyze` on this cluster: the same command, run in AnalyzeLocalEnvironment instead of a container.

    set -a; source ~/.api_keys >/dev/null 2>&1; set +a
    HARBOR_TELEMETRY=0 uv run python scripts/harbor_analyze_local.py jobs/<job> \
        -a codex -m openai/gpt-6-luna --ak reasoning_effort=high -n 32 --job-name <name>

Every option is `harbor analyze`'s own (`harbor analyze --help`). `--env` takes only Harbor's built-in
environment types, and this cluster has no container runtime, so the script points the analyze job at
p2c_task_re.harbor_analyze_env:AnalyzeLocalEnvironment (keeping any `--ek` options) just before Harbor
creates it. That environment runs codex only, and only on the wrapper tasks analyze builds.
"""

import sys

from harbor.cli.main import app
from harbor.job import Job
from harbor.models.trial.config import EnvironmentConfig

IMPORT_PATH = "p2c_task_re.harbor_analyze_env:AnalyzeLocalEnvironment"
_create = Job.create.__func__


async def _create_local(cls, config, *args, **kwargs):
    config.environment = EnvironmentConfig(import_path=IMPORT_PATH, kwargs=config.environment.kwargs)
    return await _create(cls, config, *args, **kwargs)


Job.create = classmethod(_create_local)

if __name__ == "__main__":
    sys.argv = ["harbor", "analyze", *sys.argv[1:]]
    app()
