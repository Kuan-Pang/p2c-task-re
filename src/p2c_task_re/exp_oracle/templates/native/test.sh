#!/usr/bin/env bash
# Written by p2c_task_re.exp_oracle.native_tasks: grade the solver's answer with Harbor's rewardkit. The one
# criterion is core/answer.py (the choice against gold.json; no judge is called); reward.toml makes it the
# reward.
set -euo pipefail
TESTS_DIR="${TESTS_DIR:-/tests}"
VERIFIER_DIR="${VERIFIER_DIR:-/logs/verifier}"
OUTPUT_DIR="${OUTPUT_DIR:-/app/output}"
if [ "$(basename "$OUTPUT_DIR")" != output ]; then
  echo "the answer folder must be named output (the criterion reads output/answer.json), not $OUTPUT_DIR" >&2
  exit 2
fi
mkdir -p "$VERIFIER_DIR"
# The criterion reads output/answer.json relative to the workspace.
cd "$(dirname "$OUTPUT_DIR")"
export PYTHONDONTWRITEBYTECODE=1

if command -v rewardkit >/dev/null 2>&1; then
  rewardkit=(rewardkit)
else
  rewardkit=(uvx --python '>=3.12,<3.14' --from 'harbor-rewardkit==0.2.*' rewardkit)
fi
# reward.json counts only when rewardkit finished.
discard() {
  status=$?
  rm -f "$VERIFIER_DIR/reward.json"
  exit "$status"
}
"${rewardkit[@]}" "$TESTS_DIR" --workspace . --output "$VERIFIER_DIR/reward.json" || discard
