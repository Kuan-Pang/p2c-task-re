#!/usr/bin/env bash
# Written by p2c_task_re.stages.rewardkit (docs/harbor_native.md): grade the solver's answer with Harbor's
# rewardkit. The criteria are the files beside this one: core/, rationale/, valid_answer.py, reward.toml.
set -euo pipefail
TESTS_DIR="${TESTS_DIR:-/tests}"
VERIFIER_DIR="${VERIFIER_DIR:-/logs/verifier}"
OUTPUT_DIR="${OUTPUT_DIR:-/app/output}"
if [ "$(basename "$OUTPUT_DIR")" != output ]; then
  echo "the answer folder must be named output (the criteria read output/answer.json), not $OUTPUT_DIR" >&2
  exit 2
fi
mkdir -p "$VERIFIER_DIR"
# rewardkit resolves a judge's `files` against the working directory, so grade from the workspace.
cd "$(dirname "$OUTPUT_DIR")"
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export PYTHONDONTWRITEBYTECODE=1

# An unusable answer scores 0 without a judge call (exit 10: reward.json is already written).
gate=0
python3 "$TESTS_DIR/finalize.py" gate "$TESTS_DIR" "$VERIFIER_DIR" output/answer.json || gate=$?
if [ "$gate" -eq 10 ]; then exit 0; fi
if [ "$gate" -ne 0 ]; then exit "$gate"; fi

if command -v rewardkit >/dev/null 2>&1; then
  rewardkit=(rewardkit)
else
  rewardkit=(uvx --python '>=3.12,<3.14' --from 'harbor-rewardkit==0.2.*' rewardkit)
fi
# reward.json counts only once rewardkit has finished and finalize.py has checked it.
discard() {
  status=$?
  rm -f "$VERIFIER_DIR/reward.json"
  exit "$status"
}
"${rewardkit[@]}" "$TESTS_DIR" --workspace . --output "$VERIFIER_DIR/reward.json" \
  --max-concurrent-llm "${REWARDKIT_MAX_CONCURRENT_LLM:-3}" || discard
python3 "$TESTS_DIR/finalize.py" finish "$TESTS_DIR" "$VERIFIER_DIR" output/answer.json || discard
