#!/usr/bin/env bash
# One Harbor benchmark job for one set of Tinker weights, on Slurm: a Tinker-backed server of ours
# (p2c-tinker-server, the `tinker` provider) on the job's own node, and `harbor run` against it into jobs/.
#
#   MODEL=Qwen/Qwen3.8-27B sbatch rl_tinker/scripts/harbor_eval.sbatch             # base weights
#   RUN=<outputs/rl run> sbatch rl_tinker/scripts/harbor_eval.sbatch                # a training run's final weights
#   RUN=<run> CHECKPOINT=000018 sbatch rl_tinker/scripts/harbor_eval.sbatch          # one of its saved checkpoints
#   BASE_OF=<run> sbatch rl_tinker/scripts/harbor_eval.sbatch                       # the base that run started from
#
# One job per set of weights: a base model's job (per model, effort, dataset and K) is run once, and every
# trained run is compared with it. The job name says which weights (p2c_rl_tinker.harbor_eval) and the model
# is `tinker/<base id>` or `tinker/<base id>+<run>` in `harbor view jobs`. A job whose folder is already in
# jobs/ is resumed (its unfinished trials run, at the concurrency it was started with), not run again, and
# a job already being run by another Slurm job is not started twice (the lock in outputs/rl/harbor/<job>/).
# If the server dies mid-job, Harbor is stopped and the job fails; resubmit it to resume.
#
# Submit from the repository root. The Slurm log lands in outputs/rl/slurm-harbor-<jobid>.out; the server's
# log, the roster and the job config in outputs/rl/harbor/<job name>/. Grading is CPU-bound (about 4 CPU-s a
# grade): GRADERS graders at once fit the CPUs asked for below. Keys come from ~/.api_keys (or $API_KEYS):
# TINKER_API_KEY for sampling, ANTHROPIC_API_KEY for the judge.
#
#SBATCH --job-name=p2c-harbor-tinker
#SBATCH --account=infolab
#SBATCH --partition=il-cpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/rl/slurm-harbor-%j.out
set -euo pipefail

DATASET="${DATASET:-outputs/datasets/m1_bench_defs_rewardkit_b1_cut_full}"
K="${K:-16}"                       # answers per task
N="${N:-96}"                       # trials in flight; judging waits for a grader (GRADERS)
GRADERS="${GRADERS:-16}"           # gradings at once in the whole job
MODEL="${MODEL:-}"                 # base weights: Qwen/Qwen3.8-27B or zai-org/GLM-5.3-Flash
RUN="${RUN:-}"                     # or a training run's weights (outputs/rl/<run>)
CHECKPOINT="${CHECKPOINT:-final}"  # which of the run's checkpoints.jsonl entries
BASE_OF="${BASE_OF:-}"             # or the base weights a training run is compared with (its model, effort)
BASE_EFFORT="${BASE_EFFORT:-}"     # base weights only: an effort other than bench_tinker.yaml's
API_KEYS="${API_KEYS:-$HOME/.api_keys}"
export HARBOR_TELEMETRY=0

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
py=rl_tinker/.venv/bin/python
args=(--dataset "$DATASET" -k "$K")
if [[ -n "$RUN" ]]; then
  args+=(--run "$RUN" --checkpoint "$CHECKPOINT")
elif [[ -n "$BASE_OF" ]]; then
  args+=(--base-of "$BASE_OF")
else
  args+=(--model "$MODEL")
fi
if [[ -n "$BASE_EFFORT" ]]; then args+=(--effort "$BASE_EFFORT"); fi
resolved=$("$py" -m p2c_rl_tinker.harbor_eval "${args[@]}")
eval "$resolved"
export TINKER_PROJECT_ID
work="outputs/rl/harbor/$JOB_NAME"
mkdir -p "$work"
echo "job $JOB_NAME on $(hostname), slurm ${SLURM_JOB_ID:-none}: tinker/$SERVED_NAME at $EFFORT, $DATASET, k$K"

# One copy of a job at a time: a second copy would resume the folder under the first and rerun (and delete)
# its trials in flight. The lock names the Slurm job holding it; a lock whose job is gone is taken over.
lock="$work/running"
if ! mkdir "$lock" 2>/dev/null; then
  owner=$(cat "$lock/slurm" 2>/dev/null || true)
  if [[ -n "$owner" ]] && squeue -h -j "$owner" 2>/dev/null | grep -q .; then
    echo "$JOB_NAME is being run by Slurm job $owner: not starting a second copy"
    exit 0
  fi
  echo "taking over the lock of Slurm job ${owner:-unknown}, which is no longer running"
fi
echo "${SLURM_JOB_ID:-}" > "$lock/slurm"
server=""
trap 'if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; fi; rm -rf "$lock"' EXIT
echo "$resolved" > "$work/weights.env"

set +x
set -a
source "$API_KEYS" >/dev/null 2>&1 || { echo "Could not load the API key file." >&2; exit 1; }
set +a
for key in TINKER_API_KEY ANTHROPIC_API_KEY; do
  if [[ -z "${!key:-}" ]]; then echo "The API key file did not set $key." >&2; exit 1; fi
done

port=$("$py" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
P2C_TINKER_API_KEY=$("$py" -c 'import secrets; print(secrets.token_hex(24))')
export P2C_TINKER_API_KEY P2C_TINKER_BASE_URL="http://127.0.0.1:$port/v1"
server_args=(--base-model "$TINKER_MODEL" --served-name "$SERVED_NAME" --port "$port")
if [[ -n "$MODEL_PATH" ]]; then server_args+=(--model-path "$MODEL_PATH"); fi
rl_tinker/.venv/bin/p2c-tinker-server "${server_args[@]}" >> "$work/server.log" 2>&1 &
server=$!
ours() {  # our server, alive, and serving our model with our key (not another job's on a reused port)
  kill -0 "$server" 2>/dev/null &&
    curl -sf -H "Authorization: Bearer $P2C_TINKER_API_KEY" "$P2C_TINKER_BASE_URL/models" 2>/dev/null |
      "$py" -c 'import json, sys; sys.exit(json.load(sys.stdin)["data"][0]["id"] != sys.argv[1])' "$SERVED_NAME"
}
for _ in $(seq 1 120); do
  if ours; then break; fi
  if ! kill -0 "$server" 2>/dev/null; then echo "the server exited; see $work/server.log" >&2; exit 1; fi
  sleep 5
done
ours || { echo "the server did not come up; see $work/server.log" >&2; exit 1; }
echo "server up on port $port"

if [[ -d "jobs/$JOB_NAME" ]]; then
  echo "jobs/$JOB_NAME exists: resuming it, at the concurrency and graders it was started with:"
  "$py" -c 'import json, sys; c = json.load(open(sys.argv[1])); print("  n_concurrent_trials", c["n_concurrent_trials"], "max_graders", c["environment"]["kwargs"].get("max_graders"))' \
      "jobs/$JOB_NAME/config.json" || true
  harbor=(uv run --extra harbor harbor job resume -p "jobs/$JOB_NAME"
          -f CancelledError -f RewardFileNotFoundError -f ApiError -f VerifierTimeoutError)
else
  # The roster names this one model with its bench_tinker.yaml settings (a trained run's are its base's).
  uv run --extra harbor python - "$SERVED_NAME" "$work/roster.yaml" <<'PY'
import sys
import yaml
from p2c_task_re.harbor_agent import solver_spec
name, out = sys.argv[1:]
spec = solver_spec(f"tinker/{name}")
entry = spec.model_dump(mode="json", exclude_none=True)
entry["price_per_mtok"] = {k: v for k, v in entry["price_per_mtok"].items() if v is not None}
open(out, "w").write(yaml.safe_dump({"roles": {"bench": [entry]}}, sort_keys=False))
PY
  uv run --extra harbor python -m p2c_task_re.harbor_job "$work/job.yaml" --dataset "$DATASET" \
      --roster "$work/roster.yaml" --effort "$EFFORT" --job-name "$JOB_NAME" -n "$N" -k "$K"
  harbor=(uv run --extra harbor harbor run -c "$work/job.yaml" -y --ek "max_graders=$GRADERS"
          --ve REWARDKIT_MAX_CONCURRENT_LLM=1)
fi

# Harbor runs while the server lives. A server that dies mid-job would turn every remaining trial into a
# failed call: stop Harbor instead (its trials in flight end as CancelledError) and fail, so that a resubmit
# resumes the job.
"${harbor[@]}" &
harbor_pid=$!
while kill -0 "$harbor_pid" 2>/dev/null; do
  if ! kill -0 "$server" 2>/dev/null; then
    echo "the server died during the job (see $work/server.log): stopping Harbor; resubmit to resume" >&2
    kill -INT "$harbor_pid" 2>/dev/null || true
    wait "$harbor_pid" || true
    exit 1
  fi
  sleep 20
done
wait "$harbor_pid"
curl -sf "http://127.0.0.1:$port/health" || true
echo
echo "done: jobs/$JOB_NAME"
