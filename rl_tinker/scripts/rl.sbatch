#!/usr/bin/env bash
# One RL round on Slurm: train, then submit the final weights' Harbor benchmark job (harbor_eval.sbatch) and,
# when jobs/ has none yet, the base weights' job, each a Slurm job of its own.
#
#   sbatch rl_tinker/scripts/rl.sbatch                                   # the defaults below
#   TRAIN=<dataset> TEST=<dataset> TAG=<name> sbatch rl_tinker/scripts/rl.sbatch [extra train key=value ...]
#
# Submit from the repository root; the Slurm log lands in outputs/rl/slurm-<jobid>.out. Every step goes
# through launch.sh, which reads ~/.api_keys (or $API_KEYS) on the node when the step starts, so a key
# rotated while the job waited in the queue is used. Extra arguments go to the training run only.
# To stop the round: scancel <jobid> (the trainer cancels its graders, so no judge call keeps billing).
#
#SBATCH --job-name=p2c-rl
#SBATCH --account=infolab
#SBATCH --partition=il-cpu
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/rl/slurm-%j.out
set -euo pipefail

TRAIN="${TRAIN:-outputs/datasets/m1_atlas_rr106_defs_rewardkit_b1_cut_full}"
TEST="${TEST:-outputs/datasets/m1_bench_defs_rewardkit_b1_cut_full}"
TAG="${TAG:-rr106-b1cutfull}"
SAMPLES="${SAMPLES:-16}"           # the benchmark jobs' answers per held-out task
EVAL="${EVAL:-1}"                  # 1: submit the final weights' benchmark job (and the base's, if missing)
GRADERS="${GRADERS:-16}"           # gradings at once: ~4 CPU-s each; 16 fits the 24 CPUs asked for above
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"                     # Tinker model id, for training and both evaluations
RENDERER="${RENDERER:-qwen3_8_medium_reasoning}"       # e.g. glm5_3_high_reasoning for zai-org/GLM-5.3-Flash:peft:262144
export HARBOR_TELEMETRY=0

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
# The default name says the model and effort (harbor_eval's short names); name a sweep's runs with RUN_NAME,
# since the extra key=value settings are not in it.
short=$(rl_tinker/.venv/bin/python -c '
import sys
from p2c_rl_tinker.harbor_eval import SHORT, benchmark_id, effort_of
print(f"{SHORT[benchmark_id(sys.argv[1])]}-{effort_of(sys.argv[2])}")
' "$MODEL" "$RENDERER")
run="${RUN_NAME:-$TAG-$short-$(date +%Y%m%d-%H%M%S)}"
launch=(bash rl_tinker/scripts/launch.sh)
model=(model_name="$MODEL" renderer_name="$RENDERER")
echo "run $run ($MODEL, $RENDERER) on $(hostname), job ${SLURM_JOB_ID:-none}: train $TRAIN, test $TEST"

"${launch[@]}" train "${model[@]}" run_name="$run" dataset="$TRAIN" test_dataset="$TEST" grader_parallel="$GRADERS" "$@"

# The final weights' benchmark job: a Harbor job of their own (harbor_eval.sbatch), into jobs/. The base
# weights' job is per model, effort, dataset and K, run once and shared by every run: it is submitted only
# when jobs/ does not hold it yet and no queued or running job carries its name (each job's --comment).
# Set EVAL=0 to skip both.
if [[ "$EVAL" == 1 ]]; then
    common="ALL,DATASET=$TEST,K=$SAMPLES,GRADERS=$GRADERS,MODEL=,CHECKPOINT=final,BASE_EFFORT="
    name_of() { rl_tinker/.venv/bin/python -m p2c_rl_tinker.harbor_eval "$@" --dataset "$TEST" -k "$SAMPLES" \
        | sed -n 's/^JOB_NAME=//p'; }
    trained=$(name_of --run "$run")
    sbatch --export="$common,RUN=$run,BASE_OF=" --comment="$trained" rl_tinker/scripts/harbor_eval.sbatch
    base=$(name_of --base-of "$run")
    if [[ -d "jobs/$base" ]]; then
        echo "base weights: jobs/$base exists, not run again"
    elif squeue -h -u "$USER" -o %k | grep -qxF "$base"; then
        echo "base weights: $base is already queued or running"
    else
        sbatch --export="$common,RUN=,BASE_OF=$run" --comment="$base" rl_tinker/scripts/harbor_eval.sbatch
    fi
fi
echo "done: outputs/rl/$run (benchmark jobs submitted to Slurm: squeue -n p2c-harbor-tinker)"
