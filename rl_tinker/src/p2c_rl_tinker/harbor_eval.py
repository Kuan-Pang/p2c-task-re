"""What one Harbor benchmark job of one set of Tinker weights runs (rl_tinker/scripts/harbor_eval.sbatch).

    python -m p2c_rl_tinker.harbor_eval --model Qwen/Qwen3.8-27B --dataset <dataset> -k 16      # base weights
    python -m p2c_rl_tinker.harbor_eval --run <training run> --dataset <dataset> -k 16          # trained ones
    python -m p2c_rl_tinker.harbor_eval --base-of <training run> --dataset <dataset> -k 16      # its base

prints shell assignments the batch script evaluates:

    TINKER_MODEL   the Tinker model id the server samples (GLM-5.3 is only served as `...:peft:262144`)
    SERVED_NAME    the model id requests name: the base id, or `<base id>+<run>` for trained weights, so that
                   Harbor's model is `tinker/<SERVED_NAME>` (harbor_agent.TRAINED)
    MODEL_PATH     the run's sampler weights (checkpoints.jsonl, the `final` entry or `--checkpoint`), or ""
    EFFORT         the effort the run trained at (its renderer), or the base model's roster effort (or
                   `--effort`, to match a run trained at another one)
    TINKER_PROJECT_ID  the Tinker project the server's session opens in: the run's own (a session can only
                   load checkpoints of its project; "" for a run that recorded none, which trained in the
                   organization's default project), or p2c-post-train for base weights
    JOB_NAME       `<dataset>-tinker-<model>-<effort>-base-k<K>` for base weights and
                   `<dataset>-tinker-<run>-k<K>` for trained ones: one job per set of weights, so a base
                   job is run once per model, effort, dataset and K and every trained run is compared to it

A run's model, renderer and weights come from its own folder (outputs/rl/<run>/p2c_config.json and
checkpoints.jsonl), never from flags, so a job cannot pair one run's name with another's weights.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

# The id the benchmark names a Tinker model by (bench_tinker.yaml) and the id Tinker serves it under.
TINKER_IDS = {
    "Qwen/Qwen3.8-27B": "Qwen/Qwen3.8-27B",
    "zai-org/GLM-5.3-Flash": "zai-org/GLM-5.3-Flash:peft:262144",
}
# A renderer's effort (the runs' renderer names end in _<effort>_reasoning).
SHORT = {"Qwen/Qwen3.8-27B": "qwen38-27b", "zai-org/GLM-5.3-Flash": "glm53flash"}
# The base models' efforts, as configs/models/bench_tinker.yaml lists them.
BASE_EFFORT = {"Qwen/Qwen3.8-27B": "medium", "zai-org/GLM-5.3-Flash": "high"}
RUNS = Path("outputs/rl")
TINKER_PROJECT = "6a7056d4-646e-4076-8e7b-7f09efc24a3f"  # p2c-post-train (train.TINKER_PROJECT)
TRAINED = "+"  # harbor_agent.TRAINED


def benchmark_id(tinker_model: str) -> str:
    for name, served in TINKER_IDS.items():
        if tinker_model in (name, served):
            return name
    raise SystemExit(f"{tinker_model!r} is not a Tinker model of bench_tinker.yaml ({', '.join(TINKER_IDS)})")


def effort_of(renderer: str) -> str:
    parts = renderer.split("_")
    if len(parts) < 3 or parts[-1] != "reasoning":
        raise SystemExit(f"cannot read an effort from the renderer {renderer!r}")
    return parts[-2]


def dataset_tag(dataset: str) -> str:
    return Path(dataset).name.replace("_rewardkit", "").replace("_", "-")


def resolve(
    dataset: str,
    k: int,
    model: str | None = None,
    run: str | None = None,
    checkpoint: str = "final",
    effort: str | None = None,
) -> dict[str, str]:
    if (model is None) == (run is None):
        raise SystemExit("give exactly one of --model (base weights) and --run (a training run's weights)")
    if run is not None:
        folder = RUNS / run
        config = json.loads((folder / "p2c_config.json").read_text())["cli"]
        name = benchmark_id(config["model_name"])
        rows = [json.loads(line) for line in (folder / "checkpoints.jsonl").read_text().splitlines() if line]
        paths = [
            row["sampler_path"] for row in rows if row.get("name") == checkpoint and row.get("sampler_path")
        ]
        if not paths:
            raise SystemExit(f"{folder}/checkpoints.jsonl has no sampler weights named {checkpoint!r}")
        tag = run if checkpoint == "final" else f"{run}-{checkpoint}"
        if "__" in tag:
            raise SystemExit(f"{tag!r} holds '__', which Harbor splits its result keys on")
        if effort is not None:
            raise SystemExit("--effort is for base weights; a run is evaluated at the effort it trained at")
        return {
            "TINKER_MODEL": config["model_name"],
            "SERVED_NAME": f"{name}{TRAINED}{tag}",
            "MODEL_PATH": paths[-1],
            # A run recorded with no project trained in the organization's default one: "" (no project_id).
            "TINKER_PROJECT_ID": config.get("tinker_project_id") or "",
            "EFFORT": effort_of(config["renderer_name"]),
            "JOB_NAME": f"{dataset_tag(dataset)}-tinker-{tag}-k{k}",
        }
    name = benchmark_id(model)
    effort = effort or BASE_EFFORT[name]
    return {
        "TINKER_MODEL": TINKER_IDS[name],
        "SERVED_NAME": name,
        "MODEL_PATH": "",
        "TINKER_PROJECT_ID": TINKER_PROJECT,
        "EFFORT": effort,
        "JOB_NAME": f"{dataset_tag(dataset)}-tinker-{SHORT[name]}-{effort}-base-k{k}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("-k", type=int, required=True)
    parser.add_argument("--model", help="a base model: " + ", ".join(TINKER_IDS))
    parser.add_argument("--run", help="a training run under outputs/rl")
    parser.add_argument(
        "--base-of", help="the base weights a training run is compared with (its model and effort)"
    )
    parser.add_argument("--checkpoint", default="final", help="checkpoints.jsonl entry name (default final)")
    parser.add_argument("--effort", help="base weights only: an effort other than bench_tinker.yaml's")
    args = parser.parse_args(argv)
    if args.base_of:
        if args.model or args.run or args.effort:
            raise SystemExit(
                "--base-of takes the model and effort from the run: give no --model, --run or --effort"
            )
        config = json.loads((RUNS / args.base_of / "p2c_config.json").read_text())["cli"]
        args.model, args.effort = benchmark_id(config["model_name"]), effort_of(config["renderer_name"])
    values = resolve(args.dataset, args.k, args.model, args.run, args.checkpoint, args.effort)
    for key, value in values.items():
        print(f"{key}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
