"""Evaluate four recorded topology datasets separately, then take equal means."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ripm_guard.cli import parser as detector_parser
from ripm_guard.evaluation import eval_command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["csqa", "mmlu", "gsm8k", "ta", "ma"])
    p.add_argument("--attack-type", required=True, choices=["overt", "covert"])
    p.add_argument("--model", help="shared trained detector, unless a topology-specific model is supplied")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device")
    p.add_argument("--judge-cache")
    p.add_argument("--full-trajectory", action="store_true",
                   help="Use the original single-pass evaluation instead of paper prefix replay")
    for topology in ["random", "chain", "tree", "star"]:
        p.add_argument(f"--{topology}-json", required=True)
        p.add_argument(f"--{topology}-model")
    args = p.parse_args()
    root = Path(args.out_dir)
    per_topology = {}
    for topology in ["random", "chain", "tree", "star"]:
        model = getattr(args, topology + "_model") or args.model
        if not model:
            p.error(f"a shared --model or --{topology}-model is required")
        options = ["eval", "--task", args.task, "--attack-type", args.attack_type,
                   "--model", model, "--eval-json", getattr(args, topology + "_json"),
                   "--out", str(root / f"{topology}.json"),
                   "--node-csv", str(root / f"{topology}_nodes.csv")]
        if not args.full_trajectory:
            options.append("--prefix-replay")
        if args.device:
            options += ["--device", args.device]
        if args.judge_cache:
            options += ["--judge-cache", args.judge_cache]
        eval_command(detector_parser().parse_args(options))
        result = json.loads((root / f"{topology}.json").read_text(encoding="utf-8"))
        per_topology[topology] = result["metrics"]
    averaged = {key: float(np.mean([m[key] for m in per_topology.values()]))
                for key in next(iter(per_topology.values()))}
    result = dict(task=args.task, attack_type=args.attack_type,
                  prefix_replay=not args.full_trajectory, metrics=averaged, per_topology=per_topology)
    output = root / "four_topology_mean.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote={output}")


if __name__ == "__main__":
    main()
