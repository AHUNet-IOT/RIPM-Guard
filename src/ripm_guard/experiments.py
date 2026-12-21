"""Task/attack suites using the common training and evaluation entry points."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import csv
import json

from .constants import METHOD_NAME
from .evaluation import eval_command
from .training import train_command


def suite_command(args: argparse.Namespace) -> None:
    root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = METHOD_NAME.lower().replace("-", "_")
    summary_rows: list[dict[str, Any]] = []

    for task in args.tasks:
        for attack_type in args.attack_types:
            train_json = root / task / f"{attack_type}_train.json"
            eval_json = root / task / f"{attack_type}_test.json"
            if not train_json.exists() or not eval_json.exists():
                print(f"skip task={task} attack_type={attack_type} missing={train_json if not train_json.exists() else eval_json}")
                continue
            stem = f"{task}_{attack_type}_{suffix}"
            model_out = output_dir / f"{stem}.joblib"
            if args.eval_only and not model_out.exists():
                candidates = [
                    path for path in output_dir.glob(f"{task}_{attack_type}_*.joblib")
                    if path.is_file() and not path.is_symlink()
                    and path.with_name(f"{path.stem}_eval.json").is_file()
                ]
                if len(candidates) != 1:
                    raise FileNotFoundError(
                        f"Select a single checkpoint for {task}/{attack_type} with evaluate.py --model"
                    )
                model_out = candidates[0]
            eval_out = output_dir / f"{stem}_eval.json"
            compare_out = output_dir / f"{stem}_compare.csv"
            node_out = output_dir / f"{stem}_node.csv"
            run_args = argparse.Namespace(**vars(args))
            run_args.task = task
            run_args.attack_type = attack_type
            run_args.train_json = [str(train_json)]
            run_args.eval_json = [str(eval_json)]
            run_args.model_out = str(model_out)
            run_args.model = str(model_out)
            run_args.out = str(eval_out)
            run_args.comparison_csv = str(compare_out)
            run_args.node_csv = str(node_out) if args.write_node_csv else None
            print(f"suite_start task={task} attack_type={attack_type}")
            if not args.eval_only:
                train_command(run_args)
            eval_command(run_args)
            result = json.loads(eval_out.read_text(encoding="utf-8"))
            row = {
                "task": task,
                "attack_type": attack_type,
                "model": str(model_out),
                "eval_json": str(eval_json),
            }
            row.update(result.get("metrics", {}))
            summary_rows.append(row)

    if not summary_rows:
        raise FileNotFoundError(f"No requested dataset pair found under {root}")
    summary_path = output_dir / f"summary_{suffix}.csv"
    metric_keys = sorted({key for row in summary_rows for key in row if key not in {"task", "attack_type", "model", "eval_json"}})
    with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "attack_type", "model", "eval_json"] + metric_keys)
        writer.writeheader(); writer.writerows(summary_rows)
    print(f"wrote_summary={summary_path}")
