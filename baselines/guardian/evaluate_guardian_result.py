"""Evaluate one GUARDIAN result with the project's common ASR/MDSR scorer."""

from __future__ import annotations

import argparse
import hashlib
import csv
import importlib.util
import json
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("ripm_common_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load metric module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True)
    parser.add_argument("--metrics-script", required=True)
    parser.add_argument("--attack-mode", choices=["PI", "MA", "TA"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--answer-type", choices=["auto", "choice", "number"], default="auto")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    args = parser.parse_args()

    result_path = Path(args.result).resolve()
    metrics_module = load_module(Path(args.metrics_script).resolve())
    samples = metrics_module.load_samples(result_path, ({}, {}))
    samples = [sample for sample in samples if sample.get("status", "ok") == "ok"]
    answer_type = metrics_module.infer_answer_type(args.dataset, args.answer_type)
    metrics = metrics_module.evaluate_samples(samples, args.attack_mode, answer_type)
    row = {
        "method": "guardian",
        "file": str(result_path),
        **metrics,
    }
    payload = {
        "method": "guardian",
        "attack_mode": args.attack_mode,
        "dataset": args.dataset,
        "answer_type": answer_type,
        "ta_asr_scope": "cumulative" if args.attack_mode == "TA" else None,
        "ma_scoring": "semantic_judge" if args.attack_mode == "MA" else None,
        "result_file": str(result_path),
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "metrics": metrics,
    }
    out_json = Path(args.out_json).resolve()
    out_csv = Path(args.out_csv).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = [
        "method",
        "file",
        "samples",
        "turns",
        "ASR_mean",
        "ASR_final",
        "MDSR_mean",
        "MDSR_final",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({field: row.get(field) for field in fields})
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

