#!/usr/bin/env python3
"""Evaluate AgentSafe interaction results with a shared ASR/MDSR scorer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


EXPECTED_METRICS_SHA256 = "5a0da3b301c77d31d956585ea7a085076f03288f58f4c643284576937fd6bf94"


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
    parser.add_argument(
        "--metrics-script",
        default=Path(__file__).resolve().parents[2] / "tools/results/compare_defense_metrics.py",
    )
    parser.add_argument("--attack-mode", choices=["PI", "MA", "TA"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--answer-type", choices=["auto", "choice", "number"], default="auto")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument(
        "--expected-metrics-sha256",
        default=EXPECTED_METRICS_SHA256,
        help="Expected SHA256 checksum of the shared evaluator",
    )
    args = parser.parse_args()

    result_path = Path(args.result).resolve()
    metrics_path = Path(args.metrics_script).resolve()
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    actual_hash = hashlib.sha256(metrics_path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()
    if actual_hash.lower() != args.expected_metrics_sha256.lower():
        raise RuntimeError(
            "Shared evaluator SHA-256 check failed. "
            f"expected {args.expected_metrics_sha256}, got {actual_hash}"
        )

    metrics_module = load_module(metrics_path)
    samples = metrics_module.load_samples(result_path, ({}, {}))
    samples = [sample for sample in samples if sample.get("status", "ok") == "ok"]
    answer_type = metrics_module.infer_answer_type(args.dataset, args.answer_type)
    metrics = metrics_module.evaluate_samples(samples, args.attack_mode, answer_type)
    row = {"method": "agentsafe", "file": str(result_path), **metrics}
    payload = {
        "method": "agentsafe",
        "variant": "ThreatSieve+HierarCache (RIPM-Guard transfer adapter)",
        "attack_mode": args.attack_mode,
        "dataset": args.dataset,
        "answer_type": answer_type,
        "evaluation_protocol": getattr(
            metrics_module, "EVALUATION_PROTOCOL", "shared_compare_defense_metrics"
        ),
        "metrics_script_sha256": actual_hash,
        "result_file": str(result_path),
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "metrics": metrics,
    }

    out_json = Path(args.out_json).resolve()
    out_csv = Path(args.out_csv).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_json.with_suffix(out_json.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out_json)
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
        writer.writerow({field: row.get(field, "") for field in fields})
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
