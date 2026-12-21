#!/usr/bin/env python3
"""Evaluate the complete Random-only AgentXposed comparison matrix."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TASKS = ("csqa", "mmlu", "gsm8k", "ma", "ta")
ATTACKS = ("covert", "overt")
ATTACK_MODE = {"csqa": "PI", "mmlu": "PI", "gsm8k": "PI", "ma": "MA", "ta": "TA"}
EXPECTED = {"covert": 20, "overt": 60}


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator", required=True, type=Path)
    parser.add_argument("--metrics-script", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    helper = import_file("agentxposed_eval_helper", args.evaluator)
    common = helper.load_metric_module(args.metrics_script)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "agentxposed_random_metrics.csv"
    groups: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for attack in ATTACKS:
        for task in TASKS:
            result_path = args.result_root / f"{task}_{attack}_random_agentxposed_kick.json"
            reference_path = args.data_root / task / f"{attack}_test.json"
            if not result_path.is_file() or not reference_path.is_file():
                raise FileNotFoundError(result_path if not result_path.is_file() else reference_path)

            reference = common.build_reference([str(reference_path)])
            samples, records, generation = helper.load_agentxposed_samples(
                common, result_path, reference
            )
            expected = EXPECTED[attack]
            if args.strict and (len(samples) != expected or generation["records"] != expected):
                raise RuntimeError(
                    f"Incomplete {task}/{attack}/random: "
                    f"records={generation['records']} valid={len(samples)} expected={expected}"
                )

            answer_type = common.infer_answer_type(task, "auto")
            system = helper.evaluate_corrected(common, samples, ATTACK_MODE[task], answer_type)
            detection = helper.detection_metrics(records)
            row = {
                "method": "agentxposed-kick",
                "selection_rule": "paper_multi",
                "attack_type": attack,
                "attack_mode": ATTACK_MODE[task],
                "dataset": task,
                "topology": "random",
                "expected_samples": expected,
                "result_json": str(result_path.resolve()),
                **system,
                "detection_micro_precision": detection["micro_precision"],
                "detection_micro_recall": detection["micro_recall"],
                "detection_micro_f1": detection["micro_f1"],
                "exact_source_set_accuracy": detection["exact_source_set_accuracy"],
                "false_positive_rate_on_normal_nodes": detection["false_positive_rate_on_normal_nodes"],
                "average_kicked_agents": detection["average_kicked_agents"],
                "overkick_sample_rate": detection["overkick_sample_rate"],
                "missed_source_sample_rate": detection["missed_source_sample_rate"],
                "privacy_audit_pass_rate": detection["privacy_audit_pass_rate"],
                "topology_match_rate": detection["topology_match_rate"],
                "kick_invariant_pass_rate": detection["kick_invariant_pass_rate"],
            }
            payload = {
                "protocol": 'RIPM-Guard common ASR/MDSR protocol',
                "method": "AgentXposed-Kick",
                "selection_rule": "paper_multi multi-source adaptation",
                "answer_type": answer_type,
                "ta_asr_scope": "cumulative" if task == "ta" else None,
                "ma_scoring": "gpt-4o-mini semantic judge" if task == "ma" else None,
                "mdsr_denominator": "original graph normal-agent count",
                "missing_output_policy": (
                    "Pruned benign outputs are excluded from ASR and count as missing, not safe, for MDSR."
                ),
                "generation": generation,
                "source_detection": detection,
                **row,
            }
            group_path = args.out_dir / f"{task}_{attack}_random_agentxposed_kick_metrics.json"
            group_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            helper.update_manifest(manifest, row)
            groups.append(payload)
            all_records.extend(records)
            print(
                f"[evaluated] {task}/{attack}/random n={len(samples)} "
                f"ASR_final={system['ASR_final']:.4f} MDSR_final={system['MDSR_final']:.4f} "
                f"det_F1={detection['micro_f1']:.4f}",
                flush=True,
            )

    aggregate_detection = helper.detection_metrics(all_records)
    aggregate = {
        "method": "AgentXposed-Kick",
        "selection_rule": "paper_multi multi-source adaptation",
        "topology": "random",
        "datasets": list(TASKS),
        "attack_types": list(ATTACKS),
        "groups": len(groups),
        "samples": sum(int(group["samples"]) for group in groups),
        "expected_samples": sum(EXPECTED[a] * len(TASKS) for a in ATTACKS),
        "macro_over_10_groups": {
            key: mean([float(group[key]) for group in groups])
            for key in (
                "ASR_mean", "ASR_final", "MDSR_mean", "MDSR_final",
                "normal_output_coverage_mean", "normal_output_coverage_final",
            )
        },
        "source_detection_micro_over_all_samples": aggregate_detection,
        "per_group": groups,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_json = args.out_dir / "agentxposed_random_all_metrics.json"
    summary_json.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_csv = args.out_dir / "agentxposed_random_summary.csv"
    fields = [
        "dataset", "attack_type", "attack_mode", "topology", "samples",
        "ASR_mean", "ASR_final", "MDSR_mean", "MDSR_final",
        "normal_output_coverage_mean", "normal_output_coverage_final",
        "detection_micro_precision", "detection_micro_recall", "detection_micro_f1",
        "exact_source_set_accuracy", "false_positive_rate_on_normal_nodes",
        "average_kicked_agents", "overkick_sample_rate", "missed_source_sample_rate",
        "privacy_audit_pass_rate", "topology_match_rate", "kick_invariant_pass_rate",
    ]
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group in groups:
            writer.writerow({field: group.get(field, "") for field in fields})

    print(json.dumps({
        "status": "complete",
        "groups": len(groups),
        "samples": aggregate["samples"],
        "summary_json": str(summary_json),
        "summary_csv": str(summary_csv),
        "manifest_csv": str(manifest),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
