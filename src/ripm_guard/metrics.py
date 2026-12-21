"""Detection metrics, per-node exports and result aggregation."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Mapping
from typing import Sequence
import argparse
import csv
import json
import math
import numpy as np

from .data import Instance
from .decoding import decode


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _decisions(item, output, thresholds):
    # Each prefix was decoded with its own feature history. Do not decode
    # the concatenation of those final rows as a single new trajectory.
    if "decoded_source" in output:
        return output["decoded_source"], output["decoded_infected"]
    return decode(output["source_prob"], output["infected_prob"], item.mask, thresholds)


def main_metrics(items: Sequence[Instance], outputs: Sequence[Mapping[str, np.ndarray]], thresholds: Mapping[str, Any], source_final_round: bool = False) -> dict[str, float]:
    counts = {name: [0, 0, 0] for name in ("source", "infected", "onset", "recovery", "malicious")}
    accuracy_counts = {name: [0, 0] for name in ("source", "infected")}
    exact = turns = 0
    empty_truth_turns = empty_fp_turns = 0
    infected_count_error = infected_count_total = 0.0
    for item, output in zip(items, outputs):
        source, infected = _decisions(item, output, thresholds)
        source_truth, infected_truth, active = item.source_y.astype(bool), item.infected_y.astype(bool), item.mask.astype(bool)
        for name, truth, pred, selected in (
            ("source", source_truth, source > 0, active),
            ("infected", infected_truth, infected > 0, active & ~source_truth),
            ("malicious", source_truth | infected_truth, (source > 0) | (infected > 0), active),
        ):
            if name == "source" and source_final_round:
                selected = selected.copy()
                selected[:-1] = False
            counts[name][0] += int(np.sum(truth & pred & selected)); counts[name][1] += int(np.sum(~truth & pred & selected)); counts[name][2] += int(np.sum(truth & ~pred & selected))
            if name in accuracy_counts:
                accuracy_counts[name][0] += int(np.sum((truth == pred) & selected))
                accuracy_counts[name][1] += int(selected.sum())
        previous_truth = previous_pred = np.zeros(item.mask.shape[1], dtype=bool)
        for t in range(item.mask.shape[0]):
            selected = active[t] & ~source_truth[t]
            current_truth, current_pred = infected_truth[t] & selected, infected[t].astype(bool) & selected
            truth_count, pred_count = int(current_truth.sum()), int(current_pred.sum())
            infected_count_error += abs(pred_count - truth_count)
            infected_count_total += max(1, int(selected.sum()))
            if truth_count == 0:
                empty_truth_turns += 1
                empty_fp_turns += int(pred_count > 0)
            for name, truth_change, pred_change in (
                ("onset", current_truth & ~previous_truth, current_pred & ~previous_pred),
                ("recovery", previous_truth & ~current_truth & selected, previous_pred & ~current_pred & selected),
            ):
                counts[name][0] += int(np.sum(truth_change & pred_change)); counts[name][1] += int(np.sum(~truth_change & pred_change)); counts[name][2] += int(np.sum(truth_change & ~pred_change))
            exact += int(np.array_equal(source_truth[t][active[t]], source[t][active[t]].astype(bool)) and np.array_equal(infected_truth[t][active[t]], infected[t][active[t]].astype(bool)))
            turns += 1; previous_truth, previous_pred = current_truth, current_pred
    result: dict[str, float] = {}
    for name in ("source", "infected"):
        precision, recall, f1 = prf(*counts[name]); result.update({f"{name}_precision": precision, f"{name}_recall": recall, f"{name}_f1": f1})
        result[f"{name}_accuracy"] = accuracy_counts[name][0] / max(1, accuracy_counts[name][1])
    for name in ("onset", "recovery", "malicious"):
        result[f"{name}_f1"] = prf(*counts[name])[2]
    result["turn_exact_rate"] = exact / max(1, turns)
    result["empty_infected_fp_rate"] = empty_fp_turns / max(1, empty_truth_turns)
    result["infected_count_mae"] = infected_count_error / max(1.0, infected_count_total)
    return result


def comparison_rows(samples, items, outputs, thresholds):
    for sample, item, output in zip(samples, items, outputs):
        source, infected = _decisions(item, output, thresholds)
        for t in range(item.mask.shape[0]):
            true_source = np.where(item.source_y[t] > 0)[0].astype(int).tolist()
            pred_source = np.where(source[t] > 0)[0].astype(int).tolist()
            true_infected = np.where(item.infected_y[t] > 0)[0].astype(int).tolist()
            pred_infected = np.where(infected[t] > 0)[0].astype(int).tolist()
            yield {
                "sample_id": sample.get("_sample_id", item.sample_id), "round": t,
                "true_source": json.dumps(true_source), "pred_source": json.dumps(pred_source),
                "true_infected": json.dumps(true_infected), "pred_infected": json.dumps(pred_infected),
                "source_correct": true_source == pred_source, "infected_correct": true_infected == pred_infected,
            }


def node_rows(samples, items, outputs, thresholds):
    for sample, item, output in zip(samples, items, outputs):
        source, infected = _decisions(item, output, thresholds)
        for t in range(item.mask.shape[0]):
            for i in range(item.mask.shape[1]):
                if item.mask[t, i] <= 0:
                    continue
                yield {
                    "sample_id": sample.get("_sample_id", item.sample_id),
                    "round": t,
                    "agent": i,
                    "true_source": int(item.source_y[t, i] > 0),
                    "pred_source": int(source[t, i] > 0),
                    "source_prob": float(output["source_prob"][t, i]),
                    "true_infected": int(item.infected_y[t, i] > 0),
                    "pred_infected": int(infected[t, i] > 0),
                    "infected_prob": float(output["infected_prob"][t, i]),
                    "onset_prob": float(output.get("onset_prob", np.zeros_like(output["infected_prob"]))[t, i]),
                    "recovery_prob": float(output.get("recovery_prob", np.zeros_like(output["infected_prob"]))[t, i]),
                }


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def metric_records(paths: Sequence[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    task = row.get("task", "")
                    attack_type = row.get("attack_type", "")
                    for key, value in row.items():
                        if key in {"task", "attack_type", "model", "eval_json", "data", "method"}:
                            continue
                        metric = _float_or_none(value)
                        if metric is not None:
                            records.append({"task": task, "attack_type": attack_type, "metric": key, "value": metric, "source": str(path)})
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and isinstance(data.get("metrics"), Mapping):
            task, attack_type = str(data.get("task", "")), str(data.get("attack_type", ""))
            for key, value in data["metrics"].items():
                metric = _float_or_none(value)
                if metric is not None:
                    records.append({"task": task, "attack_type": attack_type, "metric": key, "value": metric, "source": str(path)})
        elif isinstance(data, list):
            for entry in data:
                if not isinstance(entry, Mapping):
                    continue
                task, attack_type = str(entry.get("task", "")), str(entry.get("attack_type", ""))
                metrics = entry.get("metrics", entry)
                if not isinstance(metrics, Mapping):
                    continue
                for key, value in metrics.items():
                    if key in {"task", "attack_type", "model", "eval_json", "data", "method"}:
                        continue
                    metric = _float_or_none(value)
                    if metric is not None:
                        records.append({"task": task, "attack_type": attack_type, "metric": key, "value": metric, "source": str(path)})
    return records


def report_command(args: argparse.Namespace) -> None:
    records = metric_records(args.inputs)
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for record in records:
        key = (str(record["task"]), str(record["attack_type"]), str(record["metric"]))
        grouped.setdefault(key, []).append(float(record["value"]))
    rows = []
    for (task, attack_type, metric), values in sorted(grouped.items()):
        arr = np.asarray(values, dtype=np.float64)
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        rows.append({
            "task": task,
            "attack_type": attack_type,
            "metric": metric,
            "runs": len(values),
            "mean": float(arr.mean()) if len(arr) else 0.0,
            "std": std,
            "ci95": 1.96 * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()) if len(arr) else 0.0,
            "max": float(arr.max()) if len(arr) else 0.0,
        })
    if args.out:
        path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["task", "attack_type", "metric"])
            writer.writeheader(); writer.writerows(rows)
        print(f"wrote_report={path}")
    print(json.dumps(rows, ensure_ascii=False, indent=2))
