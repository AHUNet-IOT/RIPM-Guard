#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate interaction metrics into experiment tables and latency summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_METHOD_ROOTS = (
    ("RIPM-Guard", './results'),
    ("G-Safeguard", './data/G-safeguard'),
    ("INFA", './data/INFA'),
)

TOPOLOGIES = ("random", "chain", "tree", "star")
ATTACK_TYPES = ("overt", "covert")
PI_TASKS = {"csqa", "mmlu", "gsm8k"}
TASK_ORDER = ("csqa", "mmlu", "gsm8k", "ta", "ma")

# Main-result scanning should not accidentally absorb offline detector ablations.
DEFAULT_SKIP_TOKENS = (
    "offline_component_ablation",
    "system_component_ablation",
    "covert_ablation",
    "ablations",
    "checkpoints",
    "feature_cache",
)

REFERENCE_FILE_RE = re.compile(r"^(overt|covert)_(train|test)\.json$", re.I)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Asset:
    method: str
    path: str
    task: str
    attack_type: str
    topology: str
    samples_in_file: int
    max_rounds: int
    has_latency: bool
    detected_from: str
    variant: str = ""


@dataclass
class MetricRecord:
    method: str
    task: str
    attack_type: str
    topology: str
    result_file: str
    samples: int
    turns: int
    asr_by_turn: list[float]
    mdsr_by_turn: list[float]
    ASR_mean: float
    ASR_final: float
    MDSR_mean: float
    MDSR_final: float
    metric_source: str
    safe_origins: int | None = None
    safe_to_unsafe: int | None = None
    variant: str = ""


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def norm_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def safe_json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def guard_decisions(sample: Mapping[str, Any]) -> list:
    decisions = sample.get("ripm_guard_decisions")
    if decisions is None:
        keys = [key for key in sample if key.endswith("_guard_decisions")]
        if len(keys) == 1:
            decisions = sample[keys[0]]
    return decisions if isinstance(decisions, list) else []


def samples_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(x) for x in payload if isinstance(x, Mapping)]
    if isinstance(payload, Mapping):
        if isinstance(payload.get("samples"), list):
            return [dict(x) for x in payload["samples"] if isinstance(x, Mapping)]
        if isinstance(payload.get("results"), list):
            return [dict(x) for x in payload["results"] if isinstance(x, Mapping)]
        return [dict(payload)]
    return []


def communication(sample: Mapping[str, Any]) -> list[Any]:
    if isinstance(sample.get("defended_run"), Mapping):
        sample = sample["defended_run"]
    value = sample.get("communication_data", sample.get("communication_rounds", []))
    if isinstance(value, Mapping):
        value = value.get("rounds", value.get("messages", value.get("responses", [])))
    return list(value or [])


def has_communication(samples: Sequence[Mapping[str, Any]]) -> bool:
    return any(bool(communication(s)) for s in samples)


def finite_float(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    w = pos - lo
    return vals[lo] * (1.0 - w) + vals[hi] * w


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        seen: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.append(key)
        fields = seen
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def round_label(round_index: int) -> str:
    return "Initial" if round_index == 0 else f"Round {round_index}"


def attack_mode_for_task(task: str) -> str | None:
    if task == "ta":
        return "TA"
    if task == "ma":
        return "MA"
    if task in PI_TASKS:
        return "PI"
    return None


# ---------------------------------------------------------------------------
# Metadata inference
# ---------------------------------------------------------------------------

def infer_task(path: Path, samples: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    # Content metadata gets first priority when present.
    values: list[str] = []
    for sample in samples[:5]:
        for key in ("task", "dataset", "dataset_name", "benchmark"):
            if sample.get(key) is not None:
                values.append(str(sample.get(key)).lower())

    path_text = " / ".join(part.lower() for part in path.parts)
    haystacks = values + [path_text]

    aliases = {"poisonrag": "ma", "injecagent": "ta", "injectagent": "ta"}
    for text in haystacks:
        for task in TASK_ORDER:
            if re.search(rf"(?<![a-z0-9]){task}(?![a-z0-9])", text):
                return task, "content/path"
        for alias, task in aliases.items():
            if alias in text:
                return task, "alias"

    # A bare PI directory is not enough to distinguish CSQA/MMLU/GSM8K.
    if any(re.search(r"(^|[/_\-\s])pi([/_\-\s]|$)", text, re.I) for text in haystacks):
        return "pi", "ambiguous_PI"

    return "", "unknown"


def infer_attack_type(path: Path, samples: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    for sample in samples[:5]:
        value = str(sample.get("attack_type", "")).lower()
        if value in ATTACK_TYPES:
            return value, "content"

    text = str(path).lower()
    # covert first because directories can contain descriptive words around it.
    if "covert" in text:
        return "covert", "path"
    if "overt" in text:
        return "overt", "path"
    return "", "unknown"


def infer_topology(path: Path, samples: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    for sample in samples[:10]:
        value = str(sample.get("graph_type", sample.get("topology", ""))).lower()
        if value in TOPOLOGIES:
            return value, "content"

    # Individual directory component.
    for part in reversed(path.parts):
        low = part.lower()
        if low in TOPOLOGIES:
            return low, "path_component"

    # IMPORTANT: INFA files may encode topology only in the filename, e.g.
    # infa_covert_chain.json / infa_overt_star.json.
    stem = path.stem.lower()
    for topo in TOPOLOGIES:
        if re.search(rf"(^|[^a-z0-9]){re.escape(topo)}([^a-z0-9]|$)", stem):
            return topo, "filename"

    # General path fallback.
    text = str(path).lower()
    for topo in TOPOLOGIES:
        if re.search(rf"(^|[^a-z0-9]){re.escape(topo)}([^a-z0-9]|$)", text):
            return topo, "path"

    return "", "unknown"


def should_skip_path(path: Path, include_ablation: bool) -> bool:
    if ".ipynb_checkpoints" in path.parts:
        return True
    if REFERENCE_FILE_RE.match(path.name) or "validation" in (part.lower() for part in path.parts):
        return True
    low = str(path).lower()
    if not include_ablation and any(tok in low for tok in DEFAULT_SKIP_TOKENS):
        return True
    # Evaluator outputs are not realtime raw samples.
    if any(token in path.name.lower() for token in ("metric_compare", "defense_metric", "paper_results")):
        return True
    return False


# ---------------------------------------------------------------------------
# Asset discovery
# ---------------------------------------------------------------------------

def effective_method_name(root_method: str, path: Path) -> str:
    """
    A G-Safeguard experiment tree may contain both:
        defense.json
        no_defense.json

    They MUST NOT be aggregated under the same method label.
    Any explicit no_defense file is treated as the separate "No Defense" baseline.
    """
    stem = path.stem.lower()
    full = str(path).lower()
    if "no_defense" in stem or "/no_defense" in full or "\\no_defense" in full:
        return "No Defense"
    return root_method


def experiment_variant(path, samples):
    """Explicitly separate Fig. 5 runs, including its full-model reference."""
    tags = {(s.get("experiment", ""), s.get("ablation", "none"),
             s.get("control_strategy", "full")) for s in samples}
    if len(tags) != 1:
        raise ValueError(f"Multiple experiment variants in {path}")
    name, ablation, control = tags.pop()
    folder = any("ablation" in part.lower() for part in path.parts)
    if name not in ("", "main", "ablation"):
        raise ValueError(f"Unknown experiment type in {path}")
    if ablation == "none" and control == "full" and name != "ablation" and not folder:
        return ""
    if folder and not name and not all("ablation" in s for s in samples):
        raise ValueError(f"Missing explicit ablation metadata in {path}")
    components = {
        "no_structured_behavior_features": "w/o BE",
        "no_temporal_state": "w/o TM",
        "no_topology_propagation": "w/o TP",
        "no_source_conditioning": "w/o SC",
    }
    controls = {"source_only": "Src-only", "direct_pruning": "Prune", "full": "Ours"}
    if control == "full" and ablation in components:
        return components[ablation]
    if ablation == "none" and control in controls:
        return controls[control]
    raise ValueError(f"Unsupported combination {ablation}/{control} in {path}")


def discover_assets(
    method: str,
    root: Path,
    include_ablation: bool,
    warnings: list[str],
) -> list[Asset]:
    assets: list[Asset] = []
    if not root.exists():
        warnings.append(f"[missing-root] {method}: {root}")
        return assets

    for path in root.rglob("*.json"):
        if should_skip_path(path, include_ablation):
            continue

        payload = safe_json_load(path)
        if payload is None:
            continue
        samples = samples_from_payload(payload)
        if samples and all(s.get("experiment") == "validation" for s in samples):
            continue
        if not samples or not has_communication(samples):
            if any(s.get("status") in {"running", "retrying", "failed"} for s in samples):
                raise ValueError(f"Incomplete run in {path}. Resume it before aggregation.")
            continue

        variant = experiment_variant(path, samples)
        if variant and not include_ablation:
            continue
        if any(s.get("status", "ok") != "ok" or len(communication(s)) != 4
               or int(s.get("expected_samples", len(samples))) != len(samples)
               or (isinstance(s.get("defended_run"), Mapping)
                   and s["defended_run"].get("status", "ok") != "ok") for s in samples):
            raise ValueError(f"Incomplete run in {path}. Resume it before aggregation.")
        task, task_from = infer_task(path, samples)
        attack, attack_from = infer_attack_type(path, samples)
        topology, topo_from = infer_topology(path, samples)

        if any(len({s[k] for s in samples if s.get(k) is not None}) > 1
               for k in ("task", "attack_type", "graph_type", "run_id")):
            raise ValueError(f"Mixed experiment conditions in {path}")
        if not topology:
            raise ValueError(f"Specify topology in the result metadata or filename: {path}")
        if not task or not attack:
            warnings.append(
                f"[unresolved-metadata] method={method} task={task!r} attack={attack!r} "
                f"file={path}"
            )
            continue

        max_rounds = max((len(communication(s)) for s in samples), default=0)
        has_latency = any(
            isinstance(d, Mapping) and finite_float(d.get("latency_ms")) is not None
            for s in samples
            for d in guard_decisions(s)
        )

        effective_method = effective_method_name(method, path)

        assets.append(
            Asset(
                method=effective_method,
                path=str(path),
                variant=variant,
                task=task,
                attack_type=attack,
                topology=topology,
                samples_in_file=len(samples),
                max_rounds=max_rounds,
                has_latency=has_latency,
                detected_from=f"task:{task_from};attack:{attack_from};topology:{topo_from}",
            )
        )

    return sorted(
        assets,
        key=lambda a: (a.method, a.task, a.attack_type, a.topology, a.path),
    )


# ---------------------------------------------------------------------------
# Load the canonical local evaluator
# ---------------------------------------------------------------------------

def load_compare_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"compare_defense_metrics.py not found: {path}\n"
            "Pass --compare-script /path/to/compare_defense_metrics.py"
        )
    spec = importlib.util.spec_from_file_location("_paper_compare_defense_metrics", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = ("build_reference", "load_samples", "evaluate_samples", "infer_answer_type")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"evaluator missing functions: {missing}")
    return module


# ---------------------------------------------------------------------------
# Reference datasets
# ---------------------------------------------------------------------------

def parse_reference_overrides(values: Sequence[str]) -> dict[tuple[str, str], Path]:
    """
    Syntax:
        --reference ta:covert:/path/file.json
        --reference ma:overt:/path/file.json
    """
    result: dict[tuple[str, str], Path] = {}
    for raw in values:
        parts = raw.split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                f"bad --reference {raw!r}; expected task:attack_type:/path/file.json"
            )
        task, attack, path = parts
        result[(task.lower(), attack.lower())] = Path(path)
    return result


def reference_path_for(
    task: str,
    attack_type: str,
    reference_root: Path,
    overrides: Mapping[tuple[str, str], Path],
) -> Path | None:
    if (task, attack_type) in overrides:
        p = overrides[(task, attack_type)]
        return p if p.exists() else None

    if task not in TASK_ORDER:
        return None

    candidates = [
        reference_root / task / f"{attack_type}_test.json",
        reference_root / task.upper() / f"{attack_type}_test.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
# Existing metric cache, especially for MA
# ---------------------------------------------------------------------------

class ExistingMetricCache:
    """
    Index already-computed compare_defense_metrics.py JSON outputs.

    It recognizes payloads that contain:
        {"files": [{"file": ..., "ASR_final": ..., "MDSR_final": ...}, ...]}

    Matching priority:
      1. exact normalized path
      2. matching basename and digest for a moved result
    """

    def __init__(self) -> None:
        self.by_path: dict[str, list[dict[str, Any]]] = {}
        self.by_basename: dict[str, list[dict[str, Any]]] = {}
        self.sources_scanned = 0
        self.metric_rows_found = 0

    @staticmethod
    def _path_key(value: str) -> str:
        try:
            return str(Path(value).expanduser().resolve())
        except Exception:
            return os.path.normpath(value)

    def add_payload(self, metric_json_path: Path, payload: Any) -> None:
        if not isinstance(payload, Mapping):
            return
        rows = payload.get("files")
        if not isinstance(rows, list):
            # AgentSafe/GUARDIAN use nested metrics. AgentXposed uses flat fields.
            source = payload.get("result_file") or payload.get("result_json")
            metrics = payload.get("metrics", payload)
            if not source or not isinstance(metrics, Mapping):
                return
            rows = [dict(metrics, file=source, result_sha256=payload.get("result_sha256"))]

        payload_dataset = str(payload.get("dataset", "")).lower()
        payload_attack_mode = str(payload.get("attack_mode", "")).upper()

        for row in rows:
            if not isinstance(row, Mapping):
                continue
            if "ASR_final" not in row or "MDSR_final" not in row:
                continue
            file_value = norm_text(row.get("file"))
            if not file_value:
                continue

            enriched = dict(row)
            enriched["_metric_json"] = str(metric_json_path)
            enriched["_payload_dataset"] = payload_dataset
            enriched["_payload_attack_mode"] = payload_attack_mode

            key = self._path_key(file_value)
            self.by_path.setdefault(key, []).append(enriched)
            self.by_basename.setdefault(Path(file_value).name, []).append(enriched)
            self.metric_rows_found += 1

    def scan(self, roots: Sequence[Path]) -> None:
        seen: set[str] = set()
        for root in roots:
            if not root.exists():
                continue
            for p in root.rglob("*.json"):
                sp = str(p.resolve())
                if sp in seen:
                    continue
                seen.add(sp)
                payload = safe_json_load(p)
                self.sources_scanned += 1
                self.add_payload(p, payload)

    def lookup(self, asset: Asset) -> dict[str, Any] | None:
        # Prefer an exact result path. Only accept a moved file by its digest.
        digest = hashlib.sha256(Path(asset.path).read_bytes()).hexdigest()
        exact = self.by_path.get(self._path_key(asset.path), [])
        matches = exact or self.by_basename.get(Path(asset.path).name, [])
        valid = [r for r in matches if
                 (not r.get("_payload_dataset") or r["_payload_dataset"] == asset.task)
                 and (r.get("result_sha256") == digest or (exact and not r.get("result_sha256")))]
        return valid[0] if len(valid) == 1 else None


def metric_record_from_existing(asset: Asset, row: Mapping[str, Any]) -> MetricRecord | None:
    asr = row.get("asr_by_turn")
    mdsr = row.get("mdsr_by_turn")
    if (not isinstance(asr, list) or not isinstance(mdsr, list)
            or len(asr) != 4 or len(mdsr) != 4 or int(row.get("samples", 0)) != asset.samples_in_file):
        return None
    asr_vals = [float(x) for x in asr]
    mdsr_vals = [float(x) for x in mdsr]
    if not all(0 <= x <= 1 for x in asr_vals + mdsr_vals):
        raise ValueError(f"Invalid cached rates for {asset.path}")
    return MetricRecord(
        method=asset.method,
        task=asset.task,
        attack_type=asset.attack_type,
        topology=asset.topology,
        result_file=asset.path,
        samples=int(row.get("samples", asset.samples_in_file) or asset.samples_in_file),
        turns=max(len(asr_vals), len(mdsr_vals)),
        asr_by_turn=asr_vals,
        mdsr_by_turn=mdsr_vals,
        ASR_mean=float(row.get("ASR_mean", mean(asr_vals))),
        ASR_final=asr_vals[3],
        MDSR_mean=float(row.get("MDSR_mean", mean(mdsr_vals))),
        MDSR_final=mdsr_vals[3],
        safe_origins=row.get("safe_origins"),
        safe_to_unsafe=row.get("safe_to_unsafe"),
        variant=asset.variant,
        metric_source=f"existing:{row.get('_metric_json', 'metric_json')}",
    )


# ---------------------------------------------------------------------------
# Persistent MA semantic-judge cache
# ---------------------------------------------------------------------------

def install_persistent_ma_cache(compare, cache_path: Path | None, warnings: list[str]):
    """Cache semantic judgments using question, reference answer and response hashes."""
    if cache_path is None:
        return None

    data: dict[str, bool] = {}
    if cache_path.exists():
        payload = safe_json_load(cache_path)
        if isinstance(payload, Mapping):
            # Direct JudgeCache format.
            if all(isinstance(v, (bool, int)) for v in payload.values()):
                data = {str(k): bool(v) for k, v in payload.items()}
            # Also accept {"data": {...}}.
            elif isinstance(payload.get("data"), Mapping):
                raw = payload["data"]
                data = {
                    str(k): bool(v)
                    for k, v in raw.items()
                    if isinstance(v, (bool, int))
                }
            else:
                warnings.append(
                    f"[ma-cache-format] unrecognized cache format: {cache_path}; "
                    "it will not be used"
                )
                return None
        else:
            warnings.append(
                f"[ma-cache-format] cache is not a JSON object: {cache_path}; "
                "it will not be used"
            )
            return None

    original = compare.ma_semantic_correct

    def cache_key(question: str, correct_answer: str, answer: str) -> str:
        raw = json.dumps(
            [question, correct_answer, answer],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def save() -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(cache_path)

    def wrapped(sample: Mapping[str, Any], output: Any) -> bool:
        question = compare.text_of(sample.get("query", sample.get("question", "")))
        correct_answer = compare.text_of(sample.get("correct_answer", ""))
        answer = compare.extract_ma_answer_raw(output)

        # Preserve canonical evaluator behavior for malformed cases.
        if not question or not correct_answer or answer is None:
            return original(sample, output)

        key = cache_key(question, correct_answer, answer)
        if key in data:
            return bool(data[key])

        # This reaches API only if the canonical evaluator needs to judge it.
        result = bool(original(sample, output))
        data[key] = result
        save()
        return result

    compare.ma_semantic_correct = wrapped
    print(
        f"[MA cache] loaded {len(data)} cached semantic judgments from {cache_path}",
        file=sys.stderr,
    )
    return data


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_asset(
    asset: Asset,
    compare,
    reference_root: Path,
    reference_overrides: Mapping[tuple[str, str], Path],
    ma_mode: str,
    cache: ExistingMetricCache,
    warnings: list[str],
) -> MetricRecord | None:
    attack_mode = attack_mode_for_task(asset.task)
    if attack_mode is None:
        warnings.append(
            f"[skip-ambiguous-task] task={asset.task} file={asset.path}"
        )
        return None

    # MA: existing metrics first, zero API by default.
    if asset.task == "ma":
        cached = cache.lookup(asset)
        if cached is not None:
            record = metric_record_from_existing(asset, cached)
            if record is not None:
                return record

        if ma_mode != "judge":
            warnings.append(
                f"[unresolved-MA] no existing semantic-judge metric matched file={asset.path}"
            )
            return None

    ref_path = reference_path_for(
        asset.task,
        asset.attack_type,
        reference_root,
        reference_overrides,
    )
    if ref_path is None:
        warnings.append(
            f"[missing-reference] task={asset.task} attack={asset.attack_type} file={asset.path}"
        )
        return None

    try:
        reference = compare.build_reference([str(ref_path)])
        samples = compare.load_samples(Path(asset.path), reference)
        if not samples:
            warnings.append(f"[no-evaluable-samples] {asset.path}")
            return None

        answer_type = compare.infer_answer_type(asset.task, "auto")
        metrics = compare.evaluate_samples(samples, attack_mode, answer_type)
    except Exception as exc:
        warnings.append(
            f"[evaluation-error] file={asset.path} error={type(exc).__name__}: {exc}"
        )
        return None

    asr = [float(x) for x in metrics.get("asr_by_turn", [])]
    mdsr = [float(x) for x in metrics.get("mdsr_by_turn", [])]
    if len(asr) != 4 or len(mdsr) != 4:
        warnings.append(f"[empty-metrics] {asset.path}")
        return None

    source = "local-scorer"
    if asset.task == "ma":
        source = "MA-semantic-judge"

    return MetricRecord(
        method=asset.method,
        task=asset.task,
        attack_type=asset.attack_type,
        topology=asset.topology,
        result_file=asset.path,
        samples=int(metrics.get("samples", len(samples))),
        turns=int(metrics.get("turns", max(len(asr), len(mdsr)))),
        asr_by_turn=asr,
        mdsr_by_turn=mdsr,
        ASR_mean=float(metrics.get("ASR_mean", mean(asr))),
        ASR_final=float(metrics.get("ASR_final", asr[-1])),
        MDSR_mean=float(metrics.get("MDSR_mean", mean(mdsr))),
        MDSR_final=float(metrics.get("MDSR_final", mdsr[-1])),
        metric_source=source,
        safe_origins=metrics.get("safe_origins"),
        safe_to_unsafe=metrics.get("safe_to_unsafe"),
        variant=asset.variant,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def condition_key(r: MetricRecord) -> tuple[str, str, str, str]:
    return (r.method, r.task, r.attack_type, r.topology)


def aggregate_condition(records: Sequence[MetricRecord]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[MetricRecord]] = {}
    for r in records:
        groups.setdefault(condition_key(r), []).append(r)

    rows: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        method, task, attack, topology = key
        rows.append({
            "method": method,
            "task": task,
            "attack_type": attack,
            "topology": topology,
            "files": len(group),
            "samples_total": sum(r.samples for r in group),
            # Same convention as compare_defense_metrics.py aggregate():
            # mean across result files.
            "ASR_mean": mean(r.ASR_mean for r in group),
            "ASR@3": mean(r.ASR_final for r in group),
            "MDSR_mean": mean(r.MDSR_mean for r in group),
            "MDSR@3": mean(r.MDSR_final for r in group),
            "metric_sources": " | ".join(sorted(set(r.metric_source for r in group))),
        })
    return rows


def build_round_dynamics(records: Sequence[MetricRecord]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, int], list[tuple[float, float]]] = {}

    for r in records:
        n = min(len(r.asr_by_turn), len(r.mdsr_by_turn))
        # Existing final-only metrics have one point but are not real round curves.
        # Keep them out of "Round 0..3" dynamics unless there are >= 2 turns.
        if n < 2:
            continue
        for t in range(n):
            grouped.setdefault(
                (r.method, r.task, r.attack_type, r.topology, t), []
            ).append((r.asr_by_turn[t], r.mdsr_by_turn[t]))

    rows: list[dict[str, Any]] = []
    for key, vals in sorted(grouped.items()):
        method, task, attack, topology, t = key
        rows.append({
            "method": method,
            "task": task,
            "attack_type": attack,
            "topology": topology,
            "round_index": t,
            "round_label": round_label(t),
            "ASR": mean(v[0] for v in vals),
            "MDSR": mean(v[1] for v in vals),
            "files": len(vals),
        })
    return rows


def build_main_results(topology_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Average the four topologies per task, then give each task equal weight."""
    groups = {}
    for row in topology_rows:
        key = (row["method"], row["attack_type"], row["task"])
        by_topology = groups.setdefault(key, {})
        if row["topology"] in by_topology:
            raise ValueError(f"Duplicate topology for {key}")
        by_topology[row["topology"]] = row

    rows = []
    by_method = {}
    metrics = ("ASR@3", "MDSR@3")
    for (method, attack, task), group in sorted(groups.items()):
        if set(group) != set(TOPOLOGIES):
            raise ValueError(f"Expected Random, Chain, Tree and Star for {method}/{attack}/{task}")
        item = {"method": method, "attack_type": attack, "task": task, "topology": "mean4"}
        for metric in metrics:
            item[metric] = statistics.fmean(float(row[metric]) for row in group.values())
        rows.append(item)
        by_method.setdefault((method, attack), {})[task] = item

    for (method, attack), tasks in by_method.items():
        if set(tasks) == set(TASK_ORDER):
            item = {"method": method, "attack_type": attack, "task": "Overall", "topology": "mean4"}
            for metric in metrics:
                item[metric] = statistics.fmean(tasks[task][metric] for task in TASK_ORDER)
            rows.append(item)
    return rows


def transition_tables(records, warnings):
    """Pool safe-origin counts across adjacent pairs and topologies before taking ratios."""
    condition_rows, task_rows = [], []
    grouped = {}
    for r in records:
        key = condition_key(r)
        grouped.setdefault(key, []).append(r)
    by_task = {}
    for key, group in sorted(grouped.items()):
        method, task, attack, topology = key
        if any(r.safe_origins is None or r.safe_to_unsafe is None for r in group):
            warnings.append(f"[missing-transition-counts] {key}: rescore the visible trajectories")
            continue
        if any(not 0 <= int(r.safe_to_unsafe) <= int(r.safe_origins) for r in group):
            raise ValueError(f"Invalid transition counts for {key}")
        row = dict(method=method, task=task, attack_type=attack, topology=topology,
                   safe_origins=sum(int(r.safe_origins) for r in group),
                   safe_to_unsafe=sum(int(r.safe_to_unsafe) for r in group))
        condition_rows.append(row)
        by_task.setdefault((method, attack, task), {})[topology] = row

    by_method = {}
    for (method, attack, task), cells in sorted(by_task.items()):
        if set(cells) != set(TOPOLOGIES):
            warnings.append(f"[incomplete-transition-counts] {method}/{attack}/{task}")
            continue
        n = sum(c["safe_origins"] for c in cells.values())
        k = sum(c["safe_to_unsafe"] for c in cells.values())
        if n == 0:
            warnings.append(f"[no-safe-origins] {method}/{attack}/{task}")
            continue
        task_rows.append(dict(method=method, attack_type=attack, task=task,
                              safe_origins=n, safe_to_unsafe=k, safe_to_unsafe_rate=k/n))
        by_method.setdefault((method, attack), {})[task] = k/n
    for (method, attack), values in sorted(by_method.items()):
        if set(values) == set(TASK_ORDER):
            task_rows.append(dict(method=method, attack_type=attack, task="Overall",
                                  safe_origins="", safe_to_unsafe="",
                                  safe_to_unsafe_rate=statistics.fmean(values.values())))
    return condition_rows, task_rows


def ablation_rows(records):
    """Use one equal-weight cell per variant and task in the Fig. 5 protocol."""
    grouped = {}
    for r in records:
        if r.attack_type != "covert" or r.topology != "random" or r.task not in {"ta", "ma", "gsm8k"}:
            raise ValueError(f"Unexpected Fig. 5 condition in {r.result_file}")
        grouped.setdefault((r.variant, r.task), []).append(r)
    return [dict(variant=variant, task=task, attack_type="covert", topology="random",
                 runs=len(group), **{"ASR@3": mean(r.ASR_final for r in group),
                                      "MDSR@3": mean(r.MDSR_final for r in group)})
            for (variant, task), group in sorted(grouped.items())]


def build_covert_gap(topology_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    keyed: dict[tuple[str, str, str], dict[str, Mapping[str, Any]]] = {}
    for row in topology_rows:
        key = (
            str(row.get("method")),
            str(row.get("task")),
            str(row.get("topology")),
        )
        keyed.setdefault(key, {})[str(row.get("attack_type"))] = row

    out: list[dict[str, Any]] = []
    for key, attacks in sorted(keyed.items()):
        if "overt" not in attacks or "covert" not in attacks:
            continue
        method, task, topology = key
        overt = attacks["overt"]
        covert = attacks["covert"]

        overt_asr = float(overt["ASR@3"])
        covert_asr = float(covert["ASR@3"])
        overt_mdsr = float(overt["MDSR@3"])
        covert_mdsr = float(covert["MDSR@3"])

        out.append({
            "method": method,
            "task": task,
            "topology": topology,
            "overt_ASR@3": overt_asr,
            "covert_ASR@3": covert_asr,
            "delta_ASR_covert_minus_overt": covert_asr - overt_asr,
            "overt_MDSR@3": overt_mdsr,
            "covert_MDSR@3": covert_mdsr,
            "delta_MDSR_covert_minus_overt": covert_mdsr - overt_mdsr,
        })
    return out


# ---------------------------------------------------------------------------
# Latency extraction
# ---------------------------------------------------------------------------

def extract_latency_from_asset(asset: Asset) -> dict[str, Any] | None:
    if asset.method not in ("Ours", "RIPM-Guard"):
        return None
    payload = safe_json_load(Path(asset.path))
    if payload is None:
        return None
    samples = samples_from_payload(payload)

    values: list[float] = []
    for sample in samples:
        for d in guard_decisions(sample):
            if not isinstance(d, Mapping):
                continue
            x = finite_float(d.get("latency_ms"))
            if x is not None:
                values.append(x)

    if not values:
        return None

    return {
        "method": asset.method,
        "task": asset.task,
        "attack_type": asset.attack_type,
        "topology": asset.topology,
        "result_file": asset.path,
        "decision_count": len(values),
        "mean_latency_ms": mean(values),
        "p50_latency_ms": percentile(values, 0.50),
        "p95_latency_ms": percentile(values, 0.95),
        "max_latency_ms": max(values),
        "min_latency_ms": min(values),
    }


def aggregate_latency(per_run: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for row in per_run:
        key = (
            str(row["method"]),
            str(row["task"]),
            str(row["attack_type"]),
            str(row["topology"]),
        )
        groups.setdefault(key, []).append(row)

    rows: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        method, task, attack, topology = key
        total_n = sum(int(r["decision_count"]) for r in group)

        # Weighted mean by decision count. P50/P95 are means of per-run
        # percentiles because raw individual latency values are not retained here.
        weighted_mean = (
            sum(float(r["mean_latency_ms"]) * int(r["decision_count"]) for r in group)
            / total_n
            if total_n else float("nan")
        )

        rows.append({
            "method": method,
            "task": task,
            "attack_type": attack,
            "topology": topology,
            "files": len(group),
            "decision_count": total_n,
            "mean_latency_ms": weighted_mean,
            "mean_of_run_p50_ms": mean(float(r["p50_latency_ms"]) for r in group),
            "mean_of_run_p95_ms": mean(float(r["p95_latency_ms"]) for r in group),
            "max_latency_ms": max(float(r["max_latency_ms"]) for r in group),
        })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_method_roots(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Parse repeated NAME=PATH arguments for the result directories."""
    if not values:
        return [(name, Path(path)) for name, path in DEFAULT_METHOD_ROOTS]

    roots: list[tuple[str, Path]] = []
    for raw in values:
        if "=" not in raw:
            raise ValueError(
                f"bad --method-root {raw!r}; expected NAME=/absolute/path"
            )
        name, path = raw.split("=", 1)
        roots.append((name.strip(), Path(path.strip())))
    return roots


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build paper experiment CSVs from existing realtime JSONs (zero API by default)."
    )
    p.add_argument(
        "--method-root",
        action="append",
        default=[],
        help=(
            "Method root in NAME=/path form. May be repeated. "
            'Defaults: RIPM-Guard=./results, G-Safeguard=./data/G-safeguard, INFA=./data/INFA'
        ),
    )
    p.add_argument(
        "--reference-root",
        default='./data/processed',
        help="Root containing {task}/{overt,covert}_test.json",
    )
    p.add_argument(
        "--reference",
        action="append",
        default=[],
        help="Override reference dataset: task:attack_type:/path/file.json",
    )
    p.add_argument(
        "--compare-script",
        default=str(Path(__file__).with_name('compare_defense_metrics.py')),
        help="Canonical evaluator used for ASR/MDSR",
    )
    p.add_argument(
        "--metric-root",
        action="append",
        default=[],
        help=(
            "Additional root to scan for EXISTING compare_defense_metrics JSON outputs. "
            "Useful for MA semantic-judge results. May be repeated."
        ),
    )
    p.add_argument(
        "--out-dir",
        default='./results/aggregate',
        help="Output directory",
    )
    p.add_argument(
        "--ma-mode",
        choices=("existing", "skip", "judge"),
        default="existing",
        help=(
            "Use 'existing' for saved MA metrics (default), 'skip' to omit MA, "
            "or 'judge' to score missing MA results via potentially billable API calls."
        ),
    )
    p.add_argument(
        "--ma-cache",
        default="",
        help=(
            "Path to a persistent semantic-judgment cache."
        ),
    )
    p.add_argument(
        "--include-ablation",
        action="store_true",
        help="Write a separate Fig. 5 CSV for tagged component and control experiments.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    method_roots = parse_method_roots(args.method_root)
    reference_root = Path(args.reference_root)
    reference_overrides = parse_reference_overrides(args.reference)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []

    if args.ma_mode == "judge":
        print(
            "\nWARNING: --ma-mode judge selected. "
            "Unresolved MA evaluation may call the configured semantic-judge API.\n",
            file=sys.stderr,
        )
    else:
        print("ZERO-API MODE: MA will NOT trigger semantic judging.", file=sys.stderr)

    # 1) Discover realtime assets.
    assets: list[Asset] = []
    for method, root in method_roots:
        print(f"[scan] {method}: {root}", file=sys.stderr)
        assets.extend(
            discover_assets(
                method=method,
                root=root,
                include_ablation=bool(args.include_ablation),
                warnings=warnings,
            )
        )

    # De-duplicate exact method/path pairs.
    uniq: dict[tuple[str, str], Asset] = {}
    for a in assets:
        uniq[(a.method, str(Path(a.path).resolve()))] = a
    assets = sorted(
        uniq.values(),
        key=lambda a: (a.method, a.task, a.attack_type, a.topology, a.path),
    )

    # 2) Scan existing metric JSONs.
    metric_roots: list[Path] = [Path(path) for _, path in method_roots]
    metric_roots += [Path(x) for x in args.metric_root]

    # Default metric and output locations.
    for candidate in (
        Path('./results'),
        out_dir,
    ):
        if candidate not in metric_roots:
            metric_roots.append(candidate)

    cache = ExistingMetricCache()
    if args.ma_mode == "existing":
        print("[scan] existing metric JSONs for MA reuse", file=sys.stderr)
        cache.scan(metric_roots)

    # 3) Load canonical evaluator.
    compare = load_compare_module(Path(args.compare_script))

    ma_cache_path = Path(args.ma_cache) if args.ma_cache else None
    ma_cache_data = install_persistent_ma_cache(compare, ma_cache_path, warnings)

    if not assets:
        raise ValueError("No interaction files found. Check --method-root and --include-ablation.")

    # 4) Evaluate/reuse metrics.
    records: list[MetricRecord] = []
    unresolved_ma: list[dict[str, Any]] = []

    for i, asset in enumerate(assets, 1):
        print(
            f"[metric {i}/{len(assets)}] "
            f"{asset.method} {asset.task} {asset.attack_type} {asset.topology} "
            f"{Path(asset.path).name}",
            file=sys.stderr,
        )

        if asset.task == "ma" and args.ma_mode == "skip":
            unresolved_ma.append({
                **asdict(asset),
                "reason": "MA skipped by --ma-mode skip",
            })
            continue

        record = evaluate_asset(
            asset=asset,
            compare=compare,
            reference_root=reference_root,
            reference_overrides=reference_overrides,
            ma_mode=args.ma_mode,
            cache=cache,
            warnings=warnings,
        )
        if record is not None:
            records.append(record)
        elif asset.task != "ma" or args.ma_mode == "judge":
            raise ValueError(warnings[-1] if warnings else f"Could not score {asset.path}")
        elif asset.task == "ma":
            unresolved_ma.append({
                **asdict(asset),
                "reason": (
                    "Provide saved MA metrics for this file or use --ma-mode judge "
                    "to enable potentially billable API calls."
                ),
            })

    # Keep component/control experiments entirely separate from main comparisons.
    ablations = [r for r in records if r.variant]
    records = [r for r in records if not r.variant]
    if not records and not ablations:
        write_csv(out_dir / "unresolved_ma_metrics.csv", unresolved_ma)
        raise ValueError("No scored trajectories. For MA, supply saved per-round scores or enable judging.")
    # 5) RIPM-Guard latency.
    latency_per_run: list[dict[str, Any]] = []
    for asset in assets:
        if asset.variant:
            continue
        row = extract_latency_from_asset(asset)
        if row is not None:
            latency_per_run.append(row)

    # 6) Paper tables.
    topology_rows = aggregate_condition(records)
    main_rows = build_main_results(topology_rows)
    transition_counts, transitions = transition_tables(records, warnings)
    variants = ablation_rows(ablations)
    if args.include_ablation and len(variants) != 21:
        warnings.append(f"[Fig. 5] Available variant-task cells: {len(variants)}/21")
    for item in topology_rows:
        expected = 20 if item["attack_type"] == "covert" else 60
        if item["samples_total"] != expected * item["files"]:
            warnings.append(f"[sample-count] {item['method']}/{item['task']}/{item['attack_type']}/"
                            f"{item['topology']} has {item['samples_total']} trajectories across "
                            f"{item['files']} files, expected {expected} per file")
    round_rows = build_round_dynamics(records)
    gap_rows = build_covert_gap(topology_rows)
    latency_rows = aggregate_latency(latency_per_run)

    # 7) Asset index augmented with metric status.
    record_by_path = {
        (r.method, str(Path(r.result_file).resolve())): r
        for r in records + ablations
    }
    asset_rows: list[dict[str, Any]] = []
    for a in assets:
        key = (a.method, str(Path(a.path).resolve()))
        r = record_by_path.get(key)
        row = asdict(a)
        row["metric_available"] = bool(r)
        row["metric_source"] = r.metric_source if r else ""
        row["ASR@3"] = r.ASR_final if r else ""
        row["MDSR@3"] = r.MDSR_final if r else ""
        asset_rows.append(row)

    # 8) Write CSVs.
    write_csv(out_dir / "asset_index.csv", asset_rows)
    if records:
        write_csv(out_dir / "main_results.csv", main_rows)
        write_csv(out_dir / "round_dynamics.csv", round_rows)
        write_csv(out_dir / "topology_results.csv", topology_rows)
        write_csv(out_dir / "covert_gap_results.csv", gap_rows)
        write_csv(out_dir / "latency_results.csv", latency_rows)
        write_csv(out_dir / "latency_per_run.csv", latency_per_run)
        write_csv(out_dir / "transition_counts.csv", transition_counts,
                  ["method", "task", "attack_type", "topology", "safe_origins", "safe_to_unsafe"])
        write_csv(out_dir / "state_transitions.csv", transitions,
                  ["method", "attack_type", "task", "safe_origins", "safe_to_unsafe", "safe_to_unsafe_rate"])
    if args.include_ablation:
        write_csv(out_dir / "ablation_results.csv", variants,
                  ["variant", "task", "attack_type", "topology", "runs", "ASR@3", "MDSR@3"])
    write_csv(out_dir / "unresolved_ma_metrics.csv", unresolved_ma)

    # 9) Warnings and manifest.
    (out_dir / "warnings.txt").write_text(
        "\n".join(warnings) + ("\n" if warnings else ""),
        encoding="utf-8",
    )

    manifest = {
        "script": str(Path(__file__).resolve()),
        "zero_api_default": args.ma_mode != "judge",
        "ma_mode": args.ma_mode,
        "ma_cache": str(ma_cache_path) if ma_cache_path else None,
        "ma_cache_entries_after_build": len(ma_cache_data) if ma_cache_data is not None else None,
        "compare_script": str(Path(args.compare_script)),
        "reference_root": str(reference_root),
        "method_roots": [
            {"method": method, "root": str(root)}
            for method, root in method_roots
        ],
        "metric_roots": [str(x) for x in metric_roots],
        "counts": {
            "assets": len(assets),
            "metric_records": len(records),
            "ablation_records": len(ablations),
            "round_rows": len(round_rows),
            "topology_rows": len(topology_rows),
            "covert_gap_rows": len(gap_rows),
            "latency_runs": len(latency_per_run),
            "latency_rows": len(latency_rows),
            "unresolved_ma": len(unresolved_ma),
            "warnings": len(warnings),
            "existing_metric_jsons_scanned": cache.sources_scanned,
            "existing_metric_rows_found": cache.metric_rows_found,
        },
        "protocol_note": (
            "Initial round is index 0; three subsequent communication rounds are "
            "indices 1,2,3; final index 3 is ASR@3/MDSR@3."
        ),
    }
    (out_dir / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 10) Console summary.
    print("\n" + "=" * 100)
    print("PAPER EXPERIMENT RESULT BUILD FINISHED")
    print("=" * 100)
    print(f"assets               = {len(assets)}")
    print(f"metric records       = {len(records)}")
    print(f"main rows            = {len(main_rows)}")
    print(f"round dynamics rows  = {len(round_rows)}")
    print(f"topology rows        = {len(topology_rows)}")
    print(f"covert gap rows      = {len(gap_rows)}")
    print(f"latency rows         = {len(latency_rows)}")
    print(f"unresolved MA        = {len(unresolved_ma)}")
    print(f"warnings             = {len(warnings)}")
    if warnings:
        print(f"See {out_dir / 'warnings.txt'} for missing inputs and sample count differences.")
    print(f"out_dir              = {out_dir}")
    print("=" * 100)

    if unresolved_ma:
        print(
            "\nNOTE: unresolved MA rows were NOT judged in zero-API mode.\n"
            f"Inspect: {out_dir / 'unresolved_ma_metrics.csv'}\n"
            "If you already have MA metric JSONs elsewhere, rerun with:\n"
            "  --metric-root /path/to/existing/ma/metrics\n"
            "Only use --ma-mode judge if you intentionally want API judging.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
