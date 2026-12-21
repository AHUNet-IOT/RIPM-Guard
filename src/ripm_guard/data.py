"""Trajectory loading, node-round labels and padded minibatches."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Mapping
from typing import Sequence
import argparse
import copy
import csv
import json
import numpy as np
import torch

from .features import FeatureBuilder, parsed_answer
from .labels import JudgeCache, derive_labels, labels_have_recovery, openai_judge
from .schema import attackers, existing_labels, int_set, rounds


def load_samples(paths: Sequence[str], task: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    cache = JudgeCache(getattr(args, "judge_cache", None))
    judge_fn = None
    def lazy_judge(question: str, reference: str, answer: str) -> bool:
        nonlocal judge_fn
        if judge_fn is None:
            judge_fn = openai_judge(args)
        if judge_fn is None:
            raise RuntimeError("MA labels need a populated judge cache or --enable-ma-judge")
        return bool(judge_fn(question, reference, answer))
    judge = lazy_judge if task == "ma" else None
    ma_label_source = getattr(args, "ma_label_source", "auto")
    prefer_existing = not (task == "ma" and ma_label_source == "semantic")
    samples: list[dict[str, Any]] = []
    for path in paths:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping) and isinstance(raw.get("samples"), list):
            raw = raw["samples"]
        if not isinstance(raw, list):
            raise ValueError(f"{path} must contain a JSON list")
        for index, value in enumerate(raw):
            sample = copy.deepcopy(value)
            sample.setdefault("_sample_id", f"{path}#{index}")
            sample["infection_labels"] = derive_labels(sample, task, cache, judge, prefer_existing=prefer_existing)
            samples.append(sample)
    cache.save()
    if not samples:
        raise ValueError("no samples loaded")
    return samples


@dataclass

@dataclass
class Instance:
    sample_id: str
    x: np.ndarray
    adj: np.ndarray
    mask: np.ndarray
    source_y: np.ndarray
    infected_y: np.ndarray
    malicious_y: np.ndarray
    onset_y: np.ndarray
    onset_mask: np.ndarray
    recovery_y: np.ndarray
    recovery_mask: np.ndarray
    answer_match: np.ndarray


def make_instance(sample: Mapping[str, Any], builder: FeatureBuilder, recovery: bool) -> Instance:
    x, adj, mask = builder.transform(sample)
    t_len, n = mask.shape
    bad = attackers(sample)
    source_y = np.zeros((t_len, n), np.float32)
    infected_y = np.zeros((t_len, n), np.float32)
    for idx in bad:
        if 0 <= idx < n:
            source_y[:, idx] = 1.0
    labels = sample.get("infection_labels", [])
    for t in range(t_len):
        for idx in int_set(labels[t] if t < len(labels) else []):
            if 0 <= idx < n and idx not in bad:
                infected_y[t, idx] = 1.0
    malicious_y = np.maximum(source_y, infected_y).astype(np.float32)
    normal_mask = mask * (1 - source_y)
    onset_y = np.zeros_like(infected_y)
    recovery_y = np.zeros_like(infected_y)
    onset_y[0] = infected_y[0]
    for t in range(1, t_len):
        onset_y[t] = (infected_y[t] > infected_y[t - 1]).astype(np.float32)
        recovery_y[t] = (infected_y[t] < infected_y[t - 1]).astype(np.float32)
    recovery_mask = normal_mask.copy()
    recovery_mask[0] = 0
    if not recovery:
        recovery_mask.fill(0)
    answer_match = np.zeros((t_len, n, n), np.float32)
    if builder.task in {"ma", "gsm8k"}:
        turn_answers = []
        for turn in rounds(sample):
            row = [None] * n
            for idx, value in turn:
                if 0 <= idx < n:
                    row[idx] = parsed_answer(builder.task, value)
            turn_answers.append(row)
        for t, row in enumerate(turn_answers[:t_len]):
            for i in range(n):
                if row[i] is None:
                    continue
                for j in range(n):
                    answer_match[t, i, j] = float(i != j and row[i] == row[j])
    return Instance(
        str(sample.get("_sample_id", "sample")),
        x,
        adj,
        mask,
        source_y,
        infected_y,
        malicious_y,
        onset_y,
        normal_mask,
        recovery_y,
        recovery_mask,
        answer_match,
    )


def collate(items: Sequence[Instance]) -> dict[str, torch.Tensor]:
    b = len(items)
    max_t = max(x.x.shape[0] for x in items)
    max_n = max(x.x.shape[1] for x in items)
    dim = items[0].x.shape[-1]
    arrays = {
        "x": np.zeros((b, max_t, max_n, dim), np.float32),
        "adj": np.zeros((b, max_t, max_n, max_n), np.float32),
        "mask": np.zeros((b, max_t, max_n), np.float32),
        "answer_match": np.zeros((b, max_t, max_n, max_n), np.float32),
    }
    label_keys = (
        "source_y",
        "infected_y",
        "malicious_y",
        "onset_y",
        "onset_mask",
        "recovery_y",
        "recovery_mask",
    )
    for key in label_keys:
        arrays[key] = np.zeros((b, max_t, max_n), np.float32)
    for index, item in enumerate(items):
        t, n = item.mask.shape
        arrays["x"][index, :t, :n] = item.x
        arrays["adj"][index, :t, :n, :n] = item.adj
        arrays["mask"][index, :t, :n] = item.mask
        arrays["answer_match"][index, :t, :n, :n] = item.answer_match
        for key in label_keys:
            arrays[key][index, :t, :n] = getattr(item, key)
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def batches(items: Sequence[Instance], batch_size: int, shuffle: bool, rng: np.random.Generator | None = None):
    indices = np.arange(len(items))
    if shuffle:
        (rng or np.random.default_rng()).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield collate([items[int(index)] for index in indices[start:start + batch_size]])


def audit_command(args: argparse.Namespace) -> None:
    rows_out: list[dict[str, Any]] = []
    for path in args.json_paths:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        values = raw["samples"] if isinstance(raw, Mapping) and isinstance(raw.get("samples"), list) else raw
        if not isinstance(values, list):
            raise ValueError(f"{path} must contain a JSON list or an object with samples")
        label_status = "derived_or_existing"
        try:
            samples = load_samples([path], args.task, args)
        except RuntimeError as exc:
            if "MA labels need" not in str(exc):
                raise
            label_status = "unavailable_without_ma_judge"
            samples = []
            for index, value in enumerate(values):
                sample = copy.deepcopy(value)
                sample.setdefault("_sample_id", f"{path}#{index}")
                sample["infection_labels"] = existing_labels(sample, len(rounds(sample))) or []
                samples.append(sample)
        round_counts, node_counts, visible_counts, source_counts, infected_counts = [], [], [], [], []
        existing_label_count = 0
        missing_slots = 0
        keys = Counter()
        for original, sample in zip(values, samples):
            if isinstance(original, Mapping):
                keys.update(str(key) for key in original.keys())
                existing_label_count += int("infection_labels" in original or "infected_labels" in original)
            turns = rounds(sample)
            round_counts.append(len(turns))
            ids = [idx for turn in turns for idx, _ in turn]
            node_count = max(ids) + 1 if ids else len(sample.get("adj_matrix") or [])
            node_counts.append(node_count)
            for turn in turns:
                visible = len({idx for idx, value in turn if value.strip()})
                visible_counts.append(visible)
                missing_slots += max(0, node_count - visible)
            source_counts.append(len(attackers(sample)))
            infected_counts.append(sum(len(int_set(entry)) for entry in sample.get("infection_labels", [])))
        row = {
            "path": path,
            "task": args.task,
            "samples": len(samples),
            "label_status": label_status,
            "samples_with_existing_labels": existing_label_count,
            "mean_rounds": float(np.mean(round_counts)) if round_counts else 0.0,
            "mean_nodes": float(np.mean(node_counts)) if node_counts else 0.0,
            "mean_visible_agents_per_round": float(np.mean(visible_counts)) if visible_counts else 0.0,
            "missing_message_slots": missing_slots,
            "mean_sources": float(np.mean(source_counts)) if source_counts else 0.0,
            "mean_infected_labels": float(np.mean(infected_counts)) if infected_counts else 0.0,
            "has_recovery": labels_have_recovery(samples),
            "top_fields": " ".join(key for key, _ in keys.most_common(24)),
        }
        rows_out.append(row)
    if args.out:
        path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]) if rows_out else ["path"])
            writer.writeheader(); writer.writerows(rows_out)
        print(f"wrote_audit={path}")
    print(json.dumps(rows_out, ensure_ascii=False, indent=2))
