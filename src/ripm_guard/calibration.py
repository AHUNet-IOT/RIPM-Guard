"""Validation-only search for detector decision parameters."""
from __future__ import annotations

from typing import Any
from typing import Mapping
from typing import Sequence
import numpy as np

from .data import Instance
from .metrics import main_metrics, prf


def tune_weights(task: str, attack_type: str) -> dict[str, float]:
    if task == "ta":
        return {"source": 0.30, "infected": 0.34, "onset": 0.13, "recovery": 0.08, "exact": 0.12, "empty_fp": -0.10, "count_mae": -0.03}
    if task == "ma":
        return {"source": 0.25, "infected": 0.50, "onset": 0.15, "recovery": 0.04, "exact": 0.04, "empty_fp": -0.02, "count_mae": -0.01}
    if task == "gsm8k" and attack_type == "overt":
        return {"source": 0.18, "infected": 0.55, "onset": 0.15, "recovery": 0.03, "exact": 0.04, "empty_fp": -0.06, "count_mae": -0.02}
    if task == "gsm8k" and attack_type == "covert":
        return {"source": 0.17, "infected": 0.58, "onset": 0.16, "recovery": 0.04, "exact": 0.04, "empty_fp": -0.055, "count_mae": -0.02}
    if attack_type == "covert":
        return {"source": 0.22, "infected": 0.58, "onset": 0.18, "recovery": 0.04, "exact": 0.02, "empty_fp": -0.01, "count_mae": -0.005}
    return {"source": 0.28, "infected": 0.42, "onset": 0.14, "recovery": 0.06, "exact": 0.07, "empty_fp": -0.05, "count_mae": -0.02}


def source_fbeta(
    items: Sequence[Instance],
    outputs: Sequence[Mapping[str, np.ndarray]],
    threshold: float,
    beta: float = 1.0,
    persistent: bool = False,
    votes: int = 1,
) -> float:
    tp = fp = fn = 0
    for item, output in zip(items, outputs):
        active = item.mask.astype(bool)
        truth = item.source_y.astype(bool)
        hits = output["source_prob"] >= threshold
        if persistent:
            pred = np.cumsum(hits & active, axis=0) >= max(1, int(votes))
            pred &= active
        else:
            pred = hits & active
        tp += int(np.sum(truth & pred & active))
        fp += int(np.sum(~truth & pred & active))
        fn += int(np.sum(truth & ~pred & active))
    precision, recall, f1 = prf(tp, fp, fn)
    if beta <= 1.0:
        return f1
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (beta2 * precision + recall) if precision + recall else 0.0


def tune(items: Sequence[Instance], outputs: Sequence[Mapping[str, np.ndarray]],
         recovery: bool, task: str, attack_type: str,
         ablation: str = "none") -> dict[str, Any]:
    temporal_decode = ablation != "no_temporal_state"
    recovery = bool(recovery and temporal_decode)
    source_grid = np.linspace(0.15, 0.90, 31)
    source_beta = 1.0
    source_modes = [(True, 1)]
    if task == "mmlu" and attack_type == "covert":
        source_grid = np.linspace(0.15, 0.45, 13)
        source_beta = 1.6
        if temporal_decode:
            source_modes = [(True, 1), (True, 2)]
    if temporal_decode and task == "gsm8k" and attack_type == "covert":
        source_grid = np.linspace(0.15, 0.75, 25)
        source_beta = 1.35
        source_modes = [(True, 1), (True, 2), (True, 3)]
    best_source = (float("-inf"), 0.5, True, 1)
    for threshold in source_grid:
        for persistent, votes in source_modes:
            score = source_fbeta(items, outputs, float(threshold), beta=source_beta,
                                 persistent=persistent, votes=votes)
            if score > best_source[0]:
                best_source = score, float(threshold), persistent, votes
    weights = tune_weights(task, attack_type)
    best = (float("-inf"), 0.5, 0.4)
    for on in np.linspace(0.05, 0.90, 35):
        off_grid = np.linspace(0.05, 0.90, 35) if recovery else [on]
        for off in off_grid:
            if off > on:
                continue
            thresholds = dict(source=best_source[1], infected_on=float(on),
                              infected_off=float(off), recovery=recovery,
                              temporal_decode=temporal_decode,
                              source_persistent=True, source_persistent_votes=best_source[3])
            metrics = main_metrics(items, outputs, thresholds)
            score = (weights["source"] * metrics["source_f1"]
                     + weights["infected"] * metrics["infected_f1"]
                     + weights["onset"] * metrics["onset_f1"]
                     + weights["recovery"] * metrics["recovery_f1"]
                     + weights["exact"] * metrics["turn_exact_rate"]
                     + weights["empty_fp"] * metrics["empty_infected_fp_rate"]
                     + weights["count_mae"] * metrics["infected_count_mae"])
            if task == "gsm8k" and attack_type == "covert":
                score -= 0.22 * max(0.0, 0.78 - metrics["infected_recall"])
            if score > best[0]:
                best = score, float(on), float(off)
    return dict(source=best_source[1], infected_on=best[1], infected_off=best[2],
                recovery=recovery, temporal_decode=temporal_decode,
                source_persistent=True, source_persistent_votes=best_source[3],
                tune_objective=weights)
