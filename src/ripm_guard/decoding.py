"""Causal source confirmation and infection hysteresis (Section IV-B.3)."""
from __future__ import annotations
from typing import Any, Mapping
import numpy as np


def decode(source_prob: np.ndarray, infected_prob: np.ndarray, mask: np.ndarray,
           thresholds: Mapping[str, Any]):
    if source_prob.shape != infected_prob.shape or mask.shape != source_prob.shape:
        raise ValueError("probabilities and mask must have the same [round, node] shape")
    theta_s = float(thresholds["source"])
    theta_on, theta_off = float(thresholds["infected_on"]), float(thresholds["infected_off"])
    votes = int(thresholds.get("source_persistent_votes", 1))
    if not 0 <= theta_s <= 1 or not 0 <= theta_off <= theta_on <= 1 or votes < 1:
        raise ValueError("invalid source/infection decision parameters")
    source, infected = np.zeros_like(mask, dtype=np.int64), np.zeros_like(mask, dtype=np.int64)
    counts = np.zeros(mask.shape[1], dtype=np.int64)
    confirmed, previous = np.zeros(mask.shape[1], dtype=bool), np.zeros(mask.shape[1], dtype=bool)
    temporal = bool(thresholds.get("temporal_decode", True))
    for t in range(mask.shape[0]):
        active = mask[t] > 0
        counts += ((source_prob[t] >= theta_s) & active).astype(np.int64)
        confirmed |= counts >= votes
        current_source = confirmed & active
        current = (np.where(previous, infected_prob[t] >= theta_off, infected_prob[t] >= theta_on)
                   if temporal else infected_prob[t] >= theta_on)
        current &= active & ~current_source
        source[t], infected[t] = current_source, current
        previous = np.where(active, current, previous) & ~confirmed
    return source, infected


def decode_latest(source_prob: np.ndarray, infected_prob: np.ndarray, mask: np.ndarray,
                  thresholds: Mapping[str, Any], confirmed_sources: set[int]):
    """Commit source confirmations for one trajectory and return its latest active roles."""
    source, infected = decode(source_prob, infected_prob, mask, thresholds)
    # A longer prefix can change scores for past rounds. Keep decisions already made.
    confirmed_sources.update(np.flatnonzero(source[-1]).tolist())
    locked = np.isin(np.arange(mask.shape[1]), list(confirmed_sources))
    active_sources = locked & (mask[-1] > 0)
    return active_sources.astype(np.int64), np.where(locked, 0, infected[-1])
