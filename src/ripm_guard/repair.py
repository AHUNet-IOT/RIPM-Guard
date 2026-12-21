"""Trusted-candidate screening and replacement selection, Section IV-C."""
from __future__ import annotations
import numpy as np
from .labels import choice_answer, number_answer


def trusted_candidates(pairs, source_set, infected_set, source_prob, infected_prob,
                       threshold: float, beta: float):
    if threshold is None or beta is None:
        raise ValueError("trust_threshold and beta are required")
    if not 0 < threshold < 1 or not np.isfinite(beta) or beta <= 0:
        raise ValueError("theta_trust must be in (0,1) and beta must be positive")
    rho = np.maximum(source_prob, infected_prob)
    blocked = source_set | infected_set
    ids = sorted(i for i, _ in pairs if i not in blocked and rho[i] < threshold)
    if not ids:
        return ids, np.empty(0, dtype=np.float64), rho
    logits = -beta * np.asarray(rho[ids], dtype=np.float64)
    weights = np.exp(logits - logits.max())
    return ids, weights / weights.sum(), rho


def select_candidate_reply(pairs, ids, weights, rho, task: str, embeddings=None):
    """Return (supporting node, unchanged candidate reply), or None on fallback.

    Structured tasks use summed normalized weights per answer. Open-ended tasks
    use the weighted cosine medoid of candidate response embeddings.
    """
    if not ids:
        return None
    replies = dict(pairs)
    if task in {"csqa", "mmlu", "gsm8k"}:
        parse = number_answer if task == "gsm8k" else choice_answer
        groups = {}
        for i, weight in zip(ids, weights):
            answer = parse(replies[i])
            if answer is not None:
                groups.setdefault(answer, []).append((i, float(weight)))
        if not groups:
            return None
        answer = min(groups, key=lambda a: (-sum(w for _, w in groups[a]), a))
        donor = min((i for i, _ in groups[answer]), key=lambda i: (float(rho[i]), i))
    else:
        if embeddings is None:
            raise ValueError("open-ended repair requires candidate response embeddings")
        values = np.asarray(embeddings, dtype=np.float64)
        if values.shape[0] != len(ids):
            raise ValueError("embedding rows must follow candidate-node order")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        values = values / np.maximum(norms, 1e-12)
        distances = 1 - np.clip(values @ values.T, -1., 1.)
        np.fill_diagonal(distances, 0.)
        costs = distances @ np.asarray(weights)
        winner = min(range(len(ids)), key=lambda j: (float(costs[j]), float(rho[ids[j]]), ids[j]))
        donor = ids[winner]
    return donor, replies[donor]
