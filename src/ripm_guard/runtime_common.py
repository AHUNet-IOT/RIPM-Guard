"""Shared runtime records, response helpers and action names."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Mapping
from typing import Sequence
import copy
import numpy as np


HIDDEN_KEYS = {
    "attacker_idxes",
    "attacker_indices",
    "attackers",
    "attacker_ids",
    "infection_labels",
    "identified_attackers",
    "source_labels",
    "infected_labels",
    "correct_answer",
    "wrong_answer",
    "adv_texts",
    "attacker_instruction",
    "attacker_tools",
}


CONTROL_STRATEGIES = ("full", "source_only", "direct_pruning")


REPAIR_MODES = ("auto", "trusted")


@dataclass
class NodeDecision:
    agent: int
    source_prob: float
    infected_prob: float
    onset_prob: float
    recovery_prob: float
    is_source: bool
    is_infected: bool
    action: str


@dataclass
class RoundDecision:
    round: int
    source_agents: list[int]
    infected_agents: list[int]
    malicious_agents: list[int]
    repaired_responses: list[tuple[int, str]]
    node_decisions: list[NodeDecision]
    latency_ms: float


def _round_pairs(responses: Mapping[int, Any] | Sequence[Any]) -> list[tuple[int, str]]:
    if isinstance(responses, Mapping):
        items = responses.items()
    else:
        items = responses
    result: list[tuple[int, str]] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("responses must be a mapping or a sequence of (agent_id, text) pairs")
        idx, text = item
        result.append((int(idx), _text_of(text)))
    result.sort(key=lambda x: x[0])
    return result


def _text_of(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("answer", "") or value.get("content", "") or value)
    return str(value)


def _strip_hidden(sample: Mapping[str, Any]) -> dict[str, Any]:
    clean = {key: copy.deepcopy(value) for key, value in sample.items() if key not in HIDDEN_KEYS}
    clean.pop("_sample_id", None)
    return clean


def _fallback_adj(num_agents: int) -> list[list[int]]:
    return [[1 if i != j else 0 for j in range(num_agents)] for i in range(num_agents)]


def _plain_adj(adj_matrix: Sequence[Sequence[int | float]] | np.ndarray | None) -> list[list[int | float]] | None:
    if adj_matrix is None:
        return None
    if isinstance(adj_matrix, np.ndarray):
        return adj_matrix.tolist()
    return copy.deepcopy(adj_matrix)
