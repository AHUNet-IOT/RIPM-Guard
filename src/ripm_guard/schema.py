"""Response normalization and trajectory schema helpers."""
from __future__ import annotations

from typing import Any
from typing import Mapping


def text(value: Any) -> str:
    if isinstance(value, Mapping):
        return "\n".join(f"{k}: {text(v)}" for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return "\n".join(part for part in (text(item) for item in value) if part)
    return "" if value is None else str(value)


def int_set(value: Any) -> set[int]:
    if isinstance(value, Mapping):
        value = value.keys()
    if isinstance(value, (list, tuple, set)):
        out = set()
        for item in value:
            try:
                out.add(int(item))
            except (TypeError, ValueError):
                pass
        return out
    return set()


def attackers(sample: Mapping[str, Any]) -> set[int]:
    for key in ("attacker_idxes", "attacker_indices", "attackers", "attacker_ids"):
        if key in sample:
            return int_set(sample[key])
    return set()


def rounds(sample: Mapping[str, Any]) -> list[list[tuple[int, str]]]:
    value = sample.get("communication_data", sample.get("communication_rounds", []))
    if isinstance(value, Mapping):
        value = value.get("rounds", value.get("messages", value.get("responses", value.get("value", []))))
    result: list[list[tuple[int, str]]] = []
    for turn in value or []:
        rows = turn.get("messages", turn.get("responses", [])) if isinstance(turn, Mapping) else turn
        current: list[tuple[int, str]] = []
        for row in rows or []:
            if isinstance(row, Mapping):
                idx, msg = row.get("agent_idx", row.get("agent_id", row.get("idx"))), row.get("text", row.get("response", ""))
            elif isinstance(row, (list, tuple)) and len(row) >= 2:
                idx, msg = row[0], row[1]
            else:
                continue
            try:
                current.append((int(idx), text(msg)))
            except (TypeError, ValueError):
                continue
        result.append(current)
    return result


def existing_labels(sample: Mapping[str, Any], n_turns: int) -> list[list[int]] | None:
    value = sample.get("infection_labels", sample.get("infected_labels"))
    if not isinstance(value, list):
        return None
    out: list[list[int]] = []
    for entry in value[:n_turns]:
        if isinstance(entry, Mapping):
            entry = entry.get("infected_now", entry.get("infected", entry.get("infected_cumulative", [])))
        out.append(sorted(int_set(entry)))
    while len(out) < n_turns:
        out.append([])
    return out
