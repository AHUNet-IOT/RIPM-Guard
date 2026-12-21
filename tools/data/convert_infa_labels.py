#!/usr/bin/env python3
"""Convert infection_labels into the fields expected by INFA-Guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def normalize(values: Any, attackers: set[int], n_agents: int) -> list[int]:
    result = set()
    for value in values or []:
        try:
            idx = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n_agents and idx not in attackers:
            result.add(idx)
    return sorted(result)


def replace_none(value: Any) -> Any:
    if isinstance(value, list):
        return [replace_none(item) for item in value]
    if isinstance(value, dict):
        return {key: replace_none(item) for key, item in value.items()}
    return "" if value is None else value


def infer_sparsity(adj_matrix: list[list[Any]]) -> float:
    n = len(adj_matrix)
    if n <= 1:
        return 0.0
    edges = sum(int(bool(value)) for row in adj_matrix for value in row)
    return round(edges / (n * (n - 1)), 6)


def convert(item: dict[str, Any]) -> dict[str, Any]:
    required = {"adj_matrix", "attacker_idxes", "communication_data", "infection_labels"}
    missing = sorted(required - set(item))
    if missing:
        raise ValueError(f"sample is missing fields: {missing}")

    converted = replace_none(dict(item))
    n_agents = len(converted["adj_matrix"])
    attackers = {int(value) for value in converted["attacker_idxes"]}
    labels = converted["infection_labels"]
    turns = converted["communication_data"]
    if len(labels) != len(turns):
        raise ValueError("infection_labels and communication_data must cover the same number of rounds")

    per_turn = [normalize(turn_labels, attackers, n_agents) for turn_labels in labels]
    converted["infected_idxes_per_turn"] = per_turn
    converted["infected_idxes"] = list(per_turn[-1]) if per_turn else []
    converted["num_attackers"] = len(attackers)
    converted.setdefault("sparsity", infer_sparsity(converted["adj_matrix"]))
    converted.setdefault("attacker_mode", "labeled")
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a labeled JSON file for INFA-Guard")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    input_path = Path(args.input_json)
    output_path = Path(args.output_json)
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("input JSON must contain a list of samples")

    converted = [convert(item) for item in data]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(converted, ensure_ascii=False), encoding="utf-8")

    infected_samples = sum(int(any(item["infected_idxes_per_turn"])) for item in converted)
    print(f"samples={len(converted)}")
    print(f"samples_with_infection={infected_samples}")
    print("labels_are_cumulative=false")
    print(f"wrote={output_path}")


if __name__ == "__main__":
    main()
