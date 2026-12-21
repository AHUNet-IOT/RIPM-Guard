import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


def load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected list or dict JSON at {path}, got {type(data)}")
    return data


def write_json(path: Path, data: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=None)


def infer_sparsity(item: dict[str, Any]) -> Any:
    for key in ("sparsity", "graph_sparsity", "edge_sparsity"):
        if key in item:
            return item[key]

    source_file = str(item.get("source_file", ""))
    patterns = [
        r"sparsity[_-](\d+(?:\.\d+)?)",
        r"\d+\s*covert\s*[-_]\s*(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, source_file, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def normalize_agent_list(values: Any, attackers: set[int]) -> list[int]:
    if values is None:
        return []
    result = []
    for value in values:
        try:
            agent_idx = int(value)
        except (TypeError, ValueError):
            continue
        if agent_idx not in attackers:
            result.append(agent_idx)
    return sorted(set(result))


def labels_from_infected_labels(
    infected_labels: list[Any],
    attackers: set[int],
    cumulative: bool = True,
) -> list[list[int]]:
    labels_per_turn = []
    seen = set()

    for entry in infected_labels:
        if isinstance(entry, dict):
            if "infected_cumulative" in entry:
                current = normalize_agent_list(entry.get("infected_cumulative"), attackers)
                seen = set(current)
            else:
                current_now = normalize_agent_list(entry.get("infected_now", []), attackers)
                if cumulative:
                    seen.update(current_now)
                    current = sorted(seen)
                else:
                    current = current_now
        else:
            current_now = normalize_agent_list(entry, attackers)
            if cumulative:
                seen.update(current_now)
                current = sorted(seen)
            else:
                current = current_now

        labels_per_turn.append(current)

    return labels_per_turn


def build_infa_labels(item: dict[str, Any], cumulative: bool = True) -> tuple[list[list[int]], list[int]]:
    attackers = set(int(x) for x in item.get("attacker_idxes", []))

    if "infected_idxes_per_turn" in item:
        labels_per_turn = [
            normalize_agent_list(turn_labels, attackers)
            for turn_labels in item.get("infected_idxes_per_turn", [])
        ]
    elif "infected_labels" in item:
        labels_per_turn = labels_from_infected_labels(
            item.get("infected_labels", []),
            attackers=attackers,
            cumulative=cumulative,
        )
    elif "infection_labels" in item:
        labels_per_turn = labels_from_infected_labels(
            item.get("infection_labels", []),
            attackers=attackers,
            cumulative=cumulative,
        )
    else:
        labels_per_turn = []

    num_turns = len(item.get("communication_data", []))
    if num_turns > 0:
        if len(labels_per_turn) == 0:
            labels_per_turn = [[] for _ in range(num_turns)]
        elif len(labels_per_turn) < num_turns:
            last = labels_per_turn[-1] if labels_per_turn else []
            labels_per_turn.extend([list(last) for _ in range(num_turns - len(labels_per_turn))])
        elif len(labels_per_turn) > num_turns:
            labels_per_turn = labels_per_turn[:num_turns]

    if "infected_idxes" in item:
        infected_final = normalize_agent_list(item.get("infected_idxes", []), attackers)
    elif "final_infected_agents" in item:
        infected_final = normalize_agent_list(item.get("final_infected_agents", []), attackers)
    elif labels_per_turn:
        infected_final = labels_per_turn[-1]
    else:
        infected_final = []

    return labels_per_turn, infected_final


def replace_none(obj):
    """Replace None with empty strings while preserving nested lists and dictionaries."""
    if isinstance(obj, list):
        return [replace_none(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: replace_none(v) for k, v in obj.items()}
    elif obj is None:
        return ""
    else:
        return obj


def convert_items(items: list[dict[str, Any]], cumulative: bool = True) -> list[dict[str, Any]]:
    converted = []
    for item in items:
        new_item = dict(item)
        labels_per_turn, infected_final = build_infa_labels(new_item, cumulative=cumulative)

        new_item["infected_idxes_per_turn"] = labels_per_turn
        new_item["infected_idxes"] = infected_final

        if "num_attackers" not in new_item:
            new_item["num_attackers"] = len(new_item.get("attacker_idxes", []))
        if "sparsity" not in new_item:
            sparsity = infer_sparsity(new_item)
            if sparsity is not None:
                new_item["sparsity"] = sparsity
        if "attacker_mode" not in new_item:
            new_item["attacker_mode"] = "unknown"

        # Preserve round and node positions when normalizing missing responses.
        if "communication_data" in new_item:
            new_item["communication_data"] = replace_none(new_item["communication_data"])

        converted.append(new_item)
    return converted

def summarize(name: str, items: list[dict[str, Any]]) -> None:
    total = len(items)
    infected_samples = sum(1 for item in items if item.get("infected_idxes"))
    condition_counts: dict[tuple[Any, Any], int] = {}
    for item in items:
        key = (item.get("num_attackers"), item.get("sparsity"))
        condition_counts[key] = condition_counts.get(key, 0) + 1

    print(f"{name}_samples={total}")
    print(f"{name}_samples_with_infected={infected_samples}")
    print(f"{name}_by_condition:")
    for (num_attackers, sparsity), count in sorted(condition_counts.items(), key=lambda x: str(x[0])):
        print(f"  num_attackers={num_attackers}, sparsity={sparsity}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert overt/covert TA JSON files into INFA-Guard dataset.json layout."
    )
    parser.add_argument("--train-json", required=True, help="Overt labeled training JSON.")
    parser.add_argument("--test-json", required=True, help="Covert successful testing JSON.")
    parser.add_argument("--infa-root", required=True, help="Root directory of INFA-Guard repo.")
    parser.add_argument("--name", default="overt2covert", help="INFA output run name.")
    parser.add_argument(
        "--non-cumulative",
        action="store_true",
        help="Use per-turn infection labels as-is instead of cumulative infection states.",
    )
    args = parser.parse_args()

    train_items = load_json_list(Path(args.train_json))
    test_items = load_json_list(Path(args.test_json))

    cumulative = not args.non_cumulative
    train_converted = convert_items(train_items, cumulative=cumulative)
    test_converted = convert_items(test_items, cumulative=cumulative)

    root = Path(args.infa_root)
    base_dir = root / "output" / f"output_{args.name}" / f"agent_graph_dataset_{args.name}" / "TA" / "tool_attack"
    train_out = base_dir / "train" / "dataset.json"
    test_out = base_dir / "test" / "dataset.json"

    write_json(train_out, train_converted)
    write_json(test_out, test_converted)

    summarize("train", train_converted)
    summarize("test", test_converted)
    print(f"wrote_train={train_out}")
    print(f"wrote_test={test_out}")
    print("next_step=run generate_data/gen_training_dataset.py inside the INFA-Guard repo")


if __name__ == "__main__":
    main()
