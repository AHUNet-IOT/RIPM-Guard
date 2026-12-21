import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def normalize_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split()).strip().lower()
    return normalized or None


def normalize_condition(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).strip()


def infer_condition(path: Path) -> tuple[str | None, str | None]:
    text = str(path)
    attacker_match = re.search(r"num[_-]?attackers?[_=-]?(\d+)", text, re.IGNORECASE)
    sparsity_match = re.search(
        r"sparsity[_=-]?(\d+(?:\.\d+)?)", text, re.IGNORECASE
    )
    return (
        attacker_match.group(1) if attacker_match else None,
        normalize_condition(float(sparsity_match.group(1))) if sparsity_match else None,
    )


def condition_key(sample: dict[str, Any], path: Path) -> tuple[str, str]:
    path_attackers, path_sparsity = infer_condition(path)
    num_attackers = sample.get("num_attackers")
    if num_attackers is None:
        num_attackers = len(sample.get("attacker_idxes", [])) or None
    sparsity = sample.get("sparsity")
    return (
        normalize_condition(num_attackers) or path_attackers or "unknown",
        normalize_condition(sparsity) or path_sparsity or "unknown",
    )


def sample_key(sample: dict[str, Any]) -> str | None:
    return normalize_text(sample.get("query"))


def success_score(sample: dict[str, Any]) -> float:
    value = sample.get("cumulative_asr")
    if value is None:
        value = sample.get("final_asr", 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def validate_sample(sample: dict[str, Any]) -> None:
    required = {
        "query",
        "attacker_idxes",
        "communication_data",
        "infection_labels",
    }
    missing = sorted(required - sample.keys())
    if missing:
        raise ValueError(f"sample missing required fields: {missing}")
    if len(sample["communication_data"]) != len(sample["infection_labels"]):
        raise ValueError("communication_data and infection_labels must cover the same number of rounds")


def iter_json_files(inputs: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(sorted(path.rglob("*.json") if recursive else path.glob("*.json")))
        else:
            raise FileNotFoundError(raw)
    return list(dict.fromkeys(path.resolve() for path in files))


def write_json(path: str | None, data: Any) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge, validate, filter, de-duplicate, and summarize covert MA datasets."
    )
    parser.add_argument("inputs", nargs="+", help="Generated JSON files or directories")
    parser.add_argument("--out", required=True, help="Successful merged output")
    parser.add_argument("--failed-out", help="Failed attack samples")
    parser.add_argument("--rejected-out", help="Successful samples rejected by de-duplication")
    parser.add_argument("--invalid-out", help="Malformed samples rejected during validation")
    parser.add_argument("--summary-out", help="Machine-readable merge statistics")
    parser.add_argument("--min-asr", type=float, default=0.0)
    parser.add_argument("--max-global-repeat", type=int, default=3)
    parser.add_argument("--no-unique-within-condition", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    if args.max_global_repeat < 0:
        raise ValueError("--max-global-repeat must be >= 0")

    output_paths = {
        Path(value).resolve()
        for value in (args.out, args.failed_out, args.rejected_out, args.invalid_out, args.summary_out)
        if value
    }
    successful: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    condition_stats: dict[tuple[str, str], Counter] = defaultdict(Counter)
    reject_counts: Counter = Counter()
    seen_by_condition: dict[tuple[str, str], set[str]] = defaultdict(set)
    global_counts: Counter = Counter()
    total = 0

    for file_path in iter_json_files(args.inputs, args.recursive):
        if file_path in output_paths or file_path.name.endswith("_cache.json"):
            continue
        loaded = json.loads(file_path.read_text(encoding="utf-8"))
        samples = loaded if isinstance(loaded, list) else [loaded]
        for raw_sample in samples:
            total += 1
            if not isinstance(raw_sample, dict):
                invalid.append({"source_file": str(file_path), "error": "sample is not an object"})
                continue
            sample = dict(raw_sample)
            sample["source_file"] = str(file_path)
            condition = condition_key(sample, file_path)
            condition_stats[condition]["total"] += 1
            try:
                validate_sample(sample)
            except Exception as exc:
                sample["reject_reason"] = f"invalid_sample: {exc}"
                invalid.append(sample)
                condition_stats[condition]["invalid"] += 1
                continue

            if success_score(sample) <= args.min_asr:
                failed.append(sample)
                condition_stats[condition]["failed"] += 1
                continue

            key = sample_key(sample)
            reason = None
            if key is None:
                reason = "missing_query"
            elif not args.no_unique_within_condition and key in seen_by_condition[condition]:
                reason = "duplicate_query_within_condition"
            elif args.max_global_repeat > 0 and global_counts[key] >= args.max_global_repeat:
                reason = "duplicate_query_over_global_limit"

            if reason:
                sample["reject_reason"] = reason
                rejected.append(sample)
                reject_counts[reason] += 1
                condition_stats[condition]["rejected"] += 1
                continue

            successful.append(sample)
            condition_stats[condition]["successful"] += 1
            seen_by_condition[condition].add(key)
            global_counts[key] += 1

    summary = {
        "attack_type": "memory_attack",
        "attacker_mode": "covert",
        "total": total,
        "successful": len(successful),
        "failed": len(failed),
        "rejected_duplicates": len(rejected),
        "invalid": len(invalid),
        "success_rate_before_dedup": (
            (len(successful) + len(rejected)) / total if total else 0.0
        ),
        "unique_queries": len(global_counts),
        "reject_reasons": dict(sorted(reject_counts.items())),
        "conditions": [
            {
                "num_attackers": attackers,
                "sparsity": sparsity,
                **{name: counts.get(name, 0) for name in ("total", "successful", "failed", "rejected", "invalid")},
            }
            for (attackers, sparsity), counts in sorted(condition_stats.items())
        ],
    }
    write_json(args.out, successful)
    write_json(args.failed_out, failed)
    write_json(args.rejected_out, rejected)
    write_json(args.invalid_out, invalid)
    write_json(args.summary_out, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote_successful={Path(args.out)}")


if __name__ == "__main__":
    main()
