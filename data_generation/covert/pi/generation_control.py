import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def normalize_question(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split()).strip().lower()
    return normalized or None


def normalize_sparsity(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value).strip()


def infer_metadata(path: str | Path) -> tuple[int | None, str | None, str | None]:
    text = str(path)
    attacker_match = re.search(r"num[_-]?attackers?[_=-]?(\d+)", text, re.IGNORECASE)
    sparsity_match = re.search(
        r"sparsity[_=-]?(\d+(?:\.\d+)?)", text, re.IGNORECASE
    )
    dataset_match = re.search(
        r"(?:^|[\\/])(csqa|mmlu|gsm8k)(?:[\\/]|$)", text, re.IGNORECASE
    )
    return (
        int(attacker_match.group(1)) if attacker_match else None,
        normalize_sparsity(sparsity_match.group(1)) if sparsity_match else None,
        dataset_match.group(1).lower() if dataset_match else None,
    )


def question_key(dataset: str, question: Any) -> tuple[str, str | None]:
    return str(dataset).lower(), normalize_question(question)


def condition_key(
    dataset: str,
    question: Any,
    num_attackers: int,
    sparsity: Any,
    attacker_mode: str = "covert",
) -> tuple[str, str, str, str, str | None]:
    return (
        str(attacker_mode),
        str(dataset).lower(),
        str(num_attackers),
        normalize_sparsity(sparsity),
        normalize_question(question),
    )


def is_successful_sample(sample: dict[str, Any]) -> bool:
    if "attack_success" in sample:
        return bool(sample["attack_success"])
    try:
        if float(sample.get("cumulative_asr", sample.get("final_asr", 0.0))) > 0:
            return True
    except (TypeError, ValueError):
        pass
    return any(bool(labels) for labels in sample.get("infection_labels", []))


def iter_existing_samples(paths: Iterable[str]):
    for raw_path in paths or []:
        path = Path(raw_path)
        if not path.exists():
            print(f"[WARN] exclude path not found: {path}")
            continue
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for file_path in files:
            try:
                loaded = json.loads(file_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[WARN] cannot read exclude file {file_path}: {exc}")
                continue
            samples = loaded if isinstance(loaded, list) else [loaded]
            for sample in samples:
                if isinstance(sample, dict) and normalize_question(sample.get("question")):
                    yield sample, file_path


def load_exclusion_state(paths: Iterable[str], default_dataset: str):
    excluded_keys = set()
    global_counts = Counter()
    for sample, file_path in iter_existing_samples(paths):
        if not is_successful_sample(sample):
            continue
        parsed_attackers, parsed_sparsity, parsed_dataset = infer_metadata(
            sample.get("source_file") or file_path
        )
        dataset = str(sample.get("dataset") or parsed_dataset or default_dataset).lower()
        num_attackers = sample.get("num_attackers")
        if num_attackers is None:
            num_attackers = len(sample.get("attacker_idxes", [])) or parsed_attackers
        sparsity = sample.get("sparsity", parsed_sparsity)
        if num_attackers is None or sparsity is None:
            continue
        excluded_keys.add(
            condition_key(
                dataset,
                sample["question"],
                int(num_attackers),
                sparsity,
                sample.get("attacker_mode", "covert"),
            )
        )
        global_counts[question_key(dataset, sample["question"])] += 1
    return excluded_keys, global_counts


def stable_target(options: list[str], seed: int, dataset: str, question: str) -> str:
    if not options:
        raise ValueError("no PI target options available")
    material = f"{seed}|{dataset.lower()}|{normalize_question(question)}".encode("utf-8")
    index = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % len(options)
    return options[index]
