"""Offline detector evaluation on labeled trajectories."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json

import numpy as np

from .checkpoints import load_model
from .constants import METHOD_NAME
from .data import load_samples, make_instance
from .decoding import decode_latest
from .inference import predictions
from .schema import rounds
from .metrics import comparison_rows, main_metrics, node_rows


def replay_prefixes(sample, builder, model, device, thresholds):
    """Keep only each prefix's newest decisions, as in online observation."""
    turns = rounds(sample)
    if len(turns) != 4 or sample.get("status", "ok") != "ok":
        raise ValueError("Paper detection requires a completed trajectory at t=0,1,2,3")
    fields = ("source_prob", "infected_prob", "onset_prob", "recovery_prob")
    recorded = {name: [] for name in (*fields, "decoded_source", "decoded_infected")}
    confirmed_sources: set[int] = set()
    for t in range(4):
        prefix = dict(sample, communication_data=turns[:t + 1],
                      infection_labels=sample["infection_labels"][:t + 1])
        prefix.pop("communication_rounds", None)
        prefix.pop("raw_communication_data", None)
        item = make_instance(prefix, builder, model.use_temporal_state)
        output = predictions(model, [item], device)[0]
        source, infected = decode_latest(
            output["source_prob"], output["infected_prob"], item.mask,
            thresholds, confirmed_sources,
        )
        for name in fields:
            recorded[name].append(output[name][-1])
        recorded["decoded_source"].append(source)
        recorded["decoded_infected"].append(infected)
    if any(row.shape != item.mask[-1].shape for row in recorded["source_prob"]):
        raise ValueError("A stable node set or a full adjacency matrix is required")
    return item, {key: np.stack(rows) for key, rows in recorded.items()}


def eval_command(args: argparse.Namespace) -> None:
    bundle, builder, model, device = load_model(args.model, args.device)
    if bundle["task"] != args.task or bundle["attack_type"] != args.attack_type:
        raise ValueError(
            f"checkpoint is {bundle['task']}/{bundle['attack_type']}, "
            f"command is {args.task}/{args.attack_type}"
        )
    checkpoint_ablation = str(
        bundle.get(
            "ablation",
            bundle.get("training_config", {}).get("ablation", "none"),
        )
    )
    requested_ablation = getattr(args, "ablation", None)
    if requested_ablation is not None and requested_ablation != checkpoint_ablation:
        raise ValueError(
            f"checkpoint ablation is {checkpoint_ablation!r}, "
            f"command requested {requested_ablation!r}"
        )
    samples = load_samples(args.eval_json, args.task, args)
    replay = getattr(args, "prefix_replay", False)
    if replay:
        pairs = [replay_prefixes(sample, builder, model, device, bundle["thresholds"])
                 for sample in samples]
        items, outputs = zip(*pairs)
    else:
        items = [make_instance(sample, builder, model.use_temporal_state) for sample in samples]
        outputs = predictions(model, items, device)
    metrics = main_metrics(items, outputs, bundle["thresholds"], source_final_round=True)
    result = {
        "method": METHOD_NAME,
        "prefix_replay": replay,
        "task": args.task,
        "attack_type": args.attack_type,
        "ablation": checkpoint_ablation,
        "model": args.model,
        "data": args.eval_json,
        "thresholds": bundle["thresholds"],
        "metrics": metrics,
    }
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"wrote={path}")
    if args.comparison_csv:
        path = Path(args.comparison_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(comparison_rows(samples, items, outputs, bundle["thresholds"]))
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0])
                if rows
                else ["sample_id", "round"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote={path}")
    if args.node_csv:
        path = Path(args.node_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(node_rows(samples, items, outputs, bundle["thresholds"]))
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0])
                if rows
                else ["sample_id", "round", "agent"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote={path}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
