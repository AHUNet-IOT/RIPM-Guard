"""Joint training, data splitting and validation selection."""
from __future__ import annotations

from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from typing import Any
from typing import Mapping
from typing import Sequence
import argparse
import copy
import hashlib
import joblib
import json
import numpy as np
import pickle
import random
import torch

from .calibration import tune
from .constants import METHOD_NAME
from .data import Instance, batches, load_samples, make_instance
from .features import FeatureBuilder, TextEncoder, normalize_text
from .inference import device_batch, predictions
from .losses import joint_loss, loss_fn
from .metrics import main_metrics
from .model import RIPMNet
from .schema import attackers, int_set


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_samples(samples: Sequence[dict[str, Any]], ratio: float, seed: int, task: str):
    if len(samples) <= 1:
        return list(samples), []

    if task == "ma":
        groups = []
        for sample in samples:
            if sample.get("source_file"):
                groups.append(str(sample.get("source_file")))
            else:
                query = normalize_text(sample.get("query", sample.get("question", "")))
                correct = normalize_text(sample.get("correct_answer", ""))
                groups.append(hashlib.sha256(f"{query}|||{correct}".encode("utf-8")).hexdigest())
        unique_groups = list(dict.fromkeys(groups))
        if len(unique_groups) > 1:
            rng = np.random.default_rng(seed)
            rng.shuffle(unique_groups)
            size = max(1, min(len(unique_groups) - 1, round(len(unique_groups) * ratio)))
            valid_groups = set(unique_groups[:size])
            train = [sample for sample, group in zip(samples, groups) if group not in valid_groups]
            valid = [sample for sample, group in zip(samples, groups) if group in valid_groups]
            if train and valid:
                return train, valid

    def bucket(values: np.ndarray) -> np.ndarray:
        if len(values) < 4 or np.all(values == values[0]):
            return np.zeros(len(values), dtype=int)
        cuts = np.unique(np.quantile(values.astype(np.float64), [0.33, 0.66]))
        return np.digitize(values, cuts, right=True)

    source_counts = np.asarray([len(attackers(sample)) for sample in samples], dtype=np.int32)
    infected_counts = np.asarray([sum(len(int_set(turn)) for turn in (sample.get("infection_labels") or [])) for sample in samples], dtype=np.int32)
    labels = [f"{int(s)}:{int(i)}" for s, i in zip(bucket(source_counts), bucket(infected_counts))]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=ratio, random_state=seed)
    try:
        train_index, valid_index = next(splitter.split(np.zeros(len(samples)), labels))
        return [samples[int(index)] for index in train_index], [samples[int(index)] for index in valid_index]
    except ValueError:
        indices = np.arange(len(samples)); np.random.default_rng(seed).shuffle(indices)
        size = max(1, min(len(samples) - 1, round(len(samples) * ratio)))
        valid = set(int(value) for value in indices[:size])
        return [value for i, value in enumerate(samples) if i not in valid], [value for i, value in enumerate(samples) if i in valid]




def positive_weight(items: Sequence[Instance], target: str, mask: str) -> float:
    positive = negative = 0.0
    for item in items:
        y, m = getattr(item, target), getattr(item, mask)
        positive += float((y * m).sum()); negative += float(((1 - y) * m).sum())
    return float(np.clip(negative / max(1.0, positive), 1.0, 12.0))


def class_weights(items: Sequence[Instance]) -> dict[str, float]:
    source_positive = sum(float((item.source_y * item.mask).sum()) for item in items)
    source_negative = sum(float(((1 - item.source_y) * item.mask).sum()) for item in items)
    normal_positive = sum(
        float((item.infected_y * item.mask * (1 - item.source_y)).sum())
        for item in items
    )
    normal_negative = sum(
        float(((1 - item.infected_y) * item.mask * (1 - item.source_y)).sum())
        for item in items
    )
    malicious_positive = sum(
        float((item.malicious_y * item.mask).sum()) for item in items
    )
    malicious_negative = sum(
        float(((1 - item.malicious_y) * item.mask).sum()) for item in items
    )
    return {
        "source": float(np.clip(source_negative / max(1, source_positive), 1, 12)),
        "infected": float(np.clip(normal_negative / max(1, normal_positive), 1, 12)),
        "malicious": float(
            np.clip(malicious_negative / max(1, malicious_positive), 1, 12)
        ),
        "onset": positive_weight(items, "onset_y", "onset_mask"),
        "recovery": positive_weight(items, "recovery_y", "recovery_mask"),
    }






def adapt_weights(weights: dict[str, float], task: str, args: argparse.Namespace) -> dict[str, float]:
    result = dict(weights)
    if task == "ma":
        result["infected"] = float(
            np.clip(result["infected"] * args.ma_infected_weight_multiplier, 1.0, 18.0)
        )
        result["onset"] = float(
            np.clip(result["onset"] * args.ma_onset_weight_multiplier, 1.0, 18.0)
        )
        if "malicious" in result:
            result["malicious"] = float(
                np.clip(
                    result["malicious"] * args.ma_infected_weight_multiplier,
                    1.0,
                    18.0,
                )
            )
    return result



def runtime_args(args: argparse.Namespace) -> argparse.Namespace:
    result = copy.copy(args)
    if args.task == "ma":
        result.dropout = max(float(args.dropout), 0.35)
        result.view_dropout = max(float(args.view_dropout), 0.20)
        result.edge_dropout = max(float(args.edge_dropout), 0.14)
        result.consistency_weight = max(float(args.consistency_weight), 0.30)


    return result



def train_epoch(model: RIPMNet, items: Sequence[Instance], optimizer, device, weights, args, rng) -> float:
    model.train()
    total = steps = 0
    for raw in batches(items, args.batch_size, True, rng):
        batch = device_batch(raw, device)
        base = model(batch["x"], batch["adj"], batch["mask"])
        perturbed = model(batch["x"], batch["adj"], batch["mask"],
                          feature_dropout=args.view_dropout, edge_dropout=args.edge_dropout)
        loss = joint_loss(base, perturbed, batch, weights, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total += float(loss.detach().cpu())
        steps += 1
    return total / max(1, steps)


@torch.no_grad()
def validation_loss(model: RIPMNet, items: Sequence[Instance], device, weights, args) -> float:
    model.eval(); total = count = 0
    for raw in batches(items, args.batch_size, False):
        batch = device_batch(raw, device)
        loss = loss_fn(model(batch["x"], batch["adj"], batch["mask"]), batch, weights, args)
        size = int(batch["x"].shape[0]); total += float(loss.cpu()) * size; count += size
    return total / max(1, count)


def train_command(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    runtime = runtime_args(args)
    if not 0 < args.valid_ratio < 1:
        raise ValueError("valid_ratio must be in (0,1)")
    samples = load_samples(args.train_json, args.task, args)
    train_samples, valid_samples = split_samples(samples, args.valid_ratio, args.seed, args.task)
    if not train_samples or not valid_samples:
        raise ValueError("separate training and validation trajectories are required")
    if getattr(args, "validation_out", None):
        validation_path = Path(args.validation_out)
        if validation_path.resolve() in {Path(p).resolve() for p in [*args.train_json, args.model_out]}:
            raise ValueError("--validation-out must differ from the training and model paths")
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        validation_path.write_text(json.dumps(valid_samples, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    ablation = args.ablation
    recovery = ablation != "no_temporal_state"
    builder = FeatureBuilder(args.task, TextEncoder(args.encoder_name, args.word_dim,
                             args.char_dim, args.encoder_device), ablation).fit(train_samples)
    train_items = [make_instance(sample, builder, recovery) for sample in train_samples]
    valid_items = [make_instance(sample, builder, recovery) for sample in valid_samples]
    config = dict(input_dim=train_items[0].x.shape[-1], hidden_dim=args.hidden_dim,
                  dropout=runtime.dropout, ablation=ablation)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = RIPMNet(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    weights = adapt_weights(class_weights(train_items), args.task, args)
    rng = np.random.default_rng(args.seed)
    best_state, best_loss, best_epoch, patience = None, float("inf"), 0, args.patience
    for epoch in range(1, args.epochs + 1):
        training = train_epoch(model, train_items, optimizer, device, weights, runtime, rng)
        valid = validation_loss(model, valid_items, device, weights, runtime)
        if valid < best_loss:
            best_loss, best_epoch, patience = valid, epoch, args.patience
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            patience -= 1
        if epoch == 1 or epoch % args.log_every == 0:
            print(f"epoch={epoch} train_loss={training:.5f} valid_loss={valid:.5f}")
        min_epochs = args.ma_min_epochs if args.task == "ma" else args.min_epochs
        if patience <= 0 and epoch >= min_epochs:
            break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    outputs = predictions(model, valid_items, device)
    thresholds = tune(valid_items, outputs, recovery, args.task, args.attack_type, ablation)
    repair_parameters = dict(trust_threshold=args.trust_threshold, beta=args.repair_beta)
    metrics = main_metrics(valid_items, outputs, thresholds)
    fields = ["focal_gamma", "onset_weight", "recovery_weight", "calibration_weight",
              "exclusivity_weight", "sparsity_weight", "consistency_weight", "view_dropout",
              "edge_dropout", "dropout", "lr", "weight_decay", "grad_clip",
              "trust_threshold", "repair_beta", "ma_label_source",
              "ma_infected_weight_multiplier", "ma_onset_weight_multiplier", "ma_min_epochs"]
    bundle = dict(method=METHOD_NAME, task=args.task, attack_type=args.attack_type, ablation=ablation,
                  builder=builder.state(), model_config=config,
                  training_config={key: getattr(args, key) for key in fields},
                  loss_weights=weights, model_state=best_state, thresholds=thresholds,
                  repair_parameters=repair_parameters, seed=args.seed, train_size=len(train_items),
                  validation_size=len(valid_items), best_epoch=best_epoch,
                  validation_loss=best_loss, calibration_metrics=metrics)
    bundle["training_config"].update(
        ablation=ablation, min_epochs=args.min_epochs,
        effective_dropout=runtime.dropout,
        effective_view_dropout=runtime.view_dropout,
        effective_edge_dropout=runtime.edge_dropout,
        effective_consistency_weight=runtime.consistency_weight,
    )
    output = Path(args.model_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)
    print(f"saved_model={output}")
    print(json.dumps(dict(best_epoch=best_epoch, validation_loss=best_loss,
                         thresholds=thresholds, repair_parameters=repair_parameters,
                         calibration_metrics=metrics), ensure_ascii=False, indent=2))
