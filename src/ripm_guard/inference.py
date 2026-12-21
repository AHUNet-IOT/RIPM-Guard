"""Device transfer and no-gradient probability inference."""
from __future__ import annotations

from typing import Mapping
from typing import Sequence
import numpy as np
import torch

from .data import Instance, collate
from .model import RIPMNet


def device_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def predictions(model: RIPMNet, items: Sequence[Instance], device) -> list[dict[str, np.ndarray]]:
    model.eval()
    result = []
    for item in items:
        batch = device_batch(collate([item]), device)
        output = model(batch["x"], batch["adj"], batch["mask"])
        result.append({key: value[0].cpu().numpy() for key, value in output.items()})
    return result
