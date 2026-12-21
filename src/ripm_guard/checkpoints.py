"""Load trained model parameters and feature configuration."""
from __future__ import annotations

import joblib
import pickle
import torch

from .constants import METHOD_NAME
from .features import FeatureBuilder
from .model import RIPMNet


def load_model(path: str, device_arg: str | None):
    if joblib is not None:
        bundle = joblib.load(path)
    else:
        with open(path, "rb") as handle:
            bundle = pickle.load(handle)
    required = {"task", "attack_type", "builder", "model_config", "model_state", "thresholds"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"Expected a complete {METHOD_NAME} checkpoint")
    if bundle.get("method", METHOD_NAME) != METHOD_NAME:
        raise ValueError(f"Select a {METHOD_NAME} checkpoint")
    features = bundle["builder"]
    config = bundle["model_config"]
    if (features["task"] != bundle["task"] or features["feature_dim"] != config["input_dim"]
            or features.get("ablation", "none") != config.get("ablation", "none")):
        raise ValueError("Check the task, input dimensions and ablation in the checkpoint")
    if not {"source", "infected_on", "infected_off"}.issubset(bundle["thresholds"]):
        raise ValueError("The checkpoint must include source and infection thresholds")
    device = torch.device(device_arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    builder = FeatureBuilder.from_state(bundle["builder"], str(device))
    model = RIPMNet(**bundle["model_config"]).to(device)
    model.load_state_dict(bundle["model_state"]); model.eval()
    return bundle, builder, model, device
