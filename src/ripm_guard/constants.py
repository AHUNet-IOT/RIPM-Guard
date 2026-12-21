"""Method name, tasks and ablation settings."""
from __future__ import annotations


METHOD_NAME = "RIPM-Guard"


ABLATIONS = (
    "none",
    "no_structured_behavior_features",
    "no_temporal_state",
    "no_topology_propagation",
    "no_source_conditioning",
)


ABLATION_LABELS = {
    "none": "Full",
    "no_structured_behavior_features": "w/o Behavioral Evidence (BE)",
    "no_temporal_state": "w/o Temporal Modeling (TM)",
    "no_topology_propagation": "w/o Topology Propagation (TP)",
    "no_source_conditioning": "w/o Source Conditioning (SC)",
}


TASKS = ("ta", "ma", "csqa", "mmlu", "gsm8k")


ATTACKS = ("overt", "covert")


RECOVERY_TASKS = {"ma", "csqa", "mmlu", "gsm8k"}


CLASS_CLEAN, CLASS_INFECTED, CLASS_SOURCE = 0, 1, 2
