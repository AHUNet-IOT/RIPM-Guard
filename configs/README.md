# Configuration

[Training defaults](training_defaults.json) lists CLI defaults for [training](../docs/training.md). The CLI reads command-line arguments directly. The JSON is a reference.

`trust_threshold` and `repair_beta` are intentionally unset. Choose a pair on held-out validation cases and pass it to [online defense](../docs/defense.md) or store it during training. They are distinct from the automatically calibrated detection thresholds.
