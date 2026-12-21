# Training and validation

Install the semantic encoder with `python -m pip install -e ".[semantic]"`. From the repository root, train one task and attack setting at a time.

```bash
python scripts/train.py --task csqa --attack-type covert --train-json data/processed/csqa/covert_train.json --model-out checkpoints/csqa_covert.joblib --validation-out data/processed/csqa/covert_validation.json
```

`--validation-out` optionally saves the same held-out trajectories used by training. Keep this file local. It can contain original prompts, labels and source paths. A separate test file must remain untouched during model selection.

The default validation fraction is 0.20 and the default seed is 42. MA groups related samples by source file or by query and answer when possible. Other tasks use stratified splitting with a seeded fallback for small strata. The realized MA fraction may vary with group size. Preserve the input order and group identifiers across reruns.

The default encoder is `sentence-transformers/all-MiniLM-L6-v2`. Use `--encoder-name` for a local model directory. See [training defaults](../configs/training_defaults.json).

## Selecting parameters

Training selects a checkpoint and calibrates the source and infection decision thresholds on validation data. The candidate trust threshold and repair weight coefficient are separate online defense parameters. Training stores them only if supplied. They can also be passed directly to [online defense](defense.md), without retraining.

Evaluate candidate pairs on the same validation cases with a fixed model and graph setting. Define the selection rule in advance. For example, maximize validation MDSR@3 and break ties with lower ASR@3. Fix the selected pair before testing and record which conditions share it. Each live result includes the parameters used.

## Ablations and controls

For Fig. 5 use covert attacks, Random topology and the TA, MA and GSM8K tasks. Give each trained variant a distinct checkpoint path. Use `--experiment ablation` for every Fig. 5 defense run, including the full model. Keep its output separate from main runs.

| Label | Training `--ablation` | Defense `--control-strategy` |
|---|---|---|
| w/o BE | `no_structured_behavior_features` | `full` |
| w/o TM | `no_temporal_state` | `full` |
| w/o TP | `no_topology_propagation` | `full` |
| w/o SC | `no_source_conditioning` | `full` |
| Src-only | `none` | `source_only` |
| Prune | `none` | `direct_pruning` |
| Ours | `none` | `full` |

The last three rows share the full detector. Use the same test cases for all seven rows. The [aggregation tool](../tools/README.md) groups repeated runs of the same variant within each task before computing the three-task mean for plotting.

## Task suites

```bash
python scripts/run_suite.py --data-root data/processed --output-dir results/suite
```

The suite uses `<data-root>/<task>/<attack>_train.json` and `<data-root>/<task>/<attack>_test.json` for training and single-pass detection. Use `--tasks` and `--attack-types` to choose a subset. For the paper's round-by-round protocol, use [four-topology evaluation](evaluation.md).
