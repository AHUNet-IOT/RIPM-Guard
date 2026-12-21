# Online defense

Install `python -m pip install -e ".[live]"` and set `OPENAI_API_KEY` in the shell. Set `OPENAI_BASE_URL` if your endpoint requires it. The [.env.example](../.env.example) file is a template. Live calls may incur charges.

## Inputs

Supply a list of trajectories or a JSON object with a `samples` list. Include `system_prompts` in node order, `adj_matrix`, `attacker_idxes` and the [task fields](data_format.md). A live run uses the supplied prompts. The attack label alone does not generate a new setting. The synthetic offline examples omit live prompts.

A confirmed source stays isolated for the rest of the trajectory and cannot supply a replacement reply. Infection is reassessed each round so a benign agent can recover. Each new sample starts with an empty set of confirmed sources. [Prefix replay](evaluation.md) follows the same rule.

## Validation and test

If the checkpoint does not contain both repair parameters, pass the missing values on the command line. The trust threshold must lie strictly between 0 and 1 and the repair coefficient must be positive. The same interface applies to all control strategies. Configuration is checked before the first API request.

In these Bash examples `THETA` and `BETA` denote the reader's candidate values. Use a different output file for each candidate. The [training example](training.md) exports the validation split.

```bash
python scripts/defend.py --task csqa --attack-type covert --model checkpoints/csqa_covert.joblib --dataset-json data/processed/csqa/covert_validation.json --graph-type chain --experiment validation --trust-threshold "$THETA" --repair-beta "$BETA" --out "results/validation/csqa_covert_chain_${THETA}_${BETA}.json"
python tools/results/compare_defense_metrics.py --attack-mode PI --dataset csqa --reference-json data/processed/csqa/covert_validation.json --ours "results/validation/csqa_covert_chain_${THETA}_${BETA}.json" --out-json "results/validation/metrics_${THETA}_${BETA}.json" --out-csv "results/validation/metrics_${THETA}_${BETA}.csv"
```

After selecting the pair on validation data, set `THETA` and `BETA` to the frozen values for the test run.

```bash
python scripts/defend.py --task csqa --attack-type covert --model checkpoints/csqa_covert.joblib --dataset-json data/processed/csqa/covert_test.json --graph-type chain --trust-threshold "$THETA" --repair-beta "$BETA" --out results/main/csqa_covert_chain.json
```

| Option | Meaning |
|---|---|
| `--graph-type` | `random` uses the supplied matrix. `chain`, `tree` and `star` construct the selected graph. |
| `--num-dialogue-turns 3` | Initial replies plus three communication rounds. |
| `--control-strategy full` | Isolate sources and repair affected replies using trusted candidates. |
| `--control-strategy source_only` | Isolate sources and retain other replies. |
| `--control-strategy direct_pruning` | Suppress replies from detected sources and infected nodes. |
| `--experiment` | `main` for the main evaluation, `validation` for tuning, `ablation` for Fig. 5. |

The output is saved after each round. Repeating the command preserves completed samples and restarts incomplete samples from their initial round. A changed model, input, sample count or run configuration requires a new output path. Resuming requires a run identifier. Scoring can also use files without one. `--fresh` explicitly starts over at the selected output path.
