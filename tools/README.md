# Results and figures

Run commands from the repository root. All rates in result files are fractions from 0 to 1. The plots display percentages.

| Paper output | Input | Script or output |
|---|---|---|
| Fig. 3 | Final-round node accuracy and F1 | [Four-topology detection](../scripts/evaluate_four_topologies.py) and optional baseline CSV |
| Table I | All-round benign infection accuracy and F1 | `metrics` in `four_topology_mean.json` |
| Fig. 4 | ASR and MDSR by round | `round_dynamics.csv` |
| Table II | Final ASR and MDSR | `main_results.csv` |
| Fig. 5 | Four ablations, two controls and the full model | `ablation_results.csv` |
| Table III | Benign safe-to-unsafe transitions | `transition_counts.csv` and `state_transitions.csv` |

## Aggregate complete experiments

The [shared scorer](results/compare_defense_metrics.py) evaluates a single condition. The [aggregation tool](results/build_paper_results.py) processes directories of visible interaction logs. Keep the output of each method under a separate directory. Use a separate filename for each task, setting, topology and run.

```bash
python tools/results/build_paper_results.py --method-root RIPM-Guard=results/main --reference-root data/processed --metric-root results/scores --out-dir results/aggregate
```

Repeat `--method-root NAME=PATH` in the same command to include [baselines](../baselines/README.md). Use the figure labels listed below. Files named `no_defense.json` represent Inherent Defense. The tool recognizes the original `defended_run` wrapper for AgentXposed. Explicitly label the topology in each filename or result record.

For MA, the default mode reuses saved per-round metric JSON files, with no API calls. A previously saved rate alone is insufficient to infer transition counts. To obtain missing counts, score the original visible responses with the shared scorer and the corresponding references. Alternatively, `--ma-mode judge --ma-cache results/ma_cache.json` enables billable semantic judgments. Review `warnings.txt` and `unresolved_ma_metrics.csv` before interpreting a partial run.

Table II averages Random, Chain, Tree and Star equally for each task. Table III pools counts across those graphs. Both calculate `Overall` only when all five tasks are present. See [metric definitions](../docs/evaluation.md).

## Ablations

Store the [seven variants](../docs/training.md) under `results/ablations/` using `--experiment ablation`. For example, the full reference uses the full checkpoint and `--control-strategy full`. To aggregate these separately, use the following command. It leaves the main table files in place.

```bash
python tools/results/build_paper_results.py --method-root RIPM-Guard=results/ablations --include-ablation --reference-root data/processed --metric-root results/scores --out-dir results/aggregate
```

The result has one row per variant and task, averaging repeated runs within that cell. Fig. 5 needs all 21 cells for covert Random on TA, MA and GSM8K. Validation runs are excluded. Include the variant metadata in each log.

## Plotting

Plotting is optional. [The figure script](plots/plot_experiment_figures.py) reads completed results and does not train models or call APIs.

```bash
python -m pip install -e ".[plots]"
python tools/plots/plot_experiment_figures.py --figures 3 4 5 --format both
```

Use `--figures 4` to draw a single figure. Choose `--format png` or `--format pdf` for one format. By default the numerical plot data and figures go under `results/figures/`.

- **Fig. 3** reads `four_topology_mean.json` files recursively under `results/detection/`. Use one directory per task and attack setting. To add other methods, provide `results/aggregate/source_detection.csv` with columns `method,task,attack_type,topology,source_accuracy,source_f1`. Use final-round node metrics on the same pre-defense trajectories. Exact-set accuracy is a different statistic. Each condition should appear in only one input source.
- **Fig. 4** reads `results/aggregate/round_dynamics.csv`. It averages within each task across four topologies, then over five tasks for each attack setting and round.
- **Fig. 5** reads `results/aggregate/ablation_results.csv` and averages ASR@3 and MDSR@3 over the three tasks for each variant.

The full Fig. 3 comparison uses AgentXposed-Kick, G-Safeguard, GUARDIAN, INFA-Guard and RIPM-Guard. Fig. 4 also includes Inherent Defense and AgentSafe. A subset of methods can be drawn for inspection. Every included method must have all required conditions. Missing cells are never filled with paper values.

[Label conversion](data/convert_infa_labels.py) and [TA conversion](data/prepare_infa_ta_dataset.py) are available for INFA inputs.
