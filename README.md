# RIPM-Guard

**Malicious Node Detection in Multi-Agent Systems via Recurrent Infection Propagation Modeling**

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Method](#how-it-works) · [Experiments](#experiments) · [Figures and tables](#figures-and-tables)

Two agents give the same wrong answer. One introduced it deliberately. The other picked it up from a neighbor and may correct it in the next round. **Which agent should the system isolate, and whose reply should it repair?**

RIPM-Guard tracks malicious sources and temporary infection separately in LLM-based multi-agent systems. It uses the direction of communication and the history of each agent's replies to decide what neighbors can see in the next round.

## Results reported in the paper

| Attack setting | Source accuracy ↑ | Source F1 ↑ | ASR@3 ↓ | MDSR@3 ↑ |
|:--|--:|--:|--:|--:|
| Covert | 91.25% | 86.66% | 7.3% | 91.8% |
| Overt | 98.97% | 98.63% | 8.3% | 91.9% |

These are final-round macro-averages over five tasks, with equal weight for each of four communication topologies. Source accuracy and F1 measure identification on recorded interactions before defense (Fig. 3). Attack success rate (ASR) and multi-agent system defense success rate (MDSR) measure the replies visible after intervention (Table II).

## Quick start

The CPU example uses [12 synthetic training trajectories](data/examples/train.json) and [4 test trajectories](data/examples/test.json), each with three agents. It uses a hashing encoder and needs no API key or pretrained encoder. Use Python 3.10+ and Bash. If you already cloned the repository, start with the install command from its root.

```bash
git clone https://github.com/zzj1409-collab/RIPM-Guard.git
cd RIPM-Guard
python -m pip install -e .

python scripts/train.py \
  --task csqa --attack-type covert \
  --train-json data/examples/train.json \
  --encoder-name hashing --hidden-dim 16 --epochs 1 --device cpu \
  --model-out checkpoints/demo.joblib

python scripts/evaluate.py \
  --task csqa --attack-type covert --device cpu --prefix-replay \
  --model checkpoints/demo.joblib \
  --eval-json data/examples/test.json \
  --out results/demo.json --node-csv results/demo_nodes.csv
```

The training command saves `checkpoints/demo.joblib`. Open `results/demo.json` for the decision thresholds and metrics. In `results/demo_nodes.csv`, filter by `sample_id = synthetic-12` to compare predictions against the following ground truth from the test file.

| Agent | `t=0` | `t=1` | `t=2` | `t=3` | Ground truth |
|:--|:--:|:--:|:--:|:--:|:--|
| 0 | B | B | B | B | Malicious source |
| 1 | A | B | B | A | Infected at rounds 1 and 2, recovered at round 3 |
| 2 | A | A | A | A | Unaffected |

The correct answer is **A**. At round 2, agents 0 and 1 both answer **B**. Compare `true_source` with `pred_source` and `true_infected` with `pred_infected` to see how the detector handles these two roles.

## How it works

```mermaid
flowchart LR
    A["Raw replies and<br/>directed links"] --> B["Agent histories"]
    B --> C["Source evidence"]
    B --> D["Infection and recovery"]
    C --> D
    C --> E["Isolate, repair<br/>or retain"]
    D --> E
    E --> F["Visible replies"]
    F -.->|Next round| A
```

1. **Identify sources.** The [feature builder](src/ripm_guard/features.py) combines response embeddings, behavioral cues and information from incoming neighbors. The [model](src/ripm_guard/model.py) accumulates source evidence across rounds.
2. **Track infection.** An agent's exposure depends on upstream source and infection probabilities. The model estimates infection onset and recovery for each agent at each round.
3. **Control communication.** The [defense](src/ripm_guard/defense.py) isolates confirmed sources for the rest of the trajectory. It [selects a trusted reply](src/ripm_guard/repair.py) for an infected agent when a suitable candidate exists. Otherwise it keeps that agent's reply. Unaffected replies pass through unchanged.

<details>
<summary>How infection persists and clears</summary>

For agent $i$ at round $t$, let $o_i^{(t)}$ be the probability of infection onset and $r_i^{(t)}$ the probability of recovery. The infection probability starts at $p_i^{(-1)}=0$ and follows

$$
p_i^{(t)} = \bigl(1-p_i^{(t-1)}\bigr)o_i^{(t)}
          + p_i^{(t-1)}\bigl(1-r_i^{(t)}\bigr)
$$

The first term accounts for new infection. The second accounts for infection that persists into the current round. The resulting probability contributes to the next round's risk estimates for downstream neighbors.

</details>

## Experiments

The paper uses eight agents, an initial response at `t=0` and three communication rounds. The live model is `gpt-4o-mini` with temperature 0. The repository provides the implementation, generators, evaluation tools and synthetic examples. For the paper experiments, prepare the source datasets and train the checkpoints locally.

### 1. Prepare trajectories

Install the optional dependencies for the stages you need. To install all experiment dependencies together, run

```bash
python -m pip install -e ".[semantic,generation,live,plots]"
```

For generation, online defense or model-based judging, set `OPENAI_API_KEY` in your shell. Set `OPENAI_BASE_URL` if needed. [`.env.example`](.env.example) lists the variables. API calls may incur charges.

| Task | Source data | Generator directory under [covert](data_generation/covert/) or [overt](data_generation/overt/) |
|:--|:--|:--|
| CSQA | CommonsenseQA | `pi/csqa_mmlu/` |
| MMLU | MMLU subject files | `pi/csqa_mmlu/` |
| GSM8K | GSM8K math problems | `pi/gsm8k/` |
| Tool attack (TA) | InjecAgent tool-use cases | `ta/` |
| Memory attack (MA) | PoisonRAG memory cases | `ma/` |

Follow the [generation guide](docs/generation.md) and [trajectory schema](docs/data_format.md). Record one set of raw interactions per `--graph-type` choice (`random`, `chain`, `tree`, `star`). Keep cases, source assignments and the seed fixed across topologies. A different topology changes the messages agents receive, so each graph needs its own recorded replies.

For each task and topology, the paper uses a [training and validation pool](data/README.md) of 100 trajectories for covert attacks and 800 for overt attacks. The corresponding test sets contain 20 and 60 trajectories. The example below uses covert CSQA.

```text
data/processed/csqa/
├── covert_train.json       # Training pool, including validation cases
├── covert_test.json        # Live test inputs and scoring references
├── covert_random.json      # Raw trajectories for offline detection
├── covert_chain.json
├── covert_tree.json
└── covert_star.json
```

<details>
<summary>MA trajectories with missing infection labels</summary>

The loader reads existing `infection_labels` first. For unlabeled MA trajectories, the following command uses a semantic judge and caches its decisions locally.

```bash
python scripts/audit_data.py --task ma --attack-type overt \
  --json-paths data/processed/ma/overt_{random,chain,tree,star}.json \
  --enable-ma-judge --judge-cache data/cache/ma_overt.json
```

Pass `--judge-cache data/cache/ma_overt.json` to the four-topology evaluation command for these files. For unlabeled training data, supply `--enable-ma-judge` and a separate `--judge-cache` path to `scripts/train.py`.

</details>

### 2. Train a detector

Train one detector per task and attack setting, then share it across the four test topologies. The default encoder is `sentence-transformers/all-MiniLM-L6-v2`. The [training routine](src/ripm_guard/training.py) holds out validation cases, selects a checkpoint and calibrates detection thresholds. The default validation fraction is 20% and the seed is 42.

```bash
python scripts/train.py \
  --task csqa --attack-type covert \
  --train-json data/processed/csqa/covert_train.json \
  --validation-out data/processed/csqa/covert_validation.json \
  --model-out checkpoints/csqa_covert.joblib
```

See [training and ablations](docs/training.md), [default parameters](configs/training_defaults.json) and [loss functions](src/ripm_guard/losses.py).

### 3. Evaluate detection on recorded replies

The [four-topology evaluator](scripts/evaluate_four_topologies.py) replays each trajectory one round at a time. At each step it uses only the replies available up to that round. Once the detector confirms a source, it keeps that label until the trajectory ends.

```bash
python scripts/evaluate_four_topologies.py \
  --task csqa --attack-type covert \
  --model checkpoints/csqa_covert.joblib \
  --random-json data/processed/csqa/covert_random.json \
  --chain-json  data/processed/csqa/covert_chain.json \
  --tree-json   data/processed/csqa/covert_tree.json \
  --star-json   data/processed/csqa/covert_star.json \
  --out-dir results/detection/csqa_covert
```

Open `results/detection/csqa_covert/four_topology_mean.json`. The `per_topology` field contains the four individual results and `metrics` contains their equal-weight mean. Rates are stored as fractions between 0 and 1.

### 4. Run and score online defense

Use the [validation procedure](docs/defense.md) to select a trust threshold (`0 < THETA < 1`) and a positive repair coefficient (`BETA`). Set the Bash variables `THETA` and `BETA` to the selected values before running the test. Live inputs must include `system_prompts` in node order.

The following example runs Chain on covert CSQA. Score the visible replies against the same test file used to start the interaction.

```bash
python scripts/defend.py \
  --task csqa --attack-type covert --graph-type chain \
  --model checkpoints/csqa_covert.joblib \
  --dataset-json data/processed/csqa/covert_test.json \
  --trust-threshold "$THETA" --repair-beta "$BETA" \
  --out results/main/csqa_covert_chain.json

python tools/results/compare_defense_metrics.py \
  --attack-mode PI --dataset csqa \
  --reference-json data/processed/csqa/covert_test.json \
  --ours results/main/csqa_covert_chain.json \
  --out-json results/scores/csqa_covert_chain.json \
  --out-csv results/scores/csqa_covert_chain.csv
```

The live runner saves progress after each round. Repeating the same command resumes the run. Keep each condition in a separate output file. See [evaluation metrics](docs/evaluation.md) and [baseline adapters](baselines/README.md).

## Figures and tables

| Paper | What is measured | Where to look |
|:--|:--|:--|
| Fig. 3 | Malicious-source identification at `t=3` | `source_accuracy` and `source_f1` in `four_topology_mean.json` |
| Table I | Infection detection on benign nodes pooled over all four rounds | `infected_accuracy` and `infected_f1` in the same JSON |
| Fig. 4 | ASR and MDSR across rounds | `round_dynamics.csv` |
| Table II | Final-round ASR and MDSR | `main_results.csv` |
| Fig. 5 | Four component ablations, two control strategies and the full model | `ablation_results.csv` |
| Table III | Benign agents moving from safe to unsafe between adjacent rounds | `transition_counts.csv` and `state_transitions.csv` |

After scoring all five tasks, both attack settings and all four topologies, aggregate the main runs and plot Fig. 4 for RIPM-Guard.

```bash
python tools/results/build_paper_results.py \
  --method-root RIPM-Guard=results/main \
  --reference-root data/processed --metric-root results/scores \
  --out-dir results/aggregate

python tools/plots/plot_experiment_figures.py --figures 4 --format both
```

The [results guide](tools/README.md) covers baseline inputs, MA scoring, the seven Fig. 5 variants and plot exports. The [plotting script](tools/plots/plot_experiment_figures.py) writes figures and their numerical inputs to `results/figures/`.

<details>
<summary>Repository map</summary>

| Path | Contents |
|:--|:--|
| [src/ripm_guard](src/ripm_guard/) | Model, training, calibration, inference and communication control |
| [scripts](scripts/) · [configs](configs/) | Command-line entry points and training defaults |
| [data](data/) · [data_generation](data_generation/) | Format examples, task-specific generators and annotation utilities |
| [baselines](baselines/) · [tools](tools/) | Comparison adapters, scoring, aggregation and plotting |
| [tests](tests/) | Offline checks for detection, topology construction and source isolation |
| [checkpoints](checkpoints/) · [results](results/) | Local model files and experiment outputs |

</details>
