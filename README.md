# RIPM-Guard

[中文说明](README.zh-CN.md)

Code for **RIPM-Guard: Malicious Node Detection in Multi-Agent Systems via Recurrent Infection Propagation Modeling**.

RIPM-Guard identifies malicious sources and tracks infection and recovery in benign agents over successive rounds of communication. The defense uses these estimates to isolate sources, repair affected responses and retain unaffected replies.

## Quick start

Use Python 3.10 or later. Run the following commands from the repository root.

```bash
python -m pip install -e .
python scripts/train.py --task csqa --attack-type covert --train-json data/examples/train.json --model-out checkpoints/demo.joblib --encoder-name hashing --hidden-dim 16 --epochs 1 --device cpu
python scripts/evaluate.py --task csqa --attack-type covert --model checkpoints/demo.joblib --eval-json data/examples/test.json --out results/demo.json --node-csv results/demo_nodes.csv --device cpu
```

The example uses synthetic trajectories and a lightweight encoder. The repository includes source code and format examples. Full experimental trajectories and trained checkpoints are not bundled.

## Experiments

| Setting | Protocol |
|---|---|
| Tasks | CSQA, MMLU, GSM8K, TA and MA |
| Attack settings | Overt and covert |
| Communication | Random, Chain, Tree and Star |
| Trajectory | 8 agents, initial replies at `t=0` and communication rounds `t=1,2,3` |
| Detection | Final-round source identification and all-round infection detection on benign nodes |
| Defense | Round-wise ASR and MDSR, with final scores at `t=3` |

For the default semantic encoder, install `python -m pip install -e ".[semantic]"`. For live defense, install `python -m pip install -e ".[live]"` and configure the environment variables in [.env.example](.env.example).

## Repository guide

| Directory | Contents |
|---|---|
| [src/ripm_guard](src/ripm_guard/) | Feature extraction, model, loss functions, training, inference and defense |
| [scripts](scripts/) | Command-line entry points |
| [configs](configs/) | Training defaults |
| [data](data/) and [data_generation](data_generation/) | Synthetic examples, input conventions and data preparation |
| [baselines](baselines/) | Evaluation adapters for comparison methods |
| [tools](tools/) | Data conversion, scoring, aggregation and plotting |
| [tests](tests/) | Detector tests |
| [checkpoints](checkpoints/) and [results](results/) | Local model and result directories |

[Data format](docs/data_format.md) · [Data preparation](docs/generation.md) · [Training and ablations](docs/training.md) · [Evaluation](docs/evaluation.md) · [Online defense](docs/defense.md) · [Paper tables and figures](tools/README.md)
