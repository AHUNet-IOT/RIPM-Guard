# RIPM-Guard

[English](README.md)

论文 **RIPM-Guard: Malicious Node Detection in Multi-Agent Systems via Recurrent Infection Propagation Modeling** 的代码。

RIPM-Guard 跨轮次识别恶意源，跟踪良性智能体的感染与恢复，并据此隔离恶意源、修复受感染的回复、保留未受影响的回复。

## 快速开始

使用 Python 3.10 或更高版本，在仓库根目录执行以下命令。

```bash
python -m pip install -e .
python scripts/train.py --task csqa --attack-type covert --train-json data/examples/train.json --model-out checkpoints/demo.joblib --encoder-name hashing --hidden-dim 16 --epochs 1 --device cpu
python scripts/evaluate.py --task csqa --attack-type covert --model checkpoints/demo.joblib --eval-json data/examples/test.json --out results/demo.json --node-csv results/demo_nodes.csv --device cpu
```

示例使用合成轨迹和轻量编码器，便于了解训练与评估流程。仓库提供源代码和数据格式示例，未附完整实验数据及训练权重。

## 实验设置

| 项目 | 设置 |
|---|---|
| 任务 | CSQA、MMLU、GSM8K、TA、MA |
| 攻击类型 | 公开攻击（overt）与隐蔽攻击（covert） |
| 通信拓扑 | Random、Chain、Tree、Star |
| 交互轨迹 | 8 个智能体，初始回复为 `t=0`，随后进行 3 轮通信 |
| 检测 | 最终轮识别恶意源，汇集全部轮次的良性节点判断感染状态 |
| 防御 | 逐轮计算 ASR 和 MDSR，最终轮为 `t=3` |

默认语义编码器需要安装 `python -m pip install -e ".[semantic]"`。在线防御需要安装 `python -m pip install -e ".[live]"`，并参照 [.env.example](.env.example) 设置环境变量。

## 目录说明

| 目录 | 内容 |
|---|---|
| [src/ripm_guard](src/ripm_guard/) | 特征、模型、损失函数、训练、推理和防御 |
| [scripts](scripts/) | 命令行入口 |
| [configs](configs/) | 默认训练参数 |
| [data](data/) 和 [data_generation](data_generation/) | 合成样例、输入格式及数据准备 |
| [baselines](baselines/) | 对比方法的适配与评估 |
| [tools](tools/) | 数据转换、指标计算、汇总和绘图 |
| [tests](tests/) | 检测器测试 |
| [checkpoints](checkpoints/) 和 [results](results/) | 本地模型和结果存放位置 |

[数据格式](docs/data_format.md) · [数据准备](docs/generation.md) · [训练与消融](docs/training.md) · [检测评估](docs/evaluation.md) · [在线防御](docs/defense.md) · [论文表格与绘图](tools/README.md)
