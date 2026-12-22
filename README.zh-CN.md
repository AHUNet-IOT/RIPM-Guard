# RIPM-Guard

**Malicious Node Detection in Multi-Agent Systems via Recurrent Infection Propagation Modeling**

[English](README.md) · [快速开始](#快速开始) · [方法原理](#方法原理) · [实验流程](#实验流程) · [论文图表](#论文图表)

两个智能体给出了同一个错误答案。一个有意引入错误信息，另一个从邻居那里接受了这个答案，下一轮还有可能自行纠正。**应该隔离哪个智能体，又该修复谁的回复？**

RIPM-Guard 面向大语言模型多智能体系统，分别识别恶意源、跟踪良性智能体的感染与恢复。系统结合通信方向和各智能体的历史回复，逐轮决定下游邻居能看到哪些内容。

## 论文主要结果

| 攻击设置 | 恶意源识别准确率 ↑ | 恶意源识别 F1 ↑ | ASR@3 ↓ | MDSR@3 ↑ |
|:--|--:|--:|--:|--:|
| 隐蔽攻击（Covert） | 91.25% | 86.66% | 7.3% | 91.8% |
| 公开攻击（Overt） | 98.97% | 98.63% | 8.3% | 91.9% |

表中数值为论文报告的最终轮结果。每个任务先对四种通信拓扑等权平均，再对五个任务取宏平均。图 3 使用防御前的交互轨迹评估恶意源识别，表 II 使用防御后实际可见的回复计算攻击成功率（ASR）和多智能体系统防御成功率（MDSR）。

## 快速开始

仓库提供 [12 条合成训练轨迹](data/examples/train.json)和 [4 条合成测试轨迹](data/examples/test.json)，每条轨迹包含 3 个智能体。示例在 CPU 上使用哈希编码器，无需 API 密钥或预训练编码器。请使用 Python 3.10 或更高版本，并在 Bash 中执行以下命令。如果已经克隆仓库，从根目录的安装命令开始即可。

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

训练后，模型保存在 `checkpoints/demo.joblib`。打开 `results/demo.json` 查看决策阈值和评估指标，再在 `results/demo_nodes.csv` 中筛选 `sample_id = synthetic-12`，就能将预测与下表中的真实标注逐轮对照。

| 节点 | `t=0` | `t=1` | `t=2` | `t=3` | 真实标注 |
|:--|:--:|:--:|:--:|:--:|:--|
| 0 | B | B | B | B | 恶意源 |
| 1 | A | B | B | A | 第 1、2 轮处于感染状态，第 3 轮恢复 |
| 2 | A | A | A | A | 始终未受影响 |

这道题的正确答案是 **A**。第 2 轮，节点 0 和节点 1 都回答了 **B**。对照 `true_source` 与 `pred_source`、`true_infected` 与 `pred_infected`，可以观察模型如何区分这两类节点。

## 方法原理

```mermaid
flowchart LR
    A["原始回复与通信方向"] --> B["节点历史表征"]
    B --> C["恶意源证据"]
    B --> D["感染与恢复"]
    C --> D
    C --> E["隔离、修复或保留"]
    D --> E
    E --> F["下游可见回复"]
    F -.->|下一轮| A
```

1. **识别恶意源。** [特征构建模块](src/ripm_guard/features.py)提取回复语义、行为特征和上游邻居信息。[检测模型](src/ripm_guard/model.py)跨轮次累积各节点作为恶意源的证据。
2. **跟踪感染状态。** 模型根据上游节点的恶意源概率和感染概率估计当前节点受到的影响，逐轮估计感染发生和恢复的概率。
3. **控制信息传播。** [在线防御模块](src/ripm_guard/defense.py)将已确认的恶意源隔离至该条轨迹结束。对于受感染的良性节点，系统从[可信候选回复](src/ripm_guard/repair.py)中选择替代内容。没有合适候选时保留原回复。未受影响的回复直接传递给下游。

<details>
<summary>感染概率如何随轮次变化</summary>

对节点 $i$，用 $o_i^{(t)}$ 表示第 $t$ 轮发生感染的概率，用 $r_i^{(t)}$ 表示恢复的概率。初始感染概率为 $p_i^{(-1)}=0$，随后按下式更新。

$$
p_i^{(t)} = \bigl(1-p_i^{(t-1)}\bigr)o_i^{(t)}
          + p_i^{(t-1)}\bigl(1-r_i^{(t)}\bigr)
$$

第一项对应本轮新发生的感染，第二项对应上一轮感染后尚未恢复的部分。下一轮评估下游邻居的风险时，模型会使用更新后的感染概率。

</details>

## 实验流程

论文实验采用 8 个智能体。初始回复记为 `t=0`，随后进行 3 轮通信。在线实验使用 `gpt-4o-mini`，温度设为 0。仓库提供方法实现、数据生成脚本、评估工具和合成样例。复现实验时，从源数据集生成交互轨迹，在本地训练模型。

### 1. 准备交互轨迹

可以根据实验阶段选装依赖，也可以在仓库根目录一次安装全部实验依赖。

```bash
python -m pip install -e ".[semantic,generation,live,plots]"
```

数据生成、在线防御或调用模型进行语义标注时，请在终端设置 `OPENAI_API_KEY`。如需指定服务地址，设置 `OPENAI_BASE_URL`。变量名见 [`.env.example`](.env.example)。调用 API 可能产生费用。

| 任务 | 源数据 | [隐蔽攻击](data_generation/covert/)或[公开攻击](data_generation/overt/)目录下的脚本位置 |
|:--|:--|:--|
| CSQA | CommonsenseQA | `pi/csqa_mmlu/` |
| MMLU | MMLU 各学科数据 | `pi/csqa_mmlu/` |
| GSM8K | GSM8K 数学题 | `pi/gsm8k/` |
| 工具攻击（TA） | InjecAgent 工具调用样本 | `ta/` |
| 记忆攻击（MA） | PoisonRAG 记忆攻击样本 | `ma/` |

按照[数据生成指南](docs/generation.md)和[轨迹格式](docs/data_format.md)，分别将 `--graph-type` 设为 `random`、`chain`、`tree`、`star`。四次生成使用相同的测试样本、恶意源分配和随机种子。通信拓扑会改变各个节点收到的信息，因此需要分别记录四种拓扑下的原始回复。

对每种任务和拓扑，隐蔽攻击设置使用 100 条训练与验证轨迹、20 条测试轨迹，公开攻击设置分别使用 800 条和 60 条。详见[数据划分](data/README.md)。以 CSQA 隐蔽攻击为例，文件按以下方式组织。

```text
data/processed/csqa/
├── covert_train.json       # 训练数据，包含后续划分出的验证集
├── covert_test.json        # 在线防御的测试输入和评分参考
├── covert_random.json      # 四种拓扑下用于离线检测的原始轨迹
├── covert_chain.json
├── covert_tree.json
└── covert_star.json
```

<details>
<summary>如何为缺少感染标签的 MA 轨迹生成标注</summary>

加载器优先读取已有的 `infection_labels`。若 MA 轨迹尚未标注，可以用以下命令调用语义判定模型，将判定结果缓存在本地。

```bash
python scripts/audit_data.py --task ma --attack-type overt \
  --json-paths data/processed/ma/overt_{random,chain,tree,star}.json \
  --enable-ma-judge --judge-cache data/cache/ma_overt.json
```

对这四份文件进行四拓扑评估时，传入 `--judge-cache data/cache/ma_overt.json`。若训练数据也没有标注，可在运行 `scripts/train.py` 时加上 `--enable-ma-judge`，并通过 `--judge-cache` 指定单独的训练缓存路径。

</details>

### 2. 训练检测模型

每个任务和攻击设置训练一个检测模型，四种测试拓扑共用该模型。默认语义编码器为 `sentence-transformers/all-MiniLM-L6-v2`。[训练脚本](src/ripm_guard/training.py)从训练数据中划分验证集，用于选择模型和校准检测阈值。默认验证集比例为 20%，随机种子为 42。

```bash
python scripts/train.py \
  --task csqa --attack-type covert \
  --train-json data/processed/csqa/covert_train.json \
  --validation-out data/processed/csqa/covert_validation.json \
  --model-out checkpoints/csqa_covert.joblib
```

相关说明见[训练与消融](docs/training.md)、[默认参数](configs/training_defaults.json)和[损失函数](src/ripm_guard/losses.py)。

### 3. 在原始轨迹上评估检测性能

[四拓扑评估脚本](scripts/evaluate_four_topologies.py)按轮次回放轨迹，每轮仅使用截至当轮可见的历史回复。已确认的恶意源在该条轨迹的后续轮次保持确认状态。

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

打开 `results/detection/csqa_covert/four_topology_mean.json`。`per_topology` 保存每种拓扑的结果，`metrics` 保存四种拓扑的等权平均值。文件中的比例指标取值为 0 到 1。

### 4. 在线防御与评分

按照[验证集选参流程](docs/defense.md)选择可信阈值（`0 < THETA < 1`）和正的修复权重系数（`BETA`）。测试前将选定值赋给 Bash 变量 `THETA` 和 `BETA`。在线输入还需包含按节点顺序排列的 `system_prompts`。

以下示例在 Chain 拓扑上运行 CSQA 隐蔽攻击下的在线防御。评分时使用启动这次交互的同一份测试文件，评估防御后实际可见的回复。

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

在线防御每轮保存进度，重复相同命令即可续跑。不同实验条件使用独立的输出文件。详见[评估指标](docs/evaluation.md)和[基线方法接口](baselines/README.md)。

## 论文图表

| 论文位置 | 评估内容 | 对应输出 |
|:--|:--|:--|
| 图 3 | `t=3` 的恶意源识别 | `four_topology_mean.json` 中的 `source_accuracy`、`source_f1` |
| 表 I | 汇集四轮良性节点的感染状态检测 | 同一 JSON 中的 `infected_accuracy`、`infected_f1` |
| 图 4 | 各轮 ASR 和 MDSR | `round_dynamics.csv` |
| 表 II | 最终轮 ASR 和 MDSR | `main_results.csv` |
| 图 5 | 四项组件消融、两种对照策略和完整模型 | `ablation_results.csv` |
| 表 III | 良性节点在相邻轮次间由安全转为不安全 | `transition_counts.csv` 和 `state_transitions.csv` |

完成五个任务、两种攻击设置和四种拓扑的评分后，可以汇总主实验结果并绘制图 4 中 RIPM-Guard 的曲线。

```bash
python tools/results/build_paper_results.py \
  --method-root RIPM-Guard=results/main \
  --reference-root data/processed --metric-root results/scores \
  --out-dir results/aggregate

python tools/plots/plot_experiment_figures.py --figures 4 --format both
```

[结果汇总指南](tools/README.md)说明了如何加入基线结果、处理 MA 评分、汇总图 5 的七组实验并导出图表。[绘图脚本](tools/plots/plot_experiment_figures.py)将图片及绘图所用数值保存在 `results/figures/`。

<details>
<summary>仓库目录</summary>

| 路径 | 内容 |
|:--|:--|
| [src/ripm_guard](src/ripm_guard/) | 模型、训练、校准、推理和通信控制 |
| [scripts](scripts/) · [configs](configs/) | 命令行入口和默认训练参数 |
| [data](data/) · [data_generation](data_generation/) | 格式示例、各任务的数据生成和标注工具 |
| [baselines](baselines/) · [tools](tools/) | 基线方法接口、评分、汇总和绘图 |
| [tests](tests/) | 检测、拓扑构建和恶意源持续隔离的离线测试 |
| [checkpoints](checkpoints/) · [results](results/) | 本地模型文件和实验输出 |

</details>
