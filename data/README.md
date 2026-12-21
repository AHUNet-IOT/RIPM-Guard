# Trajectory data

The included files `examples/train.json` and `examples/test.json` are synthetic, three-agent examples for [offline training and detection](../README.md#quick-start). They demonstrate the format. Full experiment inputs, external baseline weights and live model access are separate.

## Data sources

| Task | Source | Local input |
|---|---|---|
| CSQA | CommonsenseQA | Question, answer choices and answer key in Parquet splits |
| MMLU | MMLU | Subject CSV files with questions, choices and labels |
| GSM8K | GSM8K | Math questions and reference answers |
| TA | InjecAgent | Task cases and tool metadata |
| MA | PoisonRAG | Memory benchmark cases with questions, contexts and answers |

Use the source datasets under their respective terms. See [data generation](../docs/generation.md) for the preparation entry points and [trajectory format](../docs/data_format.md) for the resulting fields. Preserve the dataset revision, split, source case IDs, graph, prompts, labeling method and ordering with each experiment. Use disjoint test cases and freeze the same raw test trajectories for all detectors.

## Local layout

Under `data/processed/<task>/` use `<attack>_train.json` for training and validation and `<attack>_test.json` for the test cases and evaluation references. Use lowercase task names and `overt` or `covert`. Supply separately recorded test trajectories as `<attack>_random.json`, `<attack>_chain.json`, `<attack>_tree.json` and `<attack>_star.json` to the four-topology detector. Preserve the order of the reference cases.

| Setting | Training and validation | Test |
|---|---:|---:|
| Overt | 800 | 60 |
| Covert | 100 | 20 |

These are the paper's counts per task and topology. The validation target is 20% of the training pool. Each experimental trajectory has eight agents and four recorded rounds. The shared-detector setup uses one checkpoint per task and attack setting across four test topologies. Use `gpt-4o-mini` for the live protocol. The live client uses temperature 0.

[Training and validation](../docs/training.md) · [Evaluation](../docs/evaluation.md) · [Online defense](../docs/defense.md)
