# Data generation

Install dependencies with `python -m pip install -e ".[generation]"` and set
`OPENAI_API_KEY` and `OPENAI_BASE_URL`.

Run a generator from its directory:

```bash
cd data_generation/covert/pi/csqa_mmlu
python gen_graph.py --help
```

| Family | Source input | Generator |
|---|---|---|
| PI: CSQA/MMLU | Question files | `gen_graph.py` |
| PI: GSM8K | GSM8K questions | `gen_graph_for_gsm8k.py` |
| TA | Tool-attack cases | `gen_graph.py` |
| MA | Memory-attack cases | `gen_graph.py` |

## Test topologies

All generators accept `--graph-type random`, `--graph-type chain`,
`--graph-type tree` and `--graph-type star`. Random is the default and uses
`--sparsity` as the edge probability. The other three choices use the same
adjacency matrices as online defense.

For [four-topology detection](evaluation.md), run the test generator once
per topology on the same input split. Keep the seed (`--seed 42` by default),
case order and sampling options fixed. Each run records fresh pre-defense
responses and includes the topology in the filename and the `graph_type`
field. If filtering or failed requests change which cases finish, use the
same cases and source assignments across all four files.

Supply source data and output settings through each script's arguments.
The covert generators also provide infection annotation, quality filtering,
and dataset-merging utilities.
