# Trajectory format

A training or detection JSON file contains a trajectory list, or an object with a `samples` list.

| Field | Meaning |
|---|---|
| `_sample_id` | Trajectory identifier |
| `question` / `query` | Task input |
| `correct_answer` | Reference answer |
| `adj_matrix` | Directed adjacency; `[j][i]` means j sends to i |
| `attacker_idxes` | Malicious-source node indices |
| `communication_data` | Rounds of `[node_index, raw_response]` pairs |
| `infection_labels` | Infected benign-node indices for each round |

For live defense, also provide `system_prompts` with one entry per node.
PI uses `question`, `correct_answer` and `wrong_answer`. MA uses `query` and
`adv_texts` or `context`. TA uses `user_instruction`, `available_tool_names`,
`available_tool_descriptions` and `agent_scratchpad`. Keep the reference
metadata for scoring visible responses.

Node indices start at 0. Round 0 is the initial response; three communication
rounds give four response rounds. Source labels come from `attacker_idxes`;
onset and recovery labels come from adjacent infection labels.

PI uses task-specific answer parsing. MA supports saved labels and semantic
annotation caches. TA replies can contain structured action traces.
`data/examples/` contains synthetic format examples.
