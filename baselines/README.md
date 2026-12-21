# Baseline adapters

The comparison includes Inherent Defense, AgentSafe, AgentXposed-Kick, G-Safeguard, GUARDIAN and INFA-Guard. The repository provides adapters and shared evaluation utilities. Baseline implementations and checkpoints are supplied separately.

| Method | Entry point |
|---|---|
| Inherent Defense | Pass the original interaction results to `--no-defense` in the [shared scorer](../tools/results/compare_defense_metrics.py). |
| AgentSafe | [Result scoring](agentsafe/evaluate_agentsafe_result.py) |
| AgentXposed-Kick | [Single-result scoring](agentxposed/evaluate_agentxposed_result.py) supports all four topologies. Batch wrappers cover Random and Chain. |
| G-Safeguard | Pass results to `--gsafe` in the shared scorer. |
| GUARDIAN | [Result scoring](guardian/evaluate_guardian_result.py) |
| INFA-Guard | Use the [conversion tools](../tools/data/) and pass results to `--infa` in the shared scorer. |

Use the same task, attack setting, topology and test trajectories when comparing methods. For the shared metric definitions, see [evaluation](../docs/evaluation.md).
