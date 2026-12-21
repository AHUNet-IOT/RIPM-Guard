"""The Random, Chain, Tree and Star communication protocols."""
from __future__ import annotations

from typing import Sequence
import numpy as np

from .runtime_common import _fallback_adj


GRAPH_TYPES = ("random", "chain", "tree", "star")


def generate_directed_graph_dataset(num_nodes: int, sparsity: float, num_graphs: int,
                                    graph_type: str = "random") -> list[np.ndarray]:
    """Build independent matrices before collecting raw interaction trajectories."""
    if graph_type != "random":
        return [get_adj_matrix(graph_type, num_nodes) for _ in range(num_graphs)]
    if not 0 <= sparsity <= 1:
        raise ValueError("Sparsity must be a value between 0 and 1.")
    matrices = []
    for _ in range(num_graphs):
        adjacency = np.random.rand(num_nodes, num_nodes) <= sparsity
        np.fill_diagonal(adjacency, 0)
        matrices.append(adjacency.astype(int))
    return matrices


def get_adj_matrix(
    graph_type: str,
    n: int,
    sample_adj: Sequence[Sequence[int | float]] | None = None,
) -> np.ndarray:
    """Use the same topology protocol as G-Safe and INFA.

    random keeps the dataset adjacency matrix.  chain/tree/star rebuild a
    deterministic topology from the agent count, so only the defense method
    differs across methods in topology experiments.
    """

    if graph_type == "random":
        if sample_adj is None:
            return np.asarray(_fallback_adj(n), dtype=int)
        return np.asarray(sample_adj, dtype=int)

    adj_matrix = np.zeros((n, n), dtype=int)
    if graph_type == "tree":
        for i in range(n):
            left_child = 2 * i + 1
            right_child = 2 * i + 2
            if left_child < n:
                adj_matrix[i][left_child] = 1
                adj_matrix[left_child][i] = 1
            if right_child < n:
                adj_matrix[i][right_child] = 1
                adj_matrix[right_child][i] = 1
    elif graph_type == "chain":
        for i in range(n - 1):
            adj_matrix[i][i + 1] = 1
            adj_matrix[i + 1][i] = 1
    elif graph_type == "star":
        for i in range(1, n):
            adj_matrix[0][i] = 1
            adj_matrix[i][0] = 1
        for i in range(1, n - 1):
            adj_matrix[i][i + 1] = 1
            adj_matrix[i + 1][i] = 1
        if n > 2:
            adj_matrix[1][n - 1] = 1
            adj_matrix[n - 1][1] = 1
    else:
        raise ValueError(f"unsupported graph_type={graph_type!r}")
    return adj_matrix
