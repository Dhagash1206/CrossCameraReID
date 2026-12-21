"""k-reciprocal re-ranking (Zhong et al., "Re-ranking Person Re-identification with k-reciprocal Encoding", CVPR 2017).

Two samples are judged close when they share k-reciprocal nearest neighbours, not merely when
their embeddings are near. This suppresses lookalike false matches in a crowded embedding space.
"""

import numpy as np


def _reciprocal_neighbors(initial_rank: np.ndarray, index: int, k: int) -> np.ndarray:
    """Samples in index's top-k whose own top-k contains index."""
    forward = initial_rank[index, : k + 1]
    backward = initial_rank[forward, : k + 1]
    return forward[np.any(backward == index, axis=1)]


def k_reciprocal_distances(
    features: np.ndarray, k1: int = 20, k2: int = 6, lambda_value: float = 0.3
) -> np.ndarray:
    """Re-ranked (n, n) distances in [0, 1] among L2-normalised features; lower = more alike.

    Not exactly symmetric: each row is normalised by its own largest original distance.
    """
    count = len(features)
    if count < 2:
        return np.zeros((count, count), dtype=np.float32)
    k1 = min(k1, count - 1)
    k2 = max(1, min(k2, count))
    features = features.astype(np.float32)

    squared_distances = np.clip(2.0 - 2.0 * features @ features.T, 0.0, None)  # unit vectors
    original = squared_distances / np.clip(squared_distances.max(axis=1, keepdims=True), 1e-12, None)
    initial_rank = np.argsort(original, axis=1, kind="stable")

    half_k1 = int(np.around(k1 / 2))
    half_neighbors: dict[int, np.ndarray] = {}
    weights = np.zeros((count, count), dtype=np.float32)
    for index in range(count):
        reciprocal = _reciprocal_neighbors(initial_rank, index, k1)
        expansion = [reciprocal]
        # Add a neighbour's own reciprocal set when it mostly agrees, recovering hard positives
        for candidate in reciprocal.tolist():
            if candidate not in half_neighbors:
                half_neighbors[candidate] = _reciprocal_neighbors(initial_rank, candidate, half_k1)
            candidate_set = half_neighbors[candidate]
            if len(np.intersect1d(candidate_set, reciprocal)) > 2 / 3 * len(candidate_set):
                expansion.append(candidate_set)
        expansion_indices = np.unique(np.concatenate(expansion))
        affinity = np.exp(-original[index, expansion_indices])
        weights[index, expansion_indices] = affinity / affinity.sum()

    if k2 > 1:
        # Local query expansion: smooth each encoding over its k2 nearest neighbours
        weights = weights[initial_rank[:, :k2]].mean(axis=1)

    jaccard = np.empty((count, count), dtype=np.float32)
    for index in range(count):
        nonzero = np.flatnonzero(weights[index])
        shared = np.minimum(weights[index, nonzero], weights[:, nonzero]).sum(axis=1)
        jaccard[index] = 1.0 - shared / (2.0 - shared)
    return (1.0 - lambda_value) * jaccard + lambda_value * original


def rerank_query_gallery(
    query: np.ndarray, gallery: np.ndarray, k1: int = 20, k2: int = 6, lambda_value: float = 0.3
) -> np.ndarray:
    """Re-ranked (num_query, num_gallery) distances."""
    distances = k_reciprocal_distances(np.concatenate([query, gallery]), k1, k2, lambda_value)
    return distances[: len(query), len(query):]
