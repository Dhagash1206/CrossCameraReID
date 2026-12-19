import numpy as np


def constrained_average_linkage(
    similarity: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    separated_frames: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    min_separated_frames: int = 1,
    conflict_tolerance: float = 0.0,
) -> list[list[int]]:
    """Agglomerative clustering that refuses to join items seen apart (cannot-link).

    Repeatedly merges the most similar pair of clusters while that similarity is at least
    threshold. A merged cluster's similarity to the others is the weight-averaged similarity of
    its parts (average linkage).

    separated_frames[i, j] counts frames in which items i and j were seen clearly apart, so must
    be different people. Two clusters conflict when the summed count exceeds
    max(min_separated_frames - 1, conflict_tolerance * the smaller cluster's size): a tolerance
    absorbs evidence from a few impure items instead of letting one of them block a merge forever.
    Returns clusters as lists of item indices.
    """
    count = len(similarity)
    linkage = similarity.astype(np.float64)
    separation = np.zeros((count, count)) if separated_frames is None else separated_frames.astype(np.float64)
    cluster_sizes = np.ones(count) if sizes is None else sizes.astype(np.float64).copy()
    cluster_weights = weights.astype(np.float64).copy()
    active = np.ones(count, dtype=bool)
    clusters = {index: [index] for index in range(count)}
    while len(clusters) > 1:
        smaller_size = np.minimum(cluster_sizes[:, None], cluster_sizes[None, :])
        conflict = separation > np.maximum(min_separated_frames - 1, conflict_tolerance * smaller_size)
        allowed = active[:, None] & active[None, :] & ~conflict
        np.fill_diagonal(allowed, False)
        candidates = np.where(allowed, linkage, -np.inf)
        first, second = np.unravel_index(np.argmax(candidates), candidates.shape)
        if candidates[first, second] < threshold:
            break
        first_weight, second_weight = cluster_weights[first], cluster_weights[second]
        linkage[first] = (first_weight * linkage[first] + second_weight * linkage[second]) / (first_weight + second_weight)
        linkage[:, first] = linkage[first]
        separation[first] += separation[second]
        separation[:, first] = separation[first]
        cluster_weights[first] += second_weight
        cluster_sizes[first] += cluster_sizes[second]
        active[second] = False
        clusters[first].extend(clusters.pop(second))
    return list(clusters.values())
