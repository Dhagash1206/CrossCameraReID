import numpy as np

from PersonReid.OsnetEmbedder import l2_normalize


class IdentityGallery:
    """Fixed-capacity store of one person's appearance views that stays diverse and clean.

    A full gallery evicts its least useful view, where usefulness is quality times novelty
    (1 - similarity to the nearest other stored view). Near-duplicate frames therefore give way
    to new viewpoints and cameras, where a FIFO would forget everything older than a few seconds.
    Views very unlike the identity's prototype are rejected as likely tracker ID switches.
    """

    def __init__(self, capacity: int, outlier_similarity: float = -1.0):
        self.capacity = capacity
        self.outlier_similarity = outlier_similarity
        self.size = 0
        self.embeddings: np.ndarray | None = None
        self.qualities = np.zeros(capacity, dtype=np.float32)
        self.camera_ids = np.full(capacity, -1, dtype=np.int64)
        # Pairwise cosine similarity between stored views; the diagonal and empty slots stay -inf
        self.similarities = np.full((capacity, capacity), -np.inf, dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    @property
    def views(self) -> np.ndarray:
        if self.embeddings is None:
            return np.empty((0, 0), dtype=np.float32)
        return self.embeddings[: self.size]

    def prototype(self) -> np.ndarray:
        """Quality-weighted mean view."""
        return l2_normalize(self.qualities[: self.size] @ self.views)

    def similarity_to(self, query: np.ndarray, top_k: int) -> float:
        similarities = self.views @ query
        k = min(top_k, len(similarities))
        return float(np.mean(np.partition(similarities, -k)[-k:]))

    def best_views(self, count: int) -> np.ndarray:
        order = np.argsort(-self.qualities[: self.size])[:count]
        return self.views[order]

    def add(self, embedding: np.ndarray, quality: float = 1.0, camera_id: int = -1, reject_outliers: bool = True) -> bool:
        """Store one view; returns False when it was rejected or is less useful than every stored view."""
        if self.embeddings is None:
            self.embeddings = np.zeros((self.capacity, len(embedding)), dtype=np.float32)
        if reject_outliers and self.size and float(self.prototype() @ embedding) < self.outlier_similarity:
            return False
        if self.size < self.capacity:
            slot = self.size
            self.size += 1
        else:
            stored_utility = self.qualities * (1.0 - self.similarities.max(axis=1))
            new_utility = quality * (1.0 - float((self.embeddings @ embedding).max()))
            slot = int(np.argmin(stored_utility))
            if new_utility <= stored_utility[slot]:
                return False

        self.embeddings[slot] = embedding
        self.qualities[slot] = quality
        self.camera_ids[slot] = camera_id
        row = self.embeddings[: self.size] @ embedding
        row[slot] = -np.inf
        self.similarities[slot, : self.size] = row
        self.similarities[: self.size, slot] = row
        return True

    def merge(self, other: "IdentityGallery") -> None:
        for index in range(other.size):
            self.add(other.embeddings[index], float(other.qualities[index]), int(other.camera_ids[index]),
                     reject_outliers=False)
