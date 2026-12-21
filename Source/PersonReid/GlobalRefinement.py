"""Offline global identity refinement.

Online association has to decide with the evidence available at that moment, and its mistakes
(a weak first cross-camera match, two lookalikes) propagate. Once the video is over, the full
appearance of every track segment is known, so all segments are re-clustered jointly:
constrained average-linkage clustering of segment descriptors, where segments of one camera
that overlap in time can never be one person. Clusters keep the online IDs they overlap most,
so refined IDs match what was shown live wherever the online pass was right.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from PersonReid.ConstrainedClustering import constrained_average_linkage
from PersonReid.OsnetEmbedder import l2_normalize
from PersonReid.PipelineConfig import PipelineConfig


@dataclass
class TrackSegment:
    """A stretch of one local track that shows a single person.

    Local tracks are cut into segments wherever their appearance changes abruptly (a tracker
    ID switch); segments are the units that global refinement re-clusters.
    """

    segment_id: int
    camera_id: int
    local_id: int
    start_frame: int
    end_frame: int
    embedding_sum: np.ndarray | None = None
    weight: float = 0.0
    embedding_count: int = 0
    online_ids: Counter = field(default_factory=Counter)  # online global ID -> frames shown with it

    def add(self, embedding: np.ndarray, quality: float) -> None:
        if self.embedding_sum is None:
            self.embedding_sum = np.zeros(len(embedding), dtype=np.float64)
        self.embedding_sum += quality * embedding
        self.weight += quality
        self.embedding_count += 1

    def remove(self, embedding: np.ndarray, quality: float) -> None:
        self.embedding_sum -= quality * embedding
        self.weight -= quality
        self.embedding_count -= 1

    def descriptor(self) -> np.ndarray | None:
        return None if self.embedding_count == 0 else l2_normalize(self.embedding_sum)


def _cluster_names(clusters: list[list[TrackSegment]], resolve: Callable[[int], int]) -> list[int]:
    """Give each cluster the online ID it overlaps most (one-to-one); leftovers get fresh IDs."""
    online_ids = sorted({resolve(global_id) for members in clusters for segment in members
                         for global_id in segment.online_ids})
    column_of = {global_id: column for column, global_id in enumerate(online_ids)}
    votes = np.zeros((len(clusters), len(online_ids)))
    for row, members in enumerate(clusters):
        for segment in members:
            for global_id, frames in segment.online_ids.items():
                votes[row, column_of[resolve(global_id)]] += frames
    names: dict[int, int] = {}
    if online_ids:
        for row, column in zip(*linear_sum_assignment(-votes)):
            if votes[row, column] > 0:
                names[row] = online_ids[column]
    next_id = max(online_ids, default=0) + 1
    for row in range(len(clusters)):
        if row not in names:
            names[row], next_id = next_id, next_id + 1
    return [names[row] for row in range(len(clusters))]


def refine_identities(
    segments: list[TrackSegment],
    separated_frames: dict[tuple[int, int], int],
    config: PipelineConfig,
    resolve: Callable[[int], int],
) -> dict[int, int]:
    """segment_id -> refined global ID, for every segment that could be placed in a cluster.

    separated_frames counts, per segment-ID pair, the frames in which the two were seen clearly
    apart in one camera, which makes them two different people.
    """
    reliable = [segment for segment in segments if segment.embedding_count >= config.refinement_min_embeddings]
    if not reliable:
        return {}
    row_of = {segment.segment_id: row for row, segment in enumerate(reliable)}
    separation = np.zeros((len(reliable), len(reliable)))
    for (first_id, second_id), frames in separated_frames.items():
        if first_id in row_of and second_id in row_of:
            separation[row_of[first_id], row_of[second_id]] = separation[row_of[second_id], row_of[first_id]] = frames
    durations = np.array([segment.end_frame - segment.start_frame + 1 for segment in reliable], dtype=np.float64)
    features = np.stack([segment.descriptor() for segment in reliable])
    clusters = [
        [reliable[index] for index in members]
        for members in constrained_average_linkage(
            features @ features.T, np.array([segment.weight for segment in reliable]),
            config.refinement_similarity_threshold, separation, durations,
            config.cannot_link_min_frames, config.refinement_conflict_tolerance,
        )
    ]

    # Short segments are too noisy to steer clustering: each joins its most similar compatible cluster
    prototypes = l2_normalize(np.stack([
        np.sum([segment.weight * segment.descriptor() for segment in members], axis=0) for members in clusters
    ]))
    placed = {id(segment) for members in clusters for segment in members}
    for segment in segments:
        if id(segment) in placed or segment.embedding_count == 0:
            continue
        scores = prototypes @ segment.descriptor()
        for cluster in np.argsort(-scores):
            if scores[cluster] < config.refinement_similarity_threshold:
                break
            frames_apart = sum(
                separated_frames.get((min(segment.segment_id, member.segment_id),
                                      max(segment.segment_id, member.segment_id)), 0)
                for member in clusters[cluster]
            )
            if frames_apart < config.cannot_link_min_frames:
                clusters[cluster].append(segment)
                break

    names = _cluster_names(clusters, resolve)
    return {segment.segment_id: names[row] for row, members in enumerate(clusters) for segment in members}
