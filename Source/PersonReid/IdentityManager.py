from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from PersonReid.CameraTopology import CameraTopology
from PersonReid.ConstrainedClustering import constrained_average_linkage
from PersonReid.GlobalRefinement import TrackSegment, refine_identities
from PersonReid.IdentityGallery import IdentityGallery
from PersonReid.MotionModel import FloorKalmanFilter
from PersonReid.OsnetEmbedder import l2_normalize
from PersonReid.PipelineConfig import PipelineConfig
from PersonReid.Reranking import k_reciprocal_distances

# Finite stand-in for "impossible"; linear_sum_assignment rejects rows that are all infinite
FORBIDDEN_SIMILARITY = -1e6


@dataclass
class LocalTrack:
    camera_id: int
    local_id: int
    first_seen_frame: int
    last_seen_frame: int
    embeddings: deque  # (embedding, quality) pairs used to link the track while it is pending
    segment: TrackSegment
    recent_views: deque  # (embedding, quality, frame) for detecting tracker ID switches
    hits: int = 0
    deferred_frames: int = 0
    global_id: int | None = None
    world_position: np.ndarray | None = None

    def query_embedding(self) -> np.ndarray:
        # Quality-weighted mean: sharp, unoccluded views outvote blurry or partial ones
        vectors = np.stack([embedding for embedding, _ in self.embeddings])
        qualities = np.array([quality for _, quality in self.embeddings], dtype=np.float32)
        return l2_normalize(qualities @ vectors)


@dataclass
class GlobalIdentity:
    global_id: int
    gallery: IdentityGallery
    active_local_tracks: set = field(default_factory=set)
    last_seen_frame_by_camera: dict = field(default_factory=dict)
    motion: FloorKalmanFilter | None = None

    def latest_sighting(self) -> tuple[int, int] | None:
        """(camera_id, frame_index) of the most recent sighting, if any."""
        if not self.last_seen_frame_by_camera:
            return None
        return max(self.last_seen_frame_by_camera.items(), key=lambda item: item[1])


@dataclass
class FloorState:
    position: np.ndarray
    velocity: np.ndarray  # metres per frame
    covariance: np.ndarray  # 2x2 position covariance


class GlobalIdentityManager:
    """Links per-camera local tracks to global person IDs.

    Local tracks are cut into segments where their appearance changes abruptly (tracker ID
    switches); a cut track is re-linked from scratch. A pending track is scored against every
    identity it could belong to:
        appearance  quality-weighted track embedding vs. a diversity-preserving identity gallery
      + motion      Kalman-predicted floor position with a Mahalanobis gate (when calibrated)
      + topology    learned camera-to-camera transit times
    and all pending tracks of a camera are solved jointly with the Hungarian algorithm, under the
    constraint that one person is never two simultaneous tracks in one camera. Ambiguous links
    wait for more evidence, and galleries only learn views that fit their own identity best.
    Fragmented identities are periodically merged by cannot-link constrained agglomerative
    clustering on k-reciprocal re-ranked distances; after the run, every segment is re-clustered
    globally (GlobalRefinement).
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.local_tracks: dict[tuple[int, int], LocalTrack] = {}
        self.identities: dict[int, GlobalIdentity] = {}
        self.next_global_id = 1
        # Pairs of global IDs seen clearly apart in one camera for several frames: never one person
        self.cannot_link: set[tuple[int, int]] = set()
        self.separated_identity_frames: dict[tuple[int, int], int] = defaultdict(int)
        self.separated_segment_frames: dict[tuple[int, int], int] = defaultdict(int)
        self.merged_into: dict[int, int] = {}
        self.topology = CameraTopology(config.topology_min_transitions, config.topology_weight)
        self.frames_finished = 0
        self.segments: list[TrackSegment] = []
        self.segments_by_track: dict[tuple[int, int], list[TrackSegment]] = {}
        self.track_splits = 0

    def resolve(self, global_id: int | None) -> int | None:
        while global_id in self.merged_into:
            global_id = self.merged_into[global_id]
        return global_id

    def update(
        self,
        camera_id: int,
        frame_index: int,
        local_track_ids: np.ndarray,
        embeddings: list[np.ndarray | None],
        world_positions: np.ndarray | None = None,
        qualities: np.ndarray | None = None,
        boxes_xyxy: np.ndarray | None = None,
    ) -> dict[int, int | None]:
        """Ingest one camera frame; return {local_track_id: global_id, or None while pending}.

        Boxes let duplicate or partial detections of one person (heavily overlapping boxes) be told
        apart from genuinely different people; without them every co-visible pair counts as apart.
        """
        for detection_index, (local_id, embedding) in enumerate(zip(local_track_ids.tolist(), embeddings)):
            key = (camera_id, local_id)
            track = self.local_tracks.get(key)
            if track is None:
                track = LocalTrack(
                    camera_id, local_id, frame_index, frame_index,
                    deque(maxlen=self.config.local_track_embedding_buffer),
                    self._new_segment(camera_id, local_id, frame_index),
                    deque(maxlen=2 * self.config.switch_window_embeddings),
                )
                self.local_tracks[key] = track
            track.last_seen_frame = frame_index
            track.segment.end_frame = frame_index
            track.hits += 1
            track.world_position = None if world_positions is None else world_positions[detection_index]
            quality = 1.0 if qualities is None else float(qualities[detection_index])
            if embedding is not None:
                track.embeddings.append((embedding, quality))
                track.segment.add(embedding, quality)
                track.recent_views.append((embedding, quality, frame_index))
                if self._appearance_changed(track):
                    self._split_track(track)
            if track.global_id is not None:
                self._refresh_identity(track, embedding, quality, frame_index)

        self._assign_pending_tracks(camera_id, frame_index, local_track_ids)
        self._record_separations(camera_id, local_track_ids, boxes_xyxy)
        self._expire_stale_tracks(camera_id, frame_index)
        mapping = {}
        for local_id in local_track_ids.tolist():
            track = self.local_tracks[(camera_id, local_id)]
            mapping[local_id] = track.global_id
            if track.global_id is not None:
                track.segment.online_ids[track.global_id] += 1
        return mapping

    def wants_embedding(self, camera_id: int, local_id: int) -> bool:
        """Pending tracks need every embedding; linked ones only when their next frame feeds the gallery."""
        track = self.local_tracks.get((camera_id, local_id))
        if track is None or track.global_id is None:
            return True
        return (track.hits + 1) % self.config.gallery_update_interval == 0

    def finish_frame(self) -> list[tuple[int, int]]:
        """Call once per frame after every camera was updated; runs the periodic consolidation."""
        self.frames_finished += 1
        if self.frames_finished % self.config.merge_interval_frames == 0:
            return self.consolidate()
        return []

    # ----- per-frame bookkeeping -------------------------------------------------------------

    def _new_segment(self, camera_id: int, local_id: int, start_frame: int) -> TrackSegment:
        segment = TrackSegment(len(self.segments), camera_id, local_id, start_frame, start_frame)
        self.segments.append(segment)
        self.segments_by_track.setdefault((camera_id, local_id), []).append(segment)
        return segment

    @staticmethod
    def _window_mean(views: list[tuple[np.ndarray, float, int]]) -> np.ndarray:
        return l2_normalize(np.sum([quality * embedding for embedding, quality, _ in views], axis=0))

    def _appearance_changed(self, track: LocalTrack) -> bool:
        """True when the latest window of views looks like someone else than the window before it."""
        window = self.config.switch_window_embeddings
        if self.config.switch_similarity_threshold <= 0 or len(track.recent_views) < 2 * window:
            return False
        views = list(track.recent_views)
        similarity = float(self._window_mean(views[:window]) @ self._window_mean(views[window:]))
        return similarity < self.config.switch_similarity_threshold

    def _split_track(self, track: LocalTrack) -> None:
        """Cut the track where its appearance changed and re-link the new part from scratch."""
        changed_views = list(track.recent_views)[self.config.switch_window_embeddings:]
        for embedding, quality, _ in changed_views:
            track.segment.remove(embedding, quality)
        split_frame = changed_views[0][2]
        track.segment.end_frame = split_frame - 1
        track.segment = self._new_segment(track.camera_id, track.local_id, split_frame)
        for embedding, quality, _ in changed_views:
            track.segment.add(embedding, quality)
        track.segment.end_frame = track.last_seen_frame
        track.recent_views = deque(changed_views, maxlen=track.recent_views.maxlen)
        track.embeddings = deque(((embedding, quality) for embedding, quality, _ in changed_views),
                                 maxlen=track.embeddings.maxlen)
        if track.global_id is not None:
            self.identities[track.global_id].active_local_tracks.discard((track.camera_id, track.local_id))
            track.global_id = None
        track.deferred_frames = 0
        track.first_seen_frame = split_frame
        self.track_splits += 1

    def _fits_identity(self, embedding: np.ndarray, identity: GlobalIdentity) -> bool:
        """A view may only teach a gallery if it resembles that identity at least as much as any other."""
        if not self.config.discriminative_gallery_updates:
            return True
        own_similarity = float(identity.gallery.prototype() @ embedding)
        return all(
            float(other.gallery.prototype() @ embedding) <= own_similarity
            for other in self.identities.values() if other is not identity and len(other.gallery)
        )

    def _refresh_identity(
        self, track: LocalTrack, embedding: np.ndarray | None, quality: float, frame_index: int
    ) -> None:
        identity = self.identities[track.global_id]
        identity.last_seen_frame_by_camera[track.camera_id] = frame_index
        if (embedding is not None and track.hits % self.config.gallery_update_interval == 0
                and self._fits_identity(embedding, identity)):
            identity.gallery.add(embedding, quality, track.camera_id)
        if track.world_position is not None:
            self._observe_position(identity, track.world_position, frame_index)

    def _observe_position(self, identity: GlobalIdentity, position: np.ndarray, frame_index: int) -> None:
        motion = identity.motion
        # After a long absence the old velocity is meaningless, so restart the filter
        if motion is None or frame_index - motion.last_update_frame > self.config.spatial_time_window_frames:
            identity.motion = FloorKalmanFilter(
                position, frame_index, self.config.motion_measurement_noise_m, self.config.motion_acceleration_noise
            )
        else:
            motion.update(position, frame_index)

    def _separated_pairs(self, visible_local_ids: np.ndarray, boxes_xyxy: np.ndarray | None) -> list[tuple[int, int]]:
        """Index pairs of detections that are clearly two people: their boxes barely overlap."""
        pairs = list(combinations(range(len(visible_local_ids)), 2))
        if boxes_xyxy is None or not pairs:
            return pairs
        top_left = np.maximum(boxes_xyxy[:, None, :2], boxes_xyxy[None, :, :2])
        bottom_right = np.minimum(boxes_xyxy[:, None, 2:], boxes_xyxy[None, :, 2:])
        intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
        areas = np.prod(boxes_xyxy[:, 2:] - boxes_xyxy[:, :2], axis=1)
        # Intersection over the smaller box: near 1 for a head or partial box inside a body box
        overlap = intersection / np.clip(np.minimum(areas[:, None], areas[None, :]), 1e-6, None)
        return [(first, second) for first, second in pairs if overlap[first, second] < self.config.separation_max_overlap]

    def _record_separations(self, camera_id: int, visible_local_ids: np.ndarray, boxes_xyxy: np.ndarray | None) -> None:
        tracks = [self.local_tracks[(camera_id, local_id)] for local_id in visible_local_ids.tolist()]
        for first, second in self._separated_pairs(visible_local_ids, boxes_xyxy):
            first_track, second_track = tracks[first], tracks[second]
            segment_pair = tuple(sorted((first_track.segment.segment_id, second_track.segment.segment_id)))
            self.separated_segment_frames[segment_pair] += 1
            if first_track.global_id is None or second_track.global_id is None:
                continue
            identity_pair = tuple(sorted((first_track.global_id, second_track.global_id)))
            if identity_pair[0] == identity_pair[1]:
                continue
            self.separated_identity_frames[identity_pair] += 1
            # A few frames are needed: single-frame coincidences come from detector glitches
            if self.separated_identity_frames[identity_pair] >= self.config.cannot_link_min_frames:
                self.cannot_link.add(identity_pair)

    def _expire_stale_tracks(self, camera_id: int, frame_index: int) -> None:
        stale_keys = [
            key for key, track in self.local_tracks.items()
            if track.camera_id == camera_id
            and frame_index - track.last_seen_frame > self.config.local_track_ttl_frames
        ]
        for key in stale_keys:
            track = self.local_tracks.pop(key)
            if track.global_id is not None:
                self.identities[track.global_id].active_local_tracks.discard(key)

    # ----- linking pending tracks --------------------------------------------------------------

    def _spatial_adjustment(self, track: LocalTrack, identity: GlobalIdentity, frame_index: int) -> float:
        motion = identity.motion
        if track.world_position is None or motion is None:
            return 0.0
        if frame_index - motion.last_update_frame > self.config.spatial_time_window_frames:
            return 0.0
        distance_sq = motion.gate_distance_sq(track.world_position, frame_index)
        distance = float(np.linalg.norm(track.world_position - motion.predict_position(frame_index)))
        if distance_sq > self.config.spatial_gate_chi2 or distance > self.config.spatial_gate_meters:
            return FORBIDDEN_SIMILARITY
        return self.config.spatial_bonus * float(np.exp(-0.5 * distance_sq))

    def _topology_adjustment(self, track: LocalTrack, identity: GlobalIdentity) -> float:
        sighting = identity.latest_sighting()
        if sighting is None:
            return 0.0
        source_camera, last_seen = sighting
        return self.topology.adjustment(source_camera, track.camera_id, track.first_seen_frame - last_seen)

    def _link_score(self, track: LocalTrack, query: np.ndarray, identity: GlobalIdentity, frame_index: int) -> float:
        spatial = self._spatial_adjustment(track, identity, frame_index)
        if spatial == FORBIDDEN_SIMILARITY:
            return FORBIDDEN_SIMILARITY
        appearance = identity.gallery.similarity_to(query, self.config.top_k_similarities)
        return appearance + spatial + self._topology_adjustment(track, identity)

    def _ambiguous_rows(self, scores: np.ndarray, pending_tracks: list[LocalTrack]) -> set[int]:
        """Rows whose decision should wait: best score hovering at the threshold, or two close contenders."""
        margin = self.config.ambiguity_margin
        if margin <= 0:
            return set()
        threshold = self.config.match_similarity_threshold
        ranked = -np.sort(-scores, axis=1)
        deferred = set()
        for row, track in enumerate(pending_tracks):
            if track.deferred_frames >= self.config.max_deferral_frames:
                continue
            best = ranked[row, 0]
            runner_up = ranked[row, 1] if ranked.shape[1] > 1 else FORBIDDEN_SIMILARITY
            near_threshold = threshold - margin <= best < threshold
            contested = best >= threshold and runner_up >= threshold - margin and best - runner_up < margin
            if near_threshold or contested:
                track.deferred_frames += 1
                deferred.add(row)
        return deferred

    def _assign_pending_tracks(self, camera_id: int, frame_index: int, visible_local_ids: np.ndarray) -> None:
        visible_tracks = [self.local_tracks[(camera_id, local_id)] for local_id in visible_local_ids.tolist()]
        pending_tracks = [
            track for track in visible_tracks
            if track.global_id is None and len(track.embeddings) >= self.config.min_track_hits_before_match
        ]
        if not pending_tracks:
            return

        # A person cannot appear as two simultaneous tracks in the same camera
        identities_visible_here = {track.global_id for track in visible_tracks if track.global_id is not None}
        eligible_identities = [
            identity for identity in self.identities.values()
            if identity.global_id not in identities_visible_here and len(identity.gallery)
        ]

        matched_pairs: list[tuple[LocalTrack, GlobalIdentity]] = []
        deferred_rows: set[int] = set()
        if eligible_identities:
            scores = np.array([
                [self._link_score(track, query, identity, frame_index) for identity in eligible_identities]
                for track, query in ((track, track.query_embedding()) for track in pending_tracks)
            ])
            deferred_rows = self._ambiguous_rows(scores, pending_tracks)
            decided_rows = [row for row in range(len(pending_tracks)) if row not in deferred_rows]
            if decided_rows:
                decided_scores = scores[decided_rows]
                track_indices, identity_indices = linear_sum_assignment(-decided_scores)
                for track_index, identity_index in zip(track_indices, identity_indices):
                    if decided_scores[track_index, identity_index] >= self.config.match_similarity_threshold:
                        matched_pairs.append(
                            (pending_tracks[decided_rows[track_index]], eligible_identities[identity_index])
                        )

        matched_tracks = {id(track) for track, _ in matched_pairs}
        for track, identity in matched_pairs:
            self._bind(track, identity, frame_index)
        for row, track in enumerate(pending_tracks):
            if id(track) not in matched_tracks and row not in deferred_rows:
                self._bind(track, self._create_identity(), frame_index)

    def _create_identity(self) -> GlobalIdentity:
        identity = GlobalIdentity(
            self.next_global_id,
            IdentityGallery(self.config.global_gallery_size, self.config.gallery_outlier_similarity),
        )
        self.identities[identity.global_id] = identity
        self.next_global_id += 1
        return identity

    def _bind(self, track: LocalTrack, identity: GlobalIdentity, frame_index: int) -> None:
        sighting = identity.latest_sighting()
        if sighting is not None:
            # Every confirmed link to an existing identity teaches the camera topology a transit time
            source_camera, last_seen = sighting
            self.topology.record(source_camera, track.camera_id, track.first_seen_frame - last_seen)
        track.global_id = identity.global_id
        for embedding, quality in track.embeddings:
            identity.gallery.add(embedding, quality, track.camera_id, reject_outliers=False)
        identity.active_local_tracks.add((track.camera_id, track.local_id))
        identity.last_seen_frame_by_camera[track.camera_id] = frame_index
        if track.world_position is not None:
            self._observe_position(identity, track.world_position, frame_index)

    # ----- consolidation -----------------------------------------------------------------------

    def _reranked_identity_similarity(self, identity_ids: list[int]) -> np.ndarray:
        """Identity-to-identity similarity: 1 - mean re-ranked distance between their best views."""
        samples, owners = [], []
        for index, global_id in enumerate(identity_ids):
            views = self.identities[global_id].gallery.best_views(self.config.consolidation_samples_per_identity)
            samples.append(views)
            owners.extend([index] * len(views))
        distances = k_reciprocal_distances(
            np.concatenate(samples), self.config.reranking_k1, self.config.reranking_k2, self.config.reranking_lambda
        )
        distances = (distances + distances.T) / 2
        membership = np.zeros((len(identity_ids), len(owners)), dtype=np.float32)
        membership[owners, np.arange(len(owners))] = 1.0
        sizes = membership.sum(axis=1)
        return 1.0 - (membership @ distances @ membership.T) / np.outer(sizes, sizes)

    def identity_similarity(self, identity_ids: list[int]) -> tuple[np.ndarray, float]:
        """Pairwise similarity used for consolidation, and the threshold it is compared with."""
        if self.config.consolidation_reranking:
            return self._reranked_identity_similarity(identity_ids), self.config.rerank_merge_threshold
        prototypes = np.stack([self.identities[global_id].gallery.prototype() for global_id in identity_ids])
        return prototypes @ prototypes.T, self.config.merge_similarity_threshold

    def consolidate(self) -> list[tuple[int, int]]:
        """Merge fragmented identities by average-linkage agglomerative clustering.

        Identities that ever appeared together in one camera frame (cannot-link) never share a
        cluster. Returns (merged_id, kept_id) pairs; each cluster keeps its oldest ID.
        """
        identity_ids = sorted(global_id for global_id, identity in self.identities.items() if len(identity.gallery))
        if len(identity_ids) < 2:
            return []
        similarity, threshold = self.identity_similarity(identity_ids)

        row_of = {global_id: row for row, global_id in enumerate(identity_ids)}
        separated = np.zeros((len(identity_ids), len(identity_ids)))
        for (first_id, second_id), frames in self.separated_identity_frames.items():
            if first_id in row_of and second_id in row_of:
                separated[row_of[first_id], row_of[second_id]] = separated[row_of[second_id], row_of[first_id]] = frames
        clusters = constrained_average_linkage(
            similarity, np.ones(len(identity_ids)), threshold, separated,
            min_separated_frames=self.config.cannot_link_min_frames,
        )

        merges = []
        for members in clusters:
            member_ids = sorted(identity_ids[row] for row in members)
            for merged_id in member_ids[1:]:
                self._merge(source_id=merged_id, target_id=member_ids[0])
                merges.append((merged_id, member_ids[0]))
        return merges

    def _merge(self, source_id: int, target_id: int) -> None:
        source = self.identities.pop(source_id)
        target = self.identities[target_id]
        target.gallery.merge(source.gallery)
        target.active_local_tracks |= source.active_local_tracks
        for key in source.active_local_tracks:
            if key in self.local_tracks:
                self.local_tracks[key].global_id = target_id
        for camera_id, frame_index in source.last_seen_frame_by_camera.items():
            target.last_seen_frame_by_camera[camera_id] = max(
                frame_index, target.last_seen_frame_by_camera.get(camera_id, frame_index)
            )
        if source.motion is not None and (
            target.motion is None or source.motion.last_update_frame > target.motion.last_update_frame
        ):
            target.motion = source.motion
        self.merged_into[source_id] = target_id
        rename = lambda pair: tuple(sorted(target_id if member == source_id else member for member in pair))  # noqa: E731
        self.cannot_link = {rename(pair) for pair in self.cannot_link}
        separated = defaultdict(int)
        for pair, frames in self.separated_identity_frames.items():
            if len(set(rename(pair))) == 2:
                separated[rename(pair)] += frames
        self.separated_identity_frames = separated

    # ----- outputs -----------------------------------------------------------------------------

    def final_identity_resolver(self) -> Callable[[int, int, int, int | None], int | None]:
        """f(camera_id, local_id, frame_index, online_id) -> final ID, from global refinement when
        enabled and the observation's segment could be clustered, otherwise the merged online ID."""
        refined = (
            refine_identities(self.segments, self.separated_segment_frames, self.config, self.resolve)
            if self.config.global_refinement else {}
        )
        segment_starts = {
            key: [segment.start_frame for segment in segments] for key, segments in self.segments_by_track.items()
        }

        def final_identity(camera_id: int, local_id: int, frame_index: int, online_id: int | None) -> int | None:
            starts = segment_starts.get((camera_id, local_id))
            if starts:
                segment = self.segments_by_track[(camera_id, local_id)][max(0, bisect_right(starts, frame_index) - 1)]
                if segment.segment_id in refined:
                    return refined[segment.segment_id]
            return self.resolve(online_id)

        return final_identity

    def floor_states(self, frame_index: int) -> dict[int, FloorState]:
        """Kalman-smoothed floor states of identities sighted in this frame."""
        return {
            global_id: FloorState(
                identity.motion.position.copy(), identity.motion.velocity.copy(),
                identity.motion.position_covariance.copy(),
            )
            for global_id, identity in self.identities.items()
            if identity.motion is not None and identity.motion.last_update_frame == frame_index
        }

    def identity_index(self) -> dict[str, np.ndarray]:
        """Prototypes and individual gallery views of every identity, for offline person search."""
        populated = [identity for identity in self.identities.values() if len(identity.gallery)]
        if not populated:
            empty_ids, empty_vectors = np.empty((0,), np.int64), np.empty((0, 0), np.float32)
            return {"global_ids": empty_ids, "embeddings": empty_vectors,
                    "view_owner_ids": empty_ids, "view_embeddings": empty_vectors}
        return {
            "global_ids": np.array([identity.global_id for identity in populated], dtype=np.int64),
            "embeddings": np.stack([identity.gallery.prototype() for identity in populated]).astype(np.float32),
            "view_owner_ids": np.concatenate([
                np.full(len(identity.gallery), identity.global_id, dtype=np.int64) for identity in populated
            ]),
            "view_embeddings": np.concatenate([identity.gallery.views for identity in populated]).astype(np.float32),
        }
