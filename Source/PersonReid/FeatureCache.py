"""Record detections and embeddings once, then replay cross-camera association without the models.

Detection and embedding dominate the runtime while association is cheap, so a cache turns
association tuning from re-processing the videos into replays that take seconds. Only
association parameters can change in a replay: detection and crop filtering are baked in.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from PersonReid.IdentityManager import GlobalIdentityManager
from PersonReid.PipelineConfig import PipelineConfig
from PersonReid.ReidMetrics import IdentityBoxes

NO_EMBEDDING = -1
UNASSIGNED = -1


class FeatureRecorder:
    """Collects every (camera, frame) association step in processing order."""

    def __init__(self):
        self.step_frames: list[int] = []
        self.step_cameras: list[int] = []
        self.observation_steps: list[int] = []
        self.local_track_ids: list[int] = []
        self.boxes: list[np.ndarray] = []
        self.confidences: list[float] = []
        self.qualities: list[float] = []
        self.world_positions: list[np.ndarray] = []
        self.embedding_rows: list[int] = []
        self.embeddings: list[np.ndarray] = []

    def add(
        self,
        camera_id: int,
        frame_index: int,
        local_track_ids: np.ndarray,
        boxes_xyxy: np.ndarray,
        confidences: np.ndarray,
        embeddings: list[np.ndarray | None],
        qualities: np.ndarray,
        world_positions: np.ndarray | None,
    ) -> None:
        step = len(self.step_frames)
        self.step_frames.append(frame_index)
        self.step_cameras.append(camera_id)
        for index, local_id in enumerate(local_track_ids.tolist()):
            self.observation_steps.append(step)
            self.local_track_ids.append(local_id)
            self.boxes.append(boxes_xyxy[index])
            self.confidences.append(float(confidences[index]))
            self.qualities.append(float(qualities[index]))
            self.world_positions.append(
                np.full(2, np.nan) if world_positions is None else np.asarray(world_positions[index])
            )
            if embeddings[index] is None:
                self.embedding_rows.append(NO_EMBEDDING)
            else:
                self.embedding_rows.append(len(self.embeddings))
                self.embeddings.append(embeddings[index])

    def save(self, path: str | Path, camera_fps: dict[int, float], frame_stride: int) -> None:
        camera_ids = sorted(camera_fps)
        np.savez_compressed(
            path,
            step_frames=np.asarray(self.step_frames, dtype=np.int64),
            step_cameras=np.asarray(self.step_cameras, dtype=np.int64),
            observation_steps=np.asarray(self.observation_steps, dtype=np.int64),
            local_track_ids=np.asarray(self.local_track_ids, dtype=np.int64),
            boxes=np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4),
            confidences=np.asarray(self.confidences, dtype=np.float32),
            qualities=np.asarray(self.qualities, dtype=np.float32),
            world_positions=np.asarray(self.world_positions, dtype=np.float32).reshape(-1, 2),
            embedding_rows=np.asarray(self.embedding_rows, dtype=np.int64),
            # Half precision halves the file; cosine similarities change by ~1e-3
            embeddings=np.asarray(self.embeddings, dtype=np.float16),
            camera_ids=np.asarray(camera_ids, dtype=np.int64),
            camera_fps=np.asarray([camera_fps[camera_id] for camera_id in camera_ids], dtype=np.float64),
            frame_stride=np.int64(frame_stride),
        )


@dataclass
class FeatureCache:
    step_frames: np.ndarray
    step_cameras: np.ndarray
    observation_steps: np.ndarray
    local_track_ids: np.ndarray
    boxes: np.ndarray
    confidences: np.ndarray
    qualities: np.ndarray
    world_positions: np.ndarray
    embedding_rows: np.ndarray
    embeddings: np.ndarray
    camera_fps: dict[int, float]
    frame_stride: int

    @classmethod
    def load(cls, path: str | Path) -> "FeatureCache":
        with np.load(path) as archive:
            arrays = {name: archive[name] for name in archive.files}
        camera_fps = dict(zip(arrays.pop("camera_ids").tolist(), arrays.pop("camera_fps").tolist()))
        frame_stride = int(arrays.pop("frame_stride"))
        arrays["embeddings"] = arrays["embeddings"].astype(np.float32)
        return cls(**arrays, camera_fps=camera_fps, frame_stride=frame_stride)

    @property
    def observation_cameras(self) -> np.ndarray:
        return self.step_cameras[self.observation_steps]

    @property
    def observation_frames(self) -> np.ndarray:
        return self.step_frames[self.observation_steps]

    def identity_boxes(self, assigned: np.ndarray) -> IdentityBoxes:
        """Observations that received an identity, in the form ReidMetrics scores."""
        mask = assigned != UNASSIGNED
        return IdentityBoxes(
            self.observation_cameras[mask], self.observation_frames[mask],
            assigned[mask], self.boxes[mask].astype(np.float64),
        )


@dataclass
class ReplayResult:
    final_ids: np.ndarray  # per observation: refined/merged ID as written to reports, UNASSIGNED if none
    online_ids: np.ndarray  # per observation: the ID shown live at that moment, UNASSIGNED while pending
    manager: GlobalIdentityManager


def replay_association(cache: FeatureCache, config: PipelineConfig) -> ReplayResult:
    """Re-run identity association over cached features with a different config.

    Embeddings are fed exactly as the live pipeline would (sparse_embedding included), so a
    replay reproduces a live run with the same detections.
    """
    manager = GlobalIdentityManager(config)
    step_count = len(cache.step_frames)
    # observation_steps is non-decreasing, so each step's observations are one contiguous slice
    boundaries = np.searchsorted(cache.observation_steps, np.arange(step_count + 1))
    has_world_positions = not np.isnan(cache.world_positions).all()
    assigned = np.full(len(cache.observation_steps), UNASSIGNED, dtype=np.int64)

    for step in range(step_count):
        start, end = boundaries[step], boundaries[step + 1]
        camera_id = int(cache.step_cameras[step])
        rows = cache.embedding_rows[start:end]
        local_ids = cache.local_track_ids[start:end]
        embeddings = [
            cache.embeddings[row]
            if row != NO_EMBEDDING and (not config.sparse_embedding or manager.wants_embedding(camera_id, local_id))
            else None
            for row, local_id in zip(rows.tolist(), local_ids.tolist())
        ]
        mapping = manager.update(
            camera_id, int(cache.step_frames[step]), local_ids, embeddings,
            cache.world_positions[start:end] if has_world_positions else None, cache.qualities[start:end],
            cache.boxes[start:end],
        )
        assigned[start:end] = [
            UNASSIGNED if mapping[local_id] is None else mapping[local_id] for local_id in local_ids.tolist()
        ]
        is_last_step_of_frame = step + 1 == step_count or cache.step_frames[step + 1] != cache.step_frames[step]
        if is_last_step_of_frame:
            manager.finish_frame()

    manager.consolidate()
    final_identity = manager.final_identity_resolver()
    final_ids = [
        final_identity(camera_id, local_id, frame, None if online_id == UNASSIGNED else online_id)
        for camera_id, local_id, frame, online_id in zip(
            cache.observation_cameras.tolist(), cache.local_track_ids.tolist(),
            cache.observation_frames.tolist(), assigned.tolist(),
        )
    ]
    return ReplayResult(
        np.array([UNASSIGNED if global_id is None else global_id for global_id in final_ids], dtype=np.int64),
        assigned, manager,
    )
