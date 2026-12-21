import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from PersonReid.AsyncVideoWriter import AsyncVideoWriter
from PersonReid.CameraStream import CameraStream, TrackedDetections
from PersonReid.CropQuality import crop_qualities, select_embeddable
from PersonReid.FeatureCache import FeatureRecorder
from PersonReid.FloorPlan import FloorPlan
from PersonReid.IdentityManager import GlobalIdentityManager
from PersonReid.OsnetEmbedder import OSNetEmbedder
from PersonReid.PersonDetector import PersonDetector
from PersonReid.PipelineConfig import PipelineConfig
from PersonReid.StageProfiler import StageProfiler
from PersonReid.TrackAnalytics import TrackAnalytics
from PersonReid.Visualization import build_mosaic, draw_status, draw_tracks

PROGRESS_INTERVAL_FRAMES = 50


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class CameraFrame:
    """Everything the pipeline learns about one camera's frame as it moves through the stages."""

    camera: CameraStream
    frame_index: int
    frame: np.ndarray
    detections: TrackedDetections = field(default_factory=TrackedDetections.empty)
    embeddable_mask: np.ndarray | None = None
    qualities: np.ndarray | None = None
    embeddings: list = field(default_factory=list)  # everything computed (all of it when recording)
    association_embeddings: list = field(default_factory=list)  # what association is given
    world_positions: np.ndarray | None = None
    global_ids: dict = field(default_factory=dict)
    wanted: list = field(default_factory=list)  # per detection: does association want its embedding now


def embed_all_cameras(
    embedder: OSNetEmbedder,
    camera_frames: list[CameraFrame],
    config: PipelineConfig,
    identity_manager: GlobalIdentityManager,
    dense: bool,
) -> None:
    """Embed the clean crops that association needs, from every camera, in one batched forward pass."""
    crops, owners = [], []
    for camera_frame in camera_frames:
        detections = camera_frame.detections
        camera_frame.embeddable_mask = select_embeddable(detections.boxes_xyxy, detections.confidences, config)
        camera_frame.qualities = crop_qualities(
            detections.boxes_xyxy, detections.confidences, camera_frame.frame.shape, config
        )
        camera_frame.embeddings = [None] * len(detections.local_track_ids)
        camera_id, local_ids = camera_frame.camera.camera_id, detections.local_track_ids.tolist()
        wanted = [
            not config.sparse_embedding or identity_manager.wants_embedding(camera_id, local_id)
            for local_id in local_ids
        ]
        selected = np.array([
            index for index in np.flatnonzero(camera_frame.embeddable_mask).tolist() if dense or wanted[index]
        ], dtype=np.int64)
        crops.extend(OSNetEmbedder.crop_boxes(camera_frame.frame, detections.boxes_xyxy[selected]))
        owners.extend((camera_frame, index) for index in selected.tolist())
        camera_frame.wanted = wanted
    if crops:
        for feature, (camera_frame, index) in zip(embedder.embed_crops(crops), owners):
            camera_frame.embeddings[index] = feature
    for camera_frame in camera_frames:
        camera_frame.association_embeddings = [
            embedding if wanted else None for embedding, wanted in zip(camera_frame.embeddings, camera_frame.wanted)
        ]


def run_pipeline(
    sources: list[str],
    output_dir: str,
    config: PipelineConfig,
    show: bool = False,
    max_frames: int | None = None,
    save_features: bool = False,
) -> dict:
    device = resolve_device(config.device)
    print(f"Using device: {device}")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    Path(config.detector_weights).parent.mkdir(parents=True, exist_ok=True)

    cameras = [CameraStream(index, source, config) for index, source in enumerate(sources)]
    detector = PersonDetector(config, device, max(max(camera.frame_width, camera.frame_height) for camera in cameras))
    embedder = OSNetEmbedder(config.reid_weights, device, config.flip_augmentation, config.half_precision)
    identity_manager = GlobalIdentityManager(config)
    floor_plan = FloorPlan(config.floor_calibration, config.trail_length) if config.floor_calibration else None
    camera_fps = {camera.camera_id: camera.fps for camera in cameras}
    analytics = TrackAnalytics(camera_fps, config.frame_stride, config.segment_gap_seconds)
    recorder = FeatureRecorder() if save_features else None
    # Replays may link tracks differently, so a feature cache records every track's embedding;
    # association still only receives what the sparse schedule asks for, so results are unchanged
    dense_embedding = save_features or not config.sparse_embedding
    profiler = StageProfiler()

    output_fps = cameras[0].fps / config.frame_stride
    writers = {
        camera.camera_id: AsyncVideoWriter(
            output_path / f"Camera{camera.camera_id}Reid.mp4", output_fps, (camera.frame_width, camera.frame_height)
        )
        for camera in cameras
    }
    floor_writer = None

    processed_frames = 0
    start_time = time.perf_counter()
    try:
        while True:
            with profiler.stage("decode"):
                camera_frames = [
                    CameraFrame(camera, *item) for camera in cameras if (item := camera.read_frame()) is not None
                ]
            # Lock-step over cameras assumes the sources are time-synchronised
            if not camera_frames or (max_frames is not None and camera_frames[0].frame_index >= max_frames):
                break

            with profiler.stage("detect"):
                results = detector.detect([camera_frame.frame for camera_frame in camera_frames])
            with profiler.stage("track"):
                for camera_frame, result in zip(camera_frames, results):
                    camera_frame.detections = camera_frame.camera.track(result, camera_frame.frame)
            with profiler.stage("embed"):
                embed_all_cameras(embedder, camera_frames, config, identity_manager, dense_embedding)

            with profiler.stage("associate"):
                for camera_frame in camera_frames:
                    camera_id, detections = camera_frame.camera.camera_id, camera_frame.detections
                    if floor_plan is not None:
                        camera_frame.world_positions = floor_plan.project(camera_id, detections.boxes_xyxy)
                    camera_frame.global_ids = identity_manager.update(
                        camera_id, camera_frame.frame_index, detections.local_track_ids,
                        camera_frame.association_embeddings, camera_frame.world_positions, camera_frame.qualities,
                        detections.boxes_xyxy,
                    )
                    analytics.record(
                        camera_id, camera_frame.frame_index, camera_frame.frame, detections.boxes_xyxy,
                        detections.confidences, detections.local_track_ids, camera_frame.global_ids,
                        camera_frame.embeddable_mask, camera_frame.qualities,
                    )
                    if recorder is not None:
                        recorder.add(
                            camera_id, camera_frame.frame_index, detections.local_track_ids, detections.boxes_xyxy,
                            detections.confidences, camera_frame.embeddings, camera_frame.qualities,
                            camera_frame.world_positions,
                        )
                for merged_id, kept_id in identity_manager.finish_frame():
                    print(f"  merged identity {merged_id} -> {kept_id}")
            processed_frames += 1
            elapsed = time.perf_counter() - start_time

            with profiler.stage("render"):
                annotated_frames = []
                for camera_frame in camera_frames:
                    detections = camera_frame.detections
                    annotated = draw_tracks(
                        camera_frame.frame, camera_frame.camera.camera_id, detections.boxes_xyxy,
                        detections.local_track_ids, camera_frame.global_ids,
                    )
                    writers[camera_frame.camera.camera_id].write(annotated)
                    annotated_frames.append(annotated)
                if floor_plan is not None:
                    floor_plan.update(identity_manager.floor_states(camera_frames[0].frame_index))
                    floor_panel = floor_plan.render()
                    if floor_writer is None:
                        floor_writer = AsyncVideoWriter(
                            output_path / "FloorPlan.mp4", output_fps, (floor_panel.shape[1], floor_panel.shape[0])
                        )
                    floor_writer.write(floor_panel)
                    annotated_frames.append(floor_panel)
                if show:
                    status = (f"{processed_frames / elapsed:.1f} FPS | {len(identity_manager.identities)} identities"
                              f" | frame {camera_frames[0].frame_index}")
                    cv2.imshow("Multi-camera ReID", draw_status(build_mosaic(annotated_frames), status))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            if device == "mps" and processed_frames % config.cache_clear_interval_frames == 0:
                # Variable crop counts per frame leave stale buffers in the MPS cache
                torch.mps.empty_cache()
            if processed_frames % PROGRESS_INTERVAL_FRAMES == 0:
                print(f"frame {camera_frames[0].frame_index}: {len(identity_manager.identities)} identities, "
                      f"{processed_frames / elapsed:.1f} FPS")
    except KeyboardInterrupt:
        print("Interrupted: writing reports for the frames processed so far")
    finally:
        for camera in cameras:
            camera.release()
        for writer in writers.values():
            writer.release()
        if floor_writer is not None:
            floor_writer.release()
        if show:
            cv2.destroyAllWindows()

    # Final consolidation catches fragments created since the last periodic pass
    for merged_id, kept_id in identity_manager.consolidate():
        print(f"  merged identity {merged_id} -> {kept_id}")
    elapsed = time.perf_counter() - start_time
    extra_summary = {
        "performance": {
            "device": device,
            "fps": round(processed_frames / max(elapsed, 1e-6), 2),
            "elapsed_seconds": round(elapsed, 1),
            "stage_ms_per_frame": profiler.milliseconds_per_frame(processed_frames),
        },
        "camera_transitions": identity_manager.topology.summary(cameras[0].fps),
        "track_splits": identity_manager.track_splits,
        "online_identities": len(identity_manager.identities),
        "config": asdict(config),
    }
    final_identity = identity_manager.final_identity_resolver()
    summary = analytics.write_reports(
        output_path,
        lambda observation: final_identity(
            observation.camera_id, observation.local_track_id, observation.frame_index, observation.global_id
        ),
        processed_frames, extra_summary,
    )
    np.savez(output_path / "IdentityIndex.npz", **identity_manager.identity_index())
    if recorder is not None:
        recorder.save(output_path / "FeatureCache.npz", camera_fps, config.frame_stride)

    print(f"Done. {processed_frames} frames in {elapsed:.1f}s ({processed_frames / max(elapsed, 1e-6):.1f} FPS)")
    print(f"Time per frame: {profiler.format(processed_frames)}")
    print(f"Unique people: {summary['unique_people']} | handoffs: {summary['total_handoffs']} "
          f"| per camera: {summary['people_per_camera']}")
    print(f"Outputs written to {output_path.resolve()}")
    return summary
