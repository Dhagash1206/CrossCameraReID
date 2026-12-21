import queue
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from PersonReid.PipelineConfig import PipelineConfig

END_OF_STREAM = None
QUEUE_POLL_SECONDS = 0.1
READER_JOIN_SECONDS = 2.0


@dataclass
class TrackedDetections:
    boxes_xyxy: np.ndarray  # (N, 4) float
    confidences: np.ndarray  # (N,)
    local_track_ids: np.ndarray  # (N,) int

    @classmethod
    def empty(cls) -> "TrackedDetections":
        return cls(np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int64))


def build_tracker(config: PipelineConfig):
    """A standalone Ultralytics tracker fed with detections from the shared batched detector."""
    settings = YAML.load(check_yaml(config.tracker_config))
    tracker_class = TRACKER_MAP.get(settings.get("tracker_type"))
    if tracker_class is None:
        raise ValueError(f"Unsupported tracker_type in {config.tracker_config}: {settings.get('tracker_type')}")
    if hasattr(tracker_class, "setup_predictor") or hasattr(tracker_class, "compute_frame_extras"):
        raise ValueError(f"{settings['tracker_type']} needs Ultralytics' predictor hooks; use bytetrack, botsort or ocsort")
    # The detector also returns weak boxes: those may only extend existing tracks (ByteTrack's second pass)
    settings.update(
        track_high_thresh=config.detection_confidence,
        new_track_thresh=config.detection_confidence,
        track_low_thresh=config.tracker_low_confidence,
        with_reid=False,  # appearance matching happens in the cross-camera stage
    )
    return tracker_class(args=IterableSimpleNamespace(**settings))


class CameraStream:
    """One video source decoded on a background thread, with its own multi-object tracker.

    The reader runs up to prefetch_frames ahead so decoding overlaps inference, and frames
    skipped by frame_stride are grabbed without being decoded. Live sources (webcam, RTSP) drop
    their oldest buffered frame instead of falling behind real time.
    """

    def __init__(self, camera_id: int, source: str, config: PipelineConfig):
        self.camera_id = camera_id
        self.source = source
        # A bare digit means a local webcam index
        self.is_live = source.isdigit() or "://" in source
        self.capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.capture.isOpened():
            raise FileNotFoundError(f"Cannot open video source: {source}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.frame_width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_stride = max(1, config.frame_stride)
        self.tracker = build_tracker(config)
        self.finished = False

        self._frames: queue.Queue = queue.Queue(maxsize=max(1, config.prefetch_frames))
        self._stop = threading.Event()
        self._reader_error: BaseException | None = None
        self._reader = threading.Thread(target=self._read_loop, name=f"Camera{camera_id}Reader", daemon=True)
        self._reader.start()

    def _enqueue(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._frames.put(item, timeout=QUEUE_POLL_SECONDS)
                return True
            except queue.Full:
                if self.is_live and item is not END_OF_STREAM:
                    try:
                        self._frames.get_nowait()
                    except queue.Empty:
                        pass
        return False

    def _read_loop(self) -> None:
        frame_index = 0
        try:
            while not self._stop.is_set():
                if frame_index % self.frame_stride == 0:
                    success, frame = self.capture.read()
                    if not success or not self._enqueue((frame_index, frame)):
                        break
                elif not self.capture.grab():
                    break
                frame_index += 1
        except BaseException as error:  # surfaced to the consumer in read_frame
            self._reader_error = error
        finally:
            self._enqueue(END_OF_STREAM)

    def read_frame(self) -> tuple[int, np.ndarray] | None:
        """Next (frame_index, frame) on the stride, or None once the source is exhausted."""
        if self.finished:
            return None
        item = self._frames.get()
        if item is END_OF_STREAM:
            self.finished = True
            if self._reader_error is not None:
                raise RuntimeError(f"Camera {self.camera_id} reader failed") from self._reader_error
            return None
        return item

    def track(self, detection_result, frame: np.ndarray) -> TrackedDetections:
        """Advance this camera's tracker with one frame's detections (an Ultralytics Results)."""
        tracks = self.tracker.update(detection_result.boxes.cpu().numpy(), frame)
        if len(tracks) == 0:
            return TrackedDetections.empty()
        # Rows are [x1, y1, x2, y2, track_id, score, class, detection_index]
        return TrackedDetections(
            tracks[:, :4].astype(np.float32), tracks[:, 5].astype(np.float32), tracks[:, 4].astype(np.int64)
        )

    def release(self) -> None:
        self._stop.set()
        self._reader.join(timeout=READER_JOIN_SECONDS)
        if not self._reader.is_alive():
            self.capture.release()
