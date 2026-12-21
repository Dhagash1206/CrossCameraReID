import queue
import threading
from pathlib import Path

import cv2
import numpy as np


class AsyncVideoWriter:
    """cv2.VideoWriter fed from a background thread, so video encoding overlaps inference."""

    def __init__(self, path: str | Path, fps: float, frame_size: tuple[int, int], max_pending_frames: int = 32):
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
        # Bounded so a slow disk applies back-pressure instead of buffering the whole video in RAM
        self.pending: queue.Queue = queue.Queue(maxsize=max_pending_frames)
        self.thread = threading.Thread(target=self._write_loop, name=f"Writer-{Path(path).name}", daemon=True)
        self.thread.start()

    def _write_loop(self) -> None:
        while (frame := self.pending.get()) is not None:
            self.writer.write(frame)

    def write(self, frame: np.ndarray) -> None:
        self.pending.put(frame)

    def release(self) -> None:
        self.pending.put(None)
        self.thread.join()
        self.writer.release()
