import math
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from PersonReid.PipelineConfig import PipelineConfig

PERSON_CLASS_ID = 0
STRIDE = 32  # YOLO input sides must be multiples of the network stride


def inference_size(config: PipelineConfig, largest_frame_side: int | None) -> int:
    """Network input size: the configured size, but no larger than the source frames need."""
    if config.upscale_small_frames or not largest_frame_side:
        return config.inference_image_size
    return min(config.inference_image_size, STRIDE * math.ceil(largest_frame_side / STRIDE))


class PersonDetector:
    """One YOLO model shared by every camera: all cameras' frames go through in a single batch.

    Accepts PyTorch weights or an export from ExportModels.py (ONNX, Core ML, TensorRT, OpenVINO).
    """

    def __init__(self, config: PipelineConfig, device: str, largest_frame_side: int | None = None):
        weights = config.detector_weights
        self.model = YOLO(weights, task="detect")
        # Exports are built with a fixed batch of 1 unless made dynamic; PyTorch weights batch freely
        self.batched = Path(weights).suffix == ".pt"
        self.predict_arguments = dict(
            classes=[PERSON_CLASS_ID],
            # Weak boxes are kept for the tracker's low-confidence association pass
            conf=config.tracker_low_confidence,
            device=device,
            verbose=False,
        )
        # An export's input size is fixed when it is built (ExportModels.py applies the same cap)
        if self.batched:
            self.predict_arguments["imgsz"] = inference_size(config, largest_frame_side)
        if config.half_precision:
            self.predict_arguments["quantize"] = 16

    def detect(self, frames: list[np.ndarray]) -> list:
        """One Ultralytics Results per frame, in order."""
        if not frames:
            return []
        if self.batched:
            return self.model.predict(frames, **self.predict_arguments)
        return [self.model.predict(frame, **self.predict_arguments)[0] for frame in frames]
