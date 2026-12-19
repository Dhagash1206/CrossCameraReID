"""Export the YOLO detector and OSNet ReID model for deployment, then benchmark them.

Formats: coreml (Apple Neural Engine/GPU), engine (TensorRT, NVIDIA), onnx (portable, ONNX
Runtime), openvino (Intel CPUs). Point detector_weights / reid_weights in a config at the
printed paths to run the pipeline on the exported models.
"""

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "Source"))

from PersonReid.OsnetEmbedder import OSNetEmbedder  # noqa: E402
from PersonReid.PersonDetector import PERSON_CLASS_ID, inference_size  # noqa: E402
from PersonReid.PipelineConfig import PipelineConfig  # noqa: E402
from PersonReid.ReidPipeline import resolve_device  # noqa: E402

# BoxMOT names each ReID export by appending this to the weights' stem
REID_EXPORT_SUFFIX = {"onnx": ".onnx", "engine": ".engine", "coreml": "_coreml_model", "openvino": "_openvino_model"}
WARMUP_CALLS = 10
TIMED_CALLS = 100
REID_BATCH = 8


def default_format() -> str:
    if torch.cuda.is_available():
        return "engine"
    return "coreml" if platform.system() == "Darwin" else "onnx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=sorted(REID_EXPORT_SUFFIX), default=default_format())
    parser.add_argument("--config", default="Configs/Default.yaml")
    parser.add_argument("--source", help="A camera video: caps the detector input size as the pipeline does")
    parser.add_argument("--quantize", choices=["16", "8"], help="Detector precision: 16 = FP16, 8 = INT8")
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--skip-reid", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Time original vs exported models")
    return parser.parse_args()


def read_frame(source: str | None) -> np.ndarray | None:
    if source is None:
        return None
    capture = cv2.VideoCapture(source)
    success, frame = capture.read()
    capture.release()
    return frame if success else None


def export_detector(config: PipelineConfig, export_format: str, image_size: int, quantize: str | None) -> Path:
    from ultralytics import YOLO

    arguments = dict(format=export_format, imgsz=image_size, batch=1)
    if quantize:
        arguments["quantize"] = int(quantize)
    return Path(YOLO(config.detector_weights).export(**arguments))


def export_reid(config: PipelineConfig, export_format: str, device: str) -> Path:
    weights = Path(config.reid_weights)
    boxmot_command = Path(sys.executable).with_name("boxmot")
    subprocess.run(
        [str(boxmot_command), "export", "--weights", str(weights), "--include", export_format, "--device", device],
        check=True,
    )
    return weights.with_name(weights.stem + REID_EXPORT_SUFFIX[export_format])


def milliseconds_per_call(function) -> float:
    for _ in range(WARMUP_CALLS):
        function()
    start = time.perf_counter()
    for _ in range(TIMED_CALLS):
        function()
    return 1000.0 * (time.perf_counter() - start) / TIMED_CALLS


def benchmark(config: PipelineConfig, detector_export: Path | None, reid_export: Path | None,
              frame: np.ndarray, image_size: int, device: str) -> None:
    from ultralytics import YOLO

    rows = []
    if detector_export is not None:
        for label, weights in (("detector original", config.detector_weights), ("detector export", detector_export)):
            model = YOLO(str(weights), task="detect")
            predict = dict(classes=[PERSON_CLASS_ID], imgsz=image_size, device=device, verbose=False)
            rows.append((label, weights, milliseconds_per_call(lambda: model.predict(frame, **predict))))
    if reid_export is not None:
        height, width = frame.shape[:2]
        crops = [frame[: height // 2, : width // 4].copy() for _ in range(REID_BATCH)]
        for label, weights in (("reid original", config.reid_weights), ("reid export", reid_export)):
            embedder = OSNetEmbedder(str(weights), device, flip_augmentation=False)
            rows.append((label, weights, milliseconds_per_call(lambda: embedder.embed_crops(crops))))

    print(f"\n{'model':<18} {'ms/call':>8}  weights")
    for label, weights, milliseconds in rows:
        print(f"{label:<18} {milliseconds:>8.2f}  {weights}")
    for kind in ("detector", "reid"):
        timings = {label: milliseconds for label, _, milliseconds in rows if label.startswith(kind)}
        if len(timings) == 2:
            print(f"{kind} speed-up: {timings[f'{kind} original'] / timings[f'{kind} export']:.2f}x")


def main() -> None:
    args = parse_args()
    config = PipelineConfig.from_yaml(args.config) if Path(args.config).exists() else PipelineConfig()
    device = resolve_device(config.device)
    frame = read_frame(args.source)
    largest_side = max(frame.shape[:2]) if frame is not None else None
    image_size = inference_size(config, largest_side)

    detector_export = None if args.skip_detector else export_detector(config, args.format, image_size, args.quantize)
    reid_export = None if args.skip_reid else export_reid(config, args.format, "cpu" if device == "mps" else device)

    print("\nTo use the exports, set in your config:")
    if detector_export is not None:
        print(f"  detector_weights: {detector_export}")
    if reid_export is not None:
        print(f"  reid_weights: {reid_export}")
    if args.benchmark:
        if frame is None:
            frame = np.random.default_rng(0).integers(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        benchmark(config, detector_export, reid_export, frame, image_size, device)


if __name__ == "__main__":
    main()
