import json
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from PersonReid.IdentityManager import FloorState
from PersonReid.Visualization import color_for_global_id

VELOCITY_ARROW_FRAMES = 25  # arrows show where each person will be in this many frames
UNCERTAINTY_SIGMAS = 2.0


class FloorPlan:
    """Projects detections onto a shared ground plane (metres) and renders a bird's-eye map.

    Calibration JSON:
        {"world_bounds_m": [x_min, y_min, x_max, y_max], "pixels_per_meter": 40,
         "cameras": {"0": {"homography": [[...], [...], [...]]}, ...}}
    Each homography maps image pixels to floor coordinates in metres.
    """

    def __init__(self, calibration_path: str | Path, trail_length: int = 50):
        calibration = json.loads(Path(calibration_path).read_text())
        self.homographies = {
            int(camera_id): np.asarray(camera["homography"], dtype=np.float64)
            for camera_id, camera in calibration["cameras"].items()
        }
        self.world_bounds = calibration.get("world_bounds_m", [0.0, 0.0, 10.0, 10.0])
        self.pixels_per_meter = calibration.get("pixels_per_meter", 40)
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        self.current_states: dict[int, FloorState] = {}

    def project(self, camera_id: int, boxes_xyxy: np.ndarray) -> np.ndarray | None:
        homography = self.homographies.get(camera_id)
        if homography is None:
            return None
        if len(boxes_xyxy) == 0:
            return np.empty((0, 2), dtype=np.float64)
        # The bottom-centre of a person box approximates where their feet touch the floor
        foot_points = np.stack([(boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2, boxes_xyxy[:, 3]], axis=1)
        return cv2.perspectiveTransform(foot_points.reshape(-1, 1, 2).astype(np.float64), homography).reshape(-1, 2)

    def update(self, states: dict[int, FloorState]) -> None:
        """Kalman-smoothed states (already fused across cameras) of the people seen this frame."""
        self.current_states = states
        for global_id, state in states.items():
            self.trails[global_id].append(state.position)

    def _to_canvas(self, world_xy: np.ndarray) -> tuple[int, int]:
        x_min, y_min = self.world_bounds[:2]
        return (
            int((world_xy[0] - x_min) * self.pixels_per_meter),
            int((world_xy[1] - y_min) * self.pixels_per_meter),
        )

    def _draw_uncertainty(self, canvas: np.ndarray, state: FloorState, color: tuple[int, int, int]) -> None:
        eigenvalues, eigenvectors = np.linalg.eigh(state.covariance)
        axes = UNCERTAINTY_SIGMAS * np.sqrt(np.clip(eigenvalues, 0, None)) * self.pixels_per_meter
        angle = float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])))
        cv2.ellipse(canvas, self._to_canvas(state.position), (max(1, int(axes[1])), max(1, int(axes[0]))),
                    angle, 0, 360, color, 1, cv2.LINE_AA)

    def render(self) -> np.ndarray:
        x_min, y_min, x_max, y_max = self.world_bounds
        width = int((x_max - x_min) * self.pixels_per_meter)
        height = int((y_max - y_min) * self.pixels_per_meter)
        canvas = np.full((height, width, 3), 30, dtype=np.uint8)
        for meter in range(int(np.ceil(x_max - x_min)) + 1):
            x = meter * self.pixels_per_meter
            cv2.line(canvas, (x, 0), (x, height), (60, 60, 60), 1)
        for meter in range(int(np.ceil(y_max - y_min)) + 1):
            y = meter * self.pixels_per_meter
            cv2.line(canvas, (0, y), (width, y), (60, 60, 60), 1)

        for global_id, trail in self.trails.items():
            if len(trail) > 1:
                points = np.array([self._to_canvas(point) for point in trail], dtype=np.int32)
                cv2.polylines(canvas, [points], False, color_for_global_id(global_id), 2, cv2.LINE_AA)
        for global_id, state in self.current_states.items():
            color = color_for_global_id(global_id)
            center = self._to_canvas(state.position)
            self._draw_uncertainty(canvas, state, color)
            cv2.arrowedLine(canvas, center, self._to_canvas(state.position + VELOCITY_ARROW_FRAMES * state.velocity),
                            color, 2, cv2.LINE_AA, tipLength=0.3)
            cv2.circle(canvas, center, 7, color, -1, cv2.LINE_AA)
            cv2.putText(canvas, str(global_id), (center[0] + 9, center[1] - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "FLOOR PLAN", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return canvas
