from collections import defaultdict, deque

import numpy as np

MAX_SAMPLES_PER_PAIR = 200
MIN_SPREAD_FRAMES = 5.0  # stops a few identical gaps from making the model infinitely confident
MAD_TO_STD = 1.4826


class CameraTopology:
    """Learns how long people take to move between each ordered pair of cameras.

    Each confirmed link of a new track to an existing identity records the gap between the
    identity's last sighting (in camera A) and the track's first frame (in camera B); the gap is
    negative when the two views overlap. Once a pair has enough samples, a candidate link whose
    gap is typical earns a small bonus and an implausible gap a matching penalty.
    """

    def __init__(self, min_transitions: int, weight: float):
        self.min_transitions = min_transitions
        self.weight = weight
        self.gaps: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=MAX_SAMPLES_PER_PAIR))

    def record(self, from_camera: int, to_camera: int, gap_frames: float) -> None:
        self.gaps[(from_camera, to_camera)].append(float(gap_frames))

    def _robust_statistics(self, from_camera: int, to_camera: int) -> tuple[float, float] | None:
        samples = self.gaps.get((from_camera, to_camera))
        if samples is None or len(samples) < self.min_transitions:
            return None
        values = np.asarray(samples)
        median = float(np.median(values))
        # Median absolute deviation: a few wrong links cannot drag the estimate far
        spread = max(MAD_TO_STD * float(np.median(np.abs(values - median))), MIN_SPREAD_FRAMES)
        return median, spread

    def adjustment(self, from_camera: int, to_camera: int, gap_frames: float) -> float:
        statistics = self._robust_statistics(from_camera, to_camera)
        if statistics is None or self.weight == 0.0:
            return 0.0
        median, spread = statistics
        z_score = (gap_frames - median) / spread
        # +weight at the typical gap, 0 at ~1.2 spreads away, approaching -weight beyond
        return self.weight * (2.0 * np.exp(-0.5 * z_score**2) - 1.0)

    def summary(self, fps: float) -> dict[str, dict]:
        report = {}
        for (from_camera, to_camera), samples in sorted(self.gaps.items()):
            values = np.asarray(samples)
            report[f"{from_camera}->{to_camera}"] = {
                "links": len(values),
                "median_gap_seconds": round(float(np.median(values)) / fps, 2),
                "min_gap_seconds": round(float(values.min()) / fps, 2),
                "max_gap_seconds": round(float(values.max()) / fps, 2),
            }
        return report
