import time
from collections import defaultdict
from contextlib import contextmanager


class StageProfiler:
    """Accumulates wall-clock time per pipeline stage to show where each frame's budget goes."""

    def __init__(self):
        self.seconds: dict[str, float] = defaultdict(float)

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - start

    def milliseconds_per_frame(self, frames: int) -> dict[str, float]:
        return {name: round(1000.0 * total / max(frames, 1), 2) for name, total in self.seconds.items()}

    def format(self, frames: int) -> str:
        per_frame = self.milliseconds_per_frame(frames)
        total = sum(per_frame.values()) or 1.0
        return " | ".join(f"{name} {value:.1f}ms ({100 * value / total:.0f}%)" for name, value in per_frame.items())
