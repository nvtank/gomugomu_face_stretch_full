import math
import time
from typing import Tuple

Point = Tuple[int, int]


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp_point(a: Point, b: Point, t: float) -> Point:
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
    )


def smooth_point(old_point: Point | None, new_point: Point, alpha: float = 0.35) -> Point:
    if old_point is None:
        return new_point

    return (
        int(old_point[0] * (1.0 - alpha) + new_point[0] * alpha),
        int(old_point[1] * (1.0 - alpha) + new_point[1] * alpha),
    )


def ease_out_back(t: float, overshoot: float = 1.65) -> float:
    """Back easing: goes past the target a little, then settles."""
    t = clamp(t, 0.0, 1.0) - 1.0
    c1 = overshoot
    c3 = c1 + 1.0
    return 1.0 + c3 * t * t * t + c1 * t * t


def spring_back(t: float, damping: float = 5.0, frequency: float = 9.5) -> float:
    """Elastic easing for snap-back motion."""
    t = clamp(t, 0.0, 1.0)
    return 1.0 - math.exp(-damping * t) * math.cos(frequency * t)


class FPSCounter:
    def __init__(self):
        self.last_time = time.time()
        self.fps = 0.0

    def update(self) -> float:
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            instant = 1.0 / dt
            self.fps = self.fps * 0.85 + instant * 0.15 if self.fps else instant
        return self.fps
