from typing import Optional, Tuple

from .utils import distance

Point = Tuple[int, int]


class PinchGesture:
    """Detect thumb-index pinch with hysteresis to avoid flickering."""

    def __init__(self, start_px: int, release_px: int):
        self.start_px = start_px
        self.release_px = release_px
        self.active = False
        self.distance_px = 9999.0
        self.point: Optional[Point] = None

    def update(self, hand_info: Optional[dict]) -> Tuple[bool, Optional[Point], float]:
        if hand_info is None:
            self.active = False
            self.point = None
            self.distance_px = 9999.0
            return self.active, self.point, self.distance_px

        thumb = hand_info["thumb_tip"]
        index = hand_info["index_tip"]
        self.distance_px = distance(thumb, index)
        self.point = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)

        if not self.active and self.distance_px < self.start_px:
            self.active = True
        elif self.active and self.distance_px > self.release_px:
            self.active = False

        return self.active, self.point, self.distance_px
