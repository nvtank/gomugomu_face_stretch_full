from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .utils import distance

Point = Tuple[int, int]


class FaceDeformer:
    """Local directional elastic face warp."""

    def __init__(self, config: Config):
        self.config = config

    def _scaled_value(self, default_px: float, face_width: Optional[float], ratio: float) -> float:
        if not face_width:
            return default_px
        return max(48.0, face_width * ratio)

    def apply(self, frame, anchor: Point, tip: Point, face_width: Optional[float] = None):
        if not self.config.enable_face_warp:
            return frame

        h, w = frame.shape[:2]
        vx = tip[0] - anchor[0]
        vy = tip[1] - anchor[1]
        stretch = distance(anchor, tip)

        if stretch < 8:
            return frame

        direction_x = vx / max(stretch, 1.0)
        direction_y = vy / max(stretch, 1.0)

        max_warp = self._scaled_value(self.config.max_warp_px, face_width, self.config.max_warp_face_ratio)
        limited = min(stretch, max_warp)
        pull_x = direction_x * limited * self.config.warp_strength
        pull_y = direction_y * limited * self.config.warp_strength

        base_radius = self._scaled_value(
            self.config.warp_radius_px,
            face_width,
            self.config.warp_radius_face_ratio,
        )
        radius_x = int(base_radius + min(base_radius * 0.5, stretch * 0.35))
        radius_y = int(base_radius * 0.72 + min(base_radius * 0.35, stretch * 0.22))

        x1 = max(0, anchor[0] - radius_x)
        y1 = max(0, anchor[1] - radius_y)
        x2 = min(w, anchor[0] + radius_x)
        y2 = min(h, anchor[1] + radius_y)

        if x2 <= x1 or y2 <= y1:
            return frame

        roi = frame[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]

        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        local_x = xx + x1
        local_y = yy + y1

        dx = local_x - anchor[0]
        dy = local_y - anchor[1]

        along = dx * direction_x + dy * direction_y
        perpendicular = -dx * direction_y + dy * direction_x

        norm_along = along / max(radius_x, 1)
        norm_perp = perpendicular / max(radius_y, 1)
        ellipse_dist = norm_along * norm_along + norm_perp * norm_perp

        weight = np.clip(1.0 - ellipse_dist, 0.0, 1.0)
        weight = weight * weight * (3.0 - 2.0 * weight)

        forward_boost = np.clip((norm_along + 1.0) * 0.5, 0.0, 1.0)
        root_hold = np.clip(1.0 - np.maximum(0.0, -norm_along) * 0.35, 0.72, 1.0)
        weight = weight * (0.72 + 0.38 * forward_boost) * root_hold

        side_shear = np.clip(norm_perp, -1.0, 1.0) * limited * 0.035 * weight
        map_x = xx - pull_x * weight + direction_y * side_shear
        map_y = yy - pull_y * weight - direction_x * side_shear

        warped = cv2.remap(
            roi,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )

        alpha = np.clip(weight, 0.0, 1.0).astype(np.float32)
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=max(2.0, radius_x * 0.04))
        alpha = alpha[..., None]

        blended = (
            warped.astype(np.float32) * alpha
            + roi.astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)

        output = frame.copy()
        output[y1:y2, x1:x2] = blended
        return output
