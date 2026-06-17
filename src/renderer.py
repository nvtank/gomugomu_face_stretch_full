from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .utils import clamp, distance

Point = Tuple[int, int]


class RubberRenderer:
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _blend_color(a, b, amount: float):
        return tuple(int(a[i] * (1.0 - amount) + b[i] * amount) for i in range(3))

    @staticmethod
    def _adjust_color(color, scale: float, shift: float = 0.0):
        return tuple(int(clamp(color[i] * scale + shift, 0, 255)) for i in range(3))

    @staticmethod
    def _sample_skin_color(frame, point: Point, radius: int = 14):
        h, w = frame.shape[:2]
        x1 = max(0, point[0] - radius)
        y1 = max(0, point[1] - radius)
        x2 = min(w, point[0] + radius + 1)
        y2 = min(h, point[1] + radius + 1)
        if x2 <= x1 or y2 <= y1:
            return (95, 145, 210)

        roi = frame[y1:y2, x1:x2].reshape(-1, 3)
        color = np.median(roi, axis=0)
        return tuple(int(c) for c in color)

    @staticmethod
    def _face_scale(face_width: Optional[float]) -> float:
        if not face_width:
            return 1.0
        return clamp(face_width / 360.0, 0.72, 1.55)

    @staticmethod
    def _bezier(p0, p1, p2, t: float):
        mt = 1.0 - t
        return mt * mt * p0 + 2.0 * mt * t * p1 + t * t * p2

    @staticmethod
    def _bezier_tangent(p0, p1, p2, t: float):
        return 2.0 * (1.0 - t) * (p1 - p0) + 2.0 * t * (p2 - p1)

    def _ribbon_widths(self, length: float, face_scale: float):
        shrink = 1.0 / (1.0 + length / self.config.max_stretch_px)
        base_w = max(18.0, (self.config.rubber_base_width_px * 1.25 * shrink + 14.0) * face_scale)
        tip_w = max(10.0, (self.config.rubber_tip_width_px * 1.8 * shrink + 8.0) * face_scale)
        return base_w, tip_w

    def _build_ribbon_mesh(
        self,
        anchor: Point,
        tip: Point,
        face_width: Optional[float],
    ):
        length = distance(anchor, tip)
        if length < 5:
            return None

        p0 = np.array(anchor, dtype=np.float32)
        p2 = np.array(tip, dtype=np.float32)
        direction = (p2 - p0) / max(length, 1.0)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)

        face_scale = self._face_scale(face_width)
        bulge = min(self.config.rubber_mid_bulge_px * face_scale, length * 0.20)
        p1 = (p0 + p2) * 0.5 + normal * bulge

        rows = max(4, self.config.stretch_mesh_rows)
        cols = max(3, self.config.stretch_mesh_cols)
        base_w, tip_w = self._ribbon_widths(length, face_scale)

        dst = np.zeros((rows + 1, cols + 1, 2), dtype=np.float32)
        src = np.zeros_like(dst)
        centers = []
        left = []
        right = []
        highlight = []

        source_depth = min(self.config.stretch_source_depth_px * face_scale, max(42.0, length * 0.42))
        source_width = max(self.config.stretch_source_width_px * face_scale, base_w * 0.85)

        for r in range(rows + 1):
            t = r / rows
            center = self._bezier(p0, p1, p2, t)
            tangent = self._bezier_tangent(p0, p1, p2, t)
            tangent_len = float(np.linalg.norm(tangent))
            if tangent_len > 0:
                row_normal = np.array([-tangent[1], tangent[0]], dtype=np.float32) / tangent_len
            else:
                row_normal = normal

            width = (base_w + (tip_w - base_w) * t) * (1.0 + 0.18 * np.sin(np.pi * t))
            source_center = p0 - direction * (source_depth * t)
            source_row_width = source_width * (0.86 + 0.20 * np.sin(np.pi * t))

            centers.append(tuple(np.round(center).astype(int)))
            left.append(tuple(np.round(center + row_normal * width).astype(int)))
            right.append(tuple(np.round(center - row_normal * width).astype(int)))
            highlight.append(tuple(np.round(center + row_normal * width * 0.34).astype(int)))

            for c in range(cols + 1):
                u = (c / cols) * 2.0 - 1.0
                dst[r, c] = center + row_normal * width * u
                src[r, c] = source_center + normal * source_row_width * u

        polygon = np.array(left + right[::-1], dtype=np.int32)
        return {
            "src": src,
            "dst": dst,
            "polygon": polygon,
            "centerline": np.array(centers, dtype=np.int32),
            "highlight": np.array(highlight, dtype=np.int32),
            "face_scale": face_scale,
            "tip_width": int(tip_w),
            "base_width": int(base_w),
        }

    @staticmethod
    def _triangle_inside(rect, shape):
        x, y, w, h = rect
        frame_h, frame_w = shape[:2]
        return x >= 0 and y >= 0 and x + w <= frame_w and y + h <= frame_h and w > 0 and h > 0

    def _warp_triangle(self, source, canvas, src_tri, dst_tri):
        src_rect = cv2.boundingRect(np.float32([src_tri]))
        dst_rect = cv2.boundingRect(np.float32([dst_tri]))

        if not self._triangle_inside(src_rect, source.shape) or not self._triangle_inside(dst_rect, canvas.shape):
            return False

        sx, sy, sw, sh = src_rect
        dx, dy, dw, dh = dst_rect

        src_crop = source[sy : sy + sh, sx : sx + sw]
        src_local = np.float32(src_tri - np.array([sx, sy], dtype=np.float32))
        dst_local = np.float32(dst_tri - np.array([dx, dy], dtype=np.float32))

        matrix = cv2.getAffineTransform(src_local, dst_local)
        warped = cv2.warpAffine(
            src_crop,
            matrix,
            (dw, dh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )

        mask = np.zeros((dh, dw), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.round(dst_local)), 255, lineType=cv2.LINE_AA)
        mask_f = (mask.astype(np.float32) / 255.0)[..., None]

        roi = canvas[dy : dy + dh, dx : dx + dw].astype(np.float32)
        blended = warped.astype(np.float32) * mask_f + roi * (1.0 - mask_f)
        canvas[dy : dy + dh, dx : dx + dw] = blended.astype(np.uint8)
        return True

    def _draw_textured_ribbon(self, frame, source_frame, mesh, anchor: Point, tip: Point):
        texture_canvas = frame.copy()
        src = mesh["src"]
        dst = mesh["dst"]
        rows = src.shape[0] - 1
        cols = src.shape[1] - 1

        warped_any = False
        for r in range(rows):
            for c in range(cols):
                src_a = np.float32([src[r, c], src[r + 1, c], src[r + 1, c + 1]])
                dst_a = np.float32([dst[r, c], dst[r + 1, c], dst[r + 1, c + 1]])
                warped_any = self._warp_triangle(source_frame, texture_canvas, src_a, dst_a) or warped_any

                src_b = np.float32([src[r, c], src[r + 1, c + 1], src[r, c + 1]])
                dst_b = np.float32([dst[r, c], dst[r + 1, c + 1], dst[r, c + 1]])
                warped_any = self._warp_triangle(source_frame, texture_canvas, src_b, dst_b) or warped_any

        sampled = self._sample_skin_color(source_frame, anchor)
        skin_tone = self._blend_color(sampled, (95, 145, 210), 0.18)
        shadow = self._adjust_color(skin_tone, 0.38, -16)
        edge = self._adjust_color(skin_tone, 0.52, -6)
        highlight_color = self._blend_color(self._adjust_color(skin_tone, 1.22, 28), (255, 255, 255), 0.24)

        polygon = mesh["polygon"]
        shadow_polygon = polygon + np.array([3, 4], dtype=np.int32)
        shadow_overlay = frame.copy()
        cv2.fillPoly(shadow_overlay, [shadow_polygon], shadow, lineType=cv2.LINE_AA)
        cv2.addWeighted(shadow_overlay, 0.25, frame, 0.75, 0, dst=frame)

        if not warped_any:
            cv2.fillPoly(texture_canvas, [polygon], skin_tone, lineType=cv2.LINE_AA)

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255, lineType=cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, mesh["base_width"] * 0.08))
        alpha = (mask.astype(np.float32) / 255.0 * self.config.stretch_texture_alpha)[..., None]

        frame[:] = (
            texture_canvas.astype(np.float32) * alpha
            + frame.astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)

        face_scale = mesh["face_scale"]
        cv2.polylines(frame, [polygon], True, edge, max(1, int(2 * face_scale)), cv2.LINE_AA)
        cv2.polylines(frame, [mesh["highlight"]], False, highlight_color, max(1, int(mesh["tip_width"] * 0.36)), cv2.LINE_AA)

        tip_w = mesh["tip_width"]
        cv2.circle(frame, (tip[0] + 2, tip[1] + 3), tip_w + 4, shadow, -1, cv2.LINE_AA)
        cv2.circle(frame, tip, tip_w + 2, skin_tone, -1, cv2.LINE_AA)
        cv2.circle(frame, tip, max(2, tip_w // 3), highlight_color, -1, cv2.LINE_AA)

        anchor_radius = max(8, mesh["base_width"] // 2)
        cv2.circle(frame, anchor, anchor_radius, skin_tone, -1, cv2.LINE_AA)
        cv2.circle(frame, anchor, anchor_radius, edge, max(1, int(2 * face_scale)), cv2.LINE_AA)

    def _draw_mesh_overlay(self, frame, mesh):
        dst = mesh["dst"].astype(np.int32)
        rows, cols = dst.shape[:2]
        color = (0, 240, 255)
        for r in range(rows):
            cv2.polylines(frame, [np.ascontiguousarray(dst[r])], False, color, 1, cv2.LINE_AA)
        for c in range(cols):
            cv2.polylines(frame, [np.ascontiguousarray(dst[:, c])], False, color, 1, cv2.LINE_AA)
        for r in range(rows - 1):
            for c in range(cols - 1):
                cv2.line(frame, tuple(dst[r, c]), tuple(dst[r + 1, c + 1]), color, 1, cv2.LINE_AA)

    def draw_rubber(
        self,
        frame,
        anchor: Point,
        tip: Point,
        face_width: Optional[float] = None,
        source_frame=None,
        show_mesh: bool = False,
    ):
        source_frame = frame if source_frame is None else source_frame
        mesh = self._build_ribbon_mesh(anchor, tip, face_width)
        if mesh is None:
            return

        self._draw_textured_ribbon(frame, source_frame, mesh, anchor, tip)
        if show_mesh:
            self._draw_mesh_overlay(frame, mesh)

    def draw_debug(
        self,
        frame,
        face_points: Dict[str, Point],
        hand_info: Optional[dict],
        state: str,
        pinch_distance: float,
        anchor_name: Optional[str],
        fps: float,
        warp_enabled: bool,
    ):
        landmark_color = (255, 255, 0)
        for name, point in face_points.items():
            cv2.circle(frame, point, 4, landmark_color, -1, cv2.LINE_AA)

        if hand_info:
            pts = hand_info["points"]
            for idx in [4, 8, 0]:
                cv2.circle(frame, pts[idx], 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.line(frame, pts[4], pts[8], (255, 255, 255), 2, cv2.LINE_AA)

        text_lines = [
            f"state: {state}",
            f"pinch: {int(clamp(pinch_distance, 0, 9999))} px",
            f"anchor: {anchor_name or '-'}",
            f"warp: {'on' if warp_enabled else 'off'}",
            f"fps: {fps:.1f}",
            "keys: q/esc quit | d debug | m warp | space mirror | s screenshot",
        ]

        x, y = 18, 32
        for line in text_lines:
            cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
