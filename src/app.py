import os
import time
from typing import Dict, Optional, Tuple

import cv2

from .config import Config
from .detectors import VisionDetectors
from .gesture import PinchGesture
from .renderer import RubberRenderer
from .deformer import FaceDeformer
from .utils import FPSCounter, distance, lerp_point, smooth_point, spring_back

Point = Tuple[int, int]


class GumGumApp:
    def __init__(self, config: Config):
        self.config = config
        self.detectors = VisionDetectors(config)
        self.gesture = PinchGesture(config.pinch_start_px, config.pinch_release_px)
        self.renderer = RubberRenderer(config)
        self.deformer = FaceDeformer(config)
        self.fps_counter = FPSCounter()

        self.state = "idle"
        self.anchor: Optional[Point] = None
        self.tip: Optional[Point] = None
        self.snap_from: Optional[Point] = None
        self.snap_start = 0.0
        self.anchor_name: Optional[str] = None
        self.smoothed_face_points: Dict[str, Point] = {}
        self.screenshot_index = 1

    def _smooth_face_points(self, face_points):
        if not face_points:
            self.smoothed_face_points = {}
            return {}

        smoothed = {}
        for name, point in face_points.items():
            smoothed[name] = smooth_point(
                self.smoothed_face_points.get(name),
                point,
                self.config.face_smoothing_alpha,
            )
        self.smoothed_face_points = smoothed
        return smoothed

    def _face_width(self, face_points) -> Optional[float]:
        left = face_points.get("left_cheek") if face_points else None
        right = face_points.get("right_cheek") if face_points else None
        if not left or not right:
            return None
        return distance(left, right)

    def _grab_radius(self, face_points) -> float:
        face_width = self._face_width(face_points)
        if not face_width:
            return self.config.grab_radius_px
        return max(35.0, face_width * self.config.grab_radius_face_ratio)

    def _nearest_anchor(self, face_points, pinch_point):
        if not face_points or not pinch_point:
            return None, None, 9999.0
        name, point = min(face_points.items(), key=lambda item: distance(item[1], pinch_point))
        return name, point, distance(point, pinch_point)

    def _update_state(self, face_points, pinch_active: bool, pinch_point: Optional[Point]):
        if self.anchor_name and self.anchor_name in face_points:
            self.anchor = smooth_point(
                self.anchor,
                face_points[self.anchor_name],
                self.config.anchor_smoothing_alpha,
            )

        if self.state == "idle":
            if pinch_active and pinch_point and face_points:
                name, nearest, d = self._nearest_anchor(face_points, pinch_point)
                if nearest and d <= self._grab_radius(face_points):
                    self.anchor_name = name
                    self.anchor = nearest
                    self.tip = pinch_point
                    self.state = "stretching"

        elif self.state == "stretching":
            if pinch_active and pinch_point:
                self.tip = smooth_point(self.tip, pinch_point, self.config.tip_smoothing_alpha)
            else:
                self.snap_from = self.tip
                self.snap_start = time.time()
                self.state = "snapping"

        elif self.state == "snapping":
            if not self.anchor or not self.snap_from:
                self.state = "idle"
                return
            elapsed = time.time() - self.snap_start
            t = elapsed / self.config.snap_duration_sec
            if t >= 1.0:
                self.state = "idle"
                self.anchor = None
                self.tip = None
                self.snap_from = None
                self.anchor_name = None
            else:
                e = spring_back(t, frequency=5.8 * self.config.snap_overshoot)
                self.tip = lerp_point(self.snap_from, self.anchor, e)

    def _handle_key(self, key, frame):
        if key in [ord("q"), 27]:
            return False
        if key == ord("d"):
            self.config.debug = not self.config.debug
        elif key == ord("m"):
            self.config.enable_face_warp = not self.config.enable_face_warp
        elif key == ord(" "):
            self.config.mirror = not self.config.mirror
        elif key == ord("s"):
            os.makedirs("screenshots", exist_ok=True)
            path = os.path.join("screenshots", f"gumgum_{self.screenshot_index:03d}.png")
            cv2.imwrite(path, frame)
            print(f"Saved screenshot: {path}")
            self.screenshot_index += 1
        return True

    def run(self):
        cap = cv2.VideoCapture(self.config.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.config.camera_index}")

        print("Gum-Gum Face Stretch is running.")
        print("Keys: q/esc quit | d debug | m warp | space mirror | s screenshot")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Cannot read frame from camera.")
                    break

                if self.config.mirror:
                    frame = cv2.flip(frame, 1)

                raw_face_points, hand_info = self.detectors.detect(frame)
                face_points = self._smooth_face_points(raw_face_points)
                face_width = self._face_width(face_points)
                pinch_active, pinch_point, pinch_distance = self.gesture.update(hand_info)
                self._update_state(face_points, pinch_active, pinch_point)

                display = frame
                if self.state in ["stretching", "snapping"] and self.anchor and self.tip:
                    display = self.deformer.apply(display, self.anchor, self.tip, face_width)
                    self.renderer.draw_rubber(
                        display,
                        self.anchor,
                        self.tip,
                        face_width,
                        source_frame=frame,
                        show_mesh=self.config.debug and self.config.show_stretch_mesh,
                    )

                fps = self.fps_counter.update()
                if self.config.debug:
                    self.renderer.draw_debug(
                        display,
                        face_points,
                        hand_info,
                        self.state,
                        pinch_distance,
                        self.anchor_name,
                        fps,
                        self.config.enable_face_warp,
                    )

                cv2.imshow("Gum-Gum Face Stretch", display)
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    should_continue = self._handle_key(key, display)
                    if not should_continue:
                        break
        finally:
            cap.release()
            self.detectors.close()
            cv2.destroyAllWindows()
