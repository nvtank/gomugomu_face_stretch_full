from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp

from .config import Config

Point = Tuple[int, int]


class VisionDetectors:
    """Wrap MediaPipe FaceMesh and Hands into a small, easy API."""

    def __init__(self, config: Config):
        self.config = config
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=config.face_detection_confidence,
            min_tracking_confidence=config.face_tracking_confidence,
        )
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=config.hand_detection_confidence,
            min_tracking_confidence=config.hand_tracking_confidence,
        )

    @staticmethod
    def _to_pixel(landmark, width: int, height: int) -> Point:
        return int(landmark.x * width), int(landmark.y * height)

    def detect(self, frame_bgr) -> Tuple[Dict[str, Point], Optional[dict]]:
        """Return face anchors and hand information for one BGR frame."""
        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        face_result = self.face_mesh.process(frame_rgb)
        hand_result = self.hands.process(frame_rgb)

        face_points: Dict[str, Point] = {}
        if face_result.multi_face_landmarks:
            face_landmarks = face_result.multi_face_landmarks[0].landmark
            for name, index in self.config.face_anchors.items():
                face_points[name] = self._to_pixel(face_landmarks[index], width, height)

        hand_info = None
        if hand_result.multi_hand_landmarks:
            hand_landmarks = hand_result.multi_hand_landmarks[0].landmark
            points = {
                i: self._to_pixel(hand_landmarks[i], width, height)
                for i in range(len(hand_landmarks))
            }
            hand_info = {
                "points": points,
                "thumb_tip": points[4],
                "index_tip": points[8],
                "wrist": points[0],
            }

        return face_points, hand_info

    def close(self):
        self.face_mesh.close()
        self.hands.close()
