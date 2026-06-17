from dataclasses import dataclass


@dataclass
class Config:
    """All tunable values for the webcam effect."""

    camera_index: int = 0
    mirror: bool = True

    # MediaPipe detection confidence.
    face_detection_confidence: float = 0.55
    face_tracking_confidence: float = 0.55
    hand_detection_confidence: float = 0.55
    hand_tracking_confidence: float = 0.55

    # Pinch hysteresis in pixels.
    # The effect starts below pinch_start_px and releases above pinch_release_px.
    pinch_start_px: int = 38
    pinch_release_px: int = 58

    # User must pinch close to a face anchor to grab it.
    grab_radius_px: int = 95
    grab_radius_face_ratio: float = 0.22

    # Tracking smoothing.
    face_smoothing_alpha: float = 0.38
    anchor_smoothing_alpha: float = 0.28
    tip_smoothing_alpha: float = 0.20

    # Rubber tube rendering.
    max_stretch_px: int = 420
    rubber_base_width_px: int = 42
    rubber_tip_width_px: int = 8
    rubber_mid_bulge_px: int = 95
    rubber_alpha: float = 0.78
    stretch_texture_alpha: float = 0.92
    stretch_source_depth_px: int = 90
    stretch_source_width_px: int = 58
    stretch_mesh_rows: int = 18
    stretch_mesh_cols: int = 7
    show_stretch_mesh: bool = False

    # Snap-back animation.
    snap_duration_sec: float = 0.38
    snap_overshoot: float = 1.85

    # Local face deformation.
    enable_face_warp: bool = True
    warp_strength: float = 0.78
    warp_radius_px: int = 165
    warp_radius_face_ratio: float = 0.38
    max_warp_px: int = 155
    max_warp_face_ratio: float = 0.42

    # Visual toggles.
    debug: bool = True
    show_fps: bool = True

    # Landmarks from MediaPipe Face Mesh.
    # 234/454 = cheeks, 13/14 = lips, 152 = chin.
    face_anchors: dict = None

    def __post_init__(self):
        if self.face_anchors is None:
            self.face_anchors = {
                "left_cheek": 234,
                "right_cheek": 454,
                "upper_lip": 13,
                "lower_lip": 14,
                "chin": 152,
                "left_mouth": 61,
                "right_mouth": 291,
            }
