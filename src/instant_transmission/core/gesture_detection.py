"""
Instant Transmission gesture recognition using MediaPipe HandLandmarker and PoseLandmarker.
Includes scale-invariant finger geometry, forehead localization, landmark smoothing,
and hysteresis-based hold detection to prevent false positives.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from instant_transmission.config import GestureConfig


@dataclass
class GestureResult:
    detected: bool = False
    triggered: bool = False
    hold_progress: float = 0.0
    hand_label: str = ""
    status_text: str = "IDLE — RAISE 2 FINGERS TO FOREHEAD"
    fingertips_px: Optional[tuple[int, int]] = None
    hand_center_px: Optional[tuple[int, int]] = None
    forehead_px: Optional[tuple[int, int]] = None
    forehead_radius_px: int = 45
    hand_landmarks_px: list[list[tuple[int, int]]] = field(default_factory=list)
    pose_landmarks_px: list[tuple[int, int]] = field(default_factory=list)
    fingers_valid: bool = False
    near_forehead: bool = False


class GestureDetector:
    """Detects Goku's Instant Transmission gesture (index + middle fingers held at forehead)."""

    def __init__(
        self,
        hand_model_path: Path,
        pose_model_path: Path,
        config: Optional[GestureConfig] = None,
    ) -> None:
        self.config = config or GestureConfig()

        hand_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self.config.min_hand_confidence,
            min_hand_presence_confidence=self.config.min_hand_confidence,
            min_tracking_confidence=self.config.min_hand_confidence,
        )
        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)

        pose_opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.config.min_pose_confidence,
            min_pose_presence_confidence=self.config.min_pose_confidence,
            min_tracking_confidence=self.config.min_pose_confidence,
            output_segmentation_masks=False,
        )
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)

        self._last_ts_ms: int = 0
        self._hold_time: float = 0.0
        self._miss_time: float = 0.0
        self._cooldown_until: float = 0.0

        # EMA-smoothed anchor points to eliminate VFX jitter
        self._smooth_tip: Optional[tuple[float, float]] = None
        self._smooth_forehead: Optional[tuple[float, float]] = None

    def reset_hold(self) -> None:
        self._hold_time = 0.0
        self._miss_time = 0.0

    def set_cooldown(self) -> None:
        self._cooldown_until = time.perf_counter() + self.config.cooldown_sec
        self.reset_hold()

    @staticmethod
    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @classmethod
    def _angle_deg(
        cls,
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> float:
        v1 = (a[0] - b[0], a[1] - b[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        return math.degrees(math.acos(cos_a))

    def _is_instant_transmission_hand(
        self, pts: list[tuple[float, float]]
    ) -> tuple[bool, tuple[float, float], tuple[float, float]]:
        """
        Check if 21-point hand landmarks match index+middle extended together,
        ring+pinky curled, and thumb not widely splayed.
        Returns (is_valid, fingertips_midpoint_px, hand_center_px).
        """
        wrist = pts[0]
        palm_size = max(self._dist(wrist, pts[9]), 12.0)

        def is_extended(mcp: int, pip: int, tip: int) -> bool:
            d_wt = self._dist(wrist, pts[tip])
            d_wp = self._dist(wrist, pts[pip])
            d_mt = self._dist(pts[mcp], pts[tip])
            d_mp = self._dist(pts[mcp], pts[pip])
            ang = self._angle_deg(pts[mcp], pts[pip], pts[tip])
            return (d_wt > d_wp * 1.08) and (d_mt > d_mp * 1.25) and (ang > 122.0)

        def is_curled(mcp: int, pip: int, tip: int) -> bool:
            d_wt = self._dist(wrist, pts[tip])
            d_wp = self._dist(wrist, pts[pip])
            d_mt = self._dist(pts[mcp], pts[tip])
            d_mp = self._dist(pts[mcp], pts[pip])
            ang = self._angle_deg(pts[mcp], pts[pip], pts[tip])
            return (d_wt < d_wp * 1.15) or (d_mt < d_mp * 1.35) or (ang < 115.0)

        index_ok = is_extended(5, 6, 8)
        middle_ok = is_extended(9, 10, 12)
        ring_curled = is_curled(13, 14, 16)
        pinky_curled = is_curled(17, 18, 20)

        # Index and middle fingertips must be close together (classic 2-finger salute)
        tip_gap = self._dist(pts[8], pts[12])
        fingers_together = tip_gap < palm_size * 0.68

        # Prevent open 3-finger / splayed-thumb waves: thumb tip shouldn't be far from palm
        thumb_spread = self._dist(pts[4], pts[5])
        thumb_ok = thumb_spread < palm_size * 0.95

        # Fingers should point generally upward relative to wrist (not hanging down)
        tip_mid = ((pts[8][0] + pts[12][0]) * 0.5, (pts[8][1] + pts[12][1]) * 0.5)
        pointing_up = tip_mid[1] < wrist[1] + palm_size * 0.25

        hand_center = (
            (pts[0][0] + pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 5.0,
            (pts[0][1] + pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 5.0,
        )

        valid = (
            index_ok
            and middle_ok
            and ring_curled
            and pinky_curled
            and fingers_together
            and thumb_ok
            and pointing_up
        )
        return valid, tip_mid, hand_center

    def _estimate_forehead(
        self, pose_lms, width: int, height: int
    ) -> tuple[Optional[tuple[int, int]], int, float, list[tuple[int, int]]]:
        """Compute forehead center, target radius, and eye_mid_y in pixel coordinates."""
        if not pose_lms:
            self._smooth_forehead = None
            return None, 45, 0.0, []

        pts_px = [(int(lm.x * width), int(lm.y * height)) for lm in pose_lms]
        nose = pose_lms[0]
        l_eye = pose_lms[2]
        r_eye = pose_lms[5]
        l_ear = pose_lms[7]
        r_ear = pose_lms[8]

        if min(l_eye.visibility, r_eye.visibility) < 0.35:
            self._smooth_forehead = None
            return None, 45, 0.0, pts_px

        eye_mid_x = (l_eye.x + r_eye.x) * 0.5 * width
        eye_mid_y = (l_eye.y + r_eye.y) * 0.5 * height
        eye_dist = math.hypot((l_eye.x - r_eye.x) * width, (l_eye.y - r_eye.y) * height)

        if min(l_ear.visibility, r_ear.visibility) > 0.4:
            head_w = math.hypot((l_ear.x - r_ear.x) * width, (l_ear.y - r_ear.y) * height)
        else:
            head_w = max(eye_dist * 2.4, 60.0)

        if nose.visibility > 0.35:
            up_x = eye_mid_x - nose.x * width
            up_y = eye_mid_y - nose.y * height
            up_len = math.hypot(up_x, up_y)
            if up_len > 4.0:
                fh_x = eye_mid_x + up_x * 0.95
                fh_y = eye_mid_y + up_y * 0.95
            else:
                fh_x = eye_mid_x
                fh_y = eye_mid_y - head_w * 0.32
        else:
            fh_x = eye_mid_x
            fh_y = eye_mid_y - head_w * 0.32

        # Smooth forehead coordinates to avoid jitter
        if self._smooth_forehead is None:
            self._smooth_forehead = (fh_x, fh_y)
        else:
            self._smooth_forehead = (
                self._smooth_forehead[0] * 0.55 + fh_x * 0.45,
                self._smooth_forehead[1] * 0.55 + fh_y * 0.45,
            )

        radius = int(max(36.0, min(160.0, head_w * 0.55 * self.config.forehead_radius_scale)))
        return (
            (int(self._smooth_forehead[0]), int(self._smooth_forehead[1])),
            radius,
            eye_mid_y + head_w * 0.25,
            pts_px,
        )

    def detect(
        self,
        mp_image: mp.Image,
        timestamp_ms: int,
        dt: float,
        allow_trigger: bool = True,
        target_size: Optional[tuple[int, int]] = None,
    ) -> GestureResult:
        """Run Hand + Pose inference and evaluate the Instant Transmission gesture."""
        ts = max(self._last_ts_ms + 1, int(timestamp_ms))
        self._last_ts_ms = ts

        width, height = target_size if target_size is not None else (mp_image.width, mp_image.height)

        hand_res = self._hand_landmarker.detect_for_video(mp_image, ts)
        pose_res = self._pose_landmarker.detect_for_video(mp_image, ts)

        pose_lms = pose_res.pose_landmarks[0] if pose_res.pose_landmarks else None
        forehead_px, forehead_radius, max_tip_y, pose_pts_px = self._estimate_forehead(
            pose_lms, width, height
        )

        result = GestureResult(
            forehead_px=forehead_px,
            forehead_radius_px=forehead_radius,
            pose_landmarks_px=pose_pts_px,
        )

        best_match = False
        best_fingers_only = False
        best_tip: Optional[tuple[float, float]] = None
        best_center: Optional[tuple[int, int]] = None
        best_label = ""

        if hand_res.hand_landmarks:
            for idx, hand_lms in enumerate(hand_res.hand_landmarks):
                pts_px = [(lm.x * width, lm.y * height) for lm in hand_lms]
                result.hand_landmarks_px.append([(int(x), int(y)) for x, y in pts_px])

                valid_pose, tip_mid, hand_center = self._is_instant_transmission_hand(pts_px)
                label = ""
                if hand_res.handedness and idx < len(hand_res.handedness):
                    label = hand_res.handedness[idx][0].category_name

                if valid_pose:
                    best_fingers_only = True
                    center_int = (int(hand_center[0]), int(hand_center[1]))

                    if forehead_px is not None:
                        d_fh = math.hypot(
                            tip_mid[0] - forehead_px[0], tip_mid[1] - forehead_px[1]
                        )
                        if d_fh <= forehead_radius and tip_mid[1] <= max_tip_y:
                            best_match = True
                            best_tip = tip_mid
                            best_center = center_int
                            best_label = label
                            break

                    if best_tip is None:
                        best_tip = tip_mid
                        best_center = center_int
                        best_label = label

        if best_tip is not None:
            if self._smooth_tip is None:
                self._smooth_tip = best_tip
            else:
                self._smooth_tip = (
                    self._smooth_tip[0] * 0.45 + best_tip[0] * 0.55,
                    self._smooth_tip[1] * 0.45 + best_tip[1] * 0.55,
                )
            result.fingertips_px = (int(self._smooth_tip[0]), int(self._smooth_tip[1]))
        else:
            self._smooth_tip = None

        result.fingers_valid = best_fingers_only
        result.near_forehead = best_match
        result.hand_center_px = best_center
        result.hand_label = best_label

        now = time.perf_counter()
        if not allow_trigger or now < self._cooldown_until:
            self.reset_hold()
            result.status_text = "COOLDOWN / SEQUENCE ACTIVE"
            return result

        if best_match:
            self._miss_time = 0.0
            self._hold_time += max(0.0, dt)
            progress = min(1.0, self._hold_time / self.config.hold_duration_sec)
            result.detected = True
            result.hold_progress = progress
            result.status_text = f"LOCKING KI ({best_label or 'HAND'}) {int(progress * 100)}%"
            if self._hold_time >= self.config.hold_duration_sec:
                result.triggered = True
                result.status_text = "INSTANT TRANSMISSION LOCKED!"
                self.set_cooldown()
        else:
            if self._hold_time > 0.0:
                self._miss_time += max(0.0, dt)
                if self._miss_time <= self.config.grace_period_sec:
                    progress = min(1.0, self._hold_time / self.config.hold_duration_sec)
                    result.hold_progress = progress
                    result.status_text = "STABILIZING GESTURE..."
                    return result
                # Smooth decay instead of abrupt drop
                self._hold_time = max(0.0, self._hold_time - dt * 2.5)
                if self._hold_time > 0.0:
                    result.hold_progress = min(1.0, self._hold_time / self.config.hold_duration_sec)
                    result.status_text = "RE-ACQUIRING FOREHEAD LOCK..."
                    return result

            self.reset_hold()
            if best_fingers_only and forehead_px is not None:
                result.status_text = "2 FINGERS DETECTED — MOVE TO FOREHEAD"
            elif forehead_px is None and best_fingers_only:
                result.status_text = "FACE/FOREHEAD NOT VISIBLE"
            else:
                result.status_text = "IDLE — RAISE 2 FINGERS TO FOREHEAD"

        return result

    def close(self) -> None:
        self._hand_landmarker.close()
        self._pose_landmarker.close()
