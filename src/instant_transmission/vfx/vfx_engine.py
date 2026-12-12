"""
Dragon Ball Z Instant Transmission VFX Engine.
Ultra-fast, crisp, minimalist teleportation: instantaneous snap disappearance/reappearance
with a few thin wind/speed streaks — no flashes, explosions, smoke, or heavy aura.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import cv2
import numpy as np

from instant_transmission.config import VFXConfig
from instant_transmission.core.gesture_detection import GestureResult
from instant_transmission.core.segmentation import SegmentationResult
from instant_transmission.vfx.particles import WindStreakSystem


class VFXPhase(str, Enum):
    IDLE = "IDLE"
    DISAPPEARANCE = "TELEPORT OUT"
    EMPTY_BACKGROUND = "EMPTY BACKGROUND"
    RETURN = "TELEPORT IN"


class VFXEngine:
    """Orchestrates the ultra-fast DBZ Instant Transmission VFX state machine."""

    def __init__(self, config: Optional[VFXConfig] = None) -> None:
        self.config = config or VFXConfig()
        self.particles = WindStreakSystem(max_streaks=self.config.max_streaks)
        self.phase: VFXPhase = VFXPhase.IDLE
        self.phase_time: float = 0.0
        self.effect_intensity: float = self.config.default_intensity
        self.disappear_speed: float = self.config.default_speed

        self._anchor_px: Optional[tuple[int, int]] = None
        self._out_emitted: bool = False
        self._in_emitted: bool = False

    @property
    def is_active_sequence(self) -> bool:
        return self.phase != VFXPhase.IDLE

    @property
    def is_person_hidden(self) -> bool:
        return self.phase == VFXPhase.EMPTY_BACKGROUND

    def trigger_teleport(self, anchor_px: Optional[tuple[int, int]] = None) -> None:
        """Trigger immediate Teleport Out."""
        if self.phase in (VFXPhase.DISAPPEARANCE, VFXPhase.EMPTY_BACKGROUND):
            return
        self.phase = VFXPhase.DISAPPEARANCE
        self.phase_time = 0.0
        self._anchor_px = anchor_px
        self._out_emitted = False

    def trigger_return(self) -> None:
        """Trigger immediate Teleport In."""
        if self.phase in (VFXPhase.EMPTY_BACKGROUND, VFXPhase.DISAPPEARANCE):
            self.phase = VFXPhase.RETURN
            self.phase_time = 0.0
            self._in_emitted = False

    def reset(self) -> None:
        self.phase = VFXPhase.IDLE
        self.phase_time = 0.0
        self._out_emitted = False
        self._in_emitted = False
        self.particles.clear()

    def _advance_phase(self, dt: float) -> None:
        self.phase_time += dt
        speed = max(0.35, self.disappear_speed)

        if self.phase == VFXPhase.DISAPPEARANCE:
            if self.phase_time >= self.config.disappearance_duration / speed:
                self.phase = VFXPhase.EMPTY_BACKGROUND
                self.phase_time = 0.0

        elif self.phase == VFXPhase.RETURN:
            if self.phase_time >= self.config.return_duration / speed:
                self.phase = VFXPhase.IDLE
                self.phase_time = 0.0

    @staticmethod
    def _horizontal_snap_silhouette(
        frame_bgr: np.ndarray,
        soft_mask: np.ndarray,
        bg_frame_bgr: np.ndarray,
        alpha: float,
        stretch_x: float,
    ) -> np.ndarray:
        """
        Composite the person with a subtle, crisp horizontal speed-snap/compress
        for the ~0.07s DBZ afterimage transition.
        """
        if alpha <= 0.01:
            return bg_frame_bgr.copy()
        if alpha >= 0.99 and abs(stretch_x - 1.0) < 0.01:
            return frame_bgr.copy()

        h, w = frame_bgr.shape[:2]
        if abs(stretch_x - 1.0) >= 0.02:
            # Subtle horizontal compression/stretch around center
            cx = w * 0.5
            m = np.float32([[stretch_x, 0.0, cx * (1.0 - stretch_x)], [0.0, 1.0, 0.0]])
            person_src = cv2.warpAffine(
                frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            mask_src = cv2.warpAffine(
                soft_mask, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
        else:
            person_src = frame_bgr
            mask_src = soft_mask

        comp_3 = np.clip(mask_src * alpha, 0.0, 1.0)[:, :, None]
        out = bg_frame_bgr.astype(np.float32) * (1.0 - comp_3) + person_src.astype(np.float32) * comp_3
        return np.clip(out, 0, 255).astype(np.uint8)

    def process(
        self,
        live_frame_bgr: np.ndarray,
        bg_frame_bgr: np.ndarray,
        seg: SegmentationResult,
        gesture: GestureResult,
        dt: float,
    ) -> np.ndarray:
        """Render the minimalist DBZ Instant Transmission effect."""
        h, w = live_frame_bgr.shape[:2]
        intensity = self.effect_intensity
        speed = max(0.35, self.disappear_speed)

        self.particles.update(dt)

        if self.phase == VFXPhase.IDLE:
            return self.particles.render(live_frame_bgr.copy(), intensity)

        self._advance_phase(dt)

        # TELEPORT OUT: near-instantaneous snap disappearance + wind streaks
        if self.phase == VFXPhase.DISAPPEARANCE:
            dur = max(0.08, self.config.disappearance_duration / speed)
            t = min(1.0, self.phase_time / dur)

            if not self._out_emitted:
                self.particles.emit_teleport_out(
                    seg.binary_mask, (h, w), intensity=intensity, speed_scale=speed
                )
                self._out_emitted = True

            # Vanish almost instantly in the first 30% (~0.07s) of the phase
            snap_t = min(1.0, t / 0.30)
            person_alpha = max(0.0, 1.0 - (snap_t * snap_t))
            stretch_x = 1.0 - 0.14 * snap_t

            out = self._horizontal_snap_silhouette(
                live_frame_bgr, seg.soft_mask, bg_frame_bgr, person_alpha, stretch_x
            )
            return self.particles.render(out, intensity)

        # EMPTY BACKGROUND: live updating room background
        if self.phase == VFXPhase.EMPTY_BACKGROUND:
            return self.particles.render(bg_frame_bgr.copy(), intensity)

        # TELEPORT IN: near-instantaneous snap appearance + minimal wind lines
        if self.phase == VFXPhase.RETURN:
            dur = max(0.08, self.config.return_duration / speed)
            t = min(1.0, self.phase_time / dur)

            if not self._in_emitted:
                self.particles.emit_teleport_in(
                    seg.binary_mask, (h, w), intensity=intensity, speed_scale=speed
                )
                self._in_emitted = True

            # Snap back in smoothly over the first 35% (~0.07s)
            snap_t = min(1.0, t / 0.35)
            ease = snap_t * (2.0 - snap_t)
            stretch_x = 1.12 - 0.12 * ease

            out = self._horizontal_snap_silhouette(
                live_frame_bgr, seg.soft_mask, bg_frame_bgr, ease, stretch_x
            )
            return self.particles.render(out, intensity)

        return live_frame_bgr.copy()
