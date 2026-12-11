"""
5-Phase Cinematic Instant Transmission VFX Engine.
"""

from __future__ import annotations

import math
import random
from enum import Enum
from typing import Optional

import cv2
import numpy as np

from instant_transmission.config import VFXConfig
from instant_transmission.core.gesture_detection import GestureResult
from instant_transmission.core.segmentation import SegmentationResult
from instant_transmission.vfx.particles import ParticleSystem


class VFXPhase(str, Enum):
    IDLE = "IDLE"
    CHARGING = "PHASE 1 — CHARGING"
    ACTIVATION = "PHASE 2 — ACTIVATION"
    DISAPPEARANCE = "PHASE 3 — DISAPPEARANCE"
    EMPTY_BACKGROUND = "PHASE 4 — EMPTY BACKGROUND"
    RETURN = "PHASE 5 — RETURN"


class VFXEngine:
    """Orchestrates the 5-phase Instant Transmission visual effects pipeline."""

    def __init__(self, config: Optional[VFXConfig] = None) -> None:
        self.config = config or VFXConfig()
        self.particles = ParticleSystem(max_particles=self.config.max_particles)
        self.phase: VFXPhase = VFXPhase.IDLE
        self.phase_time: float = 0.0
        self.effect_intensity: float = self.config.default_intensity
        self.disappear_speed: float = self.config.default_speed

        self._anchor_px: Optional[tuple[int, int]] = None
        self._echo_frame: Optional[np.ndarray] = None
        self._noise_pattern: Optional[np.ndarray] = None
        self._rng = random.Random(42)

    @property
    def is_active_sequence(self) -> bool:
        return self.phase != VFXPhase.IDLE

    @property
    def is_person_hidden(self) -> bool:
        return self.phase == VFXPhase.EMPTY_BACKGROUND

    def trigger_teleport(self, anchor_px: Optional[tuple[int, int]] = None) -> None:
        """Start the Instant Transmission sequence from Phase 1."""
        if self.phase in (
            VFXPhase.CHARGING,
            VFXPhase.ACTIVATION,
            VFXPhase.DISAPPEARANCE,
            VFXPhase.EMPTY_BACKGROUND,
        ):
            return
        self.phase = VFXPhase.CHARGING
        self.phase_time = 0.0
        self._anchor_px = anchor_px

    def trigger_return(self) -> None:
        """Start Phase 5 (Return) if currently disappeared or disappearing."""
        if self.phase in (VFXPhase.EMPTY_BACKGROUND, VFXPhase.DISAPPEARANCE):
            self.phase = VFXPhase.RETURN
            self.phase_time = 0.0

    def reset(self) -> None:
        self.phase = VFXPhase.IDLE
        self.phase_time = 0.0
        self.particles.clear()
        self._echo_frame = None

    def _ensure_noise_pattern(self, h: int, w: int) -> np.ndarray:
        if self._noise_pattern is None or self._noise_pattern.shape != (h, w):
            small = np.random.default_rng(1337).uniform(0.0, 1.0, (max(16, h // 6), max(16, w // 6))).astype(np.float32)
            self._noise_pattern = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._noise_pattern

    def _draw_lightning_arc(
        self,
        canvas: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        displace: float = 22.0,
        thickness: int = 2,
    ) -> None:
        """Draw a jagged electric-cyan/white lightning bolt with glow."""
        pts = [p1]
        steps = 6
        dx = (p2[0] - p1[0]) / steps
        dy = (p2[1] - p1[1]) / steps
        for i in range(1, steps):
            jx = int(p1[0] + dx * i + self._rng.uniform(-displace, displace))
            jy = int(p1[1] + dy * i + self._rng.uniform(-displace, displace))
            pts.append((jx, jy))
        pts.append(p2)

        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [arr], False, (255, 190, 20), thickness + 3, cv2.LINE_AA)
        cv2.polylines(canvas, [arr], False, (255, 250, 220), thickness, cv2.LINE_AA)

    @staticmethod
    def _apply_air_distortion(
        frame: np.ndarray,
        center: tuple[int, int],
        radius: int,
        strength: float,
        phase_rad: float,
    ) -> np.ndarray:
        """Apply a fast localized radial air-distortion warp around `center`."""
        h, w = frame.shape[:2]
        cx, cy = center
        x0 = max(0, cx - radius)
        y0 = max(0, cy - radius)
        x1 = min(w, cx + radius)
        y1 = min(h, cy + radius)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return frame

        roi = frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        dx = xx - (cx - x0)
        dy = yy - (cy - y0)
        dist = np.hypot(dx, dy) + 1e-4
        falloff = np.clip(1.0 - dist / float(radius), 0.0, 1.0) ** 2
        ripple = np.sin(dist * 0.22 - phase_rad) * strength * falloff

        map_x = xx + (dx / dist) * ripple
        map_y = yy + (dy / dist) * ripple
        warped = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = frame.copy()
        out[y0:y1, x0:x1] = warped
        return out

    @staticmethod
    def _apply_chromatic_aberration(frame: np.ndarray, shift_px: int) -> np.ndarray:
        """Apply horizontal/radial RGB channel separation."""
        if shift_px <= 0:
            return frame
        b, g, r = cv2.split(frame)
        h, w = frame.shape[:2]
        m_left = np.float32([[1, 0, -shift_px], [0, 1, 0]])
        m_right = np.float32([[1, 0, shift_px], [0, 1, 0]])
        r_shifted = cv2.warpAffine(r, m_right, (w, h), borderMode=cv2.BORDER_REFLECT)
        b_shifted = cv2.warpAffine(b, m_left, (w, h), borderMode=cv2.BORDER_REFLECT)
        return cv2.merge((b_shifted, g, r_shifted))

    @staticmethod
    def _add_radial_glow(
        canvas: np.ndarray,
        center: tuple[int, int],
        radius: int,
        color_bgr: tuple[int, int, int],
        alpha: float,
    ) -> np.ndarray:
        if alpha <= 0.01 or radius <= 2:
            return canvas
        h, w = canvas.shape[:2]
        sw, sh = max(32, w // 4), max(24, h // 4)
        overlay = np.zeros((sh, sw, 3), dtype=np.uint8)
        sc = (max(0, min(sw - 1, center[0] // 4)), max(0, min(sh - 1, center[1] // 4)))
        sr = max(2, radius // 4)
        cv2.circle(overlay, sc, sr, color_bgr, -1, cv2.LINE_AA)
        k = max(7, (sr // 2) | 1)
        overlay = cv2.GaussianBlur(overlay, (k, k), 0)
        overlay_full = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(canvas, 1.0, overlay_full, min(1.5, alpha), 0)

    @staticmethod
    def _add_anamorphic_flare(
        canvas: np.ndarray,
        center: tuple[int, int],
        width_px: int,
        thickness_px: int,
        alpha: float,
    ) -> np.ndarray:
        """Draw a sharp anime-style horizontal anamorphic cyan-white lens flare."""
        if alpha <= 0.02 or width_px <= 4:
            return canvas
        h, w = canvas.shape[:2]
        cx, cy = center
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        x0 = max(0, cx - width_px)
        x1 = min(w - 1, cx + width_px)
        cv2.line(overlay, (x0, cy), (x1, cy), (255, 220, 60), max(2, thickness_px * 2), cv2.LINE_AA)
        cv2.line(
            overlay,
            (max(0, cx - width_px // 2), cy),
            (min(w - 1, cx + width_px // 2), cy),
            (255, 255, 255),
            max(1, thickness_px),
            cv2.LINE_AA,
        )
        overlay = cv2.GaussianBlur(overlay, (31, 9), 0)
        return cv2.addWeighted(canvas, 1.0, overlay, min(1.5, alpha), 0)

    def _draw_anime_speed_lines(
        self,
        canvas: np.ndarray,
        center: tuple[int, int],
        inner_r: int,
        outer_r: int,
        count: int,
        alpha: float,
    ) -> np.ndarray:
        """Draw crisp radial energy streaks bursting from `center`."""
        if alpha <= 0.02:
            return canvas
        h, w = canvas.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        cx, cy = center
        for _ in range(count):
            ang = self._rng.uniform(0.0, 2.0 * math.pi)
            r1 = inner_r + self._rng.uniform(0.0, 35.0)
            r2 = outer_r + self._rng.uniform(0.0, 90.0)
            p1 = (int(cx + math.cos(ang) * r1), int(cy + math.sin(ang) * r1))
            p2 = (int(cx + math.cos(ang) * r2), int(cy + math.sin(ang) * r2))
            cv2.line(overlay, p1, p2, (255, 235, 140), self._rng.choice([1, 2]), cv2.LINE_AA)
        return cv2.addWeighted(canvas, 1.0, overlay, min(1.2, alpha), 0)

    def _advance_phase(
        self,
        dt: float,
        seg: SegmentationResult,
        frame_shape: tuple[int, int],
    ) -> None:
        self.phase_time += dt
        speed = max(0.35, self.disappear_speed)

        if self.phase == VFXPhase.CHARGING:
            if self.phase_time >= self.config.charging_duration / speed:
                self.phase = VFXPhase.ACTIVATION
                self.phase_time = 0.0

        elif self.phase == VFXPhase.ACTIVATION:
            if self.phase_time >= self.config.activation_duration / speed:
                self.phase = VFXPhase.DISAPPEARANCE
                self.phase_time = 0.0
                self.particles.emit_silhouette_burst(
                    seg.binary_mask,
                    count=750,
                    intensity=self.effect_intensity,
                    speed_scale=speed,
                )

        elif self.phase == VFXPhase.DISAPPEARANCE:
            if self.phase_time >= self.config.disappearance_duration / speed:
                self.phase = VFXPhase.EMPTY_BACKGROUND
                self.phase_time = 0.0

        elif self.phase == VFXPhase.RETURN:
            if self.phase_time >= self.config.return_duration / speed:
                self.phase = VFXPhase.IDLE
                self.phase_time = 0.0
                self._echo_frame = None

    def process(
        self,
        live_frame_bgr: np.ndarray,
        bg_frame_bgr: np.ndarray,
        seg: SegmentationResult,
        gesture: GestureResult,
        dt: float,
    ) -> np.ndarray:
        """Render the current VFX phase onto the frame and return the composited BGR image."""
        h, w = live_frame_bgr.shape[:2]
        intensity = self.effect_intensity
        speed = max(0.35, self.disappear_speed)

        # Determine anchor point (fingertips/forehead if visible, else last known or upper center)
        anchor = (
            gesture.fingertips_px
            or gesture.forehead_px
            or self._anchor_px
            or (w // 2, int(h * 0.28))
        )
        self._anchor_px = anchor

        # Update particle physics
        self.particles.update(dt)

        # IDLE: show live camera + subtle ki spark feedback while holding gesture
        if self.phase == VFXPhase.IDLE:
            out = live_frame_bgr.copy()
            if gesture.hold_progress > 0.05 and gesture.fingertips_px is not None:
                p = gesture.hold_progress
                out = self._add_radial_glow(
                    out, gesture.fingertips_px, int(22 + 25 * p), (255, 210, 40), 0.45 * p * intensity
                )
                if self._rng.random() < 0.7:
                    self.particles.emit_hand_charge(
                        gesture.fingertips_px, radius=28.0, count=6, intensity=intensity * p
                    )
            return self.particles.render(out, intensity)

        # Advance state machine
        self._advance_phase(dt, seg, (h, w))

        # PHASE 1 — CHARGING
        if self.phase == VFXPhase.CHARGING:
            dur = max(0.1, self.config.charging_duration / speed)
            t = min(1.0, self.phase_time / dur)
            out = live_frame_bgr.copy()

            # Air distortion around hand/forehead
            out = self._apply_air_distortion(
                out, anchor, radius=int(75 + 45 * t), strength=6.5 * t * intensity, phase_rad=self.phase_time * 18.0
            )

            # Electric blue fingertip glow + anamorphic sparkle
            out = self._add_radial_glow(out, anchor, int(35 + 55 * t), (255, 200, 20), (0.5 + 0.6 * t) * intensity)
            out = self._add_radial_glow(out, anchor, int(14 + 18 * t), (255, 255, 240), 0.7 * intensity)
            out = self._add_anamorphic_flare(out, anchor, int(45 + 110 * t), 2, 0.55 * t * intensity)

            # Subtle rising ki aura around the body silhouette as charge builds
            if t > 0.25:
                ki_a = (t - 0.25) / 0.75 * 0.45 * intensity
                rim_b = np.clip(seg.edge_mask * ki_a, 0.0, 1.0)[:, :, None]
                ki_col = np.array([[[255.0, 210.0, 40.0]]], dtype=np.float32)
                out = np.clip(out.astype(np.float32) + ki_col * rim_b, 0, 255).astype(np.uint8)

            # Pulsing concentric energy rings
            for r_idx in range(3):
                ring_phase = (self.phase_time * 2.6 + r_idx * 0.33) % 1.0
                ring_r = int(18 + ring_phase * (95 + 40 * t))
                ring_alpha = (1.0 - ring_phase) * 0.8
                if ring_alpha > 0.05:
                    col = (int(255 * ring_alpha), int(220 * ring_alpha), int(40 * ring_alpha))
                    cv2.circle(out, anchor, ring_r, col, 2, cv2.LINE_AA)

            # Electric arcs near head/hand
            num_arcs = 2 + int(4 * t * intensity)
            for _ in range(num_arcs):
                ang = self._rng.uniform(0, 2 * math.pi)
                dist = self._rng.uniform(35, 110 + 40 * t)
                p2 = (
                    int(max(0, min(w - 1, anchor[0] + math.cos(ang) * dist))),
                    int(max(0, min(h - 1, anchor[1] + math.sin(ang) * dist))),
                )
                self._draw_lightning_arc(out, anchor, p2, displace=16.0, thickness=1)

            # Hand charging particles
            self.particles.emit_hand_charge(anchor, radius=48.0 + 25.0 * t, count=16, intensity=intensity)
            return self.particles.render(out, intensity)

        # PHASE 2 — ACTIVATION
        if self.phase == VFXPhase.ACTIVATION:
            dur = max(0.1, self.config.activation_duration / speed)
            t = min(1.0, self.phase_time / dur)
            out = live_frame_bgr.copy()

            # Brief slow-motion / time-echo blend
            if self._echo_frame is not None and self._echo_frame.shape == out.shape:
                echo_w = 0.42 * (1.0 - t)
                out = cv2.addWeighted(out, 1.0 - echo_w, self._echo_frame, echo_w, 0)
            self._echo_frame = live_frame_bgr.copy()

            # Energy sweeping down the body silhouette
            sweep_y = int(h * t)
            band = np.exp(-((np.arange(h, dtype=np.float32) - sweep_y) ** 2) / (2.0 * (38.0 ** 2)))
            energy_mask = np.clip(seg.edge_mask * 1.4 + seg.soft_mask * band[:, None] * 0.9, 0.0, 1.0)
            energy_layer = np.zeros_like(out)
            energy_layer[:, :, 0] = 255
            energy_layer[:, :, 1] = 225
            energy_layer[:, :, 2] = 90
            out = np.clip(
                out.astype(np.float32) + energy_layer.astype(np.float32) * energy_mask[:, :, None] * 0.85 * intensity,
                0,
                255,
            ).astype(np.uint8)

            # Radial shockwave distortion
            wave_r = int(30 + t * max(w, h) * 0.65)
            out = self._apply_air_distortion(
                out, anchor, radius=min(max(w, h), wave_r), strength=14.0 * (1.0 - t * 0.5) * intensity, phase_rad=t * 12.0
            )
            cv2.circle(out, anchor, wave_r, (255, 240, 160), max(1, int(5 * (1.0 - t))), cv2.LINE_AA)

            # Chromatic aberration peaking mid-activation
            ca_shift = int(math.sin(t * math.pi) * 14 * intensity)
            out = self._apply_chromatic_aberration(out, ca_shift)

            # Bright cyan-white flash + anamorphic flare + radial anime speed-lines
            flash_strength = math.sin(min(1.0, t * 1.25) * math.pi)
            out = self._draw_anime_speed_lines(
                out, anchor, inner_r=int(30 + 60 * t), outer_r=int(max(w, h) * 0.55), count=28, alpha=0.75 * flash_strength * intensity
            )
            out = self._add_anamorphic_flare(
                out, anchor, width_px=int(w * (0.28 + 0.35 * flash_strength)), thickness_px=4, alpha=1.1 * flash_strength * intensity
            )
            out = self._add_radial_glow(
                out, anchor, int(115 + 150 * t), (255, 250, 225), 1.3 * flash_strength * intensity
            )
            return self.particles.render(out, intensity)

        # PHASE 3 — DISAPPEARANCE
        if self.phase == VFXPhase.DISAPPEARANCE:
            dur = max(0.1, self.config.disappearance_duration / speed)
            t = min(1.0, self.phase_time / dur)
            ease_t = t * t * (3.0 - 2.0 * t)  # Smoothstep easing

            # Smooth dissolve + transparency
            person_alpha = max(0.0, 1.0 - (ease_t ** 1.08))
            noise = self._ensure_noise_pattern(h, w)
            dissolve_gate = np.clip((noise - ease_t * 0.96) * 4.2 + 0.5, 0.0, 1.0)
            comp_mask = seg.soft_mask * person_alpha * dissolve_gate
            comp_3 = comp_mask[:, :, None]

            # Subtle directional motion blur + energy-wash on disappearing person
            blur_k = max(3, (int(5 + 16 * ease_t) | 1))
            person_blur = cv2.GaussianBlur(live_frame_bgr, (blur_k, 1), 0)
            person_fx = cv2.addWeighted(live_frame_bgr, 1.0 - 0.6 * ease_t, person_blur, 0.6 * ease_t, 0)

            # White-hot inner core + cyan outer energy rim on dissolving silhouette
            dissolve_edge = np.clip((1.0 - np.abs(dissolve_gate - 0.5) * 2.0) * seg.soft_mask, 0.0, 1.0)
            outer_rim = np.clip(seg.edge_mask * (1.0 - ease_t * 0.5), 0.0, 1.0)
            rim_layer = np.zeros_like(live_frame_bgr, dtype=np.float32)
            rim_layer[:, :, 0] = 255.0
            rim_layer[:, :, 1] = 230.0
            rim_layer[:, :, 2] = 100.0
            core_layer = np.full_like(live_frame_bgr, 255.0, dtype=np.float32)

            base = bg_frame_bgr.astype(np.float32) * (1.0 - comp_3) + person_fx.astype(np.float32) * comp_3
            base += rim_layer * outer_rim[:, :, None] * (0.95 * intensity)
            base += core_layer * dissolve_edge[:, :, None] * (1.25 * (1.0 - ease_t * 0.35) * intensity)
            out = np.clip(base, 0, 255).astype(np.uint8)

            # Continuous particle emission while silhouette is still visible
            if t < 0.72:
                self.particles.emit_silhouette_burst(
                    seg.binary_mask,
                    count=int(260 * (1.0 - t)),
                    intensity=intensity,
                    speed_scale=speed,
                )

            return self.particles.render(out, intensity)

        # PHASE 4 — EMPTY BACKGROUND
        if self.phase == VFXPhase.EMPTY_BACKGROUND:
            out = bg_frame_bgr.copy()
            return self.particles.render(out, intensity)

        # PHASE 5 — RETURN
        if self.phase == VFXPhase.RETURN:
            dur = max(0.1, self.config.return_duration / speed)
            t = min(1.0, self.phase_time / dur)

            if t < 0.45:
                self.particles.emit_return_swarm(
                    seg.binary_mask,
                    (h, w),
                    count=int(180 * (1.0 - t)),
                    intensity=intensity,
                    speed_scale=speed,
                )

            # Body progressively materializes from particles
            materialize = max(0.0, (t - 0.15) / 0.85)
            noise = self._ensure_noise_pattern(h, w)
            gate = np.clip((materialize * 1.15 - noise) * 4.5 + 0.5, 0.0, 1.0)
            comp_mask = seg.soft_mask * (materialize ** 0.9) * gate
            comp_3 = comp_mask[:, :, None]

            base = (
                bg_frame_bgr.astype(np.float32) * (1.0 - comp_3)
                + live_frame_bgr.astype(np.float32) * comp_3
            )

            # Re-materialization cyan aura
            aura = np.clip(seg.edge_mask * math.sin(t * math.pi), 0.0, 1.0)
            aura_layer = np.zeros_like(live_frame_bgr, dtype=np.float32)
            aura_layer[:, :, 0] = 255.0
            aura_layer[:, :, 1] = 230.0
            aura_layer[:, :, 2] = 110.0
            base += aura_layer * aura[:, :, None] * 0.9 * intensity

            out = np.clip(base, 0, 255).astype(np.uint8)

            # Secondary arrival flash + anamorphic flare
            if 0.15 < t < 0.70:
                flash = math.sin(((t - 0.15) / 0.55) * math.pi)
                out = self._add_anamorphic_flare(
                    out, anchor, width_px=int(w * 0.25 * flash), thickness_px=3, alpha=0.85 * flash * intensity
                )
                out = self._add_radial_glow(
                    out, anchor, int(90 + 95 * flash), (255, 245, 210), 1.0 * flash * intensity
                )

            return self.particles.render(out, intensity)

        return live_frame_bgr.copy()
