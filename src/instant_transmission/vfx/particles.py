"""
Minimalist Dragon Ball Z style wind-streak & speed-line system for Instant Transmission.
Renders only a few crisp, tapered thin lines of displaced air — zero particles/bloom/smoke.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _WindStreak:
    x: float
    y: float
    vx: float
    vy: float
    length: float
    thickness: int
    life: float
    max_life: float
    color_bgr: tuple[int, int, int]


class WindStreakSystem:
    """Lightweight anime speed-line / wind-streak renderer for DBZ Instant Transmission."""

    def __init__(self, max_streaks: int = 32) -> None:
        self.max_streaks = max_streaks
        self._streaks: list[_WindStreak] = []
        self._rng = random.Random()

    @property
    def count(self) -> int:
        return len(self._streaks)

    def clear(self) -> None:
        self._streaks.clear()

    @staticmethod
    def _silhouette_bounds(
        binary_mask: np.ndarray, frame_shape: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        ys, xs = np.nonzero(binary_mask)
        if len(xs) > 40:
            x0, x1 = int(np.min(xs)), int(np.max(xs))
            y0, y1 = int(np.min(ys)), int(np.max(ys))
            return x0, y0, max(x0 + 20, x1), max(y0 + 40, y1)
        return int(w * 0.34), int(h * 0.14), int(w * 0.66), int(h * 0.92)

    def emit_teleport_out(
        self,
        binary_mask: np.ndarray,
        frame_shape: tuple[int, int],
        intensity: float = 1.0,
        speed_scale: float = 1.0,
    ) -> None:
        """Spawn a few sharp, thin wind streaks whipping across the vanished silhouette."""
        x0, y0, x1, y1 = self._silhouette_bounds(binary_mask, frame_shape)
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        bw = max(40, x1 - x0)
        bh = max(80, y1 - y0)

        num_lines = max(6, min(self.max_streaks, int(round(12 * intensity))))
        life_base = 0.22 / max(0.4, speed_scale)

        for i in range(num_lines):
            # Mix of crisp horizontal/slightly angled DBZ air-snap lines + subtle vertical wisps
            px = cx + self._rng.uniform(-bw * 0.42, bw * 0.42)
            py = y0 + (bh * (i + self._rng.uniform(0.15, 0.85)) / num_lines)

            if i % 3 == 0:
                # Subtle upward air-draft streak
                angle = -math.pi * 0.5 + self._rng.uniform(-0.18, 0.18)
                speed = self._rng.uniform(420.0, 760.0) * speed_scale
                length = self._rng.uniform(45.0, 110.0)
            else:
                # Sharp DBZ horizontal snap streak (converging/whipping across body)
                dir_sign = -1.0 if (i % 2 == 0) else 1.0
                angle = (0.0 if dir_sign > 0 else math.pi) + self._rng.uniform(-0.12, 0.12)
                speed = self._rng.uniform(520.0, 980.0) * speed_scale
                length = self._rng.uniform(55.0, 145.0)

            col = (255, 252, 245) if (i % 2 == 0) else (255, 238, 210)
            life = life_base * self._rng.uniform(0.75, 1.15)
            self._streaks.append(
                _WindStreak(
                    x=px,
                    y=py,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    length=length,
                    thickness=1 if self._rng.random() < 0.72 else 2,
                    life=life,
                    max_life=life,
                    color_bgr=col,
                )
            )

    def emit_teleport_in(
        self,
        binary_mask: np.ndarray,
        frame_shape: tuple[int, int],
        intensity: float = 1.0,
        speed_scale: float = 1.0,
    ) -> None:
        """Spawn minimal short speed-lines snapping inward around the arrival position."""
        x0, y0, x1, y1 = self._silhouette_bounds(binary_mask, frame_shape)
        cx = (x0 + x1) * 0.5
        bw = max(40, x1 - x0)
        bh = max(80, y1 - y0)

        num_lines = max(5, min(self.max_streaks, int(round(10 * intensity))))
        life_base = 0.20 / max(0.4, speed_scale)

        for i in range(num_lines):
            side = -1.0 if (i % 2 == 0) else 1.0
            px = cx + side * self._rng.uniform(bw * 0.30, bw * 0.65)
            py = y0 + (bh * (i + self._rng.uniform(0.2, 0.8)) / num_lines)

            # Whip inward toward silhouette center
            angle = (math.pi if side > 0 else 0.0) + self._rng.uniform(-0.10, 0.10)
            speed = self._rng.uniform(480.0, 860.0) * speed_scale
            length = self._rng.uniform(45.0, 115.0)
            col = (255, 252, 245) if (i % 2 == 0) else (255, 238, 210)
            life = life_base * self._rng.uniform(0.75, 1.1)

            self._streaks.append(
                _WindStreak(
                    x=px,
                    y=py,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    length=length,
                    thickness=1 if self._rng.random() < 0.75 else 2,
                    life=life,
                    max_life=life,
                    color_bgr=col,
                )
            )

    def update(self, dt: float) -> None:
        if not self._streaks or dt <= 0.0:
            return
        alive: list[_WindStreak] = []
        drag = max(0.0, 1.0 - 2.2 * dt)
        for s in self._streaks:
            s.x += s.vx * dt
            s.y += s.vy * dt
            s.vx *= drag
            s.vy *= drag
            s.life -= dt
            if s.life > 0.0:
                alive.append(s)
        self._streaks = alive[: self.max_streaks]

    def render(self, canvas_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        """Draw crisp, tapered anti-aliased wind streaks directly onto the frame."""
        if not self._streaks:
            return canvas_bgr

        h, w = canvas_bgr.shape[:2]
        overlay = canvas_bgr.copy()

        for s in self._streaks:
            t = max(0.0, min(1.0, s.life / max(1e-3, s.max_life)))
            # Fast shrink & fade as streak dissipates
            cur_len = s.length * (0.45 + 0.55 * t)
            speed_norm = math.hypot(s.vx, s.vy) + 1e-4
            ux, uy = s.vx / speed_norm, s.vy / speed_norm

            x2 = int(s.x)
            y2 = int(s.y)
            x1 = int(s.x - ux * cur_len)
            y1 = int(s.y - uy * cur_len)
            xm = int((x1 + x2) * 0.5)
            ym = int((y1 + y2) * 0.5)

            if (
                max(x1, x2) < 0
                or min(x1, x2) >= w
                or max(y1, y2) < 0
                or min(y1, y2) >= h
            ):
                continue

            # Tapered tail + crisp core
            cv2.line(overlay, (x1, y1), (xm, ym), s.color_bgr, 1, cv2.LINE_AA)
            cv2.line(overlay, (xm, ym), (x2, y2), s.color_bgr, s.thickness, cv2.LINE_AA)

        # Blend with average remaining alpha for clean fade-out
        avg_alpha = sum(max(0.0, s.life / max(1e-3, s.max_life)) for s in self._streaks) / len(
            self._streaks
        )
        blend = min(0.92, 0.85 * avg_alpha * min(1.3, intensity))
        return cv2.addWeighted(canvas_bgr, 1.0 - blend, overlay, blend, 0)


# Backwards-compatible alias
ParticleSystem = WindStreakSystem
