"""
Vectorized GPU-inspired CPU particle system with motion trails and additive bloom
for the Instant Transmission VFX engine.
"""

from __future__ import annotations

import cv2
import numpy as np


# Palette in BGR (uint8)
_PALETTE_BGR = np.array(
    [
        [255, 245, 210],  # Hot cyan-white core
        [255, 220, 40],   # Electric cyan
        [255, 145, 10],   # Deep electric blue
        [255, 255, 255],  # Pure white spark
        [230, 180, 0],    # Ki azure
    ],
    dtype=np.float32,
)


class ParticleSystem:
    """High-performance NumPy-vectorized particle system with trails and glow."""

    def __init__(self, max_particles: int = 4200) -> None:
        self.max_particles = max_particles
        self._count = 0

        self._x = np.zeros(max_particles, dtype=np.float32)
        self._y = np.zeros(max_particles, dtype=np.float32)
        self._px = np.zeros(max_particles, dtype=np.float32)
        self._py = np.zeros(max_particles, dtype=np.float32)
        self._vx = np.zeros(max_particles, dtype=np.float32)
        self._vy = np.zeros(max_particles, dtype=np.float32)
        self._tx = np.zeros(max_particles, dtype=np.float32)
        self._ty = np.zeros(max_particles, dtype=np.float32)
        self._life = np.zeros(max_particles, dtype=np.float32)
        self._max_life = np.ones(max_particles, dtype=np.float32)
        self._size = np.ones(max_particles, dtype=np.float32)
        self._color = np.zeros((max_particles, 3), dtype=np.float32)
        self._is_converging = np.zeros(max_particles, dtype=bool)
        self._rng = np.random.default_rng()

    @property
    def count(self) -> int:
        return self._count

    def clear(self) -> None:
        self._count = 0

    def _allocate(self, n: int) -> slice:
        avail = self.max_particles - self._count
        n = min(n, avail)
        if n <= 0:
            return slice(0, 0)
        s = slice(self._count, self._count + n)
        self._count += n
        return s

    def emit_hand_charge(
        self,
        center_px: tuple[int, int],
        radius: float = 48.0,
        count: int = 18,
        intensity: float = 1.0,
    ) -> None:
        """Emit swirling electric-blue ki sparks around the hand/fingertips."""
        n = max(1, int(count * intensity))
        s = self._allocate(n)
        actual = s.stop - s.start
        if actual <= 0:
            return

        angles = self._rng.uniform(0.0, 2.0 * np.pi, actual).astype(np.float32)
        dist = self._rng.uniform(radius * 0.25, radius * 1.15, actual).astype(np.float32)
        cx, cy = float(center_px[0]), float(center_px[1])

        x = cx + np.cos(angles) * dist
        y = cy + np.sin(angles) * dist

        # Tangential swirl + upward ki lift
        tang_speed = self._rng.uniform(45.0, 140.0, actual).astype(np.float32)
        vx = -np.sin(angles) * tang_speed + self._rng.normal(0.0, 18.0, actual).astype(np.float32)
        vy = np.cos(angles) * tang_speed - self._rng.uniform(40.0, 130.0, actual).astype(np.float32)

        life = self._rng.uniform(0.25, 0.60, actual).astype(np.float32)
        c_idx = self._rng.integers(0, len(_PALETTE_BGR), actual)

        self._x[s] = x
        self._y[s] = y
        self._px[s] = x
        self._py[s] = y
        self._vx[s] = vx
        self._vy[s] = vy
        self._tx[s] = cx
        self._ty[s] = cy
        self._life[s] = life
        self._max_life[s] = life
        self._size[s] = self._rng.uniform(1.5, 3.8, actual).astype(np.float32)
        self._color[s] = _PALETTE_BGR[c_idx]
        self._is_converging[s] = False

    def emit_silhouette_burst(
        self,
        binary_mask: np.ndarray,
        count: int = 240,
        intensity: float = 1.0,
        speed_scale: float = 1.0,
    ) -> None:
        """Sample points from the person silhouette and burst them into glowing particles."""
        ys, xs = np.nonzero(binary_mask)
        if len(xs) == 0:
            return

        n = max(1, int(count * intensity))
        s = self._allocate(n)
        actual = s.stop - s.start
        if actual <= 0:
            return

        idx = self._rng.integers(0, len(xs), actual)
        px = xs[idx].astype(np.float32)
        py = ys[idx].astype(np.float32)

        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        dx = px - cx
        dy = py - cy
        norm = np.hypot(dx, dy) + 1e-4

        # Outward burst + upward energy drift + random scatter
        radial_speed = self._rng.uniform(140.0, 520.0, actual).astype(np.float32) * speed_scale
        vx = (dx / norm) * radial_speed + self._rng.normal(0.0, 95.0, actual).astype(np.float32)
        vy = (
            (dy / norm) * radial_speed * 0.75
            - self._rng.uniform(60.0, 240.0, actual).astype(np.float32) * speed_scale
            + self._rng.normal(0.0, 75.0, actual).astype(np.float32)
        )

        life = self._rng.uniform(0.45, 1.05, actual).astype(np.float32) / max(0.4, speed_scale)
        c_idx = self._rng.integers(0, len(_PALETTE_BGR), actual)

        self._x[s] = px
        self._y[s] = py
        self._px[s] = px
        self._py[s] = py
        self._vx[s] = vx
        self._vy[s] = vy
        self._life[s] = life
        self._max_life[s] = life
        self._size[s] = self._rng.uniform(1.6, 4.5, actual).astype(np.float32)
        self._color[s] = _PALETTE_BGR[c_idx]
        self._is_converging[s] = False

    def emit_return_swarm(
        self,
        binary_mask: np.ndarray,
        frame_shape: tuple[int, int],
        count: int = 260,
        intensity: float = 1.0,
        speed_scale: float = 1.0,
    ) -> None:
        """Spawn scattered particles that converge back onto the person's silhouette."""
        h, w = frame_shape[:2]
        ys, xs = np.nonzero(binary_mask)
        if len(xs) == 0:
            # Fallback to center region if person hasn't stepped back in yet
            cx, cy = w * 0.5, h * 0.55
            tx = self._rng.normal(cx, w * 0.12, count).astype(np.float32)
            ty = self._rng.normal(cy, h * 0.22, count).astype(np.float32)
        else:
            idx = self._rng.integers(0, len(xs), count)
            tx = xs[idx].astype(np.float32)
            ty = ys[idx].astype(np.float32)

        n = max(1, int(count * intensity))
        s = self._allocate(n)
        actual = s.stop - s.start
        if actual <= 0:
            return

        tx = tx[:actual]
        ty = ty[:actual]

        angles = self._rng.uniform(0.0, 2.0 * np.pi, actual).astype(np.float32)
        spread = self._rng.uniform(140.0, max(w, h) * 0.55, actual).astype(np.float32)
        sx = np.clip(tx + np.cos(angles) * spread, 0.0, float(w - 1))
        sy = np.clip(ty + np.sin(angles) * spread, 0.0, float(h - 1))

        life = self._rng.uniform(0.45, 0.85, actual).astype(np.float32) / max(0.4, speed_scale)
        c_idx = self._rng.integers(0, len(_PALETTE_BGR), actual)

        self._x[s] = sx
        self._y[s] = sy
        self._px[s] = sx
        self._py[s] = sy
        self._vx[s] = (tx - sx) * 1.4
        self._vy[s] = (ty - sy) * 1.4
        self._tx[s] = tx
        self._ty[s] = ty
        self._life[s] = life
        self._max_life[s] = life
        self._size[s] = self._rng.uniform(1.8, 4.2, actual).astype(np.float32)
        self._color[s] = _PALETTE_BGR[c_idx]
        self._is_converging[s] = True

    def update(self, dt: float) -> None:
        """Advance all active particles by delta time `dt`."""
        if self._count == 0 or dt <= 0.0:
            return

        n = self._count
        self._px[:n] = self._x[:n]
        self._py[:n] = self._y[:n]

        # Converging particles steer strongly toward their target silhouette point
        conv = self._is_converging[:n]
        if np.any(conv):
            dx = self._tx[:n][conv] - self._x[:n][conv]
            dy = self._ty[:n][conv] - self._y[:n][conv]
            self._vx[:n][conv] = self._vx[:n][conv] * 0.88 + dx * 6.5 * dt * 10.0
            self._vy[:n][conv] = self._vy[:n][conv] * 0.88 + dy * 6.5 * dt * 10.0

        # Non-converging particles get subtle upward ki drift and drag
        free = ~conv
        if np.any(free):
            drag = max(0.0, 1.0 - 1.35 * dt)
            self._vx[:n][free] *= drag
            self._vy[:n][free] = self._vy[:n][free] * drag - 65.0 * dt

        self._x[:n] += self._vx[:n] * dt
        self._y[:n] += self._vy[:n] * dt
        self._life[:n] -= dt

        alive = self._life[:n] > 0.0
        alive_count = int(np.count_nonzero(alive))
        if alive_count < n:
            if alive_count > 0:
                self._x[:alive_count] = self._x[:n][alive]
                self._y[:alive_count] = self._y[:n][alive]
                self._px[:alive_count] = self._px[:n][alive]
                self._py[:alive_count] = self._py[:n][alive]
                self._vx[:alive_count] = self._vx[:n][alive]
                self._vy[:alive_count] = self._vy[:n][alive]
                self._tx[:alive_count] = self._tx[:n][alive]
                self._ty[:alive_count] = self._ty[:n][alive]
                self._life[:alive_count] = self._life[:n][alive]
                self._max_life[:alive_count] = self._max_life[:n][alive]
                self._size[:alive_count] = self._size[:n][alive]
                self._color[:alive_count] = self._color[:n][alive]
                self._is_converging[:alive_count] = self._is_converging[:n][alive]
            self._count = alive_count

    def render(self, canvas_bgr: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        """Render particles with vectorized motion trails and fast additive bloom."""
        if self._count == 0:
            return canvas_bgr

        h, w = canvas_bgr.shape[:2]
        n = self._count
        glow_buf = np.zeros((h, w, 3), dtype=np.uint8)

        alpha = np.clip(self._life[:n] / np.maximum(self._max_life[:n], 1e-3), 0.0, 1.0)
        xs = self._x[:n]
        ys = self._y[:n]
        pxs = self._px[:n]
        pys = self._py[:n]

        valid = (xs >= 1) & (xs < w - 1) & (ys >= 1) & (ys < h - 1)
        if not np.any(valid):
            return canvas_bgr

        xs_v = xs[valid]
        ys_v = ys[valid]
        pxs_v = np.clip(pxs[valid], 0.0, float(w - 1))
        pys_v = np.clip(pys[valid], 0.0, float(h - 1))
        alpha_v = alpha[valid]
        cols_v = np.clip(self._color[:n][valid] * alpha_v[:, None], 0, 255).astype(np.uint8)
        sizes_v = self._size[:n][valid]

        # Vectorized 5-tap motion trails (zero Python loop)
        for frac, fade in ((0.2, 0.25), (0.4, 0.42), (0.6, 0.60), (0.8, 0.80)):
            tx = np.clip((pxs_v + (xs_v - pxs_v) * frac).astype(np.int32), 0, w - 1)
            ty = np.clip((pys_v + (ys_v - pys_v) * frac).astype(np.int32), 0, h - 1)
            tcol = (cols_v * fade).astype(np.uint8)
            glow_buf[ty, tx] = np.maximum(glow_buf[ty, tx], tcol)

        # Vectorized particle cores (1px core + 4-neighbor cross for larger sparks)
        ix = xs_v.astype(np.int32)
        iy = ys_v.astype(np.int32)
        glow_buf[iy, ix] = np.maximum(glow_buf[iy, ix], cols_v)

        big = sizes_v >= 2.2
        if np.any(big):
            bx = ix[big]
            by = iy[big]
            bcol = (cols_v[big].astype(np.float32) * 0.72).astype(np.uint8)
            glow_buf[by, np.minimum(w - 1, bx + 1)] = np.maximum(glow_buf[by, np.minimum(w - 1, bx + 1)], bcol)
            glow_buf[by, np.maximum(0, bx - 1)] = np.maximum(glow_buf[by, np.maximum(0, bx - 1)], bcol)
            glow_buf[np.minimum(h - 1, by + 1), bx] = np.maximum(glow_buf[np.minimum(h - 1, by + 1), bx], bcol)
            glow_buf[np.maximum(0, by - 1), bx] = np.maximum(glow_buf[np.maximum(0, by - 1), bx], bcol)

        # Downsampled Gaussian bloom for authentic energy glow
        small_w, small_h = max(32, w // 4), max(24, h // 4)
        bloom = cv2.resize(glow_buf, (small_w, small_h), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(bloom, (15, 15), 0)
        bloom = cv2.resize(bloom, (w, h), interpolation=cv2.INTER_LINEAR)

        out = cv2.addWeighted(canvas_bgr, 1.0, glow_buf, min(1.3, 0.95 * intensity), 0)
        out = cv2.addWeighted(out, 1.0, bloom, min(1.4, 0.85 * intensity), 0)
        return out
