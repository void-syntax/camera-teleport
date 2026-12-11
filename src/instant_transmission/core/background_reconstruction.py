"""
Temporal background modeling, dynamic background adaptation, and OpenCV inpainting
for seamless human removal without black screens or frozen frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from instant_transmission.config import BackgroundConfig


@dataclass
class BackgroundStatus:
    has_clean_model: bool
    clean_frames: int
    coverage_pct: float
    mode_label: str


class BackgroundReconstructor:
    """
    Maintains a live-updating background model:
    - Accumulates clean empty-room frames when no person is present.
    - Continuously adapts unoccluded background regions to handle dynamic lighting/motion.
    - Preserves occluded pixels from the clean model and fills any never-seen regions
      via downscaled OpenCV Telea inpainting.
    """

    def __init__(self, config: Optional[BackgroundConfig] = None) -> None:
        self.config = config or BackgroundConfig()
        self._bg_model: Optional[np.ndarray] = None        # float32 [H, W, 3]
        self._known_mask: Optional[np.ndarray] = None      # float32 [H, W] in [0, 1]
        self._clean_frames: int = 0
        self._has_clean_model: bool = False
        self._inpaint_cache: Optional[np.ndarray] = None
        self._frame_counter: int = 0

        d = max(3, self.config.dilation_margin_px)
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))

    def reset(self) -> None:
        self._bg_model = None
        self._known_mask = None
        self._clean_frames = 0
        self._has_clean_model = False
        self._inpaint_cache = None
        self._frame_counter = 0

    def capture_clean_frame(self, frame_bgr: np.ndarray) -> None:
        """Explicitly snapshot the current frame as a clean background reference."""
        self._bg_model = frame_bgr.astype(np.float32)
        self._known_mask = np.ones(frame_bgr.shape[:2], dtype=np.float32)
        self._clean_frames = max(self._clean_frames + 1, 8)
        self._has_clean_model = True
        self._inpaint_cache = None

    def update(
        self,
        frame_bgr: np.ndarray,
        binary_person_mask: np.ndarray,
        person_ratio: float,
        freeze_model: bool = False,
    ) -> None:
        """
        Update background model with the current frame.
        When `freeze_model` is True (e.g. during disappearance/empty phase), we still
        update unoccluded background pixels outside the person mask so the room stays live.
        """
        h, w = frame_bgr.shape[:2]
        frame_f = frame_bgr.astype(np.float32)
        self._frame_counter += 1

        if self._bg_model is None or self._bg_model.shape[:2] != (h, w):
            self._bg_model = frame_f.copy()
            # Mark pixels outside the person as known background
            dilated = cv2.dilate(binary_person_mask, self._dilate_kernel)
            self._known_mask = (dilated == 0).astype(np.float32)
            self._clean_frames = 0
            self._has_clean_model = False

        # Case 1: Frame is effectively empty of people -> accumulate clean background
        if person_ratio < self.config.empty_person_ratio_threshold and not freeze_model:
            self._clean_frames += 1
            lr = (
                self.config.initial_learn_rate
                if self._clean_frames < 15
                else self.config.dynamic_learn_rate * 2.0
            )
            cv2.accumulateWeighted(frame_f, self._bg_model, lr)
            self._known_mask.fill(1.0)
            if self._clean_frames >= 5:
                self._has_clean_model = True
            return

        # Case 2: Person is present -> update only unoccluded background pixels (in-place C++ EMA)
        # Dilate at 1/2 resolution for 4x speed with identical spatial margin
        sh, sw = max(64, h // 2), max(64, w // 2)
        small_mask = cv2.resize(binary_person_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        k_half = max(3, (self.config.dilation_margin_px // 2) | 1)
        half_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_half, k_half))
        small_dilated = cv2.dilate(small_mask, half_kernel)
        dilated = cv2.resize(small_dilated, (w, h), interpolation=cv2.INTER_NEAREST)
        bg_u8_mask = (dilated == 0).astype(np.uint8) * 255

        if np.any(bg_u8_mask):
            cv2.accumulateWeighted(frame_bgr, self._bg_model, self.config.dynamic_learn_rate, mask=bg_u8_mask)
            self._known_mask[dilated == 0] = 1.0

    def get_background(
        self,
        live_frame_bgr: np.ndarray,
        binary_person_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Return a clean, live-updating background frame matching `live_frame_bgr` dimensions.
        Unoccluded pixels come directly from the live camera feed; occluded pixels come
        from the temporal background model (with OpenCV inpainting fallback for any
        never-observed region).
        """
        h, w = live_frame_bgr.shape[:2]
        if self._bg_model is None or self._bg_model.shape[:2] != (h, w):
            return live_frame_bgr.copy()

        bg_u8 = np.clip(self._bg_model, 0, 255).astype(np.uint8)

        # If some occluded pixels have never been seen without the person, inpaint them
        unknown_mask = (self._known_mask < 0.5).astype(np.uint8) * 255
        if np.any(unknown_mask):
            # Recompute inpaint at reduced resolution every few frames for real-time speed
            if self._inpaint_cache is None or (self._frame_counter % 4 == 0):
                scale = self.config.inpaint_scale
                sw, sh = max(64, int(w * scale)), max(48, int(h * scale))
                small_bg = cv2.resize(bg_u8, (sw, sh), interpolation=cv2.INTER_AREA)
                small_unk = cv2.resize(unknown_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
                small_inpainted = cv2.inpaint(
                    small_bg,
                    small_unk,
                    self.config.inpaint_radius,
                    cv2.INPAINT_TELEA,
                )
                self._inpaint_cache = cv2.resize(
                    small_inpainted, (w, h), interpolation=cv2.INTER_LINEAR
                )
            unk_3 = (unknown_mask > 0)[:, :, None]
            bg_u8 = np.where(unk_3, self._inpaint_cache, bg_u8)

        # Composite at 1/2-res mask feathering for real-time speed
        sh, sw = max(64, h // 2), max(64, w // 2)
        small_mask = cv2.resize(binary_person_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        k_half = max(3, (self.config.dilation_margin_px // 2) | 1)
        half_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_half, k_half))
        small_dilated = cv2.dilate(small_mask, half_kernel)
        small_blend = cv2.GaussianBlur(small_dilated.astype(np.float32) / 255.0, (15, 15), 0)
        blend_mask = cv2.resize(small_blend, (w, h), interpolation=cv2.INTER_LINEAR)

        # Fast border exposure/color match (sampled every 4th pixel for speed)
        dilated_full = small_dilated > 0
        orig_small = small_mask > 0
        border_small = dilated_full & (~orig_small)
        if np.count_nonzero(border_small) > 40:
            live_small = cv2.resize(live_frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            bg_small = cv2.resize(bg_u8, (sw, sh), interpolation=cv2.INTER_AREA)
            shift = np.clip(
                live_small[border_small].mean(axis=0) - bg_small[border_small].mean(axis=0),
                -16.0,
                16.0,
            )
            bg_matched = np.clip(bg_u8.astype(np.float32) + shift[None, None, :], 0.0, 255.0)
        else:
            bg_matched = bg_u8.astype(np.float32)

        blend_3 = blend_mask[:, :, None]
        out = live_frame_bgr.astype(np.float32) * (1.0 - blend_3) + bg_matched * blend_3
        return np.clip(out, 0, 255).astype(np.uint8)

    def get_status(self) -> BackgroundStatus:
        if self._known_mask is None:
            return BackgroundStatus(
                has_clean_model=False,
                clean_frames=0,
                coverage_pct=0.0,
                mode_label="INITIALIZING",
            )
        cov = float(np.mean(self._known_mask)) * 100.0
        if self._has_clean_model:
            mode = "CLEAN MODEL + LIVE ADAPT"
        elif cov > 80.0:
            mode = "TEMPORAL RECONSTRUCTION"
        else:
            mode = "HYBRID INPAINT + TEMPORAL"
        return BackgroundStatus(
            has_clean_model=self._has_clean_model,
            clean_frames=self._clean_frames,
            coverage_pct=cov,
            mode_label=mode,
        )
