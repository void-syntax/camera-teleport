"""
Real-time human segmentation using MediaPipe ImageSegmenter with temporal stabilization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from instant_transmission.config import SegmentationConfig


@dataclass
class SegmentationResult:
    soft_mask: np.ndarray        # float32 [H, W] in [0.0, 1.0]
    binary_mask: np.ndarray      # uint8 [H, W] in {0, 255}
    edge_mask: np.ndarray        # float32 [H, W] in [0.0, 1.0]
    person_ratio: float          # fraction of pixels occupied by person
    valid: bool = True


class HumanSegmenter:
    """MediaPipe Selfie/Human ImageSegmenter with temporal EMA and edge feathering."""

    def __init__(
        self,
        model_path: Path,
        config: Optional[SegmentationConfig] = None,
    ) -> None:
        self.config = config or SegmentationConfig()
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._last_ts_ms: int = 0
        self._prev_soft: Optional[np.ndarray] = None
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morph_kernel_size, self.config.morph_kernel_size),
        )
        self._edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def reset(self) -> None:
        self._prev_soft = None

    def segment(
        self,
        mp_image: mp.Image,
        timestamp_ms: int,
        target_size: Optional[tuple[int, int]] = None,
    ) -> SegmentationResult:
        """Segment the human silhouette from an RGB MediaPipe Image."""
        ts = max(self._last_ts_ms + 1, int(timestamp_ms))
        self._last_ts_ms = ts

        w, h = target_size if target_size is not None else (mp_image.width, mp_image.height)
        res = self._segmenter.segment_for_video(mp_image, ts)

        if not res.confidence_masks:
            empty = np.zeros((h, w), dtype=np.float32)
            return SegmentationResult(
                soft_mask=empty,
                binary_mask=np.zeros((h, w), dtype=np.uint8),
                edge_mask=empty,
                person_ratio=0.0,
                valid=False,
            )

        raw = res.confidence_masks[0].numpy_view()
        if raw.ndim == 3:
            raw = raw[:, :, 0]
        if raw.shape[:2] != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)

        raw = np.clip(raw.astype(np.float32), 0.0, 1.0)

        # Temporal EMA to prevent silhouette flicker
        if self._prev_soft is not None and self._prev_soft.shape == raw.shape:
            alpha = self.config.temporal_alpha
            smoothed = alpha * raw + (1.0 - alpha) * self._prev_soft
        else:
            smoothed = raw
        self._prev_soft = smoothed

        # Binary mask with morphological cleanup to remove isolated noise speckles
        binary = (smoothed >= self.config.threshold).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._morph_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._morph_kernel)

        # Preserve sub-pixel confidence alpha along hair/shoulders while suppressing
        # background speckle noise via a softly dilated binary gate
        k = self.config.feather_kernel_size
        if k % 2 == 0:
            k += 1
        gate = cv2.dilate(binary, self._edge_kernel).astype(np.float32) / 255.0
        soft_raw = np.clip(smoothed * gate, 0.0, 1.0)
        soft_mask = cv2.GaussianBlur(soft_raw, (k, k), 0)
        soft_mask = np.clip(soft_mask, 0.0, 1.0)

        # Contour edge mask for VFX aura & particle emission
        dilated = cv2.dilate(binary, self._edge_kernel)
        eroded = cv2.erode(binary, self._edge_kernel)
        edge_u8 = cv2.subtract(dilated, eroded)
        edge_mask = cv2.GaussianBlur(edge_u8.astype(np.float32) / 255.0, (7, 7), 0)

        person_ratio = float(np.count_nonzero(binary)) / float(h * w)
        return SegmentationResult(
            soft_mask=soft_mask,
            binary_mask=binary,
            edge_mask=edge_mask,
            person_ratio=person_ratio,
            valid=True,
        )

    def close(self) -> None:
        self._segmenter.close()
