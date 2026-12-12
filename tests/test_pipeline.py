"""
Automated verification tests for INSTANT TRANSMISSION.
Tests gesture geometry, segmentation, background reconstruction, 5-phase VFX,
and headless PySide6 window initialization.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PySide6.QtWidgets import QApplication

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from instant_transmission.config import CameraConfig, ensure_models  # noqa: E402
from instant_transmission.core.background_reconstruction import (  # noqa: E402
    BackgroundReconstructor,
)
from instant_transmission.core.gesture_detection import GestureDetector  # noqa: E402
from instant_transmission.core.segmentation import HumanSegmenter  # noqa: E402
from instant_transmission.ui.interface import InstantTransmissionWindow  # noqa: E402
from instant_transmission.vfx.vfx_engine import VFXEngine, VFXPhase  # noqa: E402


def test_gesture_geometry(detector: GestureDetector) -> None:
    pts_valid = [(300.0, 300.0)] * 21
    pts_valid[0] = (300.0, 400.0)
    pts_valid[5], pts_valid[6], pts_valid[8] = (290.0, 320.0), (290.0, 270.0), (290.0, 210.0)
    pts_valid[9], pts_valid[10], pts_valid[12] = (305.0, 320.0), (305.0, 270.0), (305.0, 210.0)
    pts_valid[13], pts_valid[14], pts_valid[16] = (320.0, 325.0), (320.0, 345.0), (320.0, 370.0)
    pts_valid[17], pts_valid[18], pts_valid[20] = (335.0, 330.0), (335.0, 350.0), (335.0, 375.0)
    pts_valid[4] = (280.0, 340.0)

    ok_valid, _, _ = detector._is_instant_transmission_hand(pts_valid)
    assert ok_valid, "Valid 2-finger salute should be accepted"

    pts_wide = list(pts_valid)
    pts_wide[8] = (220.0, 210.0)
    pts_wide[12] = (380.0, 210.0)
    ok_wide, _, _ = detector._is_instant_transmission_hand(pts_wide)
    assert not ok_wide, "Wide peace sign should be rejected"

    pts_thumb = list(pts_valid)
    pts_thumb[4] = (180.0, 320.0)
    ok_thumb, _, _ = detector._is_instant_transmission_hand(pts_thumb)
    assert not ok_thumb, "Splayed thumb should be rejected"


def test_full_pipeline() -> None:
    paths = ensure_models()
    gd = GestureDetector(paths["hand_landmarker.task"], paths["pose_landmarker_lite.task"])
    seg = HumanSegmenter(paths["selfie_segmenter.tflite"])
    bg = BackgroundReconstructor()
    vfx = VFXEngine()

    test_gesture_geometry(gd)

    h, w = CameraConfig.height, CameraConfig.width
    room = np.full((h, w, 3), 75, dtype=np.uint8)
    person_mask = np.zeros((h, w), dtype=np.uint8)
    person_mask[100:500, 320:640] = 255

    for _ in range(6):
        bg.update(room, np.zeros((h, w), dtype=np.uint8), 0.0)
    assert bg.get_status().has_clean_model

    # 1) Test Teleport Out independently (IDLE -> DISAPPEARANCE -> EMPTY_BACKGROUND)
    vfx.trigger_teleport((480, 150))
    out_phases: set[VFXPhase] = set()
    ts = 1
    for i in range(40):
        ts += 33
        small = cv2.resize(room, (640, 360), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        s_res = seg.segment(mp_img, ts, target_size=(w, h))
        g_res = gd.detect(mp_img, ts, 0.033, target_size=(w, h))
        need_bg = vfx.phase in (
            VFXPhase.DISAPPEARANCE,
            VFXPhase.EMPTY_BACKGROUND,
            VFXPhase.RETURN,
        )
        bg.update(room, person_mask, 0.25, freeze_model=need_bg)
        bg_out = bg.get_background(room, person_mask) if need_bg else room
        out = vfx.process(room, bg_out, s_res, g_res, 0.033)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
        out_phases.add(vfx.phase)
        if vfx.phase == VFXPhase.EMPTY_BACKGROUND:
            break

    assert out_phases == {VFXPhase.DISAPPEARANCE, VFXPhase.EMPTY_BACKGROUND}, (
        f"Teleport Out failed: {out_phases}"
    )

    # 2) Test Teleport In independently (EMPTY_BACKGROUND -> RETURN -> IDLE)
    vfx.trigger_return()
    in_phases: set[VFXPhase] = set()
    for i in range(40):
        ts += 33
        small = cv2.resize(room, (640, 360), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        s_res = seg.segment(mp_img, ts, target_size=(w, h))
        g_res = gd.detect(mp_img, ts, 0.033, target_size=(w, h))
        need_bg = vfx.phase in (
            VFXPhase.DISAPPEARANCE,
            VFXPhase.EMPTY_BACKGROUND,
            VFXPhase.RETURN,
        )
        bg.update(room, person_mask, 0.25, freeze_model=need_bg)
        bg_out = bg.get_background(room, person_mask) if need_bg else room
        out = vfx.process(room, bg_out, s_res, g_res, 0.033)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
        in_phases.add(vfx.phase)
        if vfx.phase == VFXPhase.IDLE:
            break

    assert in_phases == {VFXPhase.RETURN, VFXPhase.IDLE}, (
        f"Teleport In failed: {in_phases}"
    )
    gd.close()
    seg.close()

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    _ = QApplication.instance() or QApplication([])
    win = InstantTransmissionWindow(paths)
    win.close()


if __name__ == "__main__":
    test_full_pipeline()
    print("ALL PIPELINE & UI TESTS PASSED!")
