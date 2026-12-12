"""
Dark futuristic sci-fi PySide6 user interface for INSTANT TRANSMISSION.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from instant_transmission.config import APP_NAME, APP_SUBTITLE, COLORS, CameraConfig
from instant_transmission.core.background_reconstruction import BackgroundReconstructor
from instant_transmission.core.camera import CameraStream, enumerate_cameras
from instant_transmission.core.gesture_detection import GestureDetector, GestureResult
from instant_transmission.core.segmentation import HumanSegmenter, SegmentationResult
from instant_transmission.vfx.vfx_engine import VFXEngine, VFXPhase


STYLESHEET = f"""
QMainWindow {{
    background-color: {COLORS['bg_dark']};
    color: {COLORS['text_primary']};
    font-family: 'Segoe UI', 'Consolas', sans-serif;
}}
QFrame#Panel {{
    background-color: {COLORS['bg_panel']};
    border: 1px solid {COLORS['border']};
    border-radius: 10px;
}}
QFrame#Card {{
    background-color: {COLORS['bg_card']};
    border: 1px solid {COLORS['border']};
    border-radius: 8px;
}}
QLabel#Title {{
    color: {COLORS['accent_cyan']};
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 3px;
}}
QLabel#Subtitle {{
    color: {COLORS['text_secondary']};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2px;
}}
QLabel#SectionHeader {{
    color: {COLORS['accent_blue']};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
}}
QLabel#TelemetryKey {{
    color: {COLORS['text_secondary']};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#TelemetryVal {{
    color: {COLORS['text_primary']};
    font-size: 12px;
    font-weight: 700;
}}
QPushButton {{
    background-color: #12233E;
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['accent_blue']};
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}}
QPushButton:hover {{
    background-color: #19355E;
    border-color: {COLORS['accent_cyan']};
}}
QPushButton:pressed {{
    background-color: #0D1B30;
}}
QPushButton:disabled {{
    background-color: #0B111D;
    color: #3E536E;
    border-color: #18253A;
}}
QPushButton#PrimaryBtn {{
    background-color: #005C99;
    border: 1px solid {COLORS['accent_cyan']};
    color: #FFFFFF;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: #0077C2;
}}
QPushButton#DangerBtn {{
    background-color: #3A1224;
    border: 1px solid {COLORS['danger']};
    color: #FFD6E0;
}}
QPushButton#DangerBtn:hover {{
    background-color: #561834;
}}
QComboBox {{
    background-color: #0E1729;
    color: {COLORS['text_primary']};
    border: 1px solid {COLORS['border']};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}}
QComboBox::drop-down {{
    border: none;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: #14223B;
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {COLORS['accent_cyan']};
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}}
QSlider::sub-page:horizontal {{
    background: {COLORS['accent_blue']};
    border-radius: 3px;
}}
QProgressBar {{
    background-color: #0D1626;
    border: 1px solid {COLORS['border']};
    border-radius: 4px;
    text-align: center;
    color: {COLORS['text_primary']};
    font-size: 10px;
    height: 14px;
}}
QProgressBar::chunk {{
    background-color: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 {COLORS['accent_blue']}, stop:1 {COLORS['accent_cyan']}
    );
    border-radius: 3px;
}}
QCheckBox {{
    color: {COLORS['text_primary']};
    font-size: 12px;
    font-weight: 600;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {COLORS['accent_blue']};
    background: #0D1626;
}}
QCheckBox::indicator:checked {{
    background: {COLORS['accent_cyan']};
}}
"""


class InstantTransmissionWindow(QMainWindow):
    """Main sci-fi VFX application window."""

    def __init__(self, model_paths: dict[str, Path]) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — {APP_SUBTITLE}")
        self.resize(1380, 820)
        self.setMinimumSize(1080, 680)
        self.setStyleSheet(STYLESHEET)

        # Core pipeline components
        self.camera = CameraStream(CameraConfig())
        self.gesture_detector = GestureDetector(
            hand_model_path=model_paths["hand_landmarker.task"],
            pose_model_path=model_paths["pose_landmarker_lite.task"],
        )
        self.segmenter = HumanSegmenter(
            model_path=model_paths["selfie_segmenter.tflite"]
        )
        self.bg_reconstructor = BackgroundReconstructor()
        self.vfx = VFXEngine()

        self._debug_mode: bool = False
        self._last_tick: float = time.perf_counter()
        self._fps_ema: float = 0.0
        self._start_time: float = time.perf_counter()
        self._last_frame_id: int = -1
        self._pending_bg_capture: bool = False

        self._build_ui()
        self._refresh_cameras()
        self._render_standby_banner("CAMERA OFFLINE — CLICK 'START CAMERA' TO INITIALIZE")

        # 60Hz UI/VFX tick timer (processes only when new camera frame or active VFX)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(14, 12, 14, 14)
        main_layout.setSpacing(10)

        # Top Header Bar
        header = QFrame()
        header.setObjectName("Panel")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 10, 16, 10)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        lbl_title = QLabel(APP_NAME)
        lbl_title.setObjectName("Title")
        lbl_sub = QLabel(APP_SUBTITLE)
        lbl_sub.setObjectName("Subtitle")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        header_layout.addLayout(title_box)
        header_layout.addStretch()

        self.lbl_phase_badge = QLabel("PHASE: IDLE")
        self.lbl_phase_badge.setStyleSheet(
            f"background:#0E223D; color:{COLORS['accent_cyan']}; "
            f"border:1px solid {COLORS['accent_cyan']}; border-radius:6px; "
            "padding:6px 14px; font-weight:800; font-size:12px; letter-spacing:1px;"
        )
        header_layout.addWidget(self.lbl_phase_badge)

        self.lbl_fps_badge = QLabel("FPS: --")
        self.lbl_fps_badge.setStyleSheet(
            f"background:#0E1A2E; color:{COLORS['success']}; "
            f"border:1px solid {COLORS['border']}; border-radius:6px; "
            "padding:6px 12px; font-weight:800; font-size:12px;"
        )
        header_layout.addWidget(self.lbl_fps_badge)
        main_layout.addWidget(header)

        # Body: Left Viewport + Right Control Sidebar
        body = QHBoxLayout()
        body.setSpacing(12)

        # Left Video Viewport
        viewport_frame = QFrame()
        viewport_frame.setObjectName("Panel")
        vp_layout = QVBoxLayout(viewport_frame)
        vp_layout.setContentsMargins(10, 10, 10, 10)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet(
            f"background-color:#04070D; border:1px solid {COLORS['border']}; border-radius:6px;"
        )
        vp_layout.addWidget(self.video_label, stretch=1)
        body.addWidget(viewport_frame, stretch=3)

        # Right Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Panel")
        sidebar.setFixedWidth(340)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 14, 14, 14)
        sb_layout.setSpacing(12)

        # 1. Camera Controls
        sb_layout.addWidget(self._section_label("OPTICAL SENSOR // WEBCAM"))
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(10, 10, 10, 10)
        cam_layout.setSpacing(8)

        cam_sel_row = QHBoxLayout()
        self.combo_camera = QComboBox()
        self.btn_refresh_cam = QPushButton("↻")
        self.btn_refresh_cam.setFixedWidth(36)
        self.btn_refresh_cam.setToolTip("Rescan available cameras")
        self.btn_refresh_cam.clicked.connect(self._refresh_cameras)
        cam_sel_row.addWidget(self.combo_camera, stretch=1)
        cam_sel_row.addWidget(self.btn_refresh_cam)
        cam_layout.addLayout(cam_sel_row)

        cam_btn_row = QHBoxLayout()
        self.btn_start_cam = QPushButton("START CAMERA")
        self.btn_start_cam.setObjectName("PrimaryBtn")
        self.btn_start_cam.clicked.connect(self._start_camera)

        self.btn_stop_cam = QPushButton("STOP CAMERA")
        self.btn_stop_cam.setObjectName("DangerBtn")
        self.btn_stop_cam.setEnabled(False)
        self.btn_stop_cam.clicked.connect(self._stop_camera)

        cam_btn_row.addWidget(self.btn_start_cam)
        cam_btn_row.addWidget(self.btn_stop_cam)
        cam_layout.addLayout(cam_btn_row)
        sb_layout.addWidget(cam_card)

        # 2. Teleportation Controls
        sb_layout.addWidget(self._section_label("TRANSMISSION CONTROLS"))
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 10, 10, 10)
        ctrl_layout.setSpacing(8)

        tele_row = QHBoxLayout()
        self.btn_teleport = QPushButton("MANUAL TELEPORT")
        self.btn_teleport.setObjectName("PrimaryBtn")
        self.btn_teleport.setEnabled(False)
        self.btn_teleport.clicked.connect(self._manual_teleport)

        self.btn_return = QPushButton("RETURN")
        self.btn_return.setEnabled(False)
        self.btn_return.clicked.connect(self._manual_return)
        tele_row.addWidget(self.btn_teleport)
        tele_row.addWidget(self.btn_return)
        ctrl_layout.addLayout(tele_row)

        self.btn_capture_bg = QPushButton("CALIBRATE CLEAN BACKGROUND")
        self.btn_capture_bg.setEnabled(False)
        self.btn_capture_bg.clicked.connect(self._request_bg_capture)
        ctrl_layout.addWidget(self.btn_capture_bg)
        sb_layout.addWidget(ctrl_card)

        # 3. Telemetry Card
        sb_layout.addWidget(self._section_label("NEURAL TELEMETRY"))
        tel_card = QFrame()
        tel_card.setObjectName("Card")
        tel_layout = QVBoxLayout(tel_card)
        tel_layout.setContentsMargins(10, 10, 10, 10)
        tel_layout.setSpacing(6)

        self.lbl_gesture_status = self._add_telemetry_row(tel_layout, "GESTURE", "OFFLINE")
        self.prog_gesture = QProgressBar()
        self.prog_gesture.setRange(0, 100)
        self.prog_gesture.setValue(0)
        tel_layout.addWidget(self.prog_gesture)

        self.lbl_seg_status = self._add_telemetry_row(tel_layout, "SEGMENTATION", "OFFLINE")
        self.lbl_bg_status = self._add_telemetry_row(tel_layout, "BACKGROUND", "UNINITIALIZED")
        self.lbl_particles = self._add_telemetry_row(tel_layout, "WIND STREAKS", "0")
        sb_layout.addWidget(tel_card)

        # 4. VFX Parameters
        sb_layout.addWidget(self._section_label("VFX PARAMETERS"))
        vfx_card = QFrame()
        vfx_card.setObjectName("Card")
        vfx_layout = QVBoxLayout(vfx_card)
        vfx_layout.setContentsMargins(10, 10, 10, 10)
        vfx_layout.setSpacing(8)

        self.lbl_intensity_val = QLabel("EFFECT INTENSITY: 1.00x")
        self.lbl_intensity_val.setObjectName("TelemetryKey")
        self.slider_intensity = QSlider(Qt.Horizontal)
        self.slider_intensity.setRange(30, 200)
        self.slider_intensity.setValue(100)
        self.slider_intensity.valueChanged.connect(self._on_intensity_changed)
        vfx_layout.addWidget(self.lbl_intensity_val)
        vfx_layout.addWidget(self.slider_intensity)

        self.lbl_speed_val = QLabel("DISAPPEAR SPEED: 1.00x")
        self.lbl_speed_val.setObjectName("TelemetryKey")
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(40, 220)
        self.slider_speed.setValue(100)
        self.slider_speed.valueChanged.connect(self._on_speed_changed)
        vfx_layout.addWidget(self.lbl_speed_val)
        vfx_layout.addWidget(self.slider_speed)

        self.chk_debug = QCheckBox("DEBUG MODE (LANDMARKS & MASK)")
        self.chk_debug.toggled.connect(self._on_debug_toggled)
        vfx_layout.addWidget(self.chk_debug)

        sb_layout.addWidget(vfx_card)
        sb_layout.addStretch()

        body.addWidget(sidebar)
        main_layout.addLayout(body, stretch=1)

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("SectionHeader")
        return lbl

    @staticmethod
    def _add_telemetry_row(parent_layout: QVBoxLayout, key: str, default_val: str) -> QLabel:
        row = QHBoxLayout()
        k_lbl = QLabel(f"{key}:")
        k_lbl.setObjectName("TelemetryKey")
        v_lbl = QLabel(default_val)
        v_lbl.setObjectName("TelemetryVal")
        v_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(k_lbl)
        row.addWidget(v_lbl, stretch=1)
        parent_layout.addLayout(row)
        return v_lbl

    def _refresh_cameras(self) -> None:
        self.combo_camera.clear()
        cams = enumerate_cameras(CameraConfig.max_probe_index)
        if not cams:
            self.combo_camera.addItem("No Camera Detected", -1)
            self.btn_start_cam.setEnabled(False)
        else:
            for idx, label in cams:
                self.combo_camera.addItem(label, idx)
            self.btn_start_cam.setEnabled(not self.camera.is_running)

    def _start_camera(self) -> None:
        cam_idx = self.combo_camera.currentData()
        if cam_idx is None or cam_idx < 0:
            self._render_standby_banner("ERROR: NO CAMERA DETECTED")
            return

        if not self.camera.start(int(cam_idx)):
            self._render_standby_banner(f"CAMERA ERROR: {self.camera.last_error}")
            return

        self.bg_reconstructor.reset()
        self.segmenter.reset()
        self.vfx.reset()
        self.gesture_detector.reset_hold()
        self._last_frame_id = -1
        self._last_tick = time.perf_counter()

        self.btn_start_cam.setEnabled(False)
        self.btn_stop_cam.setEnabled(True)
        self.btn_teleport.setEnabled(True)
        self.btn_return.setEnabled(True)
        self.btn_capture_bg.setEnabled(True)
        self.combo_camera.setEnabled(False)
        self._timer.start()

    def _stop_camera(self) -> None:
        self._timer.stop()
        self.camera.stop()
        self.vfx.reset()

        self.btn_start_cam.setEnabled(self.combo_camera.currentData() not in (None, -1))
        self.btn_stop_cam.setEnabled(False)
        self.btn_teleport.setEnabled(False)
        self.btn_return.setEnabled(False)
        self.btn_capture_bg.setEnabled(False)
        self.combo_camera.setEnabled(True)

        self.lbl_fps_badge.setText("FPS: --")
        self.lbl_phase_badge.setText("PHASE: IDLE")
        self.lbl_gesture_status.setText("OFFLINE")
        self.lbl_seg_status.setText("OFFLINE")
        self.prog_gesture.setValue(0)
        self._render_standby_banner("CAMERA STOPPED — READY")

    def _manual_teleport(self) -> None:
        self.vfx.trigger_teleport()

    def _manual_return(self) -> None:
        self.vfx.trigger_return()

    def _request_bg_capture(self) -> None:
        self._pending_bg_capture = True

    def _on_intensity_changed(self, value: int) -> None:
        val = value / 100.0
        self.vfx.effect_intensity = val
        self.lbl_intensity_val.setText(f"EFFECT INTENSITY: {val:.2f}x")

    def _on_speed_changed(self, value: int) -> None:
        val = value / 100.0
        self.vfx.disappear_speed = val
        self.lbl_speed_val.setText(f"DISAPPEAR SPEED: {val:.2f}x")

    def _on_debug_toggled(self, checked: bool) -> None:
        self._debug_mode = checked

    def _on_tick(self) -> None:
        if not self.camera.is_running:
            if self.camera.last_error:
                self._stop_camera()
                self._render_standby_banner(f"CAMERA ERROR: {self.camera.last_error}")
            return

        ok, frame_bgr, frame_id = self.camera.read()
        if not ok or frame_bgr is None:
            return
        if frame_id == self._last_frame_id and not self.vfx.is_active_sequence:
            return
        self._last_frame_id = frame_id

        now = time.perf_counter()
        dt = max(1e-4, min(0.1, now - self._last_tick))
        self._last_tick = now

        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.9 * self._fps_ema + 0.1 * inst_fps)
        ts_ms = int((now - self._start_time) * 1000.0)

        if self._pending_bg_capture:
            self.bg_reconstructor.capture_clean_frame(frame_bgr)
            self._pending_bg_capture = False

        # Downscale for MediaPipe inference (models internally use ~256px) for high FPS
        h, w = frame_bgr.shape[:2]
        inf_w, inf_h = min(w, 640), min(h, 360)
        small_bgr = cv2.resize(frame_bgr, (inf_w, inf_h), interpolation=cv2.INTER_AREA)
        frame_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # 1. Human Segmentation
        seg: SegmentationResult = self.segmenter.segment(mp_image, ts_ms, target_size=(w, h))

        # 2. Background Reconstruction Update
        need_bg = self.vfx.phase in (
            VFXPhase.DISAPPEARANCE,
            VFXPhase.EMPTY_BACKGROUND,
            VFXPhase.RETURN,
        )
        self.bg_reconstructor.update(
            frame_bgr, seg.binary_mask, seg.person_ratio, freeze_model=need_bg
        )
        bg_frame = (
            self.bg_reconstructor.get_background(frame_bgr, seg.binary_mask)
            if need_bg
            else frame_bgr
        )

        # 3. Gesture Detection
        allow_trigger = self.vfx.phase == VFXPhase.IDLE
        gesture: GestureResult = self.gesture_detector.detect(
            mp_image, ts_ms, dt, allow_trigger=allow_trigger, target_size=(w, h)
        )
        if gesture.triggered and allow_trigger:
            self.vfx.trigger_teleport(gesture.fingertips_px or gesture.forehead_px)

        # 4. VFX Pipeline
        out_bgr = self.vfx.process(frame_bgr, bg_frame, seg, gesture, dt)

        # 5. Optional Debug Overlay
        if self._debug_mode:
            out_bgr = self._draw_debug_overlay(out_bgr, seg, gesture)

        # 6. Update Telemetry & Viewport
        self._update_telemetry(seg, gesture)
        self._display_bgr_frame(out_bgr)

    def _draw_debug_overlay(
        self,
        frame_bgr: np.ndarray,
        seg: SegmentationResult,
        gesture: GestureResult,
    ) -> np.ndarray:
        dbg = frame_bgr.copy()

        # Tint segmentation mask in cyan
        if seg.valid:
            tint = np.zeros_like(dbg)
            tint[:, :, 0] = 255
            tint[:, :, 1] = 200
            mask_w = (seg.soft_mask * 0.25)[:, :, None]
            dbg = np.clip(dbg.astype(np.float32) * (1.0 - mask_w) + tint * mask_w, 0, 255).astype(np.uint8)

        # Draw forehead target zone
        if gesture.forehead_px is not None:
            col = (0, 255, 120) if gesture.near_forehead else (0, 200, 255)
            cv2.circle(dbg, gesture.forehead_px, gesture.forehead_radius_px, col, 2, cv2.LINE_AA)
            cv2.circle(dbg, gesture.forehead_px, 4, col, -1)

        # Draw hand landmarks
        for hand_pts in gesture.hand_landmarks_px:
            for idx, pt in enumerate(hand_pts):
                c = (0, 255, 255) if idx in (8, 12) else (255, 160, 0)
                cv2.circle(dbg, pt, 4 if idx in (8, 12) else 2, c, -1)

        if gesture.fingertips_px is not None:
            cv2.circle(dbg, gesture.fingertips_px, 8, (0, 255, 0), 2)

        return dbg

    def _update_telemetry(self, seg: SegmentationResult, gesture: GestureResult) -> None:
        self.lbl_fps_badge.setText(f"FPS: {self._fps_ema:.1f}")
        self.lbl_phase_badge.setText(self.vfx.phase.value)
        self.lbl_gesture_status.setText(gesture.status_text)
        self.prog_gesture.setValue(int(gesture.hold_progress * 100))

        if seg.valid:
            self.lbl_seg_status.setText(f"ACTIVE ({seg.person_ratio * 100.0:.1f}% BODY)")
        else:
            self.lbl_seg_status.setText("NO MASK")

        bg_stat = self.bg_reconstructor.get_status()
        self.lbl_bg_status.setText(f"{bg_stat.mode_label} ({bg_stat.coverage_pct:.0f}%)")
        self.lbl_particles.setText(str(self.vfx.particles.count))

        # Keep Teleport / Return buttons context-aware
        self.btn_teleport.setEnabled(self.vfx.phase == VFXPhase.IDLE)
        self.btn_return.setEnabled(
            self.vfx.phase in (VFXPhase.EMPTY_BACKGROUND, VFXPhase.DISAPPEARANCE)
        )

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Space and self.camera.is_running:
            if self.vfx.phase == VFXPhase.IDLE:
                self._manual_teleport()
            elif self.vfx.phase in (VFXPhase.EMPTY_BACKGROUND, VFXPhase.DISAPPEARANCE):
                self._manual_return()
        elif event.key() == Qt.Key_D:
            self.chk_debug.toggle()
        elif event.key() == Qt.Key_B and self.camera.is_running:
            self._request_bg_capture()
        else:
            super().keyPressEvent(event)

    def _display_bgr_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        scaled = pix.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled)

    def _render_standby_banner(self, message: str) -> None:
        w, h = 960, 540
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (16, 10, 6)
        cv2.line(canvas, (40, h // 2 - 45), (w - 40, h // 2 - 45), (120, 70, 20), 1)
        cv2.line(canvas, (40, h // 2 + 45), (w - 40, h // 2 + 45), (120, 70, 20), 1)
        text_size, _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tx = max(20, (w - text_size[0]) // 2)
        ty = (h + text_size[1]) // 2
        cv2.putText(
            canvas, message, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 220, 40), 2, cv2.LINE_AA
        )
        self._display_bgr_frame(canvas)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self.camera.stop()
        self.gesture_detector.close()
        self.segmenter.close()
        super().closeEvent(event)
