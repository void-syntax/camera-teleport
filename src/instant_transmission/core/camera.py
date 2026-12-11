"""
Low-latency threaded webcam capture and device enumeration for Windows 10/11.
"""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional

import cv2
import numpy as np

from instant_transmission.config import CameraConfig


def enumerate_cameras(max_index: int = 5) -> list[tuple[int, str]]:
    """Probe available camera indices and return list of (index, label)."""
    available: list[tuple[int, str]] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    prev_level = None
    if hasattr(cv2, "getLogLevel") and hasattr(cv2, "setLogLevel"):
        prev_level = cv2.getLogLevel()
        cv2.setLogLevel(0)
    try:
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened() and backend != cv2.CAP_ANY:
                cap.release()
                cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    available.append((idx, f"Camera {idx} ({w}x{h})"))
                cap.release()
    finally:
        if prev_level is not None:
            cv2.setLogLevel(prev_level)
    return available


class CameraStream:
    """Asynchronous webcam capture thread keeping only the freshest frame."""

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._timestamp: float = 0.0
        self._last_error: str = ""
        self._camera_index: int = self.config.default_index

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def camera_index(self) -> int:
        return self._camera_index

    def start(self, camera_index: Optional[int] = None) -> bool:
        """Open the webcam and start the background capture loop."""
        self.stop()
        if camera_index is not None:
            self._camera_index = camera_index

        self._last_error = ""
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self._camera_index, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self._camera_index, cv2.CAP_ANY)

        if not cap.isOpened():
            cap.release()
            self._last_error = f"Unable to open camera index {self._camera_index}."
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            self._last_error = f"Camera {self._camera_index} opened but returned no frames."
            return False

        if self.config.mirror:
            first_frame = cv2.flip(first_frame, 1)

        with self._lock:
            self._frame = first_frame
            self._frame_id = 1
            self._timestamp = time.perf_counter()

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while self._running and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    self._last_error = f"Camera {self._camera_index} disconnected."
                    self._running = False
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            if self.config.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._timestamp = time.perf_counter()

    def read(self) -> tuple[bool, Optional[np.ndarray], int]:
        """Return (ok, bgr_frame_copy, frame_id)."""
        with self._lock:
            if self._frame is None:
                return False, None, 0
            return True, self._frame.copy(), self._frame_id

    def stop(self) -> None:
        """Stop capture thread and release camera handle."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._frame = None
            self._frame_id = 0
