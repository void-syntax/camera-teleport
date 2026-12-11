"""
Configuration and constants for the INSTANT TRANSMISSION VFX application.
"""

from __future__ import annotations

import logging
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "INSTANT TRANSMISSION"
APP_SUBTITLE = "NEURAL TELEPORTATION VFX ENGINE v1.0"

IS_FROZEN = getattr(sys, "frozen", False)
RESOURCE_DIR = (
    Path(sys._MEIPASS)  # type: ignore[attr-defined]
    if IS_FROZEN and hasattr(sys, "_MEIPASS")
    else Path(__file__).resolve().parents[2]
)
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parents[2]
MODELS_DIR = RESOURCE_DIR / "models"

# Store user settings, logs, and fallback downloads outside sys._MEIPASS
USER_DATA_DIR = Path(os.environ.get("LOCALAPPDATA", str(APP_DIR))) / "INSTANT_TRANSMISSION"
LOG_DIR = USER_DATA_DIR / "logs"
LOG_FILE = LOG_DIR / "instant_transmission.log"


def get_resource_path(relative_path: str | Path) -> Path:
    """Resolve a bundled resource path cleanly in both source and PyInstaller modes."""
    return RESOURCE_DIR / relative_path


def setup_logging(debug_console: bool = False) -> logging.Logger:
    """Configure persistent file logging outside _MEIPASS (and console when enabled)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ]
    if debug_console or not IS_FROZEN:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("instant_transmission")

MODEL_SPECS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
}


@dataclass
class CameraConfig:
    default_index: int = 0
    width: int = 960
    height: int = 540
    target_fps: int = 30
    max_probe_index: int = 5
    mirror: bool = True


@dataclass
class GestureConfig:
    hold_duration_sec: float = 0.50
    grace_period_sec: float = 0.14
    forehead_radius_scale: float = 1.45
    min_hand_confidence: float = 0.5
    min_pose_confidence: float = 0.5
    cooldown_sec: float = 1.2


@dataclass
class SegmentationConfig:
    threshold: float = 0.48
    temporal_alpha: float = 0.65
    feather_kernel_size: int = 11
    morph_kernel_size: int = 5


@dataclass
class BackgroundConfig:
    empty_person_ratio_threshold: float = 0.018
    initial_learn_rate: float = 0.25
    dynamic_learn_rate: float = 0.035
    dilation_margin_px: int = 22
    inpaint_radius: int = 7
    inpaint_scale: float = 0.5


@dataclass
class VFXConfig:
    charging_duration: float = 0.85
    activation_duration: float = 0.55
    disappearance_duration: float = 1.15
    return_duration: float = 1.10
    max_particles: int = 4200
    default_intensity: float = 1.0
    default_speed: float = 1.0


# Sci-Fi UI Color Palette
COLORS = {
    "bg_dark": "#060A12",
    "bg_panel": "#0B1220",
    "bg_card": "#101A2E",
    "border": "#1B3358",
    "accent_blue": "#00A8FF",
    "accent_cyan": "#00F0FF",
    "accent_glow": "#38BDF8",
    "text_primary": "#E6F4FF",
    "text_secondary": "#7CA0C4",
    "success": "#00E676",
    "warning": "#FFB300",
    "danger": "#FF3D71",
}


def ensure_models(progress_callback=None) -> dict[str, Path]:
    """
    Ensure all required MediaPipe model files exist.
    In frozen PyInstaller builds, checks bundled _MEIPASS/models first, then
    USER_DATA_DIR/models, downloading only if missing.
    """
    paths: dict[str, Path] = {}
    fallback_dir = USER_DATA_DIR / "models"

    for filename, url in MODEL_SPECS.items():
        bundled = MODELS_DIR / filename
        if bundled.exists() and bundled.stat().st_size > 0:
            paths[filename] = bundled
            continue

        user_target = fallback_dir / filename
        if user_target.exists() and user_target.stat().st_size > 0:
            paths[filename] = user_target
            continue

        if IS_FROZEN:
            raise FileNotFoundError(
                f"Required AI model '{filename}' was not found in bundled resources:\n{MODELS_DIR}"
            )

        fallback_dir.mkdir(parents=True, exist_ok=True)
        if progress_callback:
            progress_callback(f"Downloading {filename}...")
        tmp_path = fallback_dir / f"{filename}.tmp"
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, user_target)
        paths[filename] = user_target
    return paths
