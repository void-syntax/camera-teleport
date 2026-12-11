<div align="center">

# ⚡ INSTANT TRANSMISSION

**Real-Time Neural Teleportation VFX Engine for Windows**

Inspired by Goku's *Instant Transmission* (*Shunkan Idō*) from Dragon Ball Z — raise two fingers to your forehead and vanish from your webcam feed in a 5-phase anime energy sequence, leaving behind only the live, continuously updating room background.

[![Python 3.12](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%201.3-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![PySide6](https://img.shields.io/badge/UI-PySide6%20Qt6-41CD52?style=for-the-badge&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011-0078D6?style=for-the-badge&logo=windows&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-00F0FF?style=for-the-badge)](LICENSE)

[Download Standalone EXE (Releases)](https://github.com/void-syntax/camera-teleport/releases) • [Build Guide](docs/BUILD.md) • [Architecture](#-architecture)

</div>

---

## ✨ Highlights

- **Zero-Dependency Standalone EXE** — Download `INSTANT_TRANSMISSION.exe` from [Releases](https://github.com/void-syntax/camera-teleport/releases) and run with a double-click on Windows 10/11 (no Python or libraries required).
- **2-Finger Forehead Gesture Recognition** — Powered by MediaPipe `HandLandmarker` (both hands) + `PoseLandmarker` (forehead localization), with thumb/direction anti-false-positive filtering, landmark smoothing, and a `0.50s` hold lock.
- **5-Phase Anime VFX Engine (`dt`-driven)** — Vectorized 4,200-particle system with motion trails, 1/4-res additive Gaussian bloom, anamorphic lens flares, procedural lightning arcs, radial shockwave refraction, chromatic aberration, and smoothstep silhouette dissolve.
- **Live Temporal Background Reconstruction** — Never freezes the last frame and never shows a black screen. Continuously adapts unoccluded room pixels while preserving occluded background behind you, with OpenCV Telea inpainting fallback and border exposure matching.
- **Sci-Fi VFX Control Deck** — Dark futuristic PySide6 interface with real-time FPS telemetry, gesture charge bar, segmentation & background status, intensity/speed sliders, Debug Mode, and hotkeys.

---

## 🎬 5-Phase Cinematic Sequence

| Phase | Name | Visual Effects |
| :--- | :--- | :--- |
| **Phase 1** | **Charging** | Electric cyan fingertip glow, anamorphic flare, swirling ki sparks, crackling lightning arcs near the forehead, pulsing concentric rings, and localized air-distortion warp (`cv2.remap`). |
| **Phase 2** | **Activation** | Cyan-white forehead flash, anime radial speed-lines, expanding shockwave refraction, RGB chromatic aberration, slow-motion time-echo, and a silhouette energy sweep. |
| **Phase 3** | **Disappearance** | Smoothstep silhouette dissolve with white-hot/cyan energy rim, directional motion blur, and thousands of glowing particles bursting outward with motion trails. |
| **Phase 4** | **Empty Background** | Real-time reconstructed room background continues updating live (lighting, curtains, background motion stay active). |
| **Phase 5** | **Return** | Scattered particles swarm and converge back onto the silhouette, triggering a secondary arrival flash and smooth body re-materialization. |

---

## 🚀 Quick Start

### Option A: Standalone Windows EXE (Recommended)

1. Go to [**Releases**](https://github.com/void-syntax/camera-teleport/releases) and download **`INSTANT_TRANSMISSION.exe`**.
2. Double-click `INSTANT_TRANSMISSION.exe` (Windows 10/11 64-bit).
3. Click **START CAMERA**, step out of frame for 1–2 seconds (or click **CALIBRATE CLEAN BACKGROUND**), then raise your index + middle fingers to your forehead!

### Option B: Run from Source

```powershell
git clone https://github.com/void-syntax/camera-teleport.git
cd camera-teleport

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python run.py
```

### Option C: Build Standalone EXE Yourself

```cmd
packaging\build.bat
```

Outputs `dist\INSTANT_TRANSMISSION.exe` (`--onefile --windowed`). See [docs/BUILD.md](docs/BUILD.md) for debug builds (`packaging\build.bat debug`) and log locations.

---

## ⌨️ Controls & Hotkeys

| Action | UI Control | Hotkey |
| :--- | :--- | :--- |
| Trigger Teleport / Return | `MANUAL TELEPORT` / `RETURN` | `Space` |
| Toggle Landmarks & Mask Overlay | `DEBUG MODE` | `D` |
| Snapshot Clean Room Background | `CALIBRATE CLEAN BACKGROUND` | `B` |

---

## 🧩 Architecture

```text
camera-teleport/
├── run.py                                  # Convenience root launcher (`python run.py`)
├── src/
│   └── instant_transmission/
│       ├── __init__.py
│       ├── main.py                         # Entry point, _MEIPASS checks, logging & crash dialog
│       ├── config.py                       # Configuration, sci-fi palette, AppData & model paths
│       ├── core/
│       │   ├── camera.py                   # Threaded DirectShow/MSMF webcam capture
│       │   ├── gesture_detection.py        # MediaPipe Hand + Pose 2-finger gesture engine
│       │   ├── segmentation.py             # MediaPipe ImageSegmenter + temporal EMA smoothing
│       │   └── background_reconstruction.py# Temporal BG model, exposure match & Telea inpaint
│       ├── vfx/
│       │   ├── particles.py                # Vectorized NumPy particle system with trails & bloom
│       │   └── vfx_engine.py               # 5-phase dt-driven cinematic VFX state machine
│       └── ui/
│           └── interface.py                # Dark futuristic PySide6 HUD & telemetry
├── models/                                 # Bundled MediaPipe .task / .tflite models
├── packaging/
│   ├── INSTANT_TRANSMISSION.spec           # PyInstaller onefile spec
│   ├── build.bat                           # Automated release/debug EXE builder
│   └── requirements-build.txt              # Build dependencies (PyInstaller)
├── docs/
│   └── BUILD.md                            # Packaging & troubleshooting guide
├── tests/
│   └── test_pipeline.py                    # End-to-end pipeline & UI verification tests
├── requirements.txt
└── LICENSE
```

---

## 🛠️ Tech Stack

- **Computer Vision**: OpenCV `5.1`, MediaPipe Tasks `1.3` (`HandLandmarker`, `PoseLandmarker`, `ImageSegmenter`)
- **VFX & Math**: NumPy `2.5` (vectorized particle trails, bloom, chromatic aberration, `cv2.remap` warps)
- **Desktop UI**: PySide6 (Qt 6)
- **Packaging**: PyInstaller (`--onefile --windowed`)

---

<div align="center">
Made with ⚡ by <a href="https://github.com/void-syntax">Asim Mammadrzayev</a>
</div>
