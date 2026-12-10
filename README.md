# INSTANT TRANSMISSION

Real-time computer vision & cinematic VFX application inspired by Goku's **Instant Transmission** (*Shunkan Idō*) from Dragon Ball Z. When you raise your index and middle fingers to your forehead for ~0.5 seconds, a 5-phase energy sequence disintegrates your silhouette into thousands of glowing cyan/blue particles, revealing the live, continuously updating room background behind you.

## Key Features

- **Low-Latency Webcam Pipeline**: Threaded DirectShow/MSMF capture with camera enumeration and hot-selection.
- **Instant Transmission Gesture Recognition**:
  - Powered by MediaPipe `HandLandmarker` (2-hand support) + `PoseLandmarker` (forehead localization).
  - Requires index and middle fingers extended together, ring and pinky curled, and fingertips positioned near the forehead for 0.50s (with anti-flicker grace window and cooldown).
- **Real-Time Human Segmentation**: MediaPipe `ImageSegmenter` (`selfie_segmenter.tflite`) with temporal EMA smoothing, morphological cleanup, and feathered alpha edges.
- **Temporal & Hybrid Background Reconstruction**:
  - Automatically accumulates clean empty-room background frames when no person is present.
  - Continuously adapts unoccluded background regions so lighting, curtains, and room activity stay live (never a black screen or frozen frame).
  - Uses downscaled OpenCV Telea inpainting (`cv2.inpaint`) as a fallback for any never-observed occluded regions, plus manual **Calibrate Clean Background** support.
- **5-Phase Cinematic VFX Engine** (`dt`-driven):
  1. **Phase 1 — Charging**: Electric blue fingertip glow, swirling ki particles, procedural lightning arcs, pulsing concentric energy rings, and localized air-distortion warp.
  2. **Phase 2 — Activation**: Bright cyan-white forehead flash, expanding radial shockwave refraction, chromatic aberration, brief slow-motion time-echo, and body energy sweep.
  3. **Phase 3 — Disappearance**: Silhouette dissolves into thousands of glowing cyan/blue/white particles with motion trails, additive bloom, and directional motion blur.
  4. **Phase 4 — Empty Background**: Live updating room background with zero person silhouette.
  5. **Phase 5 — Return**: Converging particle swarm, secondary energy flash, and smooth body re-materialization.
- **Sci-Fi PySide6 Interface**: Dark futuristic HUD with live FPS, phase badge, gesture charge bar, segmentation & background status, intensity/speed sliders, manual Teleport/Return triggers, and Debug Mode.

## Project Structure

```text
teleport/
├── main.py                        # Application entry point
├── config.py                      # Configuration, palette, and model auto-downloader
├── camera.py                      # Threaded webcam capture & device enumeration
├── gesture_detection.py           # MediaPipe Hand + Pose gesture recognition
├── segmentation.py                # MediaPipe ImageSegmenter + temporal smoothing
├── background_reconstruction.py   # Temporal background model + OpenCV inpainting
├── particles.py                   # Vectorized particle system with trails & bloom
├── vfx_engine.py                  # 5-phase dt-driven cinematic VFX state machine
├── interface.py                   # PySide6 dark sci-fi UI
├── requirements.txt
└── models/                        # MediaPipe .task / .tflite models (auto-downloaded if missing)
```

## Installation & Running (Windows 10/11)

1. Create and activate a Python 3.11+ virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the application:
   ```powershell
   python main.py
   ```

> **Note:** On first launch, if `models/` does not already contain `hand_landmarker.task`, `pose_landmarker_lite.task`, and `selfie_segmenter.tflite`, `config.py` will automatically download them from the official Google MediaPipe storage.

## Usage Tips

- For the cleanest background removal, step out of the frame for 1–2 seconds after clicking **START CAMERA** (or click **CALIBRATE CLEAN BACKGROUND** while the room is empty) so the background model locks onto your room.
- Hold your index + middle fingers together near your forehead for ~0.5 seconds to trigger Instant Transmission, or use **MANUAL TELEPORT** / **RETURN** in the sidebar.
- Toggle **DEBUG MODE** to inspect hand landmarks, forehead target zone, and the live segmentation mask.
