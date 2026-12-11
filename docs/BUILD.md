# Building INSTANT TRANSMISSION (Standalone Windows EXE)

This guide explains how to package **INSTANT TRANSMISSION** into a single standalone Windows executable (`dist/INSTANT_TRANSMISSION.exe`) using PyInstaller.

## Prerequisites

- Windows 10 / 11 (64-bit)
- Python 3.11+ (3.12 recommended)
- All 3 MediaPipe models present in `models/`:
  - `models/hand_landmarker.task`
  - `models/pose_landmarker_lite.task`
  - `models/selfie_segmenter.tflite`

## One-Command Release Build

Run from the repository root:

```cmd
packaging\build.bat
```

This cleans old `build/` artifacts, verifies `packaging\requirements-build.txt`, and builds:
- `dist\INSTANT_TRANSMISSION.exe` (windowed `--onefile`, no console window).

## Debug Build (With Console)

To build a diagnostic executable with an attached console window:

```cmd
packaging\build.bat debug
```

This outputs:
- `dist\INSTANT_TRANSMISSION_DEBUG.exe`

## Logs & User Data

Runtime logs are written outside PyInstaller's temporary `_MEIPASS` directory at:
`%LOCALAPPDATA%\INSTANT_TRANSMISSION\logs\instant_transmission.log`
