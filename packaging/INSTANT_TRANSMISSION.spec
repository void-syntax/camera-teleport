# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for INSTANT TRANSMISSION (onefile Windows executable).
Set DEBUG_BUILD=1 in the environment to build with a diagnostic console.
"""

import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

DEBUG_BUILD = os.environ.get("DEBUG_BUILD", "0") == "1"
APP_EXE_NAME = "INSTANT_TRANSMISSION_DEBUG" if DEBUG_BUILD else "INSTANT_TRANSMISSION"

ROOT_DIR = os.path.abspath(os.path.join(SPECPATH, ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

block_cipher = None

datas = [
    (os.path.join(MODELS_DIR, "hand_landmarker.task"), "models"),
    (os.path.join(MODELS_DIR, "pose_landmarker_lite.task"), "models"),
    (os.path.join(MODELS_DIR, "selfie_segmenter.tflite"), "models"),
]
datas += collect_data_files("mediapipe")

binaries = []
binaries += collect_dynamic_libs("mediapipe")

hiddenimports = [
    "cv2",
    "numpy",
    "mediapipe",
    "mediapipe.tasks",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.core",
    "mediapipe.tasks.python.vision",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "instant_transmission",
    "instant_transmission.config",
    "instant_transmission.main",
    "instant_transmission.core",
    "instant_transmission.core.camera",
    "instant_transmission.core.gesture_detection",
    "instant_transmission.core.segmentation",
    "instant_transmission.core.background_reconstruction",
    "instant_transmission.vfx",
    "instant_transmission.vfx.particles",
    "instant_transmission.vfx.vfx_engine",
    "instant_transmission.ui",
    "instant_transmission.ui.interface",
]
hiddenimports += collect_submodules("mediapipe.tasks")

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "tkinter",
    "pytest",
    "IPython",
    "scipy",
    "pandas",
]

a = Analysis(
    [os.path.join(ROOT_DIR, "run.py")],
    pathex=[ROOT_DIR, SRC_DIR],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=APP_EXE_NAME,
    debug=DEBUG_BUILD,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=DEBUG_BUILD,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
