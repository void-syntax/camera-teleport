@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0\.."

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

if /I "%~1"=="debug" (
    set "DEBUG_BUILD=1"
    set "IT_DEBUG_CONSOLE=1"
    echo [BUILD] Building DEBUG executable with console...
) else (
    set "DEBUG_BUILD=0"
    echo [BUILD] Building RELEASE windowed onefile executable...
)

echo [BUILD] Cleaning previous build artifacts...
if exist build rmdir /s /q build
if /I "%DEBUG_BUILD%"=="1" (
    if exist dist\INSTANT_TRANSMISSION_DEBUG.exe del /f /q dist\INSTANT_TRANSMISSION_DEBUG.exe
) else (
    if exist dist\INSTANT_TRANSMISSION.exe del /f /q dist\INSTANT_TRANSMISSION.exe
)

echo [BUILD] Verifying build dependencies...
"%PYTHON_EXE%" -m pip install -r packaging\requirements-build.txt --quiet
if errorlevel 1 (
    echo [ERROR] Failed to install build dependencies.
    exit /b 1
)

echo [BUILD] Running PyInstaller...
"%PYTHON_EXE%" -m PyInstaller --clean --noconfirm --workpath build --distpath dist packaging\INSTANT_TRANSMISSION.spec
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    exit /b 1
)

echo [BUILD] Done! Output in dist\
dir dist\*.exe
endlocal
