@echo off
:: Launch UltraSinger GUI on Windows
:: The folder and variable changes below stay inside this launcher; a Command
:: Prompt that runs it keeps its own after the GUI closes
setlocal
cd /d "%~dp0"

:: Prefer the uv that the install and update scripts install: an older uv found
:: earlier on PATH (e.g. one installed with pip) may rewrite uv.lock in an old format
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

:: The environment that the install script created is enough to start the GUI
:: when it works and has the GUI packages (Qt with WebEngine); uv is only needed otherwise (it
:: then creates or completes the environment)
set "USE_VENV="
if defined UV_PROJECT_ENVIRONMENT goto check_uv
if not exist ".venv\Scripts\python.exe" goto check_uv
".venv\Scripts\python.exe" -c "import PySide6.QtWebEngineWidgets" >nul 2>&1 && set "USE_VENV=1"
if defined USE_VENV goto check_ffmpeg

:check_uv

:: Check if uv is available
where uv >nul 2>&1
if errorlevel 1 (
    echo ============================================================
    echo  ERROR: uv is not installed or not in PATH.
    echo ============================================================
    echo.
    echo  The GUI requires uv ^(Python package manager^).
    echo.
    echo  You need to run the installation script first:
    echo.
    echo    install\CPU\windows_cpu.bat       ^(CPU-only^)
    echo    install\CUDA\windows_cuda_gpu.bat ^(NVIDIA GPU with CUDA^)
    echo.
    echo  The install script will install uv automatically.
    echo  Or install manually: https://docs.astral.sh/uv/getting-started/installation/
    echo.
    echo  Prerequisites:
    echo    - Python 3.12 or 3.13  https://www.python.org/downloads/
    echo    - ffmpeg in PATH       https://www.ffmpeg.org/download.html
    echo.
    echo  See README.md section "How to use this source code" for details.
    echo ============================================================
    pause
    exit /b 1
)

:check_ffmpeg
:: Check if ffmpeg is available
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo ============================================================
    echo  WARNING: ffmpeg not found in PATH.
    echo ============================================================
    echo.
    echo  UltraSinger requires ffmpeg for audio/video processing.
    echo  Download: https://www.ffmpeg.org/download.html
    echo  Make sure ffmpeg.exe is in your system PATH.
    echo ============================================================
    echo.
)

set UV_LINK_MODE=copy
:: Suppress compile-time SyntaxWarnings from third-party packages (e.g. pydub)
set PYTHONWARNINGS=ignore::SyntaxWarning
echo Starting UltraSinger GUI...
if not defined USE_VENV goto run_with_uv
:: Start with the environment's Python, which the install and update scripts
:: keep up to date: no uv run for each start, so security software does not
:: hold or report the uv executable each time
set "VIRTUAL_ENV=%CD%\.venv"
set "PATH=%CD%\.venv\Scripts;%PATH%"
".venv\Scripts\python.exe" src\gui_main.py
exit /b %errorlevel%

:run_with_uv
uv run --extra gui python src/gui_main.py
