#!/bin/bash
# Launch UltraSinger GUI on macOS

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer the uv that the install and update scripts install: an older uv found
# earlier on PATH (e.g. one installed with pip) may rewrite uv.lock in an old format
export PATH="$HOME/.local/bin:$PATH"

# The environment that the install script created is enough to start the GUI
# when it works and has the GUI packages (Qt with WebEngine); uv is only needed otherwise (it then
# creates or completes the environment)
USE_VENV=""
if [ -z "$UV_PROJECT_ENVIRONMENT" ] && [ -x .venv/bin/python ] &&
        .venv/bin/python -c "import PySide6.QtWebEngineWidgets" &> /dev/null; then
    USE_VENV=1
fi

# Check if uv is available
if [ -z "$USE_VENV" ] && ! command -v uv &> /dev/null; then
    echo "============================================================"
    echo " ERROR: uv is not installed or not in PATH."
    echo "============================================================"
    echo ""
    echo " The GUI requires uv (Python package manager)."
    echo ""
    echo " You need to run the installation script first:"
    echo ""
    echo "   install/CPU/macos_cpu.sh"
    echo ""
    echo " The install script will install uv automatically."
    echo " Or install manually: curl -LsSf https://astral.sh/uv/0.12.24/install.sh | sh"
    echo ""
    echo " Prerequisites:"
    echo "   - Python 3.12 or 3.13  https://www.python.org/downloads/"
    echo "   - ffmpeg in PATH       https://www.ffmpeg.org/download.html"
    echo "     (or: brew install ffmpeg)"
    echo ""
    echo " Note: macOS uses CPU-only mode (Apple Silicon does not"
    echo "       support NVIDIA CUDA)."
    echo ""
    echo " See README.md section \"How to use this source code\" for details."
    echo "============================================================"
    exit 1
fi

# Check if ffmpeg is available
if ! command -v ffmpeg &> /dev/null; then
    echo "============================================================"
    echo " WARNING: ffmpeg not found in PATH."
    echo "============================================================"
    echo ""
    echo " UltraSinger requires ffmpeg for audio/video processing."
    echo " Install: brew install ffmpeg"
    echo " Or download: https://www.ffmpeg.org/download.html"
    echo "============================================================"
    echo ""
fi

# Suppress compile-time SyntaxWarnings from third-party packages (e.g. pydub)
export PYTHONWARNINGS="ignore::SyntaxWarning"
echo "Starting UltraSinger GUI..."
if [ -n "$USE_VENV" ]; then
    # Start with the environment's Python, which the install and update
    # scripts keep up to date: no uv run for each start
    export VIRTUAL_ENV="$SCRIPT_DIR/.venv"
    export PATH="$VIRTUAL_ENV/bin:$PATH"
    exec .venv/bin/python src/gui_main.py
fi
uv run --extra gui python src/gui_main.py
