#!/bin/bash
set -e

cd "$(dirname "$0")"
cd ../..

# Set link mode to copy to avoid hardlink warnings
export UV_LINK_MODE=copy

# Install uv if not already installed (a fixed, reviewed release of its
# installer; uv can update itself later with "uv self update")
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/0.12.24/install.sh | sh
    # Update PATH for current session
    export PATH="$HOME/.local/bin:$PATH"
fi

# Verify uv is available
if ! command -v uv &> /dev/null; then
    echo "Error: uv could not be found or installed"
    echo "Please ensure your shell PATH includes ~/.local/bin"
    exit 1
fi

echo "uv version:"
uv --version

# Some dependencies are built from source: check for a C compiler and the
# Python headers now instead of failing deep in the build
bash install/helpers/check_build_tools.sh

# --- Keep the previous installation until the new one works -----------------
# pyproject.toml, uv.lock and .venv are only replaced once the new environment
# is built: if anything below fails (offline, a build error), the previous
# installation is restored and keeps working.
BACKUP_DIR="$(mktemp -d)"
cp -f pyproject.toml uv.lock "$BACKUP_DIR/"
WAS_PROTECTED=""
if git ls-files -v pyproject.toml 2>/dev/null | grep -q '^S'; then
    WAS_PROTECTED=1
fi
VENV_MOVED=""
NEW_VENV=""
GPU_RECORD_SAVED=""
restore_previous_install() {
    rc=$?
    set +e  # every restore step is best effort, none may end it early
    if [ "$rc" -ne 0 ]; then
        echo ""
        echo "Installation failed - restoring the previous installation..."
        if [ -n "$VENV_MOVED" ]; then
            # mv only into a free name: it would put .venv.old inside a leftover .venv
            if ! { rm -rf .venv && mv .venv.old .venv; }; then
                echo "The previous environment could not be put back and is kept in"
                echo ".venv.old - rename it to .venv once no program uses the folder."
            fi
        elif [ -n "$NEW_VENV" ]; then
            # a first installation: the launchers would try to use a half-built .venv
            rm -rf .venv
        fi
        cp -f "$BACKUP_DIR/pyproject.toml" "$BACKUP_DIR/uv.lock" .
        if [ -n "$GPU_RECORD_SAVED" ]; then
            # the GPU build record goes back with the installation it belongs to;
            # a record still in place is the saved one, nothing else is written
            if [ ! -e .ultrasinger-gpu-build ] && [ ! -L .ultrasinger-gpu-build ]; then
                saved_build="$(head -n 1 "$BACKUP_DIR/gpu-build" | tr -d '[:space:]')"
                if ! write_gpu_build_record "$saved_build"; then
                    echo "The GPU build record could not be put back. The next update writes it"
                    echo "again; or create the file .ultrasinger-gpu-build with this line:"
                    echo "$saved_build"
                fi
            fi
        fi
        if [ -n "$WAS_PROTECTED" ]; then
            git update-index --skip-worktree pyproject.toml uv.lock 2>/dev/null || true
        fi
    fi
    rm -rf "$BACKUP_DIR"
    # keep the script's own exit status (the trap's last command would set it)
    exit "$rc"
}
trap restore_previous_install EXIT
# The CPU build replaces the GPU one: no GPU build for install/update.sh to put
# back. The record goes first, before pyproject.toml is changed: an install
# stopped at any later point leaves no record beside a CPU pyproject.toml for
# the next update to take for an unfinished GPU update. It is saved with the
# rest of the backup, and a failed run puts it back.
. install/helpers/gpu_build_record.sh
if [ -d .ultrasinger-gpu-build ]; then
    echo "Error: .ultrasinger-gpu-build is a folder - remove it, or the next update"
    echo "puts the GPU build back."
    exit 1
fi
if [ -e .ultrasinger-gpu-build ] || [ -L .ultrasinger-gpu-build ]; then
    if [ -f .ultrasinger-gpu-build ]; then
        cp -f .ultrasinger-gpu-build "$BACKUP_DIR/gpu-build"
        GPU_RECORD_SAVED=1
    fi
    rm -f .ultrasinger-gpu-build 2>/dev/null || true
    if [ -e .ultrasinger-gpu-build ] || [ -L .ultrasinger-gpu-build ]; then
        echo "Error: could not remove .ultrasinger-gpu-build - delete it, or the next update"
        echo "puts the GPU build back."
        exit 1
    fi
fi

# Clear skip-worktree flags if previously set by a GPU install script
# (allows git to manage these files normally again since CPU is the default)
if command -v git &> /dev/null && git rev-parse --is-inside-work-tree &> /dev/null; then
    git update-index --no-skip-worktree pyproject.toml 2>/dev/null || true
    git update-index --no-skip-worktree uv.lock 2>/dev/null || true
fi

# Ensure PyTorch index is set to CPU in pyproject.toml
# (restores default if previously changed by a GPU install script)
sed -i '' 's|whl/cu[0-9]*|whl/cpu|; s|whl/rocm[0-9.]*|whl/cpu|' pyproject.toml

# Regenerate lockfile with CPU PyTorch index and the newest yt-dlp (video
# platforms change often, so the yt-dlp pinned in uv.lock soon fails to
# download; if the upgrade is not possible, e.g. offline, keep the pin), then sync
echo "Resolving dependencies..."
if ! uv lock --upgrade-package yt-dlp; then
    echo "Warning: could not upgrade yt-dlp - keeping the version from uv.lock."
    uv lock
fi

# Build the environment from scratch (clean state, e.g. when switching between
# CPU and CUDA); the previous one waits in .venv.old until the new one is done.
if [ -d .venv.old ]; then
    # Left over from an interrupted run: keep .venv only if it was completed
    # (it has the marker written below), else go back to the previous one
    if [ -f .venv/.ultrasinger-complete ]; then
        rm -rf .venv.old
    else
        rm -rf .venv
        mv .venv.old .venv
    fi
fi
if [ -d .venv ]; then
    mv .venv .venv.old
    VENV_MOVED=1
else
    # no environment to put back if this run fails: the incomplete one it
    # leaves behind is removed instead
    NEW_VENV=1
fi
echo "Syncing dependencies (core + GUI + scoring + PO-token plugin)..."
uv sync --extra gui --extra scoring --extra potoken
# The new environment is complete: mark it, nothing is restored from here on
touch .venv/.ultrasinger-complete
trap - EXIT
rm -rf .venv.old "$BACKUP_DIR"

# Set up the PO-token provider (Node.js) for full-quality video downloads
POT_RC=0
bash install/helpers/setup_potoken_provider.sh "install/CPU/macos_cpu.sh" || POT_RC=$?

echo ""
echo "Installation completed."
if [ "$POT_RC" = "0" ]; then
    echo "Full-quality video downloads are enabled."
else
    echo "NOTE: full-quality video downloads are NOT enabled yet -"
    echo "see the PO-token provider section above for what to do."
fi
echo ""
echo "To run UltraSinger:"
echo "  source .venv/bin/activate"
echo "  cd src"
echo "  python UltraSinger.py"
