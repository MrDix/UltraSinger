#!/bin/bash
# Update an existing UltraSinger installation.
#
# Handles the GPU case (CUDA or ROCm build) where the installer protects
# pyproject.toml and uv.lock with git skip-worktree: a plain "git pull"
# refuses to update those files. This script backs the protected files up,
# temporarily lifts the protection, pulls, re-applies the GPU configuration
# and restores the protection - then syncs dependencies (without rebuilding
# the venv from scratch). If any step fails, the backed-up files and the
# protection are restored, so a failed update never leaves a GPU install
# half-converted to CPU.
#
# Every update also locks the newest yt-dlp release: video platforms change
# their internals often, so the yt-dlp version pinned in uv.lock soon fails to
# download. If that upgrade is not possible (e.g. offline), the pinned version
# is kept.

set -e
# Capture the script directory BEFORE cd'ing away, so helper paths resolve
# correctly regardless of the caller's working directory.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."
echo "Current directory: $(pwd)"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v git >/dev/null 2>&1; then
    echo "Error: git is required to update."
    exit 1
fi

# --- Ensure ffmpeg is present (same check as the installer) ------------------
if [ -f "$SCRIPT_DIR/helpers/ensure_ffmpeg.sh" ]; then
    bash "$SCRIPT_DIR/helpers/ensure_ffmpeg.sh" || true
fi

# --- Detect whether this is a protected GPU install (CUDA or ROCm build) ------
IS_CUDA=""
if git ls-files -v pyproject.toml 2>/dev/null | grep -q '^S'; then
    IS_CUDA=1
fi
if grep -Eq 'whl/(cu|rocm)' pyproject.toml 2>/dev/null; then
    IS_CUDA=1
fi
# The GPU build the GPU installer and every update record in
# .ultrasinger-gpu-build (the CPU installers remove it). A stopped update or a
# failed write can leave pyproject.toml without its GPU index; the file then
# tells which build to put back.
. "$SCRIPT_DIR/helpers/gpu_build_record.sh"  # GPU_BUILD_FILE, write_gpu_build_record
SAVED_BUILD=""
if [ -f "$GPU_BUILD_FILE" ]; then
    SAVED_BUILD="$(head -n1 "$GPU_BUILD_FILE" | tr -d '[:space:]')"
    printf '%s' "$SAVED_BUILD" | grep -Eqx 'cu[0-9]+|rocm[0-9.]+' || SAVED_BUILD=""
fi
if [ -z "$IS_CUDA" ] && [ -n "$SAVED_BUILD" ]; then
    IS_CUDA=1
    echo "pyproject.toml has no GPU index, but this installation uses the $SAVED_BUILD build"
    echo "of PyTorch (an earlier update did not finish): the update puts it back. To stay"
    echo "on the CPU build, delete $GPU_BUILD_FILE and run the update again."
fi
# The GPU variant of the PyTorch index (cu128, cu126 for an older NVIDIA GPU,
# rocm7.2 for an AMD GPU), put back after the pull
CUDA_VARIANT="$(grep -oE 'whl/(cu[0-9]+|rocm[0-9.]+)' pyproject.toml 2>/dev/null | head -n1 | cut -d/ -f2)"
CUDA_VARIANT="${CUDA_VARIANT:-${SAVED_BUILD:-cu128}}"
# Records the GPU build (see helpers/gpu_build_record.sh)
record_gpu_build() {
    [ "$SAVED_BUILD" = "$1" ] && return 0
    write_gpu_build_record "$1" && SAVED_BUILD="$1"
}
# Before the GPU configuration is reset for the pull, the record must hold the
# build: a run stopped after the reset then still finds it.
if [ -n "$IS_CUDA" ] && ! record_gpu_build "$CUDA_VARIANT"; then
    echo "Error: could not record the GPU build ($CUDA_VARIANT) in $GPU_BUILD_FILE."
    echo "Nothing was changed. Make the folder writable and run the update again."
    exit 1
fi
# The compute capabilities of the GPUs (see below) are read before the GPU
# configuration is reset for the pull, so a run stopped while nvidia-smi is
# slow still finds a GPU installation. One query gives both values.
GPU_QUERIED=""
HIGHEST_CAPABILITY=""
LOWEST_CAPABILITY=""
if [ -n "$IS_CUDA" ] && [ -z "${ULTRASINGER_PYTORCH_INDEX:-}" ] \
        && { [ "$CUDA_VARIANT" = "cu128" ] || [ "$CUDA_VARIANT" = "cu126" ]; } \
        && [ -f "$SCRIPT_DIR/helpers/cuda_variant.sh" ]; then
    GPU_QUERIED=1
    echo "Checking the compute capability of the GPU..."
    read -r HIGHEST_CAPABILITY LOWEST_CAPABILITY <<EOF_CAPABILITIES
$(bash "$SCRIPT_DIR/helpers/cuda_variant.sh" --capabilities)
EOF_CAPABILITIES
fi

# --- Failure safety: back up the protected files, restore them on any error --
BACKUP_DIR=""
KEEP_BACKUP=""
PULLED=""
cleanup() {
    rc=$?
    if [ "$rc" -ne 0 ] && [ -n "$IS_CUDA" ] && [ -n "$BACKUP_DIR" ]; then
        echo ""
        echo "Update failed - restoring the previous GPU configuration..."
        cp -f "$BACKUP_DIR/pyproject.toml" pyproject.toml 2>/dev/null || true
        cp -f "$BACKUP_DIR/uv.lock" uv.lock 2>/dev/null || true
        git update-index --skip-worktree pyproject.toml 2>/dev/null || true
        git update-index --skip-worktree uv.lock 2>/dev/null || true
    fi
    if [ "$rc" -ne 0 ] && [ -n "$PULLED" ]; then
        echo ""
        echo "The update is incomplete: the code was updated, but the Python"
        echo "packages could not be brought up to date with it, so UltraSinger may"
        echo "fail to start or to work. Fix the problem shown above (e.g. no"
        echo "internet connection, proxy settings, files locked by a running"
        echo "UltraSinger) and run install/update.sh again. If it keeps failing,"
        echo "install/auto_install.sh builds the environment anew."
    fi
    if [ -n "$BACKUP_DIR" ] && [ -z "$KEEP_BACKUP" ]; then
        rm -rf "$BACKUP_DIR"
    fi
    # keep the script's own exit status (the trap's last command would set it)
    exit "$rc"
}
trap cleanup EXIT

if [ -n "$IS_CUDA" ]; then
    echo "Protected GPU install detected - lifting the pyproject/uv.lock"
    echo "protection for the update..."
    BACKUP_DIR="$(mktemp -d)"
    cp -f pyproject.toml uv.lock "$BACKUP_DIR/"
    git update-index --no-skip-worktree pyproject.toml 2>/dev/null || true
    git update-index --no-skip-worktree uv.lock 2>/dev/null || true
    # Only the PyTorch index line is carried over to the new pyproject.toml:
    # say so, and keep a copy, when the file has other local changes. A file
    # put back by an update that failed after its pull is the version of the
    # commit before that pull (ORIG_HEAD) plus the index line: no change.
    only_the_index_differs() {  # $@ = the commit to compare with (default: the index)
        local changes
        changes="$(git diff --numstat "$@" -- pyproject.toml 2>/dev/null | cut -f1,2)"
        [ -z "$changes" ] || [ "$changes" = "$(printf '1\t1')" ]
    }
    if ! only_the_index_differs \
            && ! { git rev-parse -q --verify ORIG_HEAD >/dev/null 2>&1 && only_the_index_differs ORIG_HEAD; }; then
        KEEP_BACKUP=1
        echo "Note: pyproject.toml has local changes besides the GPU index. The"
        echo "update replaces them; your previous file is kept as"
        echo "  $BACKUP_DIR/pyproject.toml"
    fi
    git checkout -- pyproject.toml uv.lock
else
    # The in-app yt-dlp update rewrites uv.lock; such a local change would make
    # "git pull" fail as soon as the repository's uv.lock changes. It is not
    # lost: the newest yt-dlp is locked again after the pull.
    LOCK_DIFF=0
    git diff --quiet HEAD -- uv.lock 2>/dev/null || LOCK_DIFF=$?
    if [ "$LOCK_DIFF" -eq 1 ]; then
        echo "Discarding the local changes to uv.lock - the newest yt-dlp is"
        echo "locked again after the update."
        git checkout HEAD -- uv.lock
    fi
fi

echo "Pulling latest changes..."
git pull --ff-only
PULLED=1

if [ -n "$IS_CUDA" ]; then
    # The default CUDA build no longer runs on every GPU it used to: an older
    # GPU moves to the build that still has kernels for it, and a GPU newer
    # than the cu126 build supports moves to cu128. A cu126 chosen by hand for
    # a GPU both builds support stays. ULTRASINGER_PYTORCH_INDEX chooses the
    # build by hand, as for the install.
    if [ -n "${ULTRASINGER_PYTORCH_INDEX:-}" ]; then
        CUDA_VARIANT="$ULTRASINGER_PYTORCH_INDEX"
        echo "Using the $CUDA_VARIANT build of PyTorch (ULTRASINGER_PYTORCH_INDEX)."
    elif [ -n "$GPU_QUERIED" ]; then
        if [ "$CUDA_VARIANT" = "cu128" ]; then
            if [ -z "$HIGHEST_CAPABILITY" ]; then
                echo "Note: nvidia-smi did not report the compute capability of the GPU, so the"
                echo "cu128 build of PyTorch is kept. If UltraSinger says at its start that the"
                echo "build does not support the GPU, run the update again with"
                echo "ULTRASINGER_PYTORCH_INDEX=cu126 install/update.sh"
            elif [ "$HIGHEST_CAPABILITY" -lt 75 ]; then
                CUDA_VARIANT="cu126"
                echo "This GPU needs the cu126 build of PyTorch (the cu128 build no longer supports it)."
            fi
        elif [ -n "$HIGHEST_CAPABILITY" ] && [ "$HIGHEST_CAPABILITY" -gt 90 ]; then
            # The move must leave no GPU without kernels: with a GPU older than
            # compute capability 7.5 beside it, cu126 stays (UltraSinger then
            # runs on the GPU the build supports).
            if [ -n "$LOWEST_CAPABILITY" ] && [ "$LOWEST_CAPABILITY" -ge 75 ]; then
                CUDA_VARIANT="cu128"
                echo "This GPU needs the cu128 build of PyTorch (the cu126 build does not support it)."
            else
                echo "Note: the cu126 build of PyTorch is kept for the older GPU of this machine"
                echo "(another GPU is older than compute capability 7.5); it"
                echo "does not support the newest one. To use the newest GPU, run the update with"
                echo "ULTRASINGER_PYTORCH_INDEX=cu128 install/update.sh"
            fi
        fi
    fi
    echo "Re-applying the GPU PyTorch index ($CUDA_VARIANT)..."
    # The code is already pulled: stopping now would leave it beside the old
    # packages. The record only lets a later update that stops half-way find
    # the GPU build again, so this update goes on without it.
    if ! record_gpu_build "$CUDA_VARIANT"; then
        echo "Warning: could not record the GPU build ($CUDA_VARIANT) in $GPU_BUILD_FILE."
        echo "The update goes on; if a later update stops half-way, it may not find the"
        echo "right GPU build again. Make $GPU_BUILD_FILE a writable file to fix this."
    fi
    # BSD/macOS sed needs a suffix argument for -i
    sed -i.bak "s|whl/cpu|whl/$CUDA_VARIANT|" pyproject.toml
    rm -f pyproject.toml.bak
    if ! grep -Fq "whl/$CUDA_VARIANT" pyproject.toml; then
        echo "Error: could not write the GPU index ($CUDA_VARIANT) into pyproject.toml."
        exit 1
    fi
fi

echo "Resolving dependencies with the newest yt-dlp..."
if ! uv lock --upgrade-package yt-dlp; then
    echo "Warning: could not upgrade yt-dlp - keeping the version from uv.lock."
    if [ -n "$IS_CUDA" ]; then
        uv lock
    fi
fi

# Stop a running instance from this folder so uv can replace locked files.
if command -v pkill >/dev/null 2>&1; then
    pkill -f "$(pwd)/.venv" >/dev/null 2>&1 || true
    pkill -f "$(pwd)/.potoken" >/dev/null 2>&1 || true
    sleep 1
fi

# Avoid uv hardlink warnings when the cache and project are on different filesystems.
if [ -z "${UV_LINK_MODE:-}" ]; then
    CACHE_DIR="$(uv cache dir 2>/dev/null)"
    if [ -n "$CACHE_DIR" ] && [ -d "$CACHE_DIR" ]; then
        _probe_src="$CACHE_DIR/.us_linkprobe.$$"
        _probe_dst="$(pwd)/.us_linkprobe.$$"
        if : > "$_probe_src" 2>/dev/null; then
            if ln "$_probe_src" "$_probe_dst" 2>/dev/null; then
                rm -f "$_probe_dst"
            else
                export UV_LINK_MODE=copy
            fi
            rm -f "$_probe_src"
        fi
    fi
fi

echo "Syncing dependencies..."
uv sync --extra gui --extra scoring --extra potoken

if [ -n "$IS_CUDA" ]; then
    echo "Restoring the GPU configuration protection..."
    git update-index --skip-worktree pyproject.toml
    git update-index --skip-worktree uv.lock
fi

# Update the PO-token provider too, so a single "update" refreshes everything
# (code, Python packages AND the provider) - the user never needs to run the
# full installer just to pick up a provider change. Non-fatal.
SETUP_HELPER="$SCRIPT_DIR/helpers/setup_potoken_provider.sh"
if [ -f "$SETUP_HELPER" ]; then
    bash "$SETUP_HELPER" "install/update.sh" || true
fi

echo ""
echo "Update completed."
