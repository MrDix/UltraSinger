#!/bin/bash
# Hardware-aware installer entry point for Linux and macOS.
#
# Detects whether a usable NVIDIA GPU or, on Linux, an AMD GPU is present and
# runs the matching sub-script (install/CUDA/linux_cuda_gpu.sh,
# install/ROCm/linux_rocm_gpu.sh or install/CPU/{linux,macos}_cpu.sh).
# The sub-scripts themselves are untouched and can still be run directly.
#
# Usage:
#   install/auto_install.sh              auto-detect hardware and install
#   install/auto_install.sh --cpu        force the CPU build
#   install/auto_install.sh --cuda       force the CUDA build (NVIDIA, Linux only)
#   install/auto_install.sh --rocm       force the ROCm build (AMD, Linux only)
#   install/auto_install.sh --help       show this help
#
# Environment variable override (same effect as the flags above):
#   ULTRASINGER_BUILD=cpu|cuda|rocm install/auto_install.sh
#
# This script does not configure any API keys; it only prints information
# and suggested (not applied) command-line flags at the end.

set -e

print_usage() {
    echo "Usage: auto_install.sh [--cpu|--cuda|--rocm] [--help]"
    echo ""
    echo "  --cpu     Force the CPU build, even if a GPU is detected."
    echo "  --cuda    Force the CUDA build, even if no NVIDIA GPU is detected"
    echo "            (not available on macOS)."
    echo "  --rocm    Force the ROCm build, even if no AMD GPU is detected"
    echo "            (Linux only)."
    echo "  --help    Show this help and exit."
    echo ""
    echo "Without a flag, hardware is auto-detected: an NVIDIA GPU via nvidia-smi,"
    echo "else on Linux an AMD GPU via rocminfo, or via lspci and the amdgpu driver."
    echo "ULTRASINGER_BUILD=cpu|cuda|rocm in the environment has the same effect"
    echo "as the matching flag."
}

# --- Parse arguments ---------------------------------------------------------
FORCE_BUILD=""
for arg in "$@"; do
    case "$arg" in
        --cpu) FORCE_BUILD="cpu" ;;
        --cuda) FORCE_BUILD="cuda" ;;
        --rocm) FORCE_BUILD="rocm" ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg"
            print_usage
            exit 1
            ;;
    esac
done

if [ -z "$FORCE_BUILD" ] && [ -n "$ULTRASINGER_BUILD" ]; then
    case "$ULTRASINGER_BUILD" in
        cpu|CPU) FORCE_BUILD="cpu" ;;
        cuda|CUDA) FORCE_BUILD="cuda" ;;
        rocm|ROCM|ROCm) FORCE_BUILD="rocm" ;;
        *) echo "Ignoring unrecognized ULTRASINGER_BUILD='$ULTRASINGER_BUILD'" ;;
    esac
fi

# --- Parse a single "name, vram" CSV line from nvidia-smi --------------------
# nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
# e.g. "NVIDIA GeForce RTX 3060, 12288" -> PARSED_GPU_NAME / PARSED_GPU_VRAM
parse_nvidia_smi_line() {
    local line="$1"
    PARSED_GPU_NAME=$(echo "$line" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')
    PARSED_GPU_VRAM=$(echo "$line" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')
}

# --- Name of an AMD GPU the ROCm build can use, or nothing ---------------------
# rocminfo (part of a ROCm installation) lists the GPUs ROCm can use with their
# "gfx" architecture name. Without it, an AMD graphics device that lspci lists
# counts when the amdgpu kernel driver runs it, which ROCm needs: only that
# driver tells the memory of the device. A machine whose AMD graphics devices
# all have less than 4 GB of memory of their own (the graphics unit of a
# processor) gets nothing: the models do not run on those.
# $1 = output of rocminfo, $2 = output of lspci, $3 = memory in bytes of each
# AMD graphics device, one per line (empty when the kernel does not tell)
amd_gpu_name() {
    local name="" bytes largest=""
    for bytes in $3; do
        if printf '%s' "$bytes" | grep -Eq '^[0-9]+$' && { [ -z "$largest" ] || [ "$bytes" -gt "$largest" ]; }; then
            largest="$bytes"
        fi
    done
    if printf '%s\n' "$1" | grep -Eq '^[[:space:]]*Name:[[:space:]]*gfx[0-9]'; then
        # The "Marketing Name" that follows the first "Name: gfx..."
        name="$(printf '%s\n' "$1" | awk '
            /^[[:space:]]*Name:[[:space:]]*gfx[0-9]/ { gpu = 1; next }
            gpu && /Marketing Name:/ { sub(/^[^:]*:[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }')"
        name="${name:-AMD GPU}"
    elif [ -n "$largest" ]; then
        # The vendor after "... controller:", so that "compatible" is no "ATI"
        name="$(printf '%s\n' "$2" | grep -Ei 'VGA compatible controller|3D controller|Display controller' \
            | sed 's/^.*controller[^:]*:[[:space:]]*//' \
            | grep -E 'AMD|ATI Technologies|Advanced Micro Devices' | head -n1)"
    fi
    [ -n "$name" ] || return 0
    if [ -n "$largest" ] && [ "$largest" -lt 4294967296 ]; then
        return 0
    fi
    echo "$name"
}

# Memory in bytes of each AMD graphics device, as the amdgpu kernel driver tells it
amd_gpu_memory() {
    local device
    for device in "${ULTRASINGER_SYSFS_DRM:-/sys/class/drm}"/card*/device; do
        if [ "$(cat "$device/vendor" 2>/dev/null)" = "0x1002" ]; then
            cat "$device/mem_info_vram_total" 2>/dev/null
        fi
    done
    return 0
}

# --- OS detection --------------------------------------------------------------
# (ULTRASINGER_TEST_OS: the tests name the system the script is to assume)
OS_NAME="${ULTRASINGER_TEST_OS:-$(uname -s 2>/dev/null || echo unknown)}"
IS_MACOS=false
IS_LINUX=false
case "$OS_NAME" in
    Darwin) IS_MACOS=true ;;
    Linux) IS_LINUX=true ;;
esac

# --- GPU detection -------------------------------------------------------------
# macOS never has a supported NVIDIA GPU (see README) - always use the CPU path
# there, with no error and no "install the driver" hint.
GPU_DETECTED=false
GPU_NAME=""
GPU_VRAM=""
NVIDIA_SMI_MISSING=false

if [ "$IS_MACOS" = false ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        SMI_OUTPUT="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1)"
        if [ -n "$SMI_OUTPUT" ]; then
            parse_nvidia_smi_line "$SMI_OUTPUT"
            if [ -n "$PARSED_GPU_VRAM" ] && echo "$PARSED_GPU_VRAM" | grep -Eq '^[0-9]+$'; then
                GPU_DETECTED=true
                GPU_NAME="$PARSED_GPU_NAME"
                GPU_VRAM="$PARSED_GPU_VRAM"
            fi
        fi
    else
        NVIDIA_SMI_MISSING=true
    fi
fi

# An AMD GPU is only looked for without an NVIDIA GPU, and only on Linux:
# there are no ROCm builds of PyTorch for other systems.
AMD_GPU_NAME=""
if [ "$GPU_DETECTED" = false ] && [ "$IS_LINUX" = true ]; then
    AMD_GPU_NAME="$(amd_gpu_name "$(rocminfo 2>/dev/null)" "$(lspci 2>/dev/null)" "$(amd_gpu_memory)")"
fi

echo "=================================================================="
echo " UltraSinger installer - hardware detection"
echo "=================================================================="
if [ "$GPU_DETECTED" = true ]; then
    echo "Detected GPU: $GPU_NAME, ${GPU_VRAM} MB"
elif [ -n "$AMD_GPU_NAME" ]; then
    echo "Detected AMD GPU: $AMD_GPU_NAME"
else
    echo "No NVIDIA or AMD GPU detected."
    if [ "$IS_MACOS" = false ] && [ "$NVIDIA_SMI_MISSING" = true ]; then
        echo "If you have an NVIDIA GPU, install its driver and re-run, or force with --cuda."
    fi
    if [ "$IS_LINUX" = true ]; then
        echo "If you have an AMD GPU that ROCm supports, force the ROCm build with --rocm."
    fi
fi
echo ""

# --- Can the GPU run the CUDA build? -----------------------------------------
# The CUDA builds of PyTorch installed here have kernels for GPUs with compute
# capability 5.0 or newer (CUDA 12.8 from 7.5 on, CUDA 12.6 for the older
# ones: install/helpers/cuda_variant.sh picks) and need a driver that supports
# CUDA 12. On older GPUs or drivers they fail at runtime, so those get the CPU
# build unless --cuda forces it. A value nvidia-smi cannot report (e.g. an old
# driver without the compute_cap field) is not held against the GPU.
# Prints the reason, or nothing when the GPU is suitable.
# $1 = compute capability ("8.6"), $2 = nvidia-smi output with "CUDA Version: X.Y"
cuda_unsuitable_reason() {
    local cc_major cc_minor driver_cuda
    cc_major="$(printf '%s' "$1" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1/p')"
    cc_minor="$(printf '%s' "$1" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\2/p')"
    driver_cuda="$(printf '%s\n' "$2" | sed -n 's/.*CUDA Version:[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n1)"
    if [ -n "$cc_major" ] && [ $((cc_major * 10 + cc_minor)) -lt 50 ]; then
        echo "its compute capability is below 5.0"
    elif [ -n "$driver_cuda" ] && [ "$driver_cuda" -lt 12 ]; then
        echo "its driver does not support CUDA 12 - update the NVIDIA driver to use the GPU"
    fi
}

CUDA_UNSUITABLE=""
if [ "$GPU_DETECTED" = true ]; then
    CUDA_UNSUITABLE="$(cuda_unsuitable_reason \
        "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -t. -k1,1nr -k2,2nr | head -n1)" \
        "$(nvidia-smi 2>/dev/null)")"
fi

# --- Decide which build to install ----------------------------------------
if [ -n "$FORCE_BUILD" ]; then
    BUILD="$FORCE_BUILD"
    if [ "$BUILD" = "cuda" ] && [ "$IS_MACOS" = true ]; then
        echo "CUDA is not supported on macOS. Falling back to the CPU build."
        BUILD="cpu"
    elif [ "$BUILD" = "rocm" ] && [ "$IS_LINUX" = false ]; then
        echo "The ROCm build is only available on Linux. Falling back to the CPU build."
        BUILD="cpu"
    elif [ "$BUILD" = "cuda" ] && [ -n "$CUDA_UNSUITABLE" ]; then
        echo "Warning: the CUDA build is forced, but this GPU cannot run it:"
        echo "$CUDA_UNSUITABLE."
        echo ""
    fi
else
    if [ "$GPU_DETECTED" = true ] && [ -n "$CUDA_UNSUITABLE" ]; then
        BUILD="cpu"
        echo "This GPU cannot run the CUDA build: $CUDA_UNSUITABLE."
        echo "Using the CPU build. Force the CUDA build with --cuda."
        echo ""
    elif [ "$GPU_DETECTED" = true ]; then
        BUILD="cuda"
        if [ -t 0 ]; then
            printf "Detected %s, using CUDA build. Press C for CPU, Enter to continue: " "$GPU_NAME"
            read -r REPLY || REPLY=""
            case "$REPLY" in
                [Cc]*) BUILD="cpu" ;;
            esac
        fi
    elif [ -n "$AMD_GPU_NAME" ]; then
        BUILD="rocm"
        if [ -t 0 ]; then
            printf "Detected %s, using ROCm build. Press C for CPU, Enter to continue: " "$AMD_GPU_NAME"
            read -r REPLY || REPLY=""
            case "$REPLY" in
                [Cc]*) BUILD="cpu" ;;
            esac
        fi
    else
        BUILD="cpu"
    fi
fi

# --- Ensure ffmpeg is available (required for all audio/video processing) ---
bash "$(cd "$(dirname "$0")" && pwd)/helpers/ensure_ffmpeg.sh"

# --- Pick and run the matching sub-script -----------------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ "$BUILD" = "cuda" ]; then
    TARGET_SCRIPT="$SCRIPT_DIR/CUDA/linux_cuda_gpu.sh"
elif [ "$BUILD" = "rocm" ]; then
    TARGET_SCRIPT="$SCRIPT_DIR/ROCm/linux_rocm_gpu.sh"
else
    if [ "$IS_MACOS" = true ]; then
        TARGET_SCRIPT="$SCRIPT_DIR/CPU/macos_cpu.sh"
    else
        TARGET_SCRIPT="$SCRIPT_DIR/CPU/linux_cpu.sh"
    fi
fi

echo "Selected build: $BUILD"
echo "Running: $TARGET_SCRIPT"
echo ""

# --- Auto-enable UV_SYSTEM_CERTS behind a detected corporate proxy ------------
# TLS-inspecting corporate proxies replace the server certificate with one
# signed by an internal CA that uv's bundled certificate store doesn't know
# about, so plain "uv sync"/"uv lock" fail with certificate errors. uv reads
# UV_SYSTEM_CERTS to fall back to the OS certificate store instead, but most
# users won't know this variable exists - so when a proxy is clearly
# configured via the environment (and the user hasn't explicitly opted out),
# enable it automatically for the sub-script.
if [ -z "$UV_SYSTEM_CERTS" ] && { [ -n "$HTTP_PROXY" ] || [ -n "$http_proxy" ] || [ -n "$HTTPS_PROXY" ] || [ -n "$https_proxy" ]; }; then
    export UV_SYSTEM_CERTS=1
    echo "Proxy detected (HTTP(S)_PROXY set) - enabling UV_SYSTEM_CERTS=1 so uv"
    echo "trusts certificates from the OS store (needed behind TLS-inspecting"
    echo "corporate proxies). Set UV_SYSTEM_CERTS=0 to opt out."
    echo ""
fi

# --- Stop a running UltraSinger instance from THIS folder --------------------
# A running GUI locks files under .venv that the sub-script deletes/replaces.
# Stop only processes whose command line references this repo's .venv or the
# bgutil provider under .potoken - never unrelated python/node processes. The
# installer shell itself runs install/auto_install.sh (not under those dirs).
if command -v pkill >/dev/null 2>&1; then
    _repo_root="$(cd "$SCRIPT_DIR/.." && pwd)"
    pkill -f "$_repo_root/.venv" >/dev/null 2>&1 || true
    pkill -f "$_repo_root/.potoken" >/dev/null 2>&1 || true
    sleep 1
fi

# --- Avoid uv hardlink warnings when cache and project differ ----------------
# uv hardlinks wheels from its cache into .venv; hardlinks only work within one
# filesystem. When the cache and the project are on different filesystems, uv
# prints a "Failed to hardlink ... falling back to full copy" warning on every
# sync. Probe once and set copy mode up front so the warning never appears;
# same-filesystem setups keep the faster hardlink path.
if [ -z "${UV_LINK_MODE:-}" ]; then
    CACHE_DIR="$(uv cache dir 2>/dev/null)"
    if [ -n "$CACHE_DIR" ] && [ -d "$CACHE_DIR" ]; then
        _probe_src="$CACHE_DIR/.us_linkprobe.$$"
        _probe_dst="$(cd "$SCRIPT_DIR/.." && pwd)/.us_linkprobe.$$"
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

set +e
bash "$TARGET_SCRIPT"
SUB_RC=$?
set -e

if [ "$SUB_RC" -ne 0 ]; then
    echo ""
    echo "Installation failed (exit code $SUB_RC). See the output above for details."
    echo ""
    echo "If you are behind a corporate proxy: set HTTP_PROXY/HTTPS_PROXY (and"
    echo "NO_PROXY), for TLS-inspecting proxies additionally set"
    echo "UV_SYSTEM_CERTS=1 (older uv: UV_NATIVE_TLS=1), then re-run."
    exit "$SUB_RC"
fi

# --- Final hardware-aware summary -------------------------------------------
echo ""
echo "=================================================================="
echo " Hardware summary"
echo "=================================================================="
if [ "$GPU_DETECTED" = true ]; then
    echo "Detected GPU: $GPU_NAME, ${GPU_VRAM} MB"
elif [ -n "$AMD_GPU_NAME" ]; then
    echo "Detected AMD GPU: $AMD_GPU_NAME"
else
    echo "No NVIDIA or AMD GPU detected."
fi
echo ""

case "$BUILD" in
    rocm)
        echo "ROCm build of PyTorch installed: the AMD GPU does the vocal separation,"
        echo "the Qwen3-ASR transcription, the alignment and the pitch detection."
        echo "Whisper (used for languages Qwen3-ASR does not know, or with"
        echo "--transcriber whisper) runs on the CPU: its engine has no ROCm build."
        echo "When UltraSinger starts, it prints \"Found GPU: <name> (ROCm)\". If it"
        echo "prints that there are no cuda devices instead, check that the amdgpu"
        echo "kernel driver is loaded and that your user is in the groups \"render\""
        echo "and \"video\" (sudo usermod -aG render,video \$USER, then log in again)."
        echo "The ROCm build does not support every AMD GPU. If UltraSinger prints"
        echo "that the installed PyTorch build does not support the GPU, it runs on the"
        echo "CPU: install the smaller CPU build with install/auto_install.sh --cpu."
        echo "With several AMD GPUs the one with the most memory is used; set"
        echo "HIP_VISIBLE_DEVICES=<number> to pick another one."
        ;;
    cpu)
        echo "No GPU is being used for this install - CPU-only transcription"
        echo "can take several minutes per song."
        echo ""
        echo "Cost-saving tip: get a free API key at https://console.groq.com and run"
        echo "UltraSinger with --remote_stt --remote_stt_provider openai-compatible (plus --remote_stt_api_key, or the"
        echo "ULTRASINGER_REMOTE_STT_API_KEY env var) to offload the slow transcription"
        echo "step to the cloud (a few seconds, free tier available); everything else"
        echo "still runs locally."
        echo "GUI users: enable this under Settings -> 'Remote Speech-to-Text'"
        echo "(Provider 'OpenAI-compatible endpoint', paste the API key there; 'Fetch' lists the models)."
        ;;
    cuda)
        if [ -z "$GPU_VRAM" ]; then
            echo "GPU VRAM could not be verified (forced CUDA build)."
            echo "UltraSinger scales the Whisper batch size automatically to the"
            echo "GPU memory it detects at runtime (16 on ~8 GB and larger, 8 on"
            echo "5-7 GB, 4 on smaller cards), which usually makes the default"
            echo "Whisper model (large-v2) fit. If it still runs out of memory:"
            echo "  --whisper_batch_size 2    (or 1) Fewer segments in parallel:"
            echo "                            slower, but the transcription is"
            echo "                            UNCHANGED (the safe lever)."
            echo "  --whisper_compute_type int8   Halves the model's memory at a"
            echo "                            small accuracy cost - add this only"
            echo "                            if lowering the batch size is not enough."
            echo "GUI users: Settings -> 'Transcription (Whisper)' -> lower"
            echo "'Batch Size' first, then set 'Compute Type' to int8 if needed."
            echo ""
            echo "Alternative: a free API key at https://console.groq.com plus --remote_stt --remote_stt_provider openai-compatible"
            echo "runs transcription in the cloud instead of on your GPU."
            echo "GUI users: enable this under Settings -> 'Remote Speech-to-Text'"
            echo "(Provider 'OpenAI-compatible endpoint')."
        elif [ "$GPU_VRAM" -lt 8192 ]; then
            echo "Your GPU has less than 8 GB VRAM. UltraSinger scales the"
            echo "Whisper batch size automatically to the GPU memory (16 on"
            echo "~8 GB and larger, 8 on 5-7 GB, 4 on smaller cards), which"
            echo "usually makes the default Whisper model (large-v2) fit."
            echo "If it still runs out of memory:"
            echo "  --whisper_batch_size 2    (or 1) Fewer segments in parallel:"
            echo "                            slower, but the transcription is"
            echo "                            UNCHANGED (the safe lever)."
            echo "  --whisper_compute_type int8   Halves the model's memory at a"
            echo "                            small accuracy cost - add this only"
            echo "                            if lowering the batch size is not enough."
            echo "GUI users: Settings -> 'Transcription (Whisper)' -> lower"
            echo "'Batch Size' first, then set 'Compute Type' to int8 if needed."
            echo ""
            echo "Alternative: a free API key at https://console.groq.com plus --remote_stt --remote_stt_provider openai-compatible"
            echo "runs transcription in the cloud instead of on your GPU (also saves VRAM)."
            echo "GUI users: enable this under Settings -> 'Remote Speech-to-Text'"
            echo "(Provider 'OpenAI-compatible endpoint')."
        else
            echo "All set, defaults are fine."
        fi
        ;;
esac
echo "=================================================================="
echo ""
echo "No API keys were configured automatically. See the tips above and"
echo "the README for how to set --remote_stt up if you want to use it"
echo "(GUI: Settings -> 'Remote Speech-to-Text')."
