"""Device detection module."""

import gc
import logging
import os
import warnings

import torch

from modules.console_colors import ULTRASINGER_HEAD, red_highlighted, blue_highlighted

logger = logging.getLogger(__name__)

pytorch_gpu_supported = False

# Set by check_gpu_support when there is a GPU that the installed PyTorch
# build cannot run on: every step then keeps to the CPU.
_gpu_unusable = False

# Collects non-deterministic operation warnings during a run.
# Each entry is the warning message string (deduplicated).
nondeterministic_warnings: list[str] = []

_original_showwarning = None


def _capture_deterministic_warning(message, category, filename, lineno, file=None, line=None):
    """Custom warning handler that captures deterministic-algorithm warnings."""
    msg_str = str(message)
    if "does not have a deterministic implementation" in msg_str or \
       "nondeterministic" in msg_str.lower():
        # Deduplicate: only store unique operation names
        # Extract the short form (first line / first 200 chars)
        short = msg_str.split("\n")[0][:200]
        if short not in nondeterministic_warnings:
            nondeterministic_warnings.append(short)
            logger.warning("Non-deterministic op detected: %s", short)
    # Always call the original handler so warnings still appear on stderr
    if _original_showwarning is not None:
        _original_showwarning(message, category, filename, lineno, file, line)


def is_rocm() -> bool:
    """Whether PyTorch is the ROCm (AMD) build. It reports AMD GPUs as "cuda"
    devices, so the PyTorch models run on them as on NVIDIA GPUs."""
    return bool(getattr(torch.version, "hip", None))


def ctranslate2_device(device: str) -> str:
    """The device for CTranslate2 (Whisper) when PyTorch uses ``device``.

    The CTranslate2 packages have no ROCm build: with the ROCm build of
    PyTorch Whisper runs on the CPU, everything else on the GPU.
    """
    return "cpu" if device == "cuda" and is_rocm() else device


def gpu_index() -> int:
    """The GPU the models run on: GPU 0, or the GPU check_gpu_support chose
    when the installed PyTorch build does not support GPU 0."""
    if not torch.cuda.is_available():
        return 0
    try:
        return torch.cuda.current_device()
    except (AssertionError, RuntimeError):  # no CUDA in this build, or a GPU in an error state
        return 0


def gpu_unusable() -> bool:
    """Whether check_gpu_support found a GPU that the installed PyTorch build
    cannot run on. PyTorch still reports it as available, so everything that
    looks for a GPU by itself has to be kept on the CPU."""
    return _gpu_unusable


def best_device() -> str:
    """"cuda" when PyTorch has a GPU it can run on, else "cpu"."""
    return "cuda" if torch.cuda.is_available() and not _gpu_unusable else "cpu"


def check_gpu_support() -> str:
    """Check worker device (e.g cuda or cpu) supported by pytorch"""

    print(f"{ULTRASINGER_HEAD} Checking GPU support.")

    pytorch_gpu_supported = __check_pytorch_support()
    device = 'cuda' if pytorch_gpu_supported else 'cpu'

    if pytorch_gpu_supported:
        _enable_deterministic_mode()

    return device


def _enable_deterministic_mode():
    """Enable deterministic CUDA operations for reproducible results.

    Level 1: cuDNN deterministic convolutions (no crash risk).
    Level 2: Full PyTorch deterministic algorithms with warn_only=True
             to diagnose non-deterministic operations without crashing.

    Requires CUBLAS_WORKSPACE_CONFIG for cuBLAS matrix multiplications
    (set for the CUDA build only; the convolution library of the ROCm build
    takes the cuDNN settings).
    Note: This does NOT affect CTranslate2 (faster-whisper) or ONNX
    Runtime (SwiftF0), which have their own CUDA kernels.
    """
    global _original_showwarning

    # Level 1: cuDNN — safe, no crash risk
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # CUBLAS workspace config — required for deterministic matmul with CUDA
    if not is_rocm():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # Level 2: Full PyTorch deterministic mode (warn_only for diagnostics)
    # warn_only=True logs warnings instead of crashing on non-deterministic ops
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Don't fill uninitialized memory — unnecessary for inference, hurts perf
    torch.utils.deterministic.fill_uninitialized_memory = False

    # Install custom warning handler to capture non-deterministic op warnings
    _original_showwarning = warnings.showwarning
    warnings.showwarning = _capture_deterministic_warning

    print(
        f"{ULTRASINGER_HEAD} {blue_highlighted('Deterministic mode')} enabled "
        f"(cuDNN + PyTorch warn_only)."
    )
    logger.info(
        "Deterministic mode: cudnn.deterministic=True, "
        "cudnn.benchmark=False, use_deterministic_algorithms(warn_only=True), "
        "CUBLAS_WORKSPACE_CONFIG=%s",
        os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    )


def auto_whisper_batch_size(device: str) -> int:
    """Pick a Whisper batch size that fits the GPU memory.

    Field-tested scaling: the historic default of 16 needs roughly 8 GB
    of VRAM with the large-v2 model; 8 runs stable on 6 GB cards and 4
    on 4 GB cards. Thresholds: below 5 GB -> 4, below 7.5 GB -> 8
    (so 7 GB cards are not pushed into the 8 GB tier, while true 8 GB
    cards that report slightly less than 8 still get 16), else 16.
    A lower batch size only slows transcription down - the result is
    unchanged. On CPU there is no VRAM cliff, so the historic default
    is kept - also with the ROCm build of PyTorch, where Whisper runs on
    the CPU.
    """
    if ctranslate2_device(device) != "cuda" or not torch.cuda.is_available():
        return 16
    try:
        # the GPU Whisper runs on: the one the start chose
        vram_gb = torch.cuda.get_device_properties(gpu_index()).total_memory / 1024 ** 3
    except RuntimeError:
        return 16
    if vram_gb < 5:
        return 4
    if vram_gb < 7.5:
        return 8
    return 16


def release_gpu_memory() -> None:
    """Hand back the GPU memory that the models of a finished step left.

    Collects models caught in reference cycles and returns PyTorch's cached
    but unused memory, so the next step finds it free - also one that does
    not allocate through PyTorch.
    """
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            # A GPU in an error state must not hide the error of the step
            # that called this from a finally block
            pass


def free_gpu_memory() -> int | None:
    """Bytes of GPU memory a new PyTorch model can use, or None without a GPU.

    The memory the driver reports free plus what PyTorch keeps cached but
    unused. Raises ``RuntimeError`` when there is a GPU but its memory cannot
    be read.
    """
    if not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info()
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def is_out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` says that the memory ran out: a ``MemoryError``, as
    NumPy raises it, or PyTorch's on the GPU, or on the CPU, whose allocator
    reports "not enough memory"."""
    message = str(error)
    return (isinstance(error, (MemoryError, torch.cuda.OutOfMemoryError)) or "out of memory" in message
            or "not enough memory" in message)


def _unsupported_by_this_build(index: int = 0) -> str | None:
    """Why the installed build of PyTorch cannot run on GPU ``index``, or None when it
    can (or when that cannot be told). Each build has kernels for some GPU
    generations only: the CUDA 12.8 build starts at compute capability 7.5,
    the CUDA 12.6 build ends at 9.0, and the ROCm build lists the "gfx"
    architectures it was built for (the graphics unit of a processor is
    usually not among them)."""
    if is_rocm():
        try:
            architecture = str(getattr(torch.cuda.get_device_properties(index), "gcnArchName", None) or "").split(":")[0]
            built_for = [arch for arch in torch.cuda.get_arch_list() if arch.startswith("gfx")]
        except (RuntimeError, AssertionError, ValueError):
            return None
        if not architecture or not built_for or architecture in built_for:
            return None
        return f"architecture {architecture}, the build is for {', '.join(built_for)}"
    try:
        major, minor = torch.cuda.get_device_capability(index)
        built_for = [int(arch[3:]) for arch in torch.cuda.get_arch_list()
                     if arch.startswith("sm_") and arch[3:].isdigit()]
    except (RuntimeError, AssertionError, ValueError):
        return None
    if not built_for:
        return None
    # Kernels run on newer GPUs of the same major version (sm_80 on 8.6), not on older ones
    if any(arch // 10 == major and arch % 10 <= minor for arch in built_for):
        return None
    return (f"compute capability {major}.{minor}, the build is for "
            f"{', '.join(f'{arch // 10}.{arch % 10}' for arch in sorted(built_for))}")


def _first_supported_gpu() -> int | None:
    """The first GPU after GPU 0 that the installed PyTorch build supports, or None."""
    try:
        count = torch.cuda.device_count()
    except (RuntimeError, AssertionError):
        return None
    for index in range(1, count):
        if _unsupported_by_this_build(index) is None:
            return index
    return None


def __check_pytorch_support():
    pytorch_gpu_supported = torch.cuda.is_available()
    if not pytorch_gpu_supported:
        print(
            f"{ULTRASINGER_HEAD} {blue_highlighted('pytorch')} - there are no {red_highlighted('cuda')} devices available -> Using {red_highlighted('cpu')}."
        )
    else:
        index = 0
        gpu_name = torch.cuda.get_device_name(index)
        unsupported = _unsupported_by_this_build()
        if unsupported:
            # With several GPUs the build may have been chosen for another one
            # (the installer goes by the newest): the PyTorch models use that
            other = _first_supported_gpu()
            if other is None:
                global _gpu_unusable
                _gpu_unusable = True
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Warning:')} the installed PyTorch build does not support "
                    f"the GPU {blue_highlighted(gpu_name)} ({unsupported}). Run the update script (install/update) "
                    f"or the installer (install/auto_install) to get the build for this GPU, if there is one "
                    f"-> Using {red_highlighted('cpu')}."
                )
                return False
            torch.cuda.set_device(other)
            print(f"{ULTRASINGER_HEAD} The installed PyTorch build does not support the GPU "
                  f"{blue_highlighted(gpu_name)} ({unsupported}) - the PyTorch models use GPU {other}.")
            index = other
            gpu_name = torch.cuda.get_device_name(index)
        gpu_properties = torch.cuda.get_device_properties(index)
        gpu_vram = round(gpu_properties.total_memory / 1024 ** 3, 2)  # Convert bytes to GB and round to 2 decimal places
        backend = " (ROCm)" if is_rocm() else ""
        print(f"{ULTRASINGER_HEAD} Found GPU: {blue_highlighted(gpu_name)}{backend} VRAM: {blue_highlighted(gpu_vram)} GB.")
        if is_rocm():
            print(f"{ULTRASINGER_HEAD} ROCm build of PyTorch: Whisper (CTranslate2) runs on the "
                  f"{red_highlighted('cpu')}, everything else on the GPU.")
        if gpu_vram < 6:
            print(
                f"{ULTRASINGER_HEAD} GPU VRAM is less than 6GB - the Whisper "
                f"batch size is scaled down automatically to fit (a manual "
                f"--whisper_batch_size overrides this).")
        print(f"{ULTRASINGER_HEAD} {blue_highlighted('pytorch')} - using {red_highlighted('cuda')} gpu.")
    return pytorch_gpu_supported
