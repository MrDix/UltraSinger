"""Picks the GPU for the ROCm (AMD) build of PyTorch.

The ROCm build reports AMD GPUs as "cuda" devices. On a machine with several
of them - typically the graphics unit of the processor next to a graphics
card - device 0 is not always the card, and the models do not run on the
small one. ``select_rocm_device`` therefore makes only the GPU with the most
memory visible, through HIP_VISIBLE_DEVICES. That has to happen before
anything initializes the GPU runtime in this process, so the devices are
listed by a short-lived child process, and this module does not import torch.
"""

import json
import os
import subprocess
import sys
from importlib import metadata

# Set by the user to choose the devices: then nothing is picked here
VISIBILITY_VARIABLES = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")

_PROBE = (
    "import json, torch\n"
    "devices = []\n"
    "for index in range(torch.cuda.device_count()):\n"
    "    properties = torch.cuda.get_device_properties(index)\n"
    "    devices.append({'index': index, 'name': properties.name, 'memory': properties.total_memory})\n"
    "print('DEVICES ' + json.dumps(devices))\n"
)
_PROBE_TIMEOUT_S = 120


def is_rocm_build() -> bool:
    """Whether the installed PyTorch is a ROCm build (version like 2.11.0+rocm7.2)."""
    try:
        return "rocm" in metadata.version("torch")
    except metadata.PackageNotFoundError:
        return False


def list_rocm_devices() -> list[dict] | None:
    """The GPUs PyTorch sees, as ``{"index", "name", "memory"}``, listed by a
    child process; None when they could not be listed."""
    try:
        result = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True,
                                timeout=_PROBE_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.startswith("DEVICES "):
            try:
                devices = json.loads(line[len("DEVICES "):])
            except ValueError:
                return None
            return devices if isinstance(devices, list) else None
    return None


def select_rocm_device(environ=None) -> dict | None:
    """With the ROCm build and several GPUs, make only the one with the most
    memory visible (HIP_VISIBLE_DEVICES in ``environ``, default ``os.environ``).

    Returns the chosen device, or None when nothing was chosen: another build
    of PyTorch, a visibility variable set by the user, or fewer than two GPUs.
    Call it before anything uses the GPU.
    """
    environ = os.environ if environ is None else environ
    if not is_rocm_build() or any(environ.get(name) for name in VISIBILITY_VARIABLES):
        return None
    devices = list_rocm_devices()
    if devices is None:
        print("[UltraSinger] The GPUs could not be listed. If the conversion fails on a machine with several "
              "AMD GPUs, set HIP_VISIBLE_DEVICES to the number of the graphics card (0 for the first).")
        return None
    if len(devices) < 2:
        return None
    # The most memory; of equals the first
    best = max(devices, key=lambda device: (device["memory"], -device["index"]))
    environ["HIP_VISIBLE_DEVICES"] = str(best["index"])
    print(f"[UltraSinger] {len(devices)} AMD GPUs found - using {best['name']} "
          f"({best['memory'] / 1024 ** 3:.0f} GB, HIP_VISIBLE_DEVICES={best['index']}). "
          f"Set HIP_VISIBLE_DEVICES yourself to use another one.")
    return best
