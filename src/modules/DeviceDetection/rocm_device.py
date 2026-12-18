"""Picks the GPU for the ROCm (AMD) build of PyTorch.

The ROCm build reports AMD GPUs as "cuda" devices. On a machine with several
of them - typically the graphics unit of the processor next to a graphics
card - device 0 is not always the card, and the models do not run on the
small one (the build has no kernels for its architecture).
``select_rocm_device`` therefore makes only one GPU visible, through
HIP_VISIBLE_DEVICES: of those the build was made for, the one with the most
memory. That has to happen before anything initializes the GPU runtime in
this process, so the devices are listed by a short-lived child process, and
this module does not import torch.
"""

import json
import os
import subprocess
import sys
from importlib import metadata

# Set by the user to choose the devices: then nothing is picked here
VISIBILITY_VARIABLES = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")

# "supported": the architecture of the device ("gfx1201") is among those the
# build was made for; true when either is not told
_PROBE = (
    "import json, torch\n"
    "built_for = [arch for arch in torch.cuda.get_arch_list() if arch.startswith('gfx')]\n"
    "devices = []\n"
    "for index in range(torch.cuda.device_count()):\n"
    "    properties = torch.cuda.get_device_properties(index)\n"
    "    architecture = str(getattr(properties, 'gcnArchName', None) or '').split(':')[0]\n"
    "    devices.append({'index': index, 'name': properties.name, 'memory': properties.total_memory,\n"
    "                    'supported': not architecture or not built_for or architecture in built_for})\n"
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


# Where the amdgpu kernel driver lists the devices it offers to ROCm
_KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"

# Options with which no conversion runs, so that no GPU has to be chosen
_NO_CONVERSION_OPTIONS = ("-h", "--help", "--force_cpu")


def kfd_gpu_count(nodes_dir: str = _KFD_NODES) -> int | None:
    """How many GPUs the amdgpu kernel driver offers to ROCm (nodes with a
    "gfx" target; the processor is a node without one), read from its files
    without starting the GPU runtime; None when that cannot be told."""
    try:
        names = os.listdir(nodes_dir)
    except OSError:
        return None
    count = 0
    for name in names:
        target = None
        try:
            with open(os.path.join(nodes_dir, name, "properties"), encoding="ascii", errors="replace") as file:
                for line in file:
                    key, _, value = line.strip().partition(" ")
                    if key == "gfx_target_version":
                        target = value.strip()
                        break
        except OSError:
            return None  # a node that cannot be read could be a GPU
        if target is None:
            return None
        count += target not in ("", "0")
    return count


def select_rocm_device(environ=None, argv=None) -> dict | None:
    """With the ROCm build and several GPUs, make only one visible
    (HIP_VISIBLE_DEVICES in ``environ``, default ``os.environ``): the one
    with the most memory among those the build supports, or among all when
    it supports none of them (the start then tells that the GPU cannot be
    used).

    Returns the chosen device, or None when nothing was chosen: another build
    of PyTorch, a visibility variable set by the user, command-line options
    ``argv`` with which no conversion runs (none, help, --force_cpu), or fewer than
    two GPUs. The child process that lists the GPUs only starts when the
    kernel driver offers several of them (or cannot tell).
    Call it before anything uses the GPU.
    """
    environ = os.environ if environ is None else environ
    if not is_rocm_build() or any(environ.get(name) for name in VISIBILITY_VARIABLES):
        return None
    # Without options UltraSinger only prints its help
    if argv is not None and (not argv or any(arg in _NO_CONVERSION_OPTIONS for arg in argv)):
        return None
    gpus = kfd_gpu_count()
    if gpus is not None and gpus < 2:
        return None
    devices = list_rocm_devices()
    if devices is None:
        print("[UltraSinger] The GPUs could not be listed. If the conversion fails on a machine with several "
              "AMD GPUs, set HIP_VISIBLE_DEVICES to the number of the graphics card (0 for the first).")
        return None
    if len(devices) < 2:
        return None
    # A supported one before the others, then the most memory; of equals the first
    best = max(devices, key=lambda device: (bool(device.get("supported", True)), device["memory"],
                                            -device["index"]))
    environ["HIP_VISIBLE_DEVICES"] = str(best["index"])
    print(f"[UltraSinger] {len(devices)} AMD GPUs found - using {best['name']} "
          f"({best['memory'] / 1024 ** 3:.0f} GB, HIP_VISIBLE_DEVICES={best['index']}). "
          f"Set HIP_VISIBLE_DEVICES yourself to use another one.")
    return best
