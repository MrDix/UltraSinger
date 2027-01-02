#!/bin/bash
# AMD GPU (ROCm) build for Linux: the steps of the CUDA install script with
# the ROCm build of PyTorch (https://download.pytorch.org/whl/rocm7.2). It
# brings the ROCm libraries along; the system only needs the kernel's amdgpu
# driver and a user who may use the GPU (groups "render" and "video").
set -e
ULTRASINGER_PYTORCH_INDEX=rocm7.2 exec bash "$(cd "$(dirname "$0")" && pwd)/../CUDA/linux_cuda_gpu.sh"
