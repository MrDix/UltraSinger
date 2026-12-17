#!/bin/bash
# Prints the CUDA variant of the PyTorch index for this machine's NVIDIA GPU:
#   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
#          (GeForce GTX 16 / RTX 20 series and later)
#   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0,
#          e.g. the GeForce GTX 900 and 10 series) - the CUDA 12.8 build has
#          no kernels for them
# A compute capability nvidia-smi cannot report gives cu128.
compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1)"
major="$(printf '%s' "$compute_cap" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1/p')"
minor="$(printf '%s' "$compute_cap" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\2/p')"
if [ -n "$major" ] && [ $((major * 10 + minor)) -lt 75 ]; then
    echo cu126
else
    echo cu128
fi
