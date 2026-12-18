#!/bin/bash
# Prints the CUDA variant of the PyTorch index for this machine's NVIDIA GPU:
#   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
#   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0) -
#          the CUDA 12.8 build has no kernels for them
# With several GPUs the newest one decides: PyTorch takes the fastest GPU as
# its first device. A compute capability nvidia-smi cannot report gives cu128.
#
#   cuda_variant.sh --capability   prints the highest compute capability
#                                  instead, as 75 for 7.5 (empty when unknown)
mode="$1"
highest=""
while IFS= read -r line; do
    major="$(printf '%s' "$line" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1/p')"
    minor="$(printf '%s' "$line" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\2/p')"
    [ -n "$major" ] || continue
    value=$((major * 10 + minor))
    if [ -z "$highest" ] || [ "$value" -gt "$highest" ]; then
        highest="$value"
    fi
done <<EOF
$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)
EOF
if [ "$mode" = "--capability" ]; then
    echo "$highest"
elif [ -n "$highest" ] && [ "$highest" -lt 75 ]; then
    echo cu126
else
    echo cu128
fi
