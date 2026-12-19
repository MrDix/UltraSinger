#!/bin/bash
# Prints the CUDA variant of the PyTorch index for this machine's NVIDIA GPU:
#   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
#   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0) -
#          the CUDA 12.8 build has no kernels for them
# With several GPUs the newest one decides: PyTorch takes the fastest GPU as
# its first device. A compute capability nvidia-smi cannot report gives cu128.
#
#   cuda_variant.sh --capability         prints the highest compute capability
#                                        instead, as 75 for 7.5 (empty when
#                                        unknown)
#   cuda_variant.sh --lowest-capability  prints the lowest one (empty when
#                                        unknown)
#   cuda_variant.sh --capabilities       prints both from one query, as
#                                        "120 61" (empty when unknown)
# nvidia-smi gets 30 seconds to answer. A query that fails, does not answer in
# time or cannot be bounded (no "timeout" command), and a GPU that does not
# report its compute capability, make the whole answer unknown: an update then
# keeps the build it has.
mode="$1"
highest=""
lowest=""
if command -v timeout >/dev/null 2>&1 \
        && answer="$(timeout -k 5 30 nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)"; then
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        major="$(printf '%s' "$line" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1/p')"
        minor="$(printf '%s' "$line" | sed -n 's/^[[:space:]]*\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\2/p')"
        if [ -z "$major" ]; then
            highest=""
            lowest=""
            break
        fi
        value=$((major * 10 + minor))
        if [ -z "$highest" ] || [ "$value" -gt "$highest" ]; then
            highest="$value"
        fi
        if [ -z "$lowest" ] || [ "$value" -lt "$lowest" ]; then
            lowest="$value"
        fi
    done <<EOF2
$answer
EOF2
fi
if [ "$mode" = "--capability" ]; then
    echo "$highest"
elif [ "$mode" = "--lowest-capability" ]; then
    echo "$lowest"
elif [ "$mode" = "--capabilities" ]; then
    if [ -n "$highest" ]; then
        echo "$highest $lowest"
    else
        echo
    fi
elif [ -n "$highest" ] && [ "$highest" -lt 75 ]; then
    echo cu126
else
    echo cu128
fi
