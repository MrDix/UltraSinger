# Writes .ultrasinger-gpu-build, the GPU build of PyTorch an installation uses
# (cu128, cu126, rocm7.2): the GPU installers and the updates record it, the
# CPU installers remove it, and install/update.sh puts that build back if an
# update leaves pyproject.toml without its GPU index.
# Sourced (not run) by the install and update scripts, from the checkout root.

GPU_BUILD_FILE=".ultrasinger-gpu-build"

# write_gpu_build_record <build>
# Writes through a temporary file of its own that then replaces the record, so
# a run stopped while writing leaves the previous record intact and no other
# path is used. Returns 0 only when the record then holds <build>.
write_gpu_build_record() {
    if [ -d "$GPU_BUILD_FILE" ]; then
        echo "Error: $GPU_BUILD_FILE is a folder - remove it so the GPU build can be recorded." >&2
        return 1
    fi
    local tmp
    tmp="$(mktemp "$GPU_BUILD_FILE.XXXXXX" 2>/dev/null)" || return 1
    # the staging file is checked before it replaces the record (a full disk can
    # leave it short), the record after (the replacement can fail)
    if printf '%s\n' "$1" > "$tmp" 2>/dev/null \
            && [ "$(head -n1 "$tmp" 2>/dev/null | tr -d '[:space:]')" = "$1" ] \
            && mv -f "$tmp" "$GPU_BUILD_FILE" 2>/dev/null \
            && [ "$(head -n1 "$GPU_BUILD_FILE" 2>/dev/null | tr -d '[:space:]')" = "$1" ]; then
        return 0
    fi
    rm -f "$tmp" 2>/dev/null
    return 1
}
