# Install scripts

**Start here — run one of these from the repository root:**

| Script | Platform |
| --- | --- |
| `auto_install.bat` | Windows |
| `auto_install.sh` | Linux / macOS |

**Updating later:** run `update.bat` / `update.sh` — the only command you
need to update. It pulls the latest changes, upgrades `yt-dlp` to its newest
release, syncs dependencies (without rebuilding the venv), refreshes the
PO-token provider, and handles the protected `pyproject.toml`/`uv.lock` of a
GPU install transparently (keeping the variant of the PyTorch index you use:
`cu128`, `cu126` or `rocm7.2`, unless the GPUs need the other CUDA build:
`cu128` becomes `cu126` when every NVIDIA GPU is older than compute capability
7.5, and `cu126` becomes `cu128` when the newest GPU is too new for `cu126` and
none is older than 7.5; `ULTRASINGER_PYTORCH_INDEX` chooses it by hand for the
update too). On Linux
the move of an older GPU to `cu126` takes a second run of `update.sh`: the
update that brings it still runs the previous script. The GPU installers
record the build in `.ultrasinger-gpu-build` (the CPU installers remove it): an
update that finds `pyproject.toml` without its GPU index, e.g. after an update
that was stopped, puts that build back. Switching to the CPU build by hand
rather than with the CPU installer also needs that file deleted.
Run one install or update at a time per checkout, with UltraSinger closed:
the scripts share that file and the protected files, and do not wait for each
other. If an update or GPU install warns that it could not record the build,
or `update.sh` stops before the pull because it cannot, make
`.ultrasinger-gpu-build` a writable file (remove a folder of that name, fix
the permissions of the file or of the checkout folder) and run the update
again; after a GPU install the next update records it.
You never need to re-run `auto_install` — that is for the first-time install only.

Install and update always lock the newest `yt-dlp`: video platforms change
their internals often, so the version pinned in `uv.lock` soon fails to
download. If the upgrade is not possible (e.g. offline), the pinned version is
used.

They detect your hardware (NVIDIA GPU → CUDA build; on Linux, AMD GPU → ROCm
build; otherwise CPU; an NVIDIA GPU no build can run gets the CPU build). The
installer does not check the architecture of an AMD GPU: if the ROCm build
supports none of them, UltraSinger says so at its start and runs on the CPU. They
also detect a
corporate proxy, download a portable Python if needed, and set everything up.
Force a specific build with `--cuda` / `--rocm` (Linux only) / `--cpu`. The
CUDA build is the CUDA 12.8 one (`cu128`), or the CUDA 12.6 one (`cu126`) when
every NVIDIA GPU is older than compute capability 7.5 (with several GPUs the
newest one decides); `ULTRASINGER_PYTORCH_INDEX=cu126` (or
`cu128`) chooses it by hand. If an install fails (e.g. offline), the previous
installation keeps working. On Linux and macOS some dependencies are built from
source: a C compiler (on Linux also the Python headers) is needed, and the
installer checks for it first.

## Folder contents

- **`CUDA/`**, **`ROCm/`**, **`CPU/`** — the platform sub-scripts the entry
  points dispatch to (`ROCm/linux_rocm_gpu.sh` runs the steps of the Linux CUDA
  script with the ROCm index). You can run one directly if you want to skip the auto-detection.
- **`helpers/`** — internal helper scripts, called automatically by the
  install scripts. **You never need to run these manually.**
