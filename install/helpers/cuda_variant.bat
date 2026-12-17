@echo off
REM Sets CUDA_VARIANT to the CUDA variant of the PyTorch index for this
REM machine's NVIDIA GPU:
REM   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
REM          (GeForce GTX 16 / RTX 20 series and later)
REM   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0,
REM          e.g. the GeForce GTX 900 and 10 series) - the CUDA 12.8 build has
REM          no kernels for them
REM A compute capability nvidia-smi cannot report gives cu128. A variant
REM already chosen with ULTRASINGER_PYTORCH_INDEX is kept.
set "CUDA_VARIANT=cu128"
if defined ULTRASINGER_PYTORCH_INDEX (
    set "CUDA_VARIANT=%ULTRASINGER_PYTORCH_INDEX%"
    exit /b 0
)
where nvidia-smi >nul 2>&1
if errorlevel 1 exit /b 0
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$c = nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1; if ($c -match '^\s*(\d+)\.(\d+)' -and ([int]$matches[1] * 10 + [int]$matches[2]) -lt 75) { 'cu126' }"`) do set "CUDA_VARIANT=%%V"
exit /b 0
