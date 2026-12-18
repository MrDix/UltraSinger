@echo off
REM Sets CUDA_VARIANT to the CUDA variant of the PyTorch index for this
REM machine's NVIDIA GPU:
REM   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
REM   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0) -
REM          the CUDA 12.8 build has no kernels for them
REM and CUDA_CAPABILITY to the highest compute capability of the machine's
REM NVIDIA GPUs, as 75 for 7.5 (0 when nvidia-smi cannot report it). With
REM several GPUs the newest one decides: PyTorch takes the fastest GPU as its
REM first device. An unknown compute capability gives cu128. A variant already
REM chosen with ULTRASINGER_PYTORCH_INDEX is kept.
set "CUDA_VARIANT=cu128"
set "CUDA_CAPABILITY=0"
if defined ULTRASINGER_PYTORCH_INDEX (
    set "CUDA_VARIANT=%ULTRASINGER_PYTORCH_INDEX%"
    exit /b 0
)
where nvidia-smi >nul 2>&1
if errorlevel 1 exit /b 0
for /f "usebackq delims=" %%V in (`powershell -NoProfile -Command "$m = 0; foreach ($l in (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null)) { if ($l -match '^\s*(\d+)\.(\d+)') { $v = [int]$matches[1] * 10 + [int]$matches[2]; if ($v -gt $m) { $m = $v } } }; $m"`) do set "CUDA_CAPABILITY=%%V"
if %CUDA_CAPABILITY% GTR 0 if %CUDA_CAPABILITY% LSS 75 set "CUDA_VARIANT=cu126"
exit /b 0
