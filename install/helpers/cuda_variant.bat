@echo off
REM Sets CUDA_VARIANT to the CUDA variant of the PyTorch index for this
REM machine's NVIDIA GPU:
REM   cu128  CUDA 12.8 build, for GPUs with compute capability 7.5 or newer
REM   cu126  CUDA 12.6 build, for older GPUs (compute capability 5.0 to 7.0) -
REM          the CUDA 12.8 build has no kernels for them
REM and CUDA_CAPABILITY to the highest compute capability of the machine's
REM NVIDIA GPUs, as 75 for 7.5 (0 when unknown), and CUDA_LOWEST_CAPABILITY
REM to the lowest one (0 when unknown). With several GPUs the newest one
REM decides: PyTorch takes the fastest GPU as its first device. An unknown
REM compute capability gives cu128. A variant already chosen with
REM ULTRASINGER_PYTORCH_INDEX is kept. nvidia-smi gets 30 seconds to answer.
REM A query that fails or does not answer in time, and a GPU that does not
REM report its compute capability, make the whole answer unknown: an update
REM then keeps the build it has.
set "CUDA_VARIANT=cu128"
set "CUDA_CAPABILITY=0"
set "CUDA_LOWEST_CAPABILITY=0"
if defined ULTRASINGER_PYTORCH_INDEX (
    set "CUDA_VARIANT=%ULTRASINGER_PYTORCH_INDEX%"
    exit /b 0
)
where nvidia-smi >nul 2>&1
if errorlevel 1 exit /b 0
for /f "usebackq tokens=1,2 delims=|" %%A in (`powershell -NoProfile -Command "$m = 0; $lo = 0; $u = 0; $o = @(); $c = Get-Command nvidia-smi -ErrorAction SilentlyContinue | Select-Object -First 1; if ($c) { $i = New-Object Diagnostics.ProcessStartInfo $c.Source, '--query-gpu=compute_cap --format=csv,noheader'; $i.UseShellExecute = $false; $i.RedirectStandardOutput = $true; $i.RedirectStandardError = $true; $p = [Diagnostics.Process]::Start($i); $t = $p.StandardOutput.ReadToEndAsync(); $null = $p.StandardError.ReadToEndAsync(); if ($p.WaitForExit(30000)) { if ($p.ExitCode -eq 0) { $o = $t.Result -split [char]10 } else { $u = 1 } } else { taskkill /T /F /PID $p.Id 2>&1 | Out-Null; $u = 1 } }; foreach ($l in $o) { if ($l.Trim() -eq '') { continue }; if ($l -match '^\s*(\d+)\.(\d+)') { $v = [int]$matches[1] * 10 + [int]$matches[2]; if ($v -gt $m) { $m = $v }; if ($lo -eq 0 -or $v -lt $lo) { $lo = $v } } else { $u = 1 } }; if ($u) { $m = 0; $lo = 0 }; [string]$m + '|' + $lo"`) do (
    set "CUDA_CAPABILITY=%%A"
    set "CUDA_LOWEST_CAPABILITY=%%B"
)
if %CUDA_CAPABILITY% GTR 0 if %CUDA_CAPABILITY% LSS 75 set "CUDA_VARIANT=cu126"
exit /b 0
