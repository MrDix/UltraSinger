@echo off
setlocal enabledelayedexpansion
REM Update an existing UltraSinger installation.
REM
REM Handles the CUDA case where the installer protects pyproject.toml and
REM uv.lock with git skip-worktree: a plain "git pull" refuses to update
REM those files. This script backs the protected files up, temporarily
REM lifts the protection, pulls, re-applies the CUDA configuration and
REM restores the protection - then syncs dependencies (without rebuilding
REM the venv from scratch). If any step fails, the backed-up files and the
REM protection are restored, so a failed update never leaves a CUDA
REM install half-converted to CPU.
REM
REM Every update also locks the newest yt-dlp release: video platforms change
REM their internals often, so the yt-dlp version pinned in uv.lock soon fails
REM to download. If that upgrade is not possible (e.g. offline), the pinned
REM version is kept.

pushd "%~dp0"
cd /d ..
echo Current directory: %cd%
set "PATH=%USERPROFILE%\.local\bin;!PATH!"

where git >nul 2>&1
if !errorlevel! neq 0 (
    echo Error: git is required to update.
    pause
    exit /b 1
)

REM --- Ensure ffmpeg is present (same check as the installer) ----------------
if exist "%~dp0helpers\ensure_ffmpeg.bat" (
    call "%~dp0helpers\ensure_ffmpeg.bat"
)

REM --- Detect whether this is a CUDA-protected install -----------------------
set "IS_CUDA="
git ls-files -v pyproject.toml 2>nul | findstr /b /c:"S" >nul 2>&1
if !errorlevel! equ 0 set "IS_CUDA=1"
findstr /c:"whl/cu" pyproject.toml >nul 2>&1
if !errorlevel! equ 0 set "IS_CUDA=1"

set "BACKUP_DIR="
if defined IS_CUDA (
    echo CUDA-protected install detected - lifting the pyproject/uv.lock
    echo protection for the update...
    set "BACKUP_DIR=%TEMP%\ultrasinger_update_%RANDOM%%RANDOM%"
    mkdir "!BACKUP_DIR!"
    copy /y pyproject.toml "!BACKUP_DIR!\" >nul
    copy /y uv.lock "!BACKUP_DIR!\" >nul
    git update-index --no-skip-worktree pyproject.toml 2>nul
    git update-index --no-skip-worktree uv.lock 2>nul
    git checkout -- pyproject.toml uv.lock
) else (
    REM The in-app yt-dlp update rewrites uv.lock; such a local change would
    REM make "git pull" fail as soon as the repository's uv.lock changes.
    REM It is not lost: the newest yt-dlp is locked again after the pull.
    git diff --quiet HEAD -- uv.lock 2>nul
    if !errorlevel! equ 1 (
        echo Discarding the local changes to uv.lock - the newest yt-dlp is
        echo locked again after the update.
        git checkout HEAD -- uv.lock
    )
)

echo Pulling latest changes...
git pull --ff-only
if !errorlevel! neq 0 (
    echo Error: git pull failed. Resolve the issue above and re-run.
    set "PULLED="
    set "KEEP_BACKUP="
    goto :restore_and_fail
)

REM ---------------------------------------------------------------------------
REM Keep everything above, down to and including the "git pull --ff-only" line,
REM byte for byte as it is. cmd.exe reads a running batch file piece by piece:
REM when the pull replaces this file, the update.bat that is running (the one
REM from before the pull) carries on at the same byte offset in the new file -
REM with the same beginning, that is the line right after the pull. Add new
REM steps below this point only, and give every variable they use its value
REM down here: of those, an earlier update.bat only sets IS_CUDA and BACKUP_DIR
REM before its pull. pytest/test_install_scripts.py checks that the beginning
REM stays unchanged.
REM ---------------------------------------------------------------------------
set "PULLED=1"
set "UNRECORDED_WARNED="
set "KEEP_BACKUP="
set "CUDA_VARIANT="
REM The CUDA build the CUDA installer and every update record in
REM .ultrasinger-gpu-build ^(the CPU installer removes it^). A stopped update or
REM a failed write can leave pyproject.toml without its CUDA index; the file
REM then tells which build to put back.
set "SAVED_BUILD="
REM Only a first line of "cu" and digits counts.
if exist ".ultrasinger-gpu-build" set /p SAVED_BUILD=<".ultrasinger-gpu-build" 2>nul
set "SAVED_REST="
if defined SAVED_BUILD if "!SAVED_BUILD:~0,2!"=="cu" set "SAVED_REST=!SAVED_BUILD:~2!"
if not defined SAVED_REST set "SAVED_BUILD="
REM what is left after removing every digit must be nothing
for %%D in (0 1 2 3 4 5 6 7 8 9) do if defined SAVED_REST set "SAVED_REST=!SAVED_REST:%%D=!"
if defined SAVED_REST set "SAVED_BUILD="
set "RECOVERY_BACKUP="
if not defined IS_CUDA if defined SAVED_BUILD (
    set "IS_CUDA=1"
    echo pyproject.toml has no CUDA index, but this installation uses the !SAVED_BUILD! build
    echo of PyTorch ^(an earlier update did not finish^): the update puts it back. To stay
    echo on the CPU build, delete .ultrasinger-gpu-build and run the update again.
    REM The part before the pull took this for a CPU installation and saved
    REM nothing: the files as pulled are saved now, so a failure below goes back
    REM to them ^(and the record^), and the next update tries again.
    if not defined BACKUP_DIR (
        set "RECOVERY_BACKUP=1"
        set "BACKUP_DIR=%TEMP%\ultrasinger_update_!RANDOM!!RANDOM!"
        mkdir "!BACKUP_DIR!" >nul 2>&1
        set "SAVED_BOTH="
        REM a copy that fails (a full disk) can leave a short file: its result counts
        copy /y pyproject.toml "!BACKUP_DIR!\" >nul 2>&1 && copy /y uv.lock "!BACKUP_DIR!\" >nul 2>&1 && set "SAVED_BOTH=1"
        if not defined SAVED_BOTH (
            echo Error: could not save pyproject.toml and uv.lock before putting the
            echo CUDA build back, so they were left as pulled.
            rmdir /s /q "!BACKUP_DIR!" 2>nul
            set "BACKUP_DIR="
            goto :restore_and_fail
        )
    )
)
if defined IS_CUDA call :read_previous_pyproject
if not defined CUDA_VARIANT if defined SAVED_BUILD set "CUDA_VARIANT=!SAVED_BUILD!"
if not defined CUDA_VARIANT set "CUDA_VARIANT=cu128"
REM The default CUDA build no longer runs on every GPU it used to: an older
REM GPU moves to the build that still has kernels for it, and a GPU newer
REM than the cu126 build supports moves to cu128. A cu126 chosen by hand for a
REM GPU both builds support stays. ULTRASINGER_PYTORCH_INDEX chooses the
REM build by hand, as for the install.
if defined IS_CUDA if defined ULTRASINGER_PYTORCH_INDEX (
    set "CUDA_VARIANT=!ULTRASINGER_PYTORCH_INDEX!"
    echo Using the !CUDA_VARIANT! build of PyTorch ^(ULTRASINGER_PYTORCH_INDEX^).
)
REM The index the installation had goes back into pyproject.toml before the
REM GPU is checked: a run stopped during the check leaves a CUDA installation
REM that the next update recognises. The record of the build must hold it
REM before the check starts.
if defined IS_CUDA if not defined ULTRASINGER_PYTORCH_INDEX (
    call :record_gpu_build
    if errorlevel 1 call :warn_unrecorded
    powershell -NoProfile -Command "$c = [IO.File]::ReadAllText('pyproject.toml'); $c = $c -replace 'whl/cpu','whl/!CUDA_VARIANT!'; [IO.File]::WriteAllText('pyproject.toml', $c)"
)
if defined IS_CUDA if not defined ULTRASINGER_PYTORCH_INDEX if exist "%~dp0helpers\cuda_variant.bat" (
    set "PREVIOUS_VARIANT=!CUDA_VARIANT!"
    call "%~dp0helpers\cuda_variant.bat"
    set "GPU_VARIANT=!CUDA_VARIANT!"
    set "CUDA_VARIANT=!PREVIOUS_VARIANT!"
    if "!PREVIOUS_VARIANT!"=="cu128" if "!CUDA_CAPABILITY!"=="0" (
        echo Note: nvidia-smi did not report the compute capability of the GPU, so the
        echo cu128 build of PyTorch is kept. If UltraSinger says at its start that the
        echo build does not support the GPU, run the update again after
        echo   set ULTRASINGER_PYTORCH_INDEX=cu126
    )
    if "!PREVIOUS_VARIANT!"=="cu128" if "!GPU_VARIANT!"=="cu126" (
        set "CUDA_VARIANT=cu126"
        echo This GPU needs the cu126 build of PyTorch ^(the cu128 build no longer supports it^).
    )
    REM The move must leave no GPU without kernels: with a GPU older than
    REM compute capability 7.5 beside it, cu126 stays: UltraSinger then runs
    REM on the GPU the build supports.
    if "!PREVIOUS_VARIANT!"=="cu126" if !CUDA_CAPABILITY! GTR 90 (
        if !CUDA_LOWEST_CAPABILITY! GEQ 75 (
            set "CUDA_VARIANT=cu128"
            echo This GPU needs the cu128 build of PyTorch ^(the cu126 build does not support it^).
        ) else (
            echo Note: the cu126 build of PyTorch is kept for the older GPU of this machine
            echo ^(another GPU is older than compute capability 7.5^); it
            echo does not support the newest one. To use the newest GPU, run the update again after
            echo   set ULTRASINGER_PYTORCH_INDEX=cu128
        )
    )
)

if defined IS_CUDA (
    echo Re-applying the CUDA PyTorch index ^(!CUDA_VARIANT!^)...
    call :record_gpu_build
    if errorlevel 1 call :warn_unrecorded
    powershell -NoProfile -Command "$c = [IO.File]::ReadAllText('pyproject.toml'); $c = $c -replace 'whl/(cpu|cu\d+)','whl/!CUDA_VARIANT!'; [IO.File]::WriteAllText('pyproject.toml', $c)"
    findstr /c:"whl/!CUDA_VARIANT!" pyproject.toml >nul 2>&1
    if errorlevel 1 (
        echo Error: could not write the CUDA index ^(!CUDA_VARIANT!^) into pyproject.toml.
        goto :restore_and_fail
    )
)

echo Resolving dependencies with the newest yt-dlp...
uv lock --upgrade-package yt-dlp
if !errorlevel! neq 0 (
    echo Warning: could not upgrade yt-dlp - keeping the version from uv.lock.
    if defined IS_CUDA (
        uv lock
        if !errorlevel! neq 0 (
            echo Error during uv lock
            goto :restore_and_fail
        )
    )
)

REM Stop a running instance from this folder so uv can replace locked files.
REM The folder is handed over in an environment variable, so quotes in its
REM name cannot break the command.
set "US_REPO_ROOT=%CD%"
powershell -NoProfile -Command "$root = $env:US_REPO_ROOT; $venv = Join-Path $root '.venv'; foreach ($p in (Get-CimInstance Win32_Process | Where-Object { ($_.ExecutablePath -and $_.ExecutablePath.StartsWith($venv, [System.StringComparison]::OrdinalIgnoreCase)) -or ($_.Name -eq 'node.exe' -and $_.CommandLine -and $_.CommandLine.ToLower().Contains('bgutil') -and $_.CommandLine.ToLower().Contains($root.ToLower())) })) { try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; Write-Host ('Closed running UltraSinger process (PID ' + $p.ProcessId + ').') } catch {} }"
if exist ".venv" timeout /t 2 /nobreak >nul

REM Avoid uv hardlink warnings when the cache and project are on different drives.
if not defined UV_LINK_MODE (
    set "UV_CACHE_PATH="
    for /f "delims=" %%D in ('uv cache dir 2^>nul') do set "UV_CACHE_PATH=%%D"
    if defined UV_CACHE_PATH (
        if /i not "!UV_CACHE_PATH:~0,1!"=="!CD:~0,1!" set "UV_LINK_MODE=copy"
    )
)

echo Syncing dependencies...
uv sync --extra gui --extra scoring --extra potoken
if !errorlevel! neq 0 (
    echo Error during uv sync
    goto :restore_and_fail
)

if defined IS_CUDA (
    echo Restoring the CUDA configuration protection...
    git update-index --skip-worktree pyproject.toml
    git update-index --skip-worktree uv.lock
    if not defined KEEP_BACKUP rmdir /s /q "!BACKUP_DIR!" 2>nul
)

REM Update the PO-token provider too, so a single "update" refreshes
REM everything (code, Python packages AND the provider) - the user never
REM needs to run the full installer just to pick up a provider change.
REM Non-fatal: provider setup exits non-zero when Node.js/git are missing.
if exist "%~dp0helpers\setup_potoken_provider.bat" (
    call "%~dp0helpers\setup_potoken_provider.bat" "install\update.bat"
)

echo.
echo Update completed.
echo.
REM Started from the GUI's update question: start the GUI again (it quit for
REM the update). A failed update stops at its pause above instead, so the
REM error stays readable. The launcher is named relative to the checkout (the
REM current folder): a full path in this block breaks on a ")" in it.
if defined ULTRASINGER_RESTART_GUI (
    set "ULTRASINGER_RESTART_GUI="
    echo Starting UltraSinger again...
    start "UltraSinger" cmd /c .\run_gui_on_windows.bat
    exit /b 0
)
pause
exit /b 0

:warn_unrecorded
REM The code is already pulled: stopping now would leave it beside the old
REM packages. The record only lets a later update that stops half-way find
REM the CUDA build again, so this update goes on without it.
if defined UNRECORDED_WARNED exit /b 0
set "UNRECORDED_WARNED=1"
echo Warning: could not record the CUDA build ^(!CUDA_VARIANT!^) in .ultrasinger-gpu-build.
echo The update goes on; if a later update stops half-way, it may not find the
echo right CUDA build again. Make .ultrasinger-gpu-build a writable file to fix this.
exit /b 0

:record_gpu_build
REM Records CUDA_VARIANT in .ultrasinger-gpu-build: written to a temporary file
REM of its own that then replaces the record, so a run stopped while writing
REM leaves the previous record intact and no other path is used. Exits with 1
REM when the record does not hold it (also when a folder is in its place).
if "!SAVED_BUILD!"=="!CUDA_VARIANT!" exit /b 0
if exist ".ultrasinger-gpu-build\" (
    echo .ultrasinger-gpu-build is a folder - remove it so the CUDA build can be recorded.
    exit /b 1
)
set "GPU_BUILD_TMP=.ultrasinger-gpu-build.!RANDOM!!RANDOM!.tmp"
(echo !CUDA_VARIANT!)> "!GPU_BUILD_TMP!" 2>nul
REM the staging file is checked before it replaces the record (a full disk
REM can leave it short)
findstr /x /c:"!CUDA_VARIANT!" "!GPU_BUILD_TMP!" >nul 2>&1 && move /y "!GPU_BUILD_TMP!" ".ultrasinger-gpu-build" >nul 2>&1
if exist "!GPU_BUILD_TMP!" del /q "!GPU_BUILD_TMP!" 2>nul
findstr /x /c:"!CUDA_VARIANT!" ".ultrasinger-gpu-build" >nul 2>&1
if errorlevel 1 exit /b 1
set "SAVED_BUILD=!CUDA_VARIANT!"
exit /b 0

:read_previous_pyproject
REM The pyproject.toml of the installation, as copied before the pull. It gives
REM the CUDA variant of the PyTorch index to put back - cu128 unless the user
REM picked another one, e.g. cu126 for an older driver.
if not defined BACKUP_DIR exit /b 0
if not exist "!BACKUP_DIR!\pyproject.toml" exit /b 0
set "US_PREVIOUS_PYPROJECT=!BACKUP_DIR!\pyproject.toml"
for /f "delims=" %%V in ('powershell -NoProfile -Command "$m = [regex]::Match([IO.File]::ReadAllText($env:US_PREVIOUS_PYPROJECT), 'whl/(cu[0-9]+)'); if ($m.Success) { $m.Groups[1].Value }"') do set "CUDA_VARIANT=%%V"
REM Only the index line is carried over to the new pyproject.toml: say so, and
REM keep the copy, when the file had other local changes - that is, when it is
REM not the file of a recent commit with just the index line changed. Recent
REM commits are the current one (a run stopped after its pull left that
REM file), the one before this pull (ORIG_HEAD) and the two HEAD was on
REM before its latest moves: an update that failed after its pull put back
REM the file of the commit before that pull.
set "KEEP_BACKUP=1"
for %%R in (HEAD ORIG_HEAD HEAD@{1} HEAD@{2}) do if defined KEEP_BACKUP call :compare_with_commit %%R
del "!BACKUP_DIR!\pyproject.base" "!BACKUP_DIR!\numstat.txt" 2>nul
if defined KEEP_BACKUP (
    echo Note: pyproject.toml has local changes besides the CUDA index. The
    echo update replaces them; your previous file is kept as
    echo   !BACKUP_DIR!\pyproject.toml
)
exit /b 0

:compare_with_commit
REM Clears KEEP_BACKUP when the copy is the pyproject.toml of the given commit
REM with at most one line changed. git diff exits with 1 for differences and
REM for a file it cannot read alike, so only an identical file, exit code 0,
REM or a count of exactly one changed line clears it - anything else keeps it.
git show "%~1:pyproject.toml" > "!BACKUP_DIR!\pyproject.base" 2>nul || exit /b 0
git diff --no-index --numstat --ignore-cr-at-eol "!BACKUP_DIR!\pyproject.base" "!BACKUP_DIR!\pyproject.toml" > "!BACKUP_DIR!\numstat.txt" 2>nul
if !errorlevel! equ 0 set "KEEP_BACKUP="
for /f "usebackq tokens=1,2" %%A in ("!BACKUP_DIR!\numstat.txt") do if "%%A %%B"=="1 1" set "KEEP_BACKUP="
exit /b 0

:restore_and_fail
if defined IS_CUDA if defined BACKUP_DIR (
    echo.
    echo Update failed - restoring the previous CUDA configuration...
    copy /y "!BACKUP_DIR!\pyproject.toml" pyproject.toml >nul 2>&1
    copy /y "!BACKUP_DIR!\uv.lock" uv.lock >nul 2>&1
    REM files saved after the pull were not protected: protection would make
    REM the next pull refuse an upstream change to them
    if not defined RECOVERY_BACKUP git update-index --skip-worktree pyproject.toml 2>nul
    if not defined RECOVERY_BACKUP git update-index --skip-worktree uv.lock 2>nul
    if not defined KEEP_BACKUP rmdir /s /q "!BACKUP_DIR!" 2>nul
)
if defined PULLED (
    echo.
    echo The update is incomplete: the code was updated, but the Python
    echo packages could not be brought up to date with it, so UltraSinger may
    echo fail to start or to work. Fix the problem shown above ^(e.g. no
    echo internet connection, proxy settings, files locked by a running
    echo UltraSinger^) and run install\update.bat again. If it keeps failing,
    echo install\auto_install.bat builds the environment anew.
)
pause
exit /b 1
