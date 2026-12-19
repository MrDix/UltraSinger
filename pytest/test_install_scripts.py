"""Tests for the install / update scripts in install/ and the GUI launchers.

Every script that locks the dependencies must lock the newest yt-dlp (video
platforms change often, so the pinned yt-dlp soon fails to download) and fall
back to the pinned version when that is not possible. update.sh, the Linux
install scripts, auto_install.sh and the shell helpers are also run for real
against throw-away git repositories with stubs for uv, nvidia-smi, rocminfo,
lspci, node and npm;
on Windows, so are update.bat, the Windows install scripts and the batch helper.
"""

import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "install"
UPGRADE = "uv lock --upgrade-package yt-dlp"

INSTALL_SCRIPTS = [
    "CPU/windows_cpu.bat", "CPU/linux_cpu.sh", "CPU/macos_cpu.sh",
    "CUDA/windows_cuda_gpu.bat", "CUDA/linux_cuda_gpu.sh",
]
UPDATE_SCRIPTS = ["update.bat", "update.sh"]


def _lines(script: str) -> list[str]:
    return [line.strip() for line in (INSTALL / script).read_text(encoding="utf-8").splitlines()]


def _index(lines: list[str], predicate) -> int:
    return next(i for i, line in enumerate(lines) if predicate(line))


def test_shell_scripts_are_executable_in_git():
    """A clone on Linux or macOS can start every shell script directly
    (install/auto_install.sh, install/update.sh, ...): git stores them as
    executable. A checkout on Windows does not keep the mode itself, so it
    is set in the index (git update-index --chmod=+x). Only the helper that
    is sourced, not run, needs none."""
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(["git", "ls-files", "-s", "--", "*.sh", "*.command"], cwd=REPO,
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        pytest.skip(f"git cannot read this checkout: {result.stderr.strip()}")
    listing = result.stdout
    modes = {line.split("\t", 1)[1]: line.split()[0] for line in listing.splitlines()}
    assert "install/auto_install.sh" in modes, listing
    sourced = {"install/helpers/gpu_build_record.sh"}
    not_executable = sorted(path for path, mode in modes.items() if mode != "100755" and path not in sourced)
    assert not not_executable, not_executable


@pytest.mark.parametrize("script", INSTALL_SCRIPTS + UPDATE_SCRIPTS)
def test_locks_the_newest_ytdlp_before_syncing(script):
    lines = _lines(script)
    upgrade = _index(lines, lambda l: UPGRADE in l)
    sync = _index(lines, lambda l: l.startswith("uv sync"))
    assert upgrade < sync


@pytest.mark.parametrize("script", INSTALL_SCRIPTS)
def test_install_falls_back_to_the_pinned_version(script):
    lines = _lines(script)
    upgrade = _index(lines, lambda l: UPGRADE in l)
    sync = _index(lines, lambda l: l.startswith("uv sync"))
    assert "uv lock" in lines[upgrade + 1:sync], "no plain 'uv lock' fallback after the yt-dlp upgrade"
    assert any("Warning: could not upgrade yt-dlp" in l for l in lines[upgrade:sync])


# The line that puts the uv of the install scripts first on PATH, and the launcher's uv check
LAUNCHERS = {
    "run_gui_on_windows.bat": ('set "PATH=%USERPROFILE%\\.local\\bin;', "where uv"),
    "run_gui_on_linux.sh": ('export PATH="$HOME/.local/bin:', "if [ -z \"$USE_VENV\" ] && ! command -v uv"),
    "run_gui_on_mac.command": ('export PATH="$HOME/.local/bin:', "if [ -z \"$USE_VENV\" ] && ! command -v uv"),
}

# How each launcher starts the GUI with the environment's Python, and with uv
VENV_START = {
    "run_gui_on_windows.bat": (r'".venv\Scripts\python.exe" src\gui_main.py', r'set "PATH=%CD%\.venv\Scripts;'),
    "run_gui_on_linux.sh": ("exec .venv/bin/python src/gui_main.py", 'export PATH="$VIRTUAL_ENV/bin:'),
    "run_gui_on_mac.command": ("exec .venv/bin/python src/gui_main.py", 'export PATH="$VIRTUAL_ENV/bin:'),
}
UV_START = "uv run --extra gui python src/gui_main.py"


@pytest.mark.parametrize("script", sorted(LAUNCHERS))
def test_gui_launcher_prefers_the_installed_uv(script):
    prefer, check = LAUNCHERS[script]
    lines = [line.strip() for line in (REPO / script).read_text(encoding="utf-8").splitlines()]
    assert _index(lines, lambda l: l.startswith(prefer)) < _index(lines, lambda l: l.startswith(check))


@pytest.mark.parametrize("script", sorted(VENV_START))
def test_gui_launcher_starts_with_the_environments_python(script):
    """With a .venv the GUI starts without uv run, its scripts first on PATH; uv
    run stays the way when there is no environment yet."""
    start, path = VENV_START[script]
    lines = [line.strip() for line in (REPO / script).read_text(encoding="utf-8").splitlines()]
    venv = _index(lines, lambda l: l == start)
    assert _index(lines, lambda l: l.startswith(path)) < venv < _index(lines, lambda l: l == UV_START)


def test_windows_gui_launcher_needs_no_uv_with_an_environment():
    lines = [line.strip() for line in (REPO / "run_gui_on_windows.bat").read_text(encoding="utf-8").splitlines()]
    probe = _index(lines, lambda l: l == r'".venv\Scripts\python.exe" -c "import PySide6.QtWebEngineWidgets" >nul 2>&1 && set "USE_VENV=1"')
    skip = _index(lines, lambda l: l == "if defined USE_VENV goto check_ffmpeg")
    assert probe < skip < _index(lines, lambda l: l.startswith("where uv")) < _index(lines, lambda l: l == ":check_ffmpeg")
    assert _index(lines, lambda l: l == "if defined UV_PROJECT_ENVIRONMENT goto check_uv") < probe
    # the activation does not outlive the launcher in the caller's Command Prompt
    assert _index(lines, lambda l: l == "setlocal") < _index(lines, lambda l: l.startswith('set "PATH='))


@pytest.mark.parametrize("script", ["run_gui_on_linux.sh", "run_gui_on_mac.command"])
def test_unix_gui_launcher_uses_the_environment_only_with_the_gui_packages(script):
    text = (REPO / script).read_text(encoding="utf-8")
    assert '.venv/bin/python -c "import PySide6.QtWebEngineWidgets" &> /dev/null; then' in text
    assert '[ -z "$UV_PROJECT_ENVIRONMENT" ]' in text


@pytest.mark.parametrize("script", UPDATE_SCRIPTS)
def test_update_discards_a_local_lock_change_before_pulling(script):
    lines = _lines(script)
    discard = _index(lines, lambda l: "git checkout HEAD -- uv.lock" in l)
    pull = _index(lines, lambda l: l.startswith("git pull"))
    assert discard < pull
    assert any("git diff --quiet HEAD -- uv.lock" in l for l in lines[:pull])


# cmd.exe reads a running batch file piece by piece: when update.bat pulls a new
# version of itself, the running one carries on at the same byte offset in the
# new file. So everything up to and including the pull line stays as released.
UPDATE_BAT_PULL_LINE = b"\r\ngit pull --ff-only\r\n"
UPDATE_BAT_UNTIL_PULL_SHA256 = "f3a7bcdfbcf2fed45eb03c3d3ea10195469a65f4deee02d2676466bb28ceda59"


def test_update_bat_keeps_its_beginning_up_to_the_pull():
    """An update.bat that pulls this version must carry on right after the pull in it."""
    data = (INSTALL / "update.bat").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert data.count(UPDATE_BAT_PULL_LINE) == 1
    end = data.index(UPDATE_BAT_PULL_LINE) + len(UPDATE_BAT_PULL_LINE)
    assert hashlib.sha256(data[:end]).hexdigest() == UPDATE_BAT_UNTIL_PULL_SHA256, (
        "install/update.bat changed before its pull: an update.bat that pulls this version would carry "
        "on at the wrong place in it - add new steps after the pull (see the comment there)")


WINDOWS_INSTALL_SCRIPTS = ["CPU/windows_cpu.bat", "CUDA/windows_cuda_gpu.bat"]


@pytest.mark.parametrize("script", WINDOWS_INSTALL_SCRIPTS)
def test_windows_install_hands_uv_a_python_version_not_a_path(script):
    """A path read back from Python's output is garbled for non-ASCII user folders (ANSI vs. OEM code page)."""
    text = (INSTALL / script).read_text(encoding="utf-8")
    assert "sys.executable" not in text
    assert 'uv sync --python "!PYTHON_VERSION!"' in text


@pytest.mark.parametrize("script", WINDOWS_INSTALL_SCRIPTS)
def test_windows_install_succeeds_whatever_the_provider_setup_returns(script):
    """The PO-token setup is optional: its exit code must not become the install's exit code."""
    lines = _lines(script)
    provider = _index(lines, lambda l: "setup_potoken_provider.bat" in l)
    fail = _index(lines, lambda l: l == ":restore_and_fail")
    assert "exit /b 0" in lines[provider:fail]


def test_auto_install_bat_works_from_the_repository_root():
    """Started from install\\ (a double-click), it must still find this installation's .venv and processes."""
    lines = _lines("auto_install.bat")
    root = _index(lines, lambda l: l == 'pushd "%~dp0.."')
    assert root < _index(lines, lambda l: "%CD%" in l and not l.startswith("REM"))


def _git_files(*patterns: str) -> list[str]:
    return subprocess.run(["git", "ls-files", "--", *patterns], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout.split()


@pytest.mark.skipif(shutil.which("git") is None, reason="reads the git attributes")
def test_shell_scripts_keep_lf_line_endings_in_every_checkout():
    """bash fails on CR, so a Windows checkout (core.autocrlf) must not convert the shell scripts."""
    scripts = _git_files("*.sh", "*.command")
    assert "install/update.sh" in scripts and "run_gui_on_mac.command" in scripts
    attrs = subprocess.run(["git", "check-attr", "eol", "--", *scripts], cwd=REPO, check=True,
                           capture_output=True, text=True).stdout.splitlines()
    assert attrs and all(line.endswith(": eol: lf") for line in attrs), attrs
    for script in scripts:
        blob = subprocess.run(["git", "show", f"HEAD:{script}"], cwd=REPO, capture_output=True).stdout
        assert b"\r" not in blob, f"{script} has CR line endings in the repository"


UV_INSTALLER = re.compile(r"astral\.sh/uv/(?:([0-9][^/\s]*)/)?install\.(?:sh|ps1)")


def test_the_uv_installer_is_pinned_to_one_version_everywhere():
    """Install scripts, the container image, the notebook and the CI install the same, fixed uv release."""
    versions = {}
    for rel in INSTALL_SCRIPTS + ["../colab/UltraSinger.ipynb", "../run_gui_on_linux.sh", "../run_gui_on_mac.command",
                                  "../.github/workflows/main.yml"]:
        text = (INSTALL / rel).read_text(encoding="utf-8")
        found = UV_INSTALLER.findall(text)
        assert found, f"{rel} does not install uv"
        assert all(found), f"{rel} runs the unpinned uv installer"
        versions[rel] = set(found)
    image = re.findall(r"COPY --from=ghcr\.io/astral-sh/uv:(\S+) ", (REPO / "Dockerfile").read_text(encoding="utf-8"))
    assert image, "the Dockerfile does not install a pinned uv"
    versions["Dockerfile"] = set(image)
    assert len(set().union(*versions.values())) == 1, versions


def test_every_uv_setup_action_in_ci_is_pinned_to_that_release():
    """Every step of every workflow (and local composite action) that uses the
    uv setup action pins the release of the install scripts as its "version"
    (read as YAML, so the spelling of a step does not matter)."""
    import yaml  # a dependency of the project (no skip: the check must not vanish)

    release = re.findall(r"COPY --from=ghcr\.io/astral-sh/uv:(\S+) ",
                         (REPO / "Dockerfile").read_text(encoding="utf-8"))[0]
    github = REPO / ".github"
    files = [*github.glob("workflows/*.yml"), *github.glob("workflows/*.yaml"),
             *github.glob("actions/**/action.yml"), *github.glob("actions/**/action.yaml")]
    found = {}
    for path in sorted(files):
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        # the steps of each job of a workflow, or the steps a composite action runs
        step_lists = [(name, (job or {}).get("steps")) for name, job in (document.get("jobs") or {}).items()]
        step_lists.append(("runs", (document.get("runs") or {}).get("steps")))
        for where, steps in step_lists:
            for step in steps or []:
                # owner and repository names are not case-sensitive
                if not re.match(r"astral-sh/setup-uv(?:[/@]|$)", str((step or {}).get("uses") or "").strip(),
                                re.IGNORECASE):
                    continue
                version = (step.get("with") or {}).get("version")
                assert version is not None, f"{path.name} ({where}) sets up uv without a pinned version"
                found.setdefault(path.name, set()).add(str(version))
    assert "tests.yml" in found, "the test workflow does not set up uv"
    assert set().union(*found.values()) == {release}, (found, release)


def _assignment(text: str, name: str) -> str:
    match = re.search(rf'^\s*(?:set ")?{name}="?([^"\r\n]+)"?\s*$', text, re.MULTILINE)
    assert match, f"{name} not found"
    return match.group(1)


def test_po_token_provider_is_pinned_to_the_plugin_version_in_the_lock():
    """The provider server is built from the release that matches the yt-dlp plugin in uv.lock."""
    sh = (INSTALL / "helpers/setup_potoken_provider.sh").read_text(encoding="utf-8")
    bat = (INSTALL / "helpers/setup_potoken_provider.bat").read_text(encoding="utf-8")
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    plugin = next(p["version"] for p in lock["package"] if p["name"] == "bgutil-ytdlp-pot-provider")
    for name in ("PROVIDER_TAG", "PROVIDER_COMMIT", "NODE_MIN_MAJOR"):
        assert _assignment(sh, name) == _assignment(bat, name), name
    assert _assignment(sh, "PROVIDER_TAG") == plugin
    assert re.fullmatch(r"[0-9a-f]{40}", _assignment(sh, "PROVIDER_COMMIT"))
    # the GUI's stand-in for the plugin version (Docker image, expected provider version)
    gui = (REPO / "src/gui/potoken_provider.py").read_text(encoding="utf-8")
    assert re.search(rf'^_PINNED_PROVIDER_VERSION = "{re.escape(plugin)}"$', gui, re.MULTILINE)
    # the requirement allows exactly the pinned major version
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = next(r for r in project["project"]["optional-dependencies"]["potoken"]
                       if r.startswith("bgutil-ytdlp-pot-provider"))
    assert requirement == f"bgutil-ytdlp-pot-provider>={plugin},<{int(plugin.split('.')[0]) + 1}"
    # nothing may fetch or build an unpinned provider any more
    for text in (sh, bat):
        assert "pull --ff-only" not in text and "npm install" not in text and "--yes" not in text


def test_pytorch_is_pinned_to_one_release_everywhere():
    """whisperx pins older PyTorch packages: the overrides must name the versions of the project, and the
    container image and the notebook, which install PyTorch themselves, the same ones."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    packages = ("torch", "torchaudio", "torchvision")
    pins = {r.split("==")[0]: r for r in project["project"]["dependencies"] if r.split("==")[0] in packages}
    assert sorted(pins) == sorted(packages), pins
    overrides = project["tool"]["uv"]["override-dependencies"]
    for pin in pins.values():
        assert pin in overrides, pin
    # the lock of every build: the ROCm build asks for a package that only its own index has
    assert "triton-rocm; python_version < '0'" in overrides
    for name in packages:
        assert project["tool"]["uv"]["sources"][name] == [{"index": "pytorch"}]
    command = f"{pins['torch']} {pins['torchvision']} {pins['torchaudio']} --index-url https://download.pytorch.org/whl/"
    for file in ("Dockerfile", "colab/UltraSinger.ipynb"):
        assert command in (REPO / file).read_text(encoding="utf-8"), file
    # the image is built with the default CUDA build unless another one is asked for
    assert "ARG PYTORCH_INDEX=cu128\n" in (REPO / "Dockerfile").read_text(encoding="utf-8").replace("\r\n", "\n")


def test_container_build_context_leaves_out_local_state():
    """Only an allowlist goes into the image: never cookies, tokens, environments or songs."""
    patterns = [line.strip() for line in (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    assert patterns[0] == "*"
    included = {p[1:] for p in patterns if p.startswith("!")}
    assert included <= {"pyproject.toml", "uv.lock", "LICENSE", "README.md", "src", "tools"}, included
    assert "**/cookies.txt" in patterns


def test_container_user_has_a_writable_home_for_the_model_caches():
    dockerfile = (REPO / "Dockerfile").read_text(encoding="utf-8")
    user = dockerfile.index("USER 1000:1000")
    for env in ("ENV HOME=/home/ultrasinger", "HF_HOME=", "TORCH_HOME=", "XDG_CACHE_HOME="):
        assert -1 < dockerfile.find(env) < user, env
    assert 'chown -R 1000:1000 /app/UltraSinger "$HOME"' in dockerfile
    assert "/root/.local/bin" not in dockerfile  # not readable for that user


@pytest.mark.parametrize("compose", ["container/compose-cpu.yml", "container/compose-gpu.yml"])
def test_compose_mounts_do_not_create_root_owned_paths(compose):
    yaml = pytest.importorskip("yaml")
    service = yaml.safe_load((REPO / compose).read_text(encoding="utf-8"))["services"]["ultrasinger"]
    binds = [v for v in service["volumes"] if isinstance(v, dict) and v.get("type") == "bind"]
    assert {b["target"] for b in binds} == {"/app/UltraSinger/input", "/app/UltraSinger/output"}
    assert all(b["bind"]["create_host_path"] is False for b in binds)
    assert "model-cache:/home/ultrasinger/.cache" in service["volumes"]
    assert not any("cookies" in str(v) for v in service["volumes"])


# --------------------------------------------------------------------------
# update.sh, run for real
# --------------------------------------------------------------------------

STUB_UV = """#!/bin/bash
echo "$*" >> "$UV_STUB_LOG"
case "$*" in
    "lock --upgrade-package yt-dlp") [ -n "$UV_STUB_FAIL_UPGRADE" ] && exit 1 ;;
    "lock") [ -n "$UV_STUB_FAIL_LOCK" ] && exit 1 ;;
    sync*)
        mkdir -p .venv
        if [ -n "$UV_STUB_LOCK_PARTIAL" ]; then mkdir -p .venv/locked; touch .venv/locked/f; chmod 555 .venv/locked; fi
        if [ -n "$UV_STUB_FAIL_SYNC" ]; then touch .venv/partial; exit 1; fi
        touch .venv/marker-new ;;
esac
exit 0
"""
UV_STUB_SWITCHES = ("UV_STUB_FAIL_UPGRADE", "UV_STUB_FAIL_LOCK", "UV_STUB_FAIL_SYNC", "UV_STUB_LOCK_PARTIAL")

# nvidia-smi of a machine with the GPU $SMI_CC / $SMI_CUDA describe (SMI_CC "6.1 8.6": one line per GPU),
# or (SMI_NONE) without an NVIDIA GPU
STUB_NVIDIA_SMI = """#!/bin/bash
[ -n "$SMI_NONE" ] && exit 9
case "$*" in
    *name,memory.total*) echo "NVIDIA Test GPU, 8192" ;;
    *compute_cap*) printf '%s\n' ${SMI_CC:-8.6} ;;
    "") echo "| NVIDIA-SMI 999.99    Driver Version: 999.99    CUDA Version: ${SMI_CUDA:-13.0} |" ;;
esac
"""

# On Windows "bash" may resolve to WSL; set ULTRASINGER_TEST_BASH to a Git Bash
# (e.g. C:\Program Files\Git\bin\bash.exe) to run these tests there.
BASH = os.environ.get("ULTRASINGER_TEST_BASH") or (None if sys.platform == "win32" else shutil.which("bash"))
needs_bash = pytest.mark.skipif(BASH is None or shutil.which("git") is None,
                                reason="runs install/update.sh with bash and git")


def _git(cwd: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=cwd, env=env, check=True,
                          capture_output=True, text=True).stdout


def _commit_lock(repo: Path, content: str) -> None:
    (repo / "uv.lock").write_text(content, encoding="utf-8")
    _git(repo, "commit", "-qam", "lock")
    _git(repo, "push", "-q", "origin", "main")


def _installation(tmp_path: Path, script: str) -> Path:
    """An "installation" with install/<script>, cloned from a remote whose uv.lock has moved on since."""
    remote, seed, app = tmp_path / "remote.git", tmp_path / "seed", tmp_path / "app"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    _git(tmp_path, "clone", "-q", "-c", "core.autocrlf=false", str(remote), str(seed))
    _git(seed, "symbolic-ref", "HEAD", "refs/heads/main")
    (seed / "install").mkdir()
    text = (INSTALL / script).read_text(encoding="utf-8").replace("\r\n", "\n")
    (seed / "install" / script).write_text(text, encoding="utf-8",
                                           newline="\r\n" if script.endswith(".bat") else "\n")
    (seed / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/cpu"\n', encoding="utf-8")
    (seed / "uv.lock").write_text("lock v1\n", encoding="utf-8")
    added = [f"install/{script}"]
    if script.endswith(".sh"):  # the shell scripts source the writer of the GPU build record
        (seed / "install/helpers").mkdir()
        (seed / "install" / GPU_RECORD_HELPER).write_text(
            (INSTALL / GPU_RECORD_HELPER).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        added.append(f"install/{GPU_RECORD_HELPER}")
    _git(seed, "add", *added, "pyproject.toml", "uv.lock")
    _git(seed, "commit", "-qm", "init")
    _git(seed, "push", "-q", "origin", "main")
    _git(tmp_path, "clone", "-q", "-c", "core.autocrlf=false", str(remote), str(app))
    _commit_lock(seed, "lock v2\n")  # upstream changes uv.lock after the install
    return app


def _change_upstream_pyproject(app: Path, extra: str) -> None:
    seed = app.parent / "seed"
    (seed / "pyproject.toml").write_text(f'url = "https://download.pytorch.org/whl/cpu"\n{extra}',
                                         encoding="utf-8")
    _git(seed, "commit", "-qam", "pyproject")
    _git(seed, "push", "-q", "origin", "main")


@pytest.fixture
def install(tmp_path):
    """update.sh in an "installation" whose upstream has moved on; uv is a stub."""
    app = _installation(tmp_path, "update.sh")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(STUB_UV, encoding="utf-8", newline="\n")
    (bin_dir / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", HOME=str(tmp_path / "home"),
               UV_STUB_LOG=str(log), UV_LINK_MODE="copy", TMPDIR=(tmp_path / "tmp").as_posix())
    for key in (*UV_STUB_SWITCHES, "ULTRASINGER_PYTORCH_INDEX"):
        env.pop(key, None)

    def run(**extra):
        result = subprocess.run([BASH, str(app / "install" / "update.sh")], cwd=app, env=dict(env, **extra),
                                capture_output=True, text=True, timeout=120)
        calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, calls

    return app, run


@needs_bash
def test_update_cpu_install_replaces_the_local_lock_and_upgrades_ytdlp(install):
    app, run = install
    (app / "uv.lock").write_text("lock with a newer yt-dlp from the app\n", encoding="utf-8")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Discarding the local changes to uv.lock" in result.stdout
    assert (app / "uv.lock").read_text(encoding="utf-8") == "lock v2\n"  # the pull went through
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]


@needs_bash
def test_update_cpu_install_continues_when_the_upgrade_fails(install):
    app, run = install
    result, calls = run(UV_STUB_FAIL_UPGRADE="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Warning: could not upgrade yt-dlp" in result.stdout
    assert "Discarding" not in result.stdout  # nothing local to discard
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]


GPU_BUILD_FILE = ".ultrasinger-gpu-build"  # the GPU build an installation uses, for the updates to put back
GPU_RECORD_HELPER = "helpers/gpu_build_record.sh"  # writes GPU_BUILD_FILE, sourced by the shell scripts


def _make_cuda(app: Path, variant: str = "cu128", extra: str = "") -> None:
    (app / "pyproject.toml").write_text(f'url = "https://download.pytorch.org/whl/{variant}"\n{extra}',
                                        encoding="utf-8")
    (app / "uv.lock").write_text("cuda lock with a newer yt-dlp\n", encoding="utf-8")
    _git(app, "update-index", "--skip-worktree", "pyproject.toml", "uv.lock")


def _protected(app: Path) -> bool:
    flags = _git(app, "ls-files", "-v", "pyproject.toml", "uv.lock").split()
    return flags.count("S") == 2


@needs_bash
def test_update_cuda_install_upgrades_ytdlp_and_keeps_the_protection(install):
    app, run = install
    _make_cuda(app)
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]


@needs_bash
def test_update_cuda_install_falls_back_to_a_plain_lock(install):
    app, run = install
    _make_cuda(app)
    result, calls = run(UV_STUB_FAIL_UPGRADE="1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == ["lock --upgrade-package yt-dlp", "lock", "sync --extra gui --extra scoring --extra potoken"]
    assert _protected(app)


@needs_bash
def test_update_cuda_install_restores_its_files_when_locking_fails(install):
    app, run = install
    _make_cuda(app)
    result, calls = run(UV_STUB_FAIL_UPGRADE="1", UV_STUB_FAIL_LOCK="1")
    assert result.returncode != 0
    assert "restoring the previous GPU configuration" in result.stdout
    assert (app / "uv.lock").read_text(encoding="utf-8") == "cuda lock with a newer yt-dlp\n"
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert calls == ["lock --upgrade-package yt-dlp", "lock"]


@needs_bash
def test_update_cuda_install_keeps_its_cuda_variant(install):
    app, run = install
    _make_cuda(app, "cu126")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert (app / "uv.lock").read_text(encoding="utf-8") == "lock v2\n"  # the pull went through
    assert _protected(app)
    assert "Note: pyproject.toml has local changes" not in result.stdout


@needs_bash
def test_update_rocm_install_keeps_its_index(install):
    app, run = install
    _make_cuda(app, "rocm7.2")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/rocm7.2" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert (app / "uv.lock").read_text(encoding="utf-8") == "lock v2\n"  # the pull went through
    assert _protected(app)
    assert "Note: pyproject.toml has local changes" not in result.stdout


def _add_cuda_variant_helper(app: Path, tmp_path: Path) -> None:
    """The helper that picks the CUDA build, and an nvidia-smi that reports $SMI_CC as compute capability."""
    _write_script(app / "install/helpers/cuda_variant.sh", (INSTALL / "helpers/cuda_variant.sh").read_text("utf-8"))
    _write_script(tmp_path / "bin" / "nvidia-smi", STUB_NVIDIA_SMI)


@needs_bash
@pytest.mark.parametrize("cc, variant", [("6.1", "cu126"), ("7.0", "cu126"), ("7.5", "cu128"), ("8.6", "cu128")])
def test_update_moves_a_gpu_the_default_cuda_build_no_longer_supports(install, tmp_path, cc, variant):
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("needs the cu126 build" in result.stdout) == (variant == "cu126")
    assert _protected(app)


@needs_bash
@pytest.mark.parametrize("cc, variant", [("6.1 8.6", "cu128"), ("8.6 6.1", "cu128"), ("6.1 7.0", "cu126")])
def test_update_decides_by_the_newest_of_several_gpus(install, tmp_path, cc, variant):
    """PyTorch takes the fastest GPU as its first device, whatever order nvidia-smi lists them in."""
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_bash
@pytest.mark.parametrize("cc, variant", [("10.0", "cu128"), ("12.0", "cu128"), ("9.0", "cu126"), ("7.0", "cu126")])
def test_update_moves_a_cu126_install_on_a_gpu_that_build_does_not_support(install, tmp_path, cc, variant):
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("needs the cu128 build" in result.stdout) == (variant == "cu128")
    assert _protected(app)


@needs_bash
@pytest.mark.parametrize("cc, variant, note", [("12.0 7.5", "cu128", False), ("12.0 6.1", "cu126", True),
                                               ("6.1 12.0", "cu126", True), ("12.0 N/A", "cu126", False)])
def test_update_moves_a_cu126_install_only_when_every_gpu_keeps_its_kernels(install, tmp_path, cc, variant, note):
    """With a GPU older than compute capability 7.5 beside the new one, cu126 stays: it runs on the older GPU.
    A GPU that does not report its compute capability makes the answer unknown: the build stays too."""
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("kept for the older GPU" in result.stdout) == note
    assert ("ULTRASINGER_PYTORCH_INDEX=cu128" in result.stdout) == note


@needs_bash
def test_update_keeps_cu128_when_a_gpu_does_not_report_its_compute_capability(install, tmp_path):
    """The unreported GPU may be the newer one the conversion uses: no move to cu126."""
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC="6.1 N/A")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "did not report the compute capability" in result.stdout


def _run_cuda_variant(tmp_path: Path, smi: str, *args: str, **extra) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / "bin"
    _write_script(bin_dir / "nvidia-smi", smi)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **extra)
    env.pop("ULTRASINGER_PYTORCH_INDEX", None)
    return subprocess.run([BASH, str(INSTALL / "helpers/cuda_variant.sh"), *args], env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=100)


@needs_bash
@pytest.mark.parametrize("args, cc, printed", [(["--capability"], "6.1 12.0", "120"),
                                               (["--lowest-capability"], "12.0 6.1", "61"),
                                               (["--lowest-capability"], "12.0 N/A", ""),
                                               (["--capability"], "12.0 N/A", ""),
                                               ([], "6.1 N/A", "cu128"),
                                               (["--capabilities"], "6.1 12.0 7.5", "120 61"),
                                               (["--capabilities"], "12.0 N/A", ""),
                                               ([], "6.1 7.0", "cu126")])
def test_cuda_variant_reports_the_capabilities_of_several_gpus(tmp_path, args, cc, printed):
    result = _run_cuda_variant(tmp_path, STUB_NVIDIA_SMI, *args, SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == printed


@needs_bash
def test_update_checks_the_gpu_before_the_gpu_configuration_is_reset(install, tmp_path):
    """A run stopped while nvidia-smi is slow must leave an installation the next update sees as GPU."""
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    seen = tmp_path / "seen_pyproject.toml"
    _write_script(tmp_path / "bin" / "nvidia-smi",
                  STUB_NVIDIA_SMI.replace("#!/bin/bash\n", f'#!/bin/bash\ncp pyproject.toml "{seen.as_posix()}"\n', 1))
    result, calls = run(SMI_CC="12.0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in seen.read_text(encoding="utf-8")
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_bash
@pytest.mark.parametrize("protected", [False, True])
def test_update_puts_back_the_gpu_build_an_unfinished_update_lost(install, protected):
    """A stopped update (or a failed write) left pyproject.toml with the CPU index; the recorded build returns."""
    app, run = install
    (app / GPU_BUILD_FILE).write_text("rocm7.2\n", encoding="utf-8")
    if protected:
        _git(app, "update-index", "--skip-worktree", "pyproject.toml", "uv.lock")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/rocm7.2" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert ("an earlier update did not finish" in result.stdout) == (not protected)


@needs_bash
@pytest.mark.parametrize("content", ["", "cpu\n", "cu128; rm -rf /\n", "junk\ncu126\n"])
def test_update_ignores_a_missing_or_odd_gpu_build_record(install, content):
    app, run = install
    if content:
        (app / GPU_BUILD_FILE).write_text(content, encoding="utf-8")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert not _protected(app)


@needs_bash
def test_update_changes_nothing_when_it_cannot_record_the_gpu_build(install):
    """The record must hold the build before the GPU configuration is reset for the pull."""
    app, run = install
    _make_cuda(app, "cu126")
    (app / GPU_BUILD_FILE).mkdir()
    result, calls = run()
    assert result.returncode == 1, result.stdout + result.stderr
    assert "could not record the GPU build" in result.stdout
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert calls == []


@needs_bash
def test_update_goes_on_when_it_cannot_record_another_gpu_build_after_the_pull(install, tmp_path):
    """The code is pulled by then: stopping would leave it beside the old packages."""
    app, run = install
    _make_cuda(app)
    (app / GPU_BUILD_FILE).write_text("cu128\n", encoding="utf-8")  # the pre-pull check needs no write
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC="6.1", **{"BASH_FUNC_mktemp%%": '() { case "$1" in .ultrasinger-gpu-build.*) return 1;; esac; command mktemp "$@"; }'})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Warning: could not record the GPU build (cu126)" in result.stdout
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert any(c.startswith("sync") for c in calls), calls


@needs_bash
def test_update_records_the_gpu_build(install, tmp_path):
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC="6.1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu126"


@needs_bash
def test_update_records_the_gpu_build_with_a_folder_next_to_the_record(install, tmp_path):
    """The record is written through a temporary file of its own: no fixed staging name can block it."""
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    (app / (GPU_BUILD_FILE + ".tmp")).mkdir()
    (app / (GPU_BUILD_FILE + ".tmp") / "keep").write_text("data", encoding="utf-8")
    result, calls = run(SMI_CC="6.1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu126"
    assert (app / (GPU_BUILD_FILE + ".tmp") / "keep").read_text(encoding="utf-8") == "data"
    assert sorted(p.name for p in app.glob(GPU_BUILD_FILE + "*")) == [GPU_BUILD_FILE, GPU_BUILD_FILE + ".tmp"]


@needs_bash
def test_update_asks_nvidia_smi_once(install, tmp_path):
    """Both capabilities the decision uses come from the same answer."""
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    log = tmp_path / "smi.log"
    smi = tmp_path / "bin" / "nvidia-smi"
    _write_script(smi, STUB_NVIDIA_SMI.replace("#!/bin/bash\n", f'#!/bin/bash\necho "$*" >> "{log.as_posix()}"\n', 1))
    result, calls = run(SMI_CC="12.0 8.6")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert log.read_text(encoding="utf-8").count("compute_cap") == 1


@needs_bash
@pytest.mark.parametrize("args", [["--capability"], ["--lowest-capability"], ["--capabilities"]])
def test_cuda_variant_discards_the_answer_of_a_failed_query(tmp_path, args):
    """An nvidia-smi that reports one GPU and then fails has not reported them all."""
    result = _run_cuda_variant(tmp_path, "#!/bin/bash\necho 12.0\nexit 1\n", *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == ""


@needs_bash
def test_cuda_variant_stops_waiting_for_an_nvidia_smi_that_does_not_answer(tmp_path):
    """A driver whose nvidia-smi does not answer must not hold up the update: after 30 s it counts as unknown."""
    started = time.monotonic()
    result = _run_cuda_variant(tmp_path, "#!/bin/bash\nexec sleep 120\n", "--capability")
    assert time.monotonic() - started < 90
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == ""


@needs_bash
def test_update_keeps_a_cuda_variant_chosen_by_hand(install, tmp_path):
    """Only the default variant is checked against the GPU."""
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC="8.6")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_bash
def test_update_uses_the_cuda_variant_chosen_for_it(install, tmp_path):
    """ULTRASINGER_PYTORCH_INDEX chooses the build by hand, as for the install."""
    app, run = install
    _make_cuda(app, "cu126")
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC="12.0", ULTRASINGER_PYTORCH_INDEX="cu126")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "Using the cu126 build" in result.stdout
    assert _protected(app)


@needs_bash
@pytest.mark.parametrize("cc, note", [("N/A", True), ("8.6", False)])
def test_update_tells_when_the_gpu_reports_no_compute_capability(install, tmp_path, cc, note):
    app, run = install
    _make_cuda(app)
    _add_cuda_variant_helper(app, tmp_path)
    result, calls = run(SMI_CC=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("did not report the compute capability" in result.stdout) == note
    assert ("ULTRASINGER_PYTORCH_INDEX=cu126" in result.stdout) == note


def _native(path: str) -> Path:
    """A path printed by the script; Git Bash prints C:/x as /c/x."""
    drive = re.match(r"/([a-zA-Z])/(.*)", path)
    return Path(f"{drive.group(1)}:/{drive.group(2)}") if sys.platform == "win32" and drive else Path(path)


@needs_bash
def test_update_cuda_install_keeps_a_copy_of_other_local_pyproject_changes(install):
    app, run = install
    _make_cuda(app, extra='extra = "mine"\n')
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "extra" not in (app / "pyproject.toml").read_text(encoding="utf-8")
    kept = re.search(r"kept as\s+(\S+pyproject\.toml)", result.stdout)
    assert kept, result.stdout
    assert 'extra = "mine"' in _native(kept.group(1)).read_text(encoding="utf-8")


@needs_bash
def test_update_cuda_install_reports_a_failed_sync(install):
    app, run = install
    _make_cuda(app, "cu126")
    result, calls = run(UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert "restoring the previous GPU configuration" in result.stdout
    assert "The update is incomplete" in result.stdout and "install/update.sh again" in result.stdout
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_bash
def test_update_cpu_install_reports_a_failed_sync(install):
    app, run = install
    result, calls = run(UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert "The update is incomplete" in result.stdout
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]


@needs_bash
def test_update_after_a_failed_update_reports_no_local_changes(install):
    """A failed update puts the pyproject.toml of before its pull back; the next run must not call that an edit."""
    app, run = install
    _make_cuda(app)
    _change_upstream_pyproject(app, 'new = "upstream"\n')
    result, calls = run(UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0 and "restoring the previous GPU configuration" in result.stdout
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "local changes besides the GPU index" not in result.stdout
    pyproject = (app / "pyproject.toml").read_text(encoding="utf-8")
    assert 'new = "upstream"' in pyproject and "whl/cu128" in pyproject


@needs_bash
def test_update_reports_no_incomplete_update_when_the_pull_fails(install, tmp_path):
    app, run = install
    _git(app, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    result, calls = run()
    assert result.returncode != 0
    assert "The update is incomplete" not in result.stdout
    assert calls == []


# --------------------------------------------------------------------------
# Linux install scripts, run for real
# --------------------------------------------------------------------------

def _write_script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    path.chmod(0o755)


COMPLETE_MARKER = ".ultrasinger-complete"  # written into .venv once it is fully built


def _venv(app: Path) -> list[str]:
    """The files in .venv, without the completion marker."""
    if not (app / ".venv").is_dir():
        return []
    return sorted(p.name for p in (app / ".venv").iterdir() if p.name != COMPLETE_MARKER)


@pytest.fixture
def linux_install(tmp_path):
    """A CPU installation with a working .venv; the helpers and uv are stubs."""
    app = tmp_path / "app"
    for rel in ("CPU/linux_cpu.sh", "CUDA/linux_cuda_gpu.sh", "ROCm/linux_rocm_gpu.sh", "helpers/cuda_variant.sh",
                GPU_RECORD_HELPER):
        _write_script(app / "install" / rel, (INSTALL / rel).read_text(encoding="utf-8"))
    _write_script(app / "install/helpers/check_build_tools.sh", "#!/bin/bash\nexit 0\n")
    _write_script(app / "install/helpers/setup_potoken_provider.sh",
                  "#!/bin/bash\necho \"stub provider for $1\"\nexit 2\n")
    (app / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/cpu"\n', encoding="utf-8")
    (app / "uv.lock").write_text("lock cpu\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", str(app))
    _git(app, "add", "-A")
    _git(app, "commit", "-qm", "init")
    (app / ".venv").mkdir()
    (app / ".venv" / "marker-old").write_text("old", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    _write_script(bin_dir / "uv", STUB_UV)
    _write_script(bin_dir / "nvidia-smi", STUB_NVIDIA_SMI)
    log = tmp_path / "uv.log"
    (tmp_path / "tmp").mkdir()
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", HOME=str(tmp_path / "home"),
               UV_STUB_LOG=str(log), TMPDIR=(tmp_path / "tmp").as_posix())
    for key in (*UV_STUB_SWITCHES, "ULTRASINGER_PYTORCH_INDEX", "SMI_CC", "SMI_NONE"):
        env.pop(key, None)

    def run(script, **extra):
        log.unlink(missing_ok=True)
        result = subprocess.run([BASH, str(app / "install" / script)], cwd=tmp_path, env=dict(env, **extra),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, calls

    return app, run


def _make_cuda_install(app: Path) -> None:
    (app / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/cu128"\n', encoding="utf-8")
    (app / "uv.lock").write_text("lock cuda\n", encoding="utf-8")
    _git(app, "update-index", "--skip-worktree", "pyproject.toml", "uv.lock")


@needs_bash
def test_linux_install_replaces_the_environment_when_it_succeeds(linux_install):
    app, run = linux_install
    result, calls = run("CPU/linux_cpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _venv(app) == ["marker-new"]
    assert (app / ".venv" / COMPLETE_MARKER).exists()
    assert not (app / ".venv.old").exists()
    assert calls == ["--version", "lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]
    assert "full-quality video downloads are NOT enabled yet" in result.stdout  # the provider is optional


@needs_bash
def test_linux_install_keeps_the_previous_installation_when_locking_fails(linux_install):
    app, run = linux_install
    _make_cuda_install(app)
    result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_UPGRADE="1", UV_STUB_FAIL_LOCK="1")
    assert result.returncode != 0
    assert "restoring the previous installation" in result.stdout
    assert _venv(app) == ["marker-old"]
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert (app / "uv.lock").read_text(encoding="utf-8") == "lock cuda\n"
    assert _protected(app)


@needs_bash
def test_linux_install_keeps_the_previous_environment_when_syncing_fails(linux_install):
    app, run = linux_install
    _make_cuda_install(app)
    result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert _venv(app) == ["marker-old"]
    assert not (app / ".venv.old").exists()
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_bash
@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs a folder that POSIX permissions keep from being deleted")
def test_linux_install_never_moves_the_previous_environment_into_a_leftover(linux_install):
    """When the half-built .venv cannot be removed, the previous one stays in .venv.old, not inside .venv."""
    app, run = linux_install
    try:
        result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_SYNC="1", UV_STUB_LOCK_PARTIAL="1")
        assert result.returncode != 0
        assert "is kept in" in result.stdout
        assert (app / ".venv.old" / "marker-old").exists()
        assert not (app / ".venv" / ".venv.old").exists()
    finally:
        locked = app / ".venv" / "locked"
        if locked.exists():
            locked.chmod(0o755)


@needs_bash
def test_linux_cuda_install_restores_the_cpu_installation_when_syncing_fails(linux_install):
    app, run = linux_install
    result, calls = run("CUDA/linux_cuda_gpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert _venv(app) == ["marker-old"]
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert not _protected(app)


@needs_bash
def test_linux_cpu_install_forgets_the_gpu_build(linux_install):
    app, run = linux_install
    (app / GPU_BUILD_FILE).write_text("cu128\n", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (app / GPU_BUILD_FILE).exists()


@needs_bash
def test_linux_cpu_install_that_fails_keeps_the_gpu_build_record(linux_install):
    app, run = linux_install
    (app / GPU_BUILD_FILE).write_text("rocm7.2\n", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "rocm7.2"


@needs_bash
def test_linux_cpu_install_puts_the_gpu_build_record_back_when_marking_it_complete_fails(linux_install):
    """The record is removed before the completion marker: a failed marker restores both."""
    app, run = linux_install
    (app / GPU_BUILD_FILE).write_text("rocm7.2\n", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh", **{"BASH_FUNC_touch%%": "() { return 1; }"})
    assert result.returncode != 0
    assert "restoring the previous installation" in result.stdout
    assert _venv(app) == ["marker-old"]
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "rocm7.2"
    assert not (app / (GPU_BUILD_FILE + ".tmp")).exists()


@needs_bash
def test_linux_cpu_install_puts_the_gpu_build_record_back_without_touching_other_paths(linux_install):
    """The record is written straight to its own name: a folder next to it is left as it is."""
    app, run = linux_install
    (app / GPU_BUILD_FILE).write_text("cu126\n", encoding="utf-8")
    (app / (GPU_BUILD_FILE + ".tmp")).mkdir()
    (app / (GPU_BUILD_FILE + ".tmp") / "keep").write_text("data", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh", **{"BASH_FUNC_touch%%": "() { return 1; }"})
    assert result.returncode != 0
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu126"
    assert (app / (GPU_BUILD_FILE + ".tmp") / "keep").read_text(encoding="utf-8") == "data"
    assert "could not be put back" not in result.stdout


@needs_bash
def test_linux_cpu_install_keeps_the_previous_one_when_the_gpu_build_record_stays(linux_install):
    """A record that cannot be removed would turn the CPU install back to GPU: the install fails and restores."""
    app, run = linux_install
    (app / GPU_BUILD_FILE).mkdir()
    (app / GPU_BUILD_FILE / "x").write_text("", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh")
    assert result.returncode != 0
    assert ".ultrasinger-gpu-build is a folder" in result.stdout
    assert _venv(app) == ["marker-old"]
    assert (app / GPU_BUILD_FILE / "x").exists()


@needs_bash
def test_linux_cpu_install_removes_the_gpu_build_record_before_it_changes_anything(linux_install, tmp_path):
    """An install stopped later (killed, no rollback) leaves no record beside a CPU pyproject.toml."""
    app, run = linux_install
    (app / GPU_BUILD_FILE).write_text("cu128\n", encoding="utf-8")
    seen = tmp_path / "record_seen.log"
    uv = tmp_path / "bin" / "uv"
    _write_script(uv, uv.read_text(encoding="utf-8").replace(
        "#!/bin/bash\n", f'#!/bin/bash\ncase "$1" in lock|sync) [ -e {GPU_BUILD_FILE} ] && echo "$1" >> "{seen.as_posix()}";; esac\n', 1))
    result, calls = run("CPU/linux_cpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not seen.exists()  # neither uv lock nor uv sync ran with the record in place
    assert not (app / GPU_BUILD_FILE).exists()


@needs_bash
def test_linux_cuda_install_protects_its_configuration(linux_install):
    app, run = linux_install
    result, calls = run("CUDA/linux_cuda_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _venv(app) == ["marker-new"]
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_bash
@pytest.mark.parametrize("smi, index", [
    ({"SMI_CC": "8.6"}, "cu128"), ({"SMI_CC": "7.5"}, "cu128"), ({"SMI_NONE": "1"}, "cu128"),
    # the CUDA 12.8 build has no kernels for GPUs older than compute capability 7.5
    ({"SMI_CC": "7.0"}, "cu126"), ({"SMI_CC": "6.1"}, "cu126"),
    ({"SMI_CC": "8.6", "ULTRASINGER_PYTORCH_INDEX": "cu126"}, "cu126"),
])
def test_linux_cuda_install_picks_the_cuda_build_for_the_gpu(linux_install, smi, index):
    app, run = linux_install
    result, calls = run("CUDA/linux_cuda_gpu.sh", **smi)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{index}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == index
    assert "stub provider for install/CUDA/linux_cuda_gpu.sh" in result.stdout


@needs_bash
def test_linux_cuda_install_warns_when_a_folder_is_in_place_of_the_gpu_build_record(linux_install):
    """Nothing is put inside the folder, and the install says the build is not recorded."""
    app, run = linux_install
    (app / GPU_BUILD_FILE).mkdir()
    result, calls = run("CUDA/linux_cuda_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "could not record the GPU build" in result.stdout
    assert list((app / GPU_BUILD_FILE).iterdir()) == []
    assert not list(app.glob(GPU_BUILD_FILE + ".*"))


@needs_bash
def test_linux_cuda_install_records_the_gpu_build_with_a_folder_next_to_the_record(linux_install):
    app, run = linux_install
    (app / (GPU_BUILD_FILE + ".tmp")).mkdir()
    result, calls = run("CUDA/linux_cuda_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu128"
    assert list((app / (GPU_BUILD_FILE + ".tmp")).iterdir()) == []


@needs_bash
def test_linux_cuda_install_replaces_another_gpu_index(linux_install):
    app, run = linux_install
    (app / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/rocm7.2"\n', encoding="utf-8")
    result, calls = run("CUDA/linux_cuda_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_bash
def test_linux_rocm_install_switches_the_index_and_protects_it(linux_install):
    app, run = linux_install
    result, calls = run("ROCm/linux_rocm_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _venv(app) == ["marker-new"]
    assert (app / "pyproject.toml").read_text(encoding="utf-8") == 'url = "https://download.pytorch.org/whl/rocm7.2"\n'
    assert _protected(app)
    assert calls == ["--version", "lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]
    # a later run of the provider setup is pointed at the script that keeps the ROCm build
    assert "stub provider for install/ROCm/linux_rocm_gpu.sh" in result.stdout


@needs_bash
def test_linux_rocm_install_replaces_a_cuda_index(linux_install):
    app, run = linux_install
    _make_cuda_install(app)
    result, calls = run("ROCm/linux_rocm_gpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/rocm7.2" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_bash
def test_linux_rocm_install_restores_the_cpu_installation_when_syncing_fails(linux_install):
    app, run = linux_install
    result, calls = run("ROCm/linux_rocm_gpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert _venv(app) == ["marker-old"]
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert not _protected(app)


@needs_bash
def test_linux_cpu_install_replaces_a_rocm_index(linux_install):
    app, run = linux_install
    (app / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/rocm7.2"\n', encoding="utf-8")
    (app / "uv.lock").write_text("lock rocm\n", encoding="utf-8")
    _git(app, "update-index", "--skip-worktree", "pyproject.toml", "uv.lock")
    result, calls = run("CPU/linux_cpu.sh")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / "pyproject.toml").read_text(encoding="utf-8") == 'url = "https://download.pytorch.org/whl/cpu"\n'
    assert not _protected(app)


@needs_bash
def test_linux_install_returns_to_the_previous_environment_after_an_interrupted_sync(linux_install):
    """Killed during the sync: .venv is half built, .venv.old is the working one - keep that one."""
    app, run = linux_install
    (app / ".venv").rename(app / ".venv.old")
    (app / ".venv").mkdir()
    (app / ".venv" / "half-built").write_text("x", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert _venv(app) == ["marker-old"]
    assert not (app / ".venv.old").exists()


@needs_bash
def test_linux_install_drops_the_backup_left_by_an_interrupted_clean_up(linux_install):
    """Killed after the sync: .venv is complete (marked), .venv.old is stale - keep .venv."""
    app, run = linux_install
    (app / ".venv" / COMPLETE_MARKER).write_text("", encoding="utf-8")
    (app / ".venv.old").mkdir()
    (app / ".venv.old" / "stale").write_text("x", encoding="utf-8")
    result, calls = run("CPU/linux_cpu.sh", UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert _venv(app) == ["marker-old"]
    assert not (app / ".venv.old").exists()


@needs_bash
@pytest.mark.parametrize("script", ["CPU/linux_cpu.sh", "CUDA/linux_cuda_gpu.sh"])
def test_linux_install_removes_its_incomplete_environment_when_there_was_none(linux_install, script):
    """A first installation that fails leaves no half-built .venv behind for the launchers to start."""
    app, run = linux_install
    shutil.rmtree(app / ".venv")
    result, calls = run(script, UV_STUB_FAIL_SYNC="1")
    assert result.returncode != 0
    assert "restoring the previous installation" in result.stdout
    assert not (app / ".venv").exists() and not (app / ".venv.old").exists()
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")


def test_macos_install_matches_the_linux_install():
    """macos_cpu.sh is linux_cpu.sh with BSD sed and its own name; keep the two in step."""
    linux = (INSTALL / "CPU/linux_cpu.sh").read_text(encoding="utf-8")
    macos = (INSTALL / "CPU/macos_cpu.sh").read_text(encoding="utf-8")
    expected = linux.replace("sed -i 's|", "sed -i '' 's|").replace('"install/CPU/linux_cpu.sh"',
                                                                     '"install/CPU/macos_cpu.sh"')
    assert macos.replace("\r\n", "\n") == expected.replace("\r\n", "\n")


# --------------------------------------------------------------------------
# install/helpers/check_build_tools.sh, run for real
# --------------------------------------------------------------------------

STUB_FIND_UV = """#!/bin/bash
if [ "$1 $2" = "python find" ] && [ -n "$UV_STUB_PYTHON" ]; then echo "$UV_STUB_PYTHON"; exit 0; fi
exit 2
"""
STUB_PYTHON = """#!/bin/bash
case "$2" in
    *version_info*) echo "3.12" ;;
    *Python.h*) [ -n "$PY_STUB_HEADERS" ] && exit 0; exit 1 ;;
esac
"""


@pytest.fixture
def build_tools(tmp_path):
    bin_dir = tmp_path / "bin"
    _write_script(bin_dir / "uv", STUB_FIND_UV)
    _write_script(tmp_path / "python3.12", STUB_PYTHON)
    script = tmp_path / "check_build_tools.sh"
    _write_script(script, (INSTALL / "helpers/check_build_tools.sh").read_text(encoding="utf-8"))

    def run(compiler=True, python=True, headers=True):
        if compiler:
            _write_script(bin_dir / "cc", "#!/bin/bash\nexit 0\n")
        # only the stubs on PATH, so a real compiler of this machine cannot answer
        env = dict(os.environ, PATH=str(bin_dir))
        env.pop("PY_STUB_HEADERS", None)
        env.pop("UV_STUB_PYTHON", None)
        if python:
            env["UV_STUB_PYTHON"] = (tmp_path / "python3.12").as_posix()
        if headers:
            env["PY_STUB_HEADERS"] = "1"
        return subprocess.run([BASH, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True,
                              timeout=60)

    return run


@needs_bash
def test_build_tools_check_passes_with_compiler_and_headers(build_tools):
    result = build_tools()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ACTION REQUIRED" not in result.stdout


@needs_bash
def test_build_tools_check_asks_for_a_compiler(build_tools):
    result = build_tools(compiler=False)
    assert result.returncode == 1
    assert "need a C compiler." in result.stdout and "build-essential" in result.stdout


@needs_bash
def test_build_tools_check_asks_for_the_python_headers(build_tools):
    result = build_tools(headers=False)
    assert result.returncode == 1
    assert "Python 3.12 headers" in result.stdout and "python3.12-dev" in result.stdout


@needs_bash
def test_build_tools_check_trusts_a_python_uv_still_downloads(build_tools):
    """No suitable Python yet: uv downloads a managed one, which brings its headers."""
    result = build_tools(python=False, headers=False)
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------
# auto_install.sh: which build a GPU gets
# --------------------------------------------------------------------------

@pytest.fixture
def auto_install(tmp_path):
    app = tmp_path / "app"
    _write_script(app / "install/auto_install.sh", (INSTALL / "auto_install.sh").read_text(encoding="utf-8"))
    _write_script(app / "install/helpers/ensure_ffmpeg.sh", "#!/bin/bash\nexit 0\n")
    for rel, build in (("CPU/linux_cpu.sh", "cpu"), ("CPU/macos_cpu.sh", "cpu on macOS"),
                       ("CUDA/linux_cuda_gpu.sh", "cuda"), ("ROCm/linux_rocm_gpu.sh", "rocm")):
        _write_script(app / "install" / rel, f"#!/bin/bash\necho 'RAN {build}'\n")
    bin_dir = tmp_path / "bin"
    _write_script(bin_dir / "nvidia-smi", STUB_NVIDIA_SMI)
    _write_script(bin_dir / "uv", "#!/bin/bash\nexit 0\n")
    # the machine the script finds: a Linux one, with the AMD devices the test describes
    _write_script(bin_dir / "rocminfo", '#!/bin/bash\n[ -n "$ROCMINFO_STUB" ] || exit 127\nprintf "%s\\n" "$ROCMINFO_STUB"\n')
    _write_script(bin_dir / "lspci", '#!/bin/bash\nprintf "%s\\n" "$LSPCI_STUB"\n')
    (tmp_path / "drm").mkdir()

    def run(*args, cc="8.6", cuda="13.0", amd_memory=(), **extra):
        env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", SMI_CC=cc, SMI_CUDA=cuda,
                   UV_LINK_MODE="copy", ULTRASINGER_SYSFS_DRM=(tmp_path / "drm").as_posix(),
                   **{"ULTRASINGER_TEST_OS": "Linux", **extra})
        for key in ("ULTRASINGER_BUILD", "SMI_NONE", "ROCMINFO_STUB", "LSPCI_STUB"):
            if key not in extra:
                env.pop(key, None)
        for number, memory in enumerate(amd_memory):  # as the amdgpu kernel driver describes its devices
            device = tmp_path / "drm" / f"card{number}" / "device"
            device.mkdir(parents=True)
            (device / "vendor").write_bytes(b"0x1002\n")
            (device / "mem_info_vram_total").write_bytes(f"{memory}\n".encode())
        return subprocess.run([BASH, str(app / "install/auto_install.sh"), *args], cwd=tmp_path, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)

    return run


@needs_bash
@pytest.mark.parametrize("cc, cuda", [("8.6", "13.0"), ("7.0", "12.0"), ("6.1", "12.0"), ("5.0", "12.0")])
def test_auto_install_uses_cuda_for_a_suitable_gpu(auto_install, cc, cuda):
    result = auto_install(cc=cc, cuda=cuda)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN cuda" in result.stdout


@needs_bash
@pytest.mark.parametrize("cc, cuda, reason", [
    # no CUDA build of PyTorch has kernels for compute capability 3.x
    ("3.7", "13.0", "compute capability is below 5.0"),
    ("8.6", "11.4", "does not support CUDA 12"),
])
def test_auto_install_uses_the_cpu_build_for_an_unsuitable_gpu(auto_install, cc, cuda, reason):
    result = auto_install(cc=cc, cuda=cuda)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN cpu" in result.stdout
    assert "cannot run the CUDA build" in result.stdout and reason in result.stdout


@needs_bash
@pytest.mark.parametrize("cc", ["3.7 8.6", "8.6 3.7"])
def test_auto_install_judges_the_newest_of_several_gpus(auto_install, cc):
    """PyTorch takes the fastest GPU as its first device, whatever order nvidia-smi lists them in."""
    result = auto_install(cc=cc)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN cuda" in result.stdout


@needs_bash
def test_auto_install_does_not_hold_unknown_values_against_the_gpu(auto_install):
    """An old nvidia-smi without the compute_cap field answers with an error text."""
    result = auto_install(cc='Field "compute_cap" is not a valid field to query.')
    assert "RAN cuda" in result.stdout


@needs_bash
def test_auto_install_warns_when_cuda_is_forced_on_an_unsuitable_gpu(auto_install):
    result = auto_install("--cuda", cc="3.7")
    assert "RAN cuda" in result.stdout
    assert "the CUDA build is forced, but this GPU cannot run it" in result.stdout


ROCMINFO = """ROCk module version 6.16.6 is loaded
=====================
HSA Agents
=====================
*******
Agent 1
*******
  Name:                    Example 8-Core Processor
  Marketing Name:          Example 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1201
  Uuid:                    GPU-0123456789abcdef
  Marketing Name:          Example Graphics Card
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1036
  Marketing Name:          Example Processor Graphics
  Device Type:             GPU
*** Done ***"""
ROCMINFO_NO_GPU = ROCMINFO.split("*******\nAgent 2")[0] + "*** Done ***"
LSPCI_AMD_CARD = ("00:02.0 Host bridge: Advanced Micro Devices, Inc. [AMD] Root Complex\n"
                  "03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Example Card (rev c0)")
LSPCI_OLD_ATI_CARD = "01:00.0 VGA compatible controller: ATI Technologies Inc Example Old Card"
LSPCI_OTHER_GPU = ("00:02.0 VGA compatible controller: Example Corporation Example Graphics\n"
                   "00:1f.3 Audio device: Advanced Micro Devices, Inc. [AMD] Audio Controller")
GIB = 1024 ** 3


@needs_bash
def test_auto_install_uses_rocm_for_an_amd_gpu_rocminfo_lists(auto_install):
    result = auto_install(SMI_NONE="1", ROCMINFO_STUB=ROCMINFO, amd_memory=(16 * GIB, 2 * GIB))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Detected AMD GPU: Example Graphics Card\n" in result.stdout
    assert "RAN rocm" in result.stdout
    assert "Found GPU: <name> (ROCm)" in result.stdout and "HIP_VISIBLE_DEVICES" in result.stdout


@needs_bash
def test_auto_install_uses_rocm_for_an_amd_gpu_lspci_lists(auto_install):
    """Without a ROCm installation there is no rocminfo: the card the amdgpu kernel driver runs counts."""
    result = auto_install(SMI_NONE="1", LSPCI_STUB=LSPCI_AMD_CARD, amd_memory=(2 * GIB, 16 * GIB))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Detected AMD GPU: Advanced Micro Devices, Inc. [AMD/ATI] Example Card (rev c0)\n" in result.stdout
    assert "RAN rocm" in result.stdout


@needs_bash
@pytest.mark.parametrize("lspci", [LSPCI_AMD_CARD, LSPCI_OLD_ATI_CARD])
def test_auto_install_needs_the_amdgpu_driver_for_a_card_lspci_lists(auto_install, lspci):
    """A card the amdgpu kernel driver does not run (it would tell its memory) is none ROCm can use."""
    result = auto_install(SMI_NONE="1", LSPCI_STUB=lspci)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN cpu" in result.stdout and "RAN rocm" not in result.stdout
    assert "force the ROCm build with --rocm" in result.stdout


@needs_bash
@pytest.mark.parametrize("machine", [
    {"LSPCI_STUB": LSPCI_OTHER_GPU},  # "VGA compatible controller" of another maker, AMD devices that are no GPU
    {"ROCMINFO_STUB": ROCMINFO_NO_GPU},
    {},
], ids=["other-gpu", "rocm-without-gpu", "nothing"])
def test_auto_install_uses_the_cpu_build_without_an_amd_gpu(auto_install, machine):
    result = auto_install(SMI_NONE="1", **machine)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No NVIDIA or AMD GPU detected." in result.stdout
    assert "RAN cpu" in result.stdout and "RAN rocm" not in result.stdout


@needs_bash
@pytest.mark.parametrize("machine", [{"ROCMINFO_STUB": ROCMINFO}, {"LSPCI_STUB": LSPCI_AMD_CARD}],
                         ids=["rocminfo", "lspci"])
def test_auto_install_uses_the_cpu_build_for_the_graphics_unit_of_a_processor(auto_install, machine):
    """Its few GB of memory do not hold the models."""
    result = auto_install(SMI_NONE="1", amd_memory=(2 * GIB,), **machine)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN cpu" in result.stdout and "RAN rocm" not in result.stdout


@needs_bash
def test_auto_install_prefers_the_nvidia_gpu(auto_install):
    result = auto_install(ROCMINFO_STUB=ROCMINFO, LSPCI_STUB=LSPCI_AMD_CARD, amd_memory=(16 * GIB,))
    assert "RAN cuda" in result.stdout and "Detected AMD GPU" not in result.stdout


@needs_bash
@pytest.mark.parametrize("forced", [{"args": ["--rocm"]}, {"ULTRASINGER_BUILD": "rocm"}], ids=["flag", "variable"])
def test_auto_install_rocm_can_be_forced(auto_install, forced):
    result = auto_install(*forced.get("args", []), SMI_NONE="1",
                          **{key: value for key, value in forced.items() if key != "args"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RAN rocm" in result.stdout


@needs_bash
def test_auto_install_cpu_can_be_forced_with_an_amd_gpu(auto_install):
    result = auto_install("--cpu", SMI_NONE="1", ROCMINFO_STUB=ROCMINFO)
    assert "RAN cpu" in result.stdout and "RAN rocm" not in result.stdout


@needs_bash
def test_auto_install_has_no_rocm_build_on_macos(auto_install):
    result = auto_install("--rocm", SMI_NONE="1", ULTRASINGER_TEST_OS="Darwin")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "only available on Linux" in result.stdout
    assert "RAN cpu on macOS" in result.stdout
    result = auto_install(SMI_NONE="1", ULTRASINGER_TEST_OS="Darwin", LSPCI_STUB=LSPCI_AMD_CARD,
                          amd_memory=(16 * GIB,))
    assert "RAN cpu on macOS" in result.stdout and "Detected AMD GPU" not in result.stdout
    assert "--rocm" not in result.stdout.split("Selected build")[0]  # no ROCm hint where there is no ROCm


def test_rocm_install_script_only_names_the_index():
    """It runs the steps of the CUDA install script, so the two cannot drift apart."""
    lines = [line for line in _lines("ROCm/linux_rocm_gpu.sh") if line and not line.startswith("#")]
    assert lines == ["set -e",
                     'ULTRASINGER_PYTORCH_INDEX=rocm7.2 exec bash "$(cd "$(dirname "$0")" && pwd)/../CUDA/linux_cuda_gpu.sh"']


# --------------------------------------------------------------------------
# install/helpers/setup_potoken_provider.sh, run for real against a local
# stand-in of the provider repository
# --------------------------------------------------------------------------

PROVIDER_URL = "https://github.com/Brainicism/bgutil-ytdlp-pot-provider.git"
STUB_NODE = """#!/bin/bash
case "$1" in
    -p) echo "$NODE_STUB_MAJOR" ;;
    --version) echo "v$NODE_STUB_MAJOR.0.0" ;;
esac
"""
STUB_NPM = """#!/bin/bash
echo "npm $*" >> "$BUILD_STUB_LOG"
mkdir -p node_modules && touch node_modules/.package-lock.json
"""
STUB_NPX = """#!/bin/bash
echo "npx $*" >> "$BUILD_STUB_LOG"
out=build
while [ $# -gt 0 ]; do [ "$1" = "--outDir" ] && out="$2"; shift; done
mkdir -p "$out" && echo built > "$out/main.js" && echo 'export const VERSION = "x";' > "$out/utils.js"
"""
BUILD_STEPS = ["npm ci --include=dev --no-audit --no-fund", "npx --no -- tsc --outDir build.new"]


def _commit_of(repo: Path, ref: str) -> str:
    return _git(repo, "rev-parse", ref).strip()


def _provider_releases(tmp_path: Path) -> tuple[Path, Path]:
    """Releases 1.0.0 and 2.0.0 of a provider stand-in: its source and a bare repository."""
    src = tmp_path / "provider-src"
    (src / "server" / "src").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(src))
    for version in ("1.0.0", "2.0.0"):
        (src / "server" / "src" / "main.ts").write_text(f"// {version}\n", encoding="utf-8")
        _git(src, "add", "-A")
        _git(src, "commit", "-qm", version)
        _git(src, "tag", version)
    remote = tmp_path / "provider.git"
    _git(tmp_path, "clone", "-q", "--bare", str(src), str(remote))
    return src, remote


@pytest.fixture
def provider(tmp_path):
    """Releases 1.0.0 and 2.0.0 of a provider stand-in, served from a local repository."""
    src, remote = _provider_releases(tmp_path)
    app = tmp_path / "app"
    _git(tmp_path, "init", "-q", str(app))  # the provider lives inside the UltraSinger checkout
    script = app / "install/helpers/setup_potoken_provider.sh"
    pinned = {"PROVIDER_TAG": "2.0.0", "PROVIDER_COMMIT": _commit_of(src, "2.0.0")}

    def install_helper(**pin):
        text = (INSTALL / "helpers/setup_potoken_provider.sh").read_text(encoding="utf-8")
        for name, value in dict(pinned, **pin).items():
            text = re.sub(rf"^{name}=.*$", f'{name}="{value}"', text, count=1, flags=re.MULTILINE)
        _write_script(script, text)

    bin_dir = tmp_path / "bin"
    for name, stub in (("node", STUB_NODE), ("npm", STUB_NPM), ("npx", STUB_NPX)):
        _write_script(bin_dir / name, stub)
    log = tmp_path / "build.log"
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", NODE_STUB_MAJOR="24",
               BUILD_STUB_LOG=str(log), ULTRASINGER_POTOKEN_SKIP_WARMUP="1",
               # fetch the stand-in instead of the real repository
               GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.{remote.as_uri()}.insteadOf",
               GIT_CONFIG_VALUE_0=PROVIDER_URL)

    def run(**extra):
        log.unlink(missing_ok=True)
        result = subprocess.run([BASH, str(script), "install/update.sh"], cwd=app, env=dict(env, **extra),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        steps = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, steps

    install_helper()
    checkout = app / ".potoken" / "bgutil-ytdlp-pot-provider"
    return {"src": src, "remote": remote, "checkout": checkout, "run": run, "install_helper": install_helper}


@needs_bash
def test_provider_is_built_from_the_pinned_release(provider):
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    checkout = provider["checkout"]
    assert _commit_of(checkout, "HEAD") == _commit_of(provider["src"], "2.0.0")
    assert steps == BUILD_STEPS
    assert (checkout / "server/build/.ultrasinger-commit").read_text(encoding="utf-8").strip() \
        == _commit_of(provider["src"], "2.0.0")
    assert not (checkout / "server/build.new").exists()


@needs_bash
def test_provider_checkout_of_another_release_is_moved_and_rebuilt(provider, tmp_path):
    checkout = provider["checkout"]
    _git(tmp_path, "clone", "-q", "--depth", "1", "--branch", "1.0.0", provider["remote"].as_uri(), str(checkout))
    (checkout / "server/src/main.ts").write_text("// local patch\n", encoding="utf-8")
    (checkout / "server/build").mkdir()
    (checkout / "server/build/main.js").write_text("old release\n", encoding="utf-8")
    (checkout / "server/tsconfig.tsbuildinfo").write_text("{}", encoding="utf-8")
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No such file" not in result.stderr  # an old build has no stamp yet
    assert _commit_of(checkout, "HEAD") == _commit_of(provider["src"], "2.0.0")
    assert (checkout / "server/src/main.ts").read_text(encoding="utf-8") == "// 2.0.0\n"
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "built\n"
    assert not (checkout / "server/tsconfig.tsbuildinfo").exists()  # a full, not an incremental build
    assert not (checkout / "server/build.old").exists()
    assert steps == BUILD_STEPS


@needs_bash
def test_provider_already_built_from_the_pinned_release_is_kept(provider):
    provider["run"]()
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already built" in result.stdout
    assert steps == []


@needs_bash
def test_provider_is_not_built_when_the_tag_points_elsewhere(provider):
    """A moved tag (the commit does not match the pinned one) must not be built."""
    provider["install_helper"](PROVIDER_COMMIT=_commit_of(provider["src"], "1.0.0"))
    result, steps = provider["run"]()
    assert result.returncode == 3
    assert "Could not download the provider source" in result.stdout
    assert steps == []
    assert not (provider["checkout"] / "server/build").exists()


@needs_bash
def test_provider_needs_a_recent_node(provider):
    result, steps = provider["run"](NODE_STUB_MAJOR="18")
    assert result.returncode == 2
    assert "Node.js 22 or newer is needed" in result.stdout and "found v18.0.0" in result.stdout
    assert steps == []
    assert not provider["checkout"].exists()


@needs_bash
def test_provider_folder_without_git_metadata_is_downloaded_again(provider):
    """git must never run in a provider folder without .git: it would act on the parent repository."""
    checkout = provider["checkout"]
    (checkout / "server").mkdir(parents=True)
    (checkout / "server/leftover").write_text("x", encoding="utf-8")
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert _commit_of(checkout, "HEAD") == _commit_of(provider["src"], "2.0.0")
    assert not (checkout / "server/leftover").exists()
    assert not checkout.with_name(checkout.name + ".new").exists()


@needs_bash
def test_provider_folder_without_git_metadata_survives_a_failed_download(provider, tmp_path):
    """The folder (e.g. restored from a backup without .git) is only replaced by a verified download."""
    checkout = provider["checkout"]
    (checkout / "server/build").mkdir(parents=True)
    (checkout / "server/build/main.js").write_text("working build\n", encoding="utf-8")
    offline = f"url.{(tmp_path / 'unreachable.git').as_uri()}.insteadOf"
    result, steps = provider["run"](GIT_CONFIG_KEY_0=offline)
    assert result.returncode == 3
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "working build\n"
    assert not checkout.with_name(checkout.name + ".new").exists()
    assert steps == []


@needs_bash
@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename a folder in use")
def test_provider_folder_in_use_is_kept_whole(provider):
    """A virus scanner or a running provider holds a file: rename fails, nothing is half deleted."""
    checkout = provider["checkout"]
    (checkout / "server/build").mkdir(parents=True)
    (checkout / "server/build/main.js").write_text("working build\n", encoding="utf-8")
    (checkout / "server/build/utils.js").write_text("// utils\n", encoding="utf-8")
    with open(checkout / "server/build/main.js", "rb"):
        result, steps = provider["run"]()
    assert result.returncode == 3
    assert "is in use" in result.stdout and "Could not download" not in result.stdout
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "working build\n"
    assert (checkout / "server/build/utils.js").exists()
    for leftover in (".new", ".old"):
        assert not checkout.with_name(checkout.name + leftover).exists()


LEFTOVERS = (".new", ".old")  # next to the provider folder; build.new/build.old inside server/


def _make_leftovers(checkout: Path) -> None:
    """What a run stopped half way leaves behind."""
    for folder in [checkout.with_name(checkout.name + s) for s in LEFTOVERS] \
            + [checkout / "server" / "build.new", checkout / "server" / "build.old"]:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "leftover").write_text("x", encoding="utf-8")


def _leftovers(checkout: Path) -> list[str]:
    """Temporary folders of the helper that must not stay behind."""
    return [s for s in LEFTOVERS if checkout.with_name(checkout.name + s).exists()] \
        + [b for b in ("build.new", "build.old") if (checkout / "server" / b).exists()]


@needs_bash
def test_provider_leftovers_of_an_interrupted_run_are_removed(provider):
    provider["run"]()
    _make_leftovers(provider["checkout"])
    result, steps = provider["run"]()
    assert result.returncode == 0 and "already built" in result.stdout
    assert _leftovers(provider["checkout"]) == []


@needs_bash
@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename a folder in use")
def test_provider_build_in_use_is_kept_whole(provider):
    """E.g. the running provider works in build: the rebuild stops before anything is deleted."""
    provider["run"]()
    checkout = provider["checkout"]
    shutil.rmtree(checkout / "server/node_modules")  # forces a rebuild
    with open(checkout / "server/build/main.js", "rb"):
        result, steps = provider["run"]()
    assert result.returncode == 3
    assert "build folder" in result.stdout and "is in use" in result.stdout
    assert "did not complete" not in result.stdout
    assert steps == []  # npm ci never started
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "built\n"
    assert (checkout / "server/build/.ultrasinger-commit").exists()
    assert _leftovers(checkout) == []


@needs_bash
def test_provider_with_missing_dependencies_is_rebuilt(provider):
    """Security software may delete node_modules: build and stamp alone are not enough."""
    provider["run"]()
    shutil.rmtree(provider["checkout"] / "server/node_modules")
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already built" not in result.stdout
    assert steps == BUILD_STEPS


@needs_bash
def test_provider_build_without_its_version_file_is_rebuilt(provider):
    """The GUI reads the version from build/utils.js and asks for a rebuild without it."""
    provider["run"]()
    (provider["checkout"] / "server/build/utils.js").unlink()
    result, steps = provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "already built" not in result.stdout
    assert steps == BUILD_STEPS
    assert (provider["checkout"] / "server/build/utils.js").exists()


# --------------------------------------------------------------------------
# install/helpers/setup_potoken_provider.bat, run for real with cmd.exe
# against the same stand-in (Windows only)
# --------------------------------------------------------------------------

needs_cmd = pytest.mark.skipif(sys.platform != "win32" or shutil.which("git") is None,
                               reason="runs the Windows batch helper with cmd.exe and git")
STUB_NODE_CMD = (
    '@echo off\r\n'
    'if "%~1"=="-p" (echo %NODE_STUB_MAJOR%& exit /b 0)\r\n'
    'if "%~1"=="--version" (echo v%NODE_STUB_MAJOR%.0.0& exit /b 0)\r\n'
    'exit /b 0\r\n'
)
STUB_NPM_CMD = (
    '@echo off\r\n'
    '>>"%BUILD_STUB_LOG%" echo npm %*\r\n'
    'if not exist node_modules mkdir node_modules\r\n'
    'type nul > node_modules\\.package-lock.json\r\n'
    'exit /b 0\r\n'
)
STUB_NPX_CMD = (
    '@echo off\r\n'
    '>>"%BUILD_STUB_LOG%" echo npx %*\r\n'
    'set "OUT=build"\r\n'
    ':args\r\n'
    'if "%~1"=="" goto built\r\n'
    'if "%~1"=="--outDir" set "OUT=%~2"\r\n'
    'shift\r\n'
    'goto args\r\n'
    ':built\r\n'
    'if not exist "%OUT%" mkdir "%OUT%"\r\n'
    '>"%OUT%\\main.js" echo built\r\n'
    '>"%OUT%\\utils.js" echo export const VERSION = "x";\r\n'
    'exit /b 0\r\n'
)


@pytest.fixture
def bat_provider(tmp_path):
    """The batch helper, pinned to release 2.0.0 of the stand-in, with node/npm/npx stubs."""
    src, remote = _provider_releases(tmp_path)
    app = tmp_path / "app"
    _git(tmp_path, "init", "-q", str(app))  # the provider lives inside the UltraSinger checkout
    script = app / "install" / "helpers" / "setup_potoken_provider.bat"
    text = (INSTALL / "helpers/setup_potoken_provider.bat").read_text(encoding="utf-8")
    text = re.sub(r'set "PROVIDER_TAG=[^"]*"', 'set "PROVIDER_TAG=2.0.0"', text)
    text = re.sub(r'set "PROVIDER_COMMIT=[^"]*"', f'set "PROVIDER_COMMIT={_commit_of(src, "2.0.0")}"', text)
    script.parent.mkdir(parents=True)
    script.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, stub in (("node.cmd", STUB_NODE_CMD), ("npm.cmd", STUB_NPM_CMD), ("npx.cmd", STUB_NPX_CMD)):
        (bin_dir / name).write_bytes(stub.encode("ascii"))
    log = tmp_path / "build.log"
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", NODE_STUB_MAJOR="24",
               BUILD_STUB_LOG=str(log), ULTRASINGER_POTOKEN_SKIP_WARMUP="1",
               GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.{remote.as_uri()}.insteadOf",
               GIT_CONFIG_VALUE_0=PROVIDER_URL)

    def run(**extra):
        log.unlink(missing_ok=True)
        result = subprocess.run(["cmd.exe", "/d", "/c", str(script), "install\\update.bat"], cwd=app,
                                env=dict(env, **extra), stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=120)
        steps = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, steps

    checkout = app / ".potoken" / "bgutil-ytdlp-pot-provider"
    return {"src": src, "checkout": checkout, "run": run,
            "offline": f"url.{(tmp_path / 'unreachable.git').as_uri()}.insteadOf"}


@needs_cmd
def test_bat_provider_is_built_from_the_pinned_release_and_then_kept(bat_provider):
    result, steps = bat_provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    checkout = bat_provider["checkout"]
    assert _commit_of(checkout, "HEAD") == _commit_of(bat_provider["src"], "2.0.0")
    assert steps == BUILD_STEPS
    assert (checkout / "server/build/main.js").exists()
    assert (checkout / "server/build/.ultrasinger-commit").read_text(encoding="utf-8").strip() \
        == _commit_of(bat_provider["src"], "2.0.0")
    assert _leftovers(checkout) == []
    result, steps = bat_provider["run"]()
    assert result.returncode == 0 and "already built" in result.stdout and steps == []


@needs_cmd
def test_bat_provider_with_missing_dependencies_is_rebuilt(bat_provider):
    bat_provider["run"]()
    shutil.rmtree(bat_provider["checkout"] / "server/node_modules")
    result, steps = bat_provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps == BUILD_STEPS


@needs_cmd
def test_bat_provider_folder_without_git_metadata(bat_provider):
    """Kept when the download fails, replaced (by renaming) when it works."""
    checkout = bat_provider["checkout"]
    (checkout / "server/build").mkdir(parents=True)
    (checkout / "server/build/main.js").write_text("working build\n", encoding="utf-8")
    result, steps = bat_provider["run"](GIT_CONFIG_KEY_0=bat_provider["offline"])
    assert result.returncode == 3 and "Could not download" in result.stdout
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "working build\n"
    assert _leftovers(checkout) == [] and steps == []
    result, steps = bat_provider["run"]()
    assert result.returncode == 0, result.stdout + result.stderr
    assert _commit_of(checkout, "HEAD") == _commit_of(bat_provider["src"], "2.0.0")
    assert _leftovers(checkout) == []


@needs_cmd
def test_bat_provider_folder_in_use_is_kept_whole(bat_provider):
    """A held file makes the rename fail as a whole: nothing is half deleted, and the advice fits."""
    checkout = bat_provider["checkout"]
    (checkout / "server/build").mkdir(parents=True)
    (checkout / "server/build/main.js").write_text("working build\n", encoding="utf-8")
    (checkout / "server/build/utils.js").write_text("// utils\n", encoding="utf-8")
    with open(checkout / "server/build/main.js", "rb"):
        result, steps = bat_provider["run"]()
    assert result.returncode == 3
    assert "is in use" in result.stdout and "Could not download" not in result.stdout
    assert (checkout / "server/build/main.js").read_text(encoding="utf-8") == "working build\n"
    assert (checkout / "server/build/utils.js").exists()
    assert _leftovers(checkout) == []


@needs_cmd
def test_bat_provider_leftovers_of_an_interrupted_run_are_removed(bat_provider):
    bat_provider["run"]()
    _make_leftovers(bat_provider["checkout"])
    result, steps = bat_provider["run"]()
    assert result.returncode == 0 and "already built" in result.stdout
    assert _leftovers(bat_provider["checkout"]) == []


@needs_cmd
def test_bat_provider_build_in_use_is_kept_whole(bat_provider):
    """E.g. the running provider works in build: the rebuild stops before anything is deleted."""
    bat_provider["run"]()
    checkout = bat_provider["checkout"]
    shutil.rmtree(checkout / "server/node_modules")  # forces a rebuild
    with open(checkout / "server/build/main.js", "rb"):
        result, steps = bat_provider["run"]()
    assert result.returncode == 3
    assert "build folder" in result.stdout and "is in use" in result.stdout
    assert "did not complete" not in result.stdout
    assert steps == []  # npm ci never started
    assert (checkout / "server/build/main.js").exists()
    assert (checkout / "server/build/.ultrasinger-commit").exists()
    assert _leftovers(checkout) == []


@needs_cmd
def test_bat_provider_needs_a_recent_node(bat_provider):
    result, steps = bat_provider["run"](NODE_STUB_MAJOR="18")
    assert result.returncode == 2
    assert "Node.js 22 or newer is needed" in result.stdout and "found v18.0.0" in result.stdout
    assert steps == [] and not bat_provider["checkout"].exists()


# --------------------------------------------------------------------------
# update.bat and the Windows install scripts, run for real with cmd.exe
# (Windows only). uv is a small compiled program here: a batch file called
# without "call" would end the script that calls it.
# --------------------------------------------------------------------------

STUB_UV_CS = r"""
using System; using System.IO;
class Uv {
    static bool On(string name) { return !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(name)); }
    static int Main(string[] args) {
        string call = string.Join(" ", args);
        File.AppendAllText(Environment.GetEnvironmentVariable("UV_STUB_LOG"), call + "\n");
        if (call == "lock --upgrade-package yt-dlp" && On("UV_STUB_FAIL_UPGRADE")) return 1;
        if (call == "lock" && On("UV_STUB_FAIL_LOCK")) return 1;
        if (call.StartsWith("sync")) {
            Directory.CreateDirectory(".venv");
            if (On("UV_STUB_FAIL_SYNC")) { File.WriteAllText(@".venv\partial", ""); return 1; }
            File.WriteAllText(@".venv\marker-new", "");
        }
        return 0;
    }
}
"""


@pytest.fixture(scope="session")
def stub_uv_exe(tmp_path_factory):
    """A folder with a uv.exe that behaves like STUB_UV, built with the C# compiler that comes with Windows."""
    csc = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"
    if not csc.is_file():
        pytest.skip("needs the C# compiler that comes with Windows (csc.exe) to build a stand-in for uv")
    bin_dir = tmp_path_factory.mktemp("uv_stub")
    (bin_dir / "uv.cs").write_text(STUB_UV_CS, encoding="utf-8")
    subprocess.run([str(csc), "/nologo", f"/out:{bin_dir / 'uv.exe'}", str(bin_dir / "uv.cs")], check=True,
                   capture_output=True)
    return bin_dir


def _bat_runner(tmp_path: Path, bin_dir: Path, cwd: Path):
    """Runs batch scripts with the stubs first on PATH and a home without the real uv in it."""
    log = tmp_path / "uv.log"
    for name in ("home", "tmp"):
        (tmp_path / name).mkdir(exist_ok=True)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", USERPROFILE=str(tmp_path / "home"),
               TEMP=str(tmp_path / "tmp"), TMP=str(tmp_path / "tmp"), UV_STUB_LOG=str(log), UV_LINK_MODE="copy")
    for key in (*UV_STUB_SWITCHES, "ULTRASINGER_PYTORCH_INDEX"):
        env.pop(key, None)

    def run(script: Path, **extra):
        log.unlink(missing_ok=True)
        result = subprocess.run(["cmd.exe", "/d", "/c", str(script)], cwd=cwd, env=dict(env, **extra),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=120)
        calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        return result, calls

    return run


@pytest.fixture
def bat_update(tmp_path, stub_uv_exe):
    """update.bat in an "installation" whose upstream has moved on; uv is a stub."""
    app = _installation(tmp_path, "update.bat")
    run = _bat_runner(tmp_path, stub_uv_exe, app)
    return app, lambda **extra: run(app / "install" / "update.bat", **extra)


@needs_cmd
def test_bat_update_cuda_install_keeps_its_cuda_variant(bat_update):
    app, run = bat_update
    _make_cuda(app, "cu126")
    _change_upstream_pyproject(app, 'new = "upstream"\n')
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    pyproject = (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "whl/cu126" in pyproject and 'new = "upstream"' in pyproject
    assert (app / "uv.lock").read_text(encoding="utf-8") == "lock v2\n"  # the pull went through
    assert _protected(app)
    assert "local changes besides the CUDA index" not in result.stdout
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]


def _old_gpu_path(tmp_path: Path, compute_cap: str) -> str:
    """A PATH on which nvidia-smi reports the given compute capability ("6.1 8.6": one line per GPU)."""
    smi = tmp_path / "smi"
    smi.mkdir()
    lines = "".join(f"echo {cc}\r\n" for cc in compute_cap.split())
    (smi / "nvidia-smi.bat").write_bytes(f"@echo off\r\n{lines}".encode())
    return f"{smi}{os.pathsep}{os.environ['PATH']}"


def _add_cuda_variant_bat(app: Path) -> None:
    helper = app / "install" / "helpers" / "cuda_variant.bat"
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_bytes((INSTALL / "helpers/cuda_variant.bat").read_bytes().replace(b"\r\n", b"\n")
                       .replace(b"\n", b"\r\n"))


@needs_cmd
@pytest.mark.parametrize("cc, variant", [("6.1", "cu126"), ("7.5", "cu128"), ("8.6", "cu128")])
def test_bat_update_moves_a_gpu_the_default_cuda_build_no_longer_supports(bat_update, tmp_path, stub_uv_exe, cc,
                                                                         variant):
    app, run = bat_update
    _make_cuda(app)
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("needs the cu126 build" in result.stdout) == (variant == "cu126")
    assert _protected(app)


@needs_cmd
@pytest.mark.parametrize("cc, variant", [("6.1 8.6", "cu128"), ("8.6 6.1", "cu128"), ("6.1 7.0", "cu126")])
def test_bat_update_decides_by_the_newest_of_several_gpus(bat_update, tmp_path, stub_uv_exe, cc, variant):
    app, run = bat_update
    _make_cuda(app)
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_cmd
@pytest.mark.parametrize("cc, variant", [("12.0", "cu128"), ("9.0", "cu126"), ("6.1", "cu126")])
def test_bat_update_moves_a_cu126_install_on_a_gpu_that_build_does_not_support(bat_update, tmp_path, stub_uv_exe,
                                                                               cc, variant):
    app, run = bat_update
    _make_cuda(app, "cu126")
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("needs the cu128 build" in result.stdout) == (variant == "cu128")
    assert _protected(app)


@needs_cmd
@pytest.mark.parametrize("cc, variant, note", [("12.0 7.5", "cu128", False), ("12.0 6.1", "cu126", True),
                                               ("6.1 12.0", "cu126", True), ("12.0 N/A", "cu126", False)])
def test_bat_update_moves_a_cu126_install_only_when_every_gpu_keeps_its_kernels(bat_update, tmp_path, stub_uv_exe,
                                                                               cc, variant, note):
    app, run = bat_update
    _make_cuda(app, "cu126")
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("kept for the older GPU" in result.stdout) == note
    assert ("set ULTRASINGER_PYTORCH_INDEX=cu128" in result.stdout) == note


@needs_cmd
@pytest.mark.parametrize("smi", [b"echo 6.1\r\necho N/A\r\n", b"echo 6.1\r\nexit /b 1\r\n"])
def test_bat_update_keeps_cu128_unless_every_gpu_reports_its_compute_capability(bat_update, tmp_path, stub_uv_exe,
                                                                                smi):
    """A GPU that does not report, or a failed query, may hide the newer GPU the conversion uses."""
    app, run = bat_update
    _make_cuda(app)
    _add_cuda_variant_bat(app)
    bin_dir = tmp_path / "smi"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi.bat").write_bytes(b"@echo off\r\n" + smi)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "did not report the compute capability" in result.stdout


@needs_cmd
def test_bat_cuda_variant_stops_waiting_for_an_nvidia_smi_that_does_not_answer(tmp_path):
    """A driver whose nvidia-smi does not answer must not hold up the update: after 30 s it counts as unknown."""
    smi = tmp_path / "smi"
    smi.mkdir()
    (smi / "nvidia-smi.bat").write_bytes(b"@echo off\r\nping -n 120 127.0.0.1 >nul\r\necho 6.1\r\n")
    helper = tmp_path / "cuda_variant.bat"
    helper.write_bytes((INSTALL / "helpers/cuda_variant.bat").read_bytes().replace(b"\r\n", b"\n")
                       .replace(b"\n", b"\r\n"))
    probe = tmp_path / "probe.bat"
    probe.write_bytes(f'@echo off\r\ncall "{helper}"\r\necho VARIANT=%CUDA_VARIANT% CAP=%CUDA_CAPABILITY%\r\n'.encode())
    env = dict(os.environ, PATH=f"{smi}{os.pathsep}{os.environ['PATH']}")
    env.pop("ULTRASINGER_PYTORCH_INDEX", None)
    started = time.monotonic()
    result = subprocess.run(["cmd", "/c", str(probe)], env=env, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=100)
    assert time.monotonic() - started < 90
    assert "VARIANT=cu128 CAP=0" in result.stdout, result.stdout + result.stderr


@needs_cmd
def test_bat_update_checks_the_gpu_with_the_cuda_index_already_back(bat_update, tmp_path, stub_uv_exe):
    """A run stopped while nvidia-smi is slow must leave an installation the next update sees as CUDA."""
    app, run = bat_update
    _make_cuda(app, "cu126")
    _add_cuda_variant_bat(app)
    seen = tmp_path / "seen_pyproject.toml"
    smi = tmp_path / "smi"
    smi.mkdir()
    (smi / "nvidia-smi.bat").write_bytes(f'@echo off\r\ntype pyproject.toml > "{seen}"\r\necho 12.0\r\n'.encode())
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{smi}{os.pathsep}{os.environ['PATH']}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in seen.read_text(encoding="utf-8")
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "whl/cu126" not in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_cmd
@pytest.mark.parametrize("record, variant", [(b"cu126\r\n", "cu126"), (b"cu12 & echo x\r\n", "cpu"), (None, "cpu"),
                                             (b"junk\r\ncu126\r\n", "cpu"), (b"cu126 x\r\n", "cpu"),
                                             (b"cu\r\n", "cpu"), (b"cu12!x\r\n", "cpu"),
                                             (b"cu128;x\r\n", "cpu"), (b"cu;x\r\n", "cpu"), (b"cu126", "cu126")])
def test_bat_update_puts_back_the_cuda_build_an_unfinished_update_lost(bat_update, record, variant):
    """A stopped update left pyproject.toml with the CPU index; the recorded build returns (odd records do not)."""
    app, run = bat_update
    if record:
        (app / GPU_BUILD_FILE).write_bytes(record)
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"whl/{variant}" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app) == (variant != "cpu")
    if variant != "cpu":
        assert "an earlier update did not finish" in result.stdout
        assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == variant


@needs_cmd
def test_bat_update_that_fails_while_putting_the_cuda_build_back_can_be_run_again(bat_update):
    """The part before the pull saw a CPU installation and saved nothing: a failure goes back to the pulled files."""
    app, run = bat_update
    (app / GPU_BUILD_FILE).write_bytes(b"cu126\r\n")
    result, calls = run(UV_STUB_FAIL_SYNC="1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "restoring the previous CUDA configuration" in result.stdout
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert not _protected(app)  # protected CPU files would make the next pull refuse upstream changes
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu126"
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)


@needs_cmd
def test_bat_update_goes_on_when_it_cannot_record_the_cuda_build(bat_update):
    """The record is written after the pull: stopping then would leave new code beside the old packages."""
    app, run = bat_update
    _make_cuda(app, "cu126")
    (app / GPU_BUILD_FILE).mkdir()
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("could not record the CUDA build") == 1
    assert "Update completed." in result.stdout
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert _protected(app)
    assert list((app / GPU_BUILD_FILE).iterdir()) == []


@needs_cmd
def test_bat_update_records_the_cuda_build_with_a_folder_next_to_the_record(bat_update):
    """The record is written through a temporary file of its own: no fixed staging name can block it."""
    app, run = bat_update
    _make_cuda(app, "cu126")
    (app / GPU_BUILD_FILE).write_bytes(b"cu128\r\n")  # an older record: the update writes the build again
    (app / (GPU_BUILD_FILE + ".tmp")).mkdir()
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu126"
    assert sorted(p.name for p in app.glob(GPU_BUILD_FILE + "*")) == [GPU_BUILD_FILE, GPU_BUILD_FILE + ".tmp"]


@needs_cmd
def test_bat_cuda_install_warns_when_a_folder_is_in_place_of_the_cuda_build_record(bat_install, tmp_path,
                                                                                    stub_uv_exe):
    app, run = bat_install
    (app / GPU_BUILD_FILE).mkdir()
    result, calls = run("CUDA/windows_cuda_gpu.bat", PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, '8.6')}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "could not record the CUDA build" in result.stdout
    assert list((app / GPU_BUILD_FILE).iterdir()) == []
    assert not list(app.glob(GPU_BUILD_FILE + ".*"))


@needs_cmd
def test_bat_update_keeps_a_cuda_variant_chosen_by_hand(bat_update, tmp_path, stub_uv_exe):
    app, run = bat_update
    _make_cuda(app, "cu126")
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, '8.6')}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_cmd
def test_bat_update_uses_the_cuda_variant_chosen_for_it(bat_update, tmp_path, stub_uv_exe):
    app, run = bat_update
    _make_cuda(app, "cu126")
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, '12.0')}",
                        ULTRASINGER_PYTORCH_INDEX="cu126")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "Using the cu126 build" in result.stdout
    assert _protected(app)


@needs_cmd
@pytest.mark.parametrize("cc, note", [("N/A", True), ("8.6", False)])
def test_bat_update_tells_when_the_gpu_reports_no_compute_capability(bat_update, tmp_path, stub_uv_exe, cc, note):
    app, run = bat_update
    _make_cuda(app)
    _add_cuda_variant_bat(app)
    result, calls = run(PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert ("did not report the compute capability" in result.stdout) == note
    assert ("set ULTRASINGER_PYTORCH_INDEX=cu126" in result.stdout) == note


@needs_cmd
def test_bat_update_cuda_install_keeps_a_copy_of_other_local_pyproject_changes(bat_update):
    app, run = bat_update
    _make_cuda(app, extra='extra = "mine"\n')
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "extra" not in (app / "pyproject.toml").read_text(encoding="utf-8")
    kept = re.search(r"kept as\s+(\S+pyproject\.toml)", result.stdout)
    assert kept, result.stdout
    assert 'extra = "mine"' in Path(kept.group(1)).read_text(encoding="utf-8")


@needs_cmd
@pytest.mark.parametrize("more_upstream", [False, True], ids=["up-to-date", "new-commits"])
def test_bat_update_after_a_failed_update_reports_no_local_changes(bat_update, more_upstream):
    """A failed update puts the pyproject.toml of before its pull back; the next run must not call that an edit."""
    app, run = bat_update
    _make_cuda(app, "cu126")
    _change_upstream_pyproject(app, 'new = "upstream"\n')
    result, calls = run(UV_STUB_FAIL_SYNC="1")
    assert result.returncode == 1
    assert "restoring the previous CUDA configuration" in result.stdout
    assert "The update is incomplete" in result.stdout and "install\\update.bat again" in result.stdout
    if more_upstream:
        _change_upstream_pyproject(app, 'new = "upstream"\nnewer = "upstream"\n')
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "local changes besides the CUDA index" not in result.stdout
    pyproject = (app / "pyproject.toml").read_text(encoding="utf-8")
    assert "whl/cu126" in pyproject and 'new = "upstream"' in pyproject
    assert ('newer = "upstream"' in pyproject) == more_upstream
    assert _protected(app)


@needs_cmd
def test_bat_update_reports_no_incomplete_update_when_the_pull_fails(bat_update, tmp_path):
    app, run = bat_update
    _make_cuda(app)
    _git(app, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    result, calls = run(PULLED="1", KEEP_BACKUP="1")  # not even when the environment has these variables
    assert result.returncode == 1
    assert "restoring the previous CUDA configuration" in result.stdout
    assert "The update is incomplete" not in result.stdout
    assert calls == []
    assert _protected(app) and "whl/cu128" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert not list((tmp_path / "tmp").glob("ultrasinger_update_*"))  # no copy kept


@needs_cmd
def test_bat_update_carries_on_right_after_the_pull_in_the_pulled_file(bat_update):
    """The running update.bat continues at its byte offset in the file its pull replaced (see the hash test)."""
    app, run = bat_update
    marker = "MARKER - THE PULLED UPDATE.BAT GOES ON HERE"
    seed = app.parent / "seed"
    data = (seed / "install" / "update.bat").read_bytes()
    end = data.index(UPDATE_BAT_PULL_LINE) + len(UPDATE_BAT_PULL_LINE)
    (seed / "install" / "update.bat").write_bytes(data[:end] + f"echo {marker}\r\n".encode() + data[end:])
    _git(seed, "commit", "-qam", "update.bat")
    _git(seed, "push", "-q", "origin", "main")
    _make_cuda(app, "cu126")
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(marker) == 1, result.stdout
    assert result.stdout.count("Pulling latest changes") == 1 and result.stdout.count("Update completed.") == 1
    assert "whl/cu126" in (app / "pyproject.toml").read_text(encoding="utf-8")
    assert calls == ["lock --upgrade-package yt-dlp", "sync --extra gui --extra scoring --extra potoken"]
    # cmd.exe prints its errors to stderr; apart from them, only git's fetch and checkout notes end up there
    unexpected = [line for line in result.stderr.splitlines()
                  if line.strip() and not line.startswith(("From ", "Updated ")) and " -> " not in line]
    assert unexpected == [], result.stderr


@pytest.fixture
def bat_install(tmp_path, stub_uv_exe):
    """A CPU installation with a working .venv for the Windows install scripts; uv and the provider are stubs."""
    app = tmp_path / "app"
    for rel in (*WINDOWS_INSTALL_SCRIPTS, "helpers/cuda_variant.bat"):
        script = app / "install" / rel
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_bytes((INSTALL / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    helper = app / "install" / "helpers" / "setup_potoken_provider.bat"
    helper.write_bytes(b"@echo off\r\necho stub provider\r\nexit /b 2\r\n")
    (app / "pyproject.toml").write_text('url = "https://download.pytorch.org/whl/cpu"\n', encoding="utf-8")
    (app / "uv.lock").write_text("lock cpu\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", str(app))
    _git(app, "add", "-A")
    _git(app, "commit", "-qm", "init")
    (app / ".venv").mkdir()
    (app / ".venv" / "marker-old").write_text("old", encoding="utf-8")
    run = _bat_runner(tmp_path, stub_uv_exe, tmp_path)
    return app, lambda script, **extra: run(app / "install" / script, **extra)


@needs_cmd
@pytest.mark.parametrize("script", WINDOWS_INSTALL_SCRIPTS)
def test_bat_install_removes_its_incomplete_environment_when_there_was_none(bat_install, script):
    """A first installation that fails leaves no half-built .venv behind for the launcher to start."""
    app, run = bat_install
    shutil.rmtree(app / ".venv")
    result, calls = run(script, UV_STUB_FAIL_SYNC="1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "restoring the previous installation" in result.stdout
    assert not (app / ".venv").exists() and not (app / ".venv.old").exists()
    assert "whl/cpu" in (app / "pyproject.toml").read_text(encoding="utf-8")


@needs_cmd
@pytest.mark.parametrize("cc, forced, variant", [("8.6", None, "cu128"), ("6.1", None, "cu126"),
                                                 ("8.6", "cu126", "cu126")])
def test_bat_cuda_install_picks_the_cuda_build_for_the_gpu(bat_install, tmp_path, stub_uv_exe, cc, forced, variant):
    app, run = bat_install
    extra = {"ULTRASINGER_PYTORCH_INDEX": forced} if forced else {}
    result, calls = run("CUDA/windows_cuda_gpu.bat", PATH=f"{stub_uv_exe}{os.pathsep}{_old_gpu_path(tmp_path, cc)}",
                        **extra)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (app / "pyproject.toml").read_text(encoding="utf-8") == f'url = "https://download.pytorch.org/whl/{variant}"\n'
    assert _protected(app)
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == variant


@needs_cmd
def test_bat_cpu_install_that_fails_keeps_the_cuda_build_record(bat_install):
    app, run = bat_install
    (app / GPU_BUILD_FILE).write_text("cu128\n", encoding="utf-8")
    result, calls = run("CPU/windows_cpu.bat", UV_STUB_FAIL_SYNC="1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert (app / GPU_BUILD_FILE).read_text(encoding="utf-8").strip() == "cu128"


@needs_cmd
def test_bat_cpu_install_keeps_the_previous_one_when_the_cuda_build_record_stays(bat_install):
    """A record that cannot be removed would turn the CPU install back to CUDA: the install fails and restores."""
    app, run = bat_install
    record = app / GPU_BUILD_FILE
    record.write_text("cu128\n", encoding="utf-8")
    os.chmod(record, stat.S_IREAD)
    try:
        result, calls = run("CPU/windows_cpu.bat")
    finally:
        os.chmod(record, stat.S_IREAD | stat.S_IWRITE)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "could not remove .ultrasinger-gpu-build" in result.stdout
    assert _venv(app) == ["marker-old"]
    assert record.read_text(encoding="utf-8").strip() == "cu128"
    assert not (app / (GPU_BUILD_FILE + ".tmp")).exists()


@needs_cmd
def test_bat_cpu_install_leaves_a_folder_in_place_of_the_cuda_build_record_as_it_is(bat_install):
    """del would empty a folder of that name: the install refuses it before deleting and restores."""
    app, run = bat_install
    (app / GPU_BUILD_FILE).mkdir()
    (app / GPU_BUILD_FILE / "keep").write_text("data", encoding="utf-8")
    result, calls = run("CPU/windows_cpu.bat")
    assert result.returncode == 1, result.stdout + result.stderr
    assert ".ultrasinger-gpu-build is a folder" in result.stdout
    assert (app / GPU_BUILD_FILE / "keep").read_text(encoding="utf-8") == "data"
    assert _venv(app) == ["marker-old"]


@needs_cmd
def test_bat_cpu_install_forgets_the_cuda_build(bat_install):
    app, run = bat_install
    (app / GPU_BUILD_FILE).write_text("cu128\n", encoding="utf-8")
    result, calls = run("CPU/windows_cpu.bat")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (app / GPU_BUILD_FILE).exists()


@needs_cmd
def test_bat_install_keeps_the_previous_environment_when_syncing_fails(bat_install):
    """The environment put back is not taken for an incomplete one of this run."""
    app, run = bat_install
    result, calls = run("CPU/windows_cpu.bat", UV_STUB_FAIL_SYNC="1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert _venv(app) == ["marker-old"]
    assert not (app / ".venv.old").exists()


@needs_cmd
def test_bat_install_names_a_leftover_backup_that_is_in_use(bat_install):
    """A stale .venv.old that cannot be removed is reported as such, not as .venv being in use."""
    app, run = bat_install
    (app / ".venv" / COMPLETE_MARKER).write_text("", encoding="utf-8")
    (app / ".venv.old").mkdir()
    with open(app / ".venv.old" / "held", "wb"):
        result, calls = run("CPU/windows_cpu.bat")
    assert result.returncode == 1
    assert ".venv.old, the backup of an environment left behind" in result.stdout
    assert "(.venv) is in use" not in result.stdout
    assert _venv(app) == ["marker-old"] and (app / ".venv" / COMPLETE_MARKER).exists()
    assert not any(call.startswith("sync") for call in calls)
