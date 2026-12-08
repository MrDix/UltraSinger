"""Tests for finding the uv executable and the Python of the project's environment that runs conversions."""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

from src.gui import uv_locator

UV_NAME = "uv.exe" if os.name == "nt" else "uv"


@pytest.fixture(autouse=True)
def no_other_environment(monkeypatch):
    """No environment named for uv from outside, so the project's .venv counts."""
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home folder without uv (Path.home() reads USERPROFILE on Windows, HOME elsewhere)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


def _install_uv(home):
    uv = home / ".local" / "bin" / UV_NAME
    uv.parent.mkdir(parents=True)
    uv.write_text("", encoding="utf-8")
    uv.chmod(0o755)
    return uv


class TestFindUv:
    def test_prefers_the_installed_uv_over_an_older_one_on_path(self, home):
        installed = _install_uv(home)
        with patch("shutil.which", return_value="/python/Scripts/uv"):
            assert uv_locator.find_uv() == str(installed)

    def test_uses_path_without_an_installed_uv(self, home):
        with patch("shutil.which", return_value="/usr/bin/uv"):
            assert uv_locator.find_uv() == "/usr/bin/uv"

    def test_none_without_any_uv(self, home):
        with patch("shutil.which", return_value=None):
            assert uv_locator.find_uv() is None

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no execute permission")
    def test_ignores_an_installed_uv_that_cannot_be_run(self, home):
        _install_uv(home).chmod(0o644)
        with patch("shutil.which", return_value="/usr/bin/uv"):
            assert uv_locator.find_uv() == "/usr/bin/uv"

    def test_ignores_a_folder_named_like_uv(self, home):
        (home / ".local" / "bin" / UV_NAME).mkdir(parents=True)
        with patch("shutil.which", return_value="/usr/bin/uv"):
            assert uv_locator.find_uv() == "/usr/bin/uv"


class TestConversionCommand:
    @pytest.fixture
    def runner(self):
        pytest.importorskip("PySide6.QtCore", exc_type=ImportError)
        from src.gui import ultrasinger_runner
        return ultrasinger_runner

    def test_runs_the_conversion_with_the_found_uv(self, runner, tmp_path):
        with (patch.object(runner, "venv_python", return_value=None),
              patch.object(runner, "find_uv", return_value="/home/me/.local/bin/uv")):
            cmd = runner._build_command(tmp_path)
        assert cmd == ["/home/me/.local/bin/uv", "run", "python", str(tmp_path / "src" / "UltraSinger.py")]

    def test_runs_the_conversion_with_this_python_without_uv(self, runner, tmp_path):
        with (patch.object(runner, "venv_python", return_value=None),
              patch.object(runner, "find_uv", return_value=None)):
            cmd = runner._build_command(tmp_path)
        assert cmd == [sys.executable, str(tmp_path / "src" / "UltraSinger.py")]

    def test_runs_the_conversion_with_the_environments_python(self, runner, tmp_path):
        python = _make_venv(tmp_path)
        with patch.object(runner, "find_uv", return_value="/home/me/.local/bin/uv") as find_uv:
            cmd = runner._build_command(tmp_path)
        assert cmd == [str(python), str(tmp_path / "src" / "UltraSinger.py")]
        find_uv.assert_not_called()

    def test_the_conversion_runs_in_the_activated_environment(self, runner, tmp_path, monkeypatch):
        python = _make_venv(tmp_path)
        monkeypatch.setenv("PATH", "elsewhere")
        env = runner.child_env(tmp_path)
        assert env["PATH"] == os.pathsep.join([str(python.parent), "elsewhere"])
        assert env["VIRTUAL_ENV"] == str(tmp_path / ".venv")
        assert env["PYTHONUNBUFFERED"] == "1"

    def test_without_an_environment_the_conversion_keeps_the_guis_path(self, runner, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", "elsewhere")
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        env = runner.child_env(tmp_path)
        assert env["PATH"] == "elsewhere"
        assert "VIRTUAL_ENV" not in env


def _make_venv(root):
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    return python


class TestVenvPython:
    def test_finds_the_python_of_the_environment(self, tmp_path):
        from src.gui.venv_python import venv_python
        python = _make_venv(tmp_path)
        assert venv_python(tmp_path) == python

    def test_none_without_an_environment(self, tmp_path):
        from src.gui.venv_python import venv_python
        assert venv_python(tmp_path) is None

    def test_activates_the_environment_on_an_empty_path(self, tmp_path):
        from src.gui.venv_python import with_venv
        python = _make_venv(tmp_path)
        env = with_venv({}, python)
        assert env == {"PATH": str(python.parent), "VIRTUAL_ENV": str(tmp_path / ".venv")}

    def test_none_when_uv_uses_another_environment(self, tmp_path, monkeypatch):
        from src.gui.venv_python import venv_python
        _make_venv(tmp_path)
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "elsewhere"))
        assert venv_python(tmp_path) is None
