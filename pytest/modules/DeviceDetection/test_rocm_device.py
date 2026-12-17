"""Tests for the GPU choice with the ROCm (AMD) build of PyTorch."""

import json
import subprocess
from unittest.mock import patch

import pytest

from modules.DeviceDetection import rocm_device
from modules.DeviceDetection.rocm_device import is_rocm_build, list_rocm_devices, select_rocm_device

GB = 1024 ** 3
CARD = {"index": 0, "name": "AMD Radeon RX 9070 XT", "memory": 16 * GB}
INTEGRATED = {"index": 1, "name": "AMD Radeon Graphics", "memory": 2 * GB}


def _select(devices, environ=None, rocm=True):
    environ = {} if environ is None else environ
    with patch.object(rocm_device, "is_rocm_build", return_value=rocm), \
            patch.object(rocm_device, "list_rocm_devices", return_value=devices) as listed, \
            patch("builtins.print") as printed:
        chosen = select_rocm_device(environ)
    return chosen, environ, listed, " ".join(str(call.args[0]) for call in printed.call_args_list)


class TestRocmBuild:
    @pytest.mark.parametrize("version, rocm", [
        ("2.11.0+rocm7.2", True), ("2.11.0+cu128", False), ("2.11.0+cpu", False), ("2.11.0", False)])
    def test_told_by_the_version_of_the_package(self, version, rocm):
        with patch.object(rocm_device.metadata, "version", return_value=version):
            assert is_rocm_build() is rocm

    def test_no_pytorch_installed(self):
        with patch.object(rocm_device.metadata, "version", side_effect=rocm_device.metadata.PackageNotFoundError):
            assert is_rocm_build() is False


class TestSelectRocmDevice:
    def test_the_card_next_to_the_integrated_gpu(self):
        chosen, environ, _, said = _select([CARD, INTEGRATED])
        assert chosen == CARD
        assert environ == {"HIP_VISIBLE_DEVICES": "0"}
        assert "AMD Radeon RX 9070 XT" in said and "HIP_VISIBLE_DEVICES=0" in said

    def test_the_card_listed_after_the_integrated_gpu(self):
        devices = [dict(INTEGRATED, index=0), dict(CARD, index=1)]
        chosen, environ, _, _ = _select(devices)
        assert chosen["name"] == CARD["name"]
        assert environ == {"HIP_VISIBLE_DEVICES": "1"}

    def test_the_first_of_two_equal_cards(self):
        chosen, environ, _, _ = _select([CARD, dict(CARD, index=1)])
        assert environ == {"HIP_VISIBLE_DEVICES": "0"}

    @pytest.mark.parametrize("devices", [[CARD], []])
    def test_nothing_to_choose_from(self, devices):
        chosen, environ, _, said = _select(devices)
        assert chosen is None and environ == {} and said == ""

    @pytest.mark.parametrize("name", rocm_device.VISIBILITY_VARIABLES)
    def test_the_users_choice_is_kept(self, name):
        chosen, environ, listed, _ = _select([CARD, INTEGRATED], {name: "1"})
        assert chosen is None and environ == {name: "1"}
        listed.assert_not_called()  # no child process either

    def test_other_builds_of_pytorch_start_no_child_process(self):
        chosen, environ, listed, _ = _select([CARD, INTEGRATED], rocm=False)
        assert chosen is None and environ == {}
        listed.assert_not_called()

    def test_devices_that_cannot_be_listed(self):
        chosen, environ, _, said = _select(None)
        assert chosen is None and environ == {}
        assert "HIP_VISIBLE_DEVICES" in said  # tells what to set by hand


class TestListRocmDevices:
    @staticmethod
    def _run(stdout="", returncode=0, error=None):
        result = subprocess.CompletedProcess([], returncode, stdout=stdout, stderr="")
        with patch.object(rocm_device.subprocess, "run", return_value=result, side_effect=error) as run:
            return list_rocm_devices(), run

    def test_reads_the_list_among_other_output(self):
        devices, run = self._run("a warning of a library\nDEVICES " + json.dumps([CARD, INTEGRATED]) + "\n")
        assert devices == [CARD, INTEGRATED]
        command = run.call_args.args[0]
        assert command[1] == "-c" and "get_device_properties" in command[2]
        assert run.call_args.kwargs["timeout"] > 0

    def test_the_probe_is_valid_python(self):
        compile(rocm_device._PROBE, "probe", "exec")

    @pytest.mark.parametrize("stdout, returncode", [("", 0), ("DEVICES not json", 0), ("DEVICES {}", 0),
                                                    ("DEVICES []", 1)])
    def test_unreadable_answers(self, stdout, returncode):
        assert self._run(stdout, returncode)[0] is None

    @pytest.mark.parametrize("error", [subprocess.TimeoutExpired("python", 1), OSError("no python")])
    def test_a_child_process_that_fails_or_hangs(self, error):
        assert self._run(error=error)[0] is None
