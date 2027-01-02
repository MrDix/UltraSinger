"""Tests for the GPU choice with the ROCm (AMD) build of PyTorch."""

import json
import subprocess
from unittest.mock import patch

import pytest

from modules.DeviceDetection import rocm_device
from modules.DeviceDetection.rocm_device import is_rocm_build, list_rocm_devices, select_rocm_device

GB = 1024 ** 3
CARD = {"index": 0, "name": "Example Graphics Card", "memory": 16 * GB, "supported": True}
INTEGRATED = {"index": 1, "name": "Example Processor Graphics", "memory": 2 * GB, "supported": False}


def _select(devices, environ=None, rocm=True, argv=None, kfd_gpus=None):
    environ = {} if environ is None else environ
    with patch.object(rocm_device, "is_rocm_build", return_value=rocm), \
            patch.object(rocm_device, "kfd_gpu_count", return_value=kfd_gpus), \
            patch.object(rocm_device, "list_rocm_devices", return_value=devices) as listed, \
            patch("builtins.print") as printed:
        chosen = select_rocm_device(environ, argv)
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
        assert "Example Graphics Card" in said and "HIP_VISIBLE_DEVICES=0" in said

    def test_the_card_listed_after_the_integrated_gpu(self):
        devices = [dict(INTEGRATED, index=0), dict(CARD, index=1)]
        chosen, environ, _, _ = _select(devices)
        assert chosen["name"] == CARD["name"]
        assert environ == {"HIP_VISIBLE_DEVICES": "1"}

    def test_a_gpu_the_build_supports_before_one_with_more_memory(self):
        """Shared memory can make the graphics unit of a processor look large."""
        devices = [dict(INTEGRATED, memory=32 * GB, index=0), dict(CARD, index=1)]
        chosen, environ, _, _ = _select(devices)
        assert chosen["name"] == CARD["name"] and environ == {"HIP_VISIBLE_DEVICES": "1"}

    def test_the_most_memory_when_the_build_supports_none(self):
        devices = [dict(INTEGRATED, index=0), dict(CARD, index=1, supported=False)]
        assert _select(devices)[1] == {"HIP_VISIBLE_DEVICES": "1"}

    def test_devices_listed_without_the_supported_mark(self):
        devices = [{"index": 0, "name": "a", "memory": 2 * GB}, {"index": 1, "name": "b", "memory": 16 * GB}]
        assert _select(devices)[1] == {"HIP_VISIBLE_DEVICES": "1"}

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

    @pytest.mark.parametrize("argv", [[], ["-h"], ["--help"], ["-i", "song.mp3", "--force_cpu"]])
    def test_no_child_process_when_no_conversion_runs_on_the_gpu(self, argv):
        chosen, environ, listed, _ = _select([CARD, INTEGRATED], argv=argv)
        assert chosen is None and environ == {}
        listed.assert_not_called()

    def test_a_conversion_chooses(self):
        chosen, environ, _, _ = _select([CARD, INTEGRATED], argv=["-i", "song.mp3"])
        assert chosen == CARD and environ == {"HIP_VISIBLE_DEVICES": "0"}

    @pytest.mark.parametrize("kfd_gpus", [0, 1])
    def test_no_child_process_when_the_driver_offers_fewer_than_two_gpus(self, kfd_gpus):
        chosen, environ, listed, _ = _select([CARD, INTEGRATED], kfd_gpus=kfd_gpus)
        assert chosen is None and environ == {}
        listed.assert_not_called()

    def test_the_driver_offers_two_gpus(self):
        chosen, _, listed, _ = _select([CARD, INTEGRATED], kfd_gpus=2)
        assert chosen == CARD
        listed.assert_called_once()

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
        assert command[1] == "-c" and "get_device_properties" in command[2] and "gcnArchName" in command[2]
        assert run.call_args.kwargs["timeout"] > 0

    def test_the_probe_marks_the_devices_the_build_supports(self):
        """Run with a stand-in for torch: the architecture of a device is looked up among those of the build."""
        import types

        def properties(index):
            return [types.SimpleNamespace(name="card", total_memory=16 * GB, gcnArchName="gfx1201:sramecc-:xnack-"),
                    types.SimpleNamespace(name="integrated", total_memory=2 * GB, gcnArchName="gfx1036"),
                    types.SimpleNamespace(name="untold", total_memory=GB)][index]

        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            device_count=lambda: 3, get_device_properties=properties,
            get_arch_list=lambda: ["gfx900", "gfx1100", "gfx1201"]))
        printed = []
        with patch.dict("sys.modules", {"torch": torch}):
            exec(compile(rocm_device._PROBE, "probe", "exec"), {"print": printed.append})
        devices = json.loads(printed[0][len("DEVICES "):])
        assert [(d["index"], d["name"], d["supported"]) for d in devices] == [
            (0, "card", True), (1, "integrated", False), (2, "untold", True)]
        assert devices[0]["memory"] == 16 * GB

    @pytest.mark.parametrize("stdout, returncode", [("", 0), ("DEVICES not json", 0), ("DEVICES {}", 0),
                                                    ("DEVICES []", 1)])
    def test_unreadable_answers(self, stdout, returncode):
        assert self._run(stdout, returncode)[0] is None

    @pytest.mark.parametrize("error", [subprocess.TimeoutExpired("python", 1), OSError("no python")])
    def test_a_child_process_that_fails_or_hangs(self, error):
        assert self._run(error=error)[0] is None


class TestKfdGpuCount:
    @staticmethod
    def _node(nodes, name, properties):
        node = nodes / name
        node.mkdir(parents=True)
        (node / "properties").write_text(properties, encoding="ascii")

    def test_counts_the_nodes_with_a_gfx_target(self, tmp_path):
        self._node(tmp_path, "0", "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n")
        self._node(tmp_path, "1", "cpu_cores_count 0\nsimd_count 128\ngfx_target_version 120001\n")
        self._node(tmp_path, "2", "cpu_cores_count 0\nsimd_count 4\ngfx_target_version 100306\n")
        assert rocm_device.kfd_gpu_count(str(tmp_path)) == 2

    def test_one_card(self, tmp_path):
        self._node(tmp_path, "0", "gfx_target_version 0\n")
        self._node(tmp_path, "1", "gfx_target_version 120001\n")
        assert rocm_device.kfd_gpu_count(str(tmp_path)) == 1

    def test_a_node_that_cannot_be_read_could_be_a_gpu(self, tmp_path):
        self._node(tmp_path, "0", "gfx_target_version 0\n")
        self._node(tmp_path, "1", "gfx_target_version 120001\n")
        (tmp_path / "2").mkdir()  # a node without its file
        assert rocm_device.kfd_gpu_count(str(tmp_path)) is None

    def test_a_node_without_a_target_could_be_a_gpu(self, tmp_path):
        self._node(tmp_path, "0", "gfx_target_version 0\n")
        self._node(tmp_path, "1", "simd_count 128\n")
        assert rocm_device.kfd_gpu_count(str(tmp_path)) is None

    def test_no_driver_files(self, tmp_path):
        assert rocm_device.kfd_gpu_count(str(tmp_path / "missing")) is None
