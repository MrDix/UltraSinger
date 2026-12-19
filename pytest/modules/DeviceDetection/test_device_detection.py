"""Tests for the device detection module (auto Whisper batch size, GPU memory)."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from modules.DeviceDetection import device_detection
from modules.DeviceDetection.device_detection import (
    auto_whisper_batch_size,
    free_gpu_memory,
    is_out_of_memory,
    release_gpu_memory,
)


@pytest.fixture(autouse=True)
def _cuda_build(monkeypatch):
    """Every test starts from a CUDA build of PyTorch, also where the ROCm build is
    installed; the ROCm tests set torch.version.hip themselves (``_rocm``)."""
    monkeypatch.setattr(torch.version, "hip", None, raising=False)


def _gpu_props(vram_gb: float):
    props = MagicMock()
    props.total_memory = int(vram_gb * 1024 ** 3)
    return props


class TestAutoWhisperBatchSize:
    """VRAM-based scaling: 16 on 8+ GB, 8 on 6 GB, 4 on 4 GB cards."""

    @pytest.fixture(autouse=True)
    def _gpu_0(self):
        """GPU 0 is the current device, also with a PyTorch build without CUDA."""
        with patch("torch.cuda.current_device", return_value=0):
            yield

    def test_cpu_keeps_historic_default(self):
        assert auto_whisper_batch_size("cpu") == 16

    def test_cuda_unavailable_keeps_historic_default(self):
        with patch("torch.cuda.is_available", return_value=False):
            assert auto_whisper_batch_size("cuda") == 16

    def test_4gb_card_gets_4(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(4.0)):
            assert auto_whisper_batch_size("cuda") == 4

    def test_the_memory_of_the_gpu_the_start_chose(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.current_device", return_value=1), \
             patch("torch.cuda.get_device_properties",
                   side_effect=lambda index: _gpu_props({0: 12.0, 1: 4.0}[index])):
            assert auto_whisper_batch_size("cuda") == 4

    def test_6gb_card_gets_8(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(6.0)):
            assert auto_whisper_batch_size("cuda") == 8

    def test_7gb_card_gets_8(self):
        """7 GB is not enough for batch 16 (which needs ~8 GB)."""
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(7.0)):
            assert auto_whisper_batch_size("cuda") == 8

    def test_8gb_card_reporting_slightly_less_gets_16(self):
        """True 8 GB cards often report a bit less than 8.0 GB."""
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(7.9)):
            assert auto_whisper_batch_size("cuda") == 16

    def test_8gb_card_gets_16(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(8.0)):
            assert auto_whisper_batch_size("cuda") == 16

    def test_12gb_card_gets_16(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   return_value=_gpu_props(12.0)):
            assert auto_whisper_batch_size("cuda") == 16

    def test_query_failure_keeps_historic_default(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.get_device_properties",
                   side_effect=RuntimeError("driver in a bad state")):
            assert auto_whisper_batch_size("cuda") == 16


class TestGpuIndex:
    """The GPU the models run on: the current device, which the start set."""

    def test_no_gpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            assert device_detection.gpu_index() == 0

    def test_a_build_without_cuda(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", side_effect=AssertionError("Torch not compiled with CUDA enabled")):
            assert device_detection.gpu_index() == 0

    def test_the_gpu_the_start_chose(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1):
            assert device_detection.gpu_index() == 1


class TestFreeGpuMemory:
    """Free for a new model: what the driver reports free plus PyTorch's unused cache."""

    def test_no_gpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            assert free_gpu_memory() is None

    def test_free_and_unused_cache(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.mem_get_info", return_value=(1000, 4000)), \
             patch("torch.cuda.memory_reserved", return_value=700), \
             patch("torch.cuda.memory_allocated", return_value=200):
            assert free_gpu_memory() == 1500

    def test_query_failure_is_no_missing_gpu(self):
        # A GPU whose memory cannot be read must not look like "no GPU" (which skips the check)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.mem_get_info", side_effect=RuntimeError("driver in a bad state")):
            with pytest.raises(RuntimeError):
                free_gpu_memory()

    def test_release_hands_back_the_cache(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.empty_cache") as empty_cache:
            release_gpu_memory()
        empty_cache.assert_called_once()

    def test_release_on_a_gpu_in_an_error_state(self):
        # Called from finally blocks: it must not replace the error being raised
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.empty_cache", side_effect=RuntimeError("CUDA error: an illegal memory access")):
            release_gpu_memory()


class TestOutOfMemory:
    """The errors that say that the memory ran out."""

    def test_numpy(self):
        import numpy as np
        try:
            np.empty(2 ** 62, dtype=np.uint8)
        except MemoryError as error:
            assert is_out_of_memory(error)
        else:
            pytest.fail("an array of 4 EiB was made")

    @pytest.mark.parametrize("error", [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        RuntimeError("CUDA error: out of memory"),
        RuntimeError("[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory: "
                     "you tried to allocate 119039488 bytes."),
    ])
    def test_pytorch(self, error):
        assert is_out_of_memory(error)

    @pytest.mark.parametrize("error", [ValueError("the file holds no audio"), RuntimeError("CUDA error: unknown")])
    def test_other_errors(self, error):
        assert not is_out_of_memory(error)


def _rocm(version="7.2.26015"):
    """PyTorch as its ROCm build (torch.version.hip is None in the other builds)."""
    return patch.object(torch.version, "hip", version, create=True)


class TestRocm:
    """The ROCm build reports AMD GPUs as "cuda"; only Whisper (CTranslate2) leaves the GPU."""

    def test_told_by_torch_version_hip(self):
        with patch.object(torch.version, "hip", None, create=True):
            assert not device_detection.is_rocm()
        with _rocm():
            assert device_detection.is_rocm()

    def test_whisper_runs_on_the_cpu_with_rocm(self):
        with _rocm():
            assert device_detection.ctranslate2_device("cuda") == "cpu"
            assert device_detection.ctranslate2_device("cpu") == "cpu"

    def test_whisper_keeps_the_gpu_with_cuda(self):
        with patch.object(torch.version, "hip", None, create=True):
            assert device_detection.ctranslate2_device("cuda") == "cuda"

    def test_batch_size_is_not_scaled_to_the_memory_of_a_gpu_whisper_does_not_use(self):
        with _rocm(), patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_properties", return_value=_gpu_props(4.0)):
            assert auto_whisper_batch_size("cuda") == 16


class TestCheckGpuSupport:
    @pytest.fixture(autouse=True)
    def _gpu_state(self, monkeypatch):
        monkeypatch.setattr(device_detection, "_gpu_unusable", False)  # put back after each test

    @staticmethod
    def _check(capability=(8, 6), archs=("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"), available=True,
               architecture=None, others=()):
        """``others``: the compute capabilities of further GPUs after GPU 0."""
        properties = _gpu_props(16.0)
        properties.gcnArchName = architecture
        capabilities = [capability, *others]
        current = [0]
        with patch("torch.cuda.is_available", return_value=available), \
                patch("torch.cuda.device_count", return_value=len(capabilities)), \
                patch("torch.cuda.current_device", side_effect=lambda: current[0]), \
                patch("torch.cuda.set_device", side_effect=lambda index: current.__setitem__(0, index)), \
                patch("torch.cuda.get_device_name", side_effect=lambda index=0: f"Test GPU {index}"), \
                patch("torch.cuda.get_device_properties", return_value=properties), \
                patch("torch.cuda.get_device_capability", side_effect=lambda index=0: capabilities[index]), \
                patch("torch.cuda.get_arch_list", return_value=list(archs)), \
                patch.object(device_detection, "_enable_deterministic_mode") as deterministic, \
                patch.dict("os.environ"), patch("builtins.print") as printed:
            device = device_detection.check_gpu_support()
        return device, deterministic, " ".join(str(call.args[0]) for call in printed.call_args_list)

    def test_cuda_gpu(self):
        device, deterministic, said = self._check()
        assert device == "cuda"
        deterministic.assert_called_once()
        assert "Found GPU" in said and "ROCm" not in said
        assert not device_detection.gpu_unusable()

    def test_no_gpu(self):
        device, deterministic, _ = self._check(available=False)
        assert device == "cpu"
        deterministic.assert_not_called()

    def test_rocm_gpu_is_named_as_such(self):
        with _rocm():
            device, _, said = self._check(architecture="gfx1201:sramecc-:xnack-", archs=("gfx1100", "gfx1201"))
        assert device == "cuda"
        assert "Found GPU" in said and "Test GPU" in said and "(ROCm)" in said
        assert "Whisper" in said and "cpu" in said
        assert not device_detection.gpu_unusable()

    def test_rocm_gpu_the_build_was_not_made_for_uses_the_cpu(self):
        """The graphics unit of a processor as the only AMD GPU."""
        with _rocm():
            device, deterministic, said = self._check(architecture="gfx1036", archs=("gfx1100", "gfx1201"))
        assert device == "cpu"
        deterministic.assert_not_called()
        assert "does not support" in said and "gfx1036" in said
        assert device_detection.gpu_unusable()

    @pytest.mark.parametrize("architecture, archs", [(None, ("gfx1201",)), ("", ("gfx1201",)), ("gfx1201", ()),
                                                     ("gfx1201", ("sm_86",))])
    def test_rocm_gpu_whose_support_is_not_told_is_used(self, architecture, archs):
        with _rocm():
            assert self._check(architecture=architecture, archs=archs)[0] == "cuda"

    @pytest.mark.parametrize("capability", [(6, 1), (7, 0), (5, 2)])
    def test_gpu_older_than_the_build_supports_uses_the_cpu(self, capability):
        device, deterministic, said = self._check(capability=capability)
        assert device == "cpu"
        deterministic.assert_not_called()
        assert "does not support" in said and "install/auto_install" in said and "install/update" in said
        # PyTorch still reports the GPU: whatever looks for one itself is told to keep off it
        assert device_detection.gpu_unusable()
        with patch("torch.cuda.is_available", return_value=True):
            assert device_detection.best_device() == "cpu"

    def test_best_device(self):
        with patch("torch.cuda.is_available", return_value=True):
            assert device_detection.best_device() == "cuda"
        with patch("torch.cuda.is_available", return_value=False):
            assert device_detection.best_device() == "cpu"

    @pytest.mark.parametrize("capability, archs", [
        ((7, 5), ("sm_75", "sm_80")), ((8, 9), ("sm_80", "sm_86")), ((12, 0), ("sm_100", "sm_120")),
        ((6, 1), ("sm_50", "sm_60", "sm_61", "sm_70")), ((5, 2), ("sm_50", "sm_60"))])
    def test_gpu_the_build_supports(self, capability, archs):
        assert self._check(capability=capability, archs=archs)[0] == "cuda"

    def test_another_gpu_the_build_supports(self):
        """The installer chose the build for the newest GPU; PyTorch lists an older one first."""
        device, deterministic, said = self._check(capability=(6, 1), others=((7, 0), (8, 6)))
        assert device == "cuda"
        deterministic.assert_called_once()
        assert "does not support the GPU" in said and "Test GPU 0" in said and "use GPU 2" in said
        assert "Found GPU" in said and "Test GPU 2" in said
        assert not device_detection.gpu_unusable()

    def test_no_other_gpu_the_build_supports(self):
        device, _, said = self._check(capability=(6, 1), others=((7, 0),))
        assert device == "cpu" and "install/update" in said
        assert device_detection.gpu_unusable()

    def test_gpu_newer_than_the_build_supports_uses_the_cpu(self):
        """A GPU with compute capability 12.0 and the CUDA 12.6 build."""
        assert self._check(capability=(12, 0), archs=("sm_50", "sm_61", "sm_75", "sm_86", "sm_90"))[0] == "cpu"

    @pytest.mark.parametrize("archs", [(), ("",), ("compute_90",)])
    def test_unknown_build_is_not_held_against_the_gpu(self, archs):
        assert self._check(archs=archs)[0] == "cuda"

    def test_capability_that_cannot_be_read(self):
        with patch("torch.cuda.get_device_capability", side_effect=RuntimeError("driver")):
            assert device_detection._unsupported_by_this_build() is None


class TestDeterministicMode:
    def _enable(self):
        import warnings

        deterministic, benchmark = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
        algorithms, warn_only = torch.are_deterministic_algorithms_enabled(), \
            torch.is_deterministic_algorithms_warn_only_enabled()
        fill, showwarning = torch.utils.deterministic.fill_uninitialized_memory, warnings.showwarning
        try:
            with patch.dict("os.environ"), patch("builtins.print"):
                import os
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
                device_detection._enable_deterministic_mode()
                return os.environ.get("CUBLAS_WORKSPACE_CONFIG"), torch.are_deterministic_algorithms_enabled()
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = deterministic, benchmark
            torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
            torch.utils.deterministic.fill_uninitialized_memory = fill
            warnings.showwarning = showwarning

    def test_cuda_sets_the_cublas_workspace(self):
        with patch.object(torch.version, "hip", None, create=True):
            assert self._enable() == (":4096:8", True)

    def test_rocm_has_no_cublas_to_configure(self):
        with _rocm():
            assert self._enable() == (None, True)
