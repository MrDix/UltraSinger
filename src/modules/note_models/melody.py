"""The vocal melody of a song as SheetSage2 writes it down: from the song's cache, or from a run of the model.

The model comes with third-party code. That code runs in a process of its own
(``sheetsage2``), which is started without the user's access tokens and API
keys. It still has the rights of the user: this is no sandbox. A crash of the
model does not end the conversion, and its GPU memory is free afterwards.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from dataclasses_json import dataclass_json

from modules import conversion_cache
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules.note_models import entry, store

MAX_PAST_END_S = 1.0  # a note may end this much after the audio (measured on 100 songs: not at all)
# Part of the name of the cached notes: raised when the notes are made another way
CACHE_VERSION = 1
SRC = Path(__file__).resolve().parents[2]
WORKER = ("-m", "modules.note_models.sheetsage2")
# Only for a run that hangs: a long song on a slow CPU takes minutes
TIMEOUT_S = 60 * 60
# The only environment variables the model's process gets: these names ...
ENVIRONMENT = frozenset("""
    PATH HOME USER LOGNAME USERNAME LANG LANGUAGE TZ TMPDIR TEMP TMP XDG_CACHE_HOME
    LD_LIBRARY_PATH LD_PRELOAD VIRTUAL_ENV CONDA_PREFIX
    SYSTEMROOT SYSTEMDRIVE WINDIR COMSPEC PATHEXT OS USERPROFILE HOMEDRIVE HOMEPATH LOCALAPPDATA APPDATA
    PROGRAMDATA ALLUSERSPROFILE PROGRAMFILES PROGRAMFILES(X86) PROGRAMW6432 NUMBER_OF_PROCESSORS
""".split())
# ... and those that begin like this (the language, Python and PyTorch, the GPU's driver and
# libraries, the threads of the math libraries) ...
ENVIRONMENT_PREFIXES = (
    "LC_", "PROCESSOR_", "PYTHON", "PYTORCH_", "TORCH_", "DYLD_",
    "CUDA_", "CUBLAS_", "NVIDIA_", "HIP_", "HSA_", "ROCR_", "ROCM_", "ROC_", "ROCBLAS_", "MIOPEN_", "AMD_", "GPU_",
    "OMP_", "GOMP_", "KMP_", "MKL_", "OPENBLAS_", "BLIS_", "VECLIB_", "NUMEXPR_")
# ... unless the name looks like a secret
SECRET_NAMES = ("TOKEN", "KEY", "SECRET", "PASS", "CREDENTIAL", "AUTH", "COOKIE", "_PROXY")


@dataclass_json
@dataclass
class MelodyNotes:
    """The notes of the vocal melody: [start s, end s, MIDI pitch], one after the other."""
    notes: list[list[float]]


def melody_notes(vocals_path: str, instrumental_path: str, cache_folder: str,
                 force_cpu: bool = False) -> list[list[float]]:
    """The vocal melody of the song whose two stems are given, as [start s, end s, MIDI pitch].

    The model hears the whole song (the sum of the stems): measured, it writes
    down the vocal melody better with the accompaniment than from the vocal
    alone. The notes are kept in the cache folder of the song, by the content
    of the stems and the revision of the model.

    Raises an exception when the model cannot be used or fails; the callers go
    on without it.
    """
    key = hashlib.sha256("|".join((
        conversion_cache.content_key(vocals_path), conversion_cache.content_key(instrumental_path),
        entry.REVISION, str(CACHE_VERSION))).encode("ascii")).hexdigest()[:conversion_cache.KEY_CHARS]
    cache_file = os.path.join(cache_folder, f"{entry.MODEL_ID}_{key}.json")
    length = _length(vocals_path, instrumental_path)
    if os.path.isfile(cache_file):
        cached = conversion_cache.read_result(cache_file, MelodyNotes)
        if cached is not None and not _is_melody(cached.notes, length):
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the cache file {os.path.basename(cache_file)} "
                  f"holds impossible notes: this step is done again")
        elif cached is not None:
            print(f"{ULTRASINGER_HEAD} {entry.TITLE}: notes of the song from the cache")
            return cached.notes
    print(f"{ULTRASINGER_HEAD} Writing down the melody of the song with {blue_highlighted(entry.TITLE)}")
    started = time.monotonic()
    notes = _run_model(vocals_path, instrumental_path, _device(force_cpu))
    if not _is_melody(notes, length):
        raise store.StoreError("it wrote down impossible notes")
    print(f"{ULTRASINGER_HEAD} {entry.TITLE}: {len(notes)} notes in {time.monotonic() - started:.0f} s")
    conversion_cache.write_result(cache_file, MelodyNotes(notes))
    return notes


def _length(vocals_path: str, instrumental_path: str) -> float:
    """The seconds of audio the model hears."""
    import soundfile

    return min(soundfile.info(path).duration for path in (vocals_path, instrumental_path))


def _is_melody(notes, length: float) -> bool:
    """Whether ``notes`` are [start s, end s, MIDI pitch] each, within ``length`` seconds of
    audio. The one check of what comes from the model or a cache file: the
    steps that use the notes rely on it."""
    def is_note(note) -> bool:
        if not isinstance(note, (list, tuple)) or len(note) != 3 or not all(
                type(value) in (int, float) and math.isfinite(value) for value in note):
            return False
        start, end, pitch = note
        return 0 <= start < end <= length + MAX_PAST_END_S and 0 <= pitch <= 127

    return isinstance(notes, list) and all(map(is_note, notes))


def _device(force_cpu: bool) -> str:
    """The device to try first. What this process keeps cached of the GPU memory is given
    back: to the model's process it would be in use."""
    from modules.DeviceDetection.device_detection import best_device, release_gpu_memory

    device = "cpu" if force_cpu else best_device()
    if device != "cpu":
        release_gpu_memory()
    return device


def _environment() -> dict[str, str]:
    """The environment of the model's process: what it needs of this one's, and the model hub offline."""
    # (on Windows, where the case of a name does not matter, os.environ has them all in capitals)
    env = {name: value for name, value in os.environ.items()
           if (name in ENVIRONMENT or name.startswith(ENVIRONMENT_PREFIXES))
           and not any(part in name.upper() for part in SECRET_NAMES)}
    return env | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}


def _run_model(vocals_path: str, instrumental_path: str, device: str):
    """What the model's process answers for the notes (unchecked). What it prints is
    passed on. It ends with this process, however that ends: its input is a
    pipe that nobody writes to and that closes then."""
    with tempfile.TemporaryDirectory(prefix="ultrasinger_", ignore_cleanup_errors=True) as folder:
        answer_file = Path(folder) / "melody.json"
        with subprocess.Popen(
                [sys.executable, *WORKER, os.path.abspath(vocals_path), os.path.abspath(instrumental_path),
                 device, str(answer_file)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=SRC,
                env=_environment(), encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            timer = threading.Timer(TIMEOUT_S, process.kill)
            timer.daemon = True
            timer.start()
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                process.wait()
            finally:
                in_time = timer.is_alive()
                timer.cancel()
                process.kill()
        if not in_time:
            raise store.StoreError(f"it was not done after {TIMEOUT_S / 60:.0f} minutes")
        if not answer_file.is_file():
            raise store.StoreError(f"its process ended early (exit code {process.returncode})")
        answer = json.loads(answer_file.read_text(encoding="utf-8"))
    if "error" in answer:
        raise store.StoreError(answer["error"])
    return answer["notes"]
