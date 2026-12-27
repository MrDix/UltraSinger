"""Run SheetSage2 on a song: the notes of its vocal melody.

The model's Python code is third-party code that comes with the download. It
is imported from the very bytes that ``store.read_checked`` compared with the
listed checksums, under a package name of its own: no copy of it is made
anywhere, a changed file never runs, and transformers' ``trust_remote_code``
(which would copy the files to a cache and run that copy) is not needed. The
hub is switched off meanwhile; everything is read from the model's folder.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import math
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from dataclasses_json import dataclass_json

from modules import conversion_cache
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules.note_models import entry, store

PACKAGE = "ultrasinger_sheetsage2"  # the name the model's code is imported under
# Free GPU memory the model needs: it peaked at 3.4 GB, plus room for PyTorch's memory
# cache. With less it runs on the CPU (about a minute more per song).
MIN_FREE_GPU_BYTES = 4 * 2 ** 30
VOCAL_TRACK = 0  # the model also writes down instrumental melodies
MIN_NOTE_S = 0.03
MAX_PAST_END_S = 1.0  # a note may end this much after the audio (measured on 100 songs: not at all)
# Part of the name of the cached notes: raised when the notes are made another way
CACHE_VERSION = 1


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
    code = store.read_checked()
    if importlib.util.find_spec("mir_eval") is None:
        raise store.StoreError("the Python package mir_eval is missing: run the update script (install/update)")
    print(f"{ULTRASINGER_HEAD} Writing down the melody of the song with {blue_highlighted(entry.TITLE)}")
    started = time.monotonic()
    notes, device = _transcribe(code, _mix(vocals_path, instrumental_path), force_cpu)
    if not _is_melody(notes, length):
        raise ValueError("it wrote down impossible notes")
    print(f"{ULTRASINGER_HEAD} {entry.TITLE}: {len(notes)} notes in {time.monotonic() - started:.0f} s ({device})")
    conversion_cache.write_result(cache_file, MelodyNotes(notes))
    return notes


def _length(vocals_path: str, instrumental_path: str) -> float:
    """The seconds of audio the model hears (see ``_mix``)."""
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


def _mix(vocals_path: str, instrumental_path: str):
    """(samples of shape (channels, n), sampling rate) of the two stems together."""
    import soundfile

    vocals, rate = soundfile.read(vocals_path, dtype="float32", always_2d=True)
    instrumental, other_rate = soundfile.read(instrumental_path, dtype="float32", always_2d=True)
    if rate != other_rate:
        raise ValueError(f"the stems have different sampling rates ({rate} and {other_rate})")
    length = min(len(vocals), len(instrumental))
    return (vocals[:length] + instrumental[:length]).T.copy(), rate


def _transcribe(code: dict[str, bytes], audio, force_cpu: bool) -> tuple[list[list[float]], str]:
    """The notes and the device they were made on: the GPU when it has the memory, else the CPU."""
    from modules.DeviceDetection.device_detection import (
        best_device, free_gpu_memory, is_out_of_memory, release_gpu_memory,
    )

    device = "cpu" if force_cpu else best_device()
    if device != "cpu":
        release_gpu_memory()
        free = free_gpu_memory() or 0
        if free < MIN_FREE_GPU_BYTES:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} only {free / 2 ** 30:.1f} GB of GPU memory "
                  f"free, {entry.TITLE} needs about {MIN_FREE_GPU_BYTES / 2 ** 30:.0f} GB: it runs on the CPU")
            device = "cpu"
    model = None
    try:
        with _importable(code), _hub_offline():
            model = _load()
            try:
                return _run(model.to(device), audio), device
            except Exception as e:  # noqa: BLE001 - only the lack of memory is handled here
                if device == "cpu" or not is_out_of_memory(e):
                    raise
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the GPU memory ran out, {entry.TITLE} runs "
                  f"on the CPU")
            model = model.to("cpu")
            release_gpu_memory()
            return _run(model, audio), "cpu"
    finally:
        del model
        release_gpu_memory()


def _load():
    """The model on the CPU, in the way its own ``from_pretrained`` puts it together."""
    from types import SimpleNamespace

    modeling = importlib.import_module(f"{PACKAGE}.modeling_sheetsage2")
    mert2 = importlib.import_module(f"{PACKAGE}.modeling_mert2")

    # SheetSage2 loads its encoder with AutoModel and trust_remote_code; here that is
    # the encoder class of the checked code, with the weights of the model's folder
    def encoder(path, trust_remote_code=None, code_revision=None, **kwargs):
        return mert2.MERT2Model.from_pretrained(path, use_safetensors=True, **kwargs)

    modeling.AutoModel = SimpleNamespace(from_pretrained=encoder)
    mert2.RotaryEmbedding.forward = _rotary_forward
    folder = store.model_dir()
    return modeling.SheetSage2Model.from_pretrained(
        str(folder / entry.SHEETSAGE2_DIR), base_model_path=str(folder / entry.MERT2_DIR),
        local_files_only=True, use_safetensors=True)


def _run(model, audio) -> list[list[float]]:
    samples, rate = audio
    result = model.transcribe(samples, sampling_rate=rate, dtype="bf16")
    return vocal_notes(result["events"])


def vocal_notes(events: list[dict]) -> list[list[float]]:
    """The notes of the vocal melody in the model's events, in order and without
    overlaps (a note ends where the next one starts; what is left of less than
    ``MIN_NOTE_S`` is no note)."""
    notes = sorted([float(event["time"]), float(note["end_time"]), int(note["pitch"])]
                   for event in events for note in event["values"].get("melody", ())
                   if int(note["track"]) == VOCAL_TRACK)
    for note, following in zip(notes, notes[1:]):
        note[1] = min(note[1], following[0])
    return [note for note in notes if note[1] - note[0] > MIN_NOTE_S]


# ── The position table ───────────────────────────────────────────────────


def position_table(length: int, inv_freq):
    """(cos, sin) of the encoder's rotary position table for ``length`` frames, in bfloat16.

    The model only writes down good notes with a table computed in bfloat16,
    as mixed precision on an NVIDIA GPU happens to make it. In full precision,
    which the CPU would use, the notes agreed with those for only 53 % of the
    time, without any error. So the table is always computed here, on the CPU
    and in bfloat16, and is the same on every device.
    """
    import torch

    with torch.autocast("cpu", enabled=False):
        angles = torch.einsum("i,j->ij", torch.arange(length, dtype=torch.float32).bfloat16(),
                              inv_freq.cpu().bfloat16())
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


def _rotary_forward(self, hidden_states):
    """Takes the place of the ``forward`` of the encoder's position module."""
    length = hidden_states.shape[1]
    if self._cos is None or self._cache_device != hidden_states.device or length > self._sequence_length:
        cos, sin = position_table(length, self.inv_freq)
        self._cos = cos[None, :, None, :].to(hidden_states.device)
        self._sin = sin[None, :, None, :].to(hidden_states.device)
        self._sequence_length, self._cache_device = length, hidden_states.device
    return self._cos[:, :length].to(hidden_states.dtype), self._sin[:, :length].to(hidden_states.dtype)


# ── The model's code ─────────────────────────────────────────────────────


class _CheckedCode(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports the checked Python files as the modules of ``PACKAGE``."""

    def __init__(self, code: dict[str, bytes]):
        self._code = code

    def find_spec(self, fullname, path=None, target=None):
        package, _, module = fullname.partition(".")
        if package != PACKAGE or (module and module not in self._code):
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=not module)

    def exec_module(self, module):
        name = module.__name__.partition(".")[2]
        if name:
            exec(compile(self._code[name], f"<{module.__name__}>", "exec"), module.__dict__)  # noqa: S102


@contextmanager
def _importable(code: dict[str, bytes]):
    """The model's code can be imported (also by itself, later on) in this context."""
    finder = _CheckedCode(code)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in [name for name in sys.modules if name.partition(".")[0] == PACKAGE]:
            del sys.modules[name]


@contextmanager
def _hub_offline():
    """No library asks the model hub in this context (the model is local; this makes sure)."""
    import huggingface_hub.constants as hub
    import transformers.utils.hub as transformers_hub

    # (each library read the switch once, when it was imported)
    with patch.object(hub, "HF_HUB_OFFLINE", True), \
            patch.object(transformers_hub, "_is_offline_mode", True, create=True):
        yield
