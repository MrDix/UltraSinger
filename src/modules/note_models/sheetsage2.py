"""Run SheetSage2 on a song: the notes of its vocal melody. A program of its own, started by ``melody``.

The model's Python code is third-party code that comes with the download. It
is imported from the very bytes that ``store.read_checked`` compared with the
listed checksums, under a package name of its own: no copy of it is made
anywhere, a changed file never runs, and transformers' ``trust_remote_code``
(which would copy the files to a cache and run that copy) is not needed.
Everything is read from the model's folder; ``melody`` starts this process with
the model hub switched off.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import sys
import threading

from modules.console_colors import ULTRASINGER_HEAD, gold_highlighted
from modules.note_models import entry, store

PACKAGE = "ultrasinger_sheetsage2"  # the name the model's code is imported under
# Free GPU memory the model needs: it peaked at 3.4 GB, plus room for PyTorch's memory
# cache. With less it runs on the CPU (about a minute more per song).
MIN_FREE_GPU_BYTES = 4 * 2 ** 30
VOCAL_TRACK = 0  # the model also writes down instrumental melodies
MIN_NOTE_S = 0.03


def main(vocals_path: str, instrumental_path: str, device: str, answer_file: str) -> None:
    """Write the notes, or why there are none, to ``answer_file`` (see ``melody``)."""
    _end_with_parent()
    try:
        code = store.read_checked()
        if importlib.util.find_spec("mir_eval") is None:
            raise store.StoreError("the Python package mir_eval is missing: run the update script (install/update)")
        sys.meta_path.insert(0, _CheckedCode(code))
        answer = {"notes": _transcribe(_mix(vocals_path, instrumental_path), device)}
    except Exception as e:  # noqa: BLE001 - told by the conversion, which goes on without the model
        answer = {"error": str(e) if type(e) in (ValueError, store.StoreError, store.NoConsent) else repr(e)}
    with open(answer_file + ".part", "w", encoding="utf-8") as file:
        json.dump(answer, file)
    os.replace(answer_file + ".part", answer_file)


def _end_with_parent() -> None:
    """End this process when the conversion ends, also when it is killed: the
    standard input is a pipe from it that closes then. (It is moved away
    first: on Windows, libraries that look at the standard input would wait
    for the thread that reads it.)"""
    pipe, nothing = os.dup(0), os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)

    def wait() -> None:
        while os.read(pipe, 1):
            pass
        os._exit(1)

    threading.Thread(target=wait, daemon=True).start()


def _mix(vocals_path: str, instrumental_path: str):
    """(samples of shape (channels, n), sampling rate) of the two stems together."""
    import soundfile

    vocals, rate = soundfile.read(vocals_path, dtype="float32", always_2d=True)
    instrumental, other_rate = soundfile.read(instrumental_path, dtype="float32", always_2d=True)
    if rate != other_rate:
        raise ValueError(f"the stems have different sampling rates ({rate} and {other_rate})")
    length = min(len(vocals), len(instrumental))
    return (vocals[:length] + instrumental[:length]).T.copy(), rate


def _transcribe(audio, device: str) -> list[list[float]]:
    """The notes, made on ``device``: on the CPU when the GPU lacks the memory."""
    from modules.DeviceDetection.device_detection import free_gpu_memory, is_out_of_memory

    if device != "cpu":
        try:
            free = free_gpu_memory() or 0
            there = f"only {free / 2 ** 30:.1f} GB of GPU memory free"
        except RuntimeError as e:
            free, there = 0, f"the free GPU memory cannot be read ({e})"
        if free < MIN_FREE_GPU_BYTES:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {there}, "
                  f"{entry.TITLE} needs about {MIN_FREE_GPU_BYTES / 2 ** 30:.0f} GB: it runs on the CPU")
            device = "cpu"
    print(f"{ULTRASINGER_HEAD} {entry.TITLE} runs on the {'CPU' if device == 'cpu' else 'GPU'}")
    model = _load()
    try:
        return _run(model.to(device), audio)
    except Exception as e:  # noqa: BLE001 - only the lack of memory is handled here
        if device == "cpu" or not is_out_of_memory(e):
            raise
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the GPU memory ran out, {entry.TITLE} runs on the CPU")
    return _run(model.to("cpu"), audio)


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


if __name__ == "__main__":
    main(*sys.argv[1:])
