"""Which model makes the notes, the second opinion on their pitch, and the run of SheetSage2 (without its weights)."""

import json
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from modules.Midi.MidiSegment import MidiSegment
from modules.note_models import choice, entry, sheetsage2, store
from modules.note_models.second_pitch import apply_second_pitch

SRC = Path(__file__).resolve().parents[3] / "src"


@pytest.fixture
def state(monkeypatch):
    def set_state(value):
        monkeypatch.setattr(store, "state", lambda: value)
    set_state(store.MISSING)
    return set_state


# ── The choice ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("own, repository, now, source", [
    ("m.pt", "a/b", store.READY, choice.OWN),
    (None, "a/b", store.READY, choice.REPOSITORY),
    (None, None, store.READY, choice.DOWNLOADED),
    (None, None, store.MISSING, choice.NONE),
    (None, None, store.UNFINISHED, choice.NONE),
])
def test_auto_takes_the_first_that_is_there_without_a_message(state, own, repository, now, source):
    state(now)
    assert choice.choose("auto", own, repository) == (source, "")


def test_auto_tells_of_files_without_consent(state):
    state(store.NO_CONSENT)
    assert choice.choose("auto", "m.pt", None) == (choice.OWN, "")
    source, problem = choice.choose("auto", None, None)
    assert source == choice.NONE and "no consent" in problem


def test_a_choice_wins_over_the_order(state):
    state(store.READY)
    for wanted in ("own", "repository", "sheetsage2", "none"):
        assert choice.choose(wanted, "m.pt", "a/b") == (wanted, "")


@pytest.mark.parametrize("wanted, own, repository, now, source, told", [
    ("own", None, "a/b", store.READY, choice.REPOSITORY, "--segmentation_model"),
    ("repository", "m.pt", None, store.READY, choice.OWN, "--segmentation_model_repo"),
    ("sheetsage2", "m.pt", None, store.MISSING, choice.OWN, "not downloaded"),
    ("sheetsage2", None, None, store.UNFINISHED, choice.NONE, "not finished"),
    ("sheetsage2", None, None, store.NO_CONSENT, choice.NONE, "no consent"),
    ("own", None, None, store.READY, choice.DOWNLOADED, "--segmentation_model"),
])
def test_a_choice_that_is_not_there_falls_back_and_says_why(state, wanted, own, repository, now, source, told):
    state(now)
    result = choice.choose(wanted, own, repository)
    assert result.source == source and told in result.problem


# ── The second opinion ───────────────────────────────────────────────────


def _notes(*notes):
    """Segments of one second each, from (note, type) or a note."""
    return [MidiSegment(note if isinstance(note, str) else note[0], float(i), i + 1.0, "la ",
                        ":" if isinstance(note, str) else note[1]) for i, note in enumerate(notes)]


def _apply(segments, melody, measured=None):
    import librosa
    measured = measured or [int(librosa.note_to_midi(s.note)) for s in segments]
    result = apply_second_pitch(segments, measured, melody)
    return result, [int(librosa.note_to_midi(s.note)) for s in segments]


def _melody(*pitches):
    return [[float(i), i + 1.0, pitch] for i, pitch in enumerate(pitches) if pitch is not None]


def test_a_note_takes_the_pitch_of_the_melody_in_its_own_octave():
    result, midis = _apply(_notes("C4", "D4", "E4", "F4"), _melody(60, 62 + 12, 65, 65 - 12))
    assert midis == [60, 62, 65, 65]
    assert (result.moved, result.notes, result.fit) == (1, 4, 1.0)
    assert str(result) == "1 of 4 notes moved, the melodies agree for 100% of the note time"


def test_moves_of_more_than_a_semitone_go_to_the_nearest_octave():
    # up to six semitones, a tritone goes down
    for away, moved in ((3, 3), (5, 5), (6, -6), (7, -5), (11, -1), (-6, -6), (-7, 5), (12, 0)):
        _, midis = _apply(_notes("C4", "C4", "C4", "C4"), _melody(60, 60, 60, 60 + away))
        assert midis == [60, 60, 60, 60 + moved]


def test_nothing_changes_when_the_melodies_disagree_for_most_of_the_time():
    result, midis = _apply(_notes("C4", "C4", "C4"), _melody(60, 63, 64))
    assert midis == [60, 60, 60] and result.moved == 0
    assert str(result) == "not applied, the melodies agree for 33% of the note time (needs 50%)"
    # time without a melody counts as disagreement
    result, _ = _apply(_notes("C4", "C4", "C4"), _melody(60, None, None))
    assert result.moved == 0 and "not applied" in str(result)
    # exactly half is enough
    assert _apply(_notes("C4", "C4"), _melody(60, 64))[1] == [60, 64]


def test_the_pitch_before_the_context_step_is_judged_and_can_come_back():
    # the context step has moved both notes by one; the melody confirms the first one's sung pitch
    result, midis = _apply(_notes("C#4", "C#4"), _melody(60, 61), measured=[60, 60])
    assert midis == [60, 61] and result.moved == 1


def test_a_note_the_melody_hardly_covers_stays():
    segments = _notes("C4", "C4", "C4")
    melody = _melody(60, 60) + [[2.0, 2.3, 62]]
    assert _apply(segments, melody)[1] == [60, 60, 60]
    melody[-1][1] = 2.45
    assert _apply(segments, melody)[1] == [60, 60, 62]


def test_the_longest_pitch_in_a_note_counts():
    melody = _melody(60, 60) + [[2.0, 2.4, 61], [2.4, 3.0, 62]]
    assert _apply(_notes("C4", "C4", "C4"), melody)[1] == [60, 60, 62]


def test_freestyle_and_rap_notes_are_not_touched_and_do_not_count():
    result, midis = _apply(_notes("C4", ("C4", "F"), ("C4", "R"), ("C4", "*")), _melody(60, 62, 62, 61))
    assert midis == [60, 60, 60, 61]
    assert result.notes == 2 and result.fit == 1.0


def test_no_notes_or_no_melody():
    assert apply_second_pitch([], [], []).moved == 0
    result, midis = _apply(_notes("C4"), [])
    assert midis == [60] and result.moved == 0


# ── SheetSage2 ───────────────────────────────────────────────────────────


def _event(time, *notes):
    return {"time": time, "values": {"melody": [{"end_time": end, "pitch": pitch, "track": track}
                                                for end, pitch, track in notes]}}


def test_only_the_vocal_melody_in_order_and_without_overlaps():
    events = [_event(2.0, (2.5, 64, 0)), _event(1.0, (2.2, 60, 0), (1.5, 40, 1)), {"time": 0.0, "values": {}},
              _event(2.5, (2.52, 65, 0)), _event(3.0, (4.0, 67, 0)), _event(3.02, (4.0, 69, 0))]
    assert sheetsage2.vocal_notes(events) == [[1.0, 2.0, 60], [2.0, 2.5, 64], [3.02, 4.0, 69]]


INV_FREQ_DIM = 64


def _inv_freq():
    import torch
    return 1.0 / (10000 ** (torch.arange(0, INV_FREQ_DIM, 2, dtype=torch.float32) / INV_FREQ_DIM))


def test_the_position_table_is_the_one_of_mixed_precision_and_not_the_exact_one():
    import torch

    cos, sin = sheetsage2.position_table(3000, _inv_freq())
    assert cos.dtype == sin.dtype == torch.bfloat16 and cos.shape == (3000, INV_FREQ_DIM)
    exact = torch.outer(torch.arange(3000, dtype=torch.float32), _inv_freq())
    # (bfloat16 has 8 bits: position 2999 is 2992 there, so the table is far from the exact one)
    assert (cos.float()[:, :INV_FREQ_DIM // 2] - exact.cos()).abs().max() > 1
    # the same inside a mixed precision block of the CPU
    with torch.autocast("cpu", dtype=torch.bfloat16):
        again = sheetsage2.position_table(3000, _inv_freq())
    assert torch.equal(again[0], cos) and torch.equal(again[1], sin)


def test_the_position_table_equals_that_of_mixed_precision_on_the_gpu():
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("needs a GPU")
    with torch.autocast("cuda", dtype=torch.bfloat16):  # as the model computes it by itself
        angles = torch.einsum("i,j->ij", torch.arange(9000, device="cuda", dtype=torch.float32), _inv_freq().cuda())
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().bfloat16().cpu(), angles.sin().bfloat16().cpu()
    table = sheetsage2.position_table(9000, _inv_freq())
    assert torch.equal(table[0], cos) and torch.equal(table[1], sin)


def test_the_table_is_kept_and_cut_to_the_length(monkeypatch):
    import torch

    made = []
    original = sheetsage2.position_table
    monkeypatch.setattr(sheetsage2, "position_table", lambda *args: made.append(args[0]) or original(*args))
    module = SimpleNamespace(inv_freq=_inv_freq(), _cos=None, _sin=None, _sequence_length=0, _cache_device=None)
    cos, _ = sheetsage2._rotary_forward(module, torch.zeros(1, 50, 8))
    assert cos.shape == (1, 50, 1, INV_FREQ_DIM) and cos.dtype == torch.float32
    short, sin = sheetsage2._rotary_forward(module, torch.zeros(1, 20, 8, dtype=torch.bfloat16))
    assert torch.equal(short.float(), cos[:, :20]) and sin.dtype == torch.bfloat16
    sheetsage2._rotary_forward(module, torch.zeros(1, 60, 8))
    assert made == [50, 60]


def test_the_model_code_runs_from_the_checked_bytes_and_is_gone_afterwards():
    code = {"alpha": b"from .beta import number\nfrom dataclasses import dataclass\n"
                     b"@dataclass\nclass Box:\n    value: int = number\n",
            "beta": b"number = 7\n"}
    with sheetsage2._importable(code):
        import importlib
        alpha = importlib.import_module(f"{sheetsage2.PACKAGE}.alpha")
        assert alpha.Box().value == 7
        # a module that is not among the checked ones is not looked for anywhere else
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"{sheetsage2.PACKAGE}.rendering")
    assert not [name for name in sys.modules if name.startswith(sheetsage2.PACKAGE)]
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"{sheetsage2.PACKAGE}.alpha")


def test_the_hub_is_offline_only_meanwhile():
    import huggingface_hub.constants as hub
    from transformers.utils.hub import is_offline_mode

    before = hub.HF_HUB_OFFLINE, is_offline_mode()
    with sheetsage2._hub_offline():
        assert hub.HF_HUB_OFFLINE and is_offline_mode()
    assert (hub.HF_HUB_OFFLINE, is_offline_mode()) == before


def _wav(path, value, seconds=0.1):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(8000)
        file.writeframes(np.full(int(8000 * seconds) * 2, value, dtype=np.int16).tobytes())
    return str(path)


@pytest.fixture
def stems(tmp_path):
    return _wav(tmp_path / "vocals.wav", 8192), _wav(tmp_path / "no_vocals.wav", 4096, 0.2)


class _Model:
    """Stands in for the loaded model; ``fail`` raises on a device."""

    def __init__(self, fail=None):
        self.device, self.fail, self.heard = "cpu", fail or {}, []

    def to(self, device):
        self.device = device
        return self

    def transcribe(self, samples, sampling_rate, dtype):
        self.heard.append((self.device, samples, sampling_rate, dtype))
        if self.device in self.fail:
            raise self.fail[self.device]
        return {"events": [_event(0.5, (1.0, 60, 0))]}


@pytest.fixture
def model(monkeypatch):
    model = _Model()
    from modules.DeviceDetection import device_detection
    monkeypatch.setattr(sheetsage2, "_load", lambda: model)
    monkeypatch.setattr(store, "read_checked", lambda: {})
    monkeypatch.setattr(sheetsage2.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(device_detection, "best_device", lambda: "cuda")
    monkeypatch.setattr(device_detection, "free_gpu_memory", lambda: 8 * 2 ** 30)
    return model


def test_it_hears_the_whole_song_and_the_notes_are_cached(model, stems, tmp_path, monkeypatch):
    (tmp_path / "cache").mkdir()
    notes = sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    assert notes == [[0.5, 1.0, 60]]
    (device, samples, rate, dtype), = model.heard
    assert (device, rate, dtype) == ("cuda", 8000, "bf16")
    assert samples.shape == (2, 800) and np.allclose(samples, 0.375)  # the sum, as long as the shorter stem
    assert sheetsage2.melody_notes(*stems, str(tmp_path / "cache")) == notes
    assert len(model.heard) == 1
    # other audio and another revision of the model are other notes
    _wav(tmp_path / "no_vocals.wav", 100)
    sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    assert len(model.heard) == 2
    monkeypatch.setattr(entry, "REVISION", "next")
    sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    assert len(model.heard) == 3


@pytest.mark.parametrize("force_cpu, free", [(True, 8 * 2 ** 30), (False, 3 * 2 ** 30), (False, None)])
def test_on_the_cpu_when_asked_or_without_the_memory(model, stems, tmp_path, monkeypatch, force_cpu, free):
    from modules.DeviceDetection import device_detection
    monkeypatch.setattr(device_detection, "free_gpu_memory", lambda: free)
    sheetsage2.melody_notes(*stems, str(tmp_path), force_cpu=force_cpu)
    assert [heard[0] for heard in model.heard] == ["cpu"]


def test_on_the_cpu_when_the_gpu_memory_runs_out(model, stems, tmp_path):
    import torch
    model.fail = {"cuda": torch.cuda.OutOfMemoryError("CUDA out of memory")}
    assert sheetsage2.melody_notes(*stems, str(tmp_path)) == [[0.5, 1.0, 60]]
    assert [heard[0] for heard in model.heard] == ["cuda", "cpu"]


def test_another_error_is_raised_and_nothing_is_cached(model, stems, tmp_path):
    model.fail = {"cuda": ValueError("broken")}
    (tmp_path / "cache").mkdir()
    with pytest.raises(ValueError, match="broken"):
        sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    assert not list((tmp_path / "cache").iterdir())


# (the audio has 0.1 s; a note may end a second later)
IMPOSSIBLE = [[0.0, 0.5], [0.0, 0.5, 60, 1], [float("nan"), 0.5, 60], [0.0, float("nan"), 60], [0.0, 0.5, float("nan")],
              [0.0, float("inf"), 60], [0.0, 1e9, 60], [0.0, 1.2, 60], [-0.1, 0.5, 60], [0.5, 0.5, 60], [0.5, 0.2, 60],
              [0.0, 0.5, 128], [0.0, 0.5, -1], [0.0, 0.5, None], [0.0, 0.5, "x"], 7, None]


@pytest.mark.parametrize("bad", IMPOSSIBLE, ids=str)
def test_a_cache_file_with_impossible_notes_is_a_miss(model, stems, tmp_path, bad):
    (tmp_path / "cache").mkdir()
    notes = sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    file, = (tmp_path / "cache").iterdir()
    good = file.read_text(encoding="utf-8")
    for content in ([[0.0, 0.5, 60], bad], bad):
        file.write_text(json.dumps({"notes": content}), encoding="utf-8")
        assert sheetsage2.melody_notes(*stems, str(tmp_path / "cache")) == notes
        assert file.read_text(encoding="utf-8") == good
    assert len(model.heard) == 3


@pytest.mark.parametrize("bad", IMPOSSIBLE, ids=str)
def test_impossible_notes_of_the_model_are_a_failure(model, stems, tmp_path, monkeypatch, bad):
    monkeypatch.setattr(sheetsage2, "vocal_notes", lambda events: [[0.0, 0.5, 60], bad])
    (tmp_path / "cache").mkdir()
    with pytest.raises(ValueError, match="impossible notes"):
        sheetsage2.melody_notes(*stems, str(tmp_path / "cache"))
    assert not list((tmp_path / "cache").iterdir())


def test_a_missing_package_is_told_with_the_way_out(model, stems, tmp_path, monkeypatch):
    monkeypatch.setattr(sheetsage2.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(store.StoreError, match="mir_eval.*update script"):
        sheetsage2.melody_notes(*stems, str(tmp_path))
    assert model.heard == []


# ── The notes of a melody in the segmentation ────────────────────────────


def _analysis(pitch, frames=200, voiced=True):
    from modules.Segmentation.features import FRAME_S, VocalAnalysis

    times = np.arange(frames) * FRAME_S
    return VocalAnalysis(times, np.full(frames, 440 * 2 ** ((pitch - 69) / 12)),
                         np.full(frames, 0.99 if voiced else 0.0), np.zeros((frames, 4)), np.ones(frames),
                         frames * FRAME_S)


def test_the_notes_of_a_melody_keep_their_pitch_and_know_the_sung_one():
    from modules.Segmentation.decode import notes_of_melody
    from modules.Segmentation.features import FRAME_S

    melody = [[0.0, 0.5, 60], [0.5, 0.53, 62], [1.0, 9.0, 64]]
    notes = notes_of_melody(melody, _analysis(61))
    assert [(note.midi, note.check_midi, note.voiced, note.freestyle) for note in notes] == [
        (60, 61, 1.0, False), (64, 61, 1.0, False)]  # (the second has two frames: too short)
    assert notes[0].end == round(0.5 / FRAME_S) * FRAME_S and notes[1].end == 200 * FRAME_S
    # the lead vocal is asked first, then the vocal, then an unreliable lead vocal
    silent = _analysis(61, voiced=False)
    assert notes_of_melody(melody, _analysis(61), pitch_analysis=_analysis(63))[0].check_midi == 63
    assert notes_of_melody(melody, _analysis(61), pitch_analysis=silent)[0].check_midi == 61
    assert notes_of_melody(melody, silent, check_analysis=_analysis(65))[0].check_midi == 65
    assert notes_of_melody(melody, silent)[0].check_midi is None


# ── Without loading PyTorch ──────────────────────────────────────────────


def test_the_gui_part_does_not_load_the_model_libraries():
    code = ("import sys; from modules.note_models import choice, entry, store\n"
            "print([name for name in ('torch', 'transformers', 'librosa', 'numpy') if name in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "[]", out.stderr
