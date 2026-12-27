"""Which model makes the notes, the second opinion on their pitch, and the run of SheetSage2 (without its weights)."""

import importlib
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from modules.Midi.MidiSegment import MidiSegment
from modules.note_models import choice, entry, melody, sheetsage2, store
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


def test_the_octave_is_the_nearest_to_the_pitch_after_the_context_step():
    # the context step moved the last note up by two: 66 is four semitones away from 62, 54 were eight
    _, midis = _apply(_notes("C4", "C4", "D4"), _melody(60, 60, 66), measured=[60, 60, 60])
    assert midis == [60, 60, 66]
    for now in ("A#3", "B3", "C4", "C#4", "D4"):  # a confirmed pitch comes back, in any octave of the melody
        for octave in (48, 60, 72):
            assert _apply(_notes("C4", "C4", now), _melody(60, 60, octave), measured=[60, 60, 60])[1] == [60, 60, 60]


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


def test_the_model_code_runs_from_the_checked_bytes():
    code = {"alpha": b"from .beta import number\nfrom dataclasses import dataclass\n"
                     b"@dataclass\nclass Box:\n    value: int = number\n",
            "beta": b"number = 7\n"}
    finder = sheetsage2._CheckedCode(code)
    sys.meta_path.insert(0, finder)
    try:
        alpha = importlib.import_module(f"{sheetsage2.PACKAGE}.alpha")
        assert alpha.Box().value == 7
        # a module that is not among the checked ones is not looked for anywhere else
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"{sheetsage2.PACKAGE}.rendering")
    finally:
        sys.meta_path.remove(finder)
        for name in [name for name in sys.modules if name.startswith(sheetsage2.PACKAGE)]:
            del sys.modules[name]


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
    from modules.DeviceDetection import device_detection
    model = _Model()
    monkeypatch.setattr(sheetsage2, "_load", lambda: model)
    monkeypatch.setattr(device_detection, "free_gpu_memory", lambda: 8 * 2 ** 30)
    return model


def test_it_hears_the_whole_song(model, stems):
    assert sheetsage2._transcribe(sheetsage2._mix(*stems), "cuda") == [[0.5, 1.0, 60]]
    (device, samples, rate, dtype), = model.heard
    assert (device, rate, dtype) == ("cuda", 8000, "bf16")
    assert samples.shape == (2, 800) and np.allclose(samples, 0.375)  # the sum, as long as the shorter stem


@pytest.mark.parametrize("free, told", [(3 * 2 ** 30, "only 3.0 GB"), (None, "only 0.0 GB"),
                                        (RuntimeError("driver"), "cannot be read (driver)")])
def test_on_the_cpu_without_the_memory(model, stems, monkeypatch, capsys, free, told):
    from modules.DeviceDetection import device_detection

    def free_gpu_memory():
        if isinstance(free, Exception):
            raise free
        return free
    monkeypatch.setattr(device_detection, "free_gpu_memory", free_gpu_memory)
    assert sheetsage2._transcribe(sheetsage2._mix(*stems), "cuda") == [[0.5, 1.0, 60]]
    assert [heard[0] for heard in model.heard] == ["cpu"]
    assert told in capsys.readouterr().out


def test_on_the_cpu_when_the_gpu_memory_runs_out(model, stems):
    import torch
    model.fail = {"cuda": torch.cuda.OutOfMemoryError("CUDA out of memory")}
    assert sheetsage2._transcribe(sheetsage2._mix(*stems), "cuda") == [[0.5, 1.0, 60]]
    assert [heard[0] for heard in model.heard] == ["cuda", "cpu"]
    model.fail = {"cuda": ValueError("broken")}
    with pytest.raises(ValueError, match="broken"):
        sheetsage2._transcribe(sheetsage2._mix(*stems), "cuda")


# ── The melody of a song: the cache and the check ────────────────────────


@pytest.fixture
def answers(monkeypatch, tmp_path):
    """Stands in for the model's process: its answer, and the devices it was started for."""
    from modules.DeviceDetection import device_detection
    (tmp_path / "cache").mkdir()
    process = SimpleNamespace(notes=[[0.5, 1.0, 60]], devices=[])
    monkeypatch.setattr(melody, "_run_model",
                        lambda vocals, instrumental, device: process.devices.append(device) or process.notes)
    monkeypatch.setattr(device_detection, "best_device", lambda: "cuda")
    return process


def test_the_notes_are_cached(answers, stems, tmp_path, monkeypatch):
    cache = str(tmp_path / "cache")
    assert melody.melody_notes(*stems, cache) == [[0.5, 1.0, 60]]
    assert melody.melody_notes(*stems, cache) == [[0.5, 1.0, 60]]
    assert answers.devices == ["cuda"]
    # other audio and another revision of the model are other notes
    _wav(tmp_path / "no_vocals.wav", 100)
    melody.melody_notes(*stems, cache, force_cpu=True)
    assert answers.devices == ["cuda", "cpu"]
    monkeypatch.setattr(entry, "REVISION", "next")
    melody.melody_notes(*stems, cache)
    assert len(answers.devices) == 3


# (the audio has 0.1 s; a note may end a second later)
IMPOSSIBLE = [[0.0, 0.5], [0.0, 0.5, 60, 1], [float("nan"), 0.5, 60], [0.0, float("nan"), 60], [0.0, 0.5, float("nan")],
              [0.0, float("inf"), 60], [0.0, 1e9, 60], [0.0, 1.2, 60], [-0.1, 0.5, 60], [0.5, 0.5, 60], [0.5, 0.2, 60],
              [0.0, 0.5, 128], [0.0, 0.5, -1], [0.0, 0.5, None], [0.0, 0.5, "x"], 7, None]


@pytest.mark.parametrize("bad", IMPOSSIBLE, ids=str)
def test_a_cache_file_with_impossible_notes_is_a_miss(answers, stems, tmp_path, bad):
    notes = melody.melody_notes(*stems, str(tmp_path / "cache"))
    file, = (tmp_path / "cache").iterdir()
    good = file.read_text(encoding="utf-8")
    for content in ([[0.0, 0.5, 60], bad], bad):
        file.write_text(json.dumps({"notes": content}), encoding="utf-8")
        assert melody.melody_notes(*stems, str(tmp_path / "cache")) == notes
        assert file.read_text(encoding="utf-8") == good
    assert len(answers.devices) == 3


@pytest.mark.parametrize("bad", IMPOSSIBLE, ids=str)
def test_impossible_notes_of_the_model_are_a_failure(answers, stems, tmp_path, bad):
    answers.notes = [[0.0, 0.5, 60], bad]
    with pytest.raises(store.StoreError, match="impossible notes"):
        melody.melody_notes(*stems, str(tmp_path / "cache"))
    assert not list((tmp_path / "cache").iterdir())


# ── The model's process ──────────────────────────────────────────────────


# The real program with a stand-in for the model
WORKER = """
import sys
from types import SimpleNamespace
from modules.note_models import sheetsage2, store
store.read_checked = lambda: {}
sheetsage2.importlib.util.find_spec = lambda name: %(package)s
def transcribe(samples, sampling_rate, dtype):
    print("heard", samples.shape, "\u266a")
    %(does)s
    return {"events": [{"time": 0.5, "values": {"melody": [{"end_time": 1.0, "pitch": 60, "track": 0}]}}]}
model = SimpleNamespace(transcribe=transcribe)
model.to = lambda device: model
sheetsage2._load = lambda: model
sheetsage2.main(*sys.argv[1:])
"""


@pytest.fixture
def worker(monkeypatch):
    def use(does="pass", package="True"):
        monkeypatch.setattr(melody, "WORKER", ("-c", WORKER % {"does": does, "package": package}))
    use()
    return use


def test_the_process_answers_and_its_messages_are_passed_on(worker, stems, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # (relative paths, as a conversion can have them)
    assert melody._run_model("vocals.wav", "no_vocals.wav", "cpu") == [[0.5, 1.0, 60]]
    assert "heard (2, 800) \u266a\n" in capsys.readouterr().out


@pytest.mark.parametrize("does, package, told", [
    ("raise ValueError('broken')", "True", "^broken$"),
    ("raise KeyError('broken')", "True", "KeyError"),
    ("import os; os._exit(7)", "True", "ended early .exit code 7"),
    ("import os; os.abort()", "True", "ended early"),  # a native crash
    ("pass", "None", "mir_eval.*update script")])
def test_a_failure_in_the_process_is_an_error_here(worker, stems, does, package, told):
    worker(does, package)
    with pytest.raises(store.StoreError, match=told):
        melody._run_model(*stems, "cpu")


def test_a_process_that_hangs_is_ended(worker, stems, monkeypatch):
    worker("import time; time.sleep(300)")
    monkeypatch.setattr(melody, "TIMEOUT_S", 0.5)
    with pytest.raises(store.StoreError, match="not done after"):
        melody._run_model(*stems, "cpu")


NEEDED = """PATH HOME LANG LC_ALL TMPDIR XDG_CACHE_HOME LD_LIBRARY_PATH DYLD_LIBRARY_PATH VIRTUAL_ENV PYTHONPATH
    SYSTEMROOT WINDIR COMSPEC PATHEXT TEMP TMP USERPROFILE HOMEDRIVE HOMEPATH LOCALAPPDATA APPDATA PROGRAMDATA USERNAME
    NUMBER_OF_PROCESSORS PROCESSOR_ARCHITECTURE CUDA_VISIBLE_DEVICES CUDA_PATH_V12_8 CUBLAS_WORKSPACE_CONFIG
    NVIDIA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION ROCR_VISIBLE_DEVICES ROCM_PATH
    GPU_DEVICE_ORDINAL AMD_LOG_LEVEL PYTORCH_CUDA_ALLOC_CONF PYTORCH_ENABLE_MPS_FALLBACK OMP_NUM_THREADS
    MKL_NUM_THREADS OPENBLAS_NUM_THREADS""".split()
OTHERS = """HF_TOKEN ULTRASINGER_MODEL_TOKEN LLM_API_KEY DOCKER_AUTH_CONFIG SSH_AUTH_SOCK DATABASE_URL HTTPS_PROXY no_proxy
    SOMETHING_UNKNOWN ULTRASINGER_ANYTHING PIP_INDEX_URL NETRC MY_PATH CUDA_API_KEY PYTHON_KEYRING_BACKEND
    AMD_PASSWORD""".split()


def test_the_process_only_gets_the_variables_it_needs(monkeypatch):
    monkeypatch.setattr(melody.os, "environ", {name: f"value of {name}" for name in NEEDED + OTHERS})
    env = melody._environment()
    own = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    assert env == {name: f"value of {name}" for name in NEEDED} | own


def test_what_the_process_really_sees(monkeypatch, stems):
    for name in OTHERS:
        monkeypatch.setenv(name, "hidden-value")
    monkeypatch.setenv("hsa_override_gfx_version" if sys.platform == "win32" else "HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    seen = "import json, os, sys; json.dump({'notes': [dict(os.environ), sys.argv]}, open(sys.argv[4], 'w'))"
    monkeypatch.setattr(melody, "WORKER", ("-c", seen))
    env, argv = melody._run_model(*stems, "cpu")
    assert "hidden-value" not in json.dumps([env, argv])
    assert env["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0" and env["HF_HUB_OFFLINE"] == "1"
    assert argv[1:4] == [*stems, "cpu"]


def test_the_process_ends_when_the_conversion_is_killed(stems, tmp_path):
    beat = tmp_path / "beat"
    worker = ("import time; from modules.note_models import sheetsage2; sheetsage2._end_with_parent()\n"
              f"while True: open({str(beat)!r}, 'a').write('x'); time.sleep(0.05)")
    conversion = subprocess.Popen(
        [sys.executable, "-c", f"from modules.note_models import melody; melody.WORKER = ('-c', {worker!r}); "
                               f"melody._run_model({stems[0]!r}, {stems[1]!r}, 'cpu')"], cwd=SRC)

    def size():
        return beat.stat().st_size if beat.exists() else 0

    def wait_until(condition):
        end = time.monotonic() + 60
        while not condition():
            assert time.monotonic() < end
            time.sleep(0.05)

    try:
        wait_until(lambda: size() > 3)
    finally:
        conversion.kill()
        conversion.wait()

    def silent():
        before = size()
        time.sleep(1)
        return size() == before
    wait_until(silent)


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
