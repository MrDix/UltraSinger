"""The downloadable note model in a conversion and on the command line (its run and its download are replaced)."""

import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import src.UltraSinger as us
from modules.Midi.MidiSegment import MidiSegment
from modules.note_models import entry, store
from modules.Pitcher.pitch_context import PitchContextResult
from test_UltraSinger_pipeline import _pitch_track, _process_data, _run, _transcription

REPO = Path(__file__).resolve().parents[1]
WORDS = [("hello ", 0.0, 0.24), ("world ", 0.40, 0.64)]
MELODY = [[0.0, 0.3, 60], [0.4, 0.7, 66]]
MODEL_FILE = __file__  # (the segmentation itself is replaced)


@pytest.fixture
def convert(monkeypatch):
    """Runs a conversion; returns (notes, printed text, info file, what was asked for)."""

    def run(state=store.MISSING, melody=MELODY, context=None, segment_fails=False, then=None, **settings):
        """``then``: the state of the installation once the model has run."""
        asked = SimpleNamespace(melody=[], segment=[], order=[])
        monkeypatch.setattr(store, "state", lambda: state)

        def melody_notes(vocals, instrumental, cache, force_cpu=False):
            asked.melody.append((vocals, instrumental, force_cpu))
            asked.order.append("melody")
            if then:
                monkeypatch.setattr(store, "state", lambda: then)
            if isinstance(melody, Exception):
                raise melody
            return melody

        def segment(segments, **kwargs):
            asked.segment.append(kwargs)
            if segment_fails:
                return None
            notes = [MidiSegment("C4", 0.0, 0.24, "hello "), MidiSegment("F4", 0.40, 0.64, "world ")]
            return SimpleNamespace(segments=notes, pitch_audio_path="stem.wav")

        def pitch_context(segments, *args):
            asked.order.append("context")
            if context:
                segments[0].note = context
            return PitchContextResult(True, notes=len(segments), moved=1)

        data = _process_data()
        data.process_data_paths.vocals_audio_file_path = "stem.wav"
        data.process_data_paths.instrumental_audio_file_path = "rest.wav"
        with patch.object(us, "_stem_pitch_track", return_value=None), \
                patch("modules.note_models.melody.melody_notes", side_effect=melody_notes), \
                patch("modules.Segmentation.segmenter.segment_with_model", side_effect=segment), \
                patch("modules.Pitcher.pitch_context.correct_note_pitches", side_effect=pitch_context), \
                patch("ultrastar_score.detect_pitch_frames", return_value=[]):
            notes, printed, files = _run(
                data, _pitch_track([(0.0, 0.24, "C4"), (0.40, 0.64, "E4")]), _transcription(WORDS, "en"),
                bpm_override=60.0, write_settings_info=True, **{"join_held_repeats": False, **settings})
        info = files["ultrasinger_parameter.info"]
        return [note[3] for note in notes], printed, info, asked

    return run


# ── Second opinion ───────────────────────────────────────────────────────


def test_the_notes_of_the_own_model_take_the_pitch_of_the_melody(convert):
    notes, printed, info, asked = convert(store.READY, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F#4"]
    assert asked.melody == [("stem.wav", "rest.wav", us.settings.force_cpu)]
    assert "melody" not in asked.segment[0]
    assert "Second opinion on the note pitches (SheetSage2): 1 of 2 notes moved" in printed
    assert "  Second pitch opinion:     SheetSage2: 1 of 2 notes moved, the melodies agree for 100%" in info
    for line in entry.credit_lines():
        assert f"  Note model credits:       {line}\n" in info


def test_it_comes_after_the_pitch_context_and_judges_the_pitch_before_it(convert):
    notes, _, _, asked = convert(store.READY, context="C#4", segmentation_model=MODEL_FILE,
                                 pitch_context_model=MODEL_FILE)
    assert asked.order == ["context", "melody"]
    assert notes == ["C4", "F#4"]  # the first note is back where it was sung


def test_for_users_without_the_download_nothing_changes(convert, monkeypatch):
    results = []
    for state in (store.MISSING, store.UNFINISHED):
        notes, printed, info, asked = convert(state, segmentation_model=MODEL_FILE)
        assert notes == ["C4", "F4"] and asked.melody == []
        assert "SheetSage2" not in printed + info and "econd" not in printed
        results.append(info.split("\n", 2)[2])
    monkeypatch.setattr(us, "_second_opinion_on_pitches", lambda *args: pytest.fail("asked"))
    for state in (store.MISSING, store.UNFINISHED, store.READY):  # word-based notes: nothing to judge
        _, printed, info, asked = convert(state, note_model="auto" if state != store.READY else "none")
        assert asked.melody == asked.segment == [] and "SheetSage2" not in printed + info


def test_it_can_be_switched_off(convert):
    notes, printed, info, asked = convert(store.READY, segmentation_model=MODEL_FILE, second_pitch=False)
    assert notes == ["C4", "F4"] and asked.melody == []
    assert "  Second pitch opinion:     off\n" in info and "credits" not in info


def test_not_without_the_consent(convert):
    notes, printed, info, asked = convert(store.NO_CONSENT, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F4"] and asked.melody == []
    assert "no second opinion on the note pitches: there is no consent" in printed
    assert "not applied, there is no consent" in info and "credits" not in info


@pytest.mark.parametrize("problem", [RuntimeError("CUDA error"), store.StoreError("a checksum is wrong"), []])
def test_a_failure_keeps_the_pitches(convert, problem):
    notes, printed, info, _ = convert(store.READY, melody=problem, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F4"]
    assert "SheetSage2 could not be used:" in printed and "the note pitches stay as they are" in printed
    assert "SheetSage2: not applied, SheetSage2 could not be used\n" in info and "credits" not in info


@pytest.mark.parametrize("melody", [[[0.0, 0.3]], [[0.0, 0.3, 60, 1]], [[float("nan"), 0.3, 60]], [[0.0, 1e300, 60]]])
def test_a_failure_while_it_is_applied_keeps_the_pitches(convert, melody):
    notes, printed, info, _ = convert(store.READY, melody=melody, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F4"]
    assert "second opinion on the note pitches failed" in printed and "stay as they are" in printed
    assert "SheetSage2: not applied, it failed (" in info and "credits" not in info


def test_a_failure_half_way_takes_the_moved_notes_back(convert):
    def half(segments, measured, melody):
        segments[0].note = "A7"
        raise MemoryError("745 GiB")

    with patch("modules.note_models.second_pitch.apply_second_pitch", side_effect=half):
        notes, _, info, _ = convert(store.READY, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F4"] and "not applied, it failed (MemoryError)" in info


def test_not_when_the_segmentation_model_found_nothing(convert):
    _, _, info, asked = convert(store.READY, segmentation_model=MODEL_FILE, segment_fails=True)
    assert asked.melody == [] and "SheetSage2" not in info


def test_not_after_the_refit(convert):
    with patch("modules.Refinement.ptakf_refit.refit_notes_ptakf", side_effect=lambda segments, **kwargs: list(segments)):
        _, printed, info, asked = convert(store.READY, segmentation_model=MODEL_FILE, ptakf_refit=True)
    assert asked.melody == []
    assert "no second opinion on the note pitches: the notes are refit" in printed


# ── Source of the notes ──────────────────────────────────────────────────


def test_without_an_own_model_the_notes_are_those_of_the_melody(convert):
    notes, printed, info, asked = convert(store.READY)
    assert len(asked.melody) == 1  # no second opinion of the model on itself
    assert asked.segment[0]["melody"] == MELODY and asked.segment[0]["model_path"] is None
    assert notes == ["C4", "F4"] and "Notes from SheetSage2" in printed
    assert "  Segmentation model:       SheetSage2 (applied)\n" in info
    assert info.count("Note model credits:") == 2
    assert "Second pitch" not in info


@pytest.mark.parametrize("then", [store.MISSING, store.NO_CONSENT])
@pytest.mark.parametrize("settings", [{}, {"segmentation_model": MODEL_FILE, "note_model": "sheetsage2"}])
def test_the_source_stays_what_it_was_when_the_model_is_deleted_meanwhile(convert, then, settings):
    _, printed, info, asked = convert(store.READY, then=then, pitch_context_model=MODEL_FILE,
                                      pitch_context_asked=True, chart_confidence_model=MODEL_FILE, **settings)
    assert asked.order == ["melody"]  # no pitch context, no second opinion on its own notes
    assert "  Segmentation model:       SheetSage2 (applied)\n" in info
    assert info.count("Note model credits:") == 2
    assert "not estimated - it rates the notes of a segmentation model, these are from SheetSage2" in info
    assert "is not downloaded" not in printed + info


def test_the_credits_of_a_second_opinion_stay_when_the_model_is_deleted_meanwhile(convert):
    notes, _, info, _ = convert(store.READY, then=store.MISSING, segmentation_model=MODEL_FILE)
    assert notes == ["C4", "F#4"] and info.count("Note model credits:") == 2
    assert f"  Segmentation model:       {Path(MODEL_FILE).name} (applied)\n" in info


def test_a_model_that_comes_meanwhile_does_not_change_the_source(convert, monkeypatch):
    states = iter([store.MISSING])
    monkeypatch.setattr(us, "print_support", lambda: None)
    choose = us.note_model_choice.choose

    def once(*args):
        next(states)  # (asked a second time, this ends the test)
        return choose(*args)
    monkeypatch.setattr(us.note_model_choice, "choose", once)
    _, _, info, _ = convert(store.MISSING)
    assert "  Segmentation model:       (none)\n" in info


def test_the_pitch_context_does_not_run_on_its_notes(convert):
    _, printed, info, asked = convert(store.READY, note_model="sheetsage2", segmentation_model=MODEL_FILE,
                                      pitch_context_model=MODEL_FILE, pitch_context_asked=True)
    assert asked.order == ["melody"]
    assert "pitch context not applied: SheetSage2 writes the pitches of a chart by itself" in printed
    assert "  Note model:               sheetsage2\n" in info


def test_a_failure_as_the_source_keeps_the_word_based_notes(convert):
    _, printed, info, asked = convert(store.READY, melody=RuntimeError("x"))
    assert asked.segment == [] and "the conversion keeps the notes it has" in printed
    assert "SheetSage2 (not applied (notes made without it were kept))" in info and "credits" not in info


def test_none_uses_no_model(convert):
    _, printed, info, asked = convert(store.READY, note_model="none", segmentation_model=MODEL_FILE,
                                      segmentation_model_repo="a/b")
    assert asked.segment == asked.melody == []
    assert "  Segmentation model:       (none)\n" in info


def test_an_unavailable_choice_is_told_and_auto_goes_on(convert):
    notes, printed, info, asked = convert(store.MISSING, note_model="sheetsage2", segmentation_model=MODEL_FILE)
    assert "SheetSage2 is not downloaded - the notes come from the segmentation model file" in printed
    assert asked.segment[0]["model_path"] == MODEL_FILE
    assert "  Note model:               sheetsage2 (SheetSage2 is not downloaded)\n" in info


def test_the_repository_can_be_chosen_over_the_file(convert):
    with patch("modules.Segmentation.model_source.fetch_model", return_value="fetched.pt"):
        _, _, info, asked = convert(note_model="repository", segmentation_model=MODEL_FILE,
                                    segmentation_model_repo="a/b", pitch_context="off")
    assert asked.segment[0]["model_path"] == "fetched.pt"
    assert "  Segmentation model:       repository a/b (applied)\n" in info


# ── Command line ─────────────────────────────────────────────────────────


@pytest.fixture
def cli():
    def call(*args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                us.init_settings(list(args))
                code = None
            except SystemExit as e:
                code = e.code or 0
        return code, out.getvalue()
    yield call
    us.init_settings(["-i", "test.mp3"])


def test_options_and_defaults(cli):
    cli("-i", "a.mp3")
    assert (us.settings.note_model, us.settings.second_pitch) == ("auto", True)
    cli("-i", "a.mp3", "--note_model", "SheetSage2", "--disable_second_pitch")
    assert (us.settings.note_model, us.settings.second_pitch) == ("sheetsage2", False)
    code, printed = cli("-i", "a.mp3", "--note_model", "best")
    assert code == 1 and "auto, own, repository, sheetsage2, none" in printed


def test_a_download_needs_the_exact_name_of_the_licence(cli, monkeypatch):
    downloads = []
    monkeypatch.setattr(store, "download", lambda progress: downloads.append(progress(entry.TOTAL_BYTES)))
    for args in ((), ("--accept_note_model_license", "yes"), ("--accept_note_model_license", "cc by-nc 4.0")):
        code, printed = cli("--download_note_model", *args)
        assert code == 1 and downloads == [] and not store.has_consent()
        assert entry.CONSENT in printed and all(part.url in printed for part in entry.PARTS)
    code, printed = cli("--download_note_model", "--accept_note_model_license", "CC BY-NC 4.0")
    assert code == 0 and len(downloads) == 1 and store.has_consent() and "100 %" in printed
    assert cli("--download_note_model")[0] == 0 and len(downloads) == 2  # agreed to already


def test_a_consent_that_cannot_be_saved_starts_no_download(cli, monkeypatch):
    def fails(path, data):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(store, "_write_json", fails)
    monkeypatch.setattr(store, "download", lambda progress: pytest.fail("no consent"))
    code, printed = cli("--download_note_model", "--accept_note_model_license", "CC BY-NC 4.0")
    assert code == 1 and "could not be saved" in printed and "Permission denied" in printed


def test_the_licence_option_alone_is_an_error_and_no_consent(cli):
    code, printed = cli("-i", "a.mp3", "--accept_note_model_license", "CC BY-NC 4.0")
    assert code == 1 and "--download_note_model" in printed and not store.has_consent()


def test_a_failed_download_and_the_removal(cli, monkeypatch):
    store.give_consent()

    def fails(progress):
        raise store.StoreError("the disk is full")
    monkeypatch.setattr(store, "download", fails)
    code, printed = cli("--download_note_model")
    assert code == 1 and "the disk is full" in printed
    store.model_dir().mkdir(parents=True)
    code, _ = cli("--remove_note_model")
    assert code == 0 and store.state() == store.MISSING


OPTIONS = ("--note_model ", "--disable_second_pitch ", "--download_note_model ", "--accept_note_model_license ",
           "--remove_note_model ")


def test_help_readme_and_docs(capsys):
    us.print_help()
    text, readme = capsys.readouterr().out, (REPO / "README.md").read_text(encoding="utf-8")
    start, end = text.index(f"    {OPTIONS[0]}"), text.index("    --segmentation_model_token")
    assert text[start:end] in readme and all(f"    {option}" in text[start:end] for option in OPTIONS)
    assert "#### Downloadable Note Model (`--note_model`)" in readme
    assert "(#downloadable-note-model---note_model)" in readme and "docs/note-models.md" in readme
    doc = (REPO / "docs" / "note-models.md").read_text(encoding="utf-8")
    for part in entry.PARTS:
        assert part.url in doc and part.url in readme


def test_the_package_the_model_imports_is_a_dependency():
    assert '"mir_eval"' in (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "mir-eval"' in (REPO / "uv.lock").read_text(encoding="utf-8")
