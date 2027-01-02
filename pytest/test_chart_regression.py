"""The charts UltraSinger writes must stay the same, byte for byte, through changes not meant to change them.

``run()`` converts two synthetic clips (pytest/fixtures/chart_regression/chart_clips.py): the slow
model stages are replaced by their stored results (the cache files of the transcription and the
pitch detection, named as ``transcribe_audio`` and ``pitch_audio`` name them, found through
``cache_override_path``; the separation; the forced alignment of the lyrics; the phoneme model of
the word starts), the lyrics and song databases by stored answers, and nothing goes over the
network. What it writes is compared with the copies in ``pytest/fixtures/chart_regression/expected``.
The cases only cover the path without a note segmentation model (the user's own, a repository's or
the downloadable one): what works on the notes of such a model, as the pitch context and the chart
confidence, does nothing in them.
A change that is meant to change charts rewrites the copies:
``UPDATE_CHART_FIXTURES=1 uv run --extra scoring pytest --import-mode=append pytest/test_chart_regression.py``,
and the diff of the copies is the review of the change."""

import contextlib
import importlib
import io
import json
import os
import re
import shutil
import socket
import sys
from pathlib import Path

import pytest

import src.UltraSinger as us
from modules.lrclib_client import LyricsInfo
from modules.Speech_Recognition import hyphenation, phoneme_word_starts
from modules.musicbrainz_client import SongInfo
from modules.Pitcher.pitched_data import PitchedData
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult
from src.Settings import Settings

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "chart_regression")
sys.path.append(FIXTURES)
import chart_clips as clips  # noqa: E402  (the fixtures folder is no package)

EXPECTED = os.path.join(FIXTURES, "expected")
UPDATE = os.environ.get("UPDATE_CHART_FIXTURES") == "1"
# Not the audio and the pictures: the converter's version decides their bytes, not UltraSinger's
COMPARED = (".txt", ".mid", ".info")
NO_LYRICS, PLAIN_LYRICS, SYNCED_LYRICS = "no lyrics", "plain lyrics", "synced lyrics"
CONTENT_KEY = "fixture"
# Fixed, so a release does not need new copies
APP_VERSION = "0.0.0-test"

# name: (clip, what the lyrics database has, settings that differ from the defaults). The lyrics
# decide the way to the notes: none (the transcription makes the words), plain lyrics, synced lyrics.
CASES = {
    "en_transcription": ("en", NO_LYRICS, {}),
    "en_plain_lyrics": ("en", PLAIN_LYRICS, {}),
    "en_synced_lyrics": ("en", SYNCED_LYRICS, {}),
    "de_transcription": ("de", NO_LYRICS, {}),
    "de_synced_lyrics": ("de", SYNCED_LYRICS, {}),
    "en_syllable_split": ("en", NO_LYRICS, {"syllable_split": True}),
    "en_syllable_split_without_hyphenation": ("en", NO_LYRICS, {"syllable_split": True, "hyphenation": False}),
    "en_rap_notes": ("en", NO_LYRICS, {"unpitched_as_rap": True}),
    "en_other_outputs": ("en", SYNCED_LYRICS, {"create_midi": True, "write_settings_info": True}),
}
# What the log of a run says about the way the notes were made (the stored results must be used, not models)
WAY = {NO_LYRICS: "reusing cached transcribed data", PLAIN_LYRICS: "Plain lyrics pipeline:",
       SYNCED_LYRICS: "Reference-first pipeline:"}


def _stored(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as file:
        return json.load(file)


def _cache_files(cache_folder, clip):
    """The stored results as the cache files ``transcribe_audio``, ``pitch_audio`` and
    ``_stem_pitch_track`` read."""
    us_settings = us.settings
    align_model = us_settings.whisper_align_model.replace("/", "_") if us_settings.whisper_align_model else None
    device = "cpu" if us_settings.force_whisper_cpu else us_settings.pytorch_device
    transcription = (
        f"whisper_{us_settings.whisper_model.value}_{device}_{align_model}_{us_settings.whisper_batch_size}_"
        f"{us_settings.whisper_compute_type}_{us_settings.language or 'sung'}_vad{us_settings.vad_onset}_"
        f"{us_settings.vad_offset}_nst{us_settings.no_speech_threshold}_unmuted_kn{int(us_settings.keep_numbers)}_"
        f"aligned_{CONTENT_KEY}.json")
    pitch = f"{us_settings.pitcher}_{us_settings.ignore_audio}_aligned_{CONTENT_KEY}.json"
    with open(os.path.join(cache_folder, transcription), "w", encoding="utf-8") as file:
        file.write(TranscriptionResult.from_dict(_stored(f"{clip}_transcription.json")).to_json())
    # (the pitch track of the vocal stem is the one of the clip too: the clip is its own stem)
    for name in (pitch, f"swiftf0_separated_{CONTENT_KEY}.json"):
        with open(os.path.join(cache_folder, name), "w", encoding="utf-8") as file:
            file.write(PitchedData.from_dict(_stored(f"{clip}_pitch.json")).to_json())


def _copy(source, target, *args, **kwargs):
    shutil.copyfile(source, target)


def _convert_case(case, tmp_path, monkeypatch):
    """Run ``run()`` for the case; the song folder it wrote."""
    clip, lyrics_kind, values = CASES[case]
    info = clips.CLIPS[clip]
    songs, cache = tmp_path / "songs", tmp_path / "cache"
    songs.mkdir()
    cache.mkdir()
    stems = tmp_path / "stems"
    stems.mkdir()
    audio = tmp_path / f"{info['artist']} - {info['title']}.wav"
    clips.write_clip(clip, str(audio))
    shutil.copyfile(audio, stems / "vocals.wav")
    shutil.copyfile(audio, stems / "no_vocals.wav")

    settings = dict(
        input_file_path=str(audio), output_folder_path=str(songs), cache_override_path=str(cache),
        bpm_override=120.0, APP_VERSION=APP_VERSION, create_plot=False, create_midi=False,
        write_settings_info=False, write_metadata_tags=False, calculate_score=False,
        pytorch_device="cpu", check_synced_lyrics=False, lyrics_sources_dir=str(tmp_path / "no_lyrics_sources"),
        language=None,
    )
    settings.update(values)
    # Settings of its own, so nothing an earlier run set (as the transcriber it used) carries over
    monkeypatch.setattr(us, "settings", Settings())
    for name, value in settings.items():
        monkeypatch.setattr(us.settings, name, value)

    lyrics = _stored(f"{clip}_lyrics.json")
    if lyrics_kind != SYNCED_LYRICS:
        lyrics["synced_lyrics"] = None
    found = LyricsInfo(**lyrics) if lyrics_kind != NO_LYRICS else None

    _cache_files(str(cache), clip)

    def no_model(name):
        def refuse(*args, **kwargs):
            raise AssertionError(f"{name} ran: a stored result was not found under the name the pipeline looks for")
        return refuse

    for name in ("transcribe_with_whisper", "transcribe_with_qwen3", "get_pitch_with_file"):
        monkeypatch.setattr(us, name, no_model(name))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)  # the info file names it

    # The hyphenation dictionaries of pyhyphen are downloaded into the user's folder and not
    # pinned: the table of the clip stands in for them, the splitting code runs as it does
    class Hyphenator:
        def syllables(self, word):
            return clips.syllable_table(clip).get(word, [word])

    monkeypatch.setattr(hyphenation, "language_check", lambda language="en": language)
    monkeypatch.setattr(hyphenation, "__create_hyphenator", lambda lang_region: Hyphenator())
    monkeypatch.setattr(us.conversion_cache, "content_key", lambda path: CONTENT_KEY)
    monkeypatch.setattr(us, "search_musicbrainz",
                        lambda *args, **kwargs: SongInfo(title=info["title"], artist=info["artist"], year="2024",
                                                         genres="Pop"))
    monkeypatch.setattr(us, "separate_vocal_from_audio", lambda *args, **kwargs: str(stems))
    monkeypatch.setattr(us, "denoise_vocal_audio", lambda source, target, **kwargs: shutil.copyfile(source, target))
    monkeypatch.setattr(us, "convert_audio_to_mono_wav", _copy)
    monkeypatch.setattr(us, "mute_no_singing_parts", _copy)
    monkeypatch.setattr(us, "convert_audio_format", _copy)
    monkeypatch.setattr(us, "detect_key_from_audio", lambda path: ("C", "major"))
    monkeypatch.setattr(us, "create_sheet", lambda *args: None)
    monkeypatch.setattr(us, "print_support", lambda: None)
    monkeypatch.setattr("modules.lrclib_client.search_lyrics", lambda *args, **kwargs: found)
    monkeypatch.setattr("modules.Speech_Recognition.Whisper.detect_language_with_confidence",
                        lambda *args, **kwargs: (info["language"], 0.99))
    monkeypatch.setattr("modules.Speech_Recognition.reference_lyrics_aligner.align_lyrics_to_audio",
                        lambda *args, **kwargs: clips.aligned_words(clip))
    # The phoneme model of the word starts: the starts it hears are stored, the notes move as they do.
    # A stored start that is no longer at its word is noted (the step goes on where it fails)
    word_starts = {int(index): (move["word"], move["start"])
                   for index, move in _stored(f"{clip}_word_starts.json").items()}
    misplaced = []

    def earlier_starts(aligner, segments, samples):
        misplaced.extend((word, segments[index].word if index < len(segments) else None)
                         for index, (word, start) in word_starts.items()
                         if index >= len(segments) or segments[index].word.strip() != word)
        return {index: start for index, (word, start) in word_starts.items()}

    monkeypatch.setattr(phoneme_word_starts, "espeak_voice",
                        lambda language: phoneme_word_starts._VOICES.get(language, language))
    monkeypatch.setattr(phoneme_word_starts, "PhonemeAligner", lambda voice, device: None)
    monkeypatch.setattr(phoneme_word_starts, "earlier_starts", earlier_starts)

    # Nothing goes over the network. The pipeline goes on where a step fails, so an attempt is
    # noted (and refused), not only raised
    network = []

    def no_network(*args, **kwargs):
        network.append(args)
        raise OSError("the chart regression test goes over no network")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)

    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        us.run()
    assert not network, f"the run went over the network: {network}"
    assert not misplaced, f"stored word starts are no longer at their words (word, found): {misplaced}"
    assert WAY[lyrics_kind] in log.getvalue(), f"the notes were not made the way of the case: {lyrics_kind}"
    folders = [p for p in songs.iterdir() if p.is_dir()]
    assert len(folders) == 1, folders
    return folders[0]


def _text(name, data):
    """A compared file as it is stored: the text files with Unix line ends (on Windows they are
    written, and may be checked out, with Windows ones)."""
    return data if name.endswith(".mid") else data.replace(b"\r\n", b"\n")


def _written(folder, work_folder):
    """The files of the song folder that are compared: name -> bytes. The info file names
    the folders of the run, the time it was written and the PyTorch build of the computer: the
    test's work folder is written as <work> (the paths below it with /, as on Windows they have
    backslashes), the time as <time>, the build (as 2.11.0+cpu) as <build> (the only three things
    the test does not compare)."""
    written = {name: _text(name, (folder / name).read_bytes())
               for name in sorted(os.listdir(folder)) if name.endswith(COMPARED)}
    written = {name: re.sub(rb"(?m)^Generated: .*$", b"Generated: <time>",
                            data.replace(str(work_folder).encode(), b"<work>")) for name, data in written.items()}
    written = {name: re.sub(rb"(?m)^(  PyTorch build: +).*$", rb"\1<build>", data) for name, data in written.items()}
    return {name: re.sub(rb"<work>[^\n]*", lambda path: path.group().replace(b"\\", b"/"), data)
            for name, data in written.items()}


@pytest.mark.parametrize("case", CASES)
def test_chart_is_unchanged(case, tmp_path, monkeypatch):
    # Without ultrastar-score the refinement is skipped and some charts come out differently
    try:
        importlib.import_module("ultrastar_score")
    except ImportError as error:
        if UPDATE:
            pytest.fail("the copies are only rewritten with the scoring extra (uv run --extra scoring pytest ...): "
                        f"nothing was deleted or rewritten ({error})")
        pytest.skip(f"the charts need the scoring extra (uv sync --extra scoring): {error}")
    written = _written(_convert_case(case, tmp_path, monkeypatch), tmp_path)
    expected = os.path.join(EXPECTED, case)
    assert any(name.endswith(".txt") for name in written), sorted(written)
    if UPDATE:
        shutil.rmtree(expected, ignore_errors=True)
        os.makedirs(expected)
        for name, data in written.items():
            with open(os.path.join(expected, name), "wb") as file:
                file.write(data)
        return
    assert os.path.isdir(expected), f"no stored copies of {case}: UPDATE_CHART_FIXTURES=1 writes them"
    stored = {name: _text(name, Path(expected, name).read_bytes()) for name in sorted(os.listdir(expected))}
    assert sorted(written) == sorted(stored), "the files written differ from the stored copies"
    for name in stored:
        assert written[name] == stored[name], (
            f"{name} differs from its stored copy in {expected} (UPDATE_CHART_FIXTURES=1 rewrites the copies)")


def test_every_stored_copy_is_of_a_case():
    """A case that is renamed or removed takes its copies with it."""
    assert sorted(name for name in os.listdir(EXPECTED) if not name.startswith(".")) == sorted(CASES)


def test_files_written_on_windows_compare_as_the_stored_copies(tmp_path):
    """On Windows the text files are written, and may be checked out, with Windows line ends, and
    the info file's paths below the work folder have backslashes."""
    work, folder = tmp_path / "work", tmp_path / "song"
    folder.mkdir()
    (folder / "Song.txt").write_bytes(b"#TITLE:Song\r\n: 0 4 60 la\r\nE\r\n")
    (folder / "Song.mid").write_bytes(b"MThd\r\n")
    (folder / "ultrasinger_parameter.info").write_bytes(
        b"Generated: 2026-12-07 10:00:00\r\n  Input file: " + str(work).encode() + b"\\songs\\Song.wav\r\n"
        b"  PyTorch build:            2.11.0+cu128\r\n")
    assert _written(folder, work) == {
        "Song.mid": b"MThd\r\n",
        "Song.txt": b"#TITLE:Song\n: 0 4 60 la\nE\n",
        "ultrasinger_parameter.info": b"Generated: <time>\n  Input file: <work>/songs/Song.wav\n"
                                      b"  PyTorch build:            <build>\n",
    }
    assert _text("Song.txt", b"a\r\nb\r\n") == b"a\nb\n"


@pytest.mark.parametrize("clip", clips.CLIPS)
def test_stored_results_are_those_of_the_clip(clip):
    """The JSON files next to ``chart_clips.py`` are what it makes (run it to rewrite them)."""
    for name, data in clips.stored_results(clip).items():
        assert _stored(f"{clip}_{name}.json") == json.loads(json.dumps(data)), f"{clip}_{name}.json is out of date"
