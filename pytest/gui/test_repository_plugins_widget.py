"""Tests for what a model repository serves besides the segmentation model,
from the settings to the conversion: the pitch context model and the plugins.

ConversionSettingsForm widget -> collect_config() -> UltraSingerRunner.build_args()
/ build_env() -> UltraSinger.py CLI option parsing (init_settings) -> the
steps of the conversion. Nothing is downloaded: the fetch functions are replaced.
"""

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import src.UltraSinger as us
from src.gui import queue_file
from src.gui.config import _DEFAULTS
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.ultrasinger_runner import MODEL_TOKEN_ENV, UltraSingerRunner
from src.UltraSinger import init_settings

_app = QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _settings_as_new():
    """The tests set options on the settings all tests share: none stays for a later test."""
    yield
    init_settings(["-i", "test.mp3"])


def _cli(args):
    return init_settings(args[args.index("-i"):] if "-i" in args else ["-i", "test.mp3"] + args)


class TestCliOptions(unittest.TestCase):
    def test_defaults(self):
        settings = init_settings(["-i", "test.mp3"])
        self.assertFalse(settings.repository_plugins)
        self.assertIsNone(settings.pitch_context_model_repo)

    def test_options(self):
        settings = init_settings(["-i", "test.mp3", "--segmentation_model_repo", "owner/repo",
                                  "--repository_plugins", "--pitch_context_model_repo", "owner/repo/pc/v3.npz"])
        self.assertTrue(settings.repository_plugins)
        self.assertEqual(settings.pitch_context_model_repo, "owner/repo/pc/v3.npz")
        self.assertEqual(settings.segmentation_model_repo, "owner/repo")
        # (the next run starts from the defaults: no option stays on the shared settings)
        settings = init_settings(["-i", "test.mp3"])
        self.assertEqual((settings.repository_plugins, settings.segmentation_model_repo,
                          settings.pitch_context_model_repo), (False, None, None))
        self.assertIs(settings, us.settings)

    def test_the_help_names_the_options_and_warns(self):
        from modules import common_print

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            common_print.print_help()
        text = out.getvalue()
        for option in ("--repository_plugins", "--pitch_context_model_repo"):
            self.assertIn(option, text)
        self.assertIn("Only use this", text)
        self.assertIn("with a repository that you control", text)


class TestRepositoryPluginsSetting(unittest.TestCase):
    def test_off_by_default(self):
        self.assertIs(_DEFAULTS["repository_plugins"], False)
        form = ConversionSettingsForm({})
        self.assertFalse(form._repository_plugins.isChecked())
        config = form.collect_config()
        self.assertIs(config["repository_plugins"], False)
        self.assertNotIn("--repository_plugins", UltraSingerRunner().build_args(config, "test.mp3"))

    def test_round_trip(self):
        form = ConversionSettingsForm({"segmentation_model_repo": "owner/repo", "repository_plugins": True,
                                       "segmentation_model_token": "tok"})
        self.assertTrue(form._repository_plugins.isChecked())
        config = form.collect_config()
        self.assertIs(config["repository_plugins"], True)
        runner = UltraSingerRunner()
        args = runner.build_args(config, "test.mp3")
        settings = _cli(args)
        self.assertTrue(settings.repository_plugins)
        self.assertEqual(settings.segmentation_model_repo, "owner/repo")
        self.assertNotIn("tok", args)
        self.assertEqual(runner.build_env(config), {MODEL_TOKEN_ENV: "tok"})

    def test_nothing_without_a_repository(self):
        config = ConversionSettingsForm({"repository_plugins": True, "segmentation_model_token": "tok"}).collect_config()
        runner = UltraSingerRunner()
        args = runner.build_args(config, "test.mp3")
        self.assertNotIn("--repository_plugins", args)
        self.assertNotIn("--segmentation_model_repo", args)
        self.assertEqual(runner.build_env(config), {})

    def test_with_a_local_segmentation_model_the_repository_still_serves_the_plugins(self):
        config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                  "segmentation_model_token": "tok", "repository_plugins": True}
        runner = UltraSingerRunner()
        args = runner.build_args(config, "test.mp3")
        self.assertEqual(args[args.index("--segmentation_model") + 1], "m.pt")
        self.assertEqual(args[args.index("--segmentation_model_repo") + 1], "owner/repo")
        self.assertIn("--repository_plugins", args)
        self.assertEqual(runner.build_env(config), {MODEL_TOKEN_ENV: "tok"})

    def test_the_tooltip_warns(self):
        from PySide6.QtWidgets import QWidget

        form = ConversionSettingsForm({})
        tips = " ".join(widget.toolTip() for widget in form.findChildren(QWidget))
        self.assertIn("Only switch this on for a repository that you control", tips)
        self.assertIn("name.lyrics.py", tips)

    def test_a_setting_of_a_song_that_an_imported_file_does_not_switch_on(self):
        self.assertIn("repository_plugins", queue_file.PER_SONG_SETTINGS)
        self.assertIn("repository_plugins", queue_file._NOT_IMPORTED)
        self.assertEqual(queue_file._checked_setting("repository_plugins", True, imported=False), (True, None))
        value, why = queue_file._checked_setting("repository_plugins", True, imported=True)
        self.assertIsNone(value)
        self.assertIn("not imported", why)


class TestPitchContextModelOfTheRepository(unittest.TestCase):
    def test_the_repository_is_passed_for_the_model(self):
        config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                  "segmentation_model_token": "tok", "pitch_context": "balanced", "pitch_context_model": ""}
        runner = UltraSingerRunner()
        args = runner.build_args(config, "test.mp3")
        settings = _cli(args)
        self.assertEqual((settings.segmentation_model, settings.segmentation_model_repo, settings.pitch_context,
                          settings.pitch_context_model), ("m.pt", "owner/repo", "balanced", None))
        self.assertNotIn("--repository_plugins", args)
        self.assertEqual(runner.build_env(config), {MODEL_TOKEN_ENV: "tok"})

    def test_not_for_a_local_model_file_or_a_step_that_is_off(self):
        runner = UltraSingerRunner()
        for more in ({"pitch_context": "balanced", "pitch_context_model": "D:/Models/pc.npz"},
                     {"pitch_context": "off", "pitch_context_model": ""}):
            # (the chart confidence and the singing aligner are off: their models would come
            # from the repository as well)
            config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                      "segmentation_model_token": "tok", "disable_chart_confidence": True,
                      "disable_singing_aligner": True, **more}
            with self.subTest(more=more):
                self.assertNotIn("--segmentation_model_repo", runner.build_args(config, "test.mp3"))
                self.assertEqual(runner.build_env(config), {})

    def test_the_settings_as_they_were_before(self):
        # a repository for the segmentation model and a local pitch context model file, the step off
        config = ConversionSettingsForm({"segmentation_model_repo": "MyAccount/my-models",
                                         "pitch_context": "off",
                                         "pitch_context_model": "D:/Models/pitch_context.npz"}).collect_config()
        args = UltraSingerRunner().build_args(config, "test.mp3")
        self.assertEqual(args[args.index("--segmentation_model_repo") + 1], "MyAccount/my-models")
        self.assertEqual(args[args.index("--pitch_context") + 1], "off")
        for option in ("--repository_plugins", "--pitch_context_model",
                       "--pitch_context_model_repo", "--segmentation_model_token"):
            self.assertNotIn(option, args)
        self.assertEqual(UltraSingerRunner().build_env(config), {})
        # with the step on, the local file is the model
        config["pitch_context"] = "strong"
        settings = _cli(UltraSingerRunner().build_args(config, "test.mp3"))
        self.assertEqual(settings.pitch_context_model, "D:/Models/pitch_context.npz")
        with patch.object(us.settings, "pitch_context_model", settings.pitch_context_model), \
                patch.object(us.settings, "segmentation_model_repo", settings.segmentation_model_repo):
            self.assertIsNone(us._pitch_context_repo_spec())
            self.assertEqual(us._pitch_context_model_name(), "pitch_context.npz")


def _settings(**values):
    stack = contextlib.ExitStack()
    defaults = {"segmentation_model_repo": None, "segmentation_model_token": None, "repository_plugins": False,
                "pitch_context_model": None, "pitch_context_model_repo": None, "pitch_context": "balanced",
                "lyrics_lookup": True, "lyrics_sources_dir": "D:/sources"}
    for name, value in {**defaults, **values}.items():
        stack.enter_context(patch.object(us.settings, name, value))
    return stack


class TestConversionTakesTheModelOfTheRepository(unittest.TestCase):
    @staticmethod
    def _step(fetched, **values):
        """What the pitch context step got as its model file, the calls of the fetch and the output."""
        out = io.StringIO()
        data = SimpleNamespace(midi_segments=[])
        with _settings(**values), contextlib.redirect_stdout(out), \
                patch("modules.Pitcher.pitch_context_source.fetch_pitch_context_model",
                      return_value=fetched) as fetch, \
                patch("modules.Pitcher.pitch_context.correct_note_pitches", return_value="result") as correct, \
                patch.object(us, "_stem_pitch_track", return_value="track"):
            result = us._note_pitches_from_context(data, "lead.wav", "own")
        model = correct.call_args.args[2] if correct.called else None
        return result, model, fetch, out.getvalue()

    def test_the_model_of_the_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            cached = os.path.join(folder, "pitch_context.npz")
            open(cached, "wb").close()
            result, model, fetch, _ = self._step(cached, segmentation_model_repo="owner/repo/models/v2.pt",
                                                 segmentation_model_token="tok")
        self.assertEqual((result, model), ("result", cached))
        fetch.assert_called_once_with("owner/repo", "tok", optional=True)

    def test_a_reference_of_its_own(self):
        _, _, fetch, _ = self._step("cached.npz", segmentation_model_repo="owner/repo",
                                    pitch_context_model_repo="other/models/pc/v3.npz")
        fetch.assert_called_once_with("other/models/pc/v3.npz", None, optional=False)

    def test_a_local_model_file_wins(self):
        result, model, fetch, _ = self._step("cached.npz", segmentation_model_repo="owner/repo",
                                             pitch_context_model="D:/Models/pc.npz")
        self.assertEqual((result, model), ("result", "D:/Models/pc.npz"))
        fetch.assert_not_called()

    def test_without_a_repository_as_before(self):
        result, model, fetch, _ = self._step("cached.npz", pitch_context="strong")
        self.assertEqual((result, model), ("result", None))
        fetch.assert_not_called()

    def test_no_usable_model_and_the_conversion_goes_on(self):
        result, _, _, out = self._step(None, segmentation_model_repo="owner/repo")
        self.assertFalse(result.applied)
        self.assertEqual(out, "")  # (on by default: no message)
        result, model, fetch, out = self._step(None, segmentation_model_repo="owner/repo", pitch_context="strong")
        fetch.assert_called_once()
        self.assertIsNone(model)  # the step did not run
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "no model could be had from the repository owner/repo/pitch_context.npz")
        self.assertIn(f"pitch context not applied: {result.reason}", out)

    def test_a_fetch_that_raises_and_the_conversion_goes_on(self):
        out = io.StringIO()
        with _settings(segmentation_model_repo="owner/repo"), contextlib.redirect_stdout(out), \
                patch("modules.Pitcher.pitch_context_source.fetch_pitch_context_model",
                      side_effect=PermissionError("the cache cannot be read")), \
                patch("modules.Pitcher.pitch_context.correct_note_pitches") as correct:
            result = us._note_pitches_from_context(SimpleNamespace(midi_segments=[]), "lead.wav", "own")
        correct.assert_not_called()
        self.assertFalse(result.applied)
        self.assertEqual(result.reason, "no model could be had from the repository owner/repo/pitch_context.npz")
        self.assertIn("the pitch context model could not be fetched (PermissionError", out.getvalue())

    def test_nothing_is_fetched_for_notes_the_step_is_not_for(self):
        out = io.StringIO()
        with _settings(segmentation_model_repo="owner/repo"), contextlib.redirect_stdout(out), \
                patch("modules.Pitcher.pitch_context_source.fetch_pitch_context_model") as fetch:
            result = us._note_pitches_from_context(SimpleNamespace(midi_segments=[]), "lead.wav", "none")
        self.assertFalse(result.applied)
        fetch.assert_not_called()

    def test_the_name_of_the_model_in_the_messages(self):
        with _settings(segmentation_model_repo="owner/repo/models/v2.pt"):
            self.assertEqual(us._pitch_context_model_name(), "repository owner/repo/pitch_context.npz")
        with _settings(segmentation_model_repo="owner/repo", pitch_context_model_repo="owner/repo/pc/v3.npz"):
            self.assertEqual(us._pitch_context_model_name(), "repository owner/repo/pc/v3.npz")
        with _settings():
            self.assertIsNone(us._pitch_context_model_name())


class TestConversionLoadsThePluginsOfTheRepository(unittest.TestCase):
    DATA = SimpleNamespace(lyrics_file=None, own_lyrics=None,
                           media_info=SimpleNamespace(artist="Artist", title="Song"),
                           process_data_paths=SimpleNamespace(whisper_audio_path="audio.wav"))

    def _lookup(self, data=None, **values):
        """The arguments of the lyrics lookup and the calls of the download of the plugins."""
        with _settings(**values), \
                patch("modules.lyrics_sources.find_song_lyrics", return_value=None) as find, \
                patch.object(us, "audio_length", return_value=200.0), \
                patch("modules.repository_plugins.repository_plugins_folder",
                      return_value="cache/plugins") as plugins:
            us._lookup_lyrics(data or self.DATA)
        return find.call_args.kwargs, plugins

    def test_switched_off_nothing_is_downloaded_or_loaded(self):
        kwargs, plugins = self._lookup(segmentation_model_repo="owner/repo", segmentation_model_token="tok")
        plugins.assert_not_called()
        self.assertNotIn("repository_plugins_dir", kwargs)
        self.assertEqual(kwargs["sources_dir"], "D:/sources")

    def test_switched_off_no_request_is_made(self):
        # (not even with the real download in place)
        with _settings(segmentation_model_repo="owner/repo"), \
                patch("modules.lyrics_sources.find_song_lyrics", return_value=None), \
                patch.object(us, "audio_length", return_value=200.0), \
                patch("urllib.request.urlopen", side_effect=AssertionError("a request")) as urlopen:
            us._lookup_lyrics(self.DATA)
            self.assertIsNone(us._repository_plugins_dir())
        urlopen.assert_not_called()

    def test_switched_on(self):
        kwargs, plugins = self._lookup(segmentation_model_repo="owner/repo/models/v2.pt",
                                       segmentation_model_token="tok", repository_plugins=True)
        plugins.assert_called_once_with("owner/repo", "tok")
        self.assertEqual(kwargs["repository_plugins_dir"], "cache/plugins")
        self.assertEqual(kwargs["sources_dir"], "D:/sources")  # the local folder is asked all the same

    def test_switched_on_without_a_repository(self):
        kwargs, plugins = self._lookup(repository_plugins=True)
        plugins.assert_not_called()
        self.assertNotIn("repository_plugins_dir", kwargs)

    def test_never_from_the_repository_of_the_pitch_context_model(self):
        # (it names a model file, which may lie in a repository of someone else)
        kwargs, plugins = self._lookup(pitch_context_model_repo="other/models/pc.npz", repository_plugins=True)
        plugins.assert_not_called()
        self.assertNotIn("repository_plugins_dir", kwargs)
        with _settings(pitch_context_model_repo="other/models/pc.npz", repository_plugins=True):
            self.assertIsNone(us._model_repository())
            self.assertIsNone(us._repository_plugins_dir())
        _, plugins = self._lookup(segmentation_model_repo="owner/repo", repository_plugins=True,
                                  pitch_context_model_repo="other/models/pc.npz")
        plugins.assert_called_once_with("owner/repo", None)

    def test_not_downloaded_when_no_lyrics_are_looked_up(self):
        _, plugins = self._lookup(segmentation_model_repo="owner/repo", repository_plugins=True,
                                  lyrics_lookup=False)
        plugins.assert_not_called()
        own = SimpleNamespace(**{**vars(self.DATA), "own_lyrics": object()})
        _, plugins = self._lookup(data=own, segmentation_model_repo="owner/repo", repository_plugins=True)
        plugins.assert_not_called()

    def test_a_sync_that_raises_and_the_lookup_goes_on(self):
        out = io.StringIO()
        with _settings(segmentation_model_repo="owner/repo", repository_plugins=True), \
                patch("modules.lyrics_sources.find_song_lyrics", return_value="lyrics") as find, \
                patch.object(us, "audio_length", return_value=200.0), contextlib.redirect_stdout(out), \
                patch("modules.repository_plugins.repository_plugins_folder",
                      side_effect=PermissionError("the cache folder cannot be written")):
            self.assertEqual(us._lookup_lyrics(self.DATA), "lyrics")
        find.assert_called_once()
        self.assertNotIn("repository_plugins_dir", find.call_args.kwargs)
        self.assertEqual(find.call_args.kwargs["sources_dir"], "D:/sources")
        self.assertIn("the plugins of the repository are not used (PermissionError", out.getvalue())

    def test_not_downloaded_for_a_song_without_artist_or_title(self):
        # (such a song is not looked up: find_song_lyrics has nothing to ask the plugins)
        for artist, title in (("", "Song"), ("Artist", ""), ("  ", "Song"), ("Artist", " \t"), (None, "Song"),
                              ("Artist", None)):
            data = SimpleNamespace(**{**vars(self.DATA), "media_info": SimpleNamespace(artist=artist, title=title)})
            with self.subTest(artist=artist, title=title):
                kwargs, plugins = self._lookup(data=data, segmentation_model_repo="owner/repo",
                                               repository_plugins=True)
                plugins.assert_not_called()
                self.assertNotIn("repository_plugins_dir", kwargs)

    def test_no_plugins_folder_and_the_lookup_goes_on(self):
        with _settings(segmentation_model_repo="owner/repo", repository_plugins=True), \
                patch("modules.lyrics_sources.find_song_lyrics", return_value=None) as find, \
                patch.object(us, "audio_length", return_value=200.0), \
                patch("modules.repository_plugins.repository_plugins_folder", return_value=None):
            us._lookup_lyrics(self.DATA)
        self.assertNotIn("repository_plugins_dir", find.call_args.kwargs)


class TestSettingsInfo(unittest.TestCase):
    @staticmethod
    def _info(**values):
        with tempfile.TemporaryDirectory() as folder, _settings(**values), \
                contextlib.redirect_stdout(io.StringIO()):
            us._write_settings_info_file(folder, None, None)
            with open(os.path.join(folder, "ultrasinger_parameter.info"), encoding="utf-8") as f:
                return f.read()

    def test_the_plugins(self):
        self.assertIn("  Repository plugins:       off\n", self._info(segmentation_model_repo="owner/repo"))
        self.assertIn("  Repository plugins:       owner/repo\n",
                      self._info(segmentation_model_repo="owner/repo/models/v2.pt", repository_plugins=True))
        self.assertIn("  Repository plugins:       no repository set\n", self._info(repository_plugins=True))
        self.assertIn("  Repository plugins:       no repository set\n",
                      self._info(repository_plugins=True, pitch_context_model_repo="other/models/pc.npz"))

    def test_the_pitch_context_model_of_the_repository(self):
        info = self._info(segmentation_model_repo="owner/repo", pitch_context="strong")
        self.assertIn("  Pitch context:            strong (repository owner/repo/pitch_context.npz): ", info)
