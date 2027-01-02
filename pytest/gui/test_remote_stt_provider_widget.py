"""Round-trip tests for the remote speech-to-text provider (OpenAI-compatible endpoint or a
hosted multimodal model) and the places a setting has to be in.

ConversionSettingsForm widgets -> collect_config() -> UltraSingerRunner.build_args()
-> UltraSinger.py CLI option parsing (init_settings) -> Settings fields; then the
help text, the README, the design doc, the settings info file and the queue file lists.
"""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import src.UltraSinger as us
from modules.Speech_Recognition.remote_stt import PROVIDERS
from src.gui import queue_file
from src.gui.config import _DEFAULTS, _is_secret_key
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.ultrasinger_runner import UltraSingerRunner, redact_secrets
from src.Settings import Settings
from src.UltraSinger import arg_options, init_settings

_app = QApplication.instance() or QApplication([])

REPO = Path(__file__).resolve().parents[2]


def _cli(args: list[str]) -> list[str]:
    return args[args.index("-i"):] if "-i" in args else ["-i", "test.mp3"] + args


class TestRemoteSttProviderSetting(unittest.TestCase):

    def tearDown(self):
        init_settings(["-i", "test.mp3"])  # reset the shared settings

    def _round_trip(self, config: dict):
        config = ConversionSettingsForm(config).collect_config()
        args = UltraSingerRunner().build_args(config, "test.mp3")
        settings = init_settings(_cli(args))
        return config, args, (settings.remote_stt, settings.remote_stt_provider, settings.remote_stt_gemini_model)

    def test_the_hosted_model_is_the_default_provider_and_remote_stt_stays_off(self):
        self.assertEqual((_DEFAULTS["remote_stt"], _DEFAULTS["remote_stt_provider"],
                          _DEFAULTS["remote_stt_gemini_model"]), (False, "gemini", "gemini-flash-latest"))
        self.assertEqual((Settings().remote_stt, Settings().remote_stt_provider, Settings().remote_stt_gemini_model),
                         (False, "gemini", "gemini-flash-latest"))
        self.assertEqual(PROVIDERS[0], Settings().remote_stt_provider)
        config, args, settings = self._round_trip(dict(_DEFAULTS, remote_stt=True))
        self.assertEqual(args[args.index("--remote_stt_provider") + 1], "gemini")
        self.assertEqual(settings, (True, "gemini", "gemini-flash-latest"))

    def test_the_openai_compatible_provider_is_always_named(self):
        """The command line's default is the hosted model: the endpoint has to be named."""
        config, args, settings = self._round_trip(dict(_DEFAULTS, remote_stt=True,
                                                       remote_stt_provider="openai-compatible"))
        self.assertEqual(config["remote_stt_provider"], "openai-compatible")
        self.assertEqual(args[args.index("--remote_stt_provider") + 1], "openai-compatible")
        self.assertNotIn("--remote_stt_gemini_model", args)
        self.assertEqual(settings, (True, "openai-compatible", "gemini-flash-latest"))

    def test_the_multimodal_provider_round_trips(self):
        config, args, settings = self._round_trip({"remote_stt": True, "remote_stt_provider": "gemini",
                                                   "remote_stt_gemini_model": "  gemini-2.5-flash "})
        self.assertEqual((config["remote_stt_provider"], config["remote_stt_gemini_model"]),
                         ("gemini", "gemini-2.5-flash"))
        self.assertEqual(args[args.index("--remote_stt_provider") + 1], "gemini")
        self.assertEqual(args[args.index("--remote_stt_gemini_model") + 1], "gemini-2.5-flash")
        self.assertEqual(settings, (True, "gemini", "gemini-2.5-flash"))

    def test_nothing_is_passed_without_remote_stt(self):
        config, args, settings = self._round_trip({"remote_stt": False, "remote_stt_provider": "gemini"})
        self.assertNotIn("--remote_stt_provider", args)
        self.assertEqual(settings[:2], (False, "gemini"))

    def test_only_the_key_of_the_chosen_provider_goes_into_the_environment(self):
        keys = {"remote_stt_api_key": "openai-key", "remote_stt_gemini_api_key": "gemini-key"}
        runner = UltraSingerRunner()
        config = {"remote_stt": True, "remote_stt_provider": "gemini", **keys}
        self.assertFalse({"openai-key", "gemini-key"} & set(runner.build_args(config, "test.mp3")))
        self.assertEqual(runner.build_env(config).get("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY"), "gemini-key")
        self.assertNotIn("ULTRASINGER_REMOTE_STT_API_KEY", runner.build_env(config))
        config = {"remote_stt": True, "remote_stt_provider": "openai-compatible", **keys}
        self.assertEqual(runner.build_env(config).get("ULTRASINGER_REMOTE_STT_API_KEY"), "openai-key")
        self.assertNotIn("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", runner.build_env(config))
        # a stored key of the other provider is never used for this one
        config = {"remote_stt": True, "remote_stt_provider": "gemini", "remote_stt_api_key": "openai-key"}
        self.assertEqual(runner.build_env(config), {})
        # a config without the provider is one of the default provider (load_config gives an
        # older config that had remote speech-to-text on the OpenAI-compatible endpoint)
        self.assertEqual(runner.build_env({"remote_stt": True, "remote_stt_api_key": "openai-key"}), {})
        self.assertEqual(redact_secrets(["--remote_stt_gemini_api_key", "gemini-key"]),
                         ["--remote_stt_gemini_api_key", "***"])

    def test_the_keys_are_secrets(self):
        for key in ("remote_stt_api_key", "remote_stt_gemini_api_key"):
            with self.subTest(key=key):
                self.assertTrue(_is_secret_key(key))
                self.assertIn(key, _DEFAULTS)
                self.assertNotIn(key, queue_file.PER_SONG_SETTINGS)
                kept, why = queue_file._checked_setting(key, "a-key", imported=True)
                self.assertIsNone(kept)
                self.assertIn("never kept in a queue file", why)
        self.assertFalse(_is_secret_key("remote_stt_provider"))

    def test_the_key_field_shows_the_key_of_the_chosen_provider(self):
        form = ConversionSettingsForm({"remote_stt": True, "remote_stt_provider": "openai-compatible",
                                       "remote_stt_api_key": "openai-key",
                                       "remote_stt_gemini_api_key": "gemini-key"})
        self.assertEqual(form._remote_stt_api_key.text(), "openai-key")
        form._set_remote_stt_provider("gemini")
        self.assertEqual(form._remote_stt_api_key.text(), "gemini-key")
        form._remote_stt_api_key.setText("new-gemini-key")
        form._set_remote_stt_provider("openai-compatible")
        self.assertEqual(form._remote_stt_api_key.text(), "openai-key")
        form._remote_stt_api_key.setText("new-openai-key")
        config = form.collect_config()
        self.assertEqual((config["remote_stt_api_key"], config["remote_stt_gemini_api_key"]),
                         ("new-openai-key", "new-gemini-key"))
        # a form opened on the multimodal provider
        form = ConversionSettingsForm({"remote_stt_provider": "gemini", "remote_stt_api_key": "openai-key"})
        self.assertEqual(form._remote_stt_api_key.text(), "")
        form._remote_stt_api_key.setText("gemini-key")
        config = form.collect_config()
        self.assertEqual((config["remote_stt_api_key"], config["remote_stt_gemini_api_key"]),
                         ("openai-key", "gemini-key"))

    def test_the_choices_are_those_of_the_conversion(self):
        combo = ConversionSettingsForm({})._remote_stt_provider
        self.assertEqual(tuple(combo.itemData(i) for i in range(combo.count())), PROVIDERS)

    def test_a_value_the_setting_does_not_offer_is_the_default(self):
        for value in ("other", "", None, 3):
            with self.subTest(value=value):
                config = ConversionSettingsForm({"remote_stt_provider": value}).collect_config()
                self.assertEqual(config["remote_stt_provider"], "gemini")
                # the runner takes it for the default too (remote_stt_provider_choice): the
                # provider it names and the key it sends are those the settings show
                config = {"remote_stt": True, "remote_stt_provider": value,
                          "remote_stt_api_key": "openai-key", "remote_stt_gemini_api_key": "gemini-key"}
                args = UltraSingerRunner().build_args(config, "test.mp3")
                self.assertEqual(args[args.index("--remote_stt_provider") + 1], "gemini")
                self.assertEqual(UltraSingerRunner().build_env(config),
                                 {"ULTRASINGER_REMOTE_STT_GEMINI_API_KEY": "gemini-key"})

    def test_fields_of_the_other_provider_are_disabled(self):
        form = ConversionSettingsForm({"remote_stt": True, "remote_stt_provider": "gemini"})
        self.assertTrue(form._remote_stt_gemini_model.isEnabled())
        self.assertFalse(form._remote_stt_api_base_url.isEnabled())
        self.assertFalse(form._remote_stt_model.isEnabled())
        self.assertFalse(form._remote_stt_model_fetch_btn.isEnabled())
        self.assertTrue(form._remote_stt_api_key.isEnabled())
        form._set_remote_stt_provider("openai-compatible")
        self.assertFalse(form._remote_stt_gemini_model.isEnabled())
        self.assertTrue(form._remote_stt_api_base_url.isEnabled())
        self.assertTrue(form._remote_stt_model_fetch_btn.isEnabled())
        form._remote_stt.setChecked(False)
        self.assertFalse(form._remote_stt_provider.isEnabled())

    def test_tooltip_has_the_privacy_note(self):
        tip = ConversionSettingsForm({})._remote_stt_provider.toolTip()
        self.assertIn("audio leaves", tip)
        self.assertIn("local transcription still", tip)

    def test_in_the_settings_of_one_song_too(self):
        config = ConversionSettingsForm({"remote_stt_provider": "gemini"}, per_song=True).collect_config()
        self.assertEqual(config["remote_stt_provider"], "gemini")


class TestRemoteSttProviderQueueFile(unittest.TestCase):

    def test_kept_in_the_saved_queue_but_not_imported(self):
        for key, value in (("remote_stt_provider", "gemini"), ("remote_stt_gemini_model", "gemini-flash-latest")):
            with self.subTest(key=key):
                self.assertIn(key, queue_file.PER_SONG_SETTINGS)
                self.assertEqual(queue_file._checked_setting(key, value, imported=False), (value, None))
                kept, why = queue_file._checked_setting(key, value, imported=True)
                self.assertIsNone(kept)
                self.assertIn("not imported", why)


class TestRemoteSttProviderCommandLine(unittest.TestCase):

    def tearDown(self):
        init_settings(["-i", "test.mp3"])  # reset the shared settings

    def test_options(self):
        long_options, _ = arg_options()
        self.assertIn("remote_stt_provider=", long_options)
        self.assertIn("remote_stt_gemini_model=", long_options)
        settings = init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_provider", "Gemini",
                                  "--remote_stt_gemini_model", "gemini-2.5-flash"])
        self.assertEqual((settings.remote_stt_provider, settings.remote_stt_gemini_model),
                         ("gemini", "gemini-2.5-flash"))
        # no option of an earlier run carries over
        settings = init_settings(["-i", "test.mp3"])
        self.assertEqual(settings.remote_stt_provider, "gemini")
        settings = init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_provider", "openai-compatible"])
        self.assertEqual(settings.remote_stt_provider, "openai-compatible")

    def test_its_own_key_option(self):
        self.assertIn("remote_stt_gemini_api_key=", arg_options()[0])
        settings = init_settings(["-i", "test.mp3", "--remote_stt_gemini_api_key", "gemini-key"])
        self.assertEqual((settings.remote_stt_gemini_api_key, settings.remote_stt_api_key), ("gemini-key", None))

    def test_an_invalid_model_id_is_an_error(self):
        for model in ("../files", "a/b", "x?key=1"):
            with self.subTest(model=model):
                out = io.StringIO()
                with self.assertRaises(SystemExit) as stop, contextlib.redirect_stdout(out):
                    init_settings(["-i", "test.mp3", "--remote_stt_gemini_model", model])
                self.assertEqual(stop.exception.code, 1)
                self.assertIn("is no model id for --remote_stt_gemini_model", out.getvalue())
        settings = init_settings(["-i", "test.mp3", "--remote_stt_gemini_model", "models/gemini-2.5-flash"])
        self.assertEqual(settings.remote_stt_gemini_model, "gemini-2.5-flash")
        settings = init_settings(["-i", "test.mp3", "--remote_stt_gemini_model", ""])
        self.assertEqual(settings.remote_stt_gemini_model, "gemini-flash-latest")

    def test_an_unknown_provider_is_an_error(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stdout(out):
            init_settings(["-i", "test.mp3", "--remote_stt_provider", "other"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("Unknown remote STT provider 'other'", out.getvalue())
        self.assertIn("gemini, openai-compatible", out.getvalue())

    def test_help_readme_and_docs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            us.print_help()
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        for text in (out.getvalue(), readme):
            self.assertIn("--remote_stt_provider        gemini|openai-compatible >> ((default) is gemini)",
                          text)
            self.assertIn("--remote_stt_gemini_model    Model id for --remote_stt_provider gemini >> ((default) is "
                          "gemini-flash-latest)", text)
        self.assertIn("Privacy note: the song's audio (vocals) is uploaded to the provider.", out.getvalue())
        for text in (out.getvalue(), readme):
            self.assertIn("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", text)
            self.assertIn("gemini also on 503", text)
        self.assertIn("The hosted multimodal model (`--remote_stt_provider gemini`, the default)", readme)
        doc = (REPO / "docs" / "remote-stt-design.md").read_text(encoding="utf-8")
        self.assertIn("## 8. A Hosted Multimodal Model as the Provider", doc)


class TestRemoteSttProviderInfoFile(unittest.TestCase):

    def _info(self, provider, **kwargs):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(us.settings, "remote_stt", True), \
                patch.object(us.settings, "remote_stt_provider", provider), \
                contextlib.redirect_stdout(io.StringIO()):
            us._write_settings_info_file(folder, None, None, **kwargs)
            with open(os.path.join(folder, "ultrasinger_parameter.info"), encoding="utf-8") as f:
                return f.read()

    def test_provider_model_and_answer(self):
        info = self._info("gemini", remote_stt_answer="failed")
        self.assertIn("Provider:                 gemini (text only", info)
        self.assertIn("API base URL:             https://generativelanguage.googleapis.com/v1beta", info)
        self.assertIn("Model:                    gemini-flash-latest", info)
        self.assertIn("Used this run:            asked, no usable answer (see the console)", info)
        info = self._info("openai-compatible", remote_stt_answer="answered")
        self.assertIn("Provider:                 openai-compatible\n", info)
        self.assertIn("API base URL:             https://api.groq.com/openai/v1", info)
        self.assertIn("Model:                    whisper-large-v3", info)
        self.assertIn("Used this run:            asked, its answer not used", info)


if __name__ == "__main__":
    unittest.main()
