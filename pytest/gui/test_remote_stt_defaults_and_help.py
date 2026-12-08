"""Remote speech-to-text: off by default with the hosted multimodal model
preselected, saved settings keep their provider, and the "?" of its card."""

import contextlib
import io
import json
import os
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import src.UltraSinger as us
from src.gui import config as gui_config
from src.gui.config import _DEFAULTS
from src.gui.settings_tab import REMOTE_STT_HELP, ConversionSettingsForm
from src.gui.widgets.help_button import HelpButton, HelpDialog
from src.gui.widgets.settings_card import SettingsCard
from src.Settings import Settings

_app = QApplication.instance() or QApplication([])


def _load(stored: dict) -> dict:
    gui_config._CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    gui_config._CONFIG_FILE.write_text(json.dumps(stored), encoding="utf-8")
    return gui_config.load_config()


class TestDefaults:
    def test_off_with_the_hosted_model_preselected(self):
        assert _DEFAULTS["remote_stt"] is False
        assert _DEFAULTS["remote_stt_provider"] == "gemini"
        assert _DEFAULTS["remote_stt_gemini_model"] == "gemini-flash-latest"
        assert (Settings.remote_stt, Settings.remote_stt_provider) == (False, "gemini")

    def test_a_new_user_only_switches_it_on_and_enters_the_key(self):
        form = ConversionSettingsForm(dict(_DEFAULTS))
        assert form._remote_stt_provider.currentData() == "gemini"
        assert not form._remote_stt.isChecked()
        form._remote_stt.setChecked(True)
        assert form._remote_stt_api_key.isEnabled()
        form._remote_stt_api_key.setText("the-key")
        config = form.collect_config()
        assert (config["remote_stt"], config["remote_stt_provider"], config["remote_stt_gemini_api_key"]) == (
            True, "gemini", "the-key")

    def test_the_command_line_without_a_provider_uses_the_hosted_model(self, monkeypatch):
        # (a key of the OpenAI-compatible endpoint in the environment would keep that endpoint)
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_API_KEY", raising=False)
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", raising=False)
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt"])
        assert settings.remote_stt_provider == "gemini"
        us.init_settings(["-i", "test.mp3"])  # reset the shared settings


class TestSavedSettings:
    def test_a_saved_provider_wins(self):
        assert _load({"remote_stt": True, "remote_stt_provider": "openai-compatible"})[
            "remote_stt_provider"] == "openai-compatible"
        assert _load({"remote_stt": False, "remote_stt_provider": "openai-compatible"})[
            "remote_stt_provider"] == "openai-compatible"
        assert _load({"remote_stt": True, "remote_stt_provider": "gemini"})["remote_stt_provider"] == "gemini"

    def test_remote_stt_switched_on_before_there_were_providers_keeps_the_endpoint(self):
        assert _load({"remote_stt": True, "remote_stt_model": "whisper-large-v3"})[
            "remote_stt_provider"] == "openai-compatible"

    def test_otherwise_the_new_default(self):
        assert _load({"remote_stt": False})["remote_stt_provider"] == "gemini"
        assert _load({})["remote_stt_provider"] == "gemini"


class TestMissingKey:
    def test_says_which_key_is_missing(self, monkeypatch):
        from modules.ProcessData import MediaInfo, ProcessData
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_API_KEY", raising=False)
        us.init_settings(["-i", "test.mp3", "--remote_stt"])
        process_data = ProcessData()
        process_data.media_info = MediaInfo(title="Title", artist="Artist", language="en")
        process_data.process_data_paths.whisper_audio_path = "x.wav"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result, _ = us._transcribe_remote(process_data, "given")
        assert result is None
        assert "no API key configured for gemini" in out.getvalue()
        assert "--remote_stt_gemini_api_key" in out.getvalue()
        assert "ULTRASINGER_REMOTE_STT_GEMINI_API_KEY" in out.getvalue()
        us.init_settings(["-i", "test.mp3"])  # reset the shared settings


class TestEndpointKeptForItsKey:
    """A command line of before the default changed: --remote_stt with only the key
    of the OpenAI-compatible endpoint goes on with that endpoint, and says so."""

    @pytest.fixture(autouse=True)
    def _no_keys_in_the_environment(self, monkeypatch):
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_API_KEY", raising=False)
        yield
        us.init_settings(["-i", "test.mp3"])  # reset the shared settings

    def _option_line(self) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            us._print_remote_stt_option()
        return out.getvalue()

    def test_only_the_endpoint_key_keeps_the_endpoint(self):
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_api_key", "endpoint-key"])
        assert (settings.remote_stt_provider, settings.remote_stt_provider_kept_for_key) == (
            "openai-compatible", True)
        line = self._option_line()
        assert "Remote speech-to-text enabled (openai-compatible" in line
        assert "only a key of the OpenAI-compatible endpoint is set" in line
        assert "--remote_stt_provider openai-compatible" in line and "--remote_stt_provider gemini" in line

    def test_the_endpoint_key_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("ULTRASINGER_REMOTE_STT_API_KEY", "endpoint-key")
        assert us.init_settings(["-i", "test.mp3", "--remote_stt"]).remote_stt_provider == "openai-compatible"

    def test_a_key_of_the_hosted_model_keeps_the_default(self, monkeypatch):
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_api_key", "endpoint-key",
                                     "--remote_stt_gemini_api_key", "gemini-key"])
        assert (settings.remote_stt_provider, settings.remote_stt_provider_kept_for_key) == ("gemini", False)
        monkeypatch.setenv("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", "gemini-key")
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_api_key", "endpoint-key"])
        assert settings.remote_stt_provider == "gemini"
        assert "only a key" not in self._option_line()

    def test_a_named_provider_is_kept(self):
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_provider", "gemini",
                                     "--remote_stt_api_key", "endpoint-key"])
        assert (settings.remote_stt_provider, settings.remote_stt_provider_given,
                settings.remote_stt_provider_kept_for_key) == ("gemini", True, False)

    def test_without_remote_stt_nothing_changes(self):
        settings = us.init_settings(["-i", "test.mp3", "--remote_stt_api_key", "endpoint-key"])
        assert (settings.remote_stt_provider, settings.remote_stt_provider_kept_for_key) == ("gemini", False)

    def test_the_gui_always_names_the_provider(self):
        from src.gui.ultrasinger_runner import UltraSingerRunner
        config = dict(_DEFAULTS, remote_stt=True, remote_stt_provider="gemini", remote_stt_api_key="endpoint-key")
        args = UltraSingerRunner().build_args(config, "test.mp3")
        settings = us.init_settings(args[args.index("-i"):] + ["--remote_stt_api_key", "endpoint-key"])
        assert (settings.remote_stt_provider, settings.remote_stt_provider_given) == ("gemini", True)


class TestOneProviderRule:
    def test_the_gui_knows_the_providers_of_the_conversion(self):
        from modules.Speech_Recognition.remote_stt import PROVIDERS
        assert gui_config.REMOTE_STT_PROVIDERS == PROVIDERS

    def test_settings_and_conversion_agree_on_any_value(self):
        from src.gui.ultrasinger_runner import UltraSingerRunner
        for value in ("gemini", "openai-compatible", "other", "", None, 3):
            shown = ConversionSettingsForm({"remote_stt_provider": value})._remote_stt_provider.currentData()
            args = UltraSingerRunner().build_args({"remote_stt": True, "remote_stt_provider": value}, "x.mp3")
            assert shown == args[args.index("--remote_stt_provider") + 1] == \
                gui_config.remote_stt_provider_choice(value), value

    def test_load_config_normalizes(self):
        assert _load({"remote_stt_provider": "other"})["remote_stt_provider"] == "gemini"


class TestReadOnlySettings:
    def test_the_help_button_stays_usable(self):
        from PySide6.QtWidgets import QLineEdit
        from src.gui.settings_dialog import ReadOnlySettingsDialog
        dialog = ReadOnlySettingsDialog(dict(_DEFAULTS), [])
        form = dialog.findChild(ConversionSettingsForm)
        assert form._remote_stt_help.isEnabled()
        assert not form._remote_stt.isEnabled()
        assert not form._remote_stt_provider.isEnabled()
        assert all(not edit.isEnabled() for edit in form.findChildren(QLineEdit))


class TestHelpButton:
    def test_at_the_right_of_the_card_title(self):
        form = ConversionSettingsForm(dict(_DEFAULTS))
        button = form._remote_stt_help
        assert isinstance(button, HelpButton)
        assert button.text() == "?"
        card = button.parentWidget()
        while not isinstance(card, SettingsCard):
            card = card.parentWidget()
        assert card._header_row.indexOf(button) == card._header_row.count() - 1
        assert button.toolTip()

    def test_opens_a_read_only_explanation(self):
        form = ConversionSettingsForm(dict(_DEFAULTS))
        shown = []
        with patch.object(HelpDialog, "exec", lambda dialog: shown.append(dialog)):
            form._remote_stt_help.click()
        assert len(shown) == 1
        dialog = shown[0]
        assert dialog.windowTitle() == "Remote Speech-to-Text"
        assert dialog.text() == REMOTE_STT_HELP
        assert dialog._text.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
        assert not dialog._text.textInteractionFlags() & Qt.TextInteractionFlag.TextEditable

    def test_no_window_is_kept_after_it_was_closed(self):
        form = ConversionSettingsForm(dict(_DEFAULTS))
        with patch.object(HelpDialog, "exec", lambda dialog: None), \
                patch.object(HelpDialog, "deleteLater") as deleted:
            form._remote_stt_help.click()
        deleted.assert_called_once_with()

    def test_the_text_says_the_hosted_model_is_the_default_not_always_chosen(self):
        assert "if another provider is shown under" in REMOTE_STT_HELP
        tip = ConversionSettingsForm(dict(_DEFAULTS))._remote_stt.toolTip()
        assert "default provider is the hosted multimodal model" in tip and "if" in tip

    def test_the_explanation(self):
        text = REMOTE_STT_HELP
        for part in ("separated vocal track", "API key", "system keyring", "per use",
                     "Hosted multimodal model", "OpenAI-compatible endpoint",
                     "21.3 %", "26.9 %", "12.6 %", "31.3 %", "100 songs", "Lyrics Lookup switched off",
                     "5.3 points", "6.0 points", "2 points", "notes stayed the same",
                     "recommended first choice", "Enable Remote Speech-to-Text", "Generative Language API",
                     "hand-made reference charts"):
            assert part in text, part

    def test_a_card_without_a_title_has_no_title_row(self):
        with pytest.raises(ValueError):
            SettingsCard().add_header_widget(HelpButton("x", "y"))


class TestWhenAudioIsSent:
    """The texts say what the pipeline does: never with synced lyrics; the hosted model
    only without any aligned lyrics, the endpoint also when plain lyrics make the notes."""

    def test_the_help(self):
        assert "When synced lyrics (found or your own) align at the first attempt, it is not asked" in REMOTE_STT_HELP
        assert "endpoint also when plain lyrics then make the notes" in REMOTE_STT_HELP
        assert "only asked when no found lyrics could be aligned" in REMOTE_STT_HELP
        assert "the audio may already have been sent then" in REMOTE_STT_HELP
        assert "never asked" not in REMOTE_STT_HELP

    def test_the_tooltip(self):
        tip = ConversionSettingsForm(dict(_DEFAULTS))._remote_stt.toolTip()
        assert "not when synced lyrics align at the first" in tip
        assert "synced lyrics align later after a language correction" in tip
        assert "never when synced" not in tip

    def test_the_help_text_and_readme(self):
        from pathlib import Path
        from modules.common_print import print_help
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            print_help()
        readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
        for text in (out.getvalue(), readme):
            assert "when no found lyrics make the notes" not in text
            assert "never asked when synced lyrics make" not in text
            assert "not asked when synced lyrics align at" in text
        assert "by the OpenAI-compatible endpoint whenever synced lyrics do not align at the first attempt" in readme
        assert "the audio may already have been sent then" in readme
        assert "when synced lyrics make the notes, no audio is sent" not in readme
        doc = (Path(__file__).resolve().parents[2] / "docs" / "remote-stt-design.md").read_text(encoding="utf-8")
        assert "never when synced lyrics made" not in doc
