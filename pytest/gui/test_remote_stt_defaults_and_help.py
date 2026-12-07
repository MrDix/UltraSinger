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

    def test_the_command_line_without_a_provider_uses_the_hosted_model(self):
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
    def test_says_which_key_is_missing_and_that_the_endpoint_needs_naming(self, monkeypatch):
        from modules.ProcessData import MediaInfo, ProcessData
        us.init_settings(["-i", "test.mp3", "--remote_stt", "--remote_stt_api_key", "endpoint-key"])
        monkeypatch.delenv("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", raising=False)
        process_data = ProcessData()
        process_data.media_info = MediaInfo(title="Title", artist="Artist", language="en")
        process_data.process_data_paths.whisper_audio_path = "x.wav"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result, _ = us._transcribe_remote(process_data, "given")
        assert result is None
        assert "--remote_stt_provider openai-compatible" in out.getvalue()
        assert "no API key configured for gemini" in out.getvalue()
        assert "--remote_stt_gemini_api_key" in out.getvalue()
        us.init_settings(["-i", "test.mp3"])  # reset the shared settings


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

    def test_the_explanation(self):
        text = REMOTE_STT_HELP
        for part in ("vocal audio", "API key", "system keyring", "per use",
                     "Hosted multimodal model", "OpenAI-compatible endpoint",
                     "21.3 %", "26.9 %", "12.6 %", "31.3 %", "100 songs", "Lyrics Lookup switched off",
                     "5.3 points", "6.0 points", "2 points", "notes stayed the same",
                     "recommended first choice", "Enable Remote Speech-to-Text", "Generative Language API",
                     "hand-made reference charts"):
            assert part in text, part

    def test_a_card_without_a_title_has_no_title_row(self):
        with pytest.raises(ValueError):
            SettingsCard().add_header_widget(HelpButton("x", "y"))
