"""Round-trip tests for the "Singing Aligner" settings and the places a setting has to be in,
and tests for the window that trains such a model."""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import src.UltraSinger as us
from modules.Speech_Recognition.singing_aligner import BASE_MODELS, file_name
from src.gui import queue_file
from src.gui.config import _DEFAULTS
from src.gui.preferences_tab import PreferencesTab
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.training_dialog import (
    ALIGNER_KEPT,
    ALIGNER_LANGUAGES,
    PITCH_CONTEXT,
    SINGING_ALIGNER,
    TrainingDialog,
    TrainingWindows,
    build_singing_aligner_commands,
    parse_progress,
    validate_singing_aligner_inputs,
)
from src.gui.ultrasinger_runner import MODEL_TOKEN_ENV, UltraSingerRunner
from src.Settings import Settings
from src.UltraSinger import arg_options, init_settings

_app = QApplication.instance() or QApplication([])
REPO = Path(__file__).resolve().parents[2]


class TestSetting(unittest.TestCase):
    def tearDown(self):
        init_settings(["-i", "test.mp3"])  # reset the shared settings

    def _round_trip(self, config):
        config = ConversionSettingsForm(config).collect_config()
        args = UltraSingerRunner().build_args(config, "test.mp3")
        settings = init_settings(args)
        return config, args, (settings.singing_aligner, settings.singing_aligner_model)

    def test_on_by_default_without_arguments(self):
        self.assertEqual((_DEFAULTS["disable_singing_aligner"], _DEFAULTS["singing_aligner_model"]), (False, ""))
        self.assertEqual((Settings().singing_aligner, Settings().singing_aligner_model), (True, None))
        config, args, settings = self._round_trip({})
        self.assertEqual((config["disable_singing_aligner"], config["singing_aligner_model"]), (False, ""))
        self.assertFalse([a for a in args if "singing_aligner" in a])
        self.assertEqual(settings, (True, None))

    def test_round_trip(self):
        self.assertEqual(self._round_trip({"singing_aligner_model": " D:/My Models "})[2], (True, "D:/My Models"))
        _, args, settings = self._round_trip({"singing_aligner_model": "D:/Models", "disable_singing_aligner": True})
        self.assertNotIn("--singing_aligner_model", args)
        self.assertEqual(settings, (False, None))

    def test_the_defaults_can_be_set_again(self):
        form = ConversionSettingsForm({"singing_aligner_model": "D:/Models", "disable_singing_aligner": True})
        form._singing_aligner.setChecked(not _DEFAULTS["disable_singing_aligner"])
        form.set_singing_aligner_model(_DEFAULTS["singing_aligner_model"])
        config = form.collect_config()
        self.assertEqual((config["disable_singing_aligner"], config["singing_aligner_model"]), (False, ""))

    def test_the_repository_is_passed_for_it(self):
        config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                  "segmentation_model_token": "tok", "disable_chart_confidence": True, "pitch_context": "off"}
        runner = UltraSingerRunner()
        for more, passed in (({}, True), ({"singing_aligner_model": "D:/Models"}, True),
                             ({"disable_singing_aligner": True}, False),
                             ({"whisper_align_model": "owner/model"}, False)):
            with self.subTest(more=more):
                self.assertEqual("--segmentation_model_repo" in runner.build_args({**config, **more}, "a.mp3"), passed)
                self.assertEqual(runner.build_env({**config, **more}), {MODEL_TOKEN_ENV: "tok"} if passed else {})

    def test_options_help_and_docs(self):
        options, _ = arg_options()
        self.assertIn("disable_singing_aligner", options)
        self.assertIn("singing_aligner_model=", options)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            us.print_help()
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        for text in (out.getvalue(), readme):
            self.assertIn("--singing_aligner_model  Folder with", text)
            self.assertIn("--disable_singing_aligner  Always", text)
        doc = (REPO / "docs" / "singing-aligner.md").read_text(encoding="utf-8")
        for name in ("tools/train_singing_aligner.py", "--singing_aligner_model", "--disable_singing_aligner"):
            self.assertIn(name, doc)

    def test_queue_files(self):
        for key in ("disable_singing_aligner", "singing_aligner_model"):
            self.assertIn(key, queue_file.PER_SONG_SETTINGS)
        for key in ("training_aligner_language", "training_aligner_folder"):
            self.assertNotIn(key, queue_file.PER_SONG_SETTINGS)
        self.assertIsNone(queue_file._checked_setting("singing_aligner_model", "C:/x", imported=True)[0])

    def test_the_option_line_of_the_log(self):
        for more, told in (([], "Singing aligner: Models"),
                           (["--disable_singing_aligner"], "no singing aligner"),
                           (["--whisper_align_model", "owner/model"], None),
                           (["--whisper_align_model", "owner/model", "--disable_singing_aligner"], None)):
            out = io.StringIO()
            with self.subTest(more=more), contextlib.redirect_stdout(out):
                init_settings(["-i", "test.mp3", "--singing_aligner_model", "D:/Models", *more])
                with patch.object(us, "_check_lyrics_options", side_effect=RuntimeError("far enough")), \
                        self.assertRaisesRegex(RuntimeError, "far enough"):
                    us.run()
                if told:
                    self.assertIn(told, out.getvalue())
                else:
                    self.assertNotIn("singing aligner", out.getvalue().lower())

    def test_the_settings_info(self):
        for values, used, line in (
                ({}, [], "not used (default model)"),
                ({}, ["singing_aligner_en.npz"], "singing_aligner_en.npz"),
                ({"singing_aligner": False}, [], "off"),
                ({"whisper_align_model": "owner/model"}, [], "not used (--whisper_align_model is set)")):
            with self.subTest(line=line), tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
                for name, value in values.items():
                    stack.enter_context(patch.object(us.settings, name, value))
                stack.enter_context(patch.object(us.singing_aligner, "used_models", return_value=used))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                us._write_settings_info_file(folder, None, None)
                info = (Path(folder) / "ultrasinger_parameter.info").read_text(encoding="utf-8")
                self.assertIn(f"  Singing aligner:          {line}\n", info)


class TestTrainingWindow(unittest.TestCase):
    def _work_folder(self, folder):
        work = Path(folder) / "work"
        (work / "data").mkdir(parents=True)
        (work / "data" / "tr_00001.npz").touch()
        (work / "songs.json").write_text("[]", encoding="utf-8")
        return str(work)

    def test_the_languages_and_the_file_name_are_those_of_the_tool(self):
        self.assertEqual({code for _, code in ALIGNER_LANGUAGES}, set(BASE_MODELS))
        run = Mock()
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "models")
            dialog = TrainingDialog({"training_workdir": self._work_folder(folder), "training_aligner_folder": out,
                                     "training_aligner_language": "de"}, kind=SINGING_ALIGNER)
            dialog._run = run  # (on the object: a mock on the class of a Qt object crashes it)
            dialog._on_start_singing_aligner()
        commands, model = run.call_args.args
        self.assertEqual(model, os.path.join(out, file_name("de")))
        self.assertEqual(commands[0][-5:], [commands[0][-5], "--language", "de", "--out", model])

    def test_the_command_is_one_the_tool_takes(self):
        sys.path.insert(0, str(REPO / "tools"))
        import train_singing_aligner as tool
        command, = build_singing_aligner_commands(REPO, "D:/work", "en", "D:/Models", ["tr_00001", "tr_00002"])
        script = next(i for i, part in enumerate(command) if part.endswith("train_singing_aligner.py"))
        self.assertTrue(Path(command[script]).is_file())
        args = tool.build_parser().parse_args(command[script + 1:])
        self.assertEqual((args.workdir, args.language, args.out, args.exclude),
                         ("D:/work", "en", os.path.join("D:/Models", file_name("en")), ["tr_00001", "tr_00002"]))

    def test_progress(self):
        self.assertEqual(parse_progress("step 250/4000 loss 1.504 (43 s)"), ("steps", 250, 4000))
        self.assertEqual(parse_progress("[3/12] tr_00012: ok"), ("extract", 3, 12))
        source = (REPO / "tools" / "train_singing_aligner.py").read_text(encoding="utf-8")
        self.assertTrue(re.search(r'print\(f"step \{step\}/\{steps\} ', source))

    def test_refused_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            work, out = self._work_folder(folder), os.path.join(folder, "models")
            self.assertIsNone(validate_singing_aligner_inputs(work, out, REPO))
            for workdir, target, reason in (("", out, "Choose the work folder"),
                                            (folder, out, "no extracted songs"),
                                            (work, "", "Choose the folder"),
                                            (work, os.path.join(work, "songs.json"), "is a file"),
                                            (work, str(REPO / "models"), "outside the UltraSinger folder")):
                with self.subTest(reason=reason):
                    self.assertIn(reason, validate_singing_aligner_inputs(workdir, target, REPO))

    def test_the_finished_model_is_set(self):
        for exists in (True, False):
            with self.subTest(exists=exists), tempfile.TemporaryDirectory() as folder:
                dialog, ready = TrainingDialog({}, kind=SINGING_ALIGNER), []
                dialog.singing_aligner_model_ready.connect(ready.append)
                dialog._model_in_training = os.path.join(folder, file_name("en"))
                if exists:
                    Path(dialog._model_in_training).touch()
                dialog._on_finished(0)
                self.assertEqual(ready, [dialog._model_in_training] if exists else [])
        form = ConversionSettingsForm({}, allow_training=True)
        form.set_singing_aligner_model("D:/Models")
        self.assertEqual(form.collect_config()["singing_aligner_model"], "D:/Models")

    def test_a_stop_after_the_model_was_saved_is_told(self):
        for saved in (True, False):
            with self.subTest(saved=saved), tempfile.TemporaryDirectory() as folder:
                dialog, ready = TrainingDialog({}, kind=SINGING_ALIGNER), []
                dialog.singing_aligner_model_ready.connect(ready.append)
                model = Path(folder) / file_name("en")
                model.write_bytes(b"old")
                with patch("src.gui.training_dialog.TrainingWorker"), patch("src.gui.training_dialog.QThread"), \
                        patch("src.gui.config.save_config"):
                    dialog._run([["x"]], str(model))
                if saved:
                    model.write_bytes(b"the new one")
                dialog._on_finished(-2)
                self.assertEqual("already saved" in dialog._status.text(), saved)
                self.assertIn("Stopped", dialog._status.text())
                self.assertEqual(ready, [])

    def test_a_damaged_file_hides_the_one_of_the_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            mine, new = Path(folder) / "mine", Path(folder) / "new"
            for path in (mine, new):
                path.mkdir()
                (path / file_name("en")).touch()
            (mine / file_name("de")).write_bytes(b"damaged")
            for repo, changed in (("", []), ("me/models", ["de"])):
                form = ConversionSettingsForm({"singing_aligner_model": str(mine), "segmentation_model_repo": repo})
                self.assertEqual(PreferencesTab._languages_changed_by(
                    Mock(_conversion_form=form), str(new / file_name("en"))), changed)

    def test_the_existing_model_was_better(self):
        sys.path.insert(0, str(REPO / "tools"))
        import train_singing_aligner as tool
        self.assertEqual(ALIGNER_KEPT, tool.KEPT_EXISTING)
        with tempfile.TemporaryDirectory() as folder:
            windows, ready, kept = TrainingWindows({}), [], []
            windows.singing_aligner_model_ready.connect(ready.append)
            windows.singing_aligner_model_kept.connect(kept.append)
            dialog = windows.dialog(SINGING_ALIGNER)
            dialog._model_in_training = os.path.join(folder, file_name("en"))
            Path(dialog._model_in_training).touch()
            dialog._on_finished(ALIGNER_KEPT)
            self.assertEqual((ready, kept), ([], [dialog._model_in_training]))
            self.assertIn("was kept", dialog._status.text())
            self.assertNotIn("failed", dialog._status.text())
            dialog._on_finished(1)
            self.assertIn("Training failed", dialog._status.text())
            self.assertEqual(len(kept), 1)

    def test_the_folder_of_a_kept_model_fills_an_empty_field(self):
        for before, changed, after in (("", [], "D:/New"), ("D:/Mine", [], "D:/Mine"), ("", ["de"], "")):
            form = ConversionSettingsForm({"singing_aligner_model": before})
            tab = Mock(_conversion_form=form)
            tab._languages_changed_by.return_value = changed
            tab._use_singing_aligner_folder.side_effect = form.set_singing_aligner_model
            PreferencesTab.offer_singing_aligner_model(tab, "D:/New/" + file_name("en"))
            self.assertLessEqual(tab._languages_changed_by.call_count, 1)  # (it may read large files)
            self.assertEqual(form.collect_config()["singing_aligner_model"], after)

    def test_a_folder_that_changes_another_language_is_not_set(self):
        with tempfile.TemporaryDirectory() as folder:
            mine, new = Path(folder) / "mine", Path(folder) / "new"
            for path in (mine, new):
                path.mkdir()
                (path / file_name("en")).touch()
            for current, other, is_set in ((mine, None, True), ("", None, True), (mine, b"other", False),
                                           ("", b"other", False), (new, b"other", True)):
                with self.subTest(current=current, other=other):
                    if other:
                        (new / file_name("de")).write_bytes(other)
                    form = ConversionSettingsForm({"singing_aligner_model": str(current)})
                    tab = Mock(_conversion_form=form)
                    tab._use_singing_aligner_folder = (
                        lambda path: PreferencesTab._use_singing_aligner_folder(tab, path))
                    tab._languages_changed_by = lambda model: PreferencesTab._languages_changed_by(tab, model)
                    PreferencesTab.set_singing_aligner_model(tab, str(new / file_name("en")))
                    value = form.collect_config()["singing_aligner_model"]
                    if is_set:
                        self.assertEqual(value, str(new))
                        tab._save.assert_called_once_with()
                        tab.singing_aligner_not_set.emit.assert_not_called()
                        continue
                    self.assertEqual(value, str(current))
                    tab._save.assert_not_called()
                    message = tab.singing_aligner_not_set.emit.call_args.args[0]
                    for text in (str(new), f"stays {current or 'empty'}", "(de)", "not in use yet"):
                        self.assertIn(text, message)

    def test_the_window_tells_that_it_was_not_set(self):
        """The message replaces the one that says the folder is set, also in the console tab."""
        with tempfile.TemporaryDirectory() as folder:
            windows, ended = TrainingWindows({}), []
            windows.singing_aligner_model_ready.connect(
                lambda _folder: windows.show_status(SINGING_ALIGNER, "not in use yet"))
            windows.ended.connect(ended.append)
            dialog = windows.dialog(SINGING_ALIGNER)
            dialog._model_in_training = os.path.join(folder, file_name("en"))
            Path(dialog._model_in_training).touch()
            dialog._on_finished(0)
            self.assertEqual((dialog._status.text(), ended), ("not in use yet", ["not in use yet"]))

    def test_the_language_is_remembered(self):
        config = {}
        dialog = TrainingDialog(config, kind=SINGING_ALIGNER)
        dialog._language.setCurrentIndex(dialog._language.findData("de"))
        self.assertEqual(config["training_aligner_language"], "de")
        self.assertEqual(dialog.values()["training_aligner_language"], "de")

    def test_it_blocks_the_other_windows(self):
        windows = TrainingWindows({})
        windows.dialog(PITCH_CONTEXT)
        windows._on_running_changed(SINGING_ALIGNER, True)
        self.assertIn("singing aligner is being trained", windows.dialog(PITCH_CONTEXT)._status.text())

    def test_the_train_button(self):
        form, asked = ConversionSettingsForm({}, allow_training=True), []
        form.training_requested.connect(asked.append)
        form.train_button(SINGING_ALIGNER).click()
        self.assertEqual(asked, [SINGING_ALIGNER])
        self.assertIsNone(ConversionSettingsForm({}).train_button(SINGING_ALIGNER))


if __name__ == "__main__":
    unittest.main()
