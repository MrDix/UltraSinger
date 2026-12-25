"""Tests for the GUI training window (src/gui/training_dialog.py) and its Train button."""

import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.gui.config import _DEFAULTS
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.training_dialog import (
    PITCH_CONTEXT,
    SEGMENTATION,
    ChartConfidenceTrainingInfo,
    TrainingDialog,
    TrainingWindows,
    TrainingWorker,
    build_pitch_context_commands,
    build_training_commands,
    excluded_example_ids,
    has_training_data,
    parse_progress,
    validate_inputs,
    validate_pitch_context_inputs,
)

_app = QApplication.instance() or QApplication([])
REPO = Path(__file__).resolve().parents[2]


class TestHelpers(unittest.TestCase):
    def test_parse_progress(self):
        self.assertEqual(parse_progress("[3/120] tr_00002: ok fit=0.81 offset=+20 ms"), ("extract", 3, 120))
        self.assertEqual(parse_progress("[4/120] tr_00003: ERROR boom"), ("extract", 4, 120))
        self.assertEqual(parse_progress("epoch 7/30 loss 1.2 validation agreement 70.0"), ("train", 7, 30))
        self.assertIsNone(parse_progress("100 songs, 0 already extracted"))
        # the pitch context training
        self.assertEqual(parse_progress("[200/1268] reading the examples"), ("read", 200, 1268))
        self.assertEqual(parse_progress("  output 3/10 trained (300 trees)"), ("fit", 3, 10))
        self.assertEqual(parse_progress("measuring: training on 1142 songs, 126 held out"), ("measure", 0, 0))
        self.assertEqual(parse_progress("training on all 1268 songs"), ("final", 0, 0))
        self.assertIsNone(parse_progress("1268 usable songs of 1300"))

    def test_the_pitch_context_tool_prints_what_the_window_reads(self):
        """The progress lines come from the tool itself, not from copies of its wording."""
        import contextlib
        import io
        import numpy as np
        sys.path.insert(0, str(REPO / "tools"))
        import train_pitch_context as tool
        from src.modules.Pitcher.pitch_context import N_FEATURES, N_OUTPUTS
        lines = []
        rng = np.random.default_rng(0)
        n = 40
        rows = tool.SongRows(features=rng.normal(size=(n, N_FEATURES)), weights=np.ones(n),
                             within_one=rng.random((n, N_OUTPUTS // 2)), exact=rng.random((n, N_OUTPUTS // 2)))
        tool.train_model(rows, trees=2, log=lines.append)
        self.assertEqual([parse_progress(line) for line in lines], [("fit", k, N_OUTPUTS) for k in range(1, N_OUTPUTS + 1)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tool.load_songs([Path(f"missing_{i}.npz") for i in range(200)], 0.6)
        stages = [parse_progress(line) for line in out.getvalue().splitlines()]
        self.assertIn(("read", 200, 200), stages)
        source = (REPO / "tools" / "train_pitch_context.py").read_text(encoding="utf-8")
        self.assertIsNotNone(parse_progress(source.split('print(f"measuring: ', 1)[1].split("{", 1)[0].join(
            ["measuring: ", "10 songs"])))
        self.assertIn('print(f"training on all {len(names)} songs"', source)

    def test_pitch_context_command(self):
        [command] = build_pitch_context_commands(REPO, "WORK", "P.npz")
        self.assertTrue(command[-5].endswith("train_pitch_context.py"))
        self.assertEqual(command[-4:], ["--data", "WORK", "--out", "P.npz"])
        self.assertNotIn("UltraSinger.py", " ".join(command))

    def test_validate_pitch_context_inputs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            out = str(Path(work) / "p.npz")
            self.assertIn("work folder", validate_pitch_context_inputs("", out, REPO))
            self.assertIn("work folder", validate_pitch_context_inputs(str(Path(work) / "missing"), out, REPO))
            self.assertIn("no extracted training data", validate_pitch_context_inputs(work, out, REPO))
            self.assertFalse(has_training_data(work))
            # an earlier model in the work folder is no training data
            Path(out).write_bytes(b"x")
            (Path(work) / "data").mkdir()
            self.assertFalse(has_training_data(work, out))
            self.assertIn("no extracted training data", validate_pitch_context_inputs(work, out, REPO))
            self.assertIn("is a folder", validate_pitch_context_inputs(work, str(Path(work) / "data"), REPO))
            (Path(work) / "data" / "tr_00001.npz").write_bytes(b"x")
            self.assertTrue(has_training_data(work))
            self.assertIn("model file", validate_pitch_context_inputs(work, "", REPO))
            self.assertIn("outside", validate_pitch_context_inputs(work, str(REPO / "p.npz"), REPO))
            self.assertIsNone(validate_pitch_context_inputs(work, out, REPO))

    def test_excluded_example_ids(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            bench = Path(work) / "bench.json"
            bench.write_text(json.dumps([{"folder": str(Path(work) / "lib" / "B")}]), encoding="utf-8")
            self.assertEqual(excluded_example_ids(work, ""), [])
            with self.assertRaises(ValueError):  # no songs.json in the work folder
                excluded_example_ids(work, str(bench))
            (Path(work) / "songs.json").write_text(json.dumps([
                {"id": "tr_00000", "folder": str(Path(work) / "lib" / "A")},
                {"id": "tr_00001", "folder": str(Path(work) / "lib" / "x" / ".." / "B")}]), encoding="utf-8")
            self.assertEqual(excluded_example_ids(work, str(bench)), ["tr_00001"])
            bench.write_text("[1, 2]", encoding="utf-8")
            with self.assertRaises(ValueError):
                excluded_example_ids(work, str(bench))

    def test_relative_song_folders_are_taken_from_where_the_tool_ran(self):
        """The extraction keeps a relative library path as given; the GUI may run elsewhere."""
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            base = Path(work) / "project"
            base.mkdir()
            (Path(work) / "songs.json").write_text(json.dumps([
                {"id": "tr_00000", "folder": "../Songs/A"}, {"id": "tr_00001", "folder": "../Songs/B"}]),
                encoding="utf-8")
            bench = Path(work) / "bench.json"
            bench.write_text(json.dumps([{"folder": str(Path(work) / "Songs" / "B")}]), encoding="utf-8")
            cwd = os.getcwd()
            try:
                os.chdir(tempfile.gettempdir())  # the GUI started from elsewhere
                self.assertEqual(excluded_example_ids(work, str(bench), base), ["tr_00001"])
            finally:
                os.chdir(cwd)

    def test_pitch_context_command_with_examples_to_leave_out(self):
        [command] = build_pitch_context_commands(REPO, "WORK", "P.npz", ["tr_00001", "tr_00007"])
        self.assertEqual(command[-7:], ["--data", "WORK", "--out", "P.npz", "--exclude", "tr_00001", "tr_00007"])

    def test_examples_directly_in_the_folder_count_as_training_data(self):
        import tempfile
        with tempfile.TemporaryDirectory() as data:
            (Path(data) / "tr_00001.npz").write_bytes(b"x")
            self.assertTrue(has_training_data(data))

    def test_commands(self):
        extract, train = build_training_commands(REPO, "LIB", "WORK", "M.pt", "EX.json", 12)
        self.assertTrue(extract[-6].endswith("train_segmentation.py"))
        self.assertEqual(extract[-5:], ["extract", "LIB", "WORK", "--exclude", "EX.json"])
        self.assertEqual(train[-6:], ["train", "WORK", "--out", "M.pt", "--epochs", "12"])
        self.assertNotIn("UltraSinger.py", " ".join(extract))

    def test_commands_without_exclude(self):
        extract, _ = build_training_commands(REPO, "LIB", "WORK", "M.pt")
        self.assertNotIn("--exclude", extract)

    def test_validate_inputs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as lib:
            outside = Path(lib) / "work"
            self.assertIn("library", validate_inputs("", str(outside), "m.pt", REPO))
            self.assertIn("work folder", validate_inputs(lib, "", "m.pt", REPO))
            self.assertIn("model file", validate_inputs(lib, str(outside), "", REPO))
            self.assertIn("outside", validate_inputs(lib, str(REPO / "data"), str(outside / "m.pt"), REPO))
            self.assertIn("outside", validate_inputs(lib, str(outside), str(REPO / "m.pt"), REPO))
            self.assertIsNone(validate_inputs(lib, str(outside), str(outside / "m.pt"), REPO))


def _run_worker(commands):
    worker = TrainingWorker(commands, str(REPO))
    lines, progress, finished = [], [], []
    worker.line_output.connect(lines.append)
    worker.progress.connect(lambda *a: progress.append(a))
    worker.finished.connect(finished.append)
    worker.run()  # synchronously, no thread needed for the test
    return lines, progress, finished


class TestWorker(unittest.TestCase):
    def test_runs_commands_in_order_and_reports_progress(self):
        first = [sys.executable, "-c", "print('[1/2] a: ok'); print('[2/2] b: ok')"]
        second = [sys.executable, "-c", "print('epoch 1/1 loss 1.0 validation agreement 50.0')"]
        lines, progress, finished = _run_worker([first, second])
        self.assertEqual(progress, [("extract", 1, 2), ("extract", 2, 2), ("train", 1, 1)])
        self.assertEqual(finished, [0])
        self.assertIn("[2/2] b: ok", lines)

    def test_stops_after_a_failing_command(self):
        failing = [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"]
        never = [sys.executable, "-c", "print('should not run')"]
        lines, _, finished = _run_worker([failing, never])
        self.assertEqual(finished, [3])
        self.assertNotIn("should not run", lines)

    def test_cancel_before_start(self):
        worker = TrainingWorker([[sys.executable, "-c", "print('x')"]], str(REPO))
        finished = []
        worker.finished.connect(finished.append)
        worker.cancel()
        worker.run()
        self.assertEqual(finished, [-2])

    def test_a_stop_after_the_work_was_done_stops_nothing(self):
        done = [sys.executable, "-c", "print('done')"]
        kept = [sys.executable, "-c", "import sys; print('done'); sys.exit(3)"]  # (the existing aligner was better)
        for commands, code in (([done], 0), ([kept], 3), ([done, [sys.executable, "-c", "print('second')"]], -2)):
            with self.subTest(commands=len(commands)):
                worker, finished = TrainingWorker(commands, str(REPO)), []
                worker.finished.connect(finished.append)

                def stop_late(line, worker=worker):
                    if line == "done":
                        worker._process.wait()
                        worker.cancel()

                worker.line_output.connect(stop_late)
                worker.run()
                self.assertEqual(finished, [code])

    def test_cancel_while_the_next_command_starts(self):
        # cancel() runs between the end of one command and the start of the next
        from unittest.mock import patch
        import src.gui.training_dialog as tt
        cmd = [sys.executable, "-c", "import time; time.sleep(5); print('ran to the end')"]
        worker = TrainingWorker([cmd], str(REPO))
        finished, lines, real_popen = [], [], tt.subprocess.Popen

        def popen_then_cancel(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            if args[0] == cmd:  # not for the kill command itself
                worker.cancel()  # still sees no running process
            return proc

        worker.finished.connect(finished.append)
        worker.line_output.connect(lines.append)
        with patch.object(tt.subprocess, "Popen", popen_then_cancel):
            worker.run()
        self.assertEqual(finished, [-2])
        self.assertNotIn("ran to the end", lines)  # the new process was stopped


class TestTrainingDialog(unittest.TestCase):
    def _start_sleeping_training(self, dialog, seconds=60):
        from unittest.mock import patch
        sleep = [[sys.executable, "-c", f"import time; time.sleep({seconds})"]]
        with (patch("src.gui.training_dialog.validate_inputs", return_value=None),
              patch("src.gui.training_dialog.build_training_commands", return_value=sleep),
              patch("src.gui.config.save_config")):
            dialog._on_start()

    def test_shutdown_waits_for_the_worker_thread(self):
        import time
        dialog = TrainingDialog({})
        self._start_sleeping_training(dialog)
        deadline = time.time() + 20
        while dialog._worker._process is None and time.time() < deadline:
            time.sleep(0.05)
        thread = dialog._thread
        dialog.shutdown()
        self.assertFalse(thread.isRunning())  # never destroyed while running

    def test_not_modal_and_closing_keeps_the_training_running(self):
        dialog = TrainingDialog({})
        self.assertFalse(dialog.isModal())
        dialog.show()
        self._start_sleeping_training(dialog)
        dialog.close()
        self.assertFalse(dialog.isVisible())
        self.assertTrue(dialog.is_running)
        dialog.shutdown()

    def test_inputs_locked_while_running(self):
        dialog = TrainingDialog({})
        running = []
        dialog.running_changed.connect(running.append)
        self._start_sleeping_training(dialog)
        self.assertFalse(dialog._library.isEnabled())
        self.assertFalse(dialog._model_out.isEnabled())
        self.assertFalse(dialog._epochs.isEnabled())
        self.assertFalse(dialog._start.isEnabled())
        self.assertTrue(dialog._stop.isEnabled())
        dialog.shutdown()
        dialog._on_finished(-2)
        self.assertTrue(dialog._library.isEnabled())
        self.assertTrue(dialog._epochs.isEnabled())
        self.assertEqual(running, [True, False])

    def test_defaults(self):
        for key in ("training_library", "training_workdir", "training_exclude", "training_model",
                    "training_pitch_context_model"):
            self.assertEqual(_DEFAULTS[key], "")
        self.assertEqual(_DEFAULTS["training_epochs"], 30)
        dialog = TrainingDialog({})
        self.assertEqual(dialog.values()["training_epochs"], 30)
        self.assertFalse(dialog.is_running)

    def test_values_from_config(self):
        cfg = {"training_library": "L", "training_workdir": "W", "training_exclude": "E",
               "training_model": "M.pt", "training_epochs": 7, "training_pitch_context_model": "P.npz"}
        self.assertEqual(TrainingDialog(dict(cfg)).values(),
                         {k: cfg[k] for k in ("training_library", "training_workdir", "training_exclude",
                                              "training_model", "training_epochs")})
        self.assertEqual(TrainingDialog(dict(cfg), kind=PITCH_CONTEXT).values(),
                         {k: cfg[k] for k in ("training_workdir", "training_exclude",
                                              "training_pitch_context_model")})

    def test_invalid_inputs_do_not_start(self):
        dialog = TrainingDialog({})
        dialog._on_start()
        self.assertFalse(dialog.is_running)
        self.assertIn("library", dialog._status.text())

    def test_pitch_context_training_needs_extracted_data(self):
        import tempfile
        with tempfile.TemporaryDirectory() as work:
            dialog = TrainingDialog({"training_workdir": work,
                                     "training_pitch_context_model": str(Path(work) / "p.npz")},
                                    kind=PITCH_CONTEXT)
            dialog._on_start_pitch_context()
            self.assertFalse(dialog.is_running)
            self.assertIn("no extracted training data", dialog._status.text())

    def test_pitch_context_training_runs_its_tool_and_locks_its_inputs(self):
        from unittest.mock import patch
        dialog = TrainingDialog({"training_workdir": "WORK", "training_pitch_context_model": "P.npz"},
                                kind=PITCH_CONTEXT)
        sleep = [[sys.executable, "-c", "import time; time.sleep(60)"]]
        with (patch("src.gui.training_dialog.validate_pitch_context_inputs", return_value=None),
              patch("src.gui.training_dialog.build_pitch_context_commands", return_value=sleep) as build,
              patch("src.gui.config.save_config")):
            dialog._on_start_pitch_context()
        build.assert_called_once_with(dialog._project_root, os.path.abspath("WORK"), os.path.abspath("P.npz"), [])
        self.assertTrue(dialog.is_running)
        self.assertFalse(dialog._start_pitch.isEnabled())
        self.assertFalse(dialog._pitch_model_out.isEnabled())
        self.assertFalse(dialog._workdir.isEnabled())
        self.assertTrue(dialog._stop.isEnabled())
        dialog.shutdown()
        dialog._on_finished(-2)
        self.assertTrue(dialog._start_pitch.isEnabled())
        self.assertIn("pitch context model from the start", dialog._status.text())

    def test_a_failed_training_shows_what_the_tool_said(self):
        dialog = TrainingDialog({})
        dialog._remember_line("only 12 usable songs in D:/Work/data, a model needs at least 100")
        dialog._remember_line("   ")
        dialog._on_finished(1)
        self.assertEqual(dialog._status.text(), "Training failed: only 12 usable songs in D:/Work/data, "
                                                "a model needs at least 100 - see the training log.")
        dialog._last_line = ""
        dialog._on_finished(1)
        self.assertEqual(dialog._status.text(), "Training failed (exit code 1) - see the training log.")
        # the window's own lines are no reason; a new tool forgets the output of the one before
        dialog._remember_line("12 songs extracted")
        dialog._remember_line("[GUI] Running: python train_segmentation.py train D:/Work")
        dialog._on_finished(1)
        self.assertEqual(dialog._status.text(), "Training failed (exit code 1) - see the training log.")
        dialog._remember_line("[Error] [WinError 2] file not found")
        dialog._on_finished(-1)
        self.assertEqual(dialog._status.text(),
                         "Training failed: [Error] [WinError 2] file not found - see the training log.")

    def test_the_status_names_the_pass_of_the_pitch_context_training(self):
        dialog = TrainingDialog({})
        dialog._on_progress("measure", 0, 0)
        dialog._on_progress("fit", 3, 10)
        self.assertEqual(dialog._status.text(), "Measuring on held-out songs: model part 3 / 10")
        dialog._on_progress("final", 0, 0)
        dialog._on_progress("fit", 1, 10)
        self.assertEqual(dialog._status.text(), "Final model: model part 1 / 10")

    def test_each_window_hands_its_model_to_its_own_setting(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            windows = TrainingWindows({})
            got = []
            windows.model_ready.connect(lambda m: got.append(("segmentation", m)))
            windows.pitch_context_model_ready.connect(lambda m: got.append(("pitch", m)))
            for kind, model in ((PITCH_CONTEXT, os.path.join(d, "p.npz")), (SEGMENTATION, os.path.join(d, "m.pt"))):
                open(model, "wb").close()
                dialog = windows.dialog(kind)
                (dialog._pitch_model_out if kind == PITCH_CONTEXT else dialog._model_out).setText(model)
                # (the run itself is not started: _run's thread is replaced by a direct finish)
                with (patch("src.gui.training_dialog.validate_pitch_context_inputs", return_value=None),
                      patch("src.gui.training_dialog.validate_inputs", return_value=None),
                      patch("src.gui.training_dialog.excluded_example_ids", return_value=[]),
                      patch("src.gui.training_dialog.QThread.start"),
                      patch("src.gui.config.save_config")):
                    (dialog._on_start_pitch_context if kind == PITCH_CONTEXT else dialog._on_start)()
                dialog._on_finished(0)
            self.assertEqual(got, [("pitch", os.path.join(d, "p.npz")), ("segmentation", os.path.join(d, "m.pt"))])

    def test_enter_in_a_field_presses_no_button(self):
        from PySide6.QtWidgets import QPushButton
        for dialog in (TrainingDialog({}), TrainingDialog({}, kind=PITCH_CONTEXT), ChartConfidenceTrainingInfo()):
            for button in dialog.findChildren(QPushButton):
                self.assertFalse(button.autoDefault(), button.text())


class TestFinishedTraining(unittest.TestCase):
    """A finished training hands the model to the settings without another click."""

    def _finish(self, code, model_exists=True, edited_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            model = os.path.join(d, "trained.pt")
            if model_exists:
                open(model, "wb").close()
            dialog = TrainingDialog({"training_model": model})
            got, ended = [], []
            dialog.model_ready.connect(got.append)
            dialog.ended.connect(ended.append)
            dialog._model_in_training = model  # set by _on_start
            if edited_path:
                dialog._model_out.setText(edited_path)  # edited while the training ran
            dialog._on_finished(code)
            return model, got, ended, dialog

    def test_success_sets_the_trained_model(self):
        model, got, ended, dialog = self._finish(0)
        self.assertEqual(got, [model])
        self.assertIn("set as Segmentation Model", dialog._status.text())
        self.assertEqual(ended, [dialog._status.text()])

    def test_success_uses_the_path_that_was_trained(self):
        model, got, _, _ = self._finish(0, edited_path="elsewhere.pt")
        self.assertEqual(got, [model])

    def test_failure_cancel_and_missing_file_keep_the_settings(self):
        for code, exists, text in ((3, True, "failed"), (-2, True, "Stopped"), (0, False, "without writing")):
            _, got, ended, dialog = self._finish(code, model_exists=exists)
            self.assertEqual(got, [], code)
            self.assertIn(text, dialog._status.text())
            self.assertEqual(len(ended), 1)


class TestFinishedPitchContextTraining(unittest.TestCase):
    """A finished pitch context training hands its model to the Pitch Context Model setting."""

    def _finish(self, code, model_exists=True):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            model = os.path.join(d, "pitch_context.npz")
            if model_exists:
                open(model, "wb").close()
            dialog = TrainingDialog({}, kind=PITCH_CONTEXT)
            pitch, segmentation = [], []
            dialog.pitch_context_model_ready.connect(pitch.append)
            dialog.model_ready.connect(segmentation.append)
            dialog._model_in_training = model  # set by _run
            dialog._on_finished(code)
            return model, pitch, segmentation, dialog

    def test_success_sets_the_pitch_context_model_only(self):
        model, pitch, segmentation, dialog = self._finish(0)
        self.assertEqual((pitch, segmentation), ([model], []))
        self.assertIn("set as Pitch Context Model", dialog._status.text())

    def test_failure_and_missing_file_set_nothing(self):
        for code, exists in ((1, True), (0, False)):
            _, pitch, segmentation, _ = self._finish(code, model_exists=exists)
            self.assertEqual((pitch, segmentation), ([], []), code)


class TestTrainButtons(unittest.TestCase):
    KINDS = ("segmentation", "pitch_context", "chart_confidence")

    def test_only_on_the_settings_page(self):
        per_song = ConversionSettingsForm({})
        for kind in self.KINDS:
            self.assertIsNone(per_song.train_button(kind))  # per-song dialogs
        form = ConversionSettingsForm({}, allow_training=True)
        requested = []
        form.training_requested.connect(requested.append)
        for kind in self.KINDS:
            self.assertEqual(form.train_button(kind).text(), "Train...")
            form.train_button(kind).click()
        self.assertEqual(requested, list(self.KINDS))

    def test_each_button_sits_next_to_its_field(self):
        form = ConversionSettingsForm({}, allow_training=True)
        for kind, field in (("segmentation", form._segmentation_model),
                            ("pitch_context", form._pitch_context_model),
                            ("chart_confidence", form._chart_confidence_model)):
            self.assertIs(form.train_button(kind).parentWidget(), field.parentWidget(), kind)

    def test_shows_a_running_training_of_its_own_kind_only(self):
        form = ConversionSettingsForm({}, allow_training=True)
        form.set_training_running("pitch_context", True)
        self.assertEqual(form.train_button("pitch_context").text(), "Training...")
        self.assertEqual(form.train_button("segmentation").text(), "Train...")
        form.set_training_running("pitch_context", False)
        form.set_training_running("segmentation", True)
        self.assertEqual(form.train_button("segmentation").text(), "Training...")
        self.assertEqual(form.train_button("pitch_context").text(), "Train...")
        form.set_training_running("segmentation", False)
        self.assertEqual(form.train_button("segmentation").text(), "Train...")
        ConversionSettingsForm({}).set_training_running("segmentation", True)  # no button, no error

    def test_the_tooltips_point_to_the_button_next_to_the_field(self):
        form = ConversionSettingsForm({}, allow_training=True)
        self.assertIn("Train... next to this field", form._pitch_context_model.toolTip())
        self.assertNotIn("next to the Segmentation Model", form._pitch_context_model.toolTip())
        self.assertIn("Train... next to this field", form._chart_confidence_model.toolTip())
        self.assertIn("Train... next to this field", form._segmentation_model.toolTip())

    def test_settings_page_forwards_the_request(self):
        from src.gui.preferences_tab import PreferencesTab
        page = PreferencesTab({}, None)
        requested = []
        page.training_requested.connect(requested.append)
        page._conversion_form.train_button("pitch_context").click()
        page._conversion_form.train_button("chart_confidence").click()
        self.assertEqual(requested, ["pitch_context", "chart_confidence"])
        page.set_training_running("pitch_context", True)
        self.assertEqual(page._conversion_form.train_button("pitch_context").text(), "Training...")


class TestTrainingViews(unittest.TestCase):
    """Each window shows only what its model needs."""

    def test_the_segmentation_window(self):
        dialog = TrainingDialog({})
        self.assertEqual(dialog.windowTitle(), "Train Segmentation Model")
        self.assertEqual(dialog.kind, SEGMENTATION)
        self.assertEqual(set(dialog._fields), {"training_library", "training_workdir", "training_exclude",
                                               "training_model"})
        self.assertIsNotNone(dialog._epochs)
        self.assertIsNotNone(dialog._start)
        self.assertIsNone(dialog._start_pitch)
        self.assertIsNone(dialog._pitch_model_out)
        from PySide6.QtWidgets import QPushButton
        texts = {b.text() for b in dialog.findChildren(QPushButton)}
        self.assertIn("Start Training", texts)
        self.assertNotIn("Train Pitch Context Model", texts)

    def test_the_pitch_context_window(self):
        dialog = TrainingDialog({}, kind=PITCH_CONTEXT)
        self.assertEqual(dialog.windowTitle(), "Train Pitch Context Model")
        self.assertEqual(set(dialog._fields), {"training_workdir", "training_exclude",
                                               "training_pitch_context_model"})
        self.assertIsNone(dialog._epochs)
        self.assertIsNone(dialog._start)
        self.assertIsNone(dialog._library)
        self.assertIsNone(dialog._model_out)
        from PySide6.QtWidgets import QLabel, QPushButton
        texts = {b.text() for b in dialog.findChildren(QPushButton)}
        self.assertIn("Train Pitch Context Model", texts)
        self.assertIn("Stop Training", texts)
        self.assertNotIn("Start Training", texts)
        info = " ".join(label.text() for label in dialog.findChildren(QLabel))
        self.assertIn("segmentation model training", info)
        self.assertIn("Start Training", info)  # where the examples of the work folder come from
        # the other kind's start does nothing here
        dialog._on_start()
        self.assertFalse(dialog.is_running)

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaises(ValueError):
            TrainingDialog({}, kind="chart_confidence")


class TestTrainingWindows(unittest.TestCase):
    def _sleep(self, dialog):
        from unittest.mock import patch
        sleep = [[sys.executable, "-c", "import time; time.sleep(60)"]]
        with (patch("src.gui.training_dialog.validate_inputs", return_value=None),
              patch("src.gui.training_dialog.validate_pitch_context_inputs", return_value=None),
              patch("src.gui.training_dialog.excluded_example_ids", return_value=[]),
              patch("src.gui.training_dialog.build_training_commands", return_value=sleep),
              patch("src.gui.training_dialog.build_pitch_context_commands", return_value=sleep),
              patch("src.gui.config.save_config")):
            (dialog._on_start if dialog.kind == SEGMENTATION else dialog._on_start_pitch_context)()

    def test_one_window_per_kind(self):
        windows = TrainingWindows({})
        self.assertIs(windows.dialog(SEGMENTATION), windows.dialog(SEGMENTATION))
        self.assertIsNot(windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT))
        shown = windows.open(PITCH_CONTEXT)
        self.assertTrue(shown.isVisible())
        self.assertFalse(windows.dialog(SEGMENTATION).isVisible())
        shown.close()

    def test_the_other_kind_cannot_start_while_one_runs(self):
        windows = TrainingWindows({})
        changes = []
        windows.running_changed.connect(lambda kind, running: changes.append((kind, running)))
        segmentation, pitch = windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT)
        self._sleep(segmentation)
        self.assertEqual(windows.running_kind(), SEGMENTATION)
        self.assertTrue(windows.is_running)
        self.assertFalse(pitch._start_pitch.isEnabled())
        self.assertIn("segmentation model is being trained", pitch._status.text())
        self._sleep(pitch)  # refused, and says why
        self.assertFalse(pitch.is_running)
        self.assertIn("One training runs at a time", pitch._status.text())
        segmentation.shutdown()
        segmentation._on_finished(-2)
        self.assertFalse(windows.is_running)
        self.assertTrue(pitch._start_pitch.isEnabled())
        self.assertEqual(pitch._status.text(), "")
        self.assertEqual(changes, [(SEGMENTATION, True), (SEGMENTATION, False)])

    def test_a_window_opened_while_the_other_kind_runs_is_blocked(self):
        windows = TrainingWindows({})
        pitch = windows.dialog(PITCH_CONTEXT)
        self._sleep(pitch)
        segmentation = windows.dialog(SEGMENTATION)
        self.assertFalse(segmentation._start.isEnabled())
        self.assertIn("pitch context model is being trained", segmentation._status.text())
        # the running window still shows its own training
        self.assertTrue(windows.open(PITCH_CONTEXT)._stop.isEnabled())
        windows.shutdown()
        pitch._on_finished(-2)
        self.assertTrue(segmentation._start.isEnabled())
        pitch.close()

    def test_shared_inputs_stay_the_same_in_both_windows(self):
        config = {"training_workdir": "OLD", "training_exclude": ""}
        windows = TrainingWindows(config)
        segmentation, pitch = windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT)
        segmentation._workdir.setText("NEW")
        self.assertEqual(config["training_workdir"], "NEW")
        self.assertEqual(pitch._workdir.text(), "NEW")
        pitch._exclude.setText("bench/songs.json")
        self.assertEqual(segmentation._exclude.text(), "bench/songs.json")
        self.assertEqual(windows.values()["training_workdir"], "NEW")
        self.assertEqual(windows.values()["training_exclude"], "bench/songs.json")

    def test_typing_reaches_the_other_window_with_the_new_value(self):
        """The other window is told after the settings have the new text, so it
        never shows (and later starts with) the value before it."""
        from PySide6.QtTest import QTest
        config = {"training_workdir": ""}
        windows = TrainingWindows(config)
        segmentation, pitch = windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT)
        segmentation.show()
        pitch.show()
        QTest.keyClicks(segmentation._workdir, "WORK")
        assert config["training_workdir"] == "WORK"
        assert pitch._workdir.text() == "WORK"
        QTest.keyClicks(pitch._workdir, "2")
        assert segmentation._workdir.text() == "WORK2"
        assert pitch.values()["training_workdir"] == segmentation.values()["training_workdir"] == "WORK2"
        segmentation.close()
        pitch.close()

    def test_a_folder_picked_with_browse_reaches_the_other_window(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QPushButton
        config = {"training_workdir": "", "training_exclude": ""}
        windows = TrainingWindows(config)
        segmentation, pitch = windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT)
        segmentation.show()
        pitch.show()

        def browse(dialog, field):
            return next(b for b in field.parentWidget().findChildren(QPushButton) if b.text() == "Browse")
        with patch("src.gui.training_dialog.QFileDialog.getExistingDirectory", return_value="D:/Picked"):
            browse(segmentation, segmentation._workdir).click()
        assert pitch._workdir.text() == "D:/Picked"
        with patch("src.gui.training_dialog.QFileDialog.getOpenFileName", return_value=("D:/b/songs.json", "")):
            browse(pitch, pitch._exclude).click()
        assert segmentation._exclude.text() == "D:/b/songs.json"
        assert config["training_exclude"] == "D:/b/songs.json"
        segmentation.close()
        pitch.close()

    def test_a_shown_window_takes_the_values_of_the_settings(self):
        config = {"training_workdir": "OLD"}
        windows = TrainingWindows(config)
        pitch = windows.dialog(PITCH_CONTEXT)
        config["training_workdir"] = "CHANGED"
        windows.open(PITCH_CONTEXT)
        self.assertEqual(pitch._workdir.text(), "CHANGED")
        pitch.close()

    def test_a_running_window_keeps_what_it_trains_with(self):
        config = {"training_workdir": "WORK"}
        windows = TrainingWindows(config)
        segmentation, pitch = windows.dialog(SEGMENTATION), windows.dialog(PITCH_CONTEXT)
        self._sleep(pitch)
        segmentation._workdir.setText("OTHER")
        self.assertEqual(pitch._workdir.text(), "WORK")
        windows.shutdown()
        pitch._on_finished(-2)
        self.assertEqual(pitch._workdir.text(), "OTHER")  # refreshed once it has ended
        self.assertEqual(windows.values()["training_workdir"], "OTHER")

    def test_shutdown_stops_a_running_training(self):
        windows = TrainingWindows({})
        pitch = windows.dialog(PITCH_CONTEXT)
        self._sleep(pitch)
        thread = pitch._thread
        windows.shutdown()
        self.assertFalse(thread.isRunning())


class TestChartConfidenceInfo(unittest.TestCase):
    def test_explains_the_training_without_running_one(self):
        info = ChartConfidenceTrainingInfo()
        self.assertEqual(info.windowTitle(), "Train Chart Confidence Model")
        text = info._text.text()
        for part in ("tools/train_chart_confidence.py", "two tables", "never saw the song",
                     "several segmentation models", "days", "No tool in this repository",
                     "chart_confidence.npz", "Model Repository"):
            self.assertIn(part, text)
        self.assertIn("train_chart_confidence.py --songs", info._command.text())
        self.assertTrue(info._command.isReadOnly())
        self.assertIn("docs/chart-confidence.md", info._docs.text())
        from PySide6.QtCore import Qt
        self.assertTrue(info._text.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse)

    def test_the_command_uses_the_python_of_the_environment(self):
        root = Path("/project").resolve()
        python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        with patch("src.gui.training_dialog._build_command", return_value=[str(python), "UltraSinger.py"]):
            command = ChartConfidenceTrainingInfo.command(root)
        self.assertTrue(command.startswith(os.path.join(".venv", python.parent.name, python.name)
                                           + " tools/train_chart_confidence.py --songs"))

    def test_the_command_keeps_uv_run_without_the_environment(self):
        with patch("src.gui.training_dialog._build_command",
                   return_value=["/home/me/.local/bin/uv", "run", "python", "UltraSinger.py"]):
            command = ChartConfidenceTrainingInfo.command(Path("/project"))
        self.assertTrue(command.startswith("uv run python tools/train_chart_confidence.py"))

    def test_the_command_names_another_interpreter_in_full(self):
        python = "C:/Program Files/Python312/python.exe"
        with patch("src.gui.training_dialog._build_command", return_value=[python, "UltraSinger.py"]):
            command = ChartConfidenceTrainingInfo.command(Path("/project"))
        quoted = '"' + python + '"' if sys.platform == "win32" else "'" + python + "'"
        self.assertTrue(command.startswith(quoted + " tools/train_chart_confidence.py"))

    def test_the_main_window_shows_it_for_its_button(self):
        from unittest.mock import MagicMock, patch
        from src.gui.main_window import MainWindow
        window = type("W", (), {"_training": MagicMock()})()
        with patch("src.gui.main_window.ChartConfidenceTrainingInfo") as info:
            MainWindow._open_training(window, "chart_confidence")
        info.assert_called_once_with(window)
        info.return_value.exec.assert_called_once_with()
        window._training.open.assert_not_called()  # nothing is trained

    def test_the_main_window_opens_the_window_of_the_kind(self):
        from unittest.mock import MagicMock
        from src.gui.main_window import MainWindow
        window = type("W", (), {"_training": MagicMock()})()
        MainWindow._open_training(window, "pitch_context")
        window._training.open.assert_called_once_with("pitch_context")


class TestSettingsReceivesModel(unittest.TestCase):
    def test_set_segmentation_model(self):
        form = ConversionSettingsForm({})
        form.set_segmentation_model("D:/models/new.pt")
        self.assertEqual(form.collect_config()["segmentation_model"], "D:/models/new.pt")

    def test_set_pitch_context_model_keeps_the_strength(self):
        form = ConversionSettingsForm({"pitch_context": "off"})
        form.set_pitch_context_model("D:/models/pitch_context.npz")
        config = form.collect_config()
        self.assertEqual(config["pitch_context_model"], "D:/models/pitch_context.npz")
        self.assertEqual(config["pitch_context"], "off")

    def test_settings_page_saves_a_trained_pitch_context_model(self):
        from unittest.mock import patch
        from src.gui.preferences_tab import PreferencesTab
        page = PreferencesTab({}, None)
        messages = []
        page.log_message.connect(messages.append)
        with patch.object(page, "_save") as save:
            page.set_pitch_context_model("D:/models/pitch_context.npz")
        save.assert_called_once()
        self.assertEqual(page._conversion_form.collect_config()["pitch_context_model"], "D:/models/pitch_context.npz")
        self.assertTrue(any("Pitch context model set" in m for m in messages))
