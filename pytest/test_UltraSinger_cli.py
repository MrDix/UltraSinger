"""Tests for the command line of UltraSinger.py: option errors, the per-run
settings reset, and the interactive mode."""

import contextlib
import io
import logging
import os
import unittest
from unittest.mock import patch

import src.UltraSinger as us
from src.UltraSinger import init_settings


def _stop(argv):
    """init_settings for options it must refuse: (exit code, printed text)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), unittest.TestCase().assertRaises(SystemExit) as stop:
        init_settings(argv)
    init_settings(["-i", "test.mp3"])  # reset the shared settings
    return stop.exception.code, out.getvalue()


class TestOptionErrors(unittest.TestCase):
    """Wrong options end with a one-line error and exit code 1, not a traceback."""

    def test_unknown_option(self):
        code, out = _stop(["-i", "test.mp3", "--no_such_option"])
        self.assertEqual(code, 1)
        self.assertIn("option --no_such_option not recognized", out)

    def test_missing_value(self):
        code, out = _stop(["-i", "test.mp3", "--bpm"])
        self.assertEqual(code, 1)
        self.assertIn("--bpm requires argument", out)

    def test_no_number(self):
        for argv, expected in ((["--vad_onset", "abc"], "--vad_onset needs a number"),
                               (["--whisper_batch_size", "2.5"], "--whisper_batch_size needs a whole number"),
                               (["--llm_retry_max", "x"], "--llm_retry_max needs a whole number"),
                               (["--refine_hit_ratio", ""], "--refine_hit_ratio needs a number"),
                               (["--remote_stt_timeout", "inf"], "--remote_stt_timeout needs a number"),
                               (["--refine_timing_threshold", "nan"], "--refine_timing_threshold needs a number"),
                               (["--bpm", "inf"], "--bpm must be a positive number")):
            with self.subTest(argv=argv):
                code, out = _stop(["-i", "test.mp3", *argv])
                self.assertEqual(code, 1)
                self.assertIn(expected, out)

    def test_numbers_still_parse(self):
        settings = init_settings(["-i", "test.mp3", "--vad_onset", "0.5", "--whisper_batch_size", "4",
                                  "--remote_stt_timeout", "90.0", "--llm_retry_max", "1" + "0" * 400])
        self.assertEqual((settings.vad_onset, settings.whisper_batch_size, settings.remote_stt_timeout),
                         (0.5, 4, 90))
        self.assertEqual(settings.llm_retry_max, 10 ** 400)  # too long for a float, still a whole number
        init_settings(["-i", "test.mp3"])

    def test_unknown_whisper_model_is_an_error(self):
        code, _ = _stop(["-i", "test.mp3", "--whisper", "no-such-model"])
        self.assertEqual(code, 1)

    def test_missing_input(self):
        code, out = _stop(["--plot", "-o", "out"])
        self.assertEqual(code, 1)
        self.assertIn("no input given: use -i", out)

    def test_interactive_mode_asks_for_the_input(self):
        self.assertTrue(init_settings(["--interactive"]).interactive_mode)
        init_settings(["-i", "test.mp3"])


class TestDownloadLimitOptions(unittest.TestCase):
    """The limits of a video download: whole numbers, 0 for no limit."""

    _OPTIONS = ("--download_rate_limit", "--max_video_resolution", "--max_video_fps")

    @staticmethod
    def _limits(settings):
        return settings.download_rate_limit, settings.max_video_resolution, settings.max_video_fps

    def test_defaults(self):
        self.assertEqual(self._limits(init_settings(["-i", "test.mp3"])), (2000, 1080, 60))

    def test_given_limits_and_no_limit(self):
        settings = init_settings(["-i", "test.mp3", "--download_rate_limit", "0",
                                  "--max_video_resolution", "720", "--max_video_fps", "30"])
        self.assertEqual(self._limits(settings), (0, 720, 30))
        # The next run starts from the defaults again
        self.assertEqual(self._limits(init_settings(["-i", "test.mp3"])), (2000, 1080, 60))

    def test_no_whole_number(self):
        for option, arg in zip(self._OPTIONS, ("1.5", "1080p", "fast")):
            with self.subTest(option=option):
                code, out = _stop(["-i", "test.mp3", option, arg])
                self.assertEqual(code, 1)
                self.assertIn(f"{option} needs a whole number", out)

    def test_no_negative_limit(self):
        for option in self._OPTIONS:
            with self.subTest(option=option):
                code, out = _stop(["-i", "test.mp3", option, "-1"])
                self.assertEqual(code, 1)
                self.assertIn(f"{option} needs 0 (no limit) or more", out)


class TestInputKindOptions(unittest.TestCase):
    def test_http_link_gets_the_default_output_folder(self):
        settings = init_settings(["-i", "http://example.invalid/watch?v=1"])
        self.assertEqual(settings.output_folder_path, os.path.join(os.getcwd(), "output"))
        init_settings(["-i", "test.mp3"])

    def test_is_url(self):
        self.assertTrue(us.is_url("HTTPS://example.invalid/v"))
        self.assertTrue(us.is_url("http://example.invalid/v"))
        self.assertFalse(us.is_url("https_song.mp3"))


class TestFreestyleDetectionOptions(unittest.TestCase):
    def setUp(self):
        # init_settings fills the shared settings: leave these as the class has them for later tests
        self.addCleanup(lambda: [vars(us.settings).pop(name, None)
                                 for name in ("freestyle_detection", "unpitched_as_rap")])

    def test_enabled_by_default_and_disabled_by_option(self):
        self.assertTrue(init_settings(["-i", "test.mp3"]).freestyle_detection)
        self.assertFalse(init_settings(["-i", "test.mp3", "--disable_freestyle_detection"]).freestyle_detection)

    def test_notes_without_a_pitch_as_rap_notes_is_off_by_default(self):
        self.assertFalse(init_settings(["-i", "test.mp3"]).unpitched_as_rap)
        settings = init_settings(["-i", "test.mp3", "--unpitched_as_rap"])
        self.assertTrue(settings.unpitched_as_rap)
        self.assertTrue(settings.freestyle_detection)

    def test_rap_notes_without_the_detection_are_noted_to_have_no_effect(self):
        for args in (["--unpitched_as_rap", "--disable_freestyle_detection"],
                     ["--disable_freestyle_detection", "--unpitched_as_rap"]):
            with self.subTest(args=args):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    settings = init_settings(["-i", "test.mp3", *args])
                self.assertFalse(settings.freestyle_detection)
                self.assertIn("--unpitched_as_rap has no effect", out.getvalue())

    def test_no_note_with_the_detection_on(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            init_settings(["-i", "test.mp3", "--unpitched_as_rap"])
        self.assertNotIn("has no effect", out.getvalue())

    def test_the_option_of_when_it_was_disabled_by_default_is_accepted(self):
        self.assertTrue(init_settings(["-i", "test.mp3", "--detect_freestyle"]).freestyle_detection)

    def test_the_threshold_options_of_the_earlier_detection_are_accepted_and_do_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            settings = init_settings([
                "-i", "test.mp3", "--detect_freestyle", "--freestyle_harmonicity", "0.3",
                "--freestyle_energy", "0.02", "--freestyle_confidence", "0.4", "--freestyle_pitch_stdev", "3",
                "--freestyle_spectral_flatness", "0.2", "--no_freestyle_spectral"])
        self.assertTrue(settings.freestyle_detection)
        for option in ("--freestyle_harmonicity", "--no_freestyle_spectral"):
            self.assertIn(f"{option} is no longer used", out.getvalue())
        self.assertFalse(hasattr(settings, "growl_harmonicity_threshold"))


class TestSettingsResetPerRun(unittest.TestCase):
    """settings is a reused singleton: no option of an earlier run carries over."""

    def test_options_of_an_earlier_run_do_not_carry_over(self):
        init_settings(["-i", "test.mp3", "--ignore_audio", "--bpm", "100", "--octave", "1", "--plot",
                       "--language", "de", "--disable_separation", "--disable_freestyle_detection"])
        settings = init_settings(["-i", "test.mp3"])
        self.assertFalse(settings.ignore_audio)
        self.assertIsNone(settings.bpm_override)
        self.assertIsNone(settings.octave_shift)
        self.assertFalse(settings.create_plot)
        self.assertIsNone(settings.language)
        self.assertTrue(settings.use_separated_vocal)
        self.assertTrue(settings.freestyle_detection)

    def test_values_set_during_a_run_do_not_carry_over(self):
        settings = init_settings(["-i", "test.mp3"])
        settings.input_file_is_ultrastar_txt = True
        settings.transcriber_used = "whisper (large-v2)"
        settings = init_settings(["-i", "test.mp3"])
        self.assertFalse(settings.input_file_is_ultrastar_txt)
        self.assertIsNone(settings.transcriber_used)


class _Console:
    """A console that answers the interactive questions by their topic."""

    def __init__(self, answers):
        self.answers = answers
        self.prompts = []

    def input(self, prompt):
        self.prompts.append(prompt)
        for topic, answer in self.answers.items():
            if topic in prompt:
                return answer
        return ""

    def print(self, *args, **kwargs):
        pass


class TestInteractiveMode(unittest.TestCase):
    def _ask(self, force_cpu="n", separator_backend=None, answers=None):
        from modules import init_interactive_mode
        from Settings import Settings

        settings = Settings()
        if separator_backend is not None:
            settings.separator_backend = separator_backend
        answers = {"input file": "song.mp3", "additional options": "y",
                   "Force [green]CPU usage": force_cpu, "ffmpeg": "C:/tools/ffmpeg/bin", **(answers or {})}
        console = _Console(answers)
        with patch.object(init_interactive_mode, "Console", lambda: console), \
                patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            init_interactive_mode.init_settings_interactive(settings)
            cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.prompts = " ".join(console.prompts)
        return settings, cuda_visible

    def test_separation_model_of_the_default_separator(self):
        from modules.Audio.separation import AudioSeparatorModel

        settings, _ = self._ask(answers={"Separation model[/green]": "1"})
        self.assertNotIn("Demucs", self.prompts)
        self.assertEqual(settings.audio_separator_model, list(AudioSeparatorModel)[0])

    def test_demucs_model_with_the_demucs_separator(self):
        from modules.Audio.separation import DemucsModel, SeparatorBackend

        settings, _ = self._ask(separator_backend=SeparatorBackend.DEMUCS, answers={"Demucs model[/green]": "2"})
        self.assertNotIn("Separation", self.prompts)
        self.assertEqual(settings.demucs_model, list(DemucsModel)[1])

    def test_answers_are_kept(self):
        settings, _ = self._ask(force_cpu="n")
        self.assertEqual(settings.input_file_path, "song.mp3")
        self.assertEqual(settings.user_ffmpeg_path, "C:/tools/ffmpeg/bin")
        self.assertFalse(settings.force_cpu)

    def test_force_cpu(self):
        settings, cuda_visible = self._ask(force_cpu="y")
        self.assertTrue(settings.force_cpu)
        self.assertEqual(cuda_visible, "-1")

    def test_requirements_are_checked_after_the_questions(self):
        calls = []
        with patch.object(us, "print_version"), \
                patch("modules.proxy_setup.setup_proxy_environment"), \
                patch.object(us, "init_settings_interactive", side_effect=lambda s: calls.append("interactive")), \
                patch.object(us, "check_requirements", side_effect=lambda: calls.append("requirements")), \
                patch.object(us, "run", side_effect=lambda: calls.append("run")), \
                self.assertRaises(SystemExit):
            us.main(["--interactive"])
        init_settings(["-i", "test.mp3"])
        self.assertEqual(calls, ["interactive", "requirements", "run"])

    def test_forced_cpu_skips_the_gpu_check(self):
        with patch.object(us.settings, "force_cpu", True), \
                patch.object(us.settings, "pytorch_device", "cpu"), \
                patch.object(us.settings, "whisper_batch_size", 4), \
                patch.object(us, "check_gpu_support", side_effect=AssertionError("GPU check with a forced CPU")), \
                patch.object(us, "is_ffmpeg_available", return_value=True), \
                patch.object(us, "get_ffmpeg_and_ffprobe_paths", return_value=("ffmpeg", "ffprobe")), \
                contextlib.redirect_stdout(io.StringIO()):
            us.check_requirements()
            self.assertEqual(us.settings.pytorch_device, "cpu")

    def _check_with_gpu(self, unusable):
        with patch.object(us.settings, "force_cpu", False), \
                patch.object(us.settings, "pytorch_device", "cpu"), \
                patch.object(us.settings, "whisper_batch_size", 4), \
                patch.object(us, "check_gpu_support", return_value="cpu" if unusable else "cuda"), \
                patch.object(us, "gpu_unusable", return_value=unusable), \
                patch.object(us, "is_ffmpeg_available", return_value=True), \
                patch.object(us, "get_ffmpeg_and_ffprobe_paths", return_value=("ffmpeg", "ffprobe")), \
                contextlib.redirect_stdout(io.StringIO()):
            us.check_requirements()
            return us.settings.pytorch_device, us.settings.force_cpu

    def test_gpu_the_installed_build_cannot_run_forces_the_cpu(self):
        """PyTorch still reports such a GPU: the separation would take it by itself."""
        self.assertEqual(self._check_with_gpu(unusable=True), ("cpu", True))

    def test_usable_gpu_forces_nothing(self):
        self.assertEqual(self._check_with_gpu(unusable=False), ("cuda", False))


class TestLogLevels(unittest.TestCase):
    """What the modules log is printed with its level, by which the GUI's console finds it."""

    def test_warnings_and_errors_say_their_level(self):
        modules_logger = logging.getLogger("modules")
        handlers, propagate = list(modules_logger.handlers), modules_logger.propagate
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                us.mark_log_levels()
                logger = logging.getLogger("modules.Audio.metadata_writer")
                logger.warning("Failed to write metadata to %s", "song.ogg")
                logger.error("No cover")
        finally:
            modules_logger.handlers[:] = handlers
            modules_logger.propagate = propagate
        self.assertEqual(err.getvalue(), "WARNING: Failed to write metadata to song.ogg\nERROR: No cover\n")


if __name__ == "__main__":
    unittest.main()
