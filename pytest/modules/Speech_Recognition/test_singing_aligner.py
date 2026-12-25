"""Tests for the word alignment models for singing (singing_aligner.py) and where they are used."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

import src.UltraSinger as us
from modules.Speech_Recognition import singing_aligner as sa
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult


class Net(torch.nn.Module):
    """A stand-in for the default alignment model."""

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.first = torch.nn.Conv1d(1, 4, 3)
        self.last = torch.nn.Linear(4, 5)


def state(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def write_model(folder, language="en", amount=0.01):
    """A model file for ``Net()``, and the weights it leads to."""
    before = state(Net())
    after = {k: v + amount * torch.randn(v.shape, generator=torch.Generator().manual_seed(1))
             if "last" in k else v for k, v in before.items()}
    path = Path(folder) / sa.file_name(language)
    sa.save_changes(path, language, before, after)
    return path, after


def tag_of(language, align_model_name=None):
    """The key of the file that this conversion has for a language."""
    return sa._model_of(language, align_model_name).tag


class Base(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.folder = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch.object(sa, "_source", None))

    def adapt(self, language="en", align_model_name=None):
        """The weights after ``adapt`` and what it printed."""
        net, out = Net(), io.StringIO()
        with contextlib.redirect_stdout(out):
            sa.adapt(net, language, align_model_name)
        return state(net), out.getvalue()

    def assertWeights(self, got, expected, close=False):
        for name in expected:
            if close:
                self.assertLess(float((got[name] - expected[name]).abs().max()), 2e-4, name)
            else:
                self.assertTrue(torch.equal(got[name], expected[name]), name)


class TestModelFiles(Base):
    def test_the_file_holds_the_changes_only(self):
        path, after = write_model(self.folder)
        changes = sa.load_changes(path, "en")
        self.assertEqual(set(changes), {"last.weight", "last.bias"})
        self.assertEqual(changes["last.weight"][0].dtype, np.int8)
        net = Net()
        sa.apply_changes(net, changes)
        self.assertWeights(state(net), after, close=True)
        self.assertEqual(sa.model_language(path), "en")

    def test_the_languages_another_folder_changes(self):
        """What counts is the content of the files, not that there is one of the right name."""
        old, new = Path(self.folder) / "old", Path(self.folder) / "new"
        old.mkdir()
        new.mkdir()
        trained, _ = write_model(new, "en")
        write_model(old, "en", amount=0.02)
        de, new_de = old / sa.file_name("de"), new / sa.file_name("de")

        def changed(current=old, repo=""):
            return sa.languages_changed_by(trained, str(current) if current else "", repo)

        self.assertEqual([changed(), changed(""), changed(new), changed(old / "gone")], [[], [], [], []])
        # the folder set now has a model of another language: the new one lacks it, or has the same or another one
        write_model(old, "de")
        self.assertEqual([changed(), changed(de), changed(old / sa.file_name("en"))], [["de"], ["de"], []])
        new_de.write_bytes(de.read_bytes())
        self.assertEqual([changed(), changed(de)], [[], []])
        for content in (lambda: write_model(new, "de", amount=0.02), lambda: new_de.write_bytes(b"no model"),
                        lambda: new_de.write_bytes(trained.read_bytes())):
            content()
            self.assertEqual([changed(), changed(de), changed("")], [["de"], ["de"], ["de"]])
            with patch.object(sa.filecmp, "cmp") as compared, patch.object(sa, "load_changes") as loaded:
                self.assertEqual([changed(new), changed(new / ".." / "new")], [[], []])
            self.assertFalse(compared.called or loaded.called)  # the same folder: nothing is read
        # one that is no model now is nothing to lose
        new_de.unlink()
        de.write_bytes(b"no model")
        self.assertEqual([changed(), changed(de)], [[], []])
        # but it keeps the one of a repository from being used, unless it is named as a single file
        self.assertEqual([changed(repo="me/models"), changed(de, "me/models"), changed("", "me/models")],
                         [["de"], [], []])

    def test_nothing_changed_is_no_model(self):
        with self.assertRaises(ValueError):
            sa.save_changes(Path(self.folder) / "m.npz", "en", state(Net()), state(Net()))

    def test_other_files_are_refused(self):
        path, _ = write_model(self.folder)
        junk = Path(self.folder) / "junk.npz"
        junk.write_bytes(b"no model")
        other = Path(self.folder) / "other.npz"
        np.savez(other, kind=np.array("something else"), format=np.array(1))
        pickled = Path(self.folder) / "pickled.npz"
        np.savez(pickled, kind=np.array([{"a": 1}], dtype=object))
        cut = Path(self.folder) / "cut.npz"
        cut.write_bytes(path.read_bytes()[:-200])
        for file in (junk, other, pickled, cut):
            with self.subTest(file=file.name), self.assertRaises(ValueError):
                sa.load_changes(file, "en")
        with self.assertRaisesRegex(ValueError, "for the language 'en'"):
            sa.load_changes(path, "de")

    def test_a_model_that_does_not_fit_changes_nothing(self):
        net = Net()
        before = state(net)
        for changes in ({"last.bias": (np.ones((1, 5), np.int8), np.ones(1, "f4")),
                         "gone": (np.ones((1, 5), np.int8), np.ones(1, "f4"))},
                        {"last.bias": (np.ones((1, 6), np.int8), np.ones(1, "f4"))}):
            with self.assertRaises(ValueError):
                sa.apply_changes(net, changes)
            self.assertWeights(state(net), before)

    def test_the_base_models_are_those_the_alignment_loads(self):
        import torchaudio
        from whisperx.alignment import DEFAULT_ALIGN_MODELS_TORCH
        for language, name in sa.BASE_MODELS.items():
            self.assertEqual(DEFAULT_ALIGN_MODELS_TORCH[language], name)
            self.assertIn("|", getattr(torchaudio.pipelines, name).get_labels())


class TestAdapt(Base):
    def test_a_folder_a_file_and_the_language(self):
        path, after = write_model(self.folder)
        for model in (self.folder, str(path)):
            with self.subTest(model=model):
                sa.configure(True, model)
                got, out = self.adapt()
                self.assertWeights(got, after, close=True)
                self.assertIn("Word alignment with the model for singing", out)
                self.assertEqual(self.adapt()[1], "")  # told once
                self.assertEqual(sa.used_models(), [path.name])
                # no model for German: the default one, without a word
                got, out = self.adapt("de")
                self.assertWeights(got, state(Net()))
                self.assertEqual(out, "")

    def test_the_default_model_stays(self):
        path, _ = write_model(self.folder)
        for name, configure, language, custom in (
                ("never configured", lambda: None, "en", None),
                ("switched off", lambda: sa.configure(False, str(path)), "en", None),
                ("nothing set", lambda: sa.configure(True), "en", None),
                ("a custom model", lambda: sa.configure(True, str(path)), "en", "owner/model"),
                ("a language without a base model", lambda: sa.configure(True, str(path)), "ja", None)):
            with self.subTest(name):
                sa.configure(False)
                configure()
                got, out = self.adapt(language, custom)
                self.assertWeights(got, state(Net()))
                self.assertEqual((out, sa.used_models()), ("", []))
                self.assertEqual(tag_of(language, custom), "")

    def test_a_file_that_cannot_be_used_is_a_warning(self):
        (Path(self.folder) / sa.file_name("en")).write_bytes(b"no model")
        for model in (self.folder, os.path.join(self.folder, "gone")):
            with self.subTest(model=model):
                sa.configure(True, model)
                got, out = self.adapt()
                self.assertWeights(got, state(Net()))
                self.assertIn("Warning:", out)
                self.assertEqual(self.adapt()[1], "")
                self.assertEqual(sa.used_models(), [])

    def test_the_repository_serves_what_the_folder_lacks(self):
        path, after = write_model(self.folder)
        with patch("modules.repository.fetch_optional_file", return_value=str(path)) as fetch:
            sa.configure(True, None, "owner/repo", "tok")
            self.assertWeights(self.adapt()[0], after, close=True)
            self.adapt()
            fetch.assert_called_once()  # asked once per conversion
            self.assertEqual(fetch.call_args.args[:2], ("owner/repo", "singing_aligner_en.npz"))
            self.assertEqual(fetch.call_args.kwargs["token"], "tok")
            fetch.call_args.kwargs["check"](path)  # a usable file passes
            with self.assertRaises(ValueError):
                fetch.call_args.kwargs["check"](Path(__file__))
            self.assertEqual(sa.used_models(), ["repository owner/repo/singing_aligner_en.npz"])
            fetch.reset_mock()
            sa.configure(True, self.folder, "owner/repo")
            self.adapt("en")
            fetch.assert_not_called()  # the local file wins
            fetch.return_value = None
            got, out = self.adapt("de")
            self.assertEqual(fetch.call_args.args[1], "singing_aligner_de.npz")
            self.assertWeights(got, state(Net()))
            self.assertEqual(out, "")

    def test_the_tag_follows_the_content(self):
        write_model(self.folder)
        sa.configure(True, self.folder)
        first = tag_of("en")
        write_model(self.folder, amount=0.02)
        sa.configure(True, self.folder)
        self.assertTrue(first)
        # (the scale per row differs, the 8-bit rows may not)
        self.assertNotEqual(tag_of("en"), first)
        self.assertEqual((tag_of("de"), tag_of(None)), ("", ""))


    def test_the_tag_of_a_file_that_is_no_model(self):
        """The same before and after the words are aligned (with the default model)."""
        path = Path(self.folder) / sa.file_name("en")
        good, _ = write_model(self.folder)
        misfit = Path(self.folder) / "misfit.npz"
        sa.save_changes(misfit, "en", {"gone": torch.zeros(2)}, {"gone": torch.ones(2)})
        good_content = good.read_bytes()
        sa.configure(True, self.folder)
        good_tag = tag_of("en")
        for content in (b"no model", good_content[:-200], misfit.read_bytes()):
            path.write_bytes(content)
            sa.configure(True, self.folder)
            with contextlib.redirect_stdout(io.StringIO()) as told:
                before = tag_of("en")
                net = Net()
                sa.adapt(net, "en")
                sa.adapt(net, "en")
            self.assertEqual(told.getvalue().count("Warning:"), 1)
            self.assertWeights(state(net), state(Net()))
            self.assertEqual(tag_of("en"), before)
            self.assertNotEqual(before, good_tag)
            self.assertIsNotNone(sa.words_tag("en"))
            self.assertEqual(sa.used_models(), [])

    def test_a_file_that_cannot_be_read(self):
        """Settled for the whole conversion, also when the file is readable again."""
        write_model(self.folder)
        for where in ("pathlib.Path.is_dir", "modules.Speech_Recognition.singing_aligner._read_file"):
            for error in (PermissionError("locked"), MemoryError()):
                with self.subTest(where=where, error=error):
                    sa.configure(True, self.folder)
                    with patch(where, side_effect=error), contextlib.redirect_stdout(io.StringIO()) as told:
                        self.assertEqual(tag_of("en"), "")
                    self.assertIn("Warning:", told.getvalue())
                    got, out = self.adapt()
                    self.assertWeights(got, state(Net()))
                    self.assertEqual((out, tag_of("en"), sa.words_tag("en")), ("", "", ""))

    def test_the_repository_serves_what_a_folder_that_cannot_be_read_lacks(self):
        path, after = write_model(self.folder)
        sa.configure(True, self.folder, "owner/repo")
        with patch("modules.repository.fetch_optional_file", return_value=str(path)), \
                patch.object(sa, "_local_file", side_effect=PermissionError("locked")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(tag_of("en"))
        self.assertWeights(self.adapt()[0], after, close=True)

    def test_a_model_that_could_not_be_applied(self):
        """No memory is left in the second pass: the default model, unchanged, from there on."""
        _, after = write_model(self.folder)
        sa.configure(True, self.folder)
        self.assertWeights(self.adapt()[0], after, close=True)
        self.assertIsNotNone(sa.words_tag("en"))
        with patch.object(sa, "apply_changes", side_effect=RuntimeError("out of memory")):
            got, out = self.adapt()
        self.assertIn("out of memory", out)
        self.assertWeights(got, state(Net()))
        self.assertIsNone(sa.words_tag("en"))
        self.assertEqual(sa.used_models(), [sa.file_name("en") + " (not for all words)"])
        got, out = self.adapt()
        self.assertWeights(got, state(Net()))
        self.assertEqual(out, "")

    def test_a_failure_half_way_leaves_the_default_model(self):
        write_model(self.folder)
        sa.configure(True, self.folder)
        copy, calls = torch.Tensor.copy_, []

        def failing(tensor, *args, **kwargs):
            calls.append(tensor)
            if len(calls) == 2:
                raise RuntimeError("the device is gone")
            return copy(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "copy_", failing):
            got, out = self.adapt()
        self.assertIn("the device is gone", out)
        self.assertEqual(len(calls), 4)  # one written, one failed, both put back
        self.assertWeights(got, state(Net()))

    def test_one_model_for_the_whole_conversion(self):
        """Whatever happens to the file between two passes, and between the tag and a pass."""
        path, after = write_model(self.folder)
        content = path.read_bytes()
        for change in (lambda: write_model(self.folder, amount=0.02), path.unlink, lambda: path.write_bytes(b"x")):
            path.write_bytes(content)
            sa.configure(True, self.folder)
            tag = tag_of("en")
            self.assertWeights(self.adapt()[0], after, close=True)
            change()
            got, out = self.adapt()
            self.assertWeights(got, after, close=True)
            self.assertEqual((out, tag_of("en")), ("", tag))
            sa.configure(True, self.folder)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(tag_of("en"), tag)

    def test_a_damaged_file_never_raises_anything_else(self):
        path, _ = write_model(self.folder)
        good, rng = path.read_bytes(), np.random.default_rng(0)
        for _ in range(300):
            content = bytearray(good)
            for position in rng.integers(0, len(good), 3):
                content[position] = rng.integers(0, 256)
            try:
                sa._parse_changes(bytes(content), path, "en")
            except ValueError:
                pass

    def test_a_scale_that_overflows(self):
        for scale in (np.inf, np.nan, 1e38):
            path = Path(self.folder) / "big.npz"
            np.savez(path, kind=np.array(sa.MODEL_KIND), format=np.array(1), language=np.array("en"),
                     base=np.array(sa.BASE_MODELS["en"]), names=np.array(["last.bias"]),
                     change_0=np.ones((1, 5), np.int8), scale_0=np.array([scale], "f4"))
            with self.assertRaisesRegex(ValueError, "damaged"):
                sa.load_changes(path, "en")


class TestWhereItIsUsed(Base):
    def test_the_words_of_the_transcription(self):
        from modules.Speech_Recognition import Whisper
        with patch.object(Whisper.whisperx, "load_align_model", return_value=("net", {})), \
                patch.object(Whisper.whisperx, "align", return_value={"segments": []}), \
                patch.object(Whisper, "convert_to_transcribed_data", return_value=[]), \
                patch.object(Whisper.singing_aligner, "adapt") as adapt:
            Whisper.align_segments([], None, "de", "cpu")
        adapt.assert_called_once_with("net", "de", None)

    def test_not_the_english_model_that_stands_in_for_another_language(self):
        from modules.Speech_Recognition import Whisper
        with patch.object(Whisper.whisperx, "load_align_model", side_effect=[ValueError, ("net", {})]), \
                patch.object(Whisper.whisperx, "align", return_value={"segments": []}), \
                patch.object(Whisper, "convert_to_transcribed_data", return_value=[]), \
                patch.object(Whisper.singing_aligner, "adapt") as adapt, \
                contextlib.redirect_stdout(io.StringIO()):
            Whisper.align_segments([], None, "xx", "cpu")
        adapt.assert_not_called()

    def test_the_lyrics(self):
        from modules.Speech_Recognition import reference_lyrics_aligner as rla
        with patch("whisperx.load_align_model", return_value=("net", {})), \
                patch("whisperx.load_audio", side_effect=RuntimeError("far enough")), \
                patch.object(rla.singing_aligner, "adapt") as adapt, contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(RuntimeError, "far enough"):
            rla.align_lyrics_to_audio([{"text": "la la", "start": 0.0, "end": 1.0}], "a.wav", "en", "cpu")
        adapt.assert_called_once_with("net", "en", None)


class TestCachedTranscription(Base):
    """A transcription whose words another model aligned is not taken from the cache."""

    def _transcribe(self, transcriber, align=None):
        audio = os.path.join(self.folder, "a.wav")
        Path(audio).write_bytes(b"audio")
        choice = us.TranscriberChoice("qwen3", reason="")

        def heard(*_args, **_kwargs):
            if align:
                align()
            return TranscriptionResult([], "en", sa.words_tag("en"), "en")

        with patch.object(us.settings, "transcriber", transcriber), \
                patch.object(us.settings, "skip_cache_transcription", False), \
                patch.object(us.settings, "force_whisper_cpu", False), \
                patch.object(us.settings, "whisper_align_model", None), \
                patch.object(us, "choose_transcriber", return_value=choice), \
                patch.object(us, "transcribe_with_qwen3",
                             side_effect=heard) as qwen, \
                patch.object(us, "transcribe_with_whisper",
                             side_effect=heard) as whisper, \
                contextlib.redirect_stdout(io.StringIO()):
            us.transcribe_audio(self.folder, audio)
        return qwen.call_count + whisper.call_count

    def test_per_model(self):
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        write_model(models)
        for transcriber in ("whisper", "qwen3"):
            with self.subTest(transcriber=transcriber):
                for model, runs in ((None, 1), (None, 0), (models, 1), (models, 0), (None, 1)):
                    us.singing_aligner.configure(True, model)
                    self.assertEqual(self._transcribe(transcriber, lambda: sa.adapt(Net(), "en")), runs)

    def test_a_file_that_cannot_be_used(self):
        """Transcribed once with the default model, and again when the file is repaired."""
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        for transcriber in ("whisper", "qwen3"):
            with self.subTest(transcriber=transcriber):
                (Path(models) / sa.file_name("en")).write_bytes(b"no model")
                for runs in (1, 0, 0):
                    us.singing_aligner.configure(True, models)
                    self.assertEqual(self._transcribe(transcriber, lambda: sa.adapt(Net(), "en")), runs)
                write_model(models)
                for runs in (1, 0):
                    us.singing_aligner.configure(True, models)
                    self.assertEqual(self._transcribe(transcriber, lambda: sa.adapt(Net(), "en")), runs)

    def test_a_file_that_does_not_fit_the_default_model(self):
        """It is a model file, but its changes cannot be applied: the words of the default
        model are kept as such, for each conversion that would align them with it."""
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        file = Path(models) / sa.file_name("en")

        def transcribe(*configuration):
            us.singing_aligner.configure(*configuration)
            runs = self._transcribe(transcriber, lambda: sa.adapt(Net(), "en"))
            with patch.object(us.settings, "singing_aligner", True), \
                    patch.object(us.settings, "whisper_align_model", None):
                return runs, us._singing_aligner_info()

        default = "not used (default model)"
        for transcriber in ("whisper", "qwen3"):
            with self.subTest(transcriber=transcriber):
                sa.save_changes(file, "en", {"gone": torch.zeros(2)}, {"gone": torch.ones(2)})
                self.assertEqual(transcribe(True, models), (1, default))
                self.assertEqual(transcribe(True, models), (0, default))
                self.assertEqual(transcribe(False), (0, default))
                self.assertEqual(transcribe(True, None), (0, default))
                # another file may fit: it does not take these words
                sa.save_changes(file, "en", {"gone": torch.zeros(3)}, {"gone": torch.ones(3)})
                self.assertEqual(transcribe(True, models), (1, default))
                write_model(models)
                self.assertEqual(transcribe(True, models), (1, file.name))
                self.assertEqual(transcribe(True, models), (0, f"{file.name} (words of the cached transcription)"))
                # and the words of a model for singing are none of the default model
                self.assertEqual(transcribe(False), (1, default))
                self.assertEqual(transcribe(True, models), (1, file.name))
                file.unlink()

    def test_words_of_two_models_are_not_kept(self):
        """The second pass of a transcription could not use the model: no later
        conversion takes that transcription, whatever its settings are."""
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        write_model(models)

        def two_passes():
            sa.adapt(Net(), "en")
            with patch.object(sa, "apply_changes", side_effect=RuntimeError("out of memory")):
                sa.adapt(Net(), "en")

        for transcriber in ("whisper", "qwen3"):
            for settings in ((True, models), (False, None)):
                with self.subTest(transcriber=transcriber, settings=settings):
                    us.singing_aligner.configure(True, models)
                    for file in Path(self.folder).glob("*.json"):
                        file.unlink()
                    self.assertEqual(self._transcribe(transcriber, two_passes), 1)
                    self.assertEqual(list(Path(self.folder).glob("*.json")), [])
                    us.singing_aligner.configure(*settings)
                    self.assertEqual(self._transcribe(transcriber), 1)

    def test_the_settings_info_names_the_model_of_the_cached_words(self):
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        write_model(models)
        name = sa.file_name("en")
        with patch.object(us.settings, "singing_aligner", True), patch.object(us.settings, "whisper_align_model", None):
            for expected in (name, f"{name} (words of the cached transcription)"):
                us.singing_aligner.configure(True, models)
                self._transcribe("whisper", lambda: sa.adapt(Net(), "en"))
                self.assertEqual(us._singing_aligner_info(), expected)
            us.singing_aligner.configure(True, None)
            for _ in range(2):  # words of the default model, then the same from the cache
                self._transcribe("whisper")
                self.assertEqual(us._singing_aligner_info(), "not used (default model)")

    def _with_whisper(self, configuration, given="de", heard="en", load=None):
        """Whether a song was transcribed, with real words of Whisper's code: the user gives
        one language, Whisper reports another. Returns also the info line."""
        from modules.Speech_Recognition import Whisper
        audio = os.path.join(self.folder, "a.wav")
        Path(audio).write_bytes(b"audio")
        pipeline = Mock()
        pipeline.transcribe.return_value = {"segments": [], "language": heard}
        us.singing_aligner.configure(*configuration)
        with contextlib.ExitStack() as stack:
            for name, value in (("transcriber", "whisper"), ("skip_cache_transcription", False),
                                ("force_whisper_cpu", True), ("whisper_align_model", None),
                                ("language", given), ("singing_aligner", True)):
                stack.enter_context(patch.object(us.settings, name, value))
            stack.enter_context(patch.object(Whisper.whisperx, "load_model", return_value=pipeline))
            stack.enter_context(patch.object(Whisper.whisperx, "load_audio", return_value=np.zeros(16000, "f4")))
            stack.enter_context(patch.object(Whisper.whisperx, "load_align_model",
                                             side_effect=load or (lambda **_: (Net(), {}))))
            stack.enter_context(patch.object(Whisper.whisperx, "align", return_value={"segments": []}))
            stack.enter_context(patch.object(Whisper, "convert_to_transcribed_data", return_value=[]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            result = us.transcribe_audio(self.folder, audio)
            self.assertEqual(result.detected_language, heard)
            return pipeline.transcribe.call_count, us._singing_aligner_info()

    def test_another_language_than_the_given_one_is_heard(self):
        """The words are aligned in the given language: its model is what counts."""
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        write_model(models, "de")
        on, off, name = (True, models), (False,), sa.file_name("de")
        cached = f"{name} (words of the cached transcription)"
        self.assertEqual(self._with_whisper(on), (1, name))
        self.assertEqual(self._with_whisper(on), (0, cached))
        # a model of the language that was heard changes nothing
        write_model(models, "en")
        self.assertEqual(self._with_whisper(on), (0, cached))
        # the model is replaced
        write_model(models, "de", amount=0.02)
        self.assertEqual(self._with_whisper(on), (1, name))
        self.assertEqual(self._with_whisper(on), (0, cached))
        # switched off, and on again
        self.assertEqual(self._with_whisper(off)[0], 1)
        self.assertEqual(self._with_whisper(off)[0], 0)
        self.assertEqual(self._with_whisper(on), (1, name))

    def test_the_english_model_stands_in(self):
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        for language in ("en", "de"):
            write_model(models, language)

        def only_english(language_code, **_kwargs):
            if language_code != "en":
                raise ValueError("no model")
            return Net(), {}

        # a language without a model: words of the default model, with every setting
        default = "not used (default model)"
        self.assertEqual(self._with_whisper((True, models), "xx", load=only_english), (1, default))
        self.assertEqual(self._with_whisper((True, models), "xx", load=only_english), (0, default))
        self.assertEqual(self._with_whisper((False,), "xx", load=only_english)[0], 0)
        # one whose default model could not be loaded this time: not kept
        self.assertEqual(self._with_whisper((True, models), "de", load=only_english), (1, default))
        self.assertEqual(self._with_whisper((True, models), "de"), (1, sa.file_name("de")))

    def test_a_cached_file_without_the_language_of_the_alignment(self):
        """Then it is the given one, else the detected one."""
        write_model(self.folder)
        path = os.path.join(self.folder, "t.json")
        for entry, language, given, taken in (
                ('{}', "en", None, False), ('{}', "de", None, True),
                ('{"aligner": "TAG"}', "en", None, True), ('{"aligner": "TAG"}', "de", None, False),
                ('{}', "de", "en", False), ('{}', "en", "de", True),
                # a new entry tells it itself
                ('{"aligned_language": "de"}', "en", "en", True), ('{"aligned_language": "en"}', "de", "de", False)):
            with self.subTest(entry=entry, language=language, given=given), \
                    contextlib.redirect_stdout(io.StringIO()):
                sa.configure(True, self.folder)
                data = {"transcribed_data": [], "detected_language": language,
                        **json.loads(entry.replace("TAG", tag_of("en")))}
                Path(path).write_text(json.dumps(data), encoding="utf-8")
                with patch.object(us.settings, "whisper_align_model", None), \
                        patch.object(us.settings, "language", given):
                    self.assertEqual(us._reusable_transcription(path) is not None, taken)

    def test_a_cached_file_that_cannot_be_replaced(self):
        """The conversion goes on, and the words of the other model that stay in the file
        are not taken for those of this one."""
        models = os.path.join(self.folder, "models")
        os.mkdir(models)
        write_model(models)

        def fail(*_args):
            raise PermissionError(13, "in use")

        def singing():
            us.singing_aligner.configure(True, models)
            return self._transcribe(transcriber, lambda: sa.adapt(Net(), "en"))

        for transcriber in ("whisper", "qwen3"):
            with self.subTest(transcriber=transcriber):
                us.singing_aligner.configure(False)
                self.assertEqual(self._transcribe(transcriber), 1)
                with patch.object(us.conversion_cache.os, "replace", fail), \
                        patch.object(us.conversion_cache, "REPLACE_PAUSE_S", 0):
                    self.assertEqual([singing(), singing()], [1, 1])
                us.singing_aligner.configure(False)
                self.assertEqual(self._transcribe(transcriber), 0)
                self.assertEqual([singing(), singing()], [1, 0])

    def test_a_damaged_cached_file(self):
        """Transcribed again, and the file is good then."""
        us.singing_aligner.configure(False)
        for transcriber in ("whisper", "qwen3"):
            for file in Path(self.folder).glob("*.json"):
                file.write_text("{}", encoding="utf-8")
            self.assertEqual(self._transcribe(transcriber), 1)
            for content in (b"", b'{"transcribed_data": [', b"[]", b"{}", b"\xff\xfe"):
                with self.subTest(transcriber=transcriber, content=content):
                    for file in Path(self.folder).glob("*.json"):
                        file.write_bytes(content)
                    self.assertEqual([self._transcribe(transcriber) for _ in range(2)], [1, 0])

    def test_a_cached_file_of_an_earlier_version(self):
        old = TranscriptionResult.from_json('{"transcribed_data": [], "detected_language": "en"}')
        self.assertEqual(old.aligner, "")


if __name__ == "__main__":
    unittest.main()
