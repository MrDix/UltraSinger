"""Tests for whisper.py"""

import unittest
from unittest.mock import patch, MagicMock

import pytest

from src.modules.Speech_Recognition.TranscribedData import TranscribedData
from src.modules.Speech_Recognition.Whisper import (
    convert_to_transcribed_data,
    number_to_words,
    detect_language_from_audio,
    sung_language,
    transcribe_with_whisper,
    WhisperModel,
)


@pytest.fixture(autouse=True)
def _cuda_build(monkeypatch):
    """Every test starts from a CUDA build of PyTorch, also where the ROCm build is
    installed (Whisper then leaves the GPU); the ROCm tests set torch.version.hip themselves."""
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)


class ConvertToTranscribedDataTest(unittest.TestCase):
    def test_convert_to_transcribed_data(self):
        # Arrange
        result_aligned = {
            "segments": [
                {
                    "words": [
                        {"word": "UltraSinger", "start": 1.23, "end": 2.34, "confidence": 0.95},
                        {"word": "is", "start": 2.34, "end": 3.45, "confidence": 0.9},
                        {"word": "cool!", "start": 3.45, "end": 4.56, "confidence": 0.85},
                    ]
                },
                {
                    "words": [
                        {"word": "And", "start": 4.56, "end": 5.67, "confidence": 0.95},
                        {"word": "will", "start": 5.67, "end": 6.78, "confidence": 0.9},
                        {"word": "be", "start": 6.78, "end": 7.89, "confidence": 0.85},
                        {"word": "better!", "start": 7.89, "end": 9.01, "confidence": 0.8},
                    ]
                },
            ]
        }

        # Words should have space at the end
        expected_output = [
            TranscribedData(word="UltraSinger ", start=1.23, end=2.34, is_hyphen=False, confidence=0.95),
            TranscribedData(word="is ", start=2.34, end=3.45, is_hyphen=False, confidence=0.9),
            TranscribedData(word="cool! ", start=3.45, end=4.56, is_hyphen=False, confidence=0.85),
            TranscribedData(word="And ", start=4.56, end=5.67, is_hyphen=False, confidence=0.95),
            TranscribedData(word="will ", start=5.67, end=6.78, is_hyphen=False, confidence=0.9),
            TranscribedData(word="be ", start=6.78, end=7.89, is_hyphen=False, confidence=0.85),
            TranscribedData(word="better! ", start=7.89, end=9.01, is_hyphen=False, confidence=0.8),
        ]

        # Act
        transcribed_data = convert_to_transcribed_data(result_aligned)

        # Assert
        self.assertEqual(len(transcribed_data), len(expected_output))
        for i in range(len(transcribed_data)):
            self.assertEqual(transcribed_data[i].word, expected_output[i].word)
            self.assertEqual(transcribed_data[i].end, expected_output[i].end)
            self.assertEqual(transcribed_data[i].start, expected_output[i].start)
            self.assertEqual(transcribed_data[i].is_hyphen, expected_output[i].is_hyphen)

    def test_words_with_nothing_to_sing_are_no_notes(self):
        """The music note Whisper writes for an instrumental part and a dash are left out,
        closing punctuation standing alone joins the word before it. None of them has a
        timestamp, and none is reported as a word that needs one."""
        result_aligned = {"segments": [
            {"words": [{"word": "♪"}, {"word": "Pourquoi", "start": 1.0, "end": 1.5, "score": 0.9},
                       {"word": "?"}, {"word": "-"}]},
            {"words": [{"word": "♪"}, {"word": "Allez", "start": 3.0, "end": 3.4, "score": 0.9},
                       {"word": "&", "start": 3.5, "end": 3.6, "score": 0.5}, {"word": "♪"}]},
        ]}

        with patch("builtins.print") as printed:
            transcribed_data = convert_to_transcribed_data(result_aligned)

        self.assertEqual([d.word for d in transcribed_data], ["Pourquoi? ", "Allez ", "& "])
        self.assertEqual([(d.start, d.end) for d in transcribed_data], [(1.0, 1.5), (3.0, 3.4), (3.5, 3.6)])
        printed.assert_not_called()

    def test_a_word_without_timestamp_follows_the_sung_word_before(self):
        """A word without timestamp is placed after the word before it that is sung, not after
        a music note that is left out."""
        result_aligned = {"segments": [{"words": [
            {"word": "Hello", "start": 1.0, "end": 1.5, "score": 0.9}, {"word": "♪"}, {"word": "1990"}]}]}

        with patch("builtins.print") as printed:
            transcribed_data = convert_to_transcribed_data(result_aligned)

        self.assertEqual([d.word for d in transcribed_data], ["Hello ", "1990 "])
        self.assertAlmostEqual(transcribed_data[1].start, 1.6)
        self.assertAlmostEqual(transcribed_data[1].end, 1.7)
        self.assertEqual(printed.call_count, 1)
        self.assertIn('"1990"', printed.call_args.args[0])

    def test_punctuation_joins_a_word_without_timestamp(self):
        """The joined word keeps waiting for its place, which it gets after the word before it."""
        result_aligned = {"segments": [{"words": [
            {"word": "Hello", "start": 1.0, "end": 1.5, "score": 0.9}, {"word": "1990"}, {"word": "?"}]}]}

        with patch("builtins.print") as printed:
            transcribed_data = convert_to_transcribed_data(result_aligned)

        self.assertEqual([d.word for d in transcribed_data], ["Hello ", "1990? "])
        self.assertAlmostEqual(transcribed_data[1].start, 1.6)
        self.assertAlmostEqual(transcribed_data[1].end, 1.7)
        self.assertIn('"1990?"', printed.call_args.args[0])

    def test_first_sung_word_without_timestamp_after_a_music_note(self):
        """A music note left out before it does not count: the word is placed at the beginning."""
        result_aligned = {"segments": [{"words": [
            {"word": "♪"}, {"word": "1990"}, {"word": "la", "start": 2.0, "end": 2.5, "score": 0.9}]}]}

        with patch("builtins.print") as printed:
            transcribed_data = convert_to_transcribed_data(result_aligned)

        self.assertEqual([(d.word, d.start, d.end) for d in transcribed_data],
                         [("1990 ", 0.0, 0.1), ("la ", 2.0, 2.5)])
        self.assertIn("placing it at beginning", printed.call_args.args[0])

    def test_number_to_words_converts(self):
        #Original, test with no language passed
        self.act_and_assert("I have 1 million dollars and 2 cents.", "I have one million dollars and two cents.")
        self.act_and_assert("1 2 3 4 5", "one two three four five")
        self.act_and_assert("1, 2, 3, 4, 5,", "one, two, three, four, five,")
        self.act_and_assert("Hello world 1, 2!. 3. 4? Test 100#",
                            "Hello world one, two!. three. four? Test one hundred#")
        #Test English
        self.act_and_assert("I have 1 million dollars and 2 cents.", "I have one million dollars and two cents.", "en")
        self.act_and_assert("1 2 3 4 5", "one two three four five", "en")
        self.act_and_assert("1, 2, 3, 4, 5,", "one, two, three, four, five,", "en")
        self.act_and_assert("Hello world 1, 2!. 3. 4? Test 100#",
                            "Hello world one, two!. three. four? Test one hundred#", "en")
        #Test German
        self.act_and_assert("1 2 3 4 5", "eins zwei drei vier fünf" ,"de")
        self.act_and_assert("1, 2, 3, 4, 5","eins, zwei, drei, vier, fünf","de")
        self.act_and_assert("Ich habe 1 Million Dollar und 2 Cent.","Ich habe eins Million Dollar und zwei Cent.","de")
        self.act_and_assert("Hallo Welt 1, 2!. 3. 4? Test 100#","Hallo Welt eins, zwei!. drei. vier? Test einhundert#","de")
        #Test Spanish
        self.act_and_assert("1 2 3 4 5","uno dos tres cuatro cinco","es")
        self.act_and_assert("1, 2, 3, 4, 5","uno, dos, tres, cuatro, cinco","es")
        self.act_and_assert("Tengo un millón de dólares y 2 centavos","Tengo un millón de dólares y dos centavos","es")
        self.act_and_assert("Hola mundo 1, 2!. 3. 4? Prueba 100#","Hola mundo uno, dos!. tres. cuatro? Prueba cien#","es")

    def test_number_to_words_converts_only_numbers(self):
        # words are never read as numbers
        self.act_and_assert("True or False, None of it", "True or False, None of it")
        # thousands separators, also with decimals after the other separator
        self.act_and_assert("1,000 times", "one thousand times")
        self.act_and_assert("1.000.000 Mal", "eine Million Mal", "de")
        self.act_and_assert("1,000.50 dollars", "one thousand point five dollars")
        self.act_and_assert("1.000,05 Euro", "eintausend Komma null fünf Euro", "de")
        # ordinals in English, other words with digits stay as they are
        self.act_and_assert("the 1st and the 22nd time", "the first and the twenty-second time")
        self.act_and_assert("back in the 80s with an mp3", "back in the 80s with an mp3")
        self.act_and_assert("der 1st", "der 1st", "de")
        # lists without spaces, one number after the other
        self.act_and_assert("1,2,3", "one,two,three")

    def test_number_to_words_keeps_numbers_of_unknown_languages(self):
        self.act_and_assert("我有 3 个", "我有 3 个", "zh")
        self.act_and_assert("1 2 3", "1 2 3", "yue")

    def act_and_assert(self, text, expected_output, language="en"):
        # Act
        result = number_to_words(text, language)

        # Assert
        self.assertEqual(result, expected_output)


class DetectLanguageFromAudioTest(unittest.TestCase):
    """Tests for detect_language_from_audio (mocked faster-whisper)."""

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_returns_detected_language(self, mock_load_audio, mock_fw_model_cls):
        """Should return the language code from faster-whisper detect_language."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("de", 0.95, [("de", 0.95), ("en", 0.03)])
        mock_fw_model_cls.return_value = mock_model

        result = detect_language_from_audio("/fake/audio.wav", device="cpu")

        self.assertEqual(result, "de")
        mock_model.detect_language.assert_called_once()

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_uses_vad_filter_to_skip_instrumental_intros(self, mock_load_audio, mock_fw_model_cls):
        """detect_language must pass vad_filter=True so long instrumental
        intros (e.g. "unplugged" songs with singing starting after 30s+)
        don't get analyzed as near-silence, which previously produced a
        low-confidence, effectively random language guess."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("de", 0.9, [("de", 0.9)])
        mock_fw_model_cls.return_value = mock_model

        detect_language_from_audio("/fake/audio.wav", device="cpu")

        _args, kwargs = mock_model.detect_language.call_args
        self.assertTrue(kwargs.get("vad_filter"))

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_with_confidence_returns_probability(self, mock_load_audio, mock_fw_model_cls):
        """detect_language_with_confidence also returns Whisper's probability."""
        import numpy as np
        from modules.Speech_Recognition.Whisper import detect_language_with_confidence
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("es", 0.54, [("es", 0.54), ("it", 0.30)])
        mock_fw_model_cls.return_value = mock_model

        language, probability = detect_language_with_confidence("/fake/audio.wav")

        self.assertEqual(language, "es")
        self.assertAlmostEqual(probability, 0.54)

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_returns_english_for_english_audio(self, mock_load_audio, mock_fw_model_cls):
        """Should return 'en' for English audio."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("en", 0.99, [("en", 0.99)])
        mock_fw_model_cls.return_value = mock_model

        result = detect_language_from_audio("/fake/audio.wav")

        self.assertEqual(result, "en")

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_low_confidence_core_language_kept_but_warned(self, mock_load_audio, mock_fw_model_cls):
        """A low-confidence 'en' guess (e.g. from an instrumental-only
        window) must NOT be silently trusted just because 'en' is a core
        language -- previously only non-core low-confidence guesses were
        flagged. The (possibly wrong) language is still returned since we
        have no better guess without --language, but a warning must fire."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("en", 0.31, [("en", 0.31), ("de", 0.28)])
        mock_fw_model_cls.return_value = mock_model

        result = detect_language_from_audio("/fake/audio.wav")

        self.assertEqual(result, "en")

    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_low_confidence_non_core_language_falls_back_to_english(
        self, mock_load_audio, mock_fw_model_cls
    ):
        """Existing behavior preserved: low confidence + non-core language
        still falls back to English."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)

        mock_model = MagicMock()
        mock_model.detect_language.return_value = ("cy", 0.2, [("cy", 0.2)])
        mock_fw_model_cls.return_value = mock_model

        result = detect_language_from_audio("/fake/audio.wav")

        self.assertEqual(result, "en")

    @patch("ctranslate2.get_supported_compute_types", return_value={"float16", "int8", "float32"})
    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_uses_the_compute_type_of_the_transcription(self, mock_load_audio, mock_fw_model_cls, _supported):
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)
        mock_fw_model_cls.return_value.detect_language.return_value = ("de", 0.9, [("de", 0.9)])

        detect_language_from_audio("/fake/audio.wav", device="cuda", compute_type="int8")
        self.assertEqual(mock_fw_model_cls.call_args.kwargs["compute_type"], "int8")
        detect_language_from_audio("/fake/audio.wav", device="cuda")
        self.assertEqual(mock_fw_model_cls.call_args.kwargs["compute_type"], "float16")

    @patch("ctranslate2.get_supported_compute_types", return_value={"float16", "int8", "float32"})
    @patch("faster_whisper.WhisperModel")
    @patch("whisperx.load_audio")
    def test_gpu_without_float16_falls_back(self, mock_load_audio, mock_fw_model_cls, _supported):
        """On older GPUs without efficient float16 the detection must still
        work, or the synced-lyrics fast path is lost."""
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)
        model = MagicMock()
        model.detect_language.return_value = ("de", 0.9, [("de", 0.9)])

        def create(name, device, device_index, compute_type):
            if compute_type == "float16":
                raise ValueError("Requested float16 compute type, but the target device or backend "
                                 "do not support efficient float16 computation.")
            return model

        mock_fw_model_cls.side_effect = create

        self.assertEqual(detect_language_from_audio("/fake/audio.wav", device="cuda"), "de")
        self.assertEqual(mock_fw_model_cls.call_args.kwargs["compute_type"], "auto")


class TorchLoadOverrideTest(unittest.TestCase):
    """torch.load unpickles any object only while WhisperX loads its own models;
    everything else (such as a downloaded segmentation model) keeps weights_only."""

    def setUp(self):
        import os
        import tempfile
        import torch
        from fractions import Fraction

        fd, self.path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        self.addCleanup(os.remove, self.path)
        # a Fraction is no tensor or plain value: weights_only=True refuses to unpickle it
        self.value = Fraction(1, 3)
        torch.save({"value": self.value}, self.path)

    def load(self, **kwargs):
        import torch
        return torch.load(self.path, **kwargs)

    def assert_torch_load_is_safe(self):
        import pickle
        import torch

        self.assertIs(torch.load, torch.serialization.load)
        with self.assertRaises(pickle.UnpicklingError):
            self.load(weights_only=True)
        with self.assertRaises(pickle.UnpicklingError):
            self.load()  # the default of PyTorch 2.6+

    def test_import_leaves_torch_load_alone(self):
        import modules.Speech_Recognition.Whisper  # noqa: F401 - both names the module is imported under
        import src.modules.Speech_Recognition.Whisper  # noqa: F401
        self.assert_torch_load_is_safe()

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_only_whisperx_models_are_unpickled(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        import pickle
        import numpy as np

        loaded = {}

        def load_model(*args, **kwargs):
            loaded["vad"] = self.load()  # older pyannote versions do not pass weights_only
            with self.assertRaises(pickle.UnpicklingError):
                self.load(weights_only=True)  # an explicit choice is kept
            model = MagicMock()
            model.detect_language.return_value = "en"
            model.transcribe.return_value = {"segments": [{"text": "la", "start": 0.0, "end": 1.0}],
                                             "language": "en"}
            return model

        def load_align_model(*args, **kwargs):
            loaded["align"] = self.load()
            return MagicMock(), {}

        mock_load_model.side_effect = load_model
        mock_load_align_model.side_effect = load_align_model
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)
        mock_align.return_value = {"segments": []}

        transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cpu")

        self.assertEqual(loaded, {"vad": {"value": self.value}, "align": {"value": self.value}})
        self.assert_torch_load_is_safe()

    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_restored_when_the_model_load_fails(self, mock_load_model, mock_load_audio):
        mock_load_model.side_effect = RuntimeError("no model")
        with self.assertRaises(RuntimeError):
            transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cpu")
        self.assert_torch_load_is_safe()


class TranscribeWithWhisperErrorsTest(unittest.TestCase):
    """Errors reach the caller as they are, also without a message."""

    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_errors_without_arguments_are_passed_on(self, mock_load_model, mock_load_audio):
        for error in (RuntimeError(), ValueError()):
            with self.subTest(error=type(error).__name__):
                mock_load_model.side_effect = error
                with self.assertRaises(type(error)) as raised:
                    transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cpu")
                self.assertIs(raised.exception, error)


class TranscribeWithWhisperAlignModelTest(unittest.TestCase):
    """Tests that the resolved language is threaded into load_align_model,
    and that unsupported languages degrade gracefully instead of crashing."""

    def _mock_transcription(self, mock_load_model, mock_load_audio, detected_language):
        import numpy as np
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)
        mock_model = MagicMock()
        mock_model.detect_language.return_value = detected_language
        mock_model.model.detect_language.return_value = (detected_language, 0.9, [])
        # a language outside the core ones is detected again in the singing: none is found here
        vad = patch("faster_whisper.vad.get_speech_timestamps", return_value=[])
        vad.start()
        self.addCleanup(vad.stop)
        mock_model.transcribe.return_value = {
            "segments": [{"text": "hallo welt"}],
            "language": detected_language,
        }
        mock_load_model.return_value = mock_model

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_detected_language_passed_to_align_model(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        """The language Whisper detected (not a hardcoded 'en') must reach
        load_align_model's language_code argument."""
        self._mock_transcription(mock_load_model, mock_load_audio, "de")
        mock_load_align_model.return_value = (MagicMock(), MagicMock())
        mock_align.return_value = {"segments": []}

        transcribe_with_whisper(
            "/fake/audio.wav", WhisperModel.TINY, device="cpu", language=None,
        )

        mock_load_align_model.assert_called_once_with(
            language_code="de", device="cpu", model_name=None
        )

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_explicit_language_passed_to_align_model(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        """When --language is set explicitly it must be used for alignment,
        even if Whisper's own detection disagrees."""
        self._mock_transcription(mock_load_model, mock_load_audio, "en")
        mock_load_align_model.return_value = (MagicMock(), MagicMock())
        mock_align.return_value = {"segments": []}

        transcribe_with_whisper(
            "/fake/audio.wav", WhisperModel.TINY, device="cpu", language="de",
        )

        mock_load_align_model.assert_called_once_with(
            language_code="de", device="cpu", model_name=None
        )

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_unsupported_language_falls_back_to_english(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        """If WhisperX has no default wav2vec2 model for the detected
        language, we must retry with English instead of crashing."""
        self._mock_transcription(mock_load_model, mock_load_audio, "xx")
        mock_load_align_model.side_effect = [
            ValueError("No default align-model for language: xx"),
            (MagicMock(), MagicMock()),
        ]
        mock_align.return_value = {"segments": []}

        result = transcribe_with_whisper(
            "/fake/audio.wav", WhisperModel.TINY, device="cpu", language=None,
        )

        self.assertEqual(mock_load_align_model.call_count, 2)
        first_call, second_call = mock_load_align_model.call_args_list
        self.assertEqual(
            first_call.kwargs,
            {"language_code": "xx", "device": "cpu", "model_name": None},
        )
        self.assertEqual(
            second_call.kwargs,
            {"language_code": "en", "device": "cpu", "model_name": None},
        )
        # Detected language is still reported as "xx" -- only the alignment
        # model silently degrades, transcription/lyrics metadata is untouched.
        self.assertEqual(result.detected_language, "xx")

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_custom_align_model_error_is_not_swallowed(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        """If the user explicitly requested a custom --whisper_align_model
        and it fails, we must not silently substitute English -- the user
        asked for a specific model, so surface the error."""
        self._mock_transcription(mock_load_model, mock_load_audio, "xx")
        mock_load_align_model.side_effect = ValueError("bad custom model")

        with self.assertRaises(ValueError):
            transcribe_with_whisper(
                "/fake/audio.wav", WhisperModel.TINY, device="cpu",
                language=None, alignment_model="some/custom-model",
            )

        mock_load_align_model.assert_called_once_with(
            language_code="xx", device="cpu", model_name="some/custom-model"
        )


class SungLanguageTest(unittest.TestCase):
    """The language of the song: a language outside the core languages, found in the first
    30 s of a vocal track (an instrumental intro is near silence there), is detected again
    on the first 30 s of singing."""

    @staticmethod
    def _detect(first, sung="en", singing=((2, 4), (6, 9)), vad_error=None):
        """sung_language on ten samples, with the voice activity detection finding ``singing``."""
        import numpy as np

        pipeline = MagicMock()
        pipeline.detect_language.return_value = first
        pipeline.model.detect_language.return_value = (sung, 0.95, [(sung, 0.95)])
        speech = [{"start": start, "end": end} for start, end in singing]
        with patch("faster_whisper.vad.get_speech_timestamps", side_effect=vad_error, return_value=speech) as vad, \
                patch("builtins.print") as printed:
            language = sung_language(pipeline, np.arange(10, dtype=np.float32))
        return language, pipeline, vad, printed

    def test_core_language_of_the_first_30_s_is_kept(self):
        language, pipeline, vad, _ = self._detect("de")
        self.assertEqual(language, "de")
        vad.assert_not_called()
        pipeline.model.detect_language.assert_not_called()

    def test_other_language_is_detected_again_on_the_singing(self):
        language, pipeline, _, printed = self._detect("nn", "en")
        self.assertEqual(language, "en")
        (singing,), kwargs = pipeline.model.detect_language.call_args
        self.assertEqual(singing.tolist(), [2, 3, 6, 7, 8])
        self.assertEqual(kwargs, {})
        self.assertIn("first 30 s of singing", printed.call_args.args[0])

    def test_other_language_confirmed_by_the_singing(self):
        language, _, _, printed = self._detect("sv", "sv")
        self.assertEqual(language, "sv")
        printed.assert_not_called()

    def test_first_detection_stands_without_singing(self):
        language, pipeline, _, printed = self._detect("nn", singing=())
        self.assertEqual(language, "nn")
        pipeline.model.detect_language.assert_not_called()
        printed.assert_not_called()

    def test_first_detection_stands_when_the_second_fails(self):
        error = RuntimeError("Applying the VAD filter requires the onnxruntime package")
        language, _, _, printed = self._detect("nn", vad_error=error)
        self.assertEqual(language, "nn")
        self.assertIn("could not be detected in the singing", printed.call_args.args[0])
        self.assertIn("onnxruntime", printed.call_args.args[0])


class TranscribeWithWhisperLanguageTest(unittest.TestCase):
    """The transcription runs in the language found before it."""

    @staticmethod
    def _run(model, language):
        import numpy as np

        pipeline = MagicMock()
        pipeline.detect_language.return_value = "nn"
        pipeline.model.detect_language.return_value = ("en", 0.95, [("en", 0.95)])
        pipeline.transcribe.side_effect = lambda audio, batch_size, language: {
            "segments": [], "language": language or "en"}
        with patch("whisperx.load_model", return_value=pipeline), \
                patch("whisperx.load_audio", return_value=np.zeros(16000, dtype=np.float32)), \
                patch("faster_whisper.vad.get_speech_timestamps", return_value=[{"start": 0, "end": 16000}]), \
                patch("whisperx.load_align_model", return_value=(MagicMock(), {})), \
                patch("whisperx.align", return_value={"segments": []}), \
                patch("builtins.print"):
            result = transcribe_with_whisper("/fake/audio.wav", model, device="cpu", language=language)
        return pipeline, result

    def test_detected_language_is_transcribed_in(self):
        pipeline, result = self._run(WhisperModel.LARGE_V2, None)
        self.assertEqual(pipeline.transcribe.call_args.kwargs["language"], "en")
        self.assertEqual(result.detected_language, "en")

    def test_given_language_is_not_detected(self):
        pipeline, result = self._run(WhisperModel.LARGE_V2, "de")
        pipeline.detect_language.assert_not_called()
        self.assertEqual(pipeline.transcribe.call_args.kwargs["language"], "de")

    def test_english_only_model_is_not_asked(self):
        pipeline, result = self._run(WhisperModel.TINY_EN, None)
        pipeline.detect_language.assert_not_called()
        self.assertIsNone(pipeline.transcribe.call_args.kwargs["language"])
        self.assertEqual(result.detected_language, "en")


class TranscribeWithWhisperReleasesModelsTest(unittest.TestCase):
    """The models are dropped when the transcription is done, also when a
    library keeps the call's frame alive (as a stored traceback of a failed
    optional import does)."""

    @patch("whisperx.align")
    @patch("whisperx.load_align_model")
    @patch("whisperx.load_audio")
    @patch("whisperx.load_model")
    def test_models_dropped_although_the_frame_is_kept(
        self, mock_load_model, mock_load_audio, mock_load_align_model, mock_align
    ):
        import sys
        import weakref
        import numpy as np

        kept_frames, models = [], []

        class Model:
            def detect_language(self, audio):
                return "en"

            def transcribe(self, audio, batch_size, language):
                return {"segments": [], "language": "en"}

        def load_model(*args, **kwargs):
            frame = sys._getframe(1)
            while frame.f_code.co_name != "transcribe_with_whisper":
                frame = frame.f_back
            kept_frames.append(frame)
            model = Model()
            models.append(weakref.ref(model))
            return model

        mock_load_model.side_effect = load_model
        mock_load_audio.return_value = np.zeros(16000, dtype=np.float32)
        mock_load_align_model.return_value = (MagicMock(), MagicMock())
        mock_align.return_value = {"segments": []}

        transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cpu")

        self.assertIsNone(kept_frames[0].f_locals["loaded_whisper_model"])
        self.assertIsNone(models[0]())

    def test_alignment_model_dropped_although_the_frame_is_kept(self):
        import sys
        import weakref
        import numpy as np
        from src.modules.Speech_Recognition.Whisper import align_segments

        kept_frames, models = [], []

        class AlignModel:
            pass

        def load_align_model(*args, **kwargs):
            frame = sys._getframe(1)
            while frame.f_code.co_name != "align_segments":
                frame = frame.f_back
            kept_frames.append(frame)
            model = AlignModel()
            models.append(weakref.ref(model))
            return model, {}

        def align(*args, **kwargs):  # a plain function: a mock would keep the model in its call list
            return {"segments": []}

        with patch("whisperx.load_align_model", new=load_align_model), patch("whisperx.align", new=align):
            align_segments([{"text": "la", "start": 0.0, "end": 1.0}], np.zeros(16000, dtype=np.float32),
                           "en", "cpu", keep_numbers=True)

        self.assertIsNone(kept_frames[0].f_locals["model_a"])
        self.assertIsNone(models[0]())


class WhisperOnRocmTest(unittest.TestCase):
    """With the ROCm (AMD) build of PyTorch the Whisper model, which runs in
    CTranslate2, uses the CPU with int8; the alignment keeps the GPU."""

    def setUp(self):
        import torch

        rocm = patch.object(torch.version, "hip", "7.2.26015", create=True)
        rocm.start()
        self.addCleanup(rocm.stop)

    def test_device_and_compute_type(self):
        from src.modules.Speech_Recognition.Whisper import whisper_device

        self.assertEqual(whisper_device("cuda", None), ("cpu", "int8"))
        self.assertEqual(whisper_device("cuda", "float16"), ("cpu", "int8"))
        self.assertEqual(whisper_device("cpu", None), ("cpu", "int8"))
        self.assertEqual(whisper_device("cpu", "float32"), ("cpu", "float32"))

    def test_cuda_build_keeps_the_gpu(self):
        import torch
        from src.modules.Speech_Recognition.Whisper import whisper_device

        with patch.object(torch.version, "hip", None, create=True), \
                patch("ctranslate2.get_supported_compute_types", return_value={"float16", "int8", "float32"}):
            self.assertEqual(whisper_device("cuda", None), ("cuda", "float16"))
            self.assertEqual(whisper_device("cuda", "int8"), ("cuda", "int8"))


    @patch("whisperx.load_audio")
    @patch("faster_whisper.WhisperModel")
    def test_language_detection_on_the_cpu(self, mock_model_class, mock_load_audio):
        mock_model_class.return_value.detect_language.return_value = ("en", 0.9, [("en", 0.9)])
        with patch("builtins.print"):
            detect_language_from_audio("/fake/audio.wav", device="cuda")
        mock_model_class.assert_called_once_with("tiny", device="cpu", device_index=0, compute_type="int8")

    def test_transcription_on_the_cpu_and_alignment_on_the_gpu(self):
        import numpy as np

        pipeline = MagicMock()
        pipeline.transcribe.return_value = {"segments": [{"text": "hello"}], "language": "en"}
        with patch("whisperx.load_model", return_value=pipeline) as load_model, \
                patch("whisperx.load_audio", return_value=np.zeros(16000, dtype=np.float32)), \
                patch("whisperx.load_align_model", return_value=(MagicMock(), {})) as load_align_model, \
                patch("whisperx.align", return_value={"segments": []}), \
                patch("torch.cuda.empty_cache"), patch("builtins.print"):
            transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cuda", language="en",
                                    compute_type="float16")
        self.assertEqual(load_model.call_args.kwargs["device"], "cpu")
        self.assertEqual(load_model.call_args.kwargs["compute_type"], "int8")
        self.assertEqual(load_align_model.call_args.kwargs["device"], "cuda")


class WhisperGpuIndexTest(unittest.TestCase):
    """Whisper and the VAD model of WhisperX run on the GPU the start chose
    (another one than GPU 0 when the PyTorch build does not support GPU 0)."""

    def test_transcription_on_the_chosen_gpu(self):
        import numpy as np

        pipeline = MagicMock()
        pipeline.transcribe.return_value = {"segments": [{"text": "hello"}], "language": "en"}
        with patch("whisperx.load_model", return_value=pipeline) as load_model, \
                patch("whisperx.load_audio", return_value=np.zeros(16000, dtype=np.float32)), \
                patch("whisperx.load_align_model", return_value=(MagicMock(), {})), \
                patch("whisperx.align", return_value={"segments": []}), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1), \
                patch("torch.cuda.empty_cache"), patch("builtins.print"):
            transcribe_with_whisper("/fake/audio.wav", WhisperModel.TINY, device="cuda", language="en",
                                    compute_type="float16")
        self.assertEqual((load_model.call_args.kwargs["device"], load_model.call_args.kwargs["device_index"]),
                         ("cuda", 1))

    @patch("whisperx.load_audio")
    @patch("faster_whisper.WhisperModel")
    def test_language_detection_on_the_chosen_gpu(self, mock_model_class, mock_load_audio):
        mock_model_class.return_value.detect_language.return_value = ("en", 0.9, [("en", 0.9)])
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1), patch("builtins.print"):
            detect_language_from_audio("/fake/audio.wav", device="cuda", compute_type="float16")
        mock_model_class.assert_called_once_with("tiny", device="cuda", device_index=1, compute_type="float16")

    def test_the_cpu_has_index_0(self):
        from src.modules.Speech_Recognition.Whisper import _index

        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1):
            self.assertEqual((_index("cpu"), _index("cuda")), (0, 1))


class WhisperComputeTypeTest(unittest.TestCase):
    """The default on a GPU is float16, where the GPU computes it efficiently."""

    def _default(self, **supported):
        import torch
        from src.modules.Speech_Recognition.Whisper import whisper_device

        with patch.object(torch.version, "hip", None, create=True), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=1), \
                patch("ctranslate2.get_supported_compute_types", **supported) as asked:
            device, compute_type = whisper_device("cuda", None)
        # the GPU the start chose
        asked.assert_called_once_with("cuda", 1)
        self.assertEqual(device, "cuda")
        return compute_type

    def test_float16(self):
        self.assertEqual(self._default(return_value={"float16", "int8_float16", "int8", "float32"}), "float16")

    def test_gpu_without_efficient_float16(self):
        """Compute capability 6.1: int8, as the error message of the transcription used to ask for."""
        self.assertEqual(self._default(return_value={"int8", "int8_float32", "float32"}), "int8")

    def test_gpu_with_float32_only(self):
        self.assertEqual(self._default(return_value={"float32"}), "float32")

    def test_unknown_stays_float16(self):
        self.assertEqual(self._default(side_effect=RuntimeError("CUDA driver")), "float16")
        self.assertEqual(self._default(return_value=set()), "float16")

    def test_the_cpu_and_a_given_type_ask_nothing(self):
        from src.modules.Speech_Recognition.Whisper import whisper_device

        with patch("ctranslate2.get_supported_compute_types") as asked:
            self.assertEqual(whisper_device("cpu", None), ("cpu", "int8"))
            self.assertEqual(whisper_device("cuda", "float32"), ("cuda", "float32"))
        asked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
