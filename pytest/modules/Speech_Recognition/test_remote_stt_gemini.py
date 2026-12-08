"""Tests for remote speech-to-text with the hosted multimodal model provider.

All ``requests`` calls are mocked -- no real network access happens here.
"""

import base64
import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import requests
import soundfile as sf

from src.modules.Speech_Recognition import remote_stt
from src.modules.Speech_Recognition.remote_stt import (
    GEMINI_API_BASE_URL,
    GEMINI_DEFAULT_MODEL,
    GEMINI_PROMPT,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDERS,
    UPLOAD_SAMPLE_RATE,
    _cut_points,
    gemini_model_id,
    gives_word_times,
    transcribe_remote,
)

_POST = "src.modules.Speech_Recognition.remote_stt.requests.post"
_SLEEP = "src.modules.Speech_Recognition.remote_stt.time.sleep"


def _audio_file(seconds=1.0, gap=None) -> str:
    """A 16 kHz mono WAV of a tone (silent from ``gap`` = (start s, end s))."""
    t = np.arange(int(seconds * UPLOAD_SAMPLE_RATE)) / UPLOAD_SAMPLE_RATE
    samples = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    if gap is not None:
        samples[int(gap[0] * UPLOAD_SAMPLE_RATE):int(gap[1] * UPLOAD_SAMPLE_RATE)] = 0.0
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(path, samples.astype(np.float32), UPLOAD_SAMPLE_RATE)
    return path


def _response(status=200, body=None, headers=None, text=None):
    response = MagicMock()
    response.status_code = status
    response.headers = headers or {}
    if body is None:
        response.json.side_effect = ValueError("no JSON")
    else:
        response.json.return_value = body
    response.text = text if text is not None else str(body)
    return response


def _answer(text, finish="STOP", parts=None):
    return {"candidates": [{"content": {"parts": parts if parts is not None else [{"text": text}]},
                            "finishReason": finish}]}


def _error(status, code_name, message):
    return {"error": {"code": status, "status": code_name, "message": message}}


class _GeminiTestCase(unittest.TestCase):
    def setUp(self):
        self.audio_path = _audio_file()

    def tearDown(self):
        os.remove(self.audio_path)

    def _transcribe(self, **overrides):
        kwargs = dict(audio_path=self.audio_path, api_base_url=GEMINI_API_BASE_URL, api_key="test-key",
                      model=GEMINI_DEFAULT_MODEL, language="en", retry_wait=1, retry_max=2,
                      provider=PROVIDER_GEMINI)
        kwargs.update(overrides)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = transcribe_remote(**kwargs)
        self.output = out.getvalue()
        return result


class TestProviders(unittest.TestCase):
    def test_choices_and_word_times(self):
        self.assertEqual(PROVIDERS, ("gemini", "openai-compatible"))  # the default first
        self.assertTrue(gives_word_times(PROVIDER_OPENAI_COMPATIBLE))
        self.assertFalse(gives_word_times(PROVIDER_GEMINI))

    def test_model_ids(self):
        self.assertEqual(gemini_model_id(""), GEMINI_DEFAULT_MODEL)
        self.assertEqual(gemini_model_id(None), GEMINI_DEFAULT_MODEL)
        self.assertEqual(gemini_model_id(" models/gemini-2.5-flash "), "gemini-2.5-flash")
        for model in ("../files", "a/b", "x?key=1", "m:streamGenerateContent", "-x", "a b"):
            with self.subTest(model=model):
                self.assertIsNone(gemini_model_id(model))

    def test_unknown_provider_fails_open(self):
        path = _audio_file()
        try:
            with patch(_POST) as post, contextlib.redirect_stdout(io.StringIO()) as out:
                result = transcribe_remote(path, GEMINI_API_BASE_URL, "key", "m", provider="other")
            self.assertIsNone(result)
            post.assert_not_called()
            self.assertIn("unknown provider", out.getvalue())
        finally:
            os.remove(path)


class TestRequest(_GeminiTestCase):
    @patch(_POST)
    def test_request_body_and_headers(self, post):
        post.return_value = _response(body=_answer("hello world"))
        self._transcribe(model="models/gemini-flash-latest")
        post.assert_called_once()
        args, kwargs = post.call_args
        self.assertEqual(args[0], f"{GEMINI_API_BASE_URL}/models/gemini-flash-latest:generateContent")
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], "test-key")
        self.assertNotIn("key=", args[0])  # the key never goes into the URL
        body = kwargs["json"]
        self.assertEqual(body["generationConfig"], {"temperature": 0})
        audio, prompt = body["contents"][0]["parts"]
        self.assertEqual(audio["inline_data"]["mime_type"], "audio/flac")
        # the mono 16 kHz FLAC copy, not the WAV itself
        samples, rate = sf.read(io.BytesIO(base64.b64decode(audio["inline_data"]["data"])))
        self.assertEqual((rate, samples.ndim), (UPLOAD_SAMPLE_RATE, 1))
        self.assertEqual(prompt, {"text": GEMINI_PROMPT})
        self.assertIn("one sung line per line", GEMINI_PROMPT)
        self.assertIn("repeated parts every time", GEMINI_PROMPT)

    @patch(_POST)
    def test_the_temporary_copy_is_removed(self, post):
        post.return_value = _response(body=_answer("hello"))
        made = []
        upload_copy = remote_stt._upload_copy

        def tracked(path):
            made.append(upload_copy(path))
            return made[-1]

        with patch.object(remote_stt, "_upload_copy", side_effect=tracked):
            self._transcribe()
        self.assertTrue(made[0])
        self.assertFalse(os.path.exists(made[0]))

    @patch(_POST)
    def test_an_empty_model_takes_the_default(self, post):
        post.return_value = _response(body=_answer("hello"))
        self._transcribe(model="")
        self.assertIn(f"/models/{GEMINI_DEFAULT_MODEL}:generateContent", post.call_args.args[0])

    @patch(_POST)
    def test_a_model_id_that_would_change_the_path_is_refused(self, post):
        for model in ("../files", "a/b", "x?key=1", "m:streamGenerateContent"):
            with self.subTest(model=model):
                self.assertIsNone(self._transcribe(model=model))
        post.assert_not_called()

    @patch(_POST)
    def test_no_key_sends_nothing(self, post):
        self.assertIsNone(self._transcribe(api_key=""))
        post.assert_not_called()


class TestAnswer(_GeminiTestCase):
    @patch(_POST)
    def test_lines_become_segments_without_words(self, post):
        post.return_value = _response(body=_answer("```\nfirst line here\n\n  second line  \n```\n"))
        result = self._transcribe()
        self.assertEqual(result.segments, ["first line here", "second line"])
        self.assertEqual(result.words, [])
        self.assertEqual(result.text, "first line here\nsecond line")
        self.assertEqual(result.lines(), "first line here\nsecond line")

    @patch(_POST)
    def test_thought_parts_are_left_out(self, post):
        post.return_value = _response(body=_answer(None, parts=[
            {"text": "Let me listen carefully.", "thought": True}, {"text": "sung line one\nsung line two"}]))
        self.assertEqual(self._transcribe().segments, ["sung line one", "sung line two"])

    @patch(_POST)
    def test_parts_are_joined_as_they_come(self, post):
        # a part may end within a word or a line
        post.return_value = _response(body=_answer(None, parts=[{"text": "hello wor"}, {"text": "ld\nagain"},
                                                                {"text": " and again\n"}]))
        self.assertEqual(self._transcribe().segments, ["hello world", "again and again"])

    @patch(_POST)
    def test_lines_that_are_only_a_marker_are_dropped(self, post):
        post.return_value = _response(body=_answer(
            "[Verse 1]\nfirst sung line\n(instrumental)\n  (Chorus)  \n[Chorus] (x2)\n{Bridge}\n"
            "we sing (oh yeah) along\n(here we go) again\n[Outro]"))
        self.assertEqual(self._transcribe().segments,
                         ["first sung line", "we sing (oh yeah) along", "(here we go) again"])
        self.assertIn("section labels", GEMINI_PROMPT)

    @patch(_POST)
    def test_sung_backing_vocals_in_parentheses_stay(self, post):
        post.return_value = _response(body=_answer(
            "(ooh ooh)\n(Ooh, ooh)\n(Yeah) (yeah)\n(na na na na)\n(guitar solo plays) la la\n"
            "(Chorus)\n(Instrumental)\n[Verse 1]\n(Chorus x2)\n(Verse 2: repeat)\n(2x)\n(×2)\n"
            "(PRE-CHORUS)\n(Intro) (Music)\n{Bridge 2}\n[Chorus] (ooh)"))
        self.assertEqual(self._transcribe().segments,
                         ["(ooh ooh)", "(Ooh, ooh)", "(Yeah) (yeah)", "(na na na na)", "(guitar solo plays) la la",
                          "[Chorus] (ooh)"])

    def test_marker_probes(self):
        for line in ("(Guitar solo)", "(Piano)", "(drums)", "(Bass intro)", "(Sax solo 2)", "(Synth & strings)",
                     "(Music!)", "(...Music...)", "(Chorus?)", "(…instrumental…)", "()", "(...)",
                     "( … )", "(Keys) [Interlude]"):
            with self.subTest(line=line):
                self.assertEqual(remote_stt._lyric_lines(line), [])
        for line in ("(ooh ooh)", "(so low)", "(Break it down)", "(chorus of angels)", "(Yeah!)", "(oh, oh?)",
                     "(guitar man)"):
            with self.subTest(line=line):
                self.assertEqual(remote_stt._lyric_lines(line), [line])

    @patch(_POST)
    def test_no_key_names_the_option_of_the_chosen_provider(self, post):
        self.assertIsNone(self._transcribe(api_key=None))
        self.assertIn("--remote_stt_gemini_api_key", self.output)
        self.assertIn("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", self.output)
        self.assertIsNone(self._transcribe(api_key="", provider=PROVIDER_OPENAI_COMPATIBLE))
        self.assertIn("--remote_stt_api_key", self.output)
        self.assertIn("ULTRASINGER_REMOTE_STT_API_KEY", self.output)
        self.assertNotIn("GEMINI", self.output)
        post.assert_not_called()

    @patch(_POST)
    def test_an_answer_of_markers_only_is_empty(self, post):
        post.return_value = _response(body=_answer("[Instrumental]\n(music)"))
        self.assertIsNone(self._transcribe())
        self.assertIn("empty transcript", self.output)

    @patch(_POST)
    def test_stopped_answers_are_failures(self, post):
        for finish, why in (("RECITATION", "reproduced lyrics"), ("SAFETY", "safety filter"),
                            ("MAX_TOKENS", "cut off"), ("OTHER", "no complete transcription")):
            with self.subTest(finish=finish):
                post.return_value = _response(body=_answer("some partial lyrics", finish=finish))
                self.assertIsNone(self._transcribe())
                self.assertIn(finish, self.output)
                self.assertIn(why, self.output)
                self.assertEqual(len(self.output.strip().splitlines()), 1)

    @patch(_POST)
    def test_empty_answers_are_failures(self, post):
        for body in (_answer(""), _answer("\n  \n"), _answer(None, parts=[]), {"candidates": []}, {},
                     {"promptFeedback": {"blockReason": "OTHER"}}):
            with self.subTest(body=body):
                post.return_value = _response(body=body)
                self.assertIsNone(self._transcribe())
        self.assertIn("blocked: OTHER", self.output)

    @patch(_POST)
    def test_a_body_that_is_no_json(self, post):
        post.return_value = _response(body=None, text="<html>")
        self.assertIsNone(self._transcribe())
        self.assertIn("parse error", self.output)


class TestHttpErrors(_GeminiTestCase):
    @patch(_SLEEP)
    @patch(_POST)
    def test_quota_exhausted_is_tried_again_then_fails_open(self, post, sleep):
        post.return_value = _response(429, _error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric"))
        self.assertIsNone(self._transcribe(retry_max=2))
        self.assertEqual(post.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        last = self.output.strip().splitlines()[-1]
        self.assertIn("HTTP 429 RESOURCE_EXHAUSTED (quota or rate limit exhausted): Quota exceeded", last)

    @patch(_SLEEP)
    @patch(_POST)
    def test_rate_limit_then_success(self, post, sleep):
        post.side_effect = [_response(429, _error(429, "RESOURCE_EXHAUSTED", "slow down"), {"Retry-After": "7"}),
                            _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe().segments, ["hello"])
        sleep.assert_called_once_with(7.0)

    @patch(_SLEEP)
    @patch(_POST)
    def test_the_providers_retry_delay_is_honoured(self, post, sleep):
        error = _error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric requests per minute")
        error["error"]["details"] = [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "10"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "38s"}]
        post.side_effect = [_response(429, error), _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe(retry_wait=60).segments, ["hello"])
        sleep.assert_called_once_with(38.0)

    @patch(_SLEEP)
    @patch(_POST)
    def test_no_retry_when_another_try_cannot_help(self, post, sleep):
        def error(details):
            body = _error(429, "RESOURCE_EXHAUSTED", "Quota exceeded")
            body["error"]["details"] = details
            return body

        quota = "type.googleapis.com/google.rpc.QuotaFailure"
        retry = "type.googleapis.com/google.rpc.RetryInfo"
        for case, details in (
                ("per day", [{"@type": quota, "violations": [
                    {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "50"}]},
                    {"@type": retry, "retryDelay": "20s"}]),
                ("zero limit", [{"@type": quota, "violations": [
                    {"quotaId": "GenerateContentInputTokensPerModelPerMinute", "quotaValue": "0"}]}]),
                ("long delay", [{"@type": retry, "retryDelay": "3600s"}])):
            with self.subTest(case=case):
                post.reset_mock()
                post.return_value = _response(429, error(details))
                self.assertIsNone(self._transcribe(retry_max=3))
                post.assert_called_once()
                self.assertIn("another try cannot help", self.output)
                self.assertIn("HTTP 429 RESOURCE_EXHAUSTED", self.output)
        sleep.assert_not_called()

    @patch(_SLEEP)
    @patch(_POST)
    def test_a_retry_after_header_above_the_cap_is_no_retry(self, post, sleep):
        post.return_value = _response(429, _error(429, "RESOURCE_EXHAUSTED", "slow down"), {"Retry-After": "3600"})
        self.assertIsNone(self._transcribe(retry_max=3))
        post.assert_called_once()
        sleep.assert_not_called()
        self.assertIn("another try cannot help", self.output)
        # the provider's RetryInfo comes first; a shorter valid header is honoured
        error = _error(429, "RESOURCE_EXHAUSTED", "slow down")
        error["error"]["details"] = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "12s"}]
        post.reset_mock()
        post.side_effect = [_response(429, error, {"Retry-After": "3600"}), _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe().segments, ["hello"])
        sleep.assert_called_once_with(12.0)
        sleep.reset_mock()
        post.side_effect = [_response(503, _error(503, "UNAVAILABLE", "overloaded"), {"Retry-After": "120"}),
                            _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe().segments, ["hello"])
        sleep.assert_called_once_with(120.0)
        # an infinite header is above the cap: no further try
        for value in ("inf", "1e999", "Infinity"):
            with self.subTest(value=value):
                sleep.reset_mock()
                post.reset_mock()
                post.side_effect = None
                post.return_value = _response(429, _error(429, "RESOURCE_EXHAUSTED", "x"), {"Retry-After": value})
                self.assertIsNone(self._transcribe(retry_max=3))
                post.assert_called_once()
                sleep.assert_not_called()
        # NaN and negative values give the retry wait (capped)
        for value, retry_wait, expected in (("nan", 9, 9), ("-5", 9, 9), ("nan", 1000, 300)):
            with self.subTest(value=value, retry_wait=retry_wait):
                sleep.reset_mock()
                post.side_effect = [_response(429, _error(429, "RESOURCE_EXHAUSTED", "x"), {"Retry-After": value}),
                                    _response(body=_answer("hello"))]
                self.assertEqual(self._transcribe(retry_wait=retry_wait).segments, ["hello"])
                sleep.assert_called_once_with(expected)
        # a header that is no number of seconds falls back to the retry wait
        sleep.reset_mock()
        post.side_effect = [_response(429, _error(429, "RESOURCE_EXHAUSTED", "x"), {"Retry-After": "soon"}),
                            _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe(retry_wait=9).segments, ["hello"])
        sleep.assert_called_once_with(9)

    @patch(_SLEEP)
    @patch(_POST)
    def test_overloaded_is_tried_again(self, post, sleep):
        post.side_effect = [_response(503, _error(503, "UNAVAILABLE", "The model is overloaded")),
                            _response(body=_answer("hello"))]
        self.assertEqual(self._transcribe().segments, ["hello"])

    @patch(_SLEEP)
    @patch(_POST)
    def test_without_retry_one_request(self, post, sleep):
        post.return_value = _response(429, _error(429, "RESOURCE_EXHAUSTED", "Quota exceeded"))
        self.assertIsNone(self._transcribe(retry_on_rate_limit=False))
        post.assert_called_once()
        sleep.assert_not_called()

    @patch(_SLEEP)
    @patch(_POST)
    def test_other_errors_fail_at_once_with_one_line(self, post, sleep):
        for status, name, meaning in ((402, "FAILED_PRECONDITION", "prepaid credit used up"),
                                      (400, "INVALID_ARGUMENT", ""), (403, "PERMISSION_DENIED", "API key"),
                                      (500, "INTERNAL", "")):
            with self.subTest(status=status):
                post.reset_mock()
                post.return_value = _response(status, _error(status, name, "details\nof the error"))
                self.assertIsNone(self._transcribe())
                post.assert_called_once()
                self.assertEqual(len(self.output.strip().splitlines()), 1)
                self.assertIn(f"HTTP {status} {name}", self.output)
                self.assertIn(meaning, self.output)
                self.assertIn("details of the error", self.output)
                self.assertNotIn("test-key", self.output)
        sleep.assert_not_called()

    @patch(_POST)
    def test_network_errors_fail_open(self, post):
        for error, text in ((requests.exceptions.Timeout(), "timed out"),
                            (requests.exceptions.ConnectionError("refused"), "network error")):
            with self.subTest(error=error):
                post.side_effect = error
                self.assertIsNone(self._transcribe())
                self.assertIn(text, self.output)


class TestSizeLimit(unittest.TestCase):
    def test_cut_points_fall_into_the_quietest_moment(self):
        rate = 1000
        samples = np.ones(10 * rate, dtype=np.float32)
        samples[3200:3300] = 0.0  # quiet at 3.2-3.3 s, within the last 2 s before the 4 s limit
        cuts = _cut_points(samples, rate, max_s=4.0, search_s=2.0)
        self.assertEqual(cuts[0], 3250)
        self.assertTrue(all(b - a <= 4 * rate for a, b in zip([0, *cuts], [*cuts, len(samples)])))
        self.assertEqual(_cut_points(samples[:4 * rate], rate, max_s=4.0, search_s=2.0), [])

    @patch(_POST)
    def test_a_large_copy_is_sent_in_pieces(self, post):
        path = _audio_file(seconds=3.0, gap=(1.0, 1.1))
        try:
            copy = remote_stt._upload_copy(path)
            size = os.path.getsize(copy)
            os.remove(copy)
            post.side_effect = [_response(body=_answer("line one")), _response(body=_answer("")),
                                _response(body=_answer("line two\nline three"))]
            with patch.object(remote_stt, "GEMINI_MAX_INLINE_BYTES", size - 1), \
                    patch.object(remote_stt, "GEMINI_PIECE_S", 1.2), \
                    patch.object(remote_stt, "GEMINI_CUT_SEARCH_S", 0.5), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                result = transcribe_remote(path, GEMINI_API_BASE_URL, "key", GEMINI_DEFAULT_MODEL,
                                           provider=PROVIDER_GEMINI)
            self.assertEqual(post.call_count, 3)
            self.assertIn("sent in 3 pieces", out.getvalue())
            # the lines in order; a piece in which nothing is sung adds none
            self.assertEqual(result.segments, ["line one", "line two", "line three"])
            lengths = [len(sf.read(io.BytesIO(base64.b64decode(
                call.kwargs["json"]["contents"][0]["parts"][0]["inline_data"]["data"])))[0])
                for call in post.call_args_list]
            self.assertEqual(sum(lengths), 3 * UPLOAD_SAMPLE_RATE)
            # the first cut in the silent gap
            self.assertTrue(1.0 * UPLOAD_SAMPLE_RATE <= lengths[0] <= 1.1 * UPLOAD_SAMPLE_RATE)
        finally:
            os.remove(path)

    @patch(_POST)
    def test_one_failed_piece_fails_the_transcription(self, post):
        path = _audio_file(seconds=3.0)
        try:
            post.side_effect = [_response(body=_answer("line one")),
                                _response(body=_answer("x", finish="RECITATION"))]
            with patch.object(remote_stt, "GEMINI_MAX_INLINE_BYTES", 1000), \
                    patch.object(remote_stt, "GEMINI_PIECE_S", 1.2), \
                    patch.object(remote_stt, "GEMINI_CUT_SEARCH_S", 0.5), \
                    patch.object(remote_stt, "_cut_points", return_value=[24000]), \
                    contextlib.redirect_stdout(io.StringIO()):
                # (pieces larger than the patched limit are refused before any request)
                self.assertIsNone(transcribe_remote(path, GEMINI_API_BASE_URL, "key", GEMINI_DEFAULT_MODEL,
                                                    provider=PROVIDER_GEMINI))
            post.assert_not_called()
            copy = remote_stt._upload_copy(path)
            size = os.path.getsize(copy)
            os.remove(copy)
            with patch.object(remote_stt, "GEMINI_MAX_INLINE_BYTES", size - 1), \
                    patch.object(remote_stt, "_cut_points", return_value=[24000]), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(transcribe_remote(path, GEMINI_API_BASE_URL, "key", GEMINI_DEFAULT_MODEL,
                                                    provider=PROVIDER_GEMINI))
            self.assertEqual(post.call_count, 2)
        finally:
            os.remove(path)

    @patch(_POST)
    def test_a_large_file_without_a_copy_is_not_sent(self, post):
        path = _audio_file()
        try:
            with patch.object(remote_stt, "_upload_copy", return_value=None), \
                    patch.object(remote_stt, "GEMINI_MAX_INLINE_BYTES", 100), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertIsNone(transcribe_remote(path, GEMINI_API_BASE_URL, "key", GEMINI_DEFAULT_MODEL,
                                                    provider=PROVIDER_GEMINI))
            post.assert_not_called()
            self.assertIn("larger than", out.getvalue())
        finally:
            os.remove(path)

    @patch(_POST)
    def test_a_small_file_without_a_copy_is_sent_as_it_is(self, post):
        path = _audio_file()
        try:
            post.return_value = _response(body=_answer("hello"))
            with patch.object(remote_stt, "_upload_copy", return_value=None), \
                    contextlib.redirect_stdout(io.StringIO()):
                transcribe_remote(path, GEMINI_API_BASE_URL, "key", GEMINI_DEFAULT_MODEL, provider=PROVIDER_GEMINI)
            audio = post.call_args.kwargs["json"]["contents"][0]["parts"][0]["inline_data"]
            self.assertEqual(audio["mime_type"], "audio/wav")
            with open(path, "rb") as f:
                self.assertEqual(base64.b64decode(audio["data"]), f.read())
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
