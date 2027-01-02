"""Remote (cloud) speech-to-text as a Whisper alternative.

Sends audio to an OpenAI-compatible ``/audio/transcriptions`` endpoint
(e.g. Groq's Whisper endpoint) and returns what it heard: the text and,
when the service returns them (``verbose_json``), its words with their
times and its segments. The notes never take these times: the words are placed
afterwards by the local wav2vec2 CTC forced-alignment model, exactly like
the Reference-Lyrics-First pipeline places LRCLIB plain-text lyrics (see
``create_midi_segments_from_plain_lyrics``). The remote times only tell the
alignment roughly where each line is sung: the remote words are the line
anchors of plain lyrics, and the remote segments are the lines of the remote
text. See docs/remote-stt-design.md §2 for why the remote times are not
precise enough for the notes themselves.

The ``gemini`` provider sends the audio to a hosted multimodal model instead
(its ``generateContent`` API) and asks it for the sung lyrics, one sung line
per line. It gives no times at all: its lines are placed by the words of the
local transcription (see docs/remote-stt-design.md §8).

Fail-open by design: every failure mode (network error, timeout,
non-200 response, oversized file, empty transcript) returns ``None``
instead of raising, so a misconfigured or unreachable provider never
aborts a conversion — callers fall through to local Whisper.
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

from modules.console_colors import ULTRASINGER_HEAD, red_highlighted, gold_highlighted
from modules.Speech_Recognition.llm_corrector import (
    OPENAI_COMPATIBLE_USER_AGENT,
    validate_url_scheme,
)

# Most OpenAI-compatible providers (Groq, OpenAI) cap uploads at 25 MB.
# Enforced client-side so we fail open before ever spending an upload
# instead of discovering the limit via an HTTP error.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# The audio is uploaded as mono FLAC at the sample rate of the Whisper
# models: a few MB per song, where the 44.1 kHz WAV of the vocals passed the
# upload limit from about five minutes on.
UPLOAD_SAMPLE_RATE = 16000

# Generous default: upload + remote inference of a multi-minute song is
# not instant.
DEFAULT_TIMEOUT_S = 120

# Hard upper bound on how long a single 429 wait may take, even if a
# provider sends an absurd ``Retry-After`` value.
MAX_RETRY_WAIT_S = 300

# How a service turns down a request it does not support (here: the one for
# word times); 422 is the validation error of many self-hosted servers
_REJECTED = (400, 422)

# The services remote speech-to-text can ask: an OpenAI-compatible
# ``/audio/transcriptions`` endpoint (the default), or a hosted multimodal
# model through its ``generateContent`` API
PROVIDER_OPENAI_COMPATIBLE = "openai-compatible"
PROVIDER_GEMINI = "gemini"
PROVIDERS = (PROVIDER_GEMINI, PROVIDER_OPENAI_COMPATIBLE)  # the first is the default (Settings)

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_DEFAULT_MODEL = "gemini-flash-latest"

# A model id goes into the path of the request URL
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

# The provider takes at most about 20 MB per request with the audio inline,
# base64 (4/3 of the bytes) included. A larger copy is sent in pieces of at
# most GEMINI_PIECE_S seconds, each cut at the quietest moment of the last
# GEMINI_CUT_SEARCH_S seconds before that length: 16 kHz 16-bit mono is at
# most 1.92 MB per minute even where FLAC compresses nothing, so a piece of
# six minutes stays below the limit.
GEMINI_MAX_INLINE_BYTES = 14 * 1024 * 1024
GEMINI_PIECE_S = 360.0
GEMINI_CUT_SEARCH_S = 20.0

# The request that measured best on sung vocals (word error rate against
# hand-made chart lyrics)
GEMINI_PROMPT = ("Transcribe the sung lyrics of this isolated vocal track verbatim, in the language that is sung. "
                 "Output only the lyrics as plain text, one sung line per line, no timestamps, no comments, "
                 "no song title. Write repeated parts every time they are sung. Do not write section labels "
                 "(such as verse or chorus) or descriptions of sounds or music. If nothing is sung, output nothing.")

# A line made only of bracketed groups ("[Verse 1]", "[Chorus] (x2)")
_BRACKETED_LINE = re.compile(r"(?:(?:\[[^\[\]]*\]|\{[^{}]*\}|\([^()]*\))\s*)+")
_BRACKET_GROUP = re.compile(r"\[[^\[\]]*\]|\{[^{}]*\}|\(([^()]*)\)")
# What a group in parentheses holds when it is a marker, not sung backing
# vocals ("(ooh ooh)" is sung): section labels, descriptions and instruments,
# optionally numbered, combined or with punctuation ("(Chorus x2)",
# "(Verse 2: repeat)", "(Guitar solo)", "(Music!)"), or nothing that could be
# sung at all ("()", "(...)")
_MARKER_TOKEN = (r"(?:(?:pre-?chorus|post-?chorus|verse|chorus|bridge|intro|outro|hook|refrain|instrumental|"
                 r"music|solo|interlude|break|spoken|repeat|guitar|piano|drums?|bass|sax|saxophone|violin|synth|"
                 r"keyboard|keys|strings|horns)(?:\s*\d+)?|[x\u00d7]\s*\d+|\d+\s*[x\u00d7])")
_MARKER_PUNCTUATION = r"[\s,:;&/+.!?\u2026-]"
_MARKER_WORDS = re.compile(rf"{_MARKER_PUNCTUATION}*{_MARKER_TOKEN}(?:{_MARKER_PUNCTUATION}+{_MARKER_TOKEN})*"
                           rf"{_MARKER_PUNCTUATION}*|[\W_]*", re.IGNORECASE)

# HTTP statuses that are worth another try with the retry settings: rate
# limited, and (for the hosted model) "overloaded, try again later"
_GEMINI_RETRY = (429, 503)

_MIME_TYPES = {".flac": "audio/flac", ".wav": "audio/wav", ".mp3": "audio/mp3", ".ogg": "audio/ogg",
               ".m4a": "audio/aac", ".aac": "audio/aac", ".aiff": "audio/aiff"}


def gemini_model_id(model: str | None) -> str | None:
    """The model id of the hosted multimodal model as it goes into the request
    URL (an empty one is the default, a leading ``models/`` is dropped), or
    None when it is no model id (it would change the path of the request)."""
    model = (model or "").strip() or GEMINI_DEFAULT_MODEL
    model = model[len("models/"):] if model.startswith("models/") else model
    return model if _MODEL_ID.fullmatch(model) else None


def gives_word_times(provider: str | None) -> bool:
    """Whether the provider can return the times of the words it heard (the
    hosted multimodal model cannot)."""
    return provider != PROVIDER_GEMINI


@dataclass
class RemoteTranscription:
    """What remote speech-to-text heard."""
    text: str
    # (text, start s, end s) of the words, as the service placed them; empty
    # when it returned no times
    words: list[tuple[str, float, float]] = field(default_factory=list)
    # the text of each segment (a stretch the service heard at once), in order
    segments: list[str] = field(default_factory=list)

    def lines(self) -> str:
        """The text with each segment on a line of its own; without
        segments, the text as it came."""
        texts = [text.strip() for text in self.segments if text.strip()]
        return "\n".join(texts) if texts else self.text


def _resolve_retry_wait(response: requests.Response, fallback_wait: float) -> float:
    """Determine how long to wait before retrying a 429 response.

    Respects the ``Retry-After`` header when present and numeric,
    otherwise falls back to *fallback_wait*. Always capped at
    ``MAX_RETRY_WAIT_S``.
    """
    retry_after = response.headers.get("Retry-After") if response is not None else None
    wait_s = fallback_wait
    if retry_after is not None:
        try:
            wait_s = float(retry_after)
        except ValueError:
            wait_s = fallback_wait
    return min(max(wait_s, 0), MAX_RETRY_WAIT_S)


def _upload_copy(audio_path: str) -> Optional[str]:
    """A temporary mono FLAC copy of the audio at ``UPLOAD_SAMPLE_RATE``, or
    None when the audio cannot be read that way (it is then sent as it is)."""
    path = None
    try:
        import librosa
        import numpy as np
        import soundfile as sf

        samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if sample_rate != UPLOAD_SAMPLE_RATE:
            samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=UPLOAD_SAMPLE_RATE)
        # (an integer format would wrap values past full scale around)
        samples = np.clip(samples, -1.0, 1.0)
        handle, path = tempfile.mkstemp(prefix="ultrasinger_stt_", suffix=".flac")
        os.close(handle)
        sf.write(path, samples, UPLOAD_SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        return path
    except Exception:  # noqa: BLE001 - any audio the copy cannot be made of is sent as it is
        _remove(path)
        return None


def _remove(path: Optional[str]) -> None:
    """Remove a temporary copy; one that is held open (e.g. by a virus
    scanner) stays, with a note."""
    if path is None or not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the temporary audio copy {path} "
              f"could not be removed ({e})")


def _is_time(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _timed_words(items) -> list[tuple[str, float, float]]:
    """(text, start s, end s) of the words of a response, those with a text
    and times that can be (0 <= start <= end)."""
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        text, start, end = item.get("word"), item.get("start"), item.get("end")
        if isinstance(text, str) and _is_time(start) and _is_time(end) and 0 <= start <= end:
            out.append((text, float(start), float(end)))
    return out


def _segment_texts(items) -> list[str]:
    """The text of each segment of a response; none when one of them has
    no text (the lines would leave its words out)."""
    if not isinstance(items, list):
        return []
    texts = [item.get("text") if isinstance(item, dict) else None for item in items]
    return texts if all(isinstance(text, str) for text in texts) else []


def _post(url: str, headers: dict, data: dict, upload_path: str, timeout: int,
          max_attempts: int, retry_wait: float) -> Optional[requests.Response]:
    """POST the audio; on HTTP 429 wait and try again, up to ``max_attempts``
    times in all. The last response, or None on a network error."""
    response = None
    for attempt in range(max_attempts):
        try:
            # Re-open the file for every attempt: requests consumes the
            # file handle on the previous POST, so a retry needs a fresh one.
            with open(upload_path, "rb") as audio_file:
                files = {"file": (os.path.basename(upload_path), audio_file)}
                response = requests.post(
                    url,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=timeout,
                )
        except requests.exceptions.Timeout:
            print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT timed out after {timeout}s')}")
            return None
        except requests.exceptions.RequestException as e:
            print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT network error: {e}')}")
            return None
        except OSError as e:
            print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: could not read audio file: {e}')}")
            return None

        if response.status_code == 429 and attempt < max_attempts - 1:
            wait_s = _resolve_retry_wait(response, retry_wait)
            print(
                f"{ULTRASINGER_HEAD} {gold_highlighted('Remote STT rate limited (429)')}, "
                f"waiting {wait_s:.0f}s, attempt {attempt + 1}/{max_attempts - 1}..."
            )
            time.sleep(wait_s)
            continue

        break
    return response


def transcribe_remote(
        audio_path: str,
        api_base_url: str,
        api_key: str | None,
        model: str,
        language: str | None = None,
        timeout: int = DEFAULT_TIMEOUT_S,
        retry_on_rate_limit: bool = True,
        retry_wait: float = 60.0,
        retry_max: int = 3,
        provider: str = PROVIDER_OPENAI_COMPATIBLE,
) -> RemoteTranscription | None:
    """Transcribe *audio_path* via a remote OpenAI-compatible STT API, or with
    ``provider="gemini"`` via a hosted multimodal model (see
    ``_transcribe_gemini``; *language* is not sent to it).

    Returns the transcript on success, or ``None`` on any failure (network
    error, timeout, HTTP error, oversized file, empty response) — this
    function never raises for expected failure modes, so callers can treat
    it as a fail-open text source.

    The words come with their times, and the text in segments
    (``verbose_json``); a service that turns that request down (HTTP 400 or
    422) is asked once more for the text alone, and the transcript then has
    no words and segments. The audio is sent as a mono FLAC copy at
    ``UPLOAD_SAMPLE_RATE``, or as it is when no such copy can be made of it.

    On an HTTP 429 (rate limited) response, and if *retry_on_rate_limit*
    is enabled, waits and retries up to *retry_max* times before falling
    back to fail-open ``None``. The wait honors the ``Retry-After``
    response header when present (capped at ``MAX_RETRY_WAIT_S``),
    otherwise uses *retry_wait* seconds. Every other HTTP error still
    fails open immediately, unchanged.
    """
    if not api_key:
        option, variable = (("--remote_stt_gemini_api_key", "ULTRASINGER_REMOTE_STT_GEMINI_API_KEY")
                            if provider == PROVIDER_GEMINI
                            else ("--remote_stt_api_key", "ULTRASINGER_REMOTE_STT_API_KEY"))
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: no API key configured for {provider}')} "
              f"(set {option} or the {variable} environment variable, or the key in the GUI)")
        return None

    if not os.path.isfile(audio_path):
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: audio file not found: {audio_path}')}")
        return None

    if provider == PROVIDER_GEMINI:
        return _transcribe_gemini(audio_path, api_base_url, api_key, model, timeout,
                                  retry_on_rate_limit, retry_wait, retry_max)
    if provider != PROVIDER_OPENAI_COMPATIBLE:
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: unknown provider {provider!r}')}")
        return None

    url = api_base_url.rstrip("/") + "/audio/transcriptions"

    try:
        validate_url_scheme(url)
    except ValueError as e:
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: {e}')}")
        return None

    copy_path = _upload_copy(audio_path)
    try:
        return _transcribe(copy_path or audio_path, url, api_key, model, language, timeout,
                           retry_on_rate_limit, retry_wait, retry_max)
    finally:
        _remove(copy_path)


def _transcribe(upload_path: str, url: str, api_key: str, model: str, language: str | None, timeout: int,
                retry_on_rate_limit: bool, retry_wait: float, retry_max: int) -> RemoteTranscription | None:
    """``transcribe_remote`` with the file to upload."""
    try:
        file_size = os.path.getsize(upload_path)
    except OSError as e:
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT skipped: could not stat audio file: {e}')}")
        return None

    if file_size > MAX_UPLOAD_BYTES:
        print(
            f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} Remote STT skipped: "
            f"audio file ({file_size / (1024 * 1024):.1f} MB) exceeds the "
            f"{MAX_UPLOAD_BYTES / (1024 * 1024):.0f} MB upload limit"
        )
        return None

    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": OPENAI_COMPATIBLE_USER_AGENT,
    }

    text_only = {
        "model": model,
        "response_format": "json",
        "temperature": "0",
    }
    if language:
        text_only["language"] = language
    timed = {**text_only, "response_format": "verbose_json", "timestamp_granularities[]": ["word", "segment"]}

    # max(1, ...): a negative retry_max must not zero out the loop --
    # at least one attempt always runs so failure stays fail-open.
    max_attempts = max(1, 1 + (retry_max if retry_on_rate_limit else 0))
    response = _post(url, headers, timed, upload_path, timeout, max_attempts, retry_wait)
    if response is not None and response.status_code in _REJECTED:
        # Not every OpenAI-compatible service returns times
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Remote STT rejected the request for word times')} "
              f"(HTTP {response.status_code}: {response.text[:200]}) - asking for the text only")
        response = _post(url, headers, text_only, upload_path, timeout, max_attempts, retry_wait)
    if response is None:
        return None

    if response.status_code != 200:
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT HTTP error {response.status_code}: {response.text[:200]}')}"
        )
        return None

    try:
        body = response.json()
    except ValueError as e:
        print(f"{ULTRASINGER_HEAD} {red_highlighted(f'Remote STT response parse error: {e}')}")
        return None

    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str) or not text.strip():
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Remote STT returned empty transcript')}")
        return None

    return RemoteTranscription(text.strip(), _timed_words(body.get("words")), _segment_texts(body.get("segments")))


def _gemini_head() -> str:
    return f"{ULTRASINGER_HEAD} Remote STT (hosted model)"


def _cut_points(samples, sample_rate: int, max_s: float = GEMINI_PIECE_S,
                search_s: float = GEMINI_CUT_SEARCH_S) -> list[int]:
    """Where the audio is cut into pieces of at most ``max_s`` seconds: the
    sample index at the middle of the quietest 0.1 s of the last ``search_s``
    seconds before each limit (between words, as far as there is a pause).
    Empty for audio of at most ``max_s`` seconds."""
    import numpy as np

    hop = max(1, int(sample_rate * 0.1))
    cuts, start = [], 0
    while len(samples) - start > int(max_s * sample_rate):
        end = start + int(max_s * sample_rate)
        low = max(start + hop, end - int(search_s * sample_rate))
        frames = samples[low:end][: (end - low) // hop * hop].reshape(-1, hop)
        cut = low + int(np.argmin((frames ** 2).mean(axis=1))) * hop + hop // 2 if len(frames) else end
        cuts.append(cut)
        start = cut
    return cuts


def _gemini_pieces(path: str, is_copy: bool) -> Optional[list[tuple[bytes, str]]]:
    """The audio as (bytes, MIME type) pieces that each fit into one request:
    the whole file when it fits, else (only for the FLAC copy) pieces cut at
    quiet moments (see ``_cut_points``). None when it cannot be sent."""
    try:
        size = os.path.getsize(path)
        if size <= GEMINI_MAX_INLINE_BYTES:
            with open(path, "rb") as f:
                return [(f.read(), _MIME_TYPES.get(os.path.splitext(path)[1].lower(), "audio/wav"))]
    except OSError as e:
        print(f"{_gemini_head()} {red_highlighted(f'skipped: could not read the audio file: {e}')}")
        return None
    if not is_copy:
        print(f"{_gemini_head()} {gold_highlighted('skipped:')} the audio file ({size / (1024 * 1024):.1f} MB) "
              f"is larger than the {GEMINI_MAX_INLINE_BYTES / (1024 * 1024):.0f} MB a request takes")
        return None
    try:
        import soundfile as sf

        samples, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        bounds = [0, *_cut_points(samples, sample_rate, GEMINI_PIECE_S, GEMINI_CUT_SEARCH_S), len(samples)]
        pieces = []
        for start, end in zip(bounds, bounds[1:]):
            buffer = io.BytesIO()
            sf.write(buffer, samples[start:end], sample_rate, format="FLAC", subtype="PCM_16")
            pieces.append((buffer.getvalue(), "audio/flac"))
    except Exception as e:  # noqa: BLE001 - any audio that cannot be cut is not sent
        print(f"{_gemini_head()} {red_highlighted(f'skipped: the audio could not be cut into pieces: {e}')}")
        return None
    if any(len(data) > GEMINI_MAX_INLINE_BYTES for data, _ in pieces):
        print(f"{_gemini_head()} {gold_highlighted('skipped:')} a piece of the audio is still larger than "
              f"{GEMINI_MAX_INLINE_BYTES / (1024 * 1024):.0f} MB")
        return None
    print(f"{_gemini_head()}: the audio ({size / (1024 * 1024):.1f} MB) is sent in {len(pieces)} pieces")
    return pieces


def _gemini_error(response: requests.Response) -> str:
    """One line on a failed request: what the status means, the status name
    and message of the provider's error body (when it has one)."""
    status, message = "", ""
    try:
        error = response.json().get("error", {})
        if isinstance(error, dict):
            status, message = str(error.get("status") or ""), str(error.get("message") or "")
    except (ValueError, AttributeError):
        message = response.text or ""
    meaning = {
        429: "quota or rate limit exhausted",
        402: "prepaid credit used up",
        401: "API key rejected",
        403: "API key rejected or without access",
        404: "model not found",
    }.get(response.status_code, "")
    message = " ".join(message.split())[:200]
    return (f"HTTP {response.status_code}" + (f" {status}" if status else "")
            + (f" ({meaning})" if meaning else "") + (f": {message}" if message else ""))


def _lyric_lines(text: str) -> list[str]:
    """The sung lines of an answer: its non-empty lines, without the fences of
    a code block the model may have put around them and without lines that are
    only markers (a section label or a description: they are not sung, see
    ``_is_marker_line``). Brackets within a sung line stay."""
    lines = [line.strip() for line in text.splitlines()]
    return [line for line in lines
            if line and not line.startswith("```") and not _is_marker_line(line)]


def _is_marker_line(line: str) -> bool:
    """Whether the line is only markers: groups in square or curly brackets,
    and groups in parentheses that hold a section label or a description
    (``_MARKER_WORDS``); parentheses around anything else are sung backing
    vocals."""
    if not _BRACKETED_LINE.fullmatch(line):
        return False
    return all(group.group(1) is None or _MARKER_WORDS.fullmatch(group.group(1))
               for group in _BRACKET_GROUP.finditer(line))


def _seconds(duration) -> float | None:
    """The seconds of a protobuf duration such as ``"38s"`` or ``"1.5s"``."""
    if isinstance(duration, str) and duration.endswith("s"):
        try:
            value = float(duration[:-1])
        except ValueError:
            return None
        return value if math.isfinite(value) and value >= 0 else None
    return None


def _gemini_retry_wait(response: requests.Response, fallback_wait: float) -> float | None:
    """How long to wait before the request is tried again, or None when another
    try cannot help: the error body names a per-day quota or a quota of zero
    (``QuotaFailure``), or asks for a wait (``RetryInfo.retryDelay``, else the
    ``Retry-After`` header) longer than ``MAX_RETRY_WAIT_S``. Otherwise that
    wait, else ``fallback_wait``."""
    try:
        details = response.json().get("error", {}).get("details", [])
    except (ValueError, AttributeError):
        details = []
    delay = None
    for detail in details if isinstance(details, list) else []:
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type", ""))
        if kind.endswith("QuotaFailure"):
            violations = detail.get("violations")
            for violation in violations if isinstance(violations, list) else []:
                if not isinstance(violation, dict):
                    continue
                quota = f"{violation.get('quotaId', '')} {violation.get('quotaMetric', '')}".lower()
                if "perday" in quota or "per_day" in quota or str(violation.get("quotaValue", "")).strip() == "0":
                    return None
        elif kind.endswith("RetryInfo"):
            delay = _seconds(detail.get("retryDelay"))
    if delay is None:
        # A Retry-After header longer than the cap (also an infinite one) is
        # not cut down to it: a try that early would only be turned down again.
        # One that is no number of seconds (or NaN) gives the retry wait.
        try:
            delay = float(response.headers.get("Retry-After"))
        except (TypeError, ValueError):
            delay = None
        if delay is None or math.isnan(delay) or delay < 0:
            return min(max(fallback_wait, 0), MAX_RETRY_WAIT_S)
    return None if delay > MAX_RETRY_WAIT_S else delay


def _ask_gemini(url: str, api_key: str, data: bytes, mime_type: str, timeout: int, max_attempts: int,
                retry_wait: float) -> Optional[list[str]]:
    """The sung lines the model heard in one piece of audio (empty when it
    heard none), or None when the request failed or the answer is no
    complete transcription (blocked, stopped by a filter, cut off)."""
    headers = {"x-goog-api-key": api_key, "User-Agent": OPENAI_COMPATIBLE_USER_AGENT}
    body = {
        "contents": [{"parts": [
            {"inline_data": {"mime_type": mime_type, "data": base64.b64encode(data).decode("ascii")}},
            {"text": GEMINI_PROMPT},
        ]}],
        "generationConfig": {"temperature": 0},
    }
    response = None
    for attempt in range(max_attempts):
        try:
            response = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.exceptions.Timeout:
            print(f"{_gemini_head()} {red_highlighted(f'timed out after {timeout}s')}")
            return None
        except requests.exceptions.RequestException as e:
            # (the key is in a header, never in the URL or the message)
            print(f"{_gemini_head()} {red_highlighted(f'network error: {e}')}")
            return None
        if response.status_code in _GEMINI_RETRY and attempt < max_attempts - 1:
            wait_s = _gemini_retry_wait(response, retry_wait)
            if wait_s is None:
                print(f"{_gemini_head()}: another try cannot help (a daily or zero quota, or a wait of more "
                      f"than {MAX_RETRY_WAIT_S}s)")
                break
            print(f"{_gemini_head()} {gold_highlighted(_gemini_error(response))}, "
                  f"waiting {wait_s:.0f}s, attempt {attempt + 1}/{max_attempts - 1}...")
            time.sleep(wait_s)
            continue
        break

    if response.status_code != 200:
        print(f"{_gemini_head()} {red_highlighted(_gemini_error(response))}")
        return None
    try:
        answer = response.json()
    except ValueError as e:
        print(f"{_gemini_head()} {red_highlighted(f'response parse error: {e}')}")
        return None
    candidates = answer.get("candidates") if isinstance(answer, dict) else None
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        feedback = answer.get("promptFeedback") if isinstance(answer, dict) else None
        reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
        print(f"{_gemini_head()} {red_highlighted(f'gave no answer (blocked: {reason})' if reason else 'gave no answer')}")
        return None
    candidate = candidates[0]
    finish = candidate.get("finishReason")
    if finish not in (None, "STOP"):
        why = {"RECITATION": "the provider's filter for reproduced lyrics",
               "MAX_TOKENS": "the answer was cut off",
               "SAFETY": "the provider's safety filter"}.get(finish, "no complete transcription")
        print(f"{_gemini_head()} {red_highlighted(f'stopped its answer: {finish} ({why})')}")
        return None
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    # (parts continue each other: one may end within a word or a line)
    text = "".join(part["text"] for part in parts if isinstance(part, dict) and isinstance(part.get("text"), str)
                     and not part.get("thought")) if isinstance(parts, list) else ""
    return _lyric_lines(text)


def _transcribe_gemini(audio_path: str, api_base_url: str, api_key: str, model: str, timeout: int,
                       retry_on_rate_limit: bool, retry_wait: float, retry_max: int) -> RemoteTranscription | None:
    """The sung lyrics as a hosted multimodal model heard them: one segment per
    sung line, no words (it gives no times; the local transcription's words
    place the lines). The audio goes inline, as the mono FLAC copy; a copy
    larger than one request takes is sent in pieces (see ``_gemini_pieces``),
    and the transcription fails when one of them fails (a missing piece would
    leave out its lines). HTTP 429 and 503 are tried again with the retry
    settings (not when that cannot help, see ``_gemini_retry_wait``); every
    other failure returns None."""
    model_id = gemini_model_id(model)
    if model_id is None:
        print(f"{_gemini_head()} {red_highlighted(f'skipped: {model!r} is no model id')}")
        return None
    model = model_id
    url = f"{api_base_url.rstrip('/')}/models/{model}:generateContent"
    try:
        validate_url_scheme(url)
    except ValueError as e:
        print(f"{_gemini_head()} {red_highlighted(f'skipped: {e}')}")
        return None

    max_attempts = max(1, 1 + (retry_max if retry_on_rate_limit else 0))
    copy_path = _upload_copy(audio_path)
    try:
        pieces = _gemini_pieces(copy_path or audio_path, is_copy=copy_path is not None)
        if pieces is None:
            return None
        lines = []
        for data, mime_type in pieces:
            piece_lines = _ask_gemini(url, api_key, data, mime_type, timeout, max_attempts, retry_wait)
            if piece_lines is None:
                return None
            lines.extend(piece_lines)
    finally:
        _remove(copy_path)
    if not lines:
        print(f"{_gemini_head()} {red_highlighted('returned an empty transcript')}")
        return None
    return RemoteTranscription("\n".join(lines), [], lines)
