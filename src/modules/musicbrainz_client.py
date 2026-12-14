import musicbrainzngs
import re
import socket
import string
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from dataclasses import dataclass
from typing import Optional
from Settings import Settings

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted, red_highlighted
from modules import lookup_budget
from modules.song_database_limit import NoTurn, wait_for_turn
from modules.name_matching import (
    MIN_MATCH_SIMILARITY,
    SAME_RECORDING_S,
    bracketed_parts,
    similarity,
    strip_title_additions,
    title_before_dash,
    title_key,
    titles_match,
    without_brackets,
)


@dataclass
class SongInfo:
    title: str
    artist: str
    year: Optional[str] = None
    genres: Optional[str] = None
    cover_image_data: Optional[bytes] = None
    cover_url: Optional[str] = None
    # Whether the song database named the song (else it is named as given)
    found: bool = False
    # Whether the song database did not answer (not "no such song")
    unanswered: bool = False
    # Whether the lookup asked all it asks for a song (its name, year and
    # genres, and which releases to ask for a cover) and every request was
    # answered: then it need not be made again for a while (see
    # song_name_memory.fresh_lookup)
    complete: bool = False
    # The releases to ask the cover archive for the song's cover, the
    # preferred ones first (see cover_of)
    cover_releases: Optional[list] = None


title_filter = [
    "official video",
    "official music video",
    "Offizielles Musikvideo",
]


# The pauses before the next try of a request that failed at once without an
# answer of the server: each one twice as long. A dropped connection (a reset,
# a name that could not be resolved) fails at once, and musicbrainzngs does not
# try such a request again: two lookups of the same song a few minutes apart
# found it once and once not, and the song was named after the video title. A
# request that failed slowly (a silent server) was tried again by
# musicbrainzngs already, for a minute or two: it is not tried again.
RETRY_PAUSES_SECONDS = (2, 4, 8, 16, 32)
# The same for a quick lookup (see QUICK_LOOKUP_SECONDS), which is waited for
QUICK_RETRY_PAUSES_SECONDS = (1, 2, 4)
# A failed request that took at least this long failed slowly (the wait for
# its turn, see song_database_limit, aside)
SLOW_FAILURE_SECONDS = 5
# The pause before the next try of a request that the server answered with
# an error of its own (HTTP 5xx, or 429): mostly "503", when it is busy or
# more than one request per second came from this address. That passes, but
# can take many minutes: in 400 conversions, about one try in eight after a
# 503 was answered, however long the lookup had been waiting already, and a
# quarter of the lookups that tried again every 2 minutes for 10 minutes got
# no answer. The request is tried again every 15 s (far below the one request
# per second that the song database allows), while the server errors of the
# lookup took less than SERVER_ERROR_SECONDS. musicbrainzngs no longer tries
# such a request again by itself (it did, 8 times within about a minute, and
# the lookup then gave up: the song was named as given). A "Retry-After" of
# the server makes the pause at least that long (at most
# RETRY_AFTER_MAX_SECONDS).
SERVER_ERROR_PAUSES_SECONDS = (15,)
# The seconds that the server errors of a lookup may take, their pauses
# included: 20 minutes (up to 80 tries)
SERVER_ERROR_SECONDS = 1200
# The same for a lookup that has a name to fall back on: a video whose name a
# full lookup found before (see song_name_memory), or the cover search of a
# chart that is already named. When the song database does not answer, that
# name stands in, so the lookup does not wait long for it
FALLBACK_SERVER_ERROR_SECONDS = 60
# The same for a quick lookup, which must not take long
QUICK_SERVER_ERROR_PAUSES_SECONDS = (2, 4)
QUICK_SERVER_ERROR_SECONDS = 15
# The same for the requests of the cover search: the cover is not worth
# minutes (a video gets its thumbnail instead), and the seconds count for the
# whole cover search, not for each release
COVER_SERVER_ERROR_PAUSES_SECONDS = (2, 4)
COVER_SERVER_ERROR_SECONDS = 15
# The quick lookup makes no request, and tries none again, once this many
# seconds have passed since it began: its failed requests, server errors,
# pauses and waits for turns together
QUICK_LOOKUP_SECONDS = 15
# Seconds a request of the quick lookup waits for the locks of its turn (see
# song_database_limit; at most what is left of QUICK_LOOKUP_SECONDS)
QUICK_TURN_WAIT_SECONDS = 3
# The longest pause that a "Retry-After" of the server asks for
RETRY_AFTER_MAX_SECONDS = 300
# What an HTTP status of a server error means
_SERVER_ERRORS = {
    429: "too many requests",
    500: "server error",
    502: "bad gateway",
    503: "busy / rate limited",
    504: "gateway timeout",
}
# Seconds a connection to MusicBrainz or the Cover Art Archive may stay silent.
# musicbrainzngs sets no timeout: a server that never answered blocked the
# conversion for good.
REQUEST_TIMEOUT_SECONDS = 10
# A lookup (search, year and cover) makes no more requests once its failed ones
# (other than server errors, which have SERVER_ERROR_SECONDS) took this long,
# their pauses included. musicbrainzngs already retries a request that times
# out up to 8 times; retrying that again, for each of up to MAX_COVER_RELEASES
# releases, took 43 minutes before "No cover art". All pauses of
# RETRY_PAUSES_SECONDS (62 s) fit in it. Once a request was given up, the
# other requests of the lookup are tried once only; after a request that
# failed slowly, or once the server errors used up their time, none is made.
# (A request that runs is not broken off: it can take longer than the budget.)
FAILED_REQUESTS_SECONDS = 90
# The same for the quick lookup
QUICK_FAILED_REQUESTS_SECONDS = 15
# Recordings asked for per artist+title search. A well-known song has dozens
# of recordings with the same title (album, single, live, demos, videos) that
# the search ranks alike, and the year and cover come from all that match.
RECORDINGS_PER_SEARCH = 100
# At most this many releases are asked for a cover, the preferred ones first
MAX_COVER_RELEASES = 15
# The artist of a song without one
_UNKNOWN_ARTIST = "Unknown Artist"
UNKNOWN_ARTIST = _UNKNOWN_ARTIST
# A part or volume number ("Part 2", "Vol. 3"), not a year
_NUMBER_RE = re.compile(r"(?<!\d)\d{1,3}(?!\d)")


def __clean_string(s: str) -> str:
    return s.translate(str.maketrans('', '', string.punctuation)).lower().strip()


# Lookups can run in several threads at a time (the GUI looks songs up in the
# background, see gui/song_lookups). Per thread, for its current lookup:
# failed_seconds, the seconds that its failed requests took; budget, how long
# they may take (see FAILED_REQUESTS_SECONDS); pauses, those before a request
# is tried again; server_error_seconds, server_error_budget and
# server_error_pauses, the same for server errors (see
# SERVER_ERROR_SECONDS); unanswered, whether a request got no answer at all
# (then "nothing found" is not known); waited, the seconds that the current
# request waited for its turns (see song_database_limit); inner_pauses, the
# seconds of its pauses before tries again after transient failures (see
# _safe_read);
# cover_server_error_seconds, the seconds that server errors of the cover
# search took (see COVER_SERVER_ERROR_SECONDS). Each pause counts at once
# for the kind of failure that it follows. The deadline of a quick lookup is
# lookup_budget's (see quick_lookup_deadline).
# quiet, whether the lookup reports nothing (the GUI's lookup in the
# background); stop, a function that tells whether it is no longer needed (see
# _stopped).
_lookup = threading.local()
# Seconds between two looks at whether a stopped lookup may end its pause
STOP_POLL_SECONDS = 0.5


def _say(*args, **kwargs) -> None:
    """Print, unless the current lookup of this thread is quiet."""
    if not getattr(_lookup, "quiet", False):
        print(*args, **kwargs)


def _stopped() -> bool:
    """Whether the current lookup of this thread is no longer needed: it
    makes no further request, and ends its pause at once."""
    stop = getattr(_lookup, "stop", None)
    return bool(stop is not None and stop())


def _pause(seconds: float) -> None:
    """Sleep ``seconds``, less when the lookup is stopped meanwhile."""
    if getattr(_lookup, "stop", None) is None:
        time.sleep(seconds)
        return
    end = time.monotonic() + seconds
    while not _stopped():
        left = end - time.monotonic()
        if left <= 0:
            return
        time.sleep(min(left, STOP_POLL_SECONDS))
# The requests running with the socket timeout, and the default timeout
# before the first of them
_timeout_lock = threading.Lock()
_timeout_users = 0
_timeout_before = None


@contextmanager
def _socket_timeout(seconds: float):
    """Connections opened meanwhile time out after ``seconds`` of silence.

    musicbrainzngs opens its connections without a timeout; the default
    timeout of new sockets, set only while its request runs, gives them one.
    Requests of several threads share it: the default timeout before the
    first one comes back when the last one has ended.
    """
    global _timeout_users, _timeout_before
    with _timeout_lock:
        if not _timeout_users:
            _timeout_before = socket.getdefaulttimeout()
        _timeout_users += 1
        socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        with _timeout_lock:
            _timeout_users -= 1
            if not _timeout_users:
                socket.setdefaulttimeout(_timeout_before)


def _http_status(error) -> Optional[int]:
    """HTTP status of a failed request: musicbrainzngs wraps the HTTPError in
    ResponseError(cause=HTTPError) or NetworkError(message, HTTPError), a bare
    HTTPError carries it itself."""
    status = getattr(error, "code", None)
    if status is None:
        status = getattr(getattr(error, "cause", None), "code", None)
    return status if isinstance(status, int) else None


def _is_server_error(status: Optional[int]) -> bool:
    """Whether an HTTP status is an error of the server (busy, rate limited,
    broken), which passes when the request is made again later."""
    return status is not None and (status == 429 or 500 <= status <= 599)


def _retry_after(error) -> Optional[float]:
    """The seconds that a "Retry-After" header of the failed request asks to
    wait (in seconds or as a date), or None."""
    cause = error if isinstance(error, HTTPError) else getattr(error, "cause", None)
    headers = getattr(cause, "headers", None)
    try:
        value = (headers.get("Retry-After") or "").strip() if headers is not None else ""
    except AttributeError:
        return None
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        # (the wall clock, not this module's time, which tests replace)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, seconds) if seconds == seconds else None


def _failure(error) -> str:
    """What made a request fail, for the user: "HTTP 503 (busy / rate
    limited)", "no answer within 10 s", ..."""
    status = _http_status(error)
    if status is not None:
        return f"HTTP {status} ({_SERVER_ERRORS.get(status, 'error')})"
    cause = getattr(error, "cause", None)
    if isinstance(cause, URLError) and isinstance(cause.reason, (socket.timeout, TimeoutError)):
        cause = cause.reason
    if isinstance(cause, (socket.timeout, TimeoutError)):
        return f"no answer within {REQUEST_TIMEOUT_SECONDS} s"
    if isinstance(cause, NoTurn):
        return f"{cause}"
    if isinstance(cause, URLError):
        return f"no connection: {cause.reason}"
    return f"{error}"


class _ServerError(Exception):
    """An HTTP error of the server that musicbrainzngs is not to try again by
    itself (see _safe_read). No OSError: its _safe_read lets it through."""

    def __init__(self, http_error: HTTPError):
        super().__init__(http_error)
        self.http_error = http_error


class _TurnTakingOpener:
    """The URL opener of a request of musicbrainzngs: each try waits its turn
    (see song_database_limit) and raises a server error as _ServerError."""

    def __init__(self, opener):
        self._opener = opener

    def open(self, *args, **kwargs):
        # Each try, also those that musicbrainzngs makes again by itself, is made only
        # while the lookup has time left (a request already sent may still end).
        # (No turn: NoTurn, an OSError that musicbrainzngs raises as a NetworkError at once.)
        lock_wait = None if lookup_budget.remaining() is None else QUICK_TURN_WAIT_SECONDS
        _expect_time_left()
        started = time.monotonic()
        try:
            wait_for_turn(lock_wait)
        finally:
            _lookup.waited = getattr(_lookup, "waited", 0.0) + time.monotonic() - started
        _expect_time_left()
        try:
            return self._opener.open(*args, **kwargs)
        except HTTPError as e:
            if _is_server_error(e.code):
                raise _ServerError(e) from e
            raise


def _expect_time_left() -> None:
    """Raises NoTurn when the lookup's time is up (see lookup_budget), or
    when it is no longer needed (see _stopped)."""
    if lookup_budget.remaining() == 0:
        raise NoTurn("the time of the lookup is up")
    if _stopped():
        raise NoTurn("the lookup is no longer needed")


def _safe_read(opener, req, body=None, max_retries=8, retry_delay_delta=2.0):
    """musicbrainzngs' ``_safe_read`` (which makes every request of it, to
    the song database and to the cover archive), with its tries made here:

    - Each try waits its turn among all UltraSinger processes (see
      song_database_limit), and none is made after a quick lookup's deadline
      (see lookup_budget).
    - A server error is not tried again here (the library did, 8 times in
      about a minute) but raised at once as NetworkError(message, HTTPError):
      __musicbrainz_request tries it again, with longer pauses.
    - A transient failure (a read that timed out, a bad status line, an
      unknown HTTP error, a reset connection) is tried again as the library
      did, up to ``max_retries`` tries with pauses of 2, 4, 6 ... s; a pause
      that does not fit in what the lookup has left is not waited: the
      request fails at once. The pauses count as failed time (see
      _lookup.inner_pauses).
    """
    turn_opener = _TurnTakingOpener(opener)
    last = None
    tries = 0
    for retry_num in range(max_retries):
        if retry_num:
            pause = retry_num * retry_delay_delta
            left = lookup_budget.remaining()
            if left is not None and pause >= left:
                break
            slept = time.monotonic()
            time.sleep(pause)
            _lookup.inner_pauses = getattr(_lookup, "inner_pauses", 0.0) + time.monotonic() - slept
        tries += 1
        try:
            # One try of the library: its error handling, without its own tries again
            return _library_safe_read(turn_opener, req, body, 1, retry_delay_delta)
        except _ServerError as e:
            raise musicbrainzngs.musicbrainz.NetworkError(f"HTTP {e.http_error.code}", e.http_error)                 from e.http_error
        except musicbrainzngs.musicbrainz.NetworkError as e:
            if not _library_gave_up(e):
                raise  # (not transient: unreachable, or no turn)
            last = e
    raise musicbrainzngs.musicbrainz.NetworkError(f"retried {tries} times", getattr(last, "cause", None))


def _library_gave_up(error) -> bool:
    """Whether the library's ``_safe_read`` ran out of tries ("retried 1
    times", the cause the transient failure of the try), rather than failing
    for good at once."""
    message = getattr(error, "message", None)
    return isinstance(message, str) and message.startswith("retried ")


# Installed once, also when this module is imported under two names (the
# tests import it as src.modules as well): the library's own function stays
# the one that is wrapped. (The test suite fails when a version of the library
# no longer has it.)
_library_safe_read = getattr(musicbrainzngs.musicbrainz, "_safe_read", None)
_library_safe_read = getattr(_library_safe_read, "__wrapped__", _library_safe_read)
if _library_safe_read is not None:
    _safe_read.__wrapped__ = _library_safe_read
    musicbrainzngs.musicbrainz._safe_read = _safe_read


def __musicbrainz_request(func, verbose: bool = True, cover: bool = False):
    """The answer of a request to the song database, or None when there is
    none: nothing found, or the database does not answer.

    A request that failed at once without an answer of the server is tried
    again after each pause of RETRY_PAUSES_SECONDS (see SLOW_FAILURE_SECONDS),
    while the failed requests of the lookup took less than its budget (see
    FAILED_REQUESTS_SECONDS). A server error (HTTP 503 and the like) is tried
    again after each pause of SERVER_ERROR_PAUSES_SECONDS, the last one again
    and again, or after the server's "Retry-After", while the server errors
    of the lookup took less than its budget for them (SERVER_ERROR_SECONDS,
    or less, see ``server_error_budget``). A request that is
    given up marks the lookup as unanswered, and its later requests are tried
    once only (none after a slow failure, or once the server errors used up
    their time). A request of the cover search (``cover``) has the shorter
    COVER_SERVER_ERROR_SECONDS for server errors. Each pause counts for the
    failure before it as soon as it was waited, whatever the next try
    brings. A quick lookup asks nothing after its deadline (see
    QUICK_LOOKUP_SECONDS), and pauses no longer than it has left. ``verbose``
    reports a failed request, and the tries again after a server error (not
    in a quiet lookup). A lookup that is no longer needed (see _stopped)
    makes no further try, and ends its pause at once."""
    verbose = verbose and not getattr(_lookup, "quiet", False)
    unanswered = getattr(_lookup, "unanswered", False)
    budget = getattr(_lookup, "budget", FAILED_REQUESTS_SECONDS)
    pauses = () if unanswered else getattr(_lookup, "pauses", RETRY_PAUSES_SECONDS)
    if cover:
        server_key, server_budget, server_pauses = ("cover_server_error_seconds", COVER_SERVER_ERROR_SECONDS,
                                                    COVER_SERVER_ERROR_PAUSES_SECONDS)
        server = "the cover archive"
    else:
        server_key = "server_error_seconds"
        server_budget = getattr(_lookup, "server_error_budget", SERVER_ERROR_SECONDS)
        server_pauses = getattr(_lookup, "server_error_pauses", SERVER_ERROR_PAUSES_SECONDS)
        server = "the song database"
    if unanswered:
        server_pauses = ()
    # The two ledgers of failed time: (key in _lookup, budget)
    ledgers = {"failed": ("failed_seconds", budget), "server": (server_key, server_budget)}

    def spent(kind):
        return getattr(_lookup, ledgers[kind][0], 0.0)

    def charge(kind, seconds):
        setattr(_lookup, ledgers[kind][0], spent(kind) + seconds)

    # The tries of the lookup's requests that got a server error, for the progress line
    # (counted with the ledger, so that a later request of the lookup goes on counting)
    def tries():
        return getattr(_lookup, f"{server_key}_tries", 0)

    # The seconds since the lookup began, for the progress line (without a start: the
    # server errors' time)
    def elapsed():
        started = getattr(_lookup, "started", None)
        return spent("server") if started is None else time.monotonic() - started

    retries = server_retries = 0
    error = None
    # The pause before the next try, and the kind of failure it follows (its ledger)
    pause, pause_kind = 0.0, None
    while True:
        # A pause counts for the failure before it; a try without one asks both ledgers
        # whether anything may be asked at all
        if any(spent(kind) + (pause if kind == pause_kind else 0) >= ledgers[kind][1] for kind in ledgers):
            if pause_kind == "server" and spent("server") + pause >= server_budget:
                # The server errors used up their time: nothing more is asked
                charge("server", max(0.0, server_budget - spent("server")))
            break
        left = lookup_budget.remaining()
        if (left is not None and pause >= left) or _stopped():
            break
        if pause:
            if pause_kind == "server" and verbose:
                _say(f"{ULTRASINGER_HEAD} {server[0].upper()}{server[1:]} is busy ({_failure(error)}) - trying "
                      f"again in {pause:.0f} s (try {tries() + 1} at {_clock(elapsed() + pause)} "
                      f"of up to {_minutes(server_budget)})")
            slept = time.monotonic()
            _pause(pause)
            # (charged now, whatever the next try brings)
            charge(pause_kind, time.monotonic() - slept)
            if _stopped():
                break
        started = time.monotonic()
        _lookup.waited = 0.0
        _lookup.inner_pauses = 0.0
        inner = 0.0
        try:
            try:
                with _socket_timeout(REQUEST_TIMEOUT_SECONDS):
                    return func()
            finally:
                # The pauses of the tries again after transient failures (see _safe_read)
                # count as failed time, also before a try that succeeded
                inner = getattr(_lookup, "inner_pauses", 0.0)
                _lookup.inner_pauses = 0.0
                if inner:
                    charge("failed", inner)
        except musicbrainzngs.musicbrainz.NetworkError as e:
            # Unreachable, silent, busy or broken (or no turn for it)
            took = time.monotonic() - started - inner
            error = e
            if _is_server_error(_http_status(e)):
                charge("server", took)
                setattr(_lookup, f"{server_key}_tries", tries() + 1)
                if not server_pauses:  # (the lookup has given up a request before)
                    break
                pause = server_pauses[min(server_retries, len(server_pauses) - 1)]
                server_retries += 1
                retry_after = _retry_after(e)
                if retry_after is not None:
                    pause = max(pause, min(retry_after, RETRY_AFTER_MAX_SECONDS))
                pause_kind = "server"
                continue
            charge("failed", took)
            if took + inner - getattr(_lookup, "waited", 0.0) >= SLOW_FAILURE_SECONDS:
                # musicbrainzngs tried it again already, for up to a few minutes: the
                # database is silent, and the lookup asks it nothing more
                _lookup.failed_seconds = max(_lookup.failed_seconds, budget)
                break
            if retries >= len(pauses):
                break
            pause, pause_kind = pauses[retries], "failed"
            retries += 1
        except musicbrainzngs.musicbrainz.AuthenticationError:
            # Cover Art Archive returns 401 for some releases
            return None
        except musicbrainzngs.musicbrainz.ResponseError as e:
            # Not found or a bad request, e.g. a release group that was merged
            # into another, or a release without a cover: no answer, as when
            # nothing matches
            if _http_status(e) != 404 and verbose:
                _say(f"{ULTRASINGER_HEAD} MusicBrainz request failed: {e}")
            return None
    # Given up, or not asked at all: the failed requests of the lookup used up its budget
    if verbose and not unanswered:
        _say(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} "
              f"{'the cover archive' if cover else 'MusicBrainz'} does not answer"
              f"{f' ({_failure(error)})' if error is not None else ''} - going on without it")
    _lookup.unanswered = True
    return None


def _clock(seconds: float) -> str:
    """``seconds`` as minutes and seconds ("2:05")."""
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


def quick_lookup_deadline(quick: bool = True):
    """The deadline of a quick lookup (see QUICK_LOOKUP_SECONDS and
    lookup_budget), by the clock of this module; for a full one (``quick``
    False) none. Opened around the whole lookup (``find_song`` also around
    the remembered names); later requests of the thread (a full lookup, the
    cover of a chart) have none."""
    return lookup_budget.deadline(QUICK_LOOKUP_SECONDS if quick else None, monotonic=lambda: time.monotonic())


def search_musicbrainz(title: str, artist, quick: bool = False, duration: float | None = None,
                       fallback: bool = False, *, quiet: bool = False, images: bool = True,
                       on_name=None, stop=None) -> SongInfo:
    """The song in the song database (see ``_search_musicbrainz``), a quick
    lookup within its deadline (see ``quick_lookup_deadline``)."""
    with quick_lookup_deadline(quick):
        return _search_musicbrainz(title, artist, quick, duration, fallback, quiet=quiet, images=images,
                                   on_name=on_name, stop=stop)


def server_error_budget(quick: bool = False, fallback: bool = False) -> float:
    """The seconds that the server errors of a lookup may take (see
    SERVER_ERROR_SECONDS): a quick one's, a full one's with a name to fall
    back on (``fallback``), or a full one's without."""
    if quick:
        return QUICK_SERVER_ERROR_SECONDS
    return FALLBACK_SERVER_ERROR_SECONDS if fallback else SERVER_ERROR_SECONDS


def user_agent() -> tuple[str, str, str]:
    """The app, version and contact that name UltraSinger to the song
    database; the version carries the id of the installation (see
    ``instance_id``)."""
    from modules.instance_id import instance_id
    return "UltraSinger", f"{Settings.APP_VERSION}+{instance_id()}", "https://github.com/MrDix/UltraSinger"


def _begin_lookup(quick: bool = False, fallback: bool = False, quiet: bool = False, stop=None) -> None:
    """Start the state of a lookup of this thread (see _lookup)."""
    _lookup.failed_seconds = 0.0
    _lookup.budget = QUICK_FAILED_REQUESTS_SECONDS if quick else FAILED_REQUESTS_SECONDS
    _lookup.pauses = QUICK_RETRY_PAUSES_SECONDS if quick else RETRY_PAUSES_SECONDS
    _lookup.server_error_seconds = 0.0
    _lookup.server_error_budget = server_error_budget(quick, fallback)
    _lookup.server_error_pauses = QUICK_SERVER_ERROR_PAUSES_SECONDS if quick else SERVER_ERROR_PAUSES_SECONDS
    _lookup.cover_server_error_seconds = 0.0
    _lookup.started = time.monotonic()
    _lookup.server_error_seconds_tries = 0
    _lookup.cover_server_error_seconds_tries = 0
    _lookup.unanswered = False
    _lookup.quiet = quiet
    _lookup.stop = stop
    musicbrainzngs.set_useragent(*user_agent())


def cover_of(release_ids, quiet: bool = False) -> tuple:
    """The cover of a song from the cover archive (its image and the
    image's address, or Nones): of the first of the releases
    ``release_ids`` that has one (see SongInfo.cover_releases). Asks the
    song database nothing."""
    _begin_lookup(quiet=quiet)
    return __get_image_of(list(release_ids or []))


def _search_musicbrainz(title: str, artist, quick: bool = False, duration: float | None = None,
                        fallback: bool = False, *, quiet: bool = False, images: bool = True,
                        on_name=None, stop=None) -> SongInfo:
    """The song in the song database: its artist, title, year, genres and cover.

    When nothing matches a title with a description after a dash ("Title -
    Singer Name live in the studio"), the title before the dash is searched
    (see ``title_before_dash``). Last, with a known ``duration`` (the length
    of the audio, in seconds), the title before a dash whatever follows it
    ("Title - Chapter 2") is searched: then only a recording of about the
    length of the audio (see ``SAME_RECORDING_S``) names the song, which all
    recordings of its title date. ``quick`` only looks up the artist and the
    title within seconds, and reports nothing (a name only, for a badge;
    the GUI's lyrics badge now waits for a full lookup's name instead, see
    gui/song_lookups). ``fallback``: the caller has a name to fall
    back on (a remembered one, see song_name_memory, or a chart's own), so a
    busy song database is not waited for long (see
    FALLBACK_SERVER_ERROR_SECONDS).

    ``quiet`` reports nothing (the GUI's lookup in the background).
    ``images``: the cover's image is fetched (else only the releases to ask
    for it are named, see SongInfo.cover_releases). ``on_name`` is called
    with the song's name as soon as the song database named it (before its
    year and cover are asked for). ``stop`` tells when the lookup is no
    longer needed: it then asks nothing more (see _stopped).
    """
    # Musicbrainz API documentation
    # https://python-musicbrainzngs.readthedocs.io/en/latest/api/

    _begin_lookup(quick, fallback, quiet, stop)
    # Requests report their failures (not a quick lookup's)
    verbose = not quick

    # remove from search_string "official video"
    # todo: do we need filter?
    origin_title = title
    origin_artist = artist
    for filter in title_filter:
        title = title.lower().replace(filter.lower(), "").strip()
        if artist is not None:
            artist = artist.lower().replace(filter.lower(), "").strip()

    if artist is None:
        recordings = [r for r in [__single_line_search(title, verbose)] if r is not None]
    else:
        recordings = __multi_line_search(artist, title, verbose)
        searched = {_search_key(title)}
        # "Title - Singer Name live in the studio": the song is "Title"
        shorter = title_before_dash(origin_title)
        if not recordings and shorter and not _lookup.unanswered:
            if not quick:
                _say(f"{ULTRASINGER_HEAD} Searching again with the title before the dash: "
                      f"{blue_highlighted(shorter)}")
            recordings = __multi_line_search(artist, shorter, verbose)
            searched.add(_search_key(shorter))
        # "Title - Chapter 2": "Title - Part 2" can be another song than
        # "Title", so only a recording of the length of the audio shows that
        # the song is "Title"
        before_dash = title_before_dash(origin_title, any_rest=True) if duration else ""
        if (not recordings and before_dash and _search_key(before_dash) not in searched
                and not _lookup.unanswered):
            if not quick:
                _say(f"{ULTRASINGER_HEAD} Searching again with the title before the dash, for a recording "
                      f"of the length of the audio: {blue_highlighted(before_dash)}")
            recordings = __multi_line_search(artist, before_dash, verbose, length=duration)

    if not recordings:
        if quick:
            pass  # reports nothing
        elif _lookup.unanswered:
            # Not "nothing found": the song database did not answer
            _say(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the song could not be looked up - "
                  f"it is named as given: {blue_highlighted(f'{origin_artist or _UNKNOWN_ARTIST} - {origin_title}')}")
        else:
            _say(f"{ULTRASINGER_HEAD} {red_highlighted('No match found')}")
        # Keep what we were given: a known artist is better than "Unknown Artist"
        # (the lyrics lookup and the output name depend on it).
        return SongInfo(title=origin_title, artist=origin_artist or _UNKNOWN_ARTIST,
                        unanswered=bool(_lookup.unanswered))

    recording = recordings[0]
    artist = recording['artist-credit-phrase']
    title = recording['title']
    if quick:
        return SongInfo(title=title, artist=artist, found=True)
    if on_name is not None:
        on_name(SongInfo(title=title, artist=artist, found=True))
    _say(
        f"{ULTRASINGER_HEAD} Found data on Musicbrainz: Artist={blue_highlighted(artist)} Title={blue_highlighted(title)}")

    # The year and the cover come from the releases of all recordings of the
    # song: which one the search lists first (a live one, a video) is chance,
    # and its releases can all be later ones.
    releases = _releases_of(_same_song(recordings))
    year = __get_year(releases)
    genres = __get_genres(recording)
    cover_releases = _cover_release_ids(releases)
    # (before the cover: a cover archive that does not answer makes the song no less known)
    complete = not _lookup.unanswered and not _stopped()
    image_data, image_url = __get_image_of(cover_releases) if images else (None, None)

    return SongInfo(title=title, artist=artist, year=year, genres=genres, cover_image_data=image_data,
                    cover_url=image_url, found=True, complete=complete, cover_releases=cover_releases)


def _releases_of(recordings) -> list:
    """The releases of the recordings, each once."""
    releases, seen = [], set()
    for recording in recordings:
        for release in recording.get('release-list') or []:
            key = release.get('id') or id(release)
            if key not in seen:
                seen.add(key)
                releases.append(release)
    return releases


def __single_line_search(search_string, verbose: bool = True):
    search_string = __clean_string(search_string)
    search_string = __filter_words(search_string)

    artists = __musicbrainz_request(
        lambda: musicbrainzngs.search_artists(search_string, limit=10, artist=search_string), verbose)
    recordings = __musicbrainz_request(
        lambda: musicbrainzngs.search_recordings(search_string, limit=100, artistname=search_string), verbose)

    if artists is None or recordings is None:
        return None

    found_artist = None

    for record in recordings['recording-list']:
        if found_artist is not None:
            break

        for artist_credit in record['artist-credit']:
            if found_artist is not None:
                break
            if isinstance(artist_credit, str):
                continue
            # todo: there is also an "alias-list". Maybe search also there?

            for artist in artists['artist-list']:
                if artist_credit['artist'] and artist_credit['artist']['id'] == artist['id']:
                    found_artist = record['artist-credit-phrase']
                    break

    if found_artist is None:
        return None

    recordings = [x for x in recordings['recording-list'] if
                  __clean_string(x['artist-credit-phrase']) == __clean_string(found_artist)]

    recording = None

    for record in recordings:
        if __clean_string(record['title']) in __clean_string(search_string):
            recording = record

    return recording


def __filter_words(search_string):
    for filter in title_filter:
        search_string = search_string.lower().replace(filter.lower(), "").strip()
    return search_string


def _search_key(title: str) -> str:
    """The title that a search asks for (see __multi_line_search), to tell
    titles already searched: case and spaces aside."""
    return " ".join(strip_title_additions(title).split()).casefold()


def __multi_line_search(artist: str, title: str, verbose: bool = True, length: float | None = None) -> list:
    """The recordings that match the artist and the title, the best first.

    The title is searched without its additions (see strip_title_additions):
    with "(US Version)" or "- Live" in the search, a version of the song was
    found first, or no recording at all. With ``length`` (in seconds), one
    of that length comes first, and none count without one (see
    _matching_recordings).
    """
    title = strip_title_additions(title)
    # Try both combinations since we don't know which one is the artist and which one is the title
    artist1, title1 = artist, title
    artist2, title2 = title, strip_title_additions(artist)

    # "status" only ranks recordings on official releases higher (the search
    # fields are alternatives): a famous song has hundreds of equally ranked
    # recordings, mostly live bootlegs, and without it the hundred listed can
    # miss the original recording entirely
    result1 = __musicbrainz_request(lambda: musicbrainzngs.search_recordings(
        recording=title1, limit=RECORDINGS_PER_SEARCH, artist=artist1, artistname=artist1, status="official"), verbose)
    result2 = __musicbrainz_request(lambda: musicbrainzngs.search_recordings(
        recording=title2, limit=RECORDINGS_PER_SEARCH, artist=artist2, artistname=artist2, status="official"), verbose)

    if result1 is None:
        result1 = {'recording-count': 0, 'recording-list': []}
    if result2 is None:
        result2 = {'recording-count': 0, 'recording-list': []}

    searches = ((result1, artist1, title1), (result2, artist2, title2))
    # A bracketed part of the wanted title that is no known addition can
    # name another song ("(Part 2)"), so it has to match first; only when no
    # recording does, the title is compared without it, as all titles were
    # before: video titles carry more additions than any list knows. Not
    # when such a part holds a part or volume number (a year is fine).
    recordings = _matching_recordings(searches, strict=True, length=length)
    if recordings or any(_NUMBER_RE.search(part) for part in bracketed_parts(title1) + bracketed_parts(title2)):
        return recordings
    return _matching_recordings(searches, strict=False, length=length)


def _matching_recordings(searches, strict: bool, length: float | None = None) -> list:
    """The recordings of the search results whose artist AND title match what
    we searched for, the best-matching first.

    Previously the first search hit was taken even when neither matched,
    replacing a correct "Artist - Title" with an unrelated song (and the
    lyrics lookup then fetched that song). Of equally good ones, a title
    without additions comes first: "Title" rather than "Title (Live)".
    The titles are compared with ``titles_match``; unless ``strict``, the
    wanted title without its bracketed parts (the recording's title keeps
    them: "Title (Part 2)" still is another song than "Title"). With
    ``length`` (in seconds), the best one of that length comes first, and
    there are none without one.
    """
    matches = []
    for result, wanted_artist, wanted_title in searches:
        compared_title = wanted_title if strict else without_brackets(wanted_title)
        for record in result.get('recording-list', []):
            record_title = record.get('title', '')
            artist_sim = similarity(record.get('artist-credit-phrase', ''), wanted_artist, artist=True)
            if artist_sim < MIN_MATCH_SIMILARITY or not titles_match(record_title, compared_title):
                continue
            title_sim = similarity(record_title, wanted_title)
            plain = strip_title_additions(record_title) == record_title.strip()
            matches.append(((artist_sim + title_sim, plain), record))
    # Stable: equally good recordings keep the order of the search
    matches.sort(key=lambda match: match[0], reverse=True)
    recordings, seen = [], set()
    for _, record in matches:
        key = record.get('id') or id(record)
        if key not in seen:
            seen.add(key)
            recordings.append(record)
    if length is not None:
        # The length only chooses the recording that names the song: the
        # others of its title, of any length (the album version of a longer
        # video), still date it
        chosen = next((record for record in recordings if _has_length(record, length)), None)
        if chosen is None:
            return []
        recordings = [chosen] + [record for record in recordings if record is not chosen]
    return recordings


def _has_length(recording, length: float) -> bool:
    """Whether the recording is at most SAME_RECORDING_S off ``length``
    seconds long. The song database gives the length in milliseconds, when
    it knows it; a recording without a length is not of that length."""
    try:
        seconds = float(recording.get('length')) / 1000
    except (TypeError, ValueError):
        return False
    return seconds > 0 and abs(seconds - length) <= SAME_RECORDING_S


def _same_song(recordings) -> list:
    """The recordings with the title of the first one, its additions aside
    ("Title" and "Title (Live)", not "Titles" or "Title (Part 2)"): only
    those date the song."""
    first = title_key(recordings[0].get('title', ''))
    return [r for r in recordings if title_key(r.get('title', '')) == first]


def _cover_release_ids(releases) -> list:
    """The releases to ask for the cover of a song, the preferred first: the
    earliest official release (the original single or album), not the first
    listed one, which is often a compilation or a bootleg."""
    return [r['id'] for r in _preferred_releases(releases or [])[:MAX_COVER_RELEASES] if r.get('id')]


def __get_image(releases) -> (bytes, str):
    return __get_image_of(_cover_release_ids(releases))


def __get_image_of(release_ids) -> (bytes, str):
    image_data = None
    image_url = None
    if release_ids:
        for release_id in release_ids:
            try:
                image_data = __musicbrainz_request(lambda: musicbrainzngs.get_image_front(release_id), cover=True)
                if image_data is None:
                    continue

                image_list = __musicbrainz_request(lambda: musicbrainzngs.get_image_list(release_id), cover=True)
                if image_list is None:
                    continue

                for image in image_list['images']:
                    if image['front']:
                        image_url = image['image']
                        break
                break
            except Exception as e:
                # Catch all exceptions (including CAA errors) to prevent
                # cover art failures from crashing the entire pipeline.
                # A 404 just means THIS release has no cover in the Cover
                # Art Archive — an expected, routine case while iterating
                # the recording's releases, so don't alarm the user; the
                # loop simply tries the next release (__musicbrainz_request
                # already answers it with None).
                if _http_status(e) != 404:
                    _say(f"{ULTRASINGER_HEAD} Cover art download failed: {e}")
                continue
    if image_data is not None:
        _say(f"{ULTRASINGER_HEAD} Found cover image")
    elif release_ids:
        # Informational only: for URL input the video thumbnail is used as
        # the cover instead; local files simply get no MusicBrainz cover.
        _say(
            f"{ULTRASINGER_HEAD} No cover art on MusicBrainz for this song."
        )

    return image_data, image_url


def _year_of(date) -> Optional[str]:
    """The year of a MusicBrainz date ("1989", "1989-03" or "1989-03-21"), or None."""
    year = (date or "").strip()[:4]
    return year if len(year) == 4 and year.isdigit() else None


def _is_official(release) -> bool:
    return (release.get('status') or '').strip().lower() == 'official'


# Kinds of release groups where a song rarely came out first; their releases
# come after the albums, singles and EPs (e.g. for the cover)
_LATER_KINDS = frozenset({"compilation", "live", "remix", "dj-mix", "mixtape/street", "demo"})


def _is_later_kind(release) -> bool:
    group = release.get('release-group') or {}
    kinds = [group.get('type') or ''] + list(group.get('secondary-type-list') or [])
    return any(kind.strip().lower() in _LATER_KINDS for kind in kinds)


def _preferred_releases(releases):
    """The releases of a song: official ones first, of those the albums,
    singles and EPs before compilations, live and remix releases, each from
    the earliest date on (undated ones last). MusicBrainz does not list them
    by date."""
    return sorted(releases, key=lambda r: (not _is_official(r), _is_later_kind(r), not _year_of(r.get('date')),
                                           (r.get('date') or '').strip()))


def __get_year(releases):
    """Year of the earliest official album, single or EP among the song's
    releases (of the earliest official release, when there is none of these;
    of the earliest release, when none is official).

    The releases are not listed by date, and the first one is often a later
    compilation. The release group of the earliest release can know a still
    earlier date (a reissue's group starts with the original release).
    """
    # Recordings without any release (empty list) have no year either
    if not releases:
        return None

    ordered = _preferred_releases(releases)
    # Bootlegs and promotional copies do not date a song that has an official
    # release, even an undated one (its release group may know the date);
    # nor do compilations and live releases one that has an official album,
    # single or EP. A group of releases that knows no date at all gives way
    # to the next one.
    official = [r for r in ordered if _is_official(r)]
    tried = []
    for pool in ([r for r in official if not _is_later_kind(r)], official, ordered):
        if not pool or pool in tried:
            continue
        tried.append(pool)
        year = _earliest_year(pool)
        if year:
            _say(f"{ULTRASINGER_HEAD} Found year: {blue_highlighted(year)}")
            return year
    return None


def _earliest_year(pool) -> Optional[str]:
    """The earliest year of the dated releases in ``pool`` (in preferred
    order) and of the release group of the first of them."""
    dated = [r for r in pool if _year_of(r.get('date'))]
    years = [_year_of(r['date']) for r in dated]
    earliest = dated[0] if dated else pool[0]

    release_group_id = (earliest.get('release-group') or {}).get('id')
    if release_group_id:
        release_group = __musicbrainz_request(lambda: musicbrainzngs.get_release_group_by_id(release_group_id))
        if release_group is not None:
            group_year = _year_of(release_group.get('release-group', {}).get('first-release-date'))
            if group_year:
                years.append(group_year)
    return min(years) if years else None


def __get_genres(recording) -> str:
    # todo secondary-type-list ??
    genres = None
    if 'tag-list' in recording:
        genres = ""
        for tag in recording['tag-list']:
            genres += f"{tag['name'].strip()},"
    if genres is not None:
        _say(f"{ULTRASINGER_HEAD} Found genres: {blue_highlighted(genres)}")
    return genres
