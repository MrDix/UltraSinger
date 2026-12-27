"""The downloadable note model on this computer: the consent to its licence,
the download, the check of its files, and its removal.

The files lie in the user's cache folder of UltraSinger (never in a song's
cache or in the program folder), in a folder named by the pinned revisions.
``installed.json`` is written last: without it the files are an unfinished
download. The consent is kept in the settings folder. Nothing is downloaded
without it, and nothing is used without it, also not files that someone
copied into the folder. Only ``download`` ever asks the network; a conversion
never calls it.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from modules import proxy_setup
from modules.file_lock import LockTimeout, locked_file
from modules.note_models import entry
from modules.repository import cache_root
from modules.song_database_limit import settings_dir

logger = logging.getLogger(__name__)

HUB_URL = "https://huggingface.co"
TIMEOUT_S = 60
CHUNK = 1 << 20
# How often a file is asked for when the connection breaks off (each time from where it stopped)
TRIES, RETRY_PAUSE_S = 5, 2.0
_CONNECTION_ERRORS = (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, ConnectionError, TimeoutError)
CONSENT_FILE_NAME = "model_consents.json"
INSTALLED_FILE_NAME = "installed.json"

# What there is on this computer (see ``state``)
MISSING, UNFINISHED, NO_CONSENT, READY = "missing", "unfinished", "no consent", "ready"


class StoreError(RuntimeError):
    """The model could not be downloaded, checked or removed; the message says why."""


class NoConsent(StoreError):
    """The user has not agreed to the licence."""


class Cancelled(StoreError):
    """The user stopped the download."""


# ── Consent ──────────────────────────────────────────────────────────────


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def has_consent() -> bool:
    """Whether the user agreed to the licence as it is now."""
    try:
        given = _read_json(settings_dir() / CONSENT_FILE_NAME).get(entry.MODEL_ID)
    except (OSError, RuntimeError):  # (no home folder, or one that cannot be used)
        return False
    return (isinstance(given, dict) and given.get("licence_sha256") == entry.LICENCE_SHA256
            and given.get("version") == entry.CONSENT_VERSION)


def give_consent() -> None:
    """Note that the user agreed to the licence. Only called for an answer of the user.

    Raises:
        StoreError: It could not be saved, so there is no consent.
    """
    try:
        path = settings_dir() / CONSENT_FILE_NAME
        _write_json(path, {**_read_json(path), entry.MODEL_ID: {
            "licence": entry.LICENCE, "licence_sha256": entry.LICENCE_SHA256, "version": entry.CONSENT_VERSION,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}})
    except (OSError, RuntimeError) as e:  # (RuntimeError: no home folder)
        raise StoreError(f"the consent to the licence of {entry.TITLE} could not be saved ({e})") from e


# ── Files ────────────────────────────────────────────────────────────────


def _root() -> Path:
    return cache_root() / "models" / "downloadable" / entry.MODEL_ID


def model_dir() -> Path:
    """The folder of the model's files."""
    return _root() / entry.REVISION


def _lock():
    """The lock of a download or a removal, shared by all UltraSinger processes. (Its file
    lies beside the folder, so that the folder can be removed under it.)"""
    root = _root()
    root.parent.mkdir(parents=True, exist_ok=True)
    return locked_file(root.with_suffix(".lock"), timeout=0)


def _has_size(path: Path, size: int) -> bool:
    try:
        return path.stat().st_size == size
    except OSError:
        return False


def state() -> str:
    """What there is: ``MISSING``, ``UNFINISHED`` (a part of the download, or files are gone),
    ``NO_CONSENT`` or ``READY``. Looks at the sizes only; ``read_checked`` checks the contents.

    The one question a conversion asks when nobody downloaded the model. So it
    never raises: a folder that cannot be found or searched holds no model.
    """
    try:
        return _state()
    except Exception as e:  # noqa: BLE001 - see above
        logger.info("No downloadable note model: its folder cannot be used (%r)", e)
        return MISSING


def _state() -> str:
    folder = model_dir()
    if not (folder / INSTALLED_FILE_NAME).is_file() or not all(
            _has_size(folder / file.target, file.size) for file in entry.FILES):
        return UNFINISHED if folder.is_dir() else MISSING
    return READY if has_consent() else NO_CONSENT


def _sha256(path: Path, cancelled: Callable[[], bool] = lambda: False) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(8 * CHUNK):
            if cancelled():
                raise Cancelled("the download was stopped")
            digest.update(chunk)
    return digest.hexdigest()


def read_checked() -> dict[str, bytes]:
    """Check every file against its listed SHA-256 and return the contents of the
    model's Python files by module name: exactly the bytes that were checked, so
    that nothing else can run (see ``sheetsage2``).

    Raises:
        StoreError: The model is not there, there is no consent, or a file
            is not the listed one.
    """
    if (now := state()) != READY:
        raise NoConsent(f"there is no consent to the licence of {entry.TITLE}") if now == NO_CONSENT else StoreError(
            f"{entry.TITLE} is not downloaded")
    code = {}
    for file in entry.FILES:
        path = model_dir() / file.target
        try:
            if path.suffix == ".py":
                content = path.read_bytes()
                found = hashlib.sha256(content).hexdigest()
                if file.target.startswith(entry.SHEETSAGE2_DIR + "/"):
                    code[path.stem] = content
            else:
                found = _sha256(path)
        except OSError as e:
            raise StoreError(f"{file.target} of {entry.TITLE} cannot be read ({e})") from e
        if found != file.sha256:
            raise StoreError(f"{file.target} of {entry.TITLE} is not the file that was downloaded (its checksum "
                             f"is wrong), so it is not used: delete the model and download it again")
    return code


def remove() -> None:
    """Delete the model's files, also an unfinished download and older revisions. The consent stays."""
    try:
        with _lock():
            if _root().is_dir():
                shutil.rmtree(_root())
    except LockTimeout as e:
        raise StoreError(f"{entry.TITLE} is being downloaded or deleted already") from e
    except (OSError, RuntimeError) as e:  # (RuntimeError: no home folder)
        raise StoreError(f"{entry.TITLE} could not be deleted completely ({e}): is a conversion using it?") from e


# ── Download ─────────────────────────────────────────────────────────────


def download(progress: Callable[[int], None] = lambda done: None, cancelled: Callable[[], bool] = lambda: False,
             proxies: dict[str, str] | None = None) -> None:
    """Download what is missing of the model and check it. A download that was
    broken off goes on where it stopped.

    Args:
        progress: Told the bytes that are there so far, of ``entry.TOTAL_BYTES``.
        cancelled: Asked often; True stops the download and keeps what arrived.
        proxies: Proxies by scheme, and under "no" the hosts to reach without them (separated
            by commas); none for {}; None takes the user's own, else those of the system's settings.

    Raises:
        NoConsent: The user has not agreed to the licence (nothing was requested then).
        Cancelled: ``cancelled`` said so.
        StoreError: Anything else that went wrong, in words for the user.
    """
    if not has_consent():
        raise NoConsent(f"{entry.TITLE} is only downloaded after agreeing to its licence ({entry.LICENCE})")
    opener = urllib.request.build_opener(_Proxies(proxies))
    folder = model_dir()
    try:
        with _lock():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / INSTALLED_FILE_NAME).unlink(missing_ok=True)
            _check_free_space(folder)
            done = 0
            for file in entry.FILES:
                _fetch(file, folder / file.target, opener, lambda size, before=done: progress(before + size),
                       cancelled)
                done += file.size
                progress(done)
            _write_json(folder / INSTALLED_FILE_NAME, {
                "revision": entry.REVISION, "files": {file.target: file.sha256 for file in entry.FILES}})
            for other in _root().iterdir():  # older revisions (never what a link leads to)
                if other != folder and other.is_dir() and not (other.is_symlink() or other.is_junction()):
                    shutil.rmtree(other, ignore_errors=True)
    except LockTimeout as e:
        raise StoreError(f"{entry.TITLE} is being downloaded or deleted already") from e
    except urllib.error.HTTPError as e:
        raise StoreError(f"the server answered HTTP {e.code} for {e.url}") from e
    except _CONNECTION_ERRORS as e:
        raise StoreError(f"the connection failed ({getattr(e, 'reason', None) or e!r}); what arrived is kept, "
                         f"start the download again to go on") from e
    except OSError as e:
        if e.errno in (errno.ENOSPC, errno.EDQUOT):
            raise StoreError(f"the disk of {folder} is full; what arrived is kept") from e
        raise StoreError(f"the files could not be written to {folder} ({e})") from e


def _system_proxies() -> tuple[dict[str, str], Callable[[str], bool]]:
    """The proxies by scheme and the question whether a host is reached without them: the
    user's environment, and without any there the settings of the system (the order of
    ``urllib.request.getproxies``, which reads the environment the GUI has written to)."""
    own = proxy_setup.USER_PROXIES
    if not own and sys.platform == "win32":
        return urllib.request.getproxies_registry(), urllib.request.proxy_bypass_registry
    if not own and sys.platform == "darwin":
        return urllib.request.getproxies_macosx_sysconf(), urllib.request.proxy_bypass_macosx_sysconf
    return own, lambda host: urllib.request.proxy_bypass_environment(host, own)


class _Proxies(urllib.request.ProxyHandler):
    """The proxies of a download (see ``download``), with their own exceptions. The handler
    of the standard library takes the exceptions of the environment, and hands the
    proxy's password on when a redirect leads past the proxy."""

    def __init__(self, proxies: dict[str, str] | None):
        if proxies is None:
            proxies, self._bypass = _system_proxies()
        else:
            self._bypass = lambda host: urllib.request.proxy_bypass_environment(host, proxies)
        super().__init__(proxies)

    def proxy_open(self, req, proxy, type):  # noqa: A002 - the name of the standard library
        if self._bypass(req.host):
            return None
        scheme, _, address = proxy.partition("://") if "://" in proxy else ("http", "", proxy)
        login, _, host = address.rpartition("@")
        if ":" in login:
            coded = base64.b64encode(urllib.parse.unquote(login).encode()).decode("ascii")
            req.add_unredirected_header("Proxy-authorization", f"Basic {coded}")  # (for this request only)
        req.set_proxy(host.split("/")[0], scheme)
        return None  # (the next handler makes the connection)


def _part(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _check_free_space(folder: Path) -> None:
    there = 0
    for file in entry.FILES:
        for path in (folder / file.target, _part(folder / file.target)):
            if path.is_file():
                there += min(path.stat().st_size, file.size)
                break
    needed, free = int((entry.TOTAL_BYTES - there) * 1.1), shutil.disk_usage(folder).free
    if free < needed:
        raise StoreError(f"not enough free space: {entry.size_text(needed)} are needed in {folder}, "
                         f"{entry.size_text(free)} are free")


def _fetch(file: entry.ModelFile, target: Path, opener, progress, cancelled) -> None:
    """Bring ``file`` to ``target``: the complete, checked file or none."""
    if _has_size(target, file.size) and _sha256(target, cancelled) == file.sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = _part(target)
    if part.is_file() and part.stat().st_size > file.size:
        part.unlink()
    for tries_left in reversed(range(TRIES)):
        try:
            if not _has_size(part, file.size):
                _receive(file, part, opener, progress, cancelled)
            break
        except _CONNECTION_ERRORS as e:
            code = e.code if isinstance(e, urllib.error.HTTPError) else 500
            if code == 416:  # the server cannot go on there: from the start
                part.unlink(missing_ok=True)
            if not tries_left or (code < 500 and code != 416):
                raise
            time.sleep(RETRY_PAUSE_S)
    if _sha256(part, cancelled) != file.sha256:
        part.unlink()
        raise StoreError(f"{file.path} from {file.repo} is not the expected file (its checksum is wrong); "
                         f"it was deleted")
    os.replace(part, target)


def _receive(file: entry.ModelFile, part: Path, opener, progress, cancelled) -> None:
    have = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(
        f"{HUB_URL}/{file.repo}/resolve/{file.revision}/{urllib.parse.quote(file.path)}",
        headers={"User-Agent": "UltraSinger", **({"Range": f"bytes={have}-"} if have else {})})
    if cancelled():
        raise Cancelled("the download was stopped")
    with opener.open(request, timeout=TIMEOUT_S) as response:
        resumed = re.match(r"bytes (\d+)-", response.headers.get("Content-Range") or "")
        if response.status != 206 or not resumed or int(resumed[1]) != have:
            have = 0  # a server that cannot go on in the middle sends the whole file
            if response.status == 206:
                part.unlink(missing_ok=True)
                raise StoreError(f"the server sent another part of {file.path} than the one asked for; "
                                 f"start the download again")
        with open(part, "ab" if have else "wb") as out:
            while chunk := response.read1(CHUNK):  # (what is there, so a stop does not wait for more)
                have += len(chunk)
                if have > file.size:
                    break
                out.write(chunk)
                progress(have)
                if cancelled():
                    raise Cancelled("the download was stopped; what arrived is kept")
    if have > file.size:
        part.unlink()
        raise StoreError(f"{file.path} from {file.repo} is larger than it should be; it was deleted")
    if have < file.size:
        raise ConnectionError(f"{file.path} ended after {have} of {file.size} bytes")
