"""Files from a GitHub repository (public or private), cached locally.

A file is named as ``owner/repo`` or ``owner/repo/path/to/file`` (without a
path: a default file). It is downloaded through the GitHub REST API - with an
access token for private repositories - and cached locally; it is only
downloaded again when its content (git blob SHA) changed. A download is only
kept when its content matches that SHA and it passes the check of its kind
(a model has to load); a cached copy that no longer matches its SHA is
downloaded again. Without network access the cached copy is used.

The models (``modules.Segmentation.model_source``,
``modules.Pitcher.pitch_context_source``) and the plugins
(``modules.repository_plugins``) of a repository are fetched with this.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted

API_ROOT = "https://api.github.com"
TIMEOUT_S = 60
TOKEN_ENV = "ULTRASINGER_MODEL_TOKEN"
OBJECT_MEDIA_TYPE = "application/vnd.github.object+json"
RAW_MEDIA_TYPE = "application/vnd.github.raw"
JSON_MEDIA_TYPE = "application/vnd.github+json"

_SPEC_RE = re.compile(r"^(?:https?://github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/(.+))?/?$")


def parse_repo_spec(spec: str, default_file: str) -> tuple[str, str, str]:
    """``owner/repo[/path]`` (or a github.com URL) -> ``(owner, repo, path)``;
    without a path, the path is ``default_file``.

    In a pasted browser URL the ``blob/<branch>/`` part (also ``tree``/``raw``)
    is dropped; the file is always taken from the default branch. Its path is
    written as the browser writes it (``my%20model.pt``) and is decoded; the
    path of a plain ``owner/repo/path`` is taken letter by letter.
    """
    spec = (spec or "").strip()
    m = _SPEC_RE.match(spec)
    if not m:
        raise ValueError(f"not a repository reference: {spec!r} (expected owner/repo[/path])")
    owner, repo, path = m.group(1), m.group(2), (m.group(3) or "").strip("/")
    if re.match(r"https?://", spec):
        path = urllib.parse.unquote(re.sub(r"^(?:blob|tree|raw)/[^/]+(?:/|$)", "", path)).strip("/")
    path = path or default_file
    if _names_a_local_path(path) or any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"not a file path in the repository: {path!r}")
    return owner, repo, path


def _names_a_local_path(path: str) -> bool:
    """Whether a path of a repository has a sign that is a folder or a drive
    on Windows (a backslash, a colon): the cached copy, which keeps the name
    of the file, would lie outside the cache folder there. Such a path is
    taken on no system, so that a reference means the same everywhere."""
    return any(sign in path for sign in ("\0", "\\", ":"))


def repository_of(spec: str | None) -> str | None:
    """The ``owner/repo`` of a repository reference (see ``parse_repo_spec``),
    None when it is none."""
    try:
        owner, repo, _path = parse_repo_spec(spec or "", "file")
    except ValueError:
        return None
    return f"{owner}/{repo}"


def cache_root() -> Path:
    """Per-user cache folder of this program."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "UltraSinger"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ultrasinger"


def cache_path(cache: Path, owner: str, repo: str, path: str, kind: str = "") -> Path:
    """Cache location of a repository file: a folder per repository path (named
    by a hash of it), so that distinct paths never share a cache entry. The
    file keeps its name. Files of another ``kind`` (see ``fetch_file``) have
    entries of their own: a file that was checked as one kind of file is not
    handed out as another.

    Raises:
        ValueError: The location would lie outside its folder of the cache
            (a name that is a path on this system).
    """
    key = hashlib.sha256(f"{kind}:{owner}/{repo}/{path}".encode("utf-8") if kind
                         else f"{owner}/{repo}/{path}".encode("utf-8")).hexdigest()[:16]
    folder = cache / f"{owner}__{repo}" / key
    name = PurePosixPath(path).name
    if name in ("", ".", "..") or _names_a_local_path(name):
        raise ValueError(f"not a file path in the repository: {path!r}")
    target = folder / name
    if target.resolve().parent != folder.resolve():
        raise ValueError(f"not a file path in the repository: {path!r}")
    return target


def request(url: str, token: str | None, accept: str) -> urllib.request.Request:
    headers = {"Accept": accept, "User-Agent": "UltraSinger", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _json(url: str, token: str | None, accept: str):
    with urllib.request.urlopen(request(url, token, accept), timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def contents_url(owner: str, repo: str, path: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}/contents/{urllib.parse.quote(path)}"


def blob_url(owner: str, repo: str, sha: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}/git/blobs/{urllib.parse.quote(sha, safe='')}"


def remote_file(owner: str, repo: str, path: str, token: str | None) -> tuple[str, int | None]:
    """SHA and size in bytes (None when not reported) of the file in the repository."""
    # The object media type is documented for files up to 100 MB (the default
    # one only up to 1 MB). Above 1 MB the content is left out, which is fine
    # as only the SHA and the size are needed here.
    meta = _json(contents_url(owner, repo, path), token, OBJECT_MEDIA_TYPE)
    if not isinstance(meta, dict) or meta.get("type") != "file":
        raise ValueError(f"{path} is not a file in {owner}/{repo}")
    size = meta.get("size")
    return str(meta["sha"]), size if isinstance(size, int) else None


class UnusableFolder(ValueError):
    """A folder of the repository that cannot be taken as it is (it is none,
    or holds something that is not taken); the network is not the reason."""


@dataclass(frozen=True)
class RemoteFile:
    """A file below a folder of the repository: its path in the folder, the
    SHA of its content and its size in bytes (None when not reported).
    ``link`` is set for a symbolic link or a submodule (it has no content of
    its own)."""
    path: str
    sha: str
    size: int | None
    link: bool = False


def remote_folder(owner: str, repo: str, path: str, token: str | None) -> list[RemoteFile]:
    """The files in a folder of the repository and in its subfolders.

    Raises:
        UnusableFolder: ``path`` is no folder, or it has more files than the
            repository lists at once.
    """
    meta = _json(contents_url(owner, repo, path), token, OBJECT_MEDIA_TYPE)
    if not isinstance(meta, dict) or meta.get("type") != "dir" or not meta.get("sha"):
        raise UnusableFolder(f"{path} is not a folder in {owner}/{repo}")
    tree_url = (f"{API_ROOT}/repos/{owner}/{repo}/git/trees/"
                f"{urllib.parse.quote(str(meta['sha']), safe='')}?recursive=1")
    tree = _json(tree_url, token, JSON_MEDIA_TYPE)
    if not isinstance(tree, dict) or not isinstance(tree.get("tree"), list):
        raise ValueError(f"the repository did not list the files of {path}")
    if tree.get("truncated"):
        raise UnusableFolder(f"{path} has more files than the repository lists at once")
    files = []
    for entry in tree["tree"]:
        if not isinstance(entry, dict) or entry.get("type") == "tree":
            continue
        size = entry.get("size")
        files.append(RemoteFile(
            path=str(entry.get("path") or ""), sha=str(entry.get("sha") or ""),
            size=size if isinstance(size, int) else None,
            link=entry.get("type") != "blob" or str(entry.get("mode")) == "120000"))
    return files


def repository_reachable(owner: str, repo: str, token: str | None) -> bool:
    """Whether the repository answers (it is there, and the token may read it)."""
    try:
        return isinstance(_json(f"{API_ROOT}/repos/{owner}/{repo}", token, JSON_MEDIA_TYPE), dict)
    except Exception:  # noqa: BLE001 - any failure: it is not known to be there
        return False


def is_sha(sha: str) -> bool:
    """Whether a text is a SHA that can be checked: a SHA-1 or a SHA-256 in
    hexadecimal digits."""
    return len(sha) in (40, 64) and re.fullmatch(r"[0-9A-Fa-f]+", sha) is not None


def matches_sha(file: Path, sha: str, name: str | None = None) -> bool:
    """Whether the file's content has the git blob SHA ``sha`` (the SHA the
    repository reports for it). A SHA that is neither SHA-1 nor SHA-256 cannot
    be checked and counts as matching, with a warning that names the file
    ``name`` (default: the file's name). (A SHA that was noted on this
    computer is only taken when it can be checked, see ``is_sha``.)"""
    sha = sha.lower()
    hash_type = {40: hashlib.sha1, 64: hashlib.sha256}.get(len(sha))
    if hash_type is None or not is_sha(sha):
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the repository reports no SHA-1 or SHA-256 "
              f"for {name or file.name}, so its content is not checked")
        return True
    digest = hash_type(f"blob {file.stat().st_size}\0".encode("ascii"))
    with open(file, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == sha


def download(url: str, token: str | None, target: Path, sha: str, size: int | None,
             check: Callable[[Path], None] | None = None, max_bytes: int | None = None) -> None:
    """Download the raw content at ``url`` to ``target``. Only a complete copy
    with the SHA ``sha`` that passes ``check`` (it raises ``ValueError`` for a
    file that is not what it should be) replaces it. A download of more than
    ``max_bytes`` is broken off."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".part")
    try:
        received = 0
        with os.fdopen(fd, "wb") as out, \
                urllib.request.urlopen(request(url, token, RAW_MEDIA_TYPE), timeout=TIMEOUT_S) as r:
            while chunk := r.read(1 << 20):
                received += len(chunk)
                if max_bytes is not None and received > max_bytes:
                    raise ValueError(f"the download is larger than {max_bytes} bytes")
                out.write(chunk)
        # read() also just ends when the connection breaks off: check what arrived
        received = os.path.getsize(tmp)
        if size is not None and received != size:
            raise ValueError(f"incomplete download ({received} of {size} bytes)")
        if not matches_sha(Path(tmp), sha, name=target.name):
            raise ValueError("the downloaded file does not match its SHA")
        if check is not None:
            check(Path(tmp))
        os.replace(tmp, target)  # atomic: never leave a half-written file behind
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def describe_error(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return f"HTTP {e.code} - access denied (check the access token)"
        if e.code == 404:
            return "HTTP 404 - repository or file not found (private repositories need an access token)"
        return f"HTTP {e.code}"
    return str(e) or type(e).__name__


def _remove(file: Path) -> None:
    try:
        file.unlink(missing_ok=True)
    except OSError:
        pass


def _cached_sha(target: Path, sha_file: Path, staged: Path, what: str) -> tuple[str | None, bool]:
    """The SHA of the cached copy ``target``, None when there is no copy that
    can be used: none at all, one that does not have the SHA noted next to
    it (cut short, damaged), or one that cannot be read. A note that is no
    SHA that can be checked (cut short, see ``is_sha``) notes nothing.

    The SHA is noted in ``sha_file``. An update notes the new SHA in
    ``staged`` before it replaces the copy, and moves it to ``sha_file``
    after (see ``fetch_file``): a copy that has the staged SHA is the one of
    an update that was broken off between the two, and is used.

    Also returns whether the SHA is noted in ``sha_file``. It is not when
    the staged note could not be moved there: the next update would write
    over the only note of the copy, so none may be started.
    """
    told = False
    try:
        if not target.is_file():
            return None, True
        for noted in (sha_file, staged):
            if not noted.is_file():
                continue
            told = True
            sha = noted.read_text(encoding="utf-8").strip()
            if is_sha(sha) and matches_sha(target, sha):
                if noted is staged:
                    try:
                        os.replace(staged, sha_file)
                    except OSError:
                        return sha, False  # it is found there again the next time
                return sha, True
    except (OSError, ValueError):  # (a note that is no text is a ValueError)
        told = True
    if told:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the cached {what} is incomplete "
              f"or damaged - downloading it again")
    return None, True


def fetch_file(spec: str, default_file: str, what: str, check: Callable[[Path], None] | None = None,
               token: str | None = None, cache: Path | None = None, kind: str = "") -> str | None:
    """Local path of the (cached) file from repository ``spec``, or ``None``.

    ``what`` names the file in the messages ("segmentation model"). Downloads
    the file when it is not cached yet, its SHA changed or the cached copy
    does not match its SHA (cut short, damaged) or cannot be read. A
    download only replaces the copy once it was complete and passed
    ``check``; the copy and the SHA noted next to it change together (see
    ``_cached_sha``), so an update that was broken off leaves a copy that
    can be used. On any network or access error the cached copy is used if
    there is one. Never raises.

    ``kind`` keeps the cached files of one kind apart from those of another
    (each kind has a ``check`` of its own); without it, the entries are the
    ones of the segmentation model.
    """
    token = token or os.environ.get(TOKEN_ENV) or None
    try:
        owner, repo, path = parse_repo_spec(spec, default_file)
        target = cache_path(cache or cache_root() / "models", owner, repo, path, kind)
    except (ValueError, OSError) as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} {e}")
        return None
    sha_file = target.with_name(target.name + ".sha")
    staged = target.with_name(target.name + ".sha.new")
    cached_sha, noted = _cached_sha(target, sha_file, staged, what)
    if cached_sha is not None and not noted:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the SHA of the cached {what} could not be "
              f"noted in {sha_file.name} - using the cached copy without looking for a newer one")
        return str(target)
    try:
        sha, size = remote_file(owner, repo, path, token)
        if sha != cached_sha:
            print(f"{ULTRASINGER_HEAD} Downloading {what} {blue_highlighted(f'{owner}/{repo}/{path}')}")
            # The new SHA is noted first, the copy replaced then: whichever of the
            # two the copy has after a broken-off update, it is one that was checked
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(sha, encoding="utf-8")
            try:
                download(contents_url(owner, repo, path), token, target, sha, size, check=check)
            except BaseException:
                _remove(staged)
                raise
            os.replace(staged, sha_file)
        return str(target)
    except Exception as e:  # noqa: BLE001 - fall back to the cache, never abort the conversion
        if cached_sha is not None:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not check {owner}/{repo} for a newer "
                  f"{what} ({describe_error(e)}) - using the cached copy")
            return str(target)
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not download the {what} "
              f"from {owner}/{repo} ({describe_error(e)})")
        return None
