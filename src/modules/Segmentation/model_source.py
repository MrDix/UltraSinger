"""Fetch a segmentation model from a GitHub repository (public or private).

A repository is given as ``owner/repo`` or ``owner/repo/path/to/model.pt``
(default file: ``segmentation.pt``). The file is downloaded and cached as
``modules.repository`` describes; a download is only kept when it loads as a
segmentation model.
"""

from __future__ import annotations

import urllib.error  # noqa: F401 - part of this module's interface (see the tests)
import urllib.request  # noqa: F401
from pathlib import Path

from modules import repository
from modules.repository import (  # noqa: F401 - the names this module has always had
    API_ROOT,
    OBJECT_MEDIA_TYPE,
    RAW_MEDIA_TYPE,
    TIMEOUT_S,
    TOKEN_ENV,
    cache_path,
)
from modules.repository import matches_sha as _matches_sha  # noqa: F401

DEFAULT_MODEL_FILE = "segmentation.pt"


def parse_repo_spec(spec: str, default_file: str = DEFAULT_MODEL_FILE) -> tuple[str, str, str]:
    """``owner/repo[/path]`` (or a github.com URL) -> ``(owner, repo, path)``
    (see ``modules.repository.parse_repo_spec``)."""
    return repository.parse_repo_spec(spec, default_file)


def cache_dir() -> Path:
    """Per-user cache folder for downloaded models."""
    return repository.cache_root() / "models"


def _check_loads(file: Path) -> None:
    """Raise ``ValueError`` when the file does not load as a segmentation model."""
    from modules.Segmentation.model import load_model

    try:
        load_model(file, "cpu")
    except Exception as e:  # noqa: BLE001 - any failure means the file is no usable model
        raise ValueError(f"the downloaded file is not a segmentation model ({type(e).__name__})") from e


def fetch_model(spec: str, token: str | None = None, cache: Path | None = None) -> str | None:
    """Local path of the (cached) model from repository ``spec``, or ``None``
    (see ``modules.repository.fetch_file``)."""
    return repository.fetch_file(spec, DEFAULT_MODEL_FILE, "segmentation model",
                                 check=lambda file: _check_loads(file), token=token,
                                 cache=cache or cache_dir())
