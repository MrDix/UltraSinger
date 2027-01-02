"""Fetch a pitch context model from a repository (public or private).

The model comes from the repository of the segmentation model
(``--segmentation_model_repo``): the file ``pitch_context.npz`` in its root.
``--pitch_context_model_repo owner/repo[/path/to/model.npz]`` names another
file or repository. The file is downloaded and cached as
``modules.repository`` describes; a download is only kept when it loads as a
pitch context model.
"""

from __future__ import annotations

from pathlib import Path

from modules import repository

DEFAULT_MODEL_FILE = "pitch_context.npz"
CACHE_KIND = "pitch-context"


def repo_spec(pitch_context_model_repo: str | None, segmentation_model_repo: str | None) -> str | None:
    """The repository reference of the pitch context model: the one given for
    it, else the default file in the repository of the segmentation model.
    None when no repository is set."""
    if pitch_context_model_repo and pitch_context_model_repo.strip():
        return pitch_context_model_repo.strip()
    return repository.repository_of(segmentation_model_repo)


def describe(spec: str) -> str:
    """``owner/repo/path`` of the model a reference names (the reference
    itself when it is none)."""
    try:
        return "/".join(repository.parse_repo_spec(spec, DEFAULT_MODEL_FILE))
    except ValueError:
        return spec


def _check_loads(file: Path) -> None:
    """Raise ``ValueError`` when the file does not load as a pitch context model."""
    from modules.Pitcher.pitch_context import load_model

    try:
        load_model(file)
    except Exception as e:  # noqa: BLE001 - any failure means the file is no usable model
        raise ValueError(f"the downloaded file is not a pitch context model ({type(e).__name__})") from e


def fetch_pitch_context_model(spec: str, token: str | None = None, cache: Path | None = None,
                              optional: bool = False) -> str | None:
    """Local path of the (cached) model from repository ``spec``, or ``None``
    (see ``modules.repository.fetch_file``). The cached copy is one of its
    own, also for a file that was fetched as a segmentation model before.
    ``optional``: a repository without the file is no warning (the step is on
    by default, see ``modules.repository.fetch_optional_file``)."""
    fetch = repository.fetch_optional_file if optional else repository.fetch_file
    return fetch(spec, DEFAULT_MODEL_FILE, "pitch context model", check=lambda file: _check_loads(file),
                 token=token, cache=cache, kind=CACHE_KIND)
