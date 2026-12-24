"""Alignment models fine-tuned on singing.

The word times of the lyrics come from a wav2vec2 CTC model that was trained
on speech (the default alignment model of WhisperX for the language). In
singing, vowels are held and consonants swallowed, and the model misplaces
words. ``tools/train_singing_aligner.py`` trains it further on the words of
hand-made charts; the result replaces the default model of that language
wherever words are aligned (lyrics and transcribed words).

A model file holds what the training changed: the difference to the weights
of the default model, as 8-bit numbers with one scale per row. It is less than
a quarter of the size of the model, and useless without it. One file serves
one language, ``singing_aligner_<language>.npz``.

Only the languages whose default model is a torchaudio pipeline have such
files (``BASE_MODELS``). Everything here fails open: without a usable file the
words are aligned with the default model, as before.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from modules import repository
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules.Pitcher.pitch_context import _read_array  # the checked reader of model archives

MODEL_KIND = "ultrasinger-singing-aligner"
MODEL_FORMAT = 1
CACHE_KIND = "singing-aligner"
# The default alignment models of WhisperX that can be trained further, by language
BASE_MODELS = {
    "en": "WAV2VEC2_ASR_BASE_960H",
    "de": "VOXPOPULI_ASR_BASE_10K_DE",
    "fr": "VOXPOPULI_ASR_BASE_10K_FR",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
    "it": "VOXPOPULI_ASR_BASE_10K_IT",
}
_MAX_FILE_BYTES = 200_000_000  # unpacked: about twice what a file holds
_MAX_TEXT_BYTES = 1_000_000


def file_name(language: str) -> str:
    """The name of the model file of a language (in a folder or a repository)."""
    return f"singing_aligner_{language}.npz"


# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------

def save_changes(path: str | Path, language: str, before: Mapping, after: Mapping) -> None:
    """Write the model file: the weights ``after`` the training as differences
    to the weights ``before`` it (both state dicts of torch tensors)."""
    names, arrays = [], {}
    for name, start in before.items():
        change = (after[name].detach().cpu().float() - start.detach().cpu().float()).numpy()
        if not change.any():
            continue
        rows = change.reshape(change.shape[0], -1) if change.ndim > 1 else change.reshape(1, -1)
        scale = np.maximum(np.abs(rows).max(axis=1), 1e-12).astype(np.float32) / 127.0
        k = len(names)
        names.append(name)
        arrays[f"change_{k}"] = np.rint(rows / scale[:, None]).astype(np.int8)
        arrays[f"scale_{k}"] = scale
    if not names:
        raise ValueError("the training changed nothing")
    with open(path, "wb") as f:  # (a file object: numpy adds no ending to the name)
        np.savez_compressed(f, kind=np.array(MODEL_KIND), format=np.array(MODEL_FORMAT),
                            language=np.array(language), base=np.array(BASE_MODELS[language]),
                            names=np.array(names), **arrays)


def _open_model(archive: zipfile.ZipFile) -> tuple[str, list[str]]:
    """(language, names of the changed weights) of an opened model file, once
    it is one. Raises ValueError."""
    if sum(entry.file_size for entry in archive.infolist()) > _MAX_FILE_BYTES:
        raise ValueError("too large")
    kind = str(_read_array(archive, "kind", "U", 0, _MAX_TEXT_BYTES)[()])
    file_format = int(_read_array(archive, "format", "i", 0, _MAX_TEXT_BYTES)[()])
    if kind != MODEL_KIND or file_format != MODEL_FORMAT:
        raise ValueError(f"not format {MODEL_FORMAT}")
    language = str(_read_array(archive, "language", "U", 0, _MAX_TEXT_BYTES)[()])
    base = str(_read_array(archive, "base", "U", 0, _MAX_TEXT_BYTES)[()])
    if BASE_MODELS.get(language) != base:
        raise ValueError(f"made for another alignment model ({base})")
    names = [str(name) for name in _read_array(archive, "names", "U", 1, _MAX_TEXT_BYTES)]
    return language, names


def model_language(path: str | Path) -> str:
    """The language of a model file. Raises ValueError for a file that is none."""
    try:
        with zipfile.ZipFile(str(path)) as archive:
            return _open_model(archive)[0]
    except Exception as e:  # noqa: BLE001 - whatever a file makes the readers raise, it is no model
        raise ValueError(f"{path} is not a singing aligner model file ({e})") from e


def load_changes(path: str | Path, language: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The changes of a model file, by the name of the weight: the 8-bit rows
    and the scale of each row. Raises ValueError for a file that is none, or
    one of another language."""
    try:
        return _parse_changes(_read_file(path), path, language)
    except (OSError, MemoryError) as e:
        raise ValueError(f"{path} could not be read ({e})") from e


def _read_file(path: str | Path) -> bytes:
    """The content of a model file. Raises OSError when it cannot be read and
    ValueError when it is larger than any model."""
    with open(path, "rb") as f:
        content = f.read(_MAX_FILE_BYTES + 1)
    if len(content) > _MAX_FILE_BYTES:
        raise ValueError(f"{path} is not a singing aligner model file (too large)")
    return content


def _parse_changes(content: bytes, path: str | Path, language: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``load_changes`` for the content of the file ``path``. A ValueError is
    about the content: the same bytes fail again."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            found, names = _open_model(archive)
            if found != language:
                raise ValueError(f"it is for the language '{found}'")
            changes = {}
            for k, name in enumerate(names):
                rows = _read_array(archive, f"change_{k}", "i", 2, _MAX_FILE_BYTES)
                scale = _read_array(archive, f"scale_{k}", "f", 1, _MAX_FILE_BYTES)
                # (the largest change of a row must be a number as well, not only its scale)
                if (rows.dtype != np.int8 or len(scale) != len(rows)
                        or not (np.abs(scale) < np.finfo(np.float32).max / 128).all()):
                    raise ValueError(f"the change of '{name}' is damaged")
                changes[name] = (rows, scale)
            return changes
    except MemoryError:
        raise
    except Exception as e:  # noqa: BLE001 - whatever a file makes the readers raise, it is no model
        raise ValueError(f"{path} is not a singing aligner model file ({e})") from e


def apply_changes(model, changes: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Add the changes to the weights of the default alignment model. All of
    them must fit, else ValueError. The model stays as it is whenever this
    raises, also when a weight cannot be written half way through."""
    import torch

    weights = model.state_dict()
    for name, (rows, _scale) in changes.items():
        if name not in weights or weights[name].numel() != rows.size:
            raise ValueError(f"it does not fit the alignment model ('{name}')")
    before = {name: weights[name].detach().to("cpu", copy=True) for name in changes}
    with torch.no_grad():
        try:
            for name, (rows, scale) in changes.items():
                change = torch.from_numpy(rows.astype(np.float32) * scale.astype(np.float32)[:, None])
                start = before[name]
                weights[name].copy_(start + change.reshape(start.shape).to(start.dtype))
        except Exception:
            for name, start in before.items():
                weights[name].copy_(start)
            raise


# ---------------------------------------------------------------------------
# The models of this conversion
# ---------------------------------------------------------------------------

@dataclass
class _Source:
    """Where the models of this conversion come from (see ``configure``)."""
    model: str | None = None
    repo: str | None = None
    token: str | None = None
    files: dict = field(default_factory=dict)  # language -> (file, what names it) or None, once looked up
    used: dict = field(default_factory=dict)  # language -> name of the model that words were aligned with
    rejected: set = field(default_factory=set)  # languages whose file could not be used
    tags: dict = field(default_factory=dict)  # language -> see ``model_tag``


_source: _Source | None = None  # None: switched off


def configure(enabled: bool, model: str | None = None, repo: str | None = None, token: str | None = None) -> None:
    """Say where the models come from, at the start of a conversion.

    ``model`` is a model file, or a folder with the files of several
    languages; ``repo`` (``owner/repo``) is asked for the languages that
    ``model`` has no file for. The files are only looked up, and downloaded,
    for the languages that are aligned.
    """
    global _source
    _source = _Source((model or "").strip() or None, repo, token) if enabled else None


def _local_file(model: str, language: str) -> Path | None:
    """The file of ``language`` in the folder or file ``model``. Raises ValueError
    when there is no such path, or a single file that is no model."""
    path = Path(model)
    if path.is_dir():
        file = path / file_name(language)
        return file if file.is_file() else None
    if not path.is_file():
        raise ValueError(f"not found: {model}")
    return path if model_language(path) == language else None


def _warn(text: str) -> None:
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} {text}")


def _file_of(language: str) -> tuple[Path, str] | None:
    """The model file of a language and what names it in the messages, looked
    up once per conversion. None: the default model aligns the words."""
    source = _source
    if source is None or language not in BASE_MODELS:
        return None
    if language not in source.files:
        found = None
        if source.model:
            try:
                file = _local_file(source.model, language)
                found = (file, file.name) if file else None
            except ValueError as e:
                _warn(f"singing aligner: {e}")
        if found is None and source.repo:
            fetched = repository.fetch_optional_file(
                source.repo, file_name(language), "singing aligner model",
                check=lambda file: load_changes(file, language) and None,
                token=source.token, kind=CACHE_KIND)
            found = (Path(fetched), f"repository {source.repo}/{file_name(language)}") if fetched else None
        source.files[language] = found
    return source.files[language]


def model_tag(language: str | None, align_model_name: str | None = None) -> str:
    """What tells the alignment of this conversion for a language from another:
    a key of the content of the model file, "" for the default model (or a
    custom one, ``align_model_name``, which is never changed).

    A file whose content is no usable model has its key as well, although the
    default model aligns the words then: the next conversion with that file
    gets the same words, and one with a repaired file gets others. When the
    file could not be used for a reason outside of it (it could not be read,
    no memory was left), the tag is "": the next conversion may succeed.
    """
    found = None if align_model_name or not language else _file_of(language)
    if found is None:
        return ""
    if language not in _source.tags:
        digest = hashlib.sha256()
        try:
            with open(found[0], "rb") as f:
                while chunk := f.read(1 << 20):
                    digest.update(chunk)
            _source.tags[language] = _tag_of(digest)
        except OSError:
            _source.tags[language] = ""
    return _source.tags[language]


def _tag_of(digest) -> str:
    return digest.hexdigest()[:16]


def adapt(align_model, language: str, align_model_name: str | None = None) -> None:
    """Turn the loaded default alignment model of ``language`` into the one
    fine-tuned on singing, when there is one. A file that cannot be used is a
    warning, and the model stays the default one."""
    found = None if align_model_name else _file_of(language)
    if found is None or language in _source.rejected:
        return
    file, name = found
    try:
        content = _read_file(file)
        # (the tag is that of the bytes in use, also when the file is replaced meanwhile)
        _source.tags[language] = _tag_of(hashlib.sha256(content))
        apply_changes(align_model, _parse_changes(content, file, language))
    except Exception as e:  # noqa: BLE001 - no reason to end the conversion: the default model is there
        _source.rejected.add(language)
        if not isinstance(e, ValueError):  # not the content of the file: see model_tag
            _source.tags[language] = ""
            e = f"the singing aligner model {name} could not be used ({e or type(e).__name__})"
        _warn(f"{e} - words are aligned with the default model")
        return
    if language not in _source.used:
        print(f"{ULTRASINGER_HEAD} Word alignment with the model for singing: {blue_highlighted(name)}")
    _source.used[language] = name


def used_models() -> list[str]:
    """The names of the models that words of this conversion were aligned with."""
    return list(_source.used.values()) if _source else []
