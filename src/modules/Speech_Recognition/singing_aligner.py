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

import filecmp
import hashlib
import io
import os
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
class _Model:
    """What aligns the words of a language in this conversion."""
    tag: str = ""  # a key of the content of the file, "" without a usable one (see ``words_tag``)
    name: str = ""  # what names the file in the messages
    changes: dict | None = None  # None: the default model as it is


@dataclass
class _Source:
    """Where the models of this conversion come from (see ``configure``)."""
    model: str | None = None
    repo: str | None = None
    token: str | None = None
    models: dict = field(default_factory=dict)  # language -> _Model, once it was needed
    used: dict = field(default_factory=dict)  # language -> name of the model that words were aligned with
    cached: dict = field(default_factory=dict)  # the same for the words of a cached transcription
    failed: set = field(default_factory=set)  # languages whose model could not be applied (no memory, no default model)


_source: _Source | None = None  # None: switched off


def configure(enabled: bool, model: str | None = None, repo: str | None = None, token: str | None = None) -> None:
    """Say where the models come from, at the start of a conversion.

    ``model`` is a model file, or a folder with the files of several
    languages; ``repo`` (``owner/repo``) is asked for the languages that
    ``model`` has no file for. The files are only looked up, and downloaded,
    for the languages that are aligned (see ``_model_of``).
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


def languages_changed_by(model: str | Path, current: str, repo: str = "") -> list[str]:
    """The languages, but for the one of the file ``model``, whose words would be
    aligned with another model if the folder of ``model`` was given to
    ``configure`` in place of ``current`` (a folder, a file, or "" for none).

    The new folder must have the very file that is used now, whatever its name
    says. It may lack one only where the one now cannot be used either, and no
    ``repo`` is set: a file that is there keeps the one of the repository from
    being used, whether it is a model or not."""
    # It remembers results by size and time stamp: a file written again within one tick would be missed
    filecmp.clear_cache()

    def file_of(source: str, language: str) -> Path | None:
        try:
            return _local_file(source, language) if source else None
        except (ValueError, OSError):  # no such path, or no model: a conversion goes on without it
            return None

    folder, changed = str(Path(model).parent), []
    try:
        if current and os.path.samefile(folder, current):
            return []
    except OSError:  # (one of them is not there)
        pass
    for language in BASE_MODELS:
        if file_name(language) == Path(model).name:
            continue
        old, new = file_of(current, language), file_of(folder, language)
        try:
            if new is None:
                if old is not None:
                    if not repo:
                        load_changes(old, language)
                    changed.append(language)
            elif old is None or not filecmp.cmp(old, new, shallow=False):
                changed.append(language)
        except ValueError:  # what is used now is no model
            continue
        except OSError:  # (not certain)
            changed.append(language)
    return changed


def _warn(text: str) -> None:
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} {text}")


def _find_file(source: _Source, language: str) -> tuple[Path, str] | None:
    """The model file of a language and what names it in the messages."""
    if source.model:
        try:
            file = _local_file(source.model, language)
            if file:
                return file, file.name
        except (ValueError, OSError) as e:
            _warn(f"singing aligner: {e}")
    if source.repo:
        fetched = repository.fetch_optional_file(
            source.repo, file_name(language), "singing aligner model",
            check=lambda file: load_changes(file, language) and None,
            token=source.token, kind=CACHE_KIND)
        if fetched:
            return Path(fetched), f"repository {source.repo}/{file_name(language)}"
    return None


def _model_of(language: str | None, align_model_name: str | None) -> _Model:
    """What aligns the words of ``language``. It is settled when it is first
    asked for and stays the same until the next ``configure``: the file is
    found, read and checked once. All words of a conversion are aligned with
    the same model that way, whatever happens to the file meanwhile. (The
    changes stay in memory for that, less than 100 MB per language.)"""
    source = _source
    if source is None or align_model_name or language not in BASE_MODELS:
        return _Model()
    if language not in source.models:
        model = _Model()
        try:
            found = _find_file(source, language)
            if found:
                file, name = found
                content = _read_file(file)
                changes = _parse_changes(content, file, language)
                model = _Model(hashlib.sha256(content).hexdigest()[:16], name, changes)
        except Exception as e:  # noqa: BLE001 - no reason to end the conversion: the default model is there
            reason = e if isinstance(e, ValueError) else f"singing aligner: {e or type(e).__name__}"
            _warn(f"{reason} - words are aligned with the default model")
        source.models[language] = model
    return source.models[language]


# Ends the tag of words that the default model aligned although there was a file for the language
_NOT_APPLIED = ":default"


def words_tag(language: str | None, align_model_name: str | None = None) -> str | None:
    """What aligned the words of a transcription of this conversion, to be kept
    in its cache entry:

    * "" - the default model: there is no usable file for the language (or a
      custom model, ``align_model_name``, which is never changed)
    * a key of the content of the model file - the model for singing
    * that key and ":default" - the default model, because the file does not fit it
    * None - perhaps some words the one and some the other: not to be kept
    """
    model = _model_of(language, align_model_name)
    if not model.tag:
        return ""
    if language in _source.failed:
        return None
    return model.tag if language in _source.used else model.tag + _NOT_APPLIED


def stood_in_for(language: str) -> None:
    """Another model than that of ``language`` aligned some words: the default
    one of the language could not be loaded."""
    if _model_of(language, None).tag:
        _source.failed.add(language)


def accept_cached(tag: str, language: str | None, align_model_name: str | None = None) -> bool:
    """Whether this conversion would align the words of a cached transcription
    the way its ``words_tag`` says. The words of a model for singing that are
    accepted are remembered (see ``cached_models``)."""
    model = _model_of(language, align_model_name)
    if not model.tag:
        return tag == "" or tag.endswith(_NOT_APPLIED)  # the default model aligned them
    if tag == model.tag:
        _source.cached[language] = model.name
        return True
    return tag == model.tag + _NOT_APPLIED


def adapt(align_model, language: str, align_model_name: str | None = None) -> None:
    """Turn the loaded default alignment model of ``language`` into the one
    fine-tuned on singing, when there is one. A model that cannot be applied is
    a warning, and the default one stays for the rest of the conversion."""
    model = _model_of(language, align_model_name)
    if model.changes is None or language in _source.failed:
        return
    try:
        apply_changes(align_model, model.changes)
    except ValueError as e:  # it fits no default model: the same in each conversion with this file
        model.changes = None
        _warn(f"{model.name}: {e} - words are aligned with the default model")
        return
    except Exception as e:  # noqa: BLE001 - no reason to end the conversion: the default model is there
        _source.failed.add(language)
        _warn(f"the singing aligner model {model.name} could not be used ({e or type(e).__name__}) "
              f"- words are aligned with the default model")
        return
    if language not in _source.used:
        print(f"{ULTRASINGER_HEAD} Word alignment with the model for singing: {blue_highlighted(model.name)}")
    _source.used[language] = model.name


def cached_models() -> list[str]:
    """The names of the models that the words of a cached transcription were aligned with."""
    return list(_source.cached.values()) if _source else []


def used_models() -> list[str]:
    """The names of the models that words of this conversion were aligned with."""
    if _source is None:
        return []
    return [name + (" (not for all words)" if language in _source.failed else "")
            for language, name in _source.used.items()]
