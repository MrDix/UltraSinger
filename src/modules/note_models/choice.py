"""Which model makes the notes of a conversion (``--note_model``)."""

from __future__ import annotations

from typing import NamedTuple

from modules.note_models import entry, store

AUTO, OWN, REPOSITORY, DOWNLOADED, NONE = "auto", "own", "repository", entry.MODEL_ID, "none"
NOTE_MODEL_CHOICES = (AUTO, OWN, REPOSITORY, DOWNLOADED, NONE)


class NoteModel(NamedTuple):
    source: str       # OWN, REPOSITORY, DOWNLOADED or NONE
    problem: str = ""  # why it is not the one that was asked for, or not used although it is there


def why_not_ready() -> str:
    """Why the downloadable model cannot be used ("" when it can)."""
    return {
        store.MISSING: f"{entry.TITLE} is not downloaded",
        store.UNFINISHED: f"the download of {entry.TITLE} is not finished",
        store.NO_CONSENT: f"there is no consent to the licence of {entry.TITLE} ({entry.LICENCE})",
        store.READY: "",
    }[store.state()]


def choose(wanted: str, own_file: str | None, repository: str | None) -> NoteModel:
    """The source of the notes for the setting ``wanted``.

    ``auto``: the user's own file, else the model of the repository, else the
    downloaded model, else none (notes that follow the words). A choice that is
    not there falls back to ``auto``, and the result says why. That files of
    the downloadable model lie there without a consent is told as well; that it
    is not downloaded is no message in ``auto``.
    """
    problem = ""
    if wanted == NONE:
        return NoteModel(NONE)
    if wanted == OWN:
        if own_file:
            return NoteModel(OWN)
        problem = "no segmentation model file is set (--segmentation_model)"
    elif wanted == REPOSITORY:
        if repository:
            return NoteModel(REPOSITORY)
        problem = "no model repository is set (--segmentation_model_repo)"
    elif wanted == DOWNLOADED:
        problem = why_not_ready()
        if not problem:
            return NoteModel(DOWNLOADED)
    if own_file:
        return NoteModel(OWN, problem)
    if repository:
        return NoteModel(REPOSITORY, problem)
    now = store.state()
    if now == store.READY:
        return NoteModel(DOWNLOADED, problem)
    return NoteModel(NONE, problem or (why_not_ready() if now == store.NO_CONSENT else ""))
