"""OS helper functions."""

import hashlib
import os
import re
import shutil
from pathlib import Path

from modules.console_colors import ULTRASINGER_HEAD, red_highlighted


def create_folder(folder_name: str) -> None:
    """Creates a folder if it doesn't exist."""
    print(f"{ULTRASINGER_HEAD} Creating output folder. -> {folder_name}")
    is_exist = os.path.exists(folder_name)
    if not is_exist:
        os.makedirs(folder_name)


def move(original: str, target: str) -> None:
    """Moves a file from one location to another."""
    shutil.move(original, target)


def copy(original: str, target: str) -> None:
    """Copies a file from one location to another."""
    shutil.copy(original, target)


def rename(original: str, target: str) -> None:
    """Renames a file."""
    os.rename(original, target)


def current_executor_path() -> str:
    """Current executor path"""
    return os.getcwd()


def path_join(path1: str, path2: str) -> str:
    """Joins two paths together"""
    return os.path.join(path1, path2)


def check_file_exists(file_path: str) -> bool:
    """Checks if a file exists."""
    return os.path.isfile(file_path)


def check_if_folder_exists(song_output: str) -> bool:
    """Checks if a folder exists."""
    return os.path.isdir(song_output)


def remove_folder(cache_path):
    """Removes a folder."""
    shutil.rmtree(cache_path)


FILENAME_REPLACEMENTS = (('?:"', ""), ("<", "("), (">", ")"), ("/\\|*", "-"))

# Characters of a song name ("Artist - Title") in the names of its folder and
# files, counted as Windows counts them in paths (see utf16_len). The longest
# paths made from it are those of the separated stems, on Windows 177
# characters plus the user name plus the song name:
#   %LOCALAPPDATA%\UltraSinger\cache\<cache folder>\separated\<model>\<song name>\no_vocals.wav
# and, in a cache kept in the song folder, which holds the name twice:
#   <output folder>\<song name> (2)\cache\separated\<model>\<song name>\no_vocals.wav
# With 60, both stay below the Windows path limit of 260 characters for a user
# name of up to 20 and an output folder of up to 50 characters.
MAX_NAME_CHARS = 60
# Hex characters of the hash that ends a shortened name
_NAME_HASH_CHARS = 6


def utf16_len(text: str) -> int:
    """Length of ``text`` as Windows counts it in paths: in UTF-16 units, so a
    character outside the Basic Multilingual Plane (e.g. an emoji) counts twice."""
    return len(text) + sum(1 for char in text if ord(char) > 0xFFFF)


def utf16_prefix(text: str, units: int) -> str:
    """The longest beginning of ``text`` that takes at most ``units`` UTF-16
    units (see utf16_len), of whole characters only."""
    used = 0
    for i, char in enumerate(text):
        used += 2 if ord(char) > 0xFFFF else 1
        if used > units:
            return text[:i]
    return text


def sanitize_filename(fname: str) -> str:
    """Sanitize filename: without the characters that paths cannot hold, and
    shortened to ``MAX_NAME_CHARS`` characters (see ``cap_name_length``)"""
    return cap_name_length(_path_safe(fname))


def _path_safe(fname: str) -> str:
    """``fname`` without the characters that paths cannot hold (not shortened)."""
    for old, new in FILENAME_REPLACEMENTS:
        for char in old:
            fname = fname.replace(char, new)
    # Windows silently drops trailing periods and spaces from folder names,
    # which would make the created path differ from the one used later on
    return fname.rstrip(" .")


# The most characters of a name the title note takes (see song_basename): the rest
# is left for "Artist - Title"
MAX_NOTE_NAME_CHARS = MAX_NAME_CHARS // 2


def clean_title_note(note: str | None) -> str:
    """The title note (``--title_note``) as it is added: on one line, without
    surrounding or repeated spaces; ``""`` for none."""
    return " ".join((note or "").split())


def noted_title(title: str, note: str | None) -> str:
    """``title`` with the title note after it (one space between), or ``title``
    itself without a note. Only the song folder, its file names and the chart's
    #TITLE get the note: lookups by the title use the title without it."""
    note = clean_title_note(note)
    return f"{title} {note}" if note else title


def without_title_note(title: str, note: str | None) -> str:
    """``title`` without the title note at its end (with the space before it), e.g.
    the #TITLE of a chart an earlier conversion with the same note wrote; else
    ``title``. Only for a chart that is such an output (see ``named_with_title_note``):
    a title may end with the same words by itself, e.g. "Song (Live)"."""
    note = clean_title_note(note)
    if note and title.endswith(f" {note}"):
        return title[:-len(note) - 1].rstrip()
    return title


def title_note_for_names(note: str | None) -> str:
    """The title note as ``song_basename`` puts it into names: valid in a file name
    and at most ``MAX_NOTE_NAME_CHARS`` characters; ``""`` for none."""
    safe_note = _path_safe(clean_title_note(note))
    if utf16_len(safe_note) > MAX_NOTE_NAME_CHARS:
        safe_note = utf16_prefix(safe_note, MAX_NOTE_NAME_CHARS).rstrip(" .")
    return safe_note


def named_with_title_note(chart_path: str, artist: str, title: str, note: str | None) -> bool:
    """Whether the chart file ``chart_path`` of ``artist`` and ``title`` is an output
    of a conversion with the title note: ``title`` ends with the note, and the file
    or its folder (also numbered, "... (1)") has the name ``song_basename`` gives the
    title without the note and the note."""
    if not title_note_for_names(note) or without_title_note(title, note) == title:
        return False
    name = song_basename(artist, without_title_note(title, note), note)
    path = Path(chart_path)
    return name in (path.stem, re.sub(r" \(\d+\)$", "", path.parent.name))


def song_basename(artist: str, title: str, note: str | None = None) -> str:
    """The name of a song folder and of the files in it, "Artist - Title" (with
    the title note, see ``noted_title``), valid as a file name (see
    ``sanitize_filename``).

    A name that is too long is shortened before the note, so that the note stays
    whole at its end; a note itself takes at most ``MAX_NOTE_NAME_CHARS`` characters
    of the name (a longer one is cut there). Without a note the name is that of
    ``sanitize_filename``."""
    safe_note = title_note_for_names(note)
    if not safe_note:
        return sanitize_filename(f"{artist} - {title}")
    head = cap_name_length(_path_safe(f"{artist} - {title}"), MAX_NAME_CHARS - utf16_len(safe_note) - 1)
    return f"{head} {safe_note}"


def cap_name_length(name: str, max_chars: int = MAX_NAME_CHARS) -> str:
    """``name``, or when it is longer than ``max_chars`` characters (see
    utf16_len) its beginning (ended at a word) and a short hash of the whole
    name: a name is always shortened alike, and long names that begin alike
    stay apart."""
    if utf16_len(name) <= max_chars:
        return name
    # "surrogatepass": a file name on Windows can hold an unpaired surrogate
    digest = hashlib.sha256(name.encode("utf-8", "surrogatepass")).hexdigest()[:_NAME_HASH_CHARS]
    head = utf16_prefix(name, max_chars - _NAME_HASH_CHARS - 1)
    # End at a word, unless that drops more than a third
    word_end = head.rfind(" ")
    if name[len(head)] != " " and word_end >= len(head) * 2 // 3:
        head = head[:word_end]
    # No dangling separator, and no trailing period or space (see sanitize_filename)
    head = head.rstrip(" .-([")
    return f"{head} {digest}" if head else digest


def get_unused_song_output_dir(path: str) -> str:
    """``path``, or when that folder exists the first of ``path (1)``,
    ``path (2)``, ... that does not (only the last folder name changes)"""
    if not check_if_folder_exists(path):
        return path
    for i in range(1, 1000):
        candidate = f"{path} ({i})"
        if not check_if_folder_exists(candidate):
            return candidate
    print(
        f"{ULTRASINGER_HEAD} {red_highlighted('Error: Could not create output folder! (999) is the maximum number of tries.')}"
    )
    raise ValueError("Could not create output folder! (999) is the maximum number of tries.")
