"""Ultrastar writer module"""

import itertools
import re
import langcodes
import numpy as np
from packaging import version

from modules.console_colors import ULTRASINGER_HEAD
from modules.Ultrastar.coverter.ultrastar_converter import (
    real_bpm_to_ultrastar_bpm,
    second_to_beat, )
from modules.Ultrastar.coverter.ultrastar_midi_converter import convert_midi_note_to_ultrastar_note
from modules.Ultrastar.ultrastar_parser import header_tag, is_note_line, is_relative_tag, read_chart_lines, \
    relative_line_break
from modules.Ultrastar.ultrastar_txt import UltrastarTxtValue, UltrastarTxtTag, UltrastarTxtNoteTypeTag, \
    FILE_ENCODING
from modules.Ultrastar.ultrastar_score_calculator import Score
from modules.Midi.MidiSegment import MidiSegment


def get_multiplier(real_bpm: float) -> int:
    """Calculates the multiplier so that real_bpm * multiplier >= 400.

    A higher multiplier gives finer beat resolution, reducing rounding errors
    when converting seconds to integer beats. The threshold of 400 ensures
    at least ~6.67 beats per second at the lowest BPM.
    """

    if real_bpm <= 0:
        raise Exception("BPM must be positive")

    multiplier = 1
    while real_bpm * multiplier < 400:
        multiplier += 1
    return multiplier


def note_beats(
        midi_segments: list[MidiSegment],
        gap: float,
        real_bpm: float,
        multiplication: int) -> list[tuple[int, int]]:
    """Start beat and duration of each note on the written beat grid.

    Start and end are each rounded to the nearest beat. (Rounding the start
    down and the duration up instead started notes half a beat early on
    average, and the overlap guard then pushed each note of a run of adjacent
    notes a little later than the one before - several beats by the end of
    a long run.) A note never starts before the previous one ends and lasts
    at least one beat.
    """
    beats = []
    previous_end_beat = 0
    for midi_segment in midi_segments:
        start_beat = round(second_to_beat((midi_segment.start - gap) * multiplication, real_bpm))
        end_beat = round(second_to_beat((midi_segment.end - gap) * multiplication, real_bpm))
        start_beat = max(start_beat, previous_end_beat)
        duration = max(1, end_beat - start_beat)
        beats.append((start_beat, duration))
        previous_end_beat = start_beat + duration
    return beats


# When the view changes to the next line (see linebreak_beat)
LINEBREAK_TIMINGS = ("yass", "usdx", "after_last_note")
DEFAULT_LINEBREAK_TIMING = "yass"


def linebreak_beat(last_end: int, next_start: int, timing: str, seconds_per_beat: float) -> int:
    """Beat of the line break between a line whose last note ends on ``last_end``
    and the next line, which starts on ``next_start``: the view changes to the
    next line on this beat.

    - ``yass``: as the auto-correction of the YASS editor does it. In a pause
      of 2 s or more the sung line stays 1 s after its last note (2 s from a
      pause of 4 s on), so the singer can still see how well it was sung. In
      shorter pauses the view changes 2 to 4 beats before the next line (10
      beats after the line in a pause of more than 16 beats).
    - ``usdx``: as the line break correction of the UltraStar Deluxe editor
      does it: 2 beats after the line, 1 beat in a pause of 2 beats, and on
      the next line's start when the lines are closer.
    - ``after_last_note``: right when the last note of the line ends.

    The beat is never before the end of the line nor after the start of the
    next one. Any other ``timing`` raises ``ValueError``.
    """
    if timing not in LINEBREAK_TIMINGS:
        raise ValueError(f"unknown line break timing {timing!r}, use one of {', '.join(LINEBREAK_TIMINGS)}")
    pause = next_start - last_end
    if timing == "yass":
        pause_s = pause * seconds_per_beat
        if pause_s >= 4.0:
            beat = last_end + int(2.0 / seconds_per_beat)
        elif pause_s >= 2.0:
            beat = last_end + int(1.0 / seconds_per_beat)
        elif pause <= 1:
            beat = last_end
        elif pause <= 8:
            beat = next_start - 2
        elif pause <= 12:
            beat = next_start - 3
        elif pause <= 16:
            beat = next_start - 4
        else:
            beat = last_end + 10
    elif timing == "usdx":
        if pause < 2:
            beat = next_start
        elif pause == 2:
            beat = last_end + 1
        else:
            beat = last_end + 2
    else:
        beat = last_end
    return min(max(beat, last_end), max(next_start, last_end))


def get_language_name(language: str) -> str:
    """Creates the language name from the language code"""

    return langcodes.Language.make(language=language).display_name()


def create_ultrastar_txt(
        midi_segments: list[MidiSegment],
        ultrastar_file_output: str,
        ultrastar_class: UltrastarTxtValue,
        real_bpm: float,
        linebreak_timing: str = DEFAULT_LINEBREAK_TIMING,
        split_lines: bool = False) -> None:
    """Creates an Ultrastar txt file from the automation data.

    ``linebreak_timing`` sets when the view changes to the next line (see
    ``linebreak_beat``); an unknown value raises ``ValueError`` before anything
    is written. ``split_lines`` splits lines at the pauses of the singing and
    long lines into shorter ones (see ``_split_lines_at_pauses``).
    """
    if linebreak_timing not in LINEBREAK_TIMINGS:
        raise ValueError(
            f"unknown line break timing {linebreak_timing!r}, use one of {', '.join(LINEBREAK_TIMINGS)}")

    print(f"{ULTRASINGER_HEAD} Creating UltraStar file {ultrastar_file_output}")

    ultrastar_bpm = real_bpm_to_ultrastar_bpm(real_bpm)
    multiplication = get_multiplier(ultrastar_bpm)
    ultrastar_bpm = ultrastar_bpm * multiplication
    silence_split_duration = calculate_silent_beat_length(midi_segments)

    with open(ultrastar_file_output, "w", encoding=FILE_ENCODING) as file:
        gap = midi_segments[0].start

        if version.parse(ultrastar_class.version) >= version.parse("1.0.0"):
            file.write(f"#{UltrastarTxtTag.VERSION.value}:{ultrastar_class.version}\n")
        file.write(f"#{UltrastarTxtTag.ARTIST.value}:{ultrastar_class.artist}\n")
        file.write(f"#{UltrastarTxtTag.TITLE.value}:{ultrastar_class.title}\n")
        if ultrastar_class.year is not None:
            file.write(f"#{UltrastarTxtTag.YEAR.value}:{ultrastar_class.year}\n")
        if ultrastar_class.language is not None:
            file.write(f"#{UltrastarTxtTag.LANGUAGE.value}:{get_language_name(ultrastar_class.language)}\n")
        if ultrastar_class.genre:
            file.write(f"#{UltrastarTxtTag.GENRE.value}:{ultrastar_class.genre}\n")
        if ultrastar_class.cover is not None:
            file.write(f"#{UltrastarTxtTag.COVER.value}:{ultrastar_class.cover}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.2.0"):
            if ultrastar_class.coverUrl is not None:
                file.write(f"#{UltrastarTxtTag.COVERURL.value}:{ultrastar_class.coverUrl}\n")
        if ultrastar_class.background is not None:
            file.write(f"#{UltrastarTxtTag.BACKGROUND.value}:{ultrastar_class.background}\n")
        file.write(f"#{UltrastarTxtTag.MP3.value}:{ultrastar_class.mp3}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.1.0"):
            file.write(f"#{UltrastarTxtTag.AUDIO.value}:{ultrastar_class.audio}\n")
            if ultrastar_class.vocals is not None:
                file.write(f"#{UltrastarTxtTag.VOCALS.value}:{ultrastar_class.vocals}\n")
            if ultrastar_class.instrumental is not None:
                file.write(f"#{UltrastarTxtTag.INSTRUMENTAL.value}:{ultrastar_class.instrumental}\n")
        if ultrastar_class.video is not None:
            file.write(f"#{UltrastarTxtTag.VIDEO.value}:{ultrastar_class.video}\n")
        if ultrastar_class.videoGap is not None:
            file.write(f"#{UltrastarTxtTag.VIDEOGAP.value}:{ultrastar_class.videoGap}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.2.0"):
            if ultrastar_class.videoUrl is not None:
                file.write(f"#{UltrastarTxtTag.VIDEOURL.value}:{ultrastar_class.videoUrl}\n")
        file.write(f"#{UltrastarTxtTag.BPM.value}:{round(ultrastar_bpm, 2)}\n")  # not the real BPM!
        file.write(f"#{UltrastarTxtTag.GAP.value}:{int(gap * 1000)}\n")
        if version.parse(ultrastar_class.version) >= version.parse("1.1.0"):
            if ultrastar_class.tags is not None:
                file.write(f"#{UltrastarTxtTag.TAGS.value}:{ultrastar_class.tags}\n")
        file.write(f"#{UltrastarTxtTag.CREATOR.value}:{ultrastar_class.creator}\n")

        beats = note_beats(midi_segments, gap, real_bpm, multiplication)
        seconds_per_beat = 60 / (real_bpm * multiplication)

        def break_beat(i: int) -> int:
            # Never before the written end of the line's last note, so the
            # line stays visible until that note is sung
            end_beat = beats[i][0] + beats[i][1]
            next_beat = beats[i + 1][0] if i + 1 < len(beats) else end_beat
            return linebreak_beat(end_beat, next_beat, linebreak_timing, seconds_per_beat)

        def break_time(i: int) -> float:
            return break_beat(i) * seconds_per_beat

        # Decide after which notes a linebreak is written (LRCLIB flags or
        # silence-based fallback, split at pauses and by length, plus a
        # maximum-line-length safety net).
        split_breaks: set[int] = set()
        pause_breaks: set[int] = set()
        break_indices = _compute_linebreak_indices(
            midi_segments, silence_split_duration, split_lines, split_breaks, break_time, pause_breaks
        )
        _merge_short_lines(midi_segments, break_indices, break_time, split_breaks=split_breaks,
                           kept_breaks=pause_breaks)

        # Write the singing part

        for i, midi_segment in enumerate(midi_segments):
            start_beat, duration = beats[i]

            # Use note_type from LRCLIB metadata (: normal, F freestyle)
            note_type = getattr(midi_segment, "note_type", UltrastarTxtNoteTypeTag.NORMAL.value)

            # : 10 10 10 w
            # ':'   start midi part (or 'F' for freestyle)
            # 'n1'  start at real beat
            # 'n2'  duration at real beat
            # 'n3'  pitch where 0 == C4
            # 'w'   lyric
            line = f"{note_type} " \
                   f"{str(start_beat)} " \
                   f"{str(duration)} " \
                   f"{str(convert_midi_note_to_ultrastar_note(midi_segment))} " \
                   f"{midi_segment.word}\n"

            file.write(line)

            if i in break_indices:
                file.write(f"{UltrastarTxtTag.LINEBREAK.value} {break_beat(i)}\n")
        file.write(f"{UltrastarTxtTag.FILE_END.value}")


# Maximum visible characters per line before the safety net forces an extra
# break. Manually-authored charts stay around 25-40 characters; beyond ~45
# the notes get compressed to unreadable slivers (each note's width shrinks
# with the line's total duration) and the lyric line overflows the screen.
_MAX_LINE_CHARS = 45
# Never create a line shorter than this via forced splits.
_MIN_SPLIT_CHARS = 10
# A line of at most _SHORT_LINE_WORDS words that would be on screen for less
# than this joins a neighbouring line: it changes too fast to be read
_MIN_LINE_SHOWN_S = 1.0
_SHORT_LINE_WORDS = 2
# Splitting lines at the pauses of the singing (see _split_lines_at_pauses).
# Measured on 100 songs with hand-made reference charts: a word boundary with
# a pause of 0.3-0.5 s starts a line of the reference in about 70 % of the
# cases, one without a pause in about 25 %.
_SPLIT_PAUSE_S = 0.25  # a pause at least this long always ends a line
_SPLIT_LONG_LINE_S = 3.0  # a line longer than this is split at its best boundary
_SPLIT_MIN_PIECE_S = 0.4  # no piece of a split line is shorter than this
_SPLIT_MIDDLE_WEIGHT_S = 0.4  # seconds of pause one line length off the middle costs
_REPEAT_MIN_WORDS = 3  # repeated lines with at least this many words split alike


def _compute_linebreak_indices(
    midi_segments: list[MidiSegment],
    silence_split_duration: float | None,
    split_lines: bool = False,
    split_breaks: set[int] | None = None,
    break_time=None,
    pause_breaks: set[int] | None = None,
) -> set[int]:
    """Return the indices after which a linebreak is written.

    Primary source: LRCLIB ``line_break_after`` flags when present,
    otherwise silence-based detection (only the longest gaps become
    breaks). Both are followed by a maximum-line-length safety net that
    splits overlong lines at the largest pause on a word boundary - one
    huge line compresses every note to an unreadable sliver and pushes
    the lyrics off-screen. With ``split_lines`` the lines are split at
    the pauses of the singing and long lines into shorter ones first (see
    ``_split_lines_at_pauses``); the breaks this adds go into
    ``split_breaks`` when it is given (also those of the safety net, then),
    those of the split alone into ``pause_breaks`` (not those it makes
    for the maximum line length only). ``break_time(i)`` is the
    time of a line break after note ``i`` (see ``_merge_short_lines``).
    Each run of notes without lyrics (``MidiSegment.no_lyrics``) gets lines
    of its own on top of these breaks (see ``_no_lyrics_breaks``).
    """
    n = len(midi_segments)
    breaks: set[int] = set()

    has_lrclib_linebreaks = any(
        getattr(ms, "line_break_after", False) for ms in midi_segments
    )
    if has_lrclib_linebreaks:
        breaks = {
            i for i, ms in enumerate(midi_segments)
            if getattr(ms, "line_break_after", False) and i != n - 1
        }
    elif silence_split_duration is not None:
        # Workaround for separated words whose ends drift too far away
        separated_word_silence: list[float] = []
        for i, ms in enumerate(midi_segments):
            silence = (midi_segments[i + 1].start - ms.end) if i < n - 1 else 0
            if not ms.word.endswith(" "):
                separated_word_silence.append(silence)
                continue
            if i != n - 1 and (
                    silence > silence_split_duration
                    or any(s > silence_split_duration
                           for s in separated_word_silence)):
                breaks.add(i)
            separated_word_silence = []

    breaks |= _no_lyrics_breaks(midi_segments)
    before = set(breaks)
    if split_lines:
        length_breaks: set[int] = set()
        _split_lines_at_pauses(midi_segments, breaks, break_time, length_breaks)
        if pause_breaks is not None:
            pause_breaks.update(breaks - before - length_breaks)
    _enforce_max_line_length(midi_segments, breaks)
    if split_lines and split_breaks is not None:
        # also the breaks of the safety net: its pieces are made as well
        split_breaks.update(breaks - before)
    return breaks


def _no_lyrics_breaks(midi_segments: list[MidiSegment]) -> set[int]:
    """The line breaks that give each run of notes without lyrics
    (``MidiSegment.no_lyrics``) lines of its own: before and after the run,
    and within it at its pauses of at least ``_SPLIT_PAUSE_S`` and where a
    piece would be longer than ``_SPLIT_LONG_LINE_S`` or than
    ``_MAX_LINE_CHARS`` (at its longest pause). Such a run holds no word on,
    so no word is cut there; the other line breaks never fall before a "~"."""
    n = len(midi_segments)
    breaks: set[int] = set()

    def gap(k: int) -> float:
        return midi_segments[k + 1].start - midi_segments[k].end

    def split(a: int, b: int) -> None:
        chars = len("".join(midi_segments[k].word for k in range(a, b + 1)).rstrip())
        if a >= b or (midi_segments[b].end - midi_segments[a].start <= _SPLIT_LONG_LINE_S
                      and chars <= _MAX_LINE_CHARS):
            return
        # the longest pause, of equal ones the one nearest the middle
        k = max(range(a, b), key=lambda k: (round(gap(k), 3), -abs(2 * k + 1 - a - b)))
        breaks.add(k)
        split(a, k)
        split(k + 1, b)

    first = 0
    while first < n:
        if not midi_segments[first].no_lyrics:
            first += 1
            continue
        last = first
        while last + 1 < n and midi_segments[last + 1].no_lyrics:
            last += 1
        if first > 0:
            breaks.add(first - 1)
        if last < n - 1:
            breaks.add(last)
        start = first
        for k in range(first, last):
            if gap(k) >= _SPLIT_PAUSE_S:
                breaks.add(k)
                split(start, k)
                start = k + 1
        split(start, last)
        first = last + 1
    return breaks


def _line_words(midi_segments: list[MidiSegment], a: int, b: int) -> tuple[str, ...]:
    """The words of the notes ``a`` to ``b`` as compared between lines: in
    lower case, without punctuation and hold marks."""
    text = "".join(midi_segments[k].word for k in range(a, b + 1)).replace("~", "")
    words = (re.sub(r"[^\w']", "", w.lower()) for w in text.split())
    return tuple(w for w in words if w)


def _split_lines_at_pauses(
    midi_segments: list[MidiSegment],
    breaks: set[int],
    break_time=None,
    length_breaks: set[int] | None = None,
) -> None:
    """Split lines at the pauses of the singing, and long lines into shorter ones.

    Modifies ``breaks`` in place. Lines of found lyrics are lines of a lyrics
    sheet: hand-made charts split them further, mostly where the singer
    pauses (a line of a reference chart is about 1.6 s long, one of a lyrics
    sheet about 2.5 s). A line is split after a word (a note whose text ends
    with a space) when both pieces are at least ``_SPLIT_MIN_PIECE_S`` long;
    a piece of at most ``_SHORT_LINE_WORDS`` words must be on screen for at
    least ``_MIN_LINE_SHOWN_S`` (by ``break_time``, see
    ``_merge_short_lines``; without it, sung that long), so that
    ``_merge_short_lines`` does not join it to a neighbour again (and
    repeated lines stay split alike); the first and the last line of the
    song are exempt there as well.
    Of these places, the one with the longest pause to the next note wins,
    a pause shortened by ``_SPLIT_MIDDLE_WEIGHT_S`` for each line length it
    is off the middle of the line: of the places with a pause of at least
    ``_SPLIT_PAUSE_S``, when there is one, and else of all of them when the
    line is longer than ``_SPLIT_LONG_LINE_S``. Both pieces are split again
    the same way.

    Lines with the same words (a repeated chorus line, at least
    ``_REPEAT_MIN_WORDS`` words) are then split alike, so that they look the
    same each time: as most of them were split (or, when that leaves a copy
    over ``_MAX_LINE_CHARS``, also split further as others were), as long
    as every piece keeps at least half of ``_SPLIT_MIN_PIECE_S`` (and the
    rule for short pieces) and no piece is longer than ``_MAX_LINE_CHARS``
    (the pieces of every line are taken after the maximum line length is
    enforced on them, at places that make pieces as above when there are
    any; the breaks made only for that go into ``length_breaks`` when it is
    given). No line is split before a ``~``
    that holds a word on.

    On 100 songs with hand-made reference charts, the share of the reference
    line starts with a line start within 0.25 s rose from 59 % to 74 % with
    found lyrics; there were about as many lines as in the references
    instead of three in four.
    """
    n = len(midi_segments)
    if n < 2:
        return

    def word_end(k: int) -> bool:
        # a following "~" holds the same word on: no word end before it
        return midi_segments[k].word.endswith(" ") and not (
            k + 1 < n and midi_segments[k + 1].word.startswith("~"))

    def piece_fits(first: int, last: int, minimum: float = _SPLIT_MIN_PIECE_S) -> bool:
        """Whether the notes ``first`` to ``last`` make a piece of a line: at
        least ``minimum`` long, and not a line that ``_merge_short_lines``
        would join to a neighbour again (at most ``_SHORT_LINE_WORDS``
        words on screen for less than ``_MIN_LINE_SHOWN_S``, by
        ``break_time``; without it, sung for less: a line is on screen at
        least while it is sung)."""
        sung = midi_segments[last].end - midi_segments[first].start
        if sung < minimum:
            return False
        text = "".join(midi_segments[k].word for k in range(first, last + 1))
        if len(text.replace("~", " ").split()) > _SHORT_LINE_WORDS or first == 0 or last == n - 1:
            return True
        shown = break_time(last) - break_time(first - 1) if break_time is not None else sung
        return shown >= _MIN_LINE_SHOWN_S

    def best_split(a: int, b: int) -> int | None:
        """Where the line of the notes ``a`` to ``b`` is split (None: not at all)."""
        start, end = midi_segments[a].start, midi_segments[b].end
        length = end - start
        best = best_at_pause = None
        for k in range(a, b):
            if not word_end(k):
                continue
            if not (piece_fits(a, k) and piece_fits(k + 1, b)):
                continue
            pause = midi_segments[k + 1].start - midi_segments[k].end
            off_middle = abs((midi_segments[k + 1].start - start) / length - 0.5) if length > 0 else 0.0
            score = (pause - _SPLIT_MIDDLE_WEIGHT_S * off_middle, k)
            if best is None or score > best:
                best = score
            if pause >= _SPLIT_PAUSE_S and (best_at_pause is None or score > best_at_pause):
                best_at_pause = score
        if best_at_pause is not None:
            return best_at_pause[1]
        if best is not None and length > _SPLIT_LONG_LINE_S:
            return best[1]
        return None

    def split(a: int, b: int) -> list[int]:
        """The breaks within the line of the notes ``a`` to ``b``, in order."""
        cuts, pending = [], [(a, b)]
        while pending:
            first, last = pending.pop()
            if first >= last:
                continue
            k = best_split(first, last)
            if k is not None:
                cuts.append(k)
                pending += [(first, k), (k + 1, last)]
        return sorted(cuts)

    def visible_chars(a: int, b: int) -> int:
        return len("".join(midi_segments[k].word for k in range(a, b + 1)).rstrip())

    lines = list(zip([0] + [i + 1 for i in sorted(breaks)], sorted(breaks) + [n - 1]))
    inner: dict[tuple[int, int], list[int]] = {}
    # the cuts of the maximum line length alone (not at a pause of the split)
    length_cuts: dict[tuple[int, int], set[int]] = {}
    for a, b in lines:
        # ``split``, then the maximum line length enforced on the pieces, so
        # that the patterns of repeated lines below are those written
        cuts = split(a, b)
        local = {k - a for k in cuts}
        _enforce_max_line_length(
            midi_segments[a:b + 1], local,
            preferred=lambda first, k, last, a=a: piece_fits(first + a, k + a) and piece_fits(k + 1 + a, last + a))
        inner[(a, b)] = sorted(k + a for k in local)
        length_cuts[(a, b)] = set(inner[(a, b)]) - set(cuts)

    # Repeated lines split alike: the pattern is the number of words of
    # each piece.
    def word_ends(a: int, b: int) -> list[int]:
        return [k for k in range(a, b) if word_end(k)] + [b]

    def pattern(line: tuple[int, int]) -> tuple[int, ...]:
        ends = word_ends(*line)
        cuts = [ends.index(k) + 1 for k in inner[line]] + [len(ends)]
        return tuple(c - p for p, c in zip([0] + cuts, cuts))

    groups: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for line in lines:
        words = _line_words(midi_segments, *line)
        if len(words) >= _REPEAT_MIN_WORDS and len(words) == len(word_ends(*line)):
            groups.setdefault(words, []).append(line)

    def cuts_by(line: tuple[int, int], words_per_piece: tuple[int, ...]) -> list[int]:
        ends = word_ends(*line)
        cuts, count = [], 0
        for words in words_per_piece[:-1]:
            count += words
            cuts.append(ends[count - 1])
        return cuts

    def pieces(line: tuple[int, int], cuts: list[int]) -> list[tuple[int, int]]:
        return list(zip([line[0]] + [k + 1 for k in cuts], cuts + [line[1]]))

    def fits(line: tuple[int, int], cuts: list[int]) -> bool:
        """Whether the pieces of ``line`` by ``cuts`` fit as a repeated line's."""
        return all(piece_fits(s, e, _SPLIT_MIN_PIECE_S / 2) and visible_chars(s, e) <= _MAX_LINE_CHARS
                   for s, e in pieces(line, cuts))

    def cut_words(words_per_piece: tuple[int, ...]) -> set[int]:
        """After how many words a pattern splits."""
        return set(itertools.accumulate(words_per_piece[:-1]))

    def too_long(line: tuple[int, int], words_per_piece: tuple[int, ...]) -> bool:
        """Whether a pattern leaves a piece of ``line`` over the length limit."""
        return any(visible_chars(s, e) > _MAX_LINE_CHARS
                   for s, e in pieces(line, cuts_by(line, words_per_piece)))

    for group in groups.values():
        patterns: dict[tuple[int, ...], int] = {}
        for line in group:
            patterns[pattern(line)] = patterns.get(pattern(line), 0) + 1
        if len(patterns) < 2:
            continue
        # the most common pattern; of equally common ones, the one with more
        # pieces. When it leaves a line too long, the most common one that
        # keeps its splits and splits further so that none is, of those
        # that fit every copy first (a line it does not fit takes the most
        # common one).
        common = max(patterns, key=lambda q: (patterns[q], len(q)))
        choices = [common]
        if any(too_long(line, common) for line in group):
            shorter = [q for q in patterns if cut_words(q) > cut_words(common)
                       and not any(too_long(line, q) for line in group)]
            if shorter:
                # first those that fit every copy (also by the timing)
                choices.insert(0, max(shorter, key=lambda q: (
                    all(fits(line, cuts_by(line, q)) for line in group), patterns[q], len(q))))
        # after how many words the lines of each pattern were cut for the length
        length_words: dict[tuple[int, ...], set[int]] = {}
        for line in group:
            ends = word_ends(*line)
            length_words.setdefault(pattern(line), set()).update(
                ends.index(k) + 1 for k in length_cuts[line])
        for line in group:
            for choice in choices:
                if pattern(line) == choice:
                    break
                cuts = cuts_by(line, choice)
                if fits(line, cuts):
                    # cuts for the length: where the lines of the pattern were
                    # cut for it, and those beyond the common pattern (not
                    # where this line was split at a pause itself)
                    own_pauses = set(inner[line]) - length_cuts[line]
                    for_length = length_words.get(choice, set()) | (cut_words(choice) - cut_words(common))
                    length_cuts[line] = {k for k, words in zip(cuts, itertools.accumulate(choice[:-1]))
                                         if words in for_length} - own_pauses
                    inner[line] = cuts
                    break

    for line, cuts in inner.items():
        breaks.update(cuts)
        if length_breaks is not None:
            length_breaks.update(length_cuts[line])


def _merge_short_lines(
    midi_segments: list[MidiSegment],
    breaks: set[int],
    break_time,
    min_shown_s: float = _MIN_LINE_SHOWN_S,
    max_words: int = _SHORT_LINE_WORDS,
    max_chars: int = _MAX_LINE_CHARS,
    split_breaks: set[int] | None = None,
    kept_breaks: set[int] | None = None,
) -> None:
    """Join lines that would flash by to a neighbouring line.

    Modifies ``breaks`` in place. ``break_time(i)`` is the time in seconds of
    a line break after note ``i``: a line is on screen from the break before
    it to its own. A line of at most ``max_words`` words that is on screen
    for less than ``min_shown_s`` joins the neighbour it is sung closer to
    (the other one when that would make a line longer than ``max_chars``
    visible characters); a line that fits neither stays, and so do the first
    and the last line. Professional charts have short lines too (about one
    in twenty is on screen for less than a second), but rarely a word or
    two for a moment. A piece of a line that ``_split_lines_at_pauses``
    split (a line with a break of ``split_breaks`` at either end) only joins
    a neighbour across such a break, and a line that was not split does not
    join such a piece: the first words of a line of the lyrics never join
    the line before it, nor its last words the line after it. A break of
    ``kept_breaks`` (a pause the line was split at) is never taken out. A
    line of notes without lyrics (``MidiSegment.no_lyrics``) neither joins a
    neighbour nor takes one in.
    """
    n = len(midi_segments)

    def text(a: int, b: int) -> str:
        return "".join(midi_segments[k].word for k in range(a, b + 1)).strip()

    def without_lyrics(a: int, b: int) -> bool:
        # a line of notes without lyrics: it stays a line of its own, so it
        # never holds a word of a line next to it on
        return all(midi_segments[k].no_lyrics for k in range(a, b + 1))

    changed = True
    while changed:
        changed = False
        bounds = sorted(breaks)
        lines = list(zip([0] + [i + 1 for i in bounds], bounds + [n - 1]))
        for k, (a, b) in enumerate(lines):
            if len(text(a, b).replace("~", " ").split()) > max_words or without_lyrics(a, b):
                continue
            if a == 0 or b == n - 1 or break_time(b) - break_time(a - 1) >= min_shown_s:
                continue
            options = []
            if k > 0 and not without_lyrics(*lines[k - 1]):
                pa, _ = lines[k - 1]
                options.append((midi_segments[a].start - midi_segments[a - 1].end, a - 1, pa, b))
            if k + 1 < len(lines) and not without_lyrics(*lines[k + 1]):
                _, nb = lines[k + 1]
                options.append((midi_segments[b + 1].start - midi_segments[b].end, b, a, nb))
            if split_breaks and (a - 1 in split_breaks or b in split_breaks):
                options = [option for option in options if option[1] in split_breaks]
            elif split_breaks:
                # a whole line does not take in a piece of a split one
                options = [option for option in options
                           if not (option[1] == a - 1 and option[2] - 1 in split_breaks)
                           and not (option[1] == b and option[3] in split_breaks)]
            if kept_breaks:
                options = [option for option in options if option[1] not in kept_breaks]
            for _, break_index, first, last in sorted(options):
                if len(text(first, last)) <= max_chars:
                    breaks.discard(break_index)
                    changed = True
                    break
            if changed:
                break


def _enforce_max_line_length(
    midi_segments: list[MidiSegment],
    breaks: set[int],
    max_chars: int = _MAX_LINE_CHARS,
    preferred=None,
) -> None:
    """Split lines longer than ``max_chars`` at the best word boundary.

    Modifies ``breaks`` in place. The split point must end a word (its
    text carries the trailing space that marks word boundaries, and the
    next note does not hold the word on with a ``~``) and
    leave at least ``_MIN_SPLIT_CHARS`` visible characters on each side.
    Among the eligible positions, the one with the longest pause to the
    next note wins (that is where a screen change feels natural); when
    no pause stands out, the split closest to the middle wins. With
    ``preferred(a, k, b)`` (the line of notes ``a`` to ``b`` split after
    ``k``), only the positions it accepts count, when there are any, and
    of those the ones that leave no piece too long, when there are any.
    """
    n = len(midi_segments)
    if n == 0:
        return

    def visible_chars(a: int, b: int) -> int:
        # The rendered line is the raw concatenation of the note texts:
        # word notes carry their own trailing space, syllable/continuation
        # notes attach directly without one - so measure exactly that.
        text = "".join(midi_segments[k].word for k in range(a, b + 1))
        return len(text.rstrip())

    def gap_after(k: int) -> float:
        if k >= n - 1:
            return 0.0
        return max(0.0, midi_segments[k + 1].start - midi_segments[k].end)

    # Build the current lines and process them with a worklist; each split
    # re-queues both halves so nested overlength lines are handled too.
    pending: list[tuple[int, int]] = []
    start = 0
    for i in sorted(breaks):
        pending.append((start, i))
        start = i + 1
    pending.append((start, n - 1))

    while pending:
        a, b = pending.pop()
        if a >= b or visible_chars(a, b) <= max_chars:
            continue

        candidates = []
        left_chars = 0
        for k in range(a, b):
            left_chars += len(midi_segments[k].word)
            if not midi_segments[k].word.endswith(" "):
                continue
            if midi_segments[k + 1].word.startswith("~"):
                continue  # the word is held on: not its end
            right_chars = visible_chars(k + 1, b)
            if left_chars - 1 < _MIN_SPLIT_CHARS or right_chars < _MIN_SPLIT_CHARS:
                continue
            candidates.append((k, left_chars - 1))
        if not candidates:
            continue
        if preferred is not None:
            # the places that make pieces ``preferred(a, k, b)`` accepts, when
            # there are any; of those, the ones that leave no piece too long
            accepted = [(k, c) for k, c in candidates if preferred(a, k, b)]
            candidates = ([(k, c) for k, c in accepted
                           if c <= max_chars and visible_chars(k + 1, b) <= max_chars]
                          or accepted or candidates)

        max_gap = max(gap_after(k) for k, _ in candidates)
        mid = visible_chars(a, b) / 2
        if max_gap > 0.0:
            # Prefer long pauses; among near-equal pauses (within 10 %)
            # take the one closest to the middle of the line.
            eligible = [(k, c) for k, c in candidates
                        if gap_after(k) >= 0.9 * max_gap]
        else:
            eligible = candidates
        best, _ = min(eligible, key=lambda kc: abs(kc[1] - mid))

        breaks.add(best)
        pending.append((a, best))
        pending.append((best + 1, b))


def silence_threshold(
    silence_parts: list[float], percentile: float = 85
) -> float | None:
    """Calculate the silence duration threshold for linebreaks.

    Uses a percentile-based approach: only silences above the given
    percentile of all inter-note gaps trigger a linebreak.  This is
    more robust than a mean-based approach, which either creates too
    many linebreaks (when pauses are evenly distributed) or too few
    (when a single long pause skews the average).

    Args:
        silence_parts: List of silence durations in seconds between
            consecutive notes.
        percentile: The percentile of silence durations to use as the
            threshold (default 85 — only the longest 15 % of gaps
            become linebreaks).  A higher percentile produces fewer
            linebreaks; 85 was chosen empirically to match the density
            of manually-authored UltraStar files.

    Returns:
        The silence duration threshold in seconds, or ``None`` when
        there are fewer than 5 gaps (too few to compute a meaningful
        threshold).  Callers must check for ``None`` before comparing.
    """
    if len(silence_parts) < 5:
        return None

    return float(np.percentile(silence_parts, percentile))


def calculate_silent_beat_length(
    midi_segments: list[MidiSegment], percentile: float = 85
) -> float | None:
    """Extract inter-note silence durations and compute a threshold.

    This is a convenience wrapper around :func:`silence_threshold`
    that collects the gaps between consecutive MIDI segments.

    Args:
        midi_segments: List of MIDI segments with start/end times.
        percentile: Passed to :func:`silence_threshold`.

    Returns:
        The silence duration threshold (see :func:`silence_threshold`).
    """
    print(f"{ULTRASINGER_HEAD} Calculating silence parts for linebreaks.")

    silent_parts = []
    for i, data in enumerate(midi_segments):
        if i < len(midi_segments) - 1:
            silence = max(0, midi_segments[i + 1].start - data.end)
            silent_parts.append(silence)

    return silence_threshold(silent_parts, percentile)


def create_repitched_txt_from_ultrastar_data(
        input_file: str, note_numbers: list[int], output_repitched_ultrastar: str,
        cover: str | None = None, cover_url: str | None = None, title: str | None = None,
) -> None:
    """Creates a repitched ultrastar txt file from the original one.

    ``note_numbers`` holds a pitch for every note line of the original, in
    order. Normal and golden notes get it; freestyle and rap notes, whose pitch
    the games do not score, keep theirs. The file is written in UTF-8, and a
    #RELATIVE:YES chart with absolute beats (the beats the parser reads), so
    that every reader of the new file, like the game score, places the notes
    right.

    ``cover``, the cover in the new song folder (one found online when the
    original's was missing), replaces the original's #COVER or is added at the
    end of the header; ``cover_url`` replaces the original's #COVERURL, and
    ``title`` (the title with a title note) the original's #TITLE.
    """
    print(f"{ULTRASINGER_HEAD} Creating repitched ultrastar txt -> {output_repitched_ultrastar}")

    txt = read_chart_lines(input_file)
    add_cover = cover is not None and UltrastarTxtTag.COVER.value not in map(header_tag, txt)
    cover_at = 0
    if add_cover:
        # Right after the last header tag before the song body, so a blank line
        # inside the header does not put it in the middle of the header
        body = next((k for k, line in enumerate(txt) if _is_body_line(line)), len(txt))
        cover_at = 1 + max((k for k in range(body) if txt[k].startswith("#")), default=-1)

    i = 0
    relative = False
    line_start_beat = 0.0  # #RELATIVE:YES: the beat the current line's beats count from
    with open(output_repitched_ultrastar, "w", encoding=FILE_ENCODING) as file:
        for k, line in enumerate(txt):
            if add_cover and k == cover_at:
                file.write(f"#{UltrastarTxtTag.COVER.value}:{cover}\n")
                add_cover = False
            tag = header_tag(line)
            if is_note_line(line):
                parts = re.findall(r"\S+|\s+", line)
                # between are whitespaces
                # [0] : * F R G
                # [2] start beat
                # [4] duration
                # [6] pitch
                # [8] word
                if relative:
                    parts[2] = _beat_text(float(parts[2]) + line_start_beat)
                if parts[0] in (UltrastarTxtNoteTypeTag.NORMAL.value, UltrastarTxtNoteTypeTag.GOLDEN.value):
                    parts[6] = str(note_numbers[i])
                line = "".join(parts)
                # one pitch per note line, whatever its type
                i += 1
            elif is_relative_tag(line):
                relative = True
                continue  # the beats are written absolute
            elif relative and line.startswith(UltrastarTxtTag.LINEBREAK.value):
                numbers = relative_line_break(line)
                if numbers:
                    line = f"{UltrastarTxtTag.LINEBREAK.value} {_beat_text(line_start_beat + numbers[0])}\n"
                    line_start_beat += numbers[1]
            elif tag == UltrastarTxtTag.ENCODING.value:
                line = f"#{UltrastarTxtTag.ENCODING.value}:UTF8\n"
            elif tag == UltrastarTxtTag.COVER.value and cover is not None:
                line = f"#{UltrastarTxtTag.COVER.value}:{cover}\n"
            elif tag == UltrastarTxtTag.COVERURL.value and cover_url is not None:
                line = f"#{UltrastarTxtTag.COVERURL.value}:{cover_url}\n"
            elif tag == UltrastarTxtTag.TITLE.value and title is not None:
                line = f"#{UltrastarTxtTag.TITLE.value}:{title}\n"
            file.write(line)
        if add_cover:  # a chart of header lines only
            if txt and not txt[-1].endswith("\n"):
                file.write("\n")
            file.write(f"#{UltrastarTxtTag.COVER.value}:{cover}\n")


def _is_body_line(line: str) -> bool:
    """A line of the song body: a note, a line break ("-"), a duet player ("P") or the end ("E")."""
    return is_note_line(line) or line.startswith(("E", "-", "P"))


def _beat_text(beat: float) -> str:
    """A beat as written in a chart: a whole number without a decimal point."""
    return str(int(beat)) if float(beat).is_integer() else str(beat)


def _append_creator_header_suffix(ultrastar_file_output: str, suffix: str) -> None:
    """Appends ``suffix`` to the #CREATOR header line of the ultrastar txt.

    If no #CREATOR tag exists yet, inserts one right before the first note
    line instead.
    """
    with open(ultrastar_file_output, "r", encoding=FILE_ENCODING) as file:
        text = file.read()
    text = text.split("\n")

    for i, line in enumerate(text):
        if line.startswith(f"#{UltrastarTxtTag.CREATOR.value}:"):
            text[i] = f"{line}{suffix}"
            break

        if is_note_line(line):
            text.insert(
                i,
                f"#{UltrastarTxtTag.CREATOR.value}:UltraSinger [GitHub]{suffix}",
            )
            break

    text = "\n".join(text)

    with open(ultrastar_file_output, "w", encoding=FILE_ENCODING) as file:
        file.write(text)


def add_score_to_ultrastar_txt(ultrastar_file_output: str, score: Score) -> None:
    """Adds the internal (fallback) score estimate to the ultrastar txt file"""
    score_suffix = f" | Score: total: {score.score}, notes: {score.notes} line: {score.line_bonus}, golden: {score.golden}"
    _append_creator_header_suffix(ultrastar_file_output, score_suffix)


def add_game_score_to_ultrastar_txt(ultrastar_file_output: str, medium_pct: float) -> None:
    """Adds the real game (ptAKF) score at Medium difficulty to the ultrastar txt file.

    This is the score computed by ``modules.uscore_report`` against the
    actual vocal audio with the same detector the games use, as opposed to
    the internal fallback estimate written by ``add_score_to_ultrastar_txt``.
    """
    score_suffix = f" | Game score (Medium): {medium_pct:.1f}%"
    _append_creator_header_suffix(ultrastar_file_output, score_suffix)


class UltraStarWriter:
    """Docstring"""


def format_separated_string(data: str) -> str:
    temp = re.sub(r'[;/]', ',', data)
    words = temp.split(',')
    words = [s for s in words if s.strip()]

    for i, word in enumerate(words):
        if "-" not in word:
            words[i] = word.strip().capitalize() + ', '
        else:
            dash_words = word.split('-')
            capitalized_dash_words = [dash_word.strip().capitalize() for dash_word in dash_words]
            formatted_dash_word = '-'.join(capitalized_dash_words) + ', '
            words[i] = formatted_dash_word

    formatted_string = ''.join(words)

    if formatted_string.endswith(', '):
        formatted_string = formatted_string[:-2]

    return formatted_string
