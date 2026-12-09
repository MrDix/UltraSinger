"""Place lyrics onto predicted notes.

The existing word segments (lyrics source + forced alignment) provide the
text and its timing. Words are split into syllables, then a monotonic dynamic
programme gives every note either a new syllable or a "~" continuation of the
previous one. Syllables without a matching note are merged, in order, into the
note before or after them, never across the start of a line. Lines that the
model has no note for, such as those after the last note, are left out.

The hyphenation that splits the words knows where a word is broken in print,
and leaves many words whole that are sung on two notes ("only", "baby",
"never"). So a syllable that got several notes and is spoken with more than
one syllable (see ``spoken_syllables``) is spread over its notes afterwards:
"on" "ly" instead of "only" "~". The syllables that are placed stay those of
the hyphenation, so the words are placed as before (but for the few words
named at ``_word_tokens``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from itertools import combinations

import librosa
import numpy as np

from modules.Midi.MidiSegment import MidiSegment
from modules.Segmentation.decode import PredictedNote
from modules.Speech_Recognition.spoken_syllables import spoken_syllables, split_word

DROP_COST_MS = 600.0      # cost of a syllable that gets no note of its own
CONTINUE_COST_MS = 150.0  # base cost of a "~" continuation note
MAX_START_COST_MS = 2500.0
MAX_SKIP = 3              # syllables that may be merged in one step
BAND_MS = 8000.0          # only syllables this close to a note are candidates
MIN_FREESTYLE_WORD_S = 0.1  # shortest part of a freestyle note that is cut at its words
# Notes without lyrics (see align_syllables): a run of them costs NO_LYRICS_RUN_MS once and
# NO_LYRICS_NOTE_MS per note, and a note may be one only in a gap of the lyrics, at least
# NO_LYRICS_AFTER_MS after the aligned end of the word before it and NO_LYRICS_BEFORE_MS before the
# aligned start of the next syllable
NO_LYRICS_RUN_MS = 1200.0
NO_LYRICS_NOTE_MS = 50.0
NO_LYRICS_AFTER_MS = 300.0
NO_LYRICS_BEFORE_MS = 500.0
# The first syllable of a line on a note that starts more than LINE_FIRST_EARLY_MS
# before the syllable's aligned start (mostly the note that holds the last word
# of the line before) costs LINE_FIRST_EARLY_COST_MS more (None: no extra cost)
LINE_FIRST_EARLY_MS: float | None = None
LINE_FIRST_EARLY_COST_MS = 1000.0
# Kinds of notes in the path of align_syllables
HOLDS, STARTS, NO_LYRICS = 0, 1, 2
# Languages in which a vowel group is cut where the word is spoken with more vowel sounds than it
# has vowel groups ("ra-di-o"). Not where eSpeak NG counts the vowels of a group one by one that
# are sung as one syllable (Italian "mio", "cuore"); measured for these languages only.
INNER_CUT_LANGUAGES = frozenset(("en", "de", "es"))
# Ways to spread the parts of a syllable over its notes that are all compared (with more of them,
# each part takes the nearest note that is left, one part after the other)
MAX_SPREADS = 5000

_WORD_RE = re.compile(r"[\w'’-]+", re.UNICODE)
_EDGES_RE = re.compile(r"(\W*)(.*?)(\W*)", re.DOTALL)  # punctuation before, word, punctuation after


@dataclass
class Syllable:
    text: str        # with a trailing space when it ends a word
    start_ms: float
    end_ms: float
    line_start: bool = False
    # The text in the syllables it is spoken with, when those are more than one ("on", "ly ")
    parts: tuple[str, ...] = ()


def _hyphenator(language: str | None):
    try:
        from hyphen import Hyphenator
        from modules.Speech_Recognition.hyphenation import language_check

        region = language_check((language or "en").lower()[:2])
        return Hyphenator(region) if region else None
    except Exception:  # noqa: BLE001 - hyphenation is optional
        return None


def _hyphen_chain(core: str) -> list[str]:
    """Pieces of a hyphen chain, sung one after another: "ooh-ooh-oh," -> ["ooh-", "ooh-", "oh,"].

    The hyphen stays with the piece before it; a piece without letters (a lone
    or doubled hyphen) joins its neighbour, so it never becomes a syllable.
    """
    pieces: list[str] = []
    for piece in re.split(r"(?<=-)", core):
        if not piece:
            continue
        if pieces and (not re.search(r"\w", piece) or not re.search(r"\w", pieces[-1])):
            pieces[-1] += piece
        else:
            pieces.append(piece)
    return pieces


def _syllable_parts(core: str, hyph) -> list[str]:
    """Syllables of a word: hyphen chains split at their hyphens, then each piece hyphenated.

    Punctuation around a piece ("dancing," or "(oh") and its hyphen stay with
    its first and last syllable.
    """
    parts: list[str] = []
    for piece in _hyphen_chain(core):
        lead, word, trail = _EDGES_RE.fullmatch(piece).groups()
        sub = None
        if hyph and len(word) > 3 and "-" not in word and _WORD_RE.fullmatch(word):
            try:
                sub = hyph.syllables(word)
            except Exception:  # noqa: BLE001
                sub = None
        if sub and len(sub) >= 2 and "".join(sub) == word:
            parts.extend([lead + sub[0]] + sub[1:-1] + [sub[-1] + trail])
        else:
            parts.append(piece)
    return parts


def _chain_words(core: str) -> list[str]:
    """The words of a hyphen chain that may be cut into syllables (see ``_syllable_parts``)."""
    words = (_EDGES_RE.fullmatch(piece).group(2) for piece in _hyphen_chain(core))
    return [word for word in words if "-" not in word and _WORD_RE.fullmatch(word)]


def _refined(own: list[str], new: list[str]) -> list[list[str]] | None:
    """The parts of ``new`` that each part of ``own`` is made of, None when a
    part of ``own`` ends inside a part of ``new`` (``new`` cuts the word at
    other places)."""
    ends, total = set(), 0
    for part in new:
        total += len(part)
        ends.add(total)
    total, finer, start = 0, [], 0
    for part in own:
        total += len(part)
        if total not in ends:
            return None
        pieces, length = [], 0
        while start < len(new) and length < len(part):
            pieces.append(new[start])
            length += len(new[start])
            start += 1
        finer.append(pieces)
    return finer


def _spoken_split(word: str, own: list[str], spoken, inner: bool) -> list[str]:
    """The word in the syllables it is spoken with (see ``split_word``), ``own`` when that fails."""
    try:
        new = split_word(word, spoken.count(word), own if len(own) > 1 else None, spoken.count, inner,
                         spoken.tail(word), spoken.ng(word))
    except Exception:  # noqa: BLE001 - the hyphenation alone then
        return own
    return new if "".join(new) == word else own


def _word_tokens(core: str, hyph, spoken, inner: bool) -> list[tuple[str, tuple[str, ...]]]:
    """The syllables of a word for the placement, each with the syllables it is
    spoken with when those are more than one: (text, parts).

    They are the syllables of the hyphenation (``_syllable_parts``), as
    before, so the words are placed as before. Where the word is spoken with
    more syllables than the hyphenation gives it, those syllables are cut
    further (``split_word``). Two kinds of words are placed as one syllable
    instead of the syllables of the hyphenation: a word whose spoken syllables
    cut it at other places than the hyphenation, and a word that the
    hyphenation cuts at an apostrophe and that is spoken with fewer syllables
    ("you-'re").
    """
    base = _syllable_parts(core, hyph)
    if spoken is None:
        return [(part, ()) for part in base]
    tokens: list[tuple[str, tuple[str, ...]]] = []
    for piece in _hyphen_chain(core):
        lead, word, trail = _EDGES_RE.fullmatch(piece).groups()
        mine = _syllable_parts(piece, hyph)
        if "-" in word or not _WORD_RE.fullmatch(word):
            tokens.extend((part, ()) for part in mine)
            continue
        own = [part[len(lead) if k == 0 else 0:len(part) - (len(trail) if k == len(mine) - 1 else 0)]
               for k, part in enumerate(mine)]
        new = _spoken_split(word, own, spoken, inner)
        if new == own:
            tokens.extend((part, ()) for part in mine)
            continue
        # The new syllables of each syllable of the hyphenation, when every one of those ends
        # where a new one ends; else (and for fewer new ones: "you-'re") the word is one syllable
        finer = _refined(own, new)
        if finer is None or len(new) < len(own):
            parts = [lead + new[0]] + new[1:-1] + [new[-1] + trail] if len(new) > 1 else []
            tokens.append((piece, tuple(parts)))
            continue
        for k, (part, pieces) in enumerate(zip(mine, finer)):
            if len(pieces) < 2:
                tokens.append((part, ()))
                continue
            pieces = list(pieces)
            if k == 0:
                pieces[0] = lead + pieces[0]
            if k == len(mine) - 1:
                pieces[-1] += trail
            tokens.append((part, tuple(pieces)))
    return tokens if "".join(text for text, _ in tokens) == core else [(part, ()) for part in base]


def _piece_parts(texts: list[str], spoken, inner: bool) -> list[tuple[str, ...]]:
    """For a word that comes in pieces (the syllables an earlier hyphenation
    cut it into: "na", "tion "), the spoken syllables of each piece, () for a
    piece that is one.

    The word is counted as a whole: a piece is no word ("tion" alone would
    be read as two syllables). Nothing where its spoken syllables cut it at
    other places than its pieces, or where they are no more than its pieces.
    """
    none: list[tuple[str, ...]] = [()] * len(texts)
    if spoken is None:
        return none
    cores = [text.strip() for text in texts]
    lead, word, trail = _EDGES_RE.fullmatch("".join(cores)).groups()
    if not word or "-" in word or not _WORD_RE.fullmatch(word):
        return none
    own = list(cores)
    own[0] = own[0][len(lead):]
    own[-1] = own[-1][:len(own[-1]) - len(trail)]
    if not all(own) or "".join(own) != word:
        return none
    new = _spoken_split(word, own, spoken, inner)
    finer = _refined(own, new)
    if finer is None or len(new) <= len(own):
        return none
    parts: list[tuple[str, ...]] = []
    for k, (text, pieces) in enumerate(zip(texts, finer)):
        if len(pieces) > 1:
            before = text[:len(text) - len(text.lstrip())] + (lead if k == 0 else "")
            after = (trail if k == len(texts) - 1 else "") + text[len(text.rstrip()):]
            pieces = [before + pieces[0]] + pieces[1:-1] + [pieces[-1] + after]
        parts.append(tuple(pieces) if len(pieces) > 1 and "".join(pieces) == text else ())
    return parts


def syllables_from_segments(segments: list[MidiSegment], language: str | None,
                            split_words: bool = True) -> list[Syllable]:
    """Word/syllable tokens with times from word segments, hyphenated further.

    A syllable that is spoken with more syllables than the hyphenation gives
    it carries them in ``parts`` (see ``_word_tokens``; for a word that comes
    in several segments, see ``_piece_parts``). Without ``split_words`` every
    word stays whole.
    """
    tokens: list[list] = []  # [text, start_ms, end_ms, line_start]
    line_start = True
    for seg in segments:
        raw = seg.word or ""
        core = raw.strip()
        if (core == "" or core.startswith("~")) and tokens:
            tokens[-1][2] = seg.end * 1000
            if raw.endswith(" ") and not tokens[-1][0].endswith(" "):
                tokens[-1][0] += " "
        elif core:
            tokens.append([raw.lstrip("~"), seg.start * 1000, seg.end * 1000, line_start])
            line_start = False
        if getattr(seg, "line_break_after", False):
            line_start = True

    if not split_words:
        return [Syllable(text, a, b, ls) for text, a, b, ls in tokens]
    hyph = _hyphenator(language)
    code = (language or "en").lower()[:2]
    inner = code in INNER_CUT_LANGUAGES
    # The tokens of each word: a token without a space at its end goes on in the next one (the
    # words of a transcription come in the syllables of its hyphenation), but not into a new line
    words: list[list[int]] = []
    for k, (text, _, _, ls) in enumerate(tokens):
        if words and not ls and not tokens[k - 1][0][-1:].isspace():
            words[-1].append(k)
        else:
            words.append([k])
    spoken = spoken_syllables(code)
    if spoken is not None:
        try:  # (all words in one go: asking for them one by one takes much longer)
            spoken.count_many(word for group in words
                              for text in {"".join(tokens[k][0].strip() for k in group)}
                              | {tokens[k][0].strip() for k in group}
                              for word in _chain_words(text))
        except Exception:  # noqa: BLE001 - the hyphenation alone then
            spoken = None
    pieces: dict[int, tuple[str, ...]] = {}  # token of a word in several tokens -> its spoken syllables
    for group in words:
        if len(group) > 1:
            pieces.update(zip(group, _piece_parts([tokens[k][0] for k in group], spoken, inner)))
    out: list[Syllable] = []
    for k, (text, a, b, ls) in enumerate(tokens):
        core = text.strip()
        # (a piece of a word is no word: it has the syllables of the hyphenation, as before)
        word_tokens = _word_tokens(core, hyph, None if k in pieces else spoken, inner)
        if k in pieces and len(word_tokens) == 1 and word_tokens[0][0] == core:
            out.append(Syllable(text, a, b, ls, pieces[k]))
            continue
        lead = text[: len(text) - len(text.lstrip())]
        trail = " " if text.endswith(" ") else ""
        if len(word_tokens) < 2 or "".join(part for part, _ in word_tokens) != core:
            finer = word_tokens[0][1] if len(word_tokens) == 1 and word_tokens[0][0] == core else ()
            # (the text is kept as it is, also with more than one space at its end: so are its parts)
            out.append(Syllable(text, a, b, ls, _with_edges(finer, lead, text[len(text.rstrip()):])))
            continue
        total = sum(len(part) for part, _ in word_tokens)
        t0, done = a, 0
        for k, (part, finer) in enumerate(word_tokens):
            done += len(part)
            t1 = a + (b - a) * done / total
            first, last = k == 0, k == len(word_tokens) - 1
            out.append(Syllable((lead if first else "") + part + (trail if last else ""), t0, t1, ls and first,
                                _with_edges(finer, lead if first else "", trail if last else "")))
            t0 = t1
    return out


def _with_edges(parts: tuple[str, ...], lead: str, trail: str) -> tuple[str, ...]:
    """The parts of a syllable with the spaces of its text around them."""
    if len(parts) < 2:
        return ()
    return (lead + parts[0],) + tuple(parts[1:-1]) + (parts[-1] + trail,)


def spread_parts(parts: tuple[str, ...], starts_ms: list[float], end_ms: float) -> list[str]:
    """The texts of the notes of a syllable that is spoken with the syllables ``parts``.

    The first note keeps the first part. Each further part is expected where
    its share of the letters begins in the time of the notes (the spaces
    around the text are no letters); as many parts as there are notes for
    get a note of their own, those nearest to where they are expected. A part
    without a note joins the part before it, a note without a part stays "~".
    """
    notes, count = len(starts_ms), len(parts)
    if notes < 2 or count < 2:
        return ["".join(parts)] + ["~"] * (notes - 1)
    letters = [len(part.strip()) for part in parts]
    total = sum(letters) or 1
    span = end_ms - starts_ms[0]
    expected = [starts_ms[0] + span * sum(letters[:k]) / total for k in range(count)]
    pairs = min(notes, count) - 1
    if notes >= count and math.comb(notes - 1, pairs) > MAX_SPREADS:
        chosen, low = [], 1  # (note, part)
        for k in range(1, count):
            # (the parts after this one still need a note each)
            note = min(range(low, notes - (count - 1 - k)), key=lambda i: abs(starts_ms[i] - expected[k]))
            chosen.append((note, k))
            low = note + 1
    elif notes >= count:
        best = min(combinations(range(1, notes), pairs),
                   key=lambda picked: sum(abs(starts_ms[i] - expected[k + 1]) for k, i in enumerate(picked)))
        chosen = [(i, k + 1) for k, i in enumerate(best)]
    elif math.comb(count - 1, pairs) > MAX_SPREADS:
        chosen = [(k, k) for k in range(1, notes)]  # one part after the other, the rest on the last note
    else:
        best = min(combinations(range(1, count), pairs),
                   key=lambda picked: sum(abs(starts_ms[i + 1] - expected[k]) for i, k in enumerate(picked)))
        chosen = [(i + 1, k) for i, k in enumerate(best)]
    texts = ["~"] * notes
    edges = [0] + [k for _, k in chosen] + [count]
    for (note, _), a, b in zip([(0, 0)] + chosen, edges, edges[1:]):
        texts[note] = "".join(parts[a:b])
    return texts


def split_freestyle_at_words(notes: list[PredictedNote], syllables: list[Syllable]) -> list[PredictedNote]:
    """Cut the freestyle notes at the starts of the words inside them.

    The model hears a spoken, shouted or screamed passage as one freestyle
    region and makes one note of it, however many words it has: a whole line
    then shows as one long bar with all its words. Each word gets the part of
    the note from its start (by the alignment of the lyrics) to the start of
    the next word; a part shorter than ``MIN_FREESTYLE_WORD_S`` stays with the
    word before it. Pitched notes are not changed: those the model splits
    itself, where a note begins.

    A note often starts before its first word does (the passage begins
    before the alignment says so). That first stretch belongs to the first
    word: as a part of its own it would have no word and would hold the last
    word of the line before. It stays a part of its own only for a word that
    starts before the note and after the note before it, which no other note
    is there for.
    """
    word_starts = np.array(sorted(
        syllable.start_ms / 1000.0 for index, syllable in enumerate(syllables)
        if index == 0 or syllable.line_start or syllables[index - 1].text.endswith(" ")))
    result: list[PredictedNote] = []
    for note in notes:
        edges = [note.start]
        if note.freestyle:
            first = np.searchsorted(word_starts, note.start + MIN_FREESTYLE_WORD_S, side="left")
            last = np.searchsorted(word_starts, note.end - MIN_FREESTYLE_WORD_S, side="right")
            for start in word_starts[first:last]:
                if start - edges[-1] >= MIN_FREESTYLE_WORD_S:
                    edges.append(float(start))
            before = result[-1].end - MIN_FREESTYLE_WORD_S if result else -np.inf
            # (never past the note's own start, should two notes overlap)
            before = min(max(before, note.start - MAX_START_COST_MS / 1000.0), note.start + MIN_FREESTYLE_WORD_S)
            if len(edges) > 1 and np.searchsorted(word_starts, before, side="left") == first:
                del edges[1]  # no word for the stretch before the first word: it goes to that word
        edges.append(note.end)
        if len(edges) == 2:
            result.append(note)
        else:
            result.extend(replace(note, start=start, end=end) for start, end in zip(edges, edges[1:]))
    return result


def align_syllables(note_starts_ms: np.ndarray, syllables: list[Syllable],
                    without_lyrics: bool = False) -> list[tuple[int, int]]:
    """Monotonic DP: for each note (syllable index, kind).

    The kind is ``STARTS`` (the note starts the syllable), ``HOLDS`` (a "~"
    that holds it on) or, only with ``without_lyrics``, ``NO_LYRICS``: the
    note carries no lyrics at all, and the index is that of the syllable
    before it (-1 before the first one). Such a note may only lie in a gap
    of the lyrics (see ``NO_LYRICS_AFTER_MS``) after the end of a word; a run
    of them costs ``NO_LYRICS_RUN_MS`` once and ``NO_LYRICS_NOTE_MS`` per
    note, and the note after a run starts a syllable. Without the choice, a
    run of notes that the lyrics have nothing for (an intro vocalise, a hook
    of the backing vocals left in the vocal stem) pulls the next word seconds
    early onto its first note, held on as "~" over the rest.

    Each row of the DP (a note) only holds the band of syllables it is filled
    for; the syllables outside it are unreachable for that note. So the memory
    grows with the number of notes, not notes x syllables (an hour-long input
    needed gigabytes).
    """
    k_notes, m = len(note_starts_ms), len(syllables)
    if k_notes == 0 or m == 0:
        return []
    inf = np.inf  # must be non-finite: reachability is checked with np.isfinite
    sa = np.array([s.start_ms for s in syllables])
    sb = np.array([s.end_ms for s in syllables])
    # A note without lyrics may follow syllable j (-1: none yet) only after the end of a word
    word_end = np.array([s.text.endswith(" ") or k + 1 == m or syllables[k + 1].line_start
                         for k, s in enumerate(syllables)])
    # Row i: per state (0: the note carries syllable j, 1: no lyrics after syllable j) the costs of
    # the syllables offsets[i] .. offsets[i] + len - 1 (from -1 on) and the step there:
    # (state before, syllable before, kind)
    offsets: list[int] = []
    costs: list[list[np.ndarray]] = []
    backs: list[list[np.ndarray]] = []

    line_start = np.array([s.line_start for s in syllables])

    def start_cost(i: int, j: int) -> float:
        cost = min(abs(note_starts_ms[i] - sa[j]), MAX_START_COST_MS)
        if LINE_FIRST_EARLY_MS is not None and line_start[j] and note_starts_ms[i] < sa[j] - LINE_FIRST_EARLY_MS:
            cost += LINE_FIRST_EARLY_COST_MS
        return cost

    def prev_cost(state: int, j: int) -> float:
        k = j - offsets[-1]
        return costs[-1][state][k] if 0 <= k < len(costs[-1][state]) else inf

    def lyrics_gap(i: int, j: int) -> bool:
        t = note_starts_ms[i]
        return ((j < 0 or (word_end[j] and t >= sb[j] + NO_LYRICS_AFTER_MS))
                and (j + 1 >= m or t <= sa[j + 1] - NO_LYRICS_BEFORE_MS))

    def fill_row(i: int, j_from: int, j_to: int) -> tuple[int, list[np.ndarray], list[np.ndarray]]:
        j_from = max(j_from, -1 if without_lyrics else 0)
        j_to = max(min(j_to, m), j_from)
        row = [np.full(j_to - j_from, inf), np.full(j_to - j_from, inf)]
        row_back = [np.full((j_to - j_from, 3), -1, dtype=np.int64), np.full((j_to - j_from, 3), -1, dtype=np.int64)]
        for j in range(j_from, j_to):
            k = j - j_from
            if j >= 0:
                best = prev_cost(0, j) + CONTINUE_COST_MS + max(0.0, note_starts_ms[i] - sb[j])
                arg = (0, j, HOLDS)
                for skip in range(MAX_SKIP + 1):
                    pj = j - 1 - skip
                    if pj < (-1 if without_lyrics else 0):
                        break
                    for state in (0, 1) if without_lyrics else (0,):
                        c = prev_cost(state, pj) + start_cost(i, j) + skip * DROP_COST_MS
                        if c < best:
                            best, arg = c, (state, pj, STARTS)
                row[0][k] = best
                row_back[0][k] = arg
            if without_lyrics and lyrics_gap(i, j):
                enter, stay = prev_cost(0, j) + NO_LYRICS_RUN_MS, prev_cost(1, j)
                c = min(enter, stay) + NO_LYRICS_NOTE_MS
                if np.isfinite(c):
                    row[1][k] = c
                    row_back[1][k] = (0 if enter <= stay else 1, j, NO_LYRICS)
        return j_from, row, row_back

    # Before the first note: no syllable yet (syllable -1, cost 0); the first
    # note starts one of the first syllables (or, with without_lyrics, has none)
    offsets.append(-1)
    costs.append([np.array([0.0]), np.array([inf])])
    first = fill_row(0, -1, min(m, MAX_SKIP + 1))
    offsets[0], costs[0], backs_first = first
    backs.append(backs_first)
    if not without_lyrics:
        # (the first note has no syllable before it to hold on)
        for k in range(len(costs[0][0])):
            costs[0][0][k] = start_cost(0, k) + k * DROP_COST_MS
            backs[0][0][k] = (0, -1, STARTS)

    for i in range(1, k_notes):
        lo = int(np.searchsorted(sa, note_starts_ms[i] - BAND_MS))
        hi = int(np.searchsorted(sa, note_starts_ms[i] + BAND_MS))
        offset, row, row_back = fill_row(i, lo - MAX_SKIP, hi + 1)
        if not (np.isfinite(row[0]).any() or np.isfinite(row[1]).any()):
            # Note far from every syllable (e.g. a long untexted ad-lib): widen
            # to all syllables reachable from the previous note so the path
            # continues instead of becoming impossible.
            reach = np.flatnonzero(np.isfinite(costs[-1][0]) | np.isfinite(costs[-1][1])) + offsets[-1]
            if len(reach):
                offset, row, row_back = fill_row(i, int(reach[0]), int(reach[-1]) + MAX_SKIP + 2)
        offsets.append(offset)
        costs.append(row)
        backs.append(row_back)
    js = offsets[-1] + np.arange(len(costs[-1][0]))
    final = [costs[-1][state] + (m - 1 - js) * DROP_COST_MS for state in (0, 1)]
    best_state = [float(np.min(f)) if len(f) else inf for f in final]
    state = 0 if best_state[0] <= best_state[1] else 1
    if not np.isfinite(best_state[state]):
        return []  # no valid alignment; caller keeps the word-based notes
    j = int(js[int(np.argmin(final[state]))])
    path: list[tuple[int, int]] = [(0, STARTS)] * k_notes
    for i in range(k_notes - 1, -1, -1):
        ps, pj, kind = backs[i][state][j - offsets[i]]
        path[i] = (j, int(kind))
        state, j = int(ps), int(pj)
    return path


def _gap_split(gap: list[Syllable], prev_end_ms: float | None, next_start_ms: float,
               next_starts_line: bool) -> tuple[int, int]:
    """Of the syllables without a note of their own (in sung order), those that join
    the note before them (gap[:split]) and those that join the note after them
    (gap[resume:]).

    A line start among them, or at the next syllable, fixes the split there, so no
    syllable moves into another line. A whole line between the two notes has no
    note and is left out (gap[split:resume]). Otherwise the split with the least
    distance in time wins.
    """
    starts = [k for k, s in enumerate(gap) if s.line_start]
    if starts:
        split = 0 if prev_end_ms is None else starts[0]
        return split, len(gap) if next_starts_line else starts[-1]
    if prev_end_ms is None:
        return 0, 0
    if next_starts_line:
        return len(gap), len(gap)
    best, best_cost = 0, float("inf")
    for split in range(len(gap) + 1):
        cost = (sum(abs(s.start_ms - prev_end_ms) for s in gap[:split])
                + sum(abs(next_start_ms - s.end_ms) for s in gap[split:]))
        if cost < best_cost:
            best, best_cost = split, cost
    return best, best


def place_lyrics(notes: list[PredictedNote], syllables: list[Syllable],
                 without_lyrics: bool = False) -> list[MidiSegment]:
    """MidiSegments with syllable text, "~" continuations and line breaks.

    With ``without_lyrics``, notes may carry no lyrics (see ``align_syllables``):
    they become freestyle "~" notes in lines of their own, so no word is pulled
    onto them and the game does not score them.
    """
    if not notes:
        return []
    path = align_syllables(np.array([n.start * 1000 for n in notes]), syllables, without_lyrics)
    if not path:
        return []
    texts: list[str | None] = []  # None: a note without lyrics
    line_starts: set[int] = set()
    whole: dict[int, int] = {}  # note that carries a syllable alone -> that syllable
    prev_j = -1
    prev_head = -1        # index of the note that carries syllable prev_j
    prev_end_ms = 0.0     # end of the last note carrying prev_j (incl. continuations)
    for i, (j, kind) in enumerate(path):
        if kind == NO_LYRICS:
            texts.append(None)
            continue
        if kind == STARTS and j != prev_j:
            # Syllables without a note of their own join the note before or after
            # them, keeping their order and their line; a line in between without
            # a note is left out.
            gap = syllables[prev_j + 1:j]
            split, resume = _gap_split(gap, prev_end_ms if prev_head >= 0 else None, notes[i].start * 1000,
                                       syllables[j].line_start)
            for s in gap[:split]:
                texts[prev_head] += s.text
                whole.pop(prev_head, None)
            head = "".join(s.text for s in gap[resume:])
            tail_line = any(s.line_start for s in gap[resume:])
            texts.append(head + syllables[j].text)
            if not head:
                whole[i] = j
            if tail_line or syllables[j].line_start:
                line_starts.add(i)
            prev_j, prev_head = j, i
        else:
            texts.append("~")
        prev_end_ms = notes[i].end * 1000
    texted = [i for i, t in enumerate(texts) if t is not None]
    if not texted:
        return []

    def held_until(i: int) -> int:
        """The last of the "~" notes right after note i (a note without lyrics ends them)."""
        last = i
        while last + 1 < len(texts) and texts[last + 1] == "~":
            last += 1
        return last

    # The rest of the last line joins its last note. The lines after it have no
    # note of the model and are left out instead of being appended to the line
    # before (mostly lyrics that the recording does not sing at all).
    rest = syllables[prev_j + 1:]
    rest = rest[:next((k for k, s in enumerate(rest) if s.line_start), len(rest))]
    if rest:
        tail = "".join(s.text for s in rest)
        last = max((i for i in texted if texts[i] != "~"), default=texted[-1])
        texts[last] = (texts[last].rstrip() + " " + tail.lstrip()) if texts[last] != "~" else tail
        whole.pop(last, None)
    # A syllable on several notes that is spoken with several syllables: these on its notes
    for i, j in whole.items():
        last = held_until(i)
        if last > i and len(syllables[j].parts) > 1 and "".join(syllables[j].parts) == texts[i]:
            texts[i:last + 1] = spread_parts(syllables[j].parts, [n.start * 1000 for n in notes[i:last + 1]],
                                             notes[last].end * 1000)
    # The trailing space marks a word boundary and belongs to the LAST note of
    # the syllable group: "mind" "~" "~ " rather than "mind " "~" "~".
    for i, text in enumerate(texts):
        if text is None or text == "~" or not text.endswith(" "):
            continue
        last = held_until(i)
        if last != i:
            texts[i] = text.rstrip(" ")
            texts[last] = "~ "
    segments = []
    for n, text in zip(notes, texts):
        if text is None:
            # a line of its own: a line break before and after each run of them
            if segments and texts[len(segments) - 1] is not None:
                segments[-1].line_break_after = True
            segments.append(MidiSegment(librosa.midi_to_note(n.midi), n.start, n.end, "~ ", "F"))
            continue
        if segments and texts[len(segments) - 1] is None:
            segments[-1].line_break_after = True
        segments.append(MidiSegment(librosa.midi_to_note(n.midi), n.start, n.end, text, "F" if n.freestyle else ":"))
    for i in line_starts:
        if i > 0:
            segments[i - 1].line_break_after = True
    return segments


def without_lyrics_count(segments: list[MidiSegment], notes: list[PredictedNote]) -> int:
    """Notes that ``place_lyrics`` left without lyrics: the freestyle "~ " notes of pitched model notes."""
    return sum(1 for s, n in zip(segments, notes) if s.note_type == "F" and not n.freestyle and s.word == "~ ")
