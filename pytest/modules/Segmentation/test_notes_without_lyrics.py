"""Notes without lyrics in the lyrics placement on model notes (lyrics.align_syllables / place_lyrics)."""

from __future__ import annotations

import numpy as np

from modules.Midi.MidiSegment import MidiSegment
from modules.Segmentation import lyrics as seg_lyrics
from modules.Segmentation.decode import PredictedNote
from modules.Segmentation.segmenter import lock_pitches


def _notes(*spans, midi=60):
    return [PredictedNote(a, b, midi) for a, b in spans]


def _intro_and_word():
    """Six notes of an intro vocalise (1-6 s) that the lyrics have no word for, then the first word."""
    notes = _notes(*[(1.0 + k, 1.8 + k) for k in range(6)], (15.7, 15.9), (16.0, 16.3))
    syl = [seg_lyrics.Syllable("This ", 15700, 15880, line_start=True), seg_lyrics.Syllable("heart ", 15980, 16300)]
    return notes, syl


class TestNotesWithoutLyrics:
    def test_without_the_choice_the_first_word_is_pulled_onto_the_intro(self):
        notes, syl = _intro_and_word()
        segs = seg_lyrics.place_lyrics(notes, syl)
        assert segs[0].word.strip() == "This"
        assert segs[0].start == 1.0

    def test_intro_notes_stay_without_lyrics(self):
        notes, syl = _intro_and_word()
        segs = seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)
        assert [s.word for s in segs] == ["~ "] * 6 + ["This ", "heart "]
        assert [s.note_type for s in segs] == ["F"] * 6 + [":", ":"]
        # marked, not given line breaks of their own: the writer makes their lines
        # (the break before "This" is the line start of the lyrics)
        assert [s.no_lyrics for s in segs] == [True] * 6 + [False, False]
        assert [s.line_break_after for s in segs] == [False] * 5 + [True, False, False]

    def test_path_kinds(self):
        notes, syl = _intro_and_word()
        path = seg_lyrics.align_syllables(np.array([n.start * 1000 for n in notes]), syl, True)
        assert [kind for _, kind in path] == [seg_lyrics.NO_LYRICS] * 6 + [seg_lyrics.STARTS] * 2
        assert [j for j, _ in path[:6]] == [-1] * 6

    def test_a_run_between_two_lines_gets_a_line_of_its_own(self):
        notes = _notes((0.0, 0.4), *[(3.0 + k, 3.8 + k) for k in range(5)], (12.0, 12.4))
        syl = [seg_lyrics.Syllable("one ", 0, 400, line_start=True), seg_lyrics.Syllable("two ", 12000, 12400,
                                                                                         line_start=True)]
        segs = seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)
        assert [s.word for s in segs] == ["one "] + ["~ "] * 5 + ["two "]
        assert [s.no_lyrics for s in segs] == [False] + [True] * 5 + [False]
        # the line break of the lyrics (before "two") stays where the lyrics have it
        assert [s.line_break_after for s in segs] == [False] * 5 + [True, False]

    def test_no_note_without_lyrics_inside_a_word(self):
        """Between two syllables of one word there is no gap of the lyrics: the notes hold it on."""
        notes = _notes((0.0, 0.4), *[(3.0 + k, 3.8 + k) for k in range(5)], (12.0, 12.4))
        syl = [seg_lyrics.Syllable("hel", 0, 400, line_start=True), seg_lyrics.Syllable("lo ", 12000, 12400)]
        path = seg_lyrics.align_syllables(np.array([n.start * 1000 for n in notes]), syl, True)
        assert all(kind != seg_lyrics.NO_LYRICS for _, kind in path)

    def test_notes_near_a_word_keep_it(self):
        """Notes within the aligned time of the lyrics are placed as before."""
        syl = [seg_lyrics.Syllable("mind ", 0, 1500), seg_lyrics.Syllable("now ", 2000, 2400)]
        notes = _notes((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (2.0, 2.4))
        assert ([s.word for s in seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)]
                == [s.word for s in seg_lyrics.place_lyrics(notes, syl)] == ["mind", "~", "~ ", "now "])

    def test_the_note_after_a_run_starts_a_syllable(self):
        """A "~" never follows notes without lyrics: it would begin their line."""
        notes, syl = _intro_and_word()
        path = seg_lyrics.align_syllables(np.array([n.start * 1000 for n in notes]), syl, True)
        kinds = [kind for _, kind in path]
        for a, b in zip(kinds, kinds[1:]):
            assert not (a == seg_lyrics.NO_LYRICS and b == seg_lyrics.HOLDS)

    def test_same_path_as_before_without_the_choice(self):
        rng = np.random.default_rng(5)
        for _ in range(30):
            starts = np.sort(rng.uniform(0, 20000, rng.integers(1, 30)))
            syl = [seg_lyrics.Syllable(f"s{k} ", float(t), float(t) + 200)
                   for k, t in enumerate(np.sort(rng.uniform(0, 20000, rng.integers(1, 25))))]
            old = seg_lyrics.align_syllables(starts, syl)
            assert all(kind in (seg_lyrics.HOLDS, seg_lyrics.STARTS) for _, kind in old)
            assert [(j, bool(k)) for j, k in old] == [(j, bool(k)) for j, k in seg_lyrics.align_syllables(starts, syl, False)]

    def test_counted_and_not_locked(self):
        notes, syl = _intro_and_word()
        for n in notes:
            n.voiced, n.check_midi = 1.0, 60
        segs = seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)
        lock_pitches(segs, notes)
        assert seg_lyrics.without_lyrics_count(segs, notes) == 6
        assert not any(s.pitch_locked for s in segs[:6])
        assert all(s.pitch_locked for s in segs[6:])

    def test_a_trailing_run_after_the_last_word(self):
        notes = _notes((0.0, 0.4), *[(4.0 + k, 4.8 + k) for k in range(4)])
        syl = [seg_lyrics.Syllable("end ", 0, 400, line_start=True)]
        segs = seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)
        assert [s.word for s in segs] == ["end "] + ["~ "] * 4
        assert not any(s.line_break_after for s in segs)
        assert isinstance(segs[1], MidiSegment) and segs[1].note_type == "F" and segs[1].no_lyrics

    def test_no_word_is_cut_by_a_run(self):
        """A syllable without a note of its own between the note before a run and the note after
        it goes to the note after it, also when it is nearer the note before in time: else its
        word would be cut in two lines by the run ("one beau" | run | "tiful")."""
        notes = _notes((0.0, 0.4), *[(3.0 + k, 3.8 + k) for k in range(5)], (20.0, 20.3), (20.4, 20.7))
        syl = [seg_lyrics.Syllable("one ", 0, 400, line_start=True), seg_lyrics.Syllable("beau", 8500, 8600),
               seg_lyrics.Syllable("ti", 20000, 20300), seg_lyrics.Syllable("ful ", 20400, 20700)]
        segs = seg_lyrics.place_lyrics(notes, syl, without_lyrics=True)
        assert [s.word for s in segs] == ["one "] + ["~ "] * 5 + ["beauti", "ful "]
        assert all(s.no_lyrics for s in segs[1:6])
        # (without notes without lyrics in between, the nearer note takes it)
        assert seg_lyrics._gap_split([syl[1]], 400.0, 20000.0, False) == (1, 1)
        assert seg_lyrics._gap_split([syl[1]], 400.0, 20000.0, False, True) == (0, 0)

    def test_the_count_comes_from_the_mark(self):
        segs = [MidiSegment("C4", 0, 1, "~ ", "F", no_lyrics=True), MidiSegment("C4", 1, 2, "~ ", "F")]
        assert seg_lyrics.without_lyrics_count(segs, []) == 1
