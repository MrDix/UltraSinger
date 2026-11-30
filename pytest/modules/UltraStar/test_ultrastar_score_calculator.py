"""Tests for the internal (fallback) score of ultrastar_score_calculator.py"""

import os
import tempfile
import unittest
from unittest.mock import patch

import librosa

from modules.Midi.MidiSegment import MidiSegment
from modules.Ultrastar.coverter.ultrastar_converter import ultrastar_note_to_midi_note
from modules.Ultrastar.ultrastar_parser import parse
from modules.Pitcher.pitched_data import PitchedData
from modules.Ultrastar.ultrastar_score_calculator import Points, calculate_score, get_score, voice_in

# 300 #BPM: a beat is 0.05 s, so each 20-beat note lasts 1 s (11 parts of 0.09 s)
CHART = """#TITLE:Title
#ARTIST:Artist
#BPM:300
#GAP:0
: 0 20 5 one
* 20 20 7 gold
F 40 20 0 free
: 60 20 9 two
E
"""


def _chart():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "song.txt")
        with open(path, "w", encoding="utf-8") as file:
            file.write(CHART)
        return parse(path)


def _singing(chart, hit_words):
    """Pitch detection that hears the charted pitch in the notes of ``hit_words`` and a wrong one elsewhere."""

    def note_at(start, end, pitched_data, word):
        for note_line in chart.UltrastarNoteLines:
            if note_line.word == word:
                pitch = note_line.pitch if word in hit_words else note_line.pitch + 1
                return MidiSegment(librosa.midi_to_note(ultrastar_note_to_midi_note(pitch)), start, end, word)
        raise AssertionError(word)

    return patch("modules.Ultrastar.ultrastar_score_calculator.create_midi_note_from_pitched_data",
                 side_effect=note_at)


class TestCalculateScore(unittest.TestCase):
    def test_perfect_singing_gives_the_full_score(self):
        chart = _chart()
        with _singing(chart, {"one", "gold", "two"}):
            simple, accurate = calculate_score(None, chart)
        for score in (simple, accurate):
            self.assertEqual(score.score, 10000)
            self.assertEqual(score.line_bonus, 1000)
            # 11 parts per note, a golden part counts twice: 9000 * 22 / 44 each
            self.assertEqual(score.notes, 4500)
            self.assertEqual(score.golden, 4500)

    def test_points_in_proportion_to_the_weighted_parts(self):
        chart = _chart()
        with _singing(chart, {"one"}):
            simple, _ = calculate_score(None, chart)
        self.assertEqual(simple.notes, 2250)  # 9000 * 11 / 44
        self.assertEqual(simple.golden, 0)
        self.assertEqual(simple.line_bonus, 333)  # one of the three scored notes
        self.assertEqual(simple.score, 2583)


class TestRapNotes(unittest.TestCase):
    """The games score a rap note by rhythm only: any voice at the right time counts."""

    RAP_CHART = """#TITLE:Title
#ARTIST:Artist
#BPM:300
#GAP:0
: 0 20 5 one
R 20 20 7 rap
G 40 20 9 gold
E
"""

    def _chart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "song.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.RAP_CHART)
            return parse(path)

    @staticmethod
    def _track(confidence_from_1s: float):
        """A pitch track of a wrong pitch: confident in the first note, *confidence_from_1s* after it."""
        times = [k * 0.01 for k in range(301)]
        return PitchedData(times, [100.0] * len(times),
                           [0.9 if t < 1.0 else confidence_from_1s for t in times])

    def test_a_voice_at_the_right_time_scores_whatever_its_pitch(self):
        chart = self._chart()
        with _singing(chart, set()):  # every pitch wrong
            simple, accurate = calculate_score(self._track(0.9), chart)
        for score in (simple, accurate):
            # 11 parts per note, the golden rap note counts twice: 9000 * 33 / 44
            self.assertEqual(score.notes, 2250)
            self.assertEqual(score.golden, 4500)
            self.assertEqual(score.line_bonus, 667)  # the two rap notes of three

    def test_rap_notes_of_a_given_chart_are_scored_by_rhythm_without_the_option(self):
        """A chart that has rap notes already (an UltraStar txt as input) is scored by rhythm too,
        with the option off: the internal score scores rap notes as the games do."""
        from modules.Ultrastar.ultrastar_txt import UltrastarTxtNoteTypeTag
        from Settings import Settings
        self.assertFalse(Settings().unpitched_as_rap)
        chart = self._chart()
        self.assertEqual([n.noteType for n in chart.UltrastarNoteLines],
                         [UltrastarTxtNoteTypeTag.NORMAL, UltrastarTxtNoteTypeTag.RAP,
                          UltrastarTxtNoteTypeTag.RAP_GOLDEN])
        with _singing(chart, {"one"}):  # the normal note on its pitch
            simple, accurate = calculate_score(self._track(0.9), chart)
        for score in (simple, accurate):
            self.assertEqual(score.score, 10000)

    def test_no_voice_no_points(self):
        chart = self._chart()
        with _singing(chart, set()):
            simple, _ = calculate_score(self._track(0.1), chart)
        self.assertEqual((simple.notes, simple.golden, simple.line_bonus), (0, 0, 0))

    def test_voice_in(self):
        track = self._track(0.1)
        self.assertTrue(voice_in(0.2, 0.3, track))
        self.assertFalse(voice_in(1.5, 1.6, track))
        self.assertTrue(voice_in(0.5, 0.5, track))  # one frame
        self.assertFalse(voice_in(0.0, 1.0, PitchedData([], [], [])))

    def test_no_voice_outside_the_pitch_track(self):
        """A time the track does not reach tells of no voice, not of its first or last frame."""
        track = PitchedData([0.0, 0.5, 1.0], [100.0] * 3, [0.9] * 3)
        self.assertFalse(voice_in(5.0, 6.0, track))  # after its end
        self.assertFalse(voice_in(-2.0, -1.0, track))  # before its start
        self.assertTrue(voice_in(0.8, 3.0, track))  # partly inside
        self.assertTrue(voice_in(-1.0, 0.2, track))
        self.assertTrue(voice_in(1.0, 1.0, track))  # one frame, at its end

    def test_the_last_frame_counts_when_the_interval_runs_past_it(self):
        """Only the last frame has a voice, and the note runs past the end of the track."""
        track = PitchedData([0.96, 1.0, 1.04], [100.0] * 3, [0.1, 0.1, 0.9])
        self.assertTrue(voice_in(1.0, 1.1, track))
        self.assertFalse(voice_in(0.96, 1.0, track))  # it ends before the last frame

    def test_a_rap_note_after_the_pitch_track_scores_nothing(self):
        chart = self._chart()
        short = PitchedData([k * 0.01 for k in range(91)], [100.0] * 91, [0.9] * 91)  # ends before the rap notes
        with _singing(chart, {"one"}):
            simple, _ = calculate_score(short, chart)
        self.assertEqual((simple.notes, simple.golden), (2250, 0))  # the normal note only


class TestGetScore(unittest.TestCase):
    def _score(self, hits: int, parts: int, line_bonus: float):
        points = Points()
        points.notes, points.parts, points.line_bonus = hits, parts, line_bonus
        return get_score(points)

    def test_scale_does_not_depend_on_the_line_bonus_earned(self):
        # half of the parts hit: without a complete note, and with one complete note of three
        without_line = self._score(3, 6, 0.0)
        with_line = self._score(3, 6, 1000 / 3)
        self.assertEqual(without_line.notes, 4500)
        self.assertEqual(without_line.score, 4500)
        self.assertEqual(with_line.score, 4833)
        self.assertLessEqual(without_line.score, with_line.score)

    def test_no_parts(self):
        self.assertEqual(self._score(0, 0, 0.0).score, 0)


if __name__ == "__main__":
    unittest.main()
