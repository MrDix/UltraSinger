"""Tests for lyrics_alignment (synthetic emissions, no model)."""

from unittest.mock import patch

import numpy as np
import pytest

from modules.Speech_Recognition import lyrics_alignment
from modules.Speech_Recognition.lyrics_alignment import (
    CHECKED_MOVE_S,
    END_COST,
    LANGUAGES_WITHOUT_SPACES,
    OVERLAP_S,
    WORD_S,
    _early_moves,
    _Emission,
    _local,
    _moves,
    _Path,
    _Placement,
    align_lyrics,
    align_path,
    backtrack,
    blank_index,
    checked_line_times,
    emission_in_pieces,
    end_row,
    heard_share,
    line_times_from_words,
    lines_not_heard,
    lyrics_tokens,
    passages_in_stretched_lines,
    passages_without_lyrics,
    share_in_lyrics,
    trellis,
    with_wildcard,
)

LETTERS = "abcdefghijklmnopqrstuvwxyz'"
DICTIONARY = {"<pad>": 0, "|": 1, **{c: i + 2 for i, c in enumerate(LETTERS)}}
VOCAB = len(DICTIONARY)
BLANK = 0
FRAME_S = 0.02
WHOLE = "whole song"
PIECES = "30-s pieces"


def frame(t: float) -> int:
    return round(t / FRAME_S)


def line_words(i: int) -> list[str]:
    """Two words of a letter of their own per line: no line fits another one's spikes."""
    return [LETTERS[i] * 2, LETTERS[i] * 3]


def line_tokens(tokens, i: int) -> np.ndarray:
    return np.flatnonzero(tokens.word_line[tokens.word] == i)


def spike_song(sung: list, n_frames: int):
    """Tokens of len(sung) lines and an emission where line i is sung from
    sung[i] seconds on (its tokens 2 frames apart) or not at all (None)."""
    tokens = lyrics_tokens([line_words(i) for i in range(len(sung))], DICTIONARY, "en")
    em = np.full((n_frames, VOCAB), -10.0, dtype=np.float32)
    em[:, BLANK] = -0.01
    for i, t in enumerate(sung):
        if t is None:
            continue
        for n, k in enumerate(line_tokens(tokens, i)):
            f = frame(t) + 2 * n
            em[f, BLANK] = -10.0
            em[f, tokens.ids[k]] = -0.01
    return tokens, em


def lrc_times(n: int) -> list[float]:
    return [2.0 + 3.0 * i for i in range(n)]


def starts_of_line(result, tokens, i: int) -> list[float]:
    return [s for w, s, _ in result.words if tokens.word_line[w] == i]


def placement(start: float, end: float, score: float) -> _Placement:
    return _Placement(start, end, score, None)


# ---------------------------------------------------------------------------
# Tokens, as whisperx cleans the text
# ---------------------------------------------------------------------------


def whisperx_tokens(text: str, dictionary: dict, language: str) -> list[int]:
    """The tokens whisperx.align builds for a segment with this text (-1 for the wildcard)."""
    import torch
    import whisperx.alignment as wa

    captured = {}
    real_get_trellis = wa.get_trellis

    def spy(emission, tokens, blank_id=0):
        captured["tokens"] = list(tokens)
        return real_get_trellis(emission, tokens, blank_id)

    vocab = max(dictionary.values()) + 1

    class Model:
        def __call__(self, x, lengths=None):
            return torch.zeros(1, 200, vocab), None

    class Splitter:
        def span_tokenize(self, text):
            return [(0, len(text))]

    with patch.object(wa, "get_trellis", spy), patch.object(wa, "nltk_load", lambda *a, **k: Splitter()):
        wa.align([{"text": text, "start": 0.0, "end": 4.0}], Model(),
                 {"dictionary": dictionary, "language": language, "type": "torchaudio"},
                 np.zeros(4 * 16000, dtype=np.float32), "cpu")
    return [t if t < vocab else -1 for t in captured["tokens"]]


class TestLyricsTokens:

    @pytest.mark.parametrize("text", [
        "We'll MEET at noon",              # upper case, apostrophe
        "Bus 42 leaves at 7, OK?",        # digits and punctuation: the wildcard
        "  hello world  ",                # spaces around the text
        "a|b and İzmir",                  # "|" in a word; a character lower() makes two of
        "it's 'quoted'",
    ])
    def test_tokens_as_whisperx(self, text):
        tokens = lyrics_tokens([text.split()], DICTIONARY, "en")
        assert tokens.ids.tolist() == whisperx_tokens(text, DICTIONARY, "en")

    def test_tokens_of_several_lines_as_one_segment(self):
        lines = [["Hello", "there"], ["good", "Morning!"]]
        text = " ".join(w for line in lines for w in line)
        tokens = lyrics_tokens(lines, DICTIONARY, "en")
        assert tokens.ids.tolist() == whisperx_tokens(text, DICTIONARY, "en")
        assert tokens.words == ["Hello", "there", "good", "Morning!"]
        assert tokens.word_line.tolist() == [0, 0, 1, 1]
        assert tokens.word_source.tolist() == [0, 1, 2, 3]

    def test_language_without_spaces(self):
        dictionary = {"<pad>": 0, "|": 1, "あ": 2, "い": 3, "う": 4}
        tokens = lyrics_tokens([["あい", "うえ"]], dictionary, "ja")
        assert tokens.ids.tolist() == whisperx_tokens("あい うえ", dictionary, "ja") == [2, 3, 4, -1]
        # each character is a word, as whisperx gives them
        assert tokens.words == ["あ", "い", "う", "え"]
        assert tokens.word_source.tolist() == [0, 0, 1, 1]

    def test_languages_without_spaces_as_whisperx(self):
        from whisperx.alignment import LANGUAGES_WITHOUT_SPACES as whisperx_languages
        assert sorted(LANGUAGES_WITHOUT_SPACES) == sorted(whisperx_languages)

    def test_space_belongs_to_the_word_before_it(self):
        tokens = lyrics_tokens([["ab", "c"], ["d"]], DICTIONARY, "en")
        sep = DICTIONARY["|"]
        assert tokens.ids.tolist() == [2, 3, sep, 4, sep, 5]
        assert tokens.word.tolist() == [0, 0, 0, 1, 1, 2]
        assert tokens.letter.tolist() == [True, True, False, True, False, True]
        # the space between the lines belongs to the first line
        assert tokens.word_line[tokens.word].tolist() == [0, 0, 0, 0, 0, 1]

    def test_no_separator_token_without_one_in_the_dictionary(self):
        dictionary = {k: v for k, v in DICTIONARY.items() if k != "|"}
        tokens = lyrics_tokens([["ab", "c"]], dictionary, "en")
        assert tokens.ids.tolist() == whisperx_tokens("ab c", dictionary, "en") == [2, 3, 4]
        assert tokens.letter.all()

    def test_blank_index(self):
        assert blank_index({"<pad>": 3, "a": 1}) == 3
        assert blank_index({"a": 0, "[pad]": 7}) == 7
        assert blank_index({"-": 0, "|": 1, "a": 2}) == 0


# ---------------------------------------------------------------------------
# Trellis and backtrack, as whisperx
# ---------------------------------------------------------------------------


class TestPathAsWhisperx:

    @pytest.mark.parametrize("n_frames,n_tokens", [(5, 5), (6, 5), (40, 7), (300, 60), (1200, 150)])
    def test_trellis_and_backtrack_as_whisperx(self, n_frames, n_tokens):
        import torch
        from whisperx.alignment import backtrack as whisperx_backtrack
        from whisperx.alignment import get_trellis

        rng = np.random.default_rng(n_frames)
        vocab, blank_id = 12, 3
        log_probs = np.log(rng.dirichlet(np.ones(vocab), size=n_frames)).astype(np.float32)
        ids = rng.choice([i for i in range(vocab) if i != blank_id], n_tokens)
        ids[::4] = -1  # characters the model does not know
        emission, cols = with_wildcard(log_probs, ids, blank_id)

        # the wildcard column as whisperx adds it
        em = torch.from_numpy(log_probs)
        mask = torch.ones(vocab, dtype=torch.bool)
        mask[blank_id] = False
        expected_emission = torch.cat([em, em[:, mask].max(dim=1).values.unsqueeze(1)], dim=1)
        assert np.array_equal(emission, expected_emission.numpy())
        assert (cols[ids < 0] == vocab).all()

        expected = get_trellis(expected_emission, cols.tolist(), blank_id)
        tr = trellis(emission, cols, blank_id)
        assert np.array_equal(tr, expected.numpy())

        path = whisperx_backtrack(expected, expected_emission, cols.tolist(), blank_id)
        expected_frames = [min(p.time_index for p in path if p.token_index == j) for j in range(n_tokens)]
        t_end = end_row(tr, emission[:, blank_id])
        assert t_end == path[-1].time_index + 1
        assert backtrack(tr, emission, cols, blank_id, t_end).tolist() == expected_frames

    def test_no_path_with_fewer_frames_than_tokens(self):
        emission = np.zeros((3, 4), dtype=np.float32)
        assert align_path(emission, np.array([1, 2, 3, 1]), 0) is None
        assert align_path(emission, np.array([], dtype=np.int64), 0) is None

    def test_tokens_within_their_bounds(self):
        # token 1 fits best at frame 2, token 2 at frame 4
        emission = np.full((12, 3), -5.0, dtype=np.float32)
        emission[:, 0] = -0.1
        emission[2, 1] = emission[4, 2] = -0.01
        emission[2, 0] = emission[4, 0] = -5.0
        tokens = np.array([1, 2])
        assert align_path(emission, tokens, 0)[0].tolist() == [2, 4]
        # held to frames 6 to 8 and 9 to 11
        bounds = (np.array([6, 9]), np.array([8, 11]))
        frames, _ = align_path(emission, tokens, 0, bounds=bounds)
        assert 6 <= frames[0] <= 8 and 9 <= frames[1] <= 11
        # without bounds the path is the same as before
        assert trellis(emission, tokens, 0, (np.array([0, 0]), np.array([11, 11]))).tolist() == \
            trellis(emission, tokens, 0).tolist()

    def test_no_path_within_bounds_that_do_not_fit(self):
        emission = np.zeros((12, 3), dtype=np.float32)
        # the second token would have to come before the first one
        bounds = (np.array([6, 0]), np.array([8, 3]))
        assert align_path(emission, np.array([1, 2]), 0, bounds=bounds) is None


# ---------------------------------------------------------------------------
# Path end: free or capped
# ---------------------------------------------------------------------------


def end_emission(trailing_blank: float) -> np.ndarray:
    """Tokens 1 and 2 clearly at frames 2 and 6. Tokens 3 and 4 fit poorly at
    frames 8 and 9 and well at frames 30 and 34, after sung frames (blank
    unlikely); the frames after 34 have the given blank log-probability."""
    em = np.full((40, 5), -8.0, dtype=np.float32)
    em[:, 0] = -0.25
    for f, tok in ((2, 1), (6, 2), (30, 3), (34, 4)):
        em[f, 0], em[f, tok] = -8.0, -0.25
    em[8, 3] = em[9, 4] = -4.0
    em[8:10, 0] = -1.0
    em[10:30, 0] = -1.0
    em[31:34, 0] = -1.0
    em[35:, 0] = trailing_blank
    return em


class TestPathEnd:
    tokens = np.array([1, 2, 3, 4])

    def test_capped_end_goes_on_to_sung_frames(self):
        em = end_emission(trailing_blank=-1.0)
        free_frames, free_end = align_path(em, self.tokens, 0)
        capped_frames, capped_end = align_path(em, self.tokens, 0, END_COST)
        # the free end squeezes the last tokens in right after the first ones
        assert free_frames.tolist() == [2, 6, 8, 9]
        assert free_end == 10
        assert capped_frames.tolist() == [2, 6, 30, 34]
        assert capped_end == 35

    def test_capped_end_stops_where_the_free_end_does_before_silence(self):
        em = np.full((40, 5), -8.0, dtype=np.float32)
        em[:, 0] = -0.25
        for f, tok in ((2, 1), (6, 2), (10, 3), (14, 4)):
            em[f, 0], em[f, tok] = -8.0, -0.25
        free = align_path(em, self.tokens, 0)
        capped = align_path(em, self.tokens, 0, END_COST)
        assert free[0].tolist() == capped[0].tolist() == [2, 6, 10, 14]
        assert free[1] == capped[1] == 15

    def test_end_cost_zero_is_the_free_end(self):
        em = end_emission(trailing_blank=-1.0)
        tr = trellis(em, self.tokens, 0)
        assert end_row(tr, em[:, 0], 0.0) == end_row(tr, em[:, 0]) == 10

    def test_unlimited_end_cost_pays_for_all_frames(self):
        em = end_emission(trailing_blank=-1.0)
        tr = trellis(em, self.tokens, 0)
        t_end = end_row(tr, em[:, 0], -np.inf)
        # as good as the path that runs to the last frame
        assert tr[t_end, 4] + em[t_end:, 0].sum() == tr[len(em), 4]
        assert backtrack(tr, em, self.tokens, 0, t_end).tolist() == [2, 6, 30, 34]


# ---------------------------------------------------------------------------
# Emission in pieces
# ---------------------------------------------------------------------------


def wav2vec2_frames(n_samples: int) -> int:
    """Frames of a wav2vec2 model: a 400-sample window every 320 samples
    (shorter inputs are padded to one window)."""
    return max(1, (n_samples - 400) // 320 + 1)


def frame_number_model(calls: list):
    """A fake model for audio that holds its sample indices: per frame, the
    song frame it starts at and the length of the input."""
    def run(samples):
        calls.append((int(samples[0]), len(samples)))
        n = wav2vec2_frames(len(samples))
        out = np.zeros((n, 2), dtype=np.float32)
        out[:, 0] = samples[np.minimum(np.arange(n) * 320, len(samples) - 1)] / 320
        out[:, 1] = len(samples)
        return out
    return run


class TestEmissionInPieces:

    @pytest.mark.parametrize("seconds", [0.5, 29.0, 30.0, 30.0 + 100 / 16000, 30.0 + 1000 / 16000, 61.3, 95.0])
    def test_frames_stitched_at_their_song_frame(self, seconds):
        audio = np.arange(round(seconds * 16000), dtype=np.float32)
        calls = []
        em = emission_in_pieces(frame_number_model(calls), audio)
        # as many frames as the whole song, each from its own place
        assert len(em) == wav2vec2_frames(len(audio)) == len(frame_number_model([])(audio))
        assert em[:, 0].tolist() == list(range(len(em)))
        # pieces of 30 s with up to 5 s of context on both sides
        piece, context = 30 * 16000, 5 * 16000
        expected = []
        for start in range(0, len(audio), piece):
            a, b = max(0, start - context), min(len(audio), start + piece + context)
            expected.append((a, b - a))
        assert calls == expected

    def test_each_frame_comes_from_the_piece_it_lies_in(self):
        audio = np.arange(70 * 16000, dtype=np.float32)
        em = emission_in_pieces(frame_number_model([]), audio)
        lengths = em[:, 1]
        piece = 30 * 16000 // 320
        assert (lengths[:piece] == 35 * 16000).all()             # first piece: context on the right only
        assert (lengths[piece:2 * piece] == 40 * 16000).all()    # context on both sides
        assert (lengths[2 * piece:] == 15 * 16000).all()         # last piece: 10 s and the context on the left

    def test_short_audio_is_one_piece(self):
        audio = np.arange(300, dtype=np.float32)  # shorter than one window: the model pads it
        calls = []
        em = emission_in_pieces(frame_number_model(calls), audio)
        assert calls == [(0, 300)]
        assert em.shape == (1, 2)

    def test_given_number_of_frames(self):
        audio = np.arange(31 * 16000, dtype=np.float32)
        em = emission_in_pieces(frame_number_model([]), audio, n_frames=1000)
        assert em[:, 0].tolist() == list(range(1000))

    def test_frame_arithmetic_of_wav2vec2(self):
        """The fake model's frames are those of a real wav2vec2 feature extractor."""
        import torch
        import torchaudio

        extractor = torchaudio.models.wav2vec2_base().feature_extractor
        for n in (400, 401, 719, 720, 1039, 16000, 16001, 48333):
            with torch.inference_mode():
                features, _ = extractor(torch.zeros(1, n), None)
            assert features.shape[1] == wav2vec2_frames(n)


# ---------------------------------------------------------------------------
# Choice of the alignment
# ---------------------------------------------------------------------------


def misplaced_line_song(n_lines: int = 20, line: int = 10):
    """Lines sung at their LRC times; the given line quietly (its tokens less
    likely), while just before its LRC window the frames are sung (blank
    unlikely) and fit its tokens poorly, so the path puts the line there."""
    times = lrc_times(n_lines)
    tokens, em = spike_song(times, frame(times[-1]) + 300)
    ks = line_tokens(tokens, line)
    for n, k in enumerate(ks):
        f = frame(times[line]) + 2 * n
        em[f, BLANK], em[f, tokens.ids[k]] = -0.01, -1.0
    x0, x1 = frame(times[line] - 2.6), frame(times[line] - 2.1)
    em[x0:x1, BLANK] = -5.0
    em[x0:x1, np.unique(tokens.ids[ks])] = -4.0
    return tokens, em, times


LATE_S = 6.0


def late_chorus_song(sung_score, tail: tuple = ()):
    """20 lines; lines 10 to 12 (a chorus at 32, 35 and 38 s) are sung at
    their LRC times with tokens of sung_score (None: not sung there), and
    their tokens fit a little better LATE_S later, where the path puts them
    (a word before them held too long). The audio ends 6 s after line 19;
    the LRC may have more lines at the times in ``tail``, not sung."""
    times = [2.0 + 3.0 * i for i in range(10)] + [32.0, 35.0, 38.0] + [50.0 + 3.0 * i for i in range(7)]
    tokens, em = spike_song([None if 10 <= i <= 12 else t for i, t in enumerate(times)] + [None] * len(tail),
                            frame(times[-1]) + 300)
    times = times + list(tail)
    for i in (10, 11, 12):
        for n, k in enumerate(line_tokens(tokens, i)):
            late = frame(times[i] + LATE_S) + 2 * n
            em[late, BLANK], em[late, tokens.ids[k]] = -10.0, -1.9
            if sung_score is not None:
                f = frame(times[i]) + 2 * n
                em[f, BLANK], em[f, tokens.ids[k]] = -10.0, sung_score
    return tokens, em, times


class TestChoice:

    def test_more_lines_at_their_lrc_time_wins(self):
        tokens, misplaced, times = misplaced_line_song()
        _, right = spike_song(times, len(misplaced))
        result = align_lyrics(tokens, [(WHOLE, misplaced), (PIECES, right)], BLANK, FRAME_S, times)
        assert result.emission == PIECES
        assert not result.capped
        assert result.fit == result.lines == 20

    def test_tie_keeps_the_whole_song_and_the_free_end(self):
        times = lrc_times(20)
        tokens, em = spike_song(times, frame(times[-1]) + 300)
        result = align_lyrics(tokens, [(WHOLE, em), (PIECES, em.copy())], BLANK, FRAME_S, times)
        assert result.emission == WHOLE
        assert not result.capped
        assert result.fit == 20

    def test_capped_end_wins_when_the_free_end_squeezes_the_last_line(self):
        times = lrc_times(20)
        tokens, em = spike_song(times, frame(times[-1]) + 100)
        # sung frames (blank unlikely) between the last two lines, where the
        # last line's tokens also fit, but poorly
        last = line_tokens(tokens, 19)
        gap0, gap1 = frame(times[18] + 0.3), frame(times[19])
        em[gap0:gap1, BLANK] = -1.0
        for n, k in enumerate(last):
            em[gap0 + 1 + n, tokens.ids[k]] = -3.0
        free = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, None)
        assert starts_of_line(free, tokens, 19)[0] < times[19] - 1.5
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.capped
        assert result.fit == 20
        assert starts_of_line(result, tokens, 19)[0] == pytest.approx(times[19])


# ---------------------------------------------------------------------------
# Line check
# ---------------------------------------------------------------------------


class TestLineCheck:

    def test_misplaced_line_moves_to_its_lrc_window(self, capsys):
        tokens, em, times = misplaced_line_song()
        free = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, None)
        assert starts_of_line(free, tokens, 10)[0] < times[10] - 2  # the path puts it before its window
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.fit == 19
        assert result.moved == 1
        assert result.dropped == []
        assert starts_of_line(result, tokens, 10) == pytest.approx([times[10], times[10] + 0.12])
        # the other lines stay where the path put them
        for i in (9, 11):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(times[i])

    def test_moved_line_keeps_the_order(self):
        glob = {0: placement(0.0, 2.0, -0.1), 1: placement(3.0, 5.0, -6.0), 2: placement(6.0, 8.0, -0.1)}
        # better in its window, but it would start before the previous line ends (minus 0.3 s)
        local = {0: None, 1: placement(1.6, 2.6, -0.5), 2: None}
        assert _moves([0, 1, 2], glob, local) == {0: 0, 1: 0, 2: 0}
        local[1] = placement(1.8, 2.6, -0.5)
        assert _moves([0, 1, 2], glob, local) == {0: 0, 1: 1, 2: 0}

    def test_moves_that_overlap_each_other_take_the_bigger_gain(self):
        glob = {0: placement(0.0, 2.0, -6.0), 1: placement(10.0, 12.0, -6.0), 2: placement(30.0, 32.0, -6.0)}
        # each move alone keeps the order, both together do not
        local = {0: None, 1: placement(14.0, 21.0, -1.0), 2: placement(20.0, 22.0, -3.0)}
        assert _moves([0, 1, 2], glob, local) == {0: 0, 1: 1, 2: 0}
        local[2] = placement(20.0, 22.0, -0.5)
        assert _moves([0, 1, 2], glob, local) == {0: 0, 1: 0, 2: 1}

    def test_lines_far_after_their_time_are_held_in_their_window(self):
        tokens, em, times = late_chorus_song(-2.0)
        free = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, None)
        assert starts_of_line(free, tokens, 10)[0] == pytest.approx(times[10] + LATE_S)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        # held in their windows, lines 10 and 11 go back to where they are sung
        for i in (10, 11):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(times[i])
        # line 12 fits its window (up to line 13 plus 2 s) also late: it stays there
        assert starts_of_line(result, tokens, 12)[0] == pytest.approx(times[12] + LATE_S)
        assert result.moved == 2
        # the other lines stay
        for i in (9, 13):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(times[i])

    @pytest.mark.parametrize("tail", [(80.0, 83.0), (70.5, 71.5)])
    def test_lines_are_held_also_with_lines_of_a_longer_version(self, tail):
        # two more LRC lines at the end that the recording does not have: past
        # its end (74 s) they are left out, and the held lines stay held when
        # the path runs again without them; just before its end they stay
        tokens, em, times = late_chorus_song(-2.0, tail)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.dropped == ([20, 21] if tail[0] > 74.0 else [])
        for i in (10, 11):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(times[i])

    def test_lines_sung_late_stay_late(self):
        # nothing is sung at the LRC times: holding the lines there costs too much
        tokens, em, times = late_chorus_song(None)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        for i in (10, 11, 12):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(times[i] + LATE_S)

    def test_log_prob_of_a_path(self):
        em = np.log(np.full((6, 3), 1 / 3, dtype=np.float32))
        em[1, 1] = em[3, 2] = np.log(0.5)
        emission = _Emission(em, np.array([1, 2]), BLANK, FRAME_S)
        path = _Path(np.array([0, 1]), np.array([1, 3]))
        # frames 1 to 3: token, blank, token
        assert emission.log_prob(path, 1, 4) == pytest.approx(2 * np.log(0.5) + np.log(1 / 3))

    def test_line_far_before_its_window_moves_into_it(self):
        # line 1 at 10 s (offset 1 s): its window starts at 9 s; its first word stretched from 2 s on
        times = [0.0, 10.0, 20.0]
        placed = {0: placement(1.0, 1.8, -0.1), 1: placement(2.0, 12.0, -0.5), 2: placement(21.0, 23.0, -0.1)}
        local = {0: None, 1: placement(11.0, 12.0, -0.6), 2: None}
        assert _early_moves([0, 1, 2], placed, local, times, 1.0) == 1
        assert placed[1].start == 11.0
        # within EARLY_S of its window, the line stays
        placed[1] = placement(7.5, 12.0, -0.5)
        assert _early_moves([0, 1, 2], placed, local, times, 1.0) == 0
        # nor does it move where it would overlap the next line
        placed[1], local[1] = placement(2.0, 12.0, -0.5), placement(11.0, 21.5, -0.6)
        assert _early_moves([0, 1, 2], placed, local, times, 1.0) == 0
        # or where it is placed poorly (the LRC time may be wrong)
        local[1] = placement(11.0, 12.0, -6.0)
        assert _early_moves([0, 1, 2], placed, local, times, 1.0) == 0

    def test_early_line_fits_after_the_next_one_moved(self):
        # lines 1 and 2 both stretched over a vocalise; line 1 fits only once line 2 moved
        times = [0.0, 10.0, 20.0]
        placed = {0: placement(1.0, 1.8, -0.1), 1: placement(2.0, 3.0, -0.5), 2: placement(3.0, 12.0, -0.5)}
        local = {0: None, 1: placement(11.0, 12.5, -0.6), 2: placement(21.0, 23.0, -0.6)}
        assert _early_moves([0, 1, 2], placed, local, times, 1.0) == 2
        assert (placed[1].start, placed[2].start) == (11.0, 21.0)

    def test_first_word_stretched_back_is_bounded(self, monkeypatch):
        times = lrc_times(8)
        tokens, em = spike_song(times, frame(times[-1]) + 100)
        emission = _Emission(em, tokens.ids, BLANK, FRAME_S)
        ks = line_tokens(tokens, 5)
        rng = (int(ks[0]), int(ks[-1]) + 1)
        # line 5 with its first letter forced 1.5 s before its LRC time (stretched back)
        f0, f1 = frame(times[5] - 1.5), frame(times[5]) + 20
        lo = np.zeros(len(ks), int)
        hi = np.full(len(ks), f1 - f0 - 1, int)
        hi[0] = 0
        early = emission.placement(emission.path(np.arange(*rng), f0, f1, bounds=(lo, hi)), 0, len(ks))
        assert early.start == pytest.approx(times[5] - 1.5)
        placements = {5: early}
        monkeypatch.setattr(lyrics_alignment, "FIRST_WORD_EARLY_S", None)
        assert lyrics_alignment._bound_first_words(emission, {5: rng}, [5], times, placements, 0.0) == 0
        monkeypatch.setattr(lyrics_alignment, "FIRST_WORD_EARLY_S", 0.5)
        assert lyrics_alignment._bound_first_words(emission, {5: rng}, [5], times, placements, 0.0) == 1
        assert placements[5].start == pytest.approx(times[5])
        # a line that starts at most the bound before its time stays
        assert lyrics_alignment._bound_first_words(emission, {5: rng}, [5], times, placements, 0.0) == 0

    def test_no_move_when_the_local_place_is_close_or_not_clearly_better(self):
        glob = {0: placement(0.0, 2.0, -0.1), 1: placement(5.0, 7.0, -3.0), 2: placement(9.0, 10.0, -0.1)}
        local = {0: None, 1: placement(5.9, 7.5, -0.5), 2: None}   # within 1 s
        assert _moves([0, 1, 2], glob, local)[1] == 0
        local[1] = placement(3.0, 4.0, -2.8)                          # gain of 0.2 only
        assert _moves([0, 1, 2], glob, local)[1] == 0

    def test_lines_move_also_with_an_unreliable_offset(self):
        tokens, em, times = misplaced_line_song()
        # most lines are 3 s before or after their LRC time: the offset is not
        # reliable, which only stops lines from being left out
        jittered = [t + (3.0 if i % 2 else -3.0) if i not in (9, 10, 11) and i % 3 else t
                    for i, t in enumerate(times)]
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, jittered)
        assert result.moved == 1
        assert starts_of_line(result, tokens, 10)[0] == pytest.approx(times[10])

    def test_words_of_a_moved_line_overlap_the_previous_line_at_most_a_little(self):
        tokens, em, times = misplaced_line_song()
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.moved == 1
        by_line = {}
        for w, start, end in result.words:
            by_line.setdefault(int(tokens.word_line[w]), []).append((start, end))
        for i in range(1, 20):
            assert by_line[i][0][0] >= by_line[i - 1][-1][1] - OVERLAP_S

    def test_two_lines_are_not_checked(self):
        # a short LRC: too few lines for an offset, but the choice still runs
        tokens, em = spike_song([2.0, 5.0], 400)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, [2.0, 5.0])
        assert (result.fit, result.moved, result.dropped) == (2, 0, [])
        assert starts_of_line(result, tokens, 1)[0] == pytest.approx(5.0)

    def test_no_local_place_past_the_audio_or_in_a_too_short_window(self):
        times = lrc_times(20)
        tokens, em = spike_song(times, frame(times[-1]) + 100)
        emission = _Emission(em, tokens.ids, BLANK, FRAME_S)
        rng = (int(line_tokens(tokens, 19)[0]), int(line_tokens(tokens, 19)[-1]) + 1)
        assert _local(emission, 19, rng, 0.0, times) is not None
        # an offset that puts the line after the end of the audio
        assert _local(emission, 19, rng, 30.0, times) is None
        # a window that the end of the audio cuts to fewer frames than the line has tokens
        audio_end = len(em) * FRAME_S
        offset = audio_end - 0.06 + lyrics_alignment.MARGIN_S - times[19]
        assert _local(emission, 19, rng, offset, times) is None

    def test_lines_are_checked_from_five_well_placed_lines_on(self):
        # five lines at least as well placed as the median line give the offset
        tokens, em, times = misplaced_line_song(n_lines=6, line=3)
        assert align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times).moved == 1
        # four do not: no line check
        tokens, em, times = misplaced_line_song(n_lines=5, line=3)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.moved == 0
        assert starts_of_line(result, tokens, 3)[0] < times[3] - 2


class TestTailDrop:

    def song(self, sung_lines: int = 20, n_lines: int = 22, extra=None):
        times = lrc_times(n_lines)
        sung = [t if i < sung_lines else None for i, t in enumerate(times)]
        for i in extra or ():
            sung[i] = None
        n_frames = frame(times[sung_lines - 1]) + 200  # 4 s after the last sung line
        tokens, em = spike_song(sung, n_frames)
        return tokens, em, times

    def test_lines_past_the_audio_end_are_left_out(self):
        tokens, em, times = self.song()
        real_lines = lyrics_alignment._Emission.lines
        calls = []

        def lines_spy(self, ranges, lines, end_cost, windows=None):
            calls.append(list(lines))
            return real_lines(self, ranges, lines, end_cost, windows)

        with patch.object(lyrics_alignment._Emission, "lines", lines_spy):
            result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.dropped == [20, 21]
        assert {int(tokens.word_line[w]) for w, _, _ in result.words} == set(range(20))
        # the path runs once more over the kept lines
        assert calls[-1] == list(range(20))
        assert starts_of_line(result, tokens, 19)[0] == pytest.approx(times[19])

    def test_poor_line_in_the_middle_is_kept(self):
        tokens, em, times = self.song(extra=[10])
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.dropped == [20, 21]
        assert len(starts_of_line(result, tokens, 10)) == 2

    def test_poor_line_at_the_end_within_the_audio_is_kept(self):
        tokens, em, times = self.song(extra=[19], sung_lines=20)
        # line 19 is not sung, but the LRC puts it before the end of the audio
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.dropped == [20, 21]
        assert len(starts_of_line(result, tokens, 19)) == 2

    def test_unreliable_offset_gives_no_drops(self):
        tokens, em, times = self.song()
        jittered = [t + (3.0 if i % 2 else -3.0) if i < 18 and i % 3 else t for i, t in enumerate(times)]
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, jittered)
        assert result.dropped == []
        assert {int(tokens.word_line[w]) for w, _, _ in result.words} == set(range(22))

    def test_never_all_lines(self):
        # ten lines sung poorly (tokens unlikely) at their LRC times, all in the
        # last 2 s of the audio
        times = [10.2 + 0.18 * i for i in range(10)]
        tokens = lyrics_tokens([line_words(i) for i in range(10)], DICTIONARY, "en")
        em = np.full((600, VOCAB), -10.0, dtype=np.float32)
        em[:, BLANK] = -0.01
        for i, t in enumerate(times):
            for n, k in enumerate(line_tokens(tokens, i)):
                em[frame(t) + n, BLANK], em[frame(t) + n, tokens.ids[k]] = -10.0, -5.0
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert result.fit == 10
        assert result.dropped == []
        assert len(result.words) == 20


# ---------------------------------------------------------------------------
# Plain lyrics and word times
# ---------------------------------------------------------------------------


class TestPlainLyrics:

    def test_whole_song_free_end_without_line_check(self):
        tokens, em, times = misplaced_line_song()
        _, right = spike_song(times, len(em))
        result = align_lyrics(tokens, [(WHOLE, em), (PIECES, right)], BLANK, FRAME_S, None)
        assert (result.emission, result.capped, result.fit, result.moved, result.dropped) == (WHOLE, False, None, 0, [])
        # line 10 stays where the path put it
        assert starts_of_line(result, tokens, 10)[0] < times[10] - 2
        assert len(result.words) == 40

    def test_blank_in_the_first_column_without_a_pad_label(self):
        # torchaudio's models: the blank is the first label ("-"), not "<pad>"
        dictionary = {"-": 0, **{c: i for c, i in DICTIONARY.items() if c != "<pad>"}}
        assert blank_index(dictionary) == 0
        times = lrc_times(20)
        tokens, em = spike_song(times, frame(times[-1]) + 100)
        dash_tokens = lyrics_tokens([line_words(i) for i in range(20)], dictionary, "en")
        expected = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        result = align_lyrics(dash_tokens, [(WHOLE, em)], blank_index(dictionary), FRAME_S, times)
        assert result.words == expected.words

    def test_unusable_frames_count_as_silence(self):
        # one NaN frame would make every later frame of the trellis NaN
        times = lrc_times(20)
        tokens, em = spike_song(times, frame(times[-1]) + 100)
        expected = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        broken = em.copy()
        broken[frame(times[5] + 1.5)] = np.nan
        result = align_lyrics(tokens, [(WHOLE, broken)], BLANK, FRAME_S, times)
        assert result.words == expected.words
        assert np.isnan(broken).any()  # the caller's emission is left as it was

    def test_no_tokens(self):
        tokens = lyrics_tokens([], DICTIONARY, "en")
        assert align_lyrics(tokens, [(WHOLE, np.zeros((10, VOCAB), dtype=np.float32))], BLANK, FRAME_S) is None


class TestWordTimes:

    def test_word_times_as_whisperx_forms_them(self):
        tokens, em = spike_song([1.0, 3.0], 250)
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, None)
        # "aa": letters at frames 50, 52, the space after it at 54; "aaa" up to its space
        # at 62; the last word ends where the path ends, after its last letter
        assert result.words == [
            (0, 1.0, 1.08), (1, 1.12, 1.24),
            (2, 3.0, 3.08), (3, 3.12, 3.22),
        ]

    def test_word_after_a_moved_line(self):
        tokens, em, times = misplaced_line_song()
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        words = [(w, s, e) for w, s, e in result.words if tokens.word_line[w] == 10]
        # the moved line's words end at the frames of its own spaces
        assert words == [(20, pytest.approx(times[10]), pytest.approx(times[10] + 0.08)),
                         (21, pytest.approx(times[10] + 0.12), pytest.approx(times[10] + 0.24))]

    def test_words_in_lyrics_order(self):
        tokens, em, times = misplaced_line_song()
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, times)
        assert [w for w, _, _ in result.words] == list(range(40))


# ---------------------------------------------------------------------------
# Line times of plain lyrics from the words of a transcription
# ---------------------------------------------------------------------------


def heard(*words) -> list[tuple[str, float, float]]:
    """Transcribed words (text, start): each lasts 0.3 s."""
    return [(text, start, start + 0.3) for text, start in words]


def steady_song(n_lines: int, step: float, first: float = 10.0):
    """Lines of three words, every word heard ``step`` s after the one before it."""
    lines = [[f"{LETTERS[i] * 2}{k}" for k in range(3)] for i in range(n_lines)]
    words = [(w, first + step * n, first + step * n + 0.2) for n, w in enumerate(w for line in lines for w in line)]
    return lines, words


class TestLineTimesFromWords:

    def test_line_starts_at_its_first_paired_word(self):
        lines = [["hello", "dear", "world"], ["come", "on", "now"]]
        # the first word of the first line was not heard: its time is that of
        # "dear" minus one word (0.35 s with too few steps to measure it)
        times, anchored = line_times_from_words(lines, heard(("dear", 10.0), ("world", 10.4), ("come", 15.0)))
        assert times == pytest.approx([10.0 - WORD_S, 15.0])
        assert anchored == 2

    def test_words_paired_without_case_accents_and_punctuation(self):
        lines = [["Don't", "go"], ["CAFÉ,", "now!"]]
        times, anchored = line_times_from_words(lines, heard(("dont ", 3.0), ("cafe", 8.0)))
        assert times == pytest.approx([3.0, 8.0])
        assert anchored == 2

    def test_words_paired_in_order(self):
        # a chorus sung twice: each line pairs with its own occurrence
        lines = [["la", "di", "da"], ["verse", "words"], ["la", "di", "da"]]
        words = heard(("la", 5.0), ("di", 5.4), ("da", 5.8), ("verse", 10.0), ("words", 10.4),
                      ("la", 20.0), ("di", 20.4), ("da", 20.8))
        times, anchored = line_times_from_words(lines, words)
        assert times == pytest.approx([5.0, 10.0, 20.0])
        assert anchored == 3

    def test_frequent_words_are_paired_in_a_long_text(self):
        # a longest common subsequence pairs them all; a matcher that skips the
        # frequent elements of long sequences (difflib's) pairs none of them here
        lines = [["la"] * 5 for _ in range(60)]
        words = heard(("oh", 1.0), *[("la", 2.0 + 0.4 * n) for n in range(300)])
        times, anchored = line_times_from_words(lines, words)
        assert anchored == 60
        assert times == pytest.approx([2.0 + 2.0 * i for i in range(60)])

    def test_seconds_per_word_from_the_steps_between_paired_words(self):
        # ten steps of 0.5 s between consecutive words of a line give 0.5 s per word
        lines, words = steady_song(6, 0.5)
        lines[5] = ["unheard", "unheard"] + lines[5]
        times, _ = line_times_from_words(lines, words)
        # the last line's first paired word is its third word
        assert times[5] == pytest.approx(words[15][1] - 2 * 0.5)

    def test_fewer_steps_give_the_default(self):
        # five lines: ten steps within lines, but the first line's word is missed
        lines, words = steady_song(5, 0.5)
        del words[1]  # its two steps are gone: eight are left
        lines.append(["unheard", lines[0][0]])
        words.append((lines[0][0], 30.0, 30.2))
        times, _ = line_times_from_words(lines, words)
        assert times[5] == pytest.approx(30.0 - WORD_S)

    @pytest.mark.parametrize("step,per_word", [(2.0, 1.0), (0.1, 0.15)])
    def test_seconds_per_word_are_limited(self, step, per_word):
        lines, words = steady_song(6, step)
        lines.append(["unheard", "late"])
        words.append(("late", 200.0, 200.2))
        times, _ = line_times_from_words(lines, words)
        assert times[6] == pytest.approx(200.0 - per_word)

    def test_steps_across_lines_or_missed_words_do_not_count(self):
        # one word per line: no step lies within a line, so the default holds
        lines = [[f"w{i}"] for i in range(12)] + [["unheard", "last"]]
        words = heard(*[(f"w{i}", 1.0 * i) for i in range(12)], ("last", 50.0))
        times, _ = line_times_from_words(lines, words)
        assert times[12] == pytest.approx(50.0 - WORD_S)

    def test_long_transcribed_word_gives_no_line_time(self):
        lines = [["one", "two", "three"]]
        # "one" lasts 4 s: its start is that of its piece, "two" places the line
        words = [("one", 0.0, 4.0), ("two", 4.2, 4.5), ("three", 4.6, 4.9)]
        times, anchored = line_times_from_words(lines, words)
        assert times == pytest.approx([4.2 - WORD_S])
        assert anchored == 1

    def test_anchors_out_of_time_order_are_dropped(self):
        lines = [["aa", "x"], ["bb", "x"], ["cc", "x"], ["dd", "x"]]
        # the second line was heard before the first one
        times, anchored = line_times_from_words(lines, heard(("aa", 10.0), ("bb", 5.0), ("cc", 20.0), ("dd", 30.0)))
        assert anchored == 3
        # it lies between the first and the third line, by its words
        assert times == pytest.approx([10.0, 15.0, 20.0, 30.0])

    def test_lines_between_anchors_are_spread_by_their_words(self):
        lines = [["aa", "x"], ["y", "y", "y"], ["z"], ["bb", "x"]]
        times, anchored = line_times_from_words(lines, heard(("aa", 10.0), ("bb", 22.0)))
        assert anchored == 2
        # words before each line: 0, 2, 5, 6
        assert times == pytest.approx([10.0, 14.0, 20.0, 22.0])

    def test_lines_before_and_after_the_anchors_at_the_seconds_per_word(self):
        lines = [["x"], ["x", "x"], ["aa", "x", "x"], ["y"], ["five", "words", "in", "this", "line"], ["z"]]
        times, anchored = line_times_from_words(lines, heard(("aa", 1.0)))
        assert anchored == 1
        # words before each line: 0, 1, 3, 6, 7, 12; the first line would start before 0
        assert times == pytest.approx([0.0, 1.0 - 2 * WORD_S, 1.0, 1.0 + 3 * WORD_S, 1.0 + 4 * WORD_S,
                                       1.0 + 9 * WORD_S])

    def test_no_line_time_before_zero(self):
        lines = [["x", "x", "x", "aa"]]
        times, _ = line_times_from_words(lines, heard(("aa", 0.5)))
        assert times == [0.0]

    def test_no_anchor(self):
        lines = [["hello", "world"]]
        assert line_times_from_words(lines, []) == (None, 0)
        assert line_times_from_words(lines, heard(("other", 1.0))) == (None, 0)
        assert line_times_from_words([], heard(("hello", 1.0))) == (None, 0)

    def test_words_without_letters_are_not_paired(self):
        lines = [["...", "-", "go"]]
        times, anchored = line_times_from_words(lines, heard(("...", 1.0), ("go", 2.0)))
        assert anchored == 1
        assert times == pytest.approx([2.0 - 2 * WORD_S])


class TestPassagesWithoutLyrics:
    """The passages of a transcription that the lyrics do not have, and the lines it has."""

    LINES = [["hello", "dear", "world"], ["come", "on", "now"], ["never", "heard", "here"]]

    def test_a_passage_between_lines(self):
        words = heard(("hello", 1.0), ("dear", 1.4), ("world", 1.8),
                      *[(w, 5.0 + 0.5 * n) for n, w in enumerate("x1 x2 x3 x4 x5 x6 x7 x8 x9 x10".split())],
                      ("come", 12.0), ("on", 12.4), ("now", 12.8))
        passages, sung = passages_without_lyrics(self.LINES, words)
        # x3 to x8 are more than two words from a sure pair: six make a passage, which reaches
        # up to the sure pairs around it
        assert passages == [(3, 13)]
        assert sung == {0, 1}

    def test_a_word_alone_pairs_by_chance(self):
        # "dear" amid other words pairs with the lyrics, but no neighbour does: no sure pair
        foreign = [f"a{n}" for n in range(12)] + ["dear"] + [f"b{n}" for n in range(12)]
        words = heard(*[(w, 1.0 + 0.5 * n) for n, w in enumerate(foreign)])
        passages, sung = passages_without_lyrics(self.LINES, words)
        assert passages == [(0, 25)]
        assert sung == set()

    def test_lines_heard_badly_are_no_passage(self):
        # the lyrics have six words between "world" and "never" for the ten heard there: the
        # transcriber heard that line badly, the lyrics do not lack it
        lines = self.LINES[:1] + [["so", "much", "more", "to", "say", "today"], ["never", "heard", "here"]]
        words = heard(("hello", 1.0), ("dear", 1.4), ("world", 1.8),
                      *[(w, 5.0 + 0.5 * n) for n, w in enumerate("x1 x2 x3 x4 x5 x6 x7 x8 x9 x10".split())],
                      ("never", 12.0), ("heard", 12.4), ("here", 12.8))
        assert passages_without_lyrics(lines, words) == ([], {0, 2})
        # with a short line there, the words are a passage
        assert passages_without_lyrics(self.LINES[:1] + [["oh"]] + self.LINES[2:], words) == ([(3, 13)], {0, 2})

    def test_too_few_words(self):
        words = heard(("hello", 1.0), ("dear", 1.4), ("world", 1.8),
                      *[(w, 5.0 + 0.5 * n) for n, w in enumerate("x1 x2 x3 x4 x5 x6 x7".split())],
                      ("come", 12.0), ("on", 12.4), ("now", 12.8))
        # x3 to x5 are more than two words from a sure pair: three are no passage
        assert passages_without_lyrics(self.LINES, words) == ([], {0, 1})
        assert passages_without_lyrics(self.LINES, words, min_words=3) == ([(3, 10)], {0, 1})

    def test_words_without_text_or_times_are_skipped(self):
        words = heard(("hello", 1.0), ("dear", 1.4), ("world", 1.8),
                      *[(w, 5.0 + 0.5 * n) for n, w in enumerate("x1 x2 x3 ... x4 x5 x6 x7 x8".split())])
        words.insert(7, ("x9", None, None))
        passages, _ = passages_without_lyrics(self.LINES[:1], words)
        # indices into the given words: from x1 to the end
        assert passages == [(3, len(words))]

    def test_chance_pairs_belong_to_the_passage(self):
        # "on" pairs with the lyrics, but alone: it is part of the passage
        foreign = "x1 x2 x3 x4 on x5 x6 x7 x8".split()
        words = heard(("hello", 1.0), ("dear", 1.4), ("world", 1.8),
                      *[(w, 5.0 + 0.5 * n) for n, w in enumerate(foreign)])
        assert passages_without_lyrics(self.LINES[:1] + [["on"]], words) == ([(3, 12)], {0})

    def test_lyrics_sung_in_full(self):
        words = heard(*[(w, 1.0 + 0.4 * n) for n, w in enumerate(w for line in self.LINES for w in line)])
        assert passages_without_lyrics(self.LINES, words) == ([], {0, 1, 2})


class TestCheckedLineTimes:
    """LRC times checked by the words of a transcription."""

    @staticmethod
    def song(n_lines: int = 8):
        # every word heard 0.5 s after the one before it: line i at 10 + 1.5 i
        lines, words = steady_song(n_lines, 0.5)
        return lines, words, [10.0 + 1.5 * i for i in range(n_lines)]

    def test_too_few_confirmed_lines(self):
        lines, words, times = self.song(4)
        assert checked_line_times(lines, times, words) is None

    def test_lines_at_their_times_stay(self):
        lines, words, times = self.song()
        # the LRC times are 1 s early: the common offset
        checked = checked_line_times(lines, [t - 1.0 for t in times], words)
        assert checked.times == pytest.approx([t - 1.0 for t in times])
        assert checked.offset == pytest.approx(1.0)
        assert (checked.confirmed, checked.moved, checked.respread) == (8, 0, 0)

    def test_line_far_off_its_time_moves(self):
        lines, words, times = self.song()
        lrc = list(times)
        lrc[4] += 6.0
        checked = checked_line_times(lines, lrc, words)
        assert checked.times == pytest.approx(times)
        assert checked.moved == 1

    def test_line_near_its_time_stays(self):
        lines, words, times = self.song()
        lrc = list(times)
        lrc[-1] += CHECKED_MOVE_S - 1.0  # the last line: no later one it would pass
        checked = checked_line_times(lines, lrc, words)
        assert checked.times == pytest.approx(lrc)
        assert checked.moved == 0

    def test_unconfirmed_line_out_of_order_is_spread_anew(self):
        lines, words, times = self.song()
        # a line that is not sung, written much later than the lines around it
        lines = lines[:3] + [["zz0", "zz1"]] + lines[3:]
        lrc = times[:3] + [40.0] + times[3:]
        checked = checked_line_times(lines, lrc, words)
        # between its neighbours (13.0 and 14.5) by words: 3 of the 5 words from line 2 to line 4
        assert checked.times[3] == pytest.approx(13.0 + 1.5 * 3 / 5)
        assert checked.respread == 1

    def test_unconfirmed_line_in_order_stays(self):
        lines, words, times = self.song()
        lines = lines[:3] + [["zz0", "zz1"]] + lines[3:]
        lrc = times[:3] + [13.8] + times[3:]
        checked = checked_line_times(lines, lrc, words)
        assert checked.times[3] == pytest.approx(13.8)
        assert checked.respread == 0

    def test_a_single_heard_word_confirms_nothing(self):
        lines, words, times = self.song(6)
        # "solo" is heard, but none of the words next to it
        lines.append(["zz0", "solo", "zz1"])
        words.append(("solo", 50.0, 50.3))
        checked = checked_line_times(lines, times + [30.0], words)
        assert checked.confirmed == 6
        assert checked.times[6] == pytest.approx(30.0)

    def test_words_heard_far_apart_confirm_nothing(self):
        lines, words, times = self.song(6)
        # both words are heard, in order, but 10 s apart (a break between them)
        lines.append(["solo", "duo"])
        words += [("solo", 50.0, 50.3), ("duo", 60.3, 60.6)]
        checked = checked_line_times(lines, times + [30.0], words)
        assert checked.confirmed == 6
        assert checked.times[6] == pytest.approx(30.0)
        # heard close together, they confirm the line, which moves there
        words[-1] = ("duo", 50.4, 50.7)
        checked = checked_line_times(lines, times + [30.0], words)
        assert checked.confirmed == 7
        assert checked.times[6] == pytest.approx(50.0 - checked.offset)

    def test_a_line_moves_only_with_two_of_its_own_words(self, monkeypatch):
        lines, words, times = self.song(6)
        # a lone word heard right after the last line pairs with the first word of
        # the next line (sure, as the pair before it is), whose other words are not heard
        lines.append(["ii", "see", "you"])
        words.append(("ii", words[-1][2] + 0.3, words[-1][2] + 0.5))
        checked = checked_line_times(lines, times + [30.0], words)
        assert checked.confirmed == 7  # it still counts for the offset
        assert checked.times[6] == pytest.approx(30.0)
        assert checked.moved == 0
        monkeypatch.setattr(lyrics_alignment, "MOVE_OWN_WORDS", 1)
        checked = checked_line_times(lines, times + [30.0], words)
        assert checked.times[6] == pytest.approx(words[-1][1] - checked.offset)

    def test_unconfirmed_lines_before_and_after_the_confirmed_ones(self):
        lines, words, times = self.song()
        # an intro and an outro that are not sung, written long after / before the lines next to them
        lines = [["zz0", "zz1"]] + lines + [["yy0", "yy1", "yy2"]]
        lrc = [30.0] + times + [5.0]
        checked = checked_line_times(lines, lrc, words)
        # counted back from the first confirmed line and on from the last one, 0.5 s per word
        assert checked.respread == 2
        assert checked.times[0] == pytest.approx(10.0 - 2 * 0.5)
        assert checked.times[-1] == pytest.approx(times[-1] + 3 * 0.5)

    def test_unconfirmed_lines_at_the_ends_in_order_stay(self):
        lines, words, times = self.song()
        lines = [["zz0", "zz1"]] + lines + [["yy0", "yy1", "yy2"]]
        lrc = [8.0] + times + [times[-1] + 3.0]
        checked = checked_line_times(lines, lrc, words)
        assert checked.respread == 0
        assert checked.times == pytest.approx(lrc)

    def test_confirmed_lines_stay_in_order(self):
        lines, words, times = self.song()
        # line 3 is written 4 s late (kept), line 4 8 s late (moved): line 4 would come before line 3
        lrc = list(times)
        lrc[3] += CHECKED_MOVE_S - 1.0
        lrc[4] += CHECKED_MOVE_S + 3.0
        checked = checked_line_times(lines, lrc, words)
        # both go to where they are sung
        assert checked.times[3:5] == pytest.approx(times[3:5])
        assert checked.moved == 2
        assert all(a <= b for a, b in zip(checked.times, checked.times[1:]))


class TestHeardShare:
    """The share of the transcribed words in a sure pair with a word of the lyrics."""

    def test_the_lyrics_of_the_song(self):
        words = heard(("Hello", 1.0), ("my", 1.4), ("friend,", 1.8), ("hello", 3.0), ("again", 3.4))
        assert heard_share("hello my friend hello again".split(), words) == (1.0, 5)

    def test_single_common_words_are_no_pairs(self):
        # "you" and "I" pair by chance: only two consecutive words make sure pairs
        words = heard(("you", 1.0), ("are", 1.4), ("here", 1.8), ("and", 2.2), ("I", 2.6), ("stay", 3.0))
        assert heard_share("I miss you so".split(), words) == (0.0, 6)

    def test_lyrics_with_a_part_of_the_song(self):
        words = heard(*[(f"word{n}", float(n)) for n in range(10)])
        assert heard_share([f"word{n}" for n in range(4)], words) == (0.4, 10)

    def test_words_without_text_or_times_are_not_counted(self):
        words = heard(("hello", 1.0), ("world", 1.4), ("...", 1.8)) + [("again", None, None)]
        assert heard_share(["hello", "world"], words) == (1.0, 2)
        assert heard_share(["hello"], []) == (0.0, 0)


def placed(*words) -> list[tuple[str, float, float]]:
    """The placed words of a line (text, start, end)."""
    return list(words)


class TestSqueezedLines:
    """A line of the lyrics that is not sung where the path put it: squeezed in, and not heard there."""

    def test_a_squeezed_line_that_is_not_heard(self):
        lines = [placed(("one", 10.0, 10.4), ("two", 10.5, 11.0)),
                 placed(("red", 11.0, 11.1), ("green", 11.1, 11.2), ("blue", 11.2, 11.3)),
                 placed(("three", 12.0, 12.4), ("four", 12.5, 13.0))]
        words = heard(("one", 10.0), ("two", 10.5), ("three", 12.0), ("four", 12.5))
        assert lines_not_heard(lines, words) == [1]

    def test_a_fast_line_that_is_heard_stays(self):
        # rap: as fast, but the transcription has one of its words there
        lines = [placed(("red", 11.0, 11.1), ("green", 11.1, 11.2), ("blue", 11.2, 11.3))]
        assert lines_not_heard(lines, heard(("Green,", 11.6))) == []

    def test_a_word_heard_far_from_the_line_confirms_nothing(self):
        lines = [placed(("red", 11.0, 11.1), ("green", 11.1, 11.2), ("blue", 11.2, 11.3))]
        assert lines_not_heard(lines, heard(("green", 13.0))) == [0]
        assert lines_not_heard(lines, heard(("green", 9.5))) == [0]
        assert lines_not_heard(lines, heard(("green", 10.1))) == []

    def test_another_word_heard_there_confirms_nothing(self):
        lines = [placed(("red", 11.0, 11.1), ("green", 11.1, 11.2), ("blue", 11.2, 11.3))]
        assert lines_not_heard(lines, heard(("yellow", 11.1))) == [0]

    def test_a_line_at_a_pace_that_is_sung_stays(self):
        # five words per second, heard or not
        lines = [placed(("red", 11.0, 11.2), ("green", 11.2, 11.4), ("blue", 11.4, 11.6))]
        assert lines_not_heard(lines, []) == []

    def test_a_single_word_stays(self):
        assert lines_not_heard([placed(("red", 11.0, 11.05))], []) == []

    def test_any_line_that_is_not_heard_when_the_times_come_from_the_heard_words(self):
        # plain lyrics: nothing but the path places a line that is not heard, at any pace
        lines = [placed(("one", 10.0, 10.4), ("two", 10.5, 11.0)),
                 placed(("red", 12.0, 12.4), ("green", 12.5, 13.0), ("blue", 13.1, 13.5)),
                 placed(("oh", 15.0, 15.4)),
                 placed(("three", 17.0, 17.4), ("four", 17.5, 18.0))]
        words = heard(("one", 10.0), ("two", 10.5), ("purple", 12.5), ("three", 17.0), ("four", 17.5))
        assert lines_not_heard(lines, words) == []
        assert lines_not_heard(lines, words, squeezed_only=False) == [1, 2]

    def test_few_words_heard_of_a_line_with_times_from_the_heard_words(self):
        # one common word of a line of five or more words is heard by chance
        line = placed(("where", 10.0, 12.0), ("am", 13.0, 16.0), ("i", 16.0, 19.0), ("going", 19.0, 36.0),
                      ("now", 37.0, 40.0))
        assert lines_not_heard([line], heard(("am", 13.0)), squeezed_only=False) == [0]
        assert lines_not_heard([line], heard(("am", 13.0), ("going", 20.0)), squeezed_only=False) == []
        # words heard in another order than the line has them count once
        assert lines_not_heard([line], heard(("I", 12.0), ("am", 13.0)), squeezed_only=False) == [0]
        # a line of up to four words is heard by one word
        assert lines_not_heard([line[:4]], heard(("am", 13.0)), squeezed_only=False) == []
        # (lines with LRC times: one word is enough at any length, and only squeezed lines are looked at)
        assert lines_not_heard([line], heard(("am", 13.0))) == []

    def test_words_without_text_or_times_are_not_heard(self):
        lines = [placed(("red", 11.0, 11.1), ("green", 11.1, 11.2), ("blue", 11.2, 11.3))]
        assert lines_not_heard(lines, [("green", None, None), ("...", 11.0, 11.2)]) == [0]

    def test_align_lyrics_leaves_the_line_out(self):
        # line 6 of 12 is not sung; the path and the line check put its two words into 0.24 s
        sung = [None if i == 6 else t for i, t in enumerate(lrc_times(12))]
        tokens, em = spike_song(sung, frame(45))
        before = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, lrc_times(12))
        assert len(starts_of_line(before, tokens, 6)) == 2 and before.dropped == []
        words = [(w, t + 0.1 * k, t + 0.1 * k + 0.05) for i, t in enumerate(sung) if t is not None
                 for k, w in enumerate(line_words(i))]
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, lrc_times(12), heard_words=words)
        assert (result.dropped, result.not_heard) == ([6], [6])
        assert starts_of_line(result, tokens, 6) == []
        for i in (5, 7):
            assert starts_of_line(result, tokens, i)[0] == pytest.approx(sung[i])

    def test_align_lyrics_leaves_out_lines_that_are_not_heard_with_times_from_the_heard_words(self):
        # all lines are sung (two words in a quarter of a second each: all are "squeezed"), line 6 is not heard
        tokens, em = spike_song(lrc_times(12), frame(45))
        words = [(w, t + 0.1 * k, t + 0.1 * k + 0.05) for i, t in enumerate(lrc_times(12)) if i != 6
                 for k, w in enumerate(line_words(i))]
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, lrc_times(12), heard_words=words,
                              times_from_heard=True)
        assert (result.dropped, result.not_heard) == ([6], [6])

    def test_align_lyrics_keeps_the_line_when_it_is_heard(self):
        sung = [None if i == 6 else t for i, t in enumerate(lrc_times(12))]
        tokens, em = spike_song(sung, frame(45))
        before = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, lrc_times(12))
        words = [(line_words(i)[0], starts_of_line(before, tokens, i)[0], starts_of_line(before, tokens, i)[0] + 0.1)
                 for i in range(12)]
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, lrc_times(12), heard_words=words)
        assert (result.dropped, result.not_heard) == ([], [])
        assert result.words == before.words

    def test_align_lyrics_keeps_all_lines_when_all_are_squeezed(self):
        tokens, em = spike_song([2.0, 2.3], frame(10))
        result = align_lyrics(tokens, [(WHOLE, em)], BLANK, FRAME_S, [2.0, 2.3], heard_words=heard(("zzz", 5.0)))
        assert result.not_heard == [] and len(result.words) == 4


class TestPassagesInStretchedLines:
    """Transcribed words within a word of the lyrics that was stretched over them."""

    LINE = placed(("one", 10.0, 10.3), ("two", 10.3, 16.0), ("three", 16.0, 16.5))

    def test_other_words_in_a_stretched_word(self):
        words = heard(("one", 10.0), ("two", 10.3), ("red", 12.0), ("green", 12.5), ("blue", 12.8), ("white", 13.1),
                      ("three", 16.0))
        assert passages_in_stretched_lines([self.LINE], words) == [(2, 6)]

    def test_too_few_other_words(self):
        words = heard(("one", 10.0), ("two", 10.3), ("red", 12.0), ("white", 13.1), ("three", 16.0))
        assert passages_in_stretched_lines([self.LINE], words) == []

    def test_a_word_of_the_line_ends_the_run(self):
        # the line's own word heard there: the singer repeats it
        words = heard(("red", 12.0), ("green", 12.5), ("Two!", 12.8), ("blue", 13.1), ("white", 13.4))
        assert passages_in_stretched_lines([self.LINE], words) == []

    def test_words_at_the_pace_of_the_line_are_no_passage(self):
        line = placed(("one", 10.0, 10.5), ("two", 10.5, 12.0), ("three", 12.0, 13.0))
        words = heard(("red", 10.6), ("green", 11.0), ("blue", 11.3), ("white", 11.6))
        assert passages_in_stretched_lines([line], words) == []

    def test_the_last_word_of_a_line_counts_to_its_end(self):
        line = placed(("one", 10.0, 10.3), ("two", 10.3, 10.6), ("three", 10.6, 20.0))
        words = heard(("red", 12.0), ("green", 12.5), ("blue", 12.8), ("white", 20.5))
        assert passages_in_stretched_lines([line], words) == [(0, 3)]

    def test_words_of_passages_found_before_are_in_none(self):
        words = heard(("red", 12.0), ("green", 12.5), ("blue", 12.8), ("white", 13.1))
        assert passages_in_stretched_lines([self.LINE], words, taken=[(12.4, 12.6)]) == []
        assert passages_in_stretched_lines([self.LINE], words, taken=[(11.0, 12.1)]) == [(1, 4)]

    def test_indices_count_all_transcribed_words(self):
        words = [("?", 11.0, 11.2), ("red", 12.0, 12.3), ("green", None, None), ("blue", 12.8, 13.1),
                 ("white", 13.1, 13.4)]
        assert passages_in_stretched_lines([self.LINE], words) == [(1, 5)]

    def test_each_stretched_word_has_its_own_passages(self):
        line = placed(("one", 10.0, 15.0), ("two", 15.0, 20.0))
        words = heard(("a", 11.0), ("b", 11.5), ("c", 12.0), ("d", 16.0), ("e", 16.5), ("f", 17.0))
        assert passages_in_stretched_lines([line], words) == [(0, 3), (3, 6)]

    def test_overlapping_stretches_give_one_passage(self):
        # a line moved to its time starts before the previous one ends: a word heard in both is in one passage
        first = placed(("one", 10.0, 10.3), ("two", 10.3, 14.0))
        second = placed(("three", 12.0, 16.0))
        words = heard(("a", 12.5), ("b", 13.0), ("c", 13.5), ("d", 14.5), ("e", 15.0))
        assert passages_in_stretched_lines([first, second], words) == [(0, 5)]


class TestShareInLyrics:
    LINES = [["red", "green", "blue", "white"], ["one", "two", "three"]]

    def test_a_part_of_the_lyrics(self):
        assert share_in_lyrics(["Red", "green", "blue", "white,"], self.LINES) == 1.0

    def test_pairs_across_lines(self):
        assert share_in_lyrics(["white", "one"], self.LINES) == 1.0

    def test_words_of_the_lyrics_apart_from_each_other(self):
        assert share_in_lyrics(["white", "two", "red"], self.LINES) == 0.0

    def test_other_words(self):
        assert share_in_lyrics(["some", "more", "blue", "white", "paint"], self.LINES) == pytest.approx(0.4)
        assert share_in_lyrics(["...", "!"], self.LINES) == 0.0
