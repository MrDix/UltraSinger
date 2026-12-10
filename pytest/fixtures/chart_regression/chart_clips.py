"""The two synthetic clips of the chart regression test (pytest/test_chart_regression.py).

Each clip is a short sung line made of sine tones, written by :func:`write_clip`
(the same samples every time, so no audio file is stored). What the slow model
stages would find in it is stored next to this file as JSON, written by
:func:`write_fixtures` (run this file to rewrite them): the transcription,
the pitch track, the lyrics a lyrics database answers, the words the
forced alignment of the synced lyrics finds, and the word starts the phoneme model of
phoneme_word_starts hears earlier. The clips and their lyrics are made up for
this test: no licence applies to them.
"""

import json
import math
import os
import struct
import wave

import librosa

FOLDER = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RATE = 16000
FRAME_S = 0.016  # a frame of the pitch track, as SwiftF0 makes them
LENGTH_S = 10.5
LINE_GAP_S = 0.6

# (syllable, start, end, note) per clip and line. A syllable that ends with "-" goes on in the
# next one: they are one word for the transcription, which hyphenation splits again. A note
# of None is shouted: noise, no pitch.
CLIPS = {
    "en": {
        "artist": "Test Artist",
        "title": "Moonlight Song",
        "language": "en",
        "lines": [
            [("Moon-", 0.40, 0.90, "C4"), ("light", 0.90, 1.50, "E4"), ("falls", 1.60, 2.20, "G4"),
             ("on", 2.30, 2.60, "E4"), ("qui-", 2.70, 3.00, "D4"), ("et", 3.00, 3.30, "E4"), ("streets", 3.40, 4.10, "C4")],
            [("I", 4.70, 4.95, "G3"), ("hum", 5.00, 5.50, "A3"), ("a", 5.55, 5.75, "C4"),
             ("tune", 5.80, 6.40, "D4"), ("for", 6.50, 6.90, "E4"), ("you", 7.00, 7.60, "G4")],
            [("Hold", 8.10, 8.40, "A4"), ("me", 8.45, 8.75, "G4"), ("yeah", 8.90, 9.60, None),
             ("hey", 9.70, 10.40, None)],
        ],
    },
    "de": {
        "artist": "Test Artist",
        "title": "Abendlied",
        "language": "de",
        "lines": [
            [("Der", 0.40, 0.70, "E4"), ("Mond", 0.75, 1.30, "G4"), ("scheint", 1.40, 2.00, "A4"),
             ("hell", 2.10, 2.70, "G4"), ("heut", 2.80, 3.20, "E4"), ("Nacht", 3.30, 4.10, "D4")],
            [("Ich", 4.70, 5.00, "C4"), ("sing", 5.05, 5.50, "D4"), ("ein", 5.60, 5.90, "E4"),
             ("Lied", 6.00, 6.60, "G4"), ("für", 6.70, 7.00, "E4"), ("dich", 7.10, 7.70, "D4")],
            [("Bleib", 8.10, 8.60, "C4"), ("bei", 8.65, 9.00, "D4"), ("A-", 9.05, 9.35, "D4"), ("bend", 9.35, 9.70, "C4")],
        ],
    },
}
# Notes that change within a syllable: (clip, syllable) -> (note it ends on, from second)
GLIDES = {("en", "you"): ("E4", 7.35), ("de", "Lied"): ("D4", 6.30)}
# The word starts the phoneme model hears earlier than the forced alignment put them, as it
# heard them in the clips: {index of the word's first note: (the word, its new start)}. In the
# German clip "Nacht" begins in the end of "heut".
WORD_STARTS = {"en": {}, "de": {5: ("Nacht", 3.0331877729257637)}}


def _words(line):
    """The words of a line: (text, start, end) with the syllables put together."""
    words, text, start = [], "", None
    for syllable, s, e, _ in line:
        start = s if start is None else start
        text += syllable.rstrip("-")
        if not syllable.endswith("-"):
            words.append((text, start, e))
            text, start = "", None
    return words


def syllable_table(clip):
    """The hyphenation dictionary of the clip: word -> its syllables (what pyhyphen's
    dictionaries would say, which are downloaded and not pinned)."""
    table = {}
    for line in CLIPS[clip]["lines"]:
        parts = []
        for syllable, *_ in line:
            parts.append(syllable.rstrip("-"))
            if not syllable.endswith("-"):
                if len(parts) > 1:
                    table["".join(parts)] = parts
                parts = []
    return table


def syllables(clip):
    """The syllables of the clip: (word, start, end, note, line index)."""
    return [(w, s, e, n, i) for i, line in enumerate(CLIPS[clip]["lines"]) for w, s, e, n in line]


def _frequency(clip, syllable, t, note):
    glide = GLIDES.get((clip, syllable.rstrip("-")))
    if glide and t >= glide[1]:
        note = glide[0]
    return float(librosa.note_to_hz(note))


def write_clip(clip, path):
    """The audio of the clip: a sine tone per syllable, 16 kHz mono wav."""
    n = int(LENGTH_S * SAMPLE_RATE)
    samples = [0.0] * n
    noise = 12345
    for word, start, end, note, _ in syllables(clip):
        for k in range(int(start * SAMPLE_RATE), min(n, int(end * SAMPLE_RATE))):
            t = k / SAMPLE_RATE
            if note is None:
                noise = (noise * 1103515245 + 12345) % 2 ** 31
                samples[k] = 0.3 * min(1.0, (t - start) / 0.03, (end - t) / 0.03) * (noise / 2 ** 30 - 1)
                continue
            frequency = _frequency(clip, word, t, note)
            fade = min(1.0, (t - start) / 0.03, (end - t) / 0.03)
            samples[k] = 0.4 * fade * math.sin(2 * math.pi * frequency * t)
    with wave.open(path, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(b"".join(struct.pack("<h", int(v * 32767)) for v in samples))


def transcription(clip):
    """The transcription a model makes of the clip (TranscriptionResult JSON)."""
    words = [{"confidence": 0.9, "word": w, "start": s, "end": e, "is_hyphen": False, "is_word_end": True,
              "is_freestyle": False, "line_break_after": False}
             for line in CLIPS[clip]["lines"] for w, s, e in _words(line)]
    return {"transcribed_data": words, "detected_language": CLIPS[clip]["language"]}


def pitch_track(clip):
    """The pitch track of the clip (PitchedData JSON): a frame every 16 ms."""
    times, frequencies, confidence = [], [], []
    sung = syllables(clip)
    for i in range(int(LENGTH_S / FRAME_S) + 1):
        t = round(i * FRAME_S, 3)
        hz, conf = 0.0, 0.0
        for word, start, end, note, _ in sung:
            if note is not None and start <= t <= end:
                vibrato = 1 + 0.004 * math.sin(2 * math.pi * 5.5 * t)
                hz, conf = round(_frequency(clip, word, t, note) * vibrato, 3), 0.9
        times.append(t)
        frequencies.append(hz)
        confidence.append(conf)
    return {"times": times, "frequencies": frequencies, "confidence": confidence}


def lyrics(clip):
    """What the lyrics database answers: plain and synced lyrics (LyricsInfo fields)."""
    info = CLIPS[clip]
    plain, synced = [], []
    for line in info["lines"]:
        text = " ".join(w for w, *_ in _words(line))
        plain.append(text)
        start = line[0][1]
        synced.append(f"[{int(start // 60):02d}:{start % 60:05.2f}] {text}")
    return {"track_name": info["title"], "artist_name": info["artist"], "plain_lyrics": "\n".join(plain),
            "synced_lyrics": "\n".join(synced), "duration": LENGTH_S, "instrumental": False}


def aligned_words(clip):
    """The words the forced alignment finds for the synced lyrics (align_lyrics_to_audio)."""
    words = []
    for line in CLIPS[clip]["lines"]:
        line_words = _words(line)
        for k, (w, s, e) in enumerate(line_words):
            words.append({"word": w, "start": s, "end": e, "backing": False, "line_end": k == len(line_words) - 1})
    return words


def word_starts(clip):
    """The word starts the phoneme model hears earlier (phoneme_word_starts.earlier_starts)."""
    return {str(index): {"word": word, "start": start} for index, (word, start) in WORD_STARTS[clip].items()}


def stored_results(clip):
    """What is stored of the clip: name -> data."""
    return {"transcription": transcription(clip), "pitch": pitch_track(clip), "lyrics": lyrics(clip),
            "aligned_words": aligned_words(clip), "word_starts": word_starts(clip)}


def write_fixtures():
    for clip in CLIPS:
        for name, data in stored_results(clip).items():
            with open(os.path.join(FOLDER, f"{clip}_{name}.json"), "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=None if name == "pitch" else 1)
                file.write("\n")


if __name__ == "__main__":
    write_fixtures()
