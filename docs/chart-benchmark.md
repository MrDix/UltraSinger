# Chart Benchmark Tool (Experimental)

`tools/chart_benchmark.py` measures how close UltraSinger's generated charts come
to **hand-made reference charts** of the same songs. It answers the question
"did my pipeline change make the charts better?" without anybody having to sing.

Why not just use the game score? The game score only tells how well a voice hits
a chart. A chart that traces every wobble of the extracted vocal scores just as
high as a carefully charted one, yet is far harder to read and sing. Comparing
against reference charts measures what actually matters: are the notes in the
right place, with the right length and pitch, and are the right passages charted
at all?

> **Your data stays yours.** The tool works on your own UltraStar library. All
> samples, converted songs, plots and reports go into a work directory that must
> be **outside** this repository. It contains file names from your library and
> copies of your audio — never commit or share it.

---

## Quick start

```commandline
# 1) Pick a reproducible sample of songs from your library
uv run python tools/chart_benchmark.py sample "D:\Karaoke\Songs" "D:\ChartBench" --count 100

# 2) Convert every sampled song with the current pipeline (uses the GPU, ~1 min per song)
uv run python tools/chart_benchmark.py convert "D:\ChartBench" --label baseline

# 3) Measure the generated charts against the reference charts (+ piano-roll images)
uv run python tools/chart_benchmark.py evaluate "D:\ChartBench" --label baseline --plots

# 4) After a code or settings change: convert + evaluate under a new label, then compare
uv run python tools/chart_benchmark.py convert "D:\ChartBench" --label new --args "--chart_style score"
uv run python tools/chart_benchmark.py evaluate "D:\ChartBench" --label new
uv run python tools/chart_benchmark.py compare "D:\ChartBench" baseline new
```

`convert` is resumable: songs that already have a result are skipped. A song that
takes longer than `--timeout` seconds (default 3600, `0` = no limit) is recorded as
failed and the batch continues. All commands refuse a work directory inside the
repository. By default
only the generated TXT and the cached pitch data are kept per song (a few hundred
KB); pass `--keep-audio` to keep stems, audio and video as well.

---

## Which songs are used

`sample` walks the library and keeps every song folder that has

* exactly one UltraStar `.txt` (solo — duets are skipped),
* at least 100 pitched notes,
* the audio (`#AUDIO`/`#MP3`) or video (`#VIDEO`) file the chart refers to.

The sample is drawn with a fixed `--seed`, so the same library always yields the
same songs. `--prefer-video` converts from the video file when one exists, which
mimics converting a downloaded music video.

Each input file is **copied** into the work directory before conversion, so the
reference chart lying next to the original audio can never influence the result.
The copy is named `Artist - Title` after the chart's `#ARTIST`/`#TITLE`, like a
properly named download, because UltraSinger derives its metadata and lyrics
lookup from the input file name.

Extra UltraSinger arguments are passed with `--args`, e.g.
`--args --syllable_split` or `--args "--chart_style score"`. To forward a name the
benchmark uses itself (such as `--keep-audio` or `--timeout`), write `--args=...`.
On Windows, backslashes in paths are kept as they are
(`--args "--segmentation_model D:\Seg\model.pt"`); put a path with spaces in
single quotes inside the argument (`--args "--segmentation_model 'D:\My Models\model.pt'"`).

The quality of your reference charts matters. `evaluate` aligns each reference
chart to the sung pitch of the separated vocal (it searches a time offset of up
to ±1.2 s) and reports how well the two fit (`ref_fit_pct`). Songs whose
reference fits worse than `--min-ref-fit` (default 50 %) are marked
`unreliable_reference` and left out of the summary — typically charts with bad
timing, a different song version, or a voice the pitch tracker cannot follow.

Some charts are duets flattened into one track that list the second voice
**after** the end of the song (the notes go on for about another song length
after the audio ends). `evaluate` detects this (at least 20 pitched notes and at
least 10 % of the pitched note time starting after the end of the audio), fits
the appended part onto the song on its own and then scores the generated chart
against **either voice**: a frame counts as agreeing when the generated note
matches one of them. A part that fits the vocal worse than `--min-ref-fit` is
dropped instead, as notes after the end of the audio cannot be measured. Such
songs carry `appended_voice` (`folded`/`dropped`), `appended_offset_ms` and
`appended_fit_pct` in the report. The lyrics metrics compare the first voice
only, as a chart has one text track.

---

## Metrics

Each song gets one row; the summary reports the **median** over reliable songs.
Octaves are folded everywhere, as the games ignore the octave when scoring.

| Metric | Meaning |
|---|---|
| `chart_agreement_pct` | **Primary metric.** Share of the reference's pitched note time on which the generated chart also has a note within ±1 semitone. Equals the score a singer who sings the *generated* chart perfectly would get on the reference chart (Medium). Generated notes where the reference has none do not lower it — see the precision. |
| `chart_precision_pct` | Share of the generated pitched note time that agrees with the reference (±1 semitone). Equals the score a singer who sings the *reference* perfectly would get on the generated chart, as the games divide by the chart's own note time. Notes that run past the reference notes, or that chart backing vocals, lower the precision but not the agreement. |
| `chart_f1_pct` | Harmonic mean of agreement and precision — rewards charts that cover the reference *without* padding it. |
| `onset_hit_50_pct` / `onset_hit_100_pct` | Reference note starts that have a generated note start within 50 / 100 ms. |
| `onset_precision_100_pct` | Generated note starts that have a reference note start within 100 ms. Low values mean extra or split notes. |
| `note_count_ratio` | Generated / reference pitched notes (1.0 = same number). |
| `median_note_ms`, `short_notes_pct` | Generated note lengths (short = under 150 ms). |
| `pitch_agree_pct` | Where both charts have a note: pitch within ±1 semitone. |
| `pitch_exact_pct` | The same without tolerance: the same pitch class (octave folded). This is what a singer on the hardest game level needs. |
| `octave_agree_pct` | Where the pitch agrees: share in the same octave as the reference, once the generated chart is moved by the whole number of octaves that fits best (a frame that agrees with several voices fits the octave of each of them). The score ignores octaves, but the games draw them — a low value means notes that jump between octaves on screen. |
| `ref_coverage_pct` | Reference note time covered by any generated note. |
| `extra_time_pct` | Generated note time where the reference has no pitched note (backing vocals, ad-libs, echoes). |
| `freestyle_charted_pct` | Reference freestyle/rap time the generated chart covers with pitched notes. |
| `oracle_pitch_pct` | Pitch accuracy the pitch tracker would reach with the reference's own note boundaries. If this is high while `chart_agreement_pct` is low, the loss is in note segmentation, not in pitch detection. |
| `vocal_hits_ref_pct` / `vocal_hits_gen_pct` | Share of sung frames inside notes that hit the reference / generated chart. Similar values do **not** mean similar chart quality — that is exactly why the game score is not used as the target. |

### Lyrics

The lyrics are compared word by word: syllables are joined into words the way the
games display them, so a different hyphenation is not an error. Case, accents,
apostrophes and punctuation are ignored.

| Metric | Meaning |
|---|---|
| `lyrics_agreement_pct` | **Main lyrics metric.** Share of the reference's sung time (notes with text) on which the generated chart sings the same word — is the text under the right notes? |
| `lyrics_agree_pct` | The same, counted only where both charts have a note. The difference to `lyrics_agreement_pct` is the time the generated chart leaves out. |
| `lyrics_words_found_pct` | Reference words that occur in the generated lyrics, in order (low = transcription errors, a different song version or missing lines). |
| `word_start_100_pct` / `word_start_250_pct` | Found words whose generated start lies within 100 / 250 ms of the reference start. |
| `line_first_early_500_pct` | Of the found words that start a line of the generated chart, those that start more than 500 ms before the same word of the reference. A first word stretched back over the end of the line before shows here. |

### Lines and style

A line is the run of notes between two `-` line breaks of the chart. Repeats and
the style numbers use the reference's first voice only, as the generated chart has a
single voice: a duet's second voice (the lines after a `P2` marker; a duet marker also
ends a line) and a second voice appended after the end of the song (a line that runs
into it is cut where it starts) are left out. Both count as an extra voice, so their
line starts can still match generated line starts.

| Metric | Meaning |
|---|---|
| `repeat_consistency_gen_pct` / `repeat_consistency_ref_pct` | Hand-made charts chart a repeated line (e.g. a chorus) the same way each time. Lines with at least 3 words are grouped by their text (syllables joined into words and normalized like the lyrics, within each line; each chart by its own text); a text that occurs at least twice forms a group. Every pair of occurrences gets a similarity score (see below); a group scores the mean over its pairs and the song the mean over its groups. Empty (`None`) when the chart has no repeated line. |
| `repeat_groups_ref` | Number of such groups in the reference (`repeat_groups_gen` in the per-song rows for the generated chart). |
| `notes_per_word_gen` / `notes_per_word_ref` | Notes (pitched and freestyle) per lyric word, both counted on the same lines (for the reference: its first voice). |
| `line_count_ratio` | Generated / reference lines (1.0 = same number). |
| `median_line_ms_gen` / `median_line_ms_ref` | Median line length, from the first note's start to the last note's end. |
| `line_start_250_pct` / `line_start_500_pct` | Reference line starts (start of the line's first note, after the offset fit) with a generated line start within 250 / 500 ms. A line start of an appended second voice counts too. |
| `line_start_precision_500_pct` | Generated line starts with a reference line start within 500 ms. |
| `tilde_pct_gen` / `tilde_pct_ref` | Share of the pitched notes that are `~` notes (a note whose text starts with `~`: it holds the syllable before it on). |
| `tilde_same_pitch_pct_gen` / `_ref` | Of the `~` notes, those on the pitch of the note before with a rest shorter than 0.3 s: one sung tone cut in two. Hand-made charts hardly ever do this. |
| `tilde_after_rest_pct_gen` / `_ref` | Of the `~` notes, those after a rest of 0.3 s or more: a hold that holds nothing on. |
| `tilde_line_start_pct_gen` / `_ref` | Of the lines, those that begin with a pitched `~` note (freestyle `~` lines, notes without lyrics, do not count). |
| `jumps_10_pct_gen` / `_ref` | Of the neighbouring pitched notes at most 1 s apart, those 10 or more semitones apart (octaves not folded: they show on screen). |

Together with `note_count_ratio` and `median_note_ms`, the style numbers tell a
chart that is done *differently* (longer lines, more notes per word) from one
that is done *wrong*.

The `~` and jump numbers use the first voice of the reference (and the one voice of
the generated chart), like the other style numbers.

**Similarity of two occurrences** (0–100): one line is laid onto the other at the
time shift that pairs the start of one of its first three notes with one of the
other's, and the best of these shifts counts, so a single moved first note does not
misplace the rest of the line. The notes are then paired in order: two starts pair
when they lie within 100 ms (the most pairs, and among those the closest). The
tolerance is the same fixed 100 ms for both charts, as the beat length differs
widely between charts. Each pair scores one third for pairing, one third when the
note lengths differ by no more than 100 ms, and one third when the pitch agrees:
both notes pitched and the same pitch class once the whole line is transposed by
the interval most pairs share (a repeat sung a key higher still counts as the same
pattern), or both unpitched (freestyle). The sum is divided by the note count of
the longer line, so missing, extra or split notes lower the score. Identical
patterns score 100.

Reports are written to `<workdir>/reports/<label>.json` and `<label>.md`
(`evaluate --reports-dir` writes them elsewhere, `compare --reports-dir` reads
them from there). `compare` counts the songs that got better or worse on the
primary metric; `--metric` counts higher and lower values of another one instead,
e.g. `--metric lyrics_agreement_pct`.
Song IDs in reports are anonymous (`song_001`, …); the mapping to library folders
is kept only in `<workdir>/songs.json`.

---

## Piano-roll images

With `--plots`, every song gets game-like images in
`<workdir>/runs/<label>/<song>/plots/`: the reference chart as filled green bars,
the generated chart as red outlines (dotted = freestyle) and the sung pitch of the
separated vocal as black dots, each row showing 12 seconds. Generated notes that
were folded by an octave are labelled `+12`/`-12`.
