# Chart regression fixtures

For `pytest/test_chart_regression.py`: the charts UltraSinger writes must stay
the same, byte for byte, through changes that are not meant to change them
(refactors, tidying up).

- `chart_clips.py` makes two synthetic clips of sine tones (English and German,
  about 10 s) and what the slow model stages would find in them. The clips and
  their lyrics are made up for this test: no licence applies. No audio is
  stored; the test writes the clips.
- `<clip>_transcription.json`, `<clip>_pitch.json`, `<clip>_lyrics.json`,
  `<clip>_aligned_words.json`, `<clip>_word_starts.json`: those results, stored. Rewrite them with
  `python pytest/fixtures/chart_regression/chart_clips.py` after a change to `chart_clips.py`.
- `expected/<case>/`: the files `run()` wrote for each case (chart, MIDI, info
  file), compared byte for byte (the text files with Unix line ends).
  The info file names the time, the test's work folder and the PyTorch build of
  the computer: they are written as `<time>`, `<work>` and `<build>`.

The model stages are replaced by stored results, so no model is loaded, and
nothing goes over the network: the test fails when a run tries to.

The cases only cover the path without a note segmentation model (the user's own,
a repository's or the downloadable one): what works on the notes of such a
model, as the pitch context and the chart confidence, does nothing in them.

A change that is meant to change charts rewrites `expected/`:

```
UPDATE_CHART_FIXTURES=1 uv run --extra scoring pytest --import-mode=append pytest/test_chart_regression.py
```

and the diff of `expected/` goes into the pull request, so the review sees what
changed in the charts. The version in the chart header is fixed in the test.
The refinement needs the `scoring` extra: without it some charts come out
differently, so the test skips them, and rewriting them stops with an error
before anything is deleted.

The info file also holds defaults of the settings (models, thresholds): a change
of a default that is written there shows up as a change of
`expected/en_other_outputs`, on purpose. Not covered are the settings that the
test sets itself (as `check_synced_lyrics`) and those that the info file leaves
out (as `ptakf_refit_min_note_ms` while the refit is off).
The hyphenation dictionaries are not used (pyhyphen downloads them into the
user's folder): `syllable_table` in `chart_clips.py` stands in for them.
