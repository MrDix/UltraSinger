# Chart Confidence (Experimental)

A conversion always ends with a chart. Whether it is a good one, nobody knows
until someone sings it or opens it in an editor: a live recording, a duet,
dense backing vocals or lyrics of another version can throw the notes off.

With a [segmentation model](segmentation-model.md) and a **chart confidence
model**, UltraSinger rates the chart it just wrote, **without any reference
chart**:

- for the **song**: how much agreement with a hand-made chart to expect, in
  percent, with a traffic light,
- for each **chart line**: how likely the line is a bad one, and the list of
  the doubtful lines.

The chart itself is never changed. The rating is told in the log, written to a
small file next to the chart and noted in the settings info file.

> **No model is shipped.** A chart confidence model is trained from charts
> that were generated for songs with a hand-made chart (see
> [Training](#training)). It is derived from a song library: keep it private
> and outside this repository. The training tool refuses to write into the
> repository.

---

## What you get

```
[UltraSinger] Chart confidence: about 84% agreement with a hand-made chart expected - yellow
[UltraSinger] Chart confidence: 3 of 52 lines are doubtful (line number and first words): 7 "first words of", 12 "another line", 40 "and one more"
```

**The song.** The percentage is an estimate of `chart_agreement_pct`, the main
number of the [chart benchmark](chart-benchmark.md): the share of the time a
hand-made chart has pitched notes on which the generated chart has a note
within one semitone of it (octaves ignored). The traffic light sorts it:

| Light | Meaning |
|---|---|
| red | the estimator expects the chart among the worst fifth of all charts |
| yellow | the fifth after that |
| green | the rest |

**The lines.** For every line of the chart (the lines as the TXT breaks them)
the estimator gives the probability that the line is a *bad* one: less than
half of it agrees with a hand-made chart (an F1 below 50 on the same 10 ms
grid and with the same one-semitone rule as the benchmark). A line where the
chart has notes and a hand-made chart would have none counts as bad. Lines
with a probability of 50 % or more are listed as **doubtful**, by their number
in the chart (the first line is 1) and their first words. A line without a
pitched note (freestyle or rap notes only) is not rated.

**The file next to the chart**, `<song> [Confidence].json`:

```json
{
 "schema": 1,
 "chart": "Artist - Title.txt",
 "agreement_pct": 84.3,
 "light": "yellow",
 "thresholds": {"red_at_most": 81.07, "yellow_at_most": 84.95, "doubtful_line_from": 0.5},
 "lines_rated": 52,
 "lines_doubtful": 3,
 "lines": [
  {"line": 1, "start_beat": 0, "start_s": 12.48, "end_s": 15.9, "risk": 0.0312, "doubtful": false, "text": "first words of the"},
  {"line": 2, "start_beat": 96, "start_s": 17.02, "end_s": 20.4, "risk": null, "doubtful": false, "text": "spoken words"}
 ],
 "model": {"feature_schema": 1, "trained_on": "2026-01-01", "songs": 900, "lines": 48000}
}
```

| Field | Meaning |
|---|---|
| `schema` | Version of this file format (1) |
| `agreement_pct`, `light` | The estimate for the song |
| `thresholds` | The limits of the model in use: red and yellow up to these percentages, a line doubtful from this probability |
| `lines[].line` | Number of the line in the chart, from 1 |
| `lines[].start_beat` | Start beat of the line's first note, as in the TXT |
| `lines[].start_s`, `end_s` | Start of its first and end of its last note in seconds of the audio |
| `lines[].risk` | Probability (0 to 1) that the line is a bad one; `null` for a line that is not rated |
| `lines[].doubtful` | Whether the line is listed as doubtful |
| `lines[].text` | The first words of the line |
| `model` | The feature version the model was made for, and when and from how much data it was trained |

The settings info file (`--write_settings_info`) has the line
`Chart confidence: 84% agreement with a hand-made chart expected (yellow), 3 of 52 lines doubtful (chart_confidence.npz)`,
or the reason why there is no estimate.

---

## Using it

```commandline
uv run python src/UltraSinger.py -i "song.mp3" --segmentation_model "D:\Models\segmentation.pt" ^
    --chart_confidence_model "D:\Models\chart_confidence.npz"
```

With a model repository (`--segmentation_model_repo`, see the section on
repositories in [segmentation-model.md](segmentation-model.md))
the model can come from it as well: put the file into the root of the
repository as `chart_confidence.npz`. Without a local
`--chart_confidence_model` file it is downloaded from there with the same
access token, cached, and only kept when it arrived complete and loads as a
chart confidence model. A repository that has no such file is no error;
that answer is remembered for an hour (for the same access token), so the
repository is not asked on every conversion. A file put there later is
found at the latest an hour after.

```commandline
uv run python src/UltraSinger.py -i "song.mp3" --segmentation_model_repo owner/models-repo
```

| Option | GUI (Settings → Experimental Features) | Default | Description |
|---|---|---|---|
| `--chart_confidence_model <file>` | Chart Confidence Model | | The trained model file (`.npz`); empty: `chart_confidence.npz` of the model repository, if one is set |
| `--disable_chart_confidence` | Chart Confidence (off) | on | Do not rate the chart |

Both are also in the settings of a single song in the GUI.

**When there is no estimate.** The step is on by default and says in one line
why it did nothing:

- there is no model (no file is set and the repository has none),
- the notes are not from a segmentation model (none is set, or its step failed
  and the conversion kept the notes it had),
- the notes were refit to the games' pitch detection (`--ptakf_refit`, which
  the `score` chart style switches on): the estimator is trained on the notes
  of the segmentation model as the default chart style makes them,
- the pitch detection is not SwiftF0 (`--pitcher fcpe`): its pitch track has
  other frames,
- the model file was made for other features than this version computes
  (train a new one).

Without any segmentation model and without a chart confidence model, the step
says nothing at all. Whatever happens inside it, the conversion goes on: an
error is told as a warning, and the chart is the one that was written before
the step ran.

---

## How it works

The estimator sees four kinds of things, all from the conversion itself:

| Features | Examples |
|---|---|
| The notes of the chart | Number, lengths and density of the notes, gaps, the share of freestyle notes, the size of the melody's steps |
| The pitch track of the vocal | How confident the pitch detection is inside and outside the notes, how far the sung pitch is from the charted one, sung octaves beside the charted one, loudness |
| What the segmentation model saw | How sure it was that a note is sung where the chart has one, how clear the note starts are, how much singing it saw outside all notes |
| What the conversion knows about its work | The game score of the vocal on the chart, the share of notes with a well-tracked pitch, how many lyrics lines the transcription confirmed, how many words the alignment placed, how many pitches the refinement changed |

There are 80 features for the song and 59 for a line; a line is rated from
its own features together with the song's. The words of the transcription
are not among the features: measured, they added nothing.

Two small estimators share one model file:

- **Lines:** gradient-boosted trees give the probability that a line is bad.
- **Song:** the mean of a ridge regression and of gradient-boosted trees
  gives the expected agreement.

The model file holds the trees and the regression as plain arrays of numbers
(a numpy `.npz` archive, read without pickle): loading it never runs code,
and rating a chart needs nothing but numpy and takes a fraction of a second.
The file also names the features it was trained on. A file made for other
features is refused, so a model never rates a chart from numbers it does not
know.

The thresholds come with the model: they are set from predictions for charts
the estimator had not seen during its cross validation (see below), not from
a benchmark.

---

## How good is it

Numbers of the model the developers use, trained on 896 generated charts
(48 504 rated lines). Every chart was generated for a song that the
segmentation model in use had never seen, and every number below is for
charts the estimator itself had not seen (five-fold cross validation, the
folds being those of the segmentation models).

| | Cross validation (896 charts) | Benchmark run (96 charts of other songs) |
|---|---|---|
| Songs: telling the worst fifth from the rest (AUC) | 0.86 | 0.87 |
| Songs: mean error of the expected agreement | 4.3 points | 4.0 points |
| Red songs that really are among the worst fifth | 62 % | 12 of 15 |
| Worst-fifth songs that are shown as red | 61 % | 12 of 20 |
| Yellow / green songs among the worst fifth | 22 % / 6 % | 5 of 26 / 3 of 55 |
| Lines: telling bad lines from good ones (AUC) | 0.91 | 0.91 |
| Lines listed as doubtful | 7.3 % | 6.3 % |
| Doubtful lines that really are bad | 67 % | 59 % |
| Bad lines that are listed as doubtful | 43 % | 45 % |

The second column is a full benchmark run with the estimator on: the
conversions wrote their own `[Confidence].json` files, which were compared
with the hand-made charts afterwards.

About one line in nine to twelve is bad (11 % in the cross validation, 8 %
in the benchmark run).

Read these numbers with their limits:

- The estimate for a song is off by four points on average. Around the
  thresholds the light is a coin toss; the percentage says more than the
  colour.
- With only 20 bad songs among the 96, the numbers of the second column are
  rough.
- The training songs are sung in languages written with spaces between
  words. For languages without them (Chinese, Japanese) some of the
  conversion's own numbers, such as the share of aligned lyrics words, are
  counted on another scale (the share of aligned words is capped at 1 for
  that reason), and the estimate is less reliable: do not trust its colour
  for such songs.
- The estimator knows the charts of one segmentation model family, one
  library and the default settings. Other models, other kinds of music or
  other settings can shift its numbers. It says nothing about the lyrics.
- Without the game score (`ultrastar-score` not installed) the estimator
  still runs, with less to go on.

It is a pointer where to look first, not a verdict.

---

## Training

```commandline
uv run python tools/train_chart_confidence.py --songs songs.npz --lines lines.npz --out "D:\Models\chart_confidence.npz"
```

The tool takes two tables of features and targets, measures the estimator by
cross validation, derives the thresholds, trains on everything and writes the
model file. It needs scikit-learn (installed with UltraSinger), no audio and
no GPU, and takes about half a minute for 900 songs. It prints what the cross
validation showed, and stops when the exported model does not predict what
scikit-learn predicts (to six decimal places, checked on every training row).

**The tables** are numpy `.npz` files:

| Table | Arrays |
|---|---|
| songs | `X` (songs × features), `names` (the feature names), `id`, `fold`, `chart_agreement_pct`; optional `my_recall` |
| lines | `X`, `names`, `id` (the song of the line), `f1` |

- The features are those of `modules/Confidence/features.py`
  (`SONG_FEATURES`, and for a line the names without the `sc_` prefix). The
  columns are found by their names; columns the tool does not know are
  ignored, a missing feature stops the training.
- `chart_agreement_pct` is the number `tools/chart_benchmark.py evaluate`
  reports for the generated chart against the hand-made one.
- `f1` is the F1 of a line against the hand-made chart, in percent: in the
  line's time window (its notes and 150 ms around them, at most to the middle
  of the gap to the next line), on the 10 ms grid and with the one-semitone
  rule of `chart_metrics` in `tools/chart_benchmark.py`. A line with notes
  where the hand-made chart has none has an F1 of 0. NaN marks a line
  without a pitched note; it is not trained on.
- `fold` groups the songs for the cross validation; the lines of a song are
  in its group.
- `my_recall`, when present, is `chart_agreement_pct` measured again while
  the table was built. A song where the two differ by more than
  `--max-target-mismatch` (1 point) is left out: its hand-made chart did not
  line up with the audio the same way both times.

**In the GUI**, **Train...** next to the Chart Confidence Model field
(Settings → Experimental Features) does not train: it explains this section in
short, with the command line. The app cannot make the two tables, so it offers
no training of this model; the model meant for everyone is
`chart_confidence.npz` of the model repository, used when the field is empty.

**The charts to learn from.** A generated chart must come from a conversion
whose segmentation model never saw the song, or the estimator learns what the
chart of a known song looks like and is far too confident on new ones: train
several segmentation models, each without a part of the library, and convert
every song with a model that did not have it. The features have to be the
ones the conversion computes for that chart. No tool builds the tables yet:
the developers' tables were put together by scripts outside this repository.

**The thresholds** are set from the cross-validated predictions:

- *red*: the 20th percentile of the predicted agreements (`--worst-share`),
  so one fifth of the training songs is red,
- *yellow*: the 40th percentile (`--yellow-share`),
- *doubtful line*: a probability of 0.5 (`--line-flag`); the probabilities
  are close to calibrated (a mean of 10.4 % where 11.3 % of the lines are
  bad).

| Option | Default | Description |
|---|---|---|
| `--songs`, `--lines` | | The two tables |
| `--out` | | The model file to write (outside the repository) |
| `--max-target-mismatch` | 1.0 | Leave out songs whose target differs by more than this from `my_recall` (negative: keep all) |
| `--worst-share` | 0.2 | Share of the songs shown as red |
| `--yellow-share` | 0.4 | Share of the songs up to which a song is shown as yellow |
| `--line-flag` | 0.5 | Probability from which a line is doubtful |
| `--min-songs` | 100 | Refuse to train on fewer songs |
