# Model-Based Note Segmentation (Experimental)

By default UltraSinger builds notes from the **word timing** of the lyrics: every
word (or syllable) becomes a note, which is then split where the pitch changes.
Where words are mistimed, missing or not sung as written, the notes end up in the
wrong place.

Without a model of your own you can download one that others trained, see
[downloadable note model](note-models.md).

With `--segmentation_model`, a small neural network looks at the **separated
vocal** instead and predicts, frame by frame (16 ms):

* whether a note is sung here, a freestyle/spoken passage, or nothing to chart,
* where a new note starts — also between notes that follow each other without a gap.

The note pitch comes from the pitch tracker (SwiftF0) over each predicted note:
the 60th percentile of its confident frames, a little above their median,
because sung notes sag below their written pitch (scoops into the note, a
falling end, vibrato). The lyrics from the usual sources (synced lyrics or
Whisper, with forced alignment) are split into syllables and placed onto the
predicted notes in order of time; a syllable held over several notes gets `~`
continuations, or, when it is spoken with several syllables that the
hyphenation did not split ("only", "baby"), these syllables on its notes. A hyphen chain such as `ooh-ooh-oh` is sung piece by piece
(`ooh-` `ooh-` `oh`). Syllables that get no note of their own join the note
before or after them, in their order and never across the start of a line.
Before the placement, a word that the alignment starts at a time at which no
predicted note begins starts where the transcription heard it, when a note
begins there (`--disable_heard_word_starts` turns this off).
Lines without a predicted note, such as those after the last one, are left
out; they are mostly lyrics that the recording does not sing.

> **No model is shipped.** You train your own on your UltraStar song library.
> The model and the extracted training data are derived from your library —
> keep them private and outside this repository. The training tool refuses to
> write into the repository.

---

## Quick start

```commandline
# 1) Extract training examples: separates the vocals of every song and stores
#    pitch, spectrogram and the chart's notes (GPU recommended, ~20-40 s per song)
uv run python tools/train_segmentation.py extract "D:\Karaoke\Songs" "D:\SegTrain"

# 2) Train (GPU: about 30 minutes for ~1000 songs) and tune the decoding thresholds
uv run python tools/train_segmentation.py train "D:\SegTrain" --out "D:\SegTrain\segmentation.pt"

# 3) Use it
uv run python src/UltraSinger.py -i "Artist - Title.mp4" --segmentation_model "D:\SegTrain\segmentation.pt"
```

`extract` is resumable — run it again to continue after an interruption. Use
`--limit N` for a quick test with the first N songs.

In the GUI: Settings → Experimental Features → **Segmentation Model**.

### Training in the GUI

**Train...** next to the Segmentation Model field (Settings → Experimental Features)
opens the window **Train Segmentation Model**, which runs the same two steps: choose the song library, a work
folder for the extracted data (outside the UltraSinger folder), optionally a `songs.json`
of songs to exclude (e.g. a chart benchmark sample) and where to save the model, then
**Start Training**. The window shows the extraction and training progress and the log;
**Stop Training** stops it, and starting again continues the extraction where it stopped.
You can close the window while the training runs — it continues in the background, and
the button reads **Training...** until it has finished. When the model is ready, it is
set as Segmentation Model in the settings automatically.

**Train...** next to the Pitch Context Model field opens a window of its own that trains a
[pitch context model](pitch-context-model.md) from the training data this window has
extracted to the work folder (no GPU, a few minutes) and sets it as Pitch Context Model in
the settings. Both windows share the Work Folder and Exclude Songs. Only one training runs
at a time: while one runs, the other window says so and does not start.

### Using a model from a GitHub repository

To use the same model on several computers, put it into a GitHub repository —
a **private** one, since it is derived from your library — and let UltraSinger
download it:

```commandline
uv run python src/UltraSinger.py -i "Artist - Title.mp4" --segmentation_model_repo owner/models-repo
```

* `--segmentation_model_repo owner/repo` uses the file `segmentation.pt` in the
  repository root; `owner/repo/path/to/model.pt` picks another file. Examples:
  `my-account/my-models` or `my-account/my-models/models/v2.pt`. The address of
  the repository or the file as the browser shows it on github.com works as well
  (`https://github.com/my-account/my-models/blob/main/models/v2.pt`; the branch
  in it is ignored, the file always comes from the default branch). A raw
  download link does not work.
* A private repository needs a GitHub access token with read access to the
  repository's contents (for a fine-grained token: *Contents: Read-only* on that
  repository). Set it as the `ULTRASINGER_MODEL_TOKEN` environment variable;
  `--segmentation_model_token <token>` works as well, but command-line arguments
  are visible to other local processes. Public repositories need no token.
* The model is cached per user (`%LOCALAPPDATA%\UltraSinger\models` on Windows,
  `~/.cache/ultrasinger/models` elsewhere) and only downloaded again when the
  file in the repository changed. Without network access the cached copy is used.
  A download is only kept when it arrived complete (its size and SHA match the
  file in the repository) and loads as a model; a cached copy that no longer
  matches is downloaded again.
* A local `--segmentation_model` file takes precedence.

In the GUI: **Model Repository** and **Repository Token** below Segmentation
Model. The token is kept in the system keyring, not in the settings file, and is
passed to the conversion through its environment, not its command line.

### What else the repository can hold

The same repository serves the pitch context model
([pitch-context-model.md](pitch-context-model.md)), the chart confidence model
([chart-confidence.md](chart-confidence.md)) and plugins. Its layout:

```
segmentation.pt                  the segmentation model
pitch_context.npz                the pitch context model
chart_confidence.npz             the chart confidence model
singing_aligner_en.npz           the word alignment model for singing in English (one per language)
plugins/my_source.lyrics.py      a plugin: a lyrics source
plugins/my_source/words.json     a file a plugin ships for itself
```

* `pitch_context.npz` in the repository root is used for `--pitch_context`
  when no local `--pitch_context_model` file is set. It is downloaded with the
  same token, cached and checked like the segmentation model, and only kept
  when it loads as a pitch context model.
  `--pitch_context_model_repo owner/repo/path/to/model.npz` picks another file.
* `chart_confidence.npz` in the repository root is used to rate the finished
  chart when no local `--chart_confidence_model` file is set (the rating is on
  by default, `--disable_chart_confidence` switches it off). It is downloaded,
  cached and checked the same way and only kept when it loads as a chart
  confidence model. A repository without the file is no error: the conversion
  says in one line that there is no model.
* `singing_aligner_<language>.npz` in the repository root is used to align the
  words of songs in that language when the local `--singing_aligner_model` has
  no file for it (see [singing-aligner.md](singing-aligner.md)). A repository
  without the file is no error.
* The folder `plugins` holds the plugins of all kinds side by side. The kind of
  a plugin is the ending of its file name:

  | File name in `plugins/` | Kind of plugin | Used as |
  |---|---|---|
  | `<name>.lyrics.py` | Lyrics source | A Python file with `find_lyrics(artist, title, duration)`, asked like the files of the local lyrics sources folder |

  Only the files directly in `plugins` are plugins. Its subfolders are
  downloaded with them, so a plugin can read its own files next to itself. A
  file whose ending no kind claims is told and not used (a `README.md` is
  passed over). A plugin whose name starts with `_` is switched off.
* The plugins are only downloaded and loaded with `--repository_plugins` (GUI:
  **Repository Plugins**), which is off by default. The folder is cached per
  user (`%LOCALAPPDATA%\UltraSinger\plugins` on Windows,
  `~/.cache/ultrasinger/plugins` elsewhere) and mirrored as a whole: a file is
  only downloaded when its content changed, each file is checked against its
  SHA, and a file deleted in the repository goes from the cache. Without
  network access the cached copy is used, when its files still have the content
  that was downloaded. A folder with more than 200 files or more than 20 MB is
  not taken. Each conversion loads the plugins from a copy of its own of the
  cached folder (next to it, removed when the conversion ends), so a second
  conversion that updates the cache at the same time does not change the files
  under it.
* Only one conversion at a time changes the cached models and plugins; it holds
  a lock of the operating system for that. On a system where files cannot be
  locked, nothing is cached: models and plugins are downloaded for each
  conversion.

**Plugins are programs that run on your computer with your rights, and everyone
who can write to the repository can change them.** Only switch the plugins on
for a repository that you control, and keep its access token to yourself.

For lyrics sources see "Lyrics Sources of Your Own" in the
[README](../README.md#lyrics-sources-of-your-own).

---

## Which songs make good training data

`extract` uses the same rules as the [chart benchmark](chart-benchmark.md): one
solo `.txt` per folder (no duets), at least 100 pitched notes, and the audio file
it refers to. Each chart is aligned to the sung pitch of the separated vocal; how
well it fits is stored per song, and `train` skips songs below `--min-ref-fit`
(default 0.5). `train` also skips charts that go on after the end of the audio
(notes starting more than a second after it) — a duet flattened into one track
sometimes lists the second voice after the song, so the passages that voice
sings would be labelled "no note"; a chart of a longer version of the song is
skipped as well (it reports how many songs it skipped). Charts with sloppy timing teach the model sloppy timing, so the
model can only be as good as the charts it learns from. Several hundred
well-timed songs are a good start; more data keeps helping.

**Only hand-made charts.** The model learns how charts made by people look. A
folder of songs converted with UltraSinger is no training data: the model would
learn the mistakes of the conversion and make the charts worse. Charts whose
`#CREATOR` names UltraSinger (as every chart it converts does) or carries the
score that UltraSinger appends to it (as a chart it re-pitched with a score does)
are skipped:
`extract` leaves them out and reports how many (when resuming, it removes the
data it extracted for them before), and `train` leaves out their examples in a
work folder extracted before (it finds the charts through the work folder's
`songs.json`). A chart edited by hand after a conversion still names UltraSinger
and is skipped as well. A chart re-pitched without a score leaves no mark, and
charts from other tools are not recognised, so keep them out of the library you
train on. `extract` warns when fewer than 100 songs are left for training. `train` stops with a message when fewer than
100 usable songs are left (`--min-songs`); in the GUI the training window shows
that message.

The model learns the **style** of your charts too — how long held notes are,
whether runs are split into many notes, what is marked as freestyle.

---

## Measuring a model honestly

A model always looks good on the songs it was trained on. Measure it on songs it
has never seen, with the [Chart Benchmark Tool](chart-benchmark.md):

```commandline
# Sample a benchmark set first and exclude it from training
uv run python tools/chart_benchmark.py sample "D:\Karaoke\Songs" "D:\ChartBench" --count 100
uv run python tools/train_segmentation.py extract "D:\Karaoke\Songs" "D:\SegTrain" --exclude "D:\ChartBench\songs.json"
uv run python tools/train_segmentation.py train "D:\SegTrain" --out "D:\SegTrain\segmentation.pt"

# Compare word-based notes (baseline) with the model
uv run python tools/chart_benchmark.py convert "D:\ChartBench" --label baseline
uv run python tools/chart_benchmark.py convert "D:\ChartBench" --label model --args "--segmentation_model D:\SegTrain\segmentation.pt"
uv run python tools/chart_benchmark.py evaluate "D:\ChartBench" --label baseline
uv run python tools/chart_benchmark.py evaluate "D:\ChartBench" --label model
uv run python tools/chart_benchmark.py compare "D:\ChartBench" baseline model
```

---

## Options

`extract LIBRARY WORKDIR`

| Option | Meaning |
|---|---|
| `--exclude FILE ...` | `songs.json` files (e.g. a chart benchmark sample) whose songs are skipped — also when resuming; data already extracted for them is removed (as for charts that UltraSinger made, which are always skipped) |
| `--limit N` | only process the first N songs |

`train WORKDIR --out MODEL.pt`

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 30 | training epochs (the best epoch on the validation songs is kept) |
| `--steps` | 400 | training steps per epoch |
| `--batch-size` | 24 | 10-second windows per step |
| `--val-fraction` | 0.05 | share of songs held out for validation and threshold tuning |
| `--min-ref-fit` | 0.5 | skip songs whose chart fits the vocal worse than this |
| `--min-songs` | 100 | refuse to train on fewer usable songs (at least 4) |
| `--seed` | 42 | random seed (validation split, training order) |
| `--cpu` | off | train on the CPU (much slower) |

The model file contains the network weights and the decoding thresholds tuned
on the validation songs.

---

## Notes

* The model sees the vocal exactly as the pipeline separates it. Train and
  convert with the same separation model (the default is Mel-Band-Roformer).
* If the model file is missing, no vocal separation is available, or the step
  fails, UltraSinger keeps the word-based notes and prints a warning. The
  settings info file shows whether the model was applied.
* Pitch-change splitting, syllable merging, the timing refinement (which
  snaps note starts to audio onsets) and the GAP sweep (which shifts all notes
  together to where the game scores them best) are skipped when the model is
  used, because the model already decides where notes start and end, and more
  precisely than the onset snapping or the shift would.
* Note pitches come from a lead-vocal stem (an extra karaoke separation of the
  vocal stem, cached per song) whenever that stem kept at least 80 % of the
  singing; otherwise from the full vocal stem. This keeps harmonies and backing
  vocals out of the chart. The later steps that compare the note pitches with
  the singing (pitch refinement, ptAKF refit, game score) then use the lead stem
  as well, so they do not pull the pitches back to a louder backing voice; notes
  in which the game's pitch detection finds no tone in the lead stem are checked
  against the full vocal stem.
  `--disable_lead_vocal_pitch` (GUI: Lead Vocal Pitch) skips the extra
  separation.
* The pitch refinement (which moves badly scoring notes to the pitch the game's
  own pitch detection hears) keeps the pitch of model notes that the pitch
  tracker followed through at least half of the note, unless a second pitch
  track measures the corrected pitch too: the full vocal stem for pitches from
  the lead stem, otherwise the lead stem (when it was made). Where the pitch
  tracker is sure, the game's detection is more often the one that is wrong,
  e.g. a fourth or fifth off on a harmonic.
* The notes carry the pitch that was sung. An optional second model, trained
  from the same extracted examples, moves single notes to the pitch a
  hand-made chart would write (`--pitch_context`, `balanced` by default): see
  [pitch-context-model.md](pitch-context-model.md).
