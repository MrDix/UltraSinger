# Downloadable Note Model (Experimental)

UltraSinger ships no model for the notes. You can train a
[segmentation model](segmentation-model.md) on your own library, or download one that others
trained: **SheetSage2**, which listens to a whole song and writes down its vocal melody.

| Part | Authors | What it is | Licence |
|---|---|---|---|
| [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) | m-a-p (Multimodal Art Projection) | writes down the melody | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [MERT-v2-FullSong (MERT2)](https://huggingface.co/m-a-p/MERT-v2-FullSong) | m-a-p (Multimodal Art Projection) | the music encoder it listens with | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

Neither is part of UltraSinger. The licence allows non-commercial use and asks for the
attribution to be kept when the models are shared. UltraSinger asks you to agree to it before
the first download, and neither downloads nor uses the models without that. The files come
unchanged from the authors' pages.

## Download

GUI: Settings → "Note Models" → **Manage...** → **Download...** The window shows both parts and
the licence; the download starts after you ticked the box. It can be stopped and goes on later
where it stopped, and it goes on while the window is closed.

Command line:

```commandline
--download_note_model
--download_note_model --accept_note_model_license "CC BY-NC 4.0"
--remove_note_model
```

The first line only shows what there is to agree to (unless you have agreed already). The
download has 2.8 GB. The files lie in `%LOCALAPPDATA%\UltraSinger\models\downloadable` on Windows
and in `~/.cache/ultrasinger/models/downloadable` elsewhere (below `$XDG_CACHE_HOME`, when that is
set); your consent is in `~/.ultrasinger/model_consents.json`. **Delete** (`--remove_note_model`)
removes the files.

A conversion never downloads the model, and an imported queue file cannot make it: such a file
may only switch the note models and the second opinion off.

## What it is used for

**The notes** (`--note_model`, GUI: "Notes From"). `auto`, the default, takes the first of these
that is there:

1. your own model file (`--segmentation_model`),
2. the model of your repository (`--segmentation_model_repo`),
3. SheetSage2, once it is downloaded,
4. none: the notes made without a model, from the word timing (or with `--pitch_notes`, from the pitch).

`own`, `repository`, `sheetsage2` and `none` choose one of them. When it is not set or not
downloaded, the conversion says so and goes on as with `auto`. A model that is set but cannot be
loaded (a repository without one, a damaged file) is not replaced by another: the conversion keeps
the notes it has. The lyrics are placed onto SheetSage2's notes as onto
those of a segmentation model. SheetSage2 already writes the pitches of a chart, so the
[pitch context](pitch-context-model.md) step does not run on its notes, and the
[chart confidence](chart-confidence.md) is not estimated: its estimator knows the notes of a
segmentation model only.

**A second opinion on the pitch** (off with `--disable_second_pitch`, GUI: "Second Opinion on
Pitch"). With a segmentation model, the notes stay and each one takes the pitch that SheetSage2's
melody has there. The step runs after the pitch context step:

- The melody must cover at least 40 % of a note to judge it; where it has several pitches there, the
  longest one counts.
- A note stays in its octave: it goes to the octave of the melody's pitch that is nearest to the pitch
  it has after the pitch context step, so it moves by at most six semitones.
- Where the melody confirms the pitch a note had before the pitch context step, the note returns
  to it.
- When less than half of the note time agrees with the melody (within one semitone, in any octave),
  no note is changed: SheetSage2 then probably followed something else than the singer.
- Freestyle notes are never touched. The step does not run after the ptAKF refit (`--ptakf_refit`,
  chart style "score"), whose pitches are meant to be the ones the games hear.

## What it gives

Measured on 100 songs with hand-made charts that the segmentation model was not trained on, as
the share of the charted time:

| | exactly on the pitch | within one semitone |
|---|---|---|
| Notes from the word timing | 53.5 % | 65.7 % |
| Notes from SheetSage2 | 75.3 % | 83.1 % |
| Own segmentation model (with pitch context) | 70.9 % | 82.0 % |
| Own segmentation model, with the second opinion | 80.4 % | 83.3 % |

Whether SheetSage2 was trained on some of these songs is not known; the figures may be somewhat too good.

## How it runs

- It hears the whole song, the sum of the two separated stems, so it needs the vocal separation.
- It runs on the GPU when about 4 GB of its memory are free, else on the CPU, also when the memory runs
  out on the way. On a current GPU it takes about half a minute per song, on a CPU one to two minutes.
- The notes are kept in the cache folder of the song, by the content of the stems and the revision of the
  model.
- When anything goes wrong, also when the model crashes, the conversion says so and goes on with the notes it has.
- The settings info file (`--write_settings_info`) tells what the model did and names its authors
  when it had a part in the notes.

## What runs on your computer

SheetSage2 comes with its own Python code, which is part of the download and not of this
repository. To keep anything unexpected from running:

- Every file of the download is listed in `src/modules/note_models/entry.py` with the revision of its
  repository, its size and its SHA-256. A file that differs is refused and deleted while downloading.
- Before every use, all files are checked against that list again. The Python code is run from exactly the
  bytes that were checked, without a copy in any other folder.
- The model runs in a process of its own, with the model libraries switched to offline, which ends with
  the conversion. Of the environment variables, it only gets those on a fixed list of names and beginnings of
  names (`ENVIRONMENT` and `ENVIRONMENT_PREFIXES` in `src/modules/note_models/melody.py`): what the system,
  Python, the GPU and the math libraries need. Any other variable is left out, among them the access tokens
  and API keys that the GUI hands to the conversion, and so is one on the list whose name looks like a
  secret (such as `..._TOKEN` or `..._KEY`).
- **This is no sandbox.** The code still runs with your rights: it could read your files (also those in
  which programs keep passwords) and use the network. What protects you is that only the listed files run.
- The weights and the configuration are checked in the same way before they are loaded, and hold no
  code: the weights are safetensors files (numbers only), the configuration is JSON (names and numbers).
- A newer version of the model is not picked up by itself; it takes a new version of UltraSinger, whose
  list names it.

## A note for developers: the position table

The encoder computes a table of rotary positions. The published notes are only reached when that
table is computed in bfloat16, as mixed precision on an NVIDIA GPU happens to do it. In full precision (on
a CPU, or with the later version of the encoder's code) the model runs without any error, but its
notes agreed with the others for only 53 % of the time. UltraSinger therefore computes the table itself, in
bfloat16 and always on the CPU, for every device (`position_table` in
`src/modules/note_models/sheetsage2.py`), and uses the encoder code that comes with SheetSage2.
