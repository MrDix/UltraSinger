# Word alignment for singing

UltraSinger knows the lyrics of most songs from a lyrics database, and gets the
time of each word by aligning the letters with the vocal. The model that does
this was trained on read speech. Singers hold vowels, slur words together and
swallow consonants, and the model then puts words in the wrong place.

A *singing aligner* is that same model, trained further on the words of
hand-made charts. It replaces the default model wherever words are aligned:
the lyrics, and the words of the transcription. The words themselves do not
change, only their times.

## Results

Measured on 100 benchmark songs with a hand-made chart, none of them in the
training data. The whole conversion was run twice, with nothing changed but
the alignment model:

| Average over the songs | Default model | Singing aligner |
|---|---|---|
| Word starts within 0.1 s of the chart | 85.3 % | 88.2 % |
| Word starts within 0.25 s of the chart | 92.9 % | 95.3 % |
| Words more than 1 s off | 2.4 % | 1.1 % |
| Line starts within 0.5 s of the chart | 83.0 % | 84.0 % |
| Syllables with a note of their own | 83.6 % | 85.8 % |
| Chart agreement (pitch and time of the notes) | 82.0 % | 82.2 % |

Word starts within 0.1 s, by kind of song:

| Songs | Default model | Singing aligner |
|---|---|---|
| English (72) | 85.2 % | 88.1 % |
| German (14) | 83.0 % | 87.8 % |
| Other languages (14, no model) | 88.6 % | 88.6 % |
| Harsh vocals (15) | 79.1 % | 84.6 % |
| Many notes per syllable (20) | 85.3 % | 88.2 % |

69 songs got better by more than half a point and 8 worse (by 2.3 points at
most). The limits: 14 German songs are few, and one of them, which the default
model misplaced completely, accounts for part of the German gain (without it:
87.2 % to 91.0 %). Notes and their pitches hardly change, because a
segmentation model places them. French, Spanish and Italian can be trained but
were not measured.

## Use it

No model is shipped. Name the folder with the files, or one file:

```commandline
uv run python src/UltraSinger.py -i "song.mp3" --singing_aligner_model D:/Models
```

* The files are found by their names: `singing_aligner_en.npz`,
  `singing_aligner_de.npz`, `singing_aligner_fr.npz`, `singing_aligner_es.npz`
  and `singing_aligner_it.npz`.
* For a language without a file there, the file of that name in the root of the
  model repository is used, if one is set (`--segmentation_model_repo`, see
  [segmentation-model.md](segmentation-model.md)). It is cached and only
  downloaded again when it changed.
* Without a file for the language of the song the default model is used, as
  before, and nothing is said. A file or folder that was set but cannot be used
  is a warning, and the conversion goes on with the default model.
* The file is read once per conversion: all words are aligned with the same model,
  also when the file is replaced meanwhile.
* `--whisper_align_model` names an alignment model of your own; the singing
  aligner is not used then.
* `--disable_singing_aligner` always uses the default model.
* It runs on the CPU as well and takes no more time or memory than the default
  model, which is still downloaded: the file holds only the changes to it.
* A cached transcription whose words were aligned with another model file is
  made again. One whose words the default model aligned, because the file did not
  fit it, is kept as such. A cached file that cannot be read is made again as well.

GUI: Settings, Transcription, "Singing Aligner" (on or off) and "Singing Aligner
Models" (the folder). The settings info file (`--write_settings_info`) names the
model that was used, also when the words come from a cached transcription.

## Train your own

The training uses the work folder of the segmentation model training (see
[segmentation-model.md](segmentation-model.md)): the list of the songs, and how
far each chart is shifted against its audio.

```commandline
uv run python tools/train_segmentation.py extract D:/Songs D:/SegTrain
uv run python tools/train_singing_aligner.py D:/SegTrain --language en --out D:/Models
```

In the GUI: Settings, "Train..." next to "Singing Aligner Models". The folder of the
finished model is set there, unless that would change the model of another language
(the new folder lacks the file that is used now, or has another one; with a model
repository set, a damaged file counts as well, because the one of the repository would
take its place). The setting stays
as it is then, and the training window says so: put the files you want for all languages
in one folder and choose that one.

1. The songs of the language are chosen by the words of their charts. Charts
   that UltraSinger made, and charts that do not fit their vocal, are left out.
   At least 100 songs must remain (`--min-songs`).
2. The vocals of these songs are separated and stored in the folder `vocals` of
   the work folder (about 20-40 s on a GPU and 4 MB per song). This happens once;
   an interrupted run goes on where it stopped. A stored vocal that is damaged, or
   made from another audio file than the song has now, is made again (the file
   `vocals/.sources.json` notes the content of both, as hashes). A song whose
   audio has another length than in the extraction is left out with a message: delete
   its file in the folder `data` and run the extraction again. Do the same when you
   replace an audio file by another recording of the same length: the tool cannot see
   that the chart was shifted for the old one.
3. The model is trained: 1000 to 4000 steps by the number of songs, about 5 to
   15 minutes on a GPU with 12 GB (`--steps`; use a smaller `--batch-size` when
   the memory is not enough).
4. 5 % of the songs are not trained on. The share of their words that start
   within 0.1 s of the chart is printed before and after the training, measured
   with the file as a conversion loads it. A model that is no better is not
   written.
5. If there is already a model for the language at `--out`, it is measured on
   the same held-out songs, and only replaced by a model that is better than it
   as well. The existing model may have been trained on some of these songs (with
   another library, seed or list of excluded songs), which favours it: when in
   doubt, write the new model to another folder and compare both with the chart
   benchmark. An existing file that is damaged is replaced; one that cannot be
   read, or that is the model of another language, stops the tool before the
   training. The exit code is 3 when the existing model was kept.

One run at a time trains the same model: a second one with the same `--out` and
language stops at once. Runs with different `--out` folders may share a work
folder: while one separates vocals, the others wait and then use them. Do not
replace audio files of the songs, or run the extraction, while a training uses the
work folder: a training reads the vocals until its end, and another run would
exchange those of the replaced songs under it. The small
files `.singing_aligner_<language>.npz.lock` and `vocals/.vocals.lock` stay in the
folders for that. Both folders must be on a disk that supports file locks; the tool
refuses others.

| Option | Meaning |
|---|---|
| `--language` | `en`, `de`, `fr`, `es` or `it` |
| `--out` | folder (or `.npz` file) to write the model to, outside this repository |
| `--exclude` | songs to leave out: names of the work folder, or JSON files that list names |
| `--steps`, `--batch-size` | length of the training and examples per step (8) |
| `--val-fraction`, `--seed` | share of the held-out songs (0.05), and which they are |
| `--min-songs` | refuse to train on fewer songs (100) |
| `--cpu` | train on the CPU (very slow) |

Leave the songs of a chart benchmark out of the extraction
(`tools/train_segmentation.py extract --exclude songs.json`), or the benchmark
result means nothing.

### How it is trained

The examples are groups of whole chart lines, 14 s at most. The model learns to
write their letters in order (CTC). A letter costs a penalty further than 0.15 s
from the time its word has in the chart, so that the model also learns where the
word is, not only that it is there. The first layers, which turn the sound into
features, stay as they are.

### Rights

The model file is derived from your song library: keep it to yourself. It is
also derived from the default model of the language. The one for English is under
the MIT licence. Those for German, French, Spanish and Italian are under
CC BY-NC 4.0: not for commercial use, and neither is a model trained from them.
