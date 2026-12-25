"""Train a word alignment model for singing on your own UltraStar song library.

The lyrics get their times from an alignment model that was trained on speech.
This tool trains it further on the words of existing hand-made charts, so that
it knows held vowels and slurred words. Use the resulting file with
``--singing_aligner_model`` (or in the GUI). One file serves one language. It
holds what the training changed, not the whole model; like everything else
this tool writes it is derived from your library: keep it outside this
repository and do not publish it.

It works on the folder that ``tools/train_segmentation.py extract`` filled
(the songs and how far each chart is shifted against its audio). The vocals
themselves are not kept there: those of the songs in the language are
separated once and stored in ``<workdir>/vocals`` (about 3.5 MB per song).

Workflow::

    # 1. find the songs and their offsets (GPU, ~20-40 s per song; skip it when done before)
    python tools/train_segmentation.py extract D:/Songs D:/SegTrain

    # 2. separate the missing vocals of the English songs, train, and measure on held-out songs
    python tools/train_singing_aligner.py D:/SegTrain --language en --out D:/Models

    # 3. measure it end to end with the chart benchmark (tools/chart_benchmark.py)
    python tools/chart_benchmark.py convert D:/ChartBench --label aligner --args "--singing_aligner_model D:/Models"

The model is only written when it places the words of the held-out songs
better than the model it started from, and better than the model that is
already in its place, if there is one (exit code 3 when that one is kept).
Measured is the written file as a conversion loads it. Charts that UltraSinger
made are skipped. Leave the songs of a chart benchmark out, with ``--exclude`` of the
extraction or of this tool. See docs/singing-aligner.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chart_benchmark as cb  # noqa: E402
from modules.file_lock import LockTimeout, locked_file  # noqa: E402
from modules.Speech_Recognition.singing_aligner import (  # noqa: E402
    BASE_MODELS, apply_changes, file_name, load_changes, model_language, save_changes)
from modules.Speech_Recognition.text_language import detect_text_language  # noqa: E402
from train_pitch_context import excluded_ids  # noqa: E402
from train_segmentation import require_outside_repo  # noqa: E402

SAMPLE_RATE = 16000
HOP, FIELD = 320, 400  # samples per frame of the model, and what its first frame sees
FRAME_S = HOP / SAMPLE_RATE
MIN_TRAINING_SONGS = 100  # fewer songs of the language than this teach the model too little
MIN_REF_FIT = 0.7  # charts that fit the pitch of their vocal worse than this have no reliable times
MIN_WORDS = 40
# One example: the words of consecutive lines
WINDOW_S, MAX_WINDOW_S, MAX_PAUSE_S = 12.0, 14.0, 4.0
# A letter further than this from its word in the chart costs the alignment a penalty
TOLERANCE_S, PENALTY = 0.15, 6.0
LEARNING_RATE = 3e-5
WARMUP_STEPS = 200
HIT_S = 0.1  # a word start counts as right within this
SOURCES_FILE = ".sources.json"  # in the folder of the vocals: the audio each was made from, see state_of_vocal
LOCK_WAIT_S = 7 * 24 * 3600  # for the run that prepares the vocals
REPLACE_TRIES = 40
KEPT_EXISTING = 3  # exit code: the model already in place is better (read by the GUI's training window)

Word = tuple[str, float, float]  # letters, start and end in seconds


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

def letters_of(text: str, dictionary: dict[str, int]) -> str:
    """The letters of a word that the model knows."""
    text = text.lower().replace("\u2019", "'").replace("`", "'")
    return "".join(c for c in text if c in dictionary and c not in "-|")


def chart_lines(txt: str | Path, offset_ms: float, dictionary: dict[str, int]) -> tuple[list[list[Word]], str]:
    """The lines of a chart as words with their times in the audio, and the text of the chart."""
    lines, text = [], []
    for line in cb.load_lines(txt, offset_ms):
        if line.voice:
            continue  # the second voice of a duet overlaps the first
        words, new_word = [], True
        for n in line.notes:
            new_word = cb._add_syllable(words, n.word, n.start_ms, n.end_ms, new_word)
        text += [w[0] for w in words]
        known = [(letters_of(w[0], dictionary), w[1][0][0] / 1000, w[1][-1][1] / 1000) for w in words]
        known = [w for w in known if w[0]]
        if known:
            lines.append(known)
    return lines, " ".join(text)


def windows(lines: list[list[Word]], duration_s: float) -> list[list[Word]]:
    """Groups of consecutive lines, each up to ``MAX_WINDOW_S`` long, within the audio."""
    lines = sorted((l for l in lines if l[0][1] >= 0 and l[-1][2] <= duration_s), key=lambda l: l[0][1])
    out, k = [], 0
    while k < len(lines):
        j = k
        while (j + 1 < len(lines) and lines[j + 1][-1][2] - lines[k][0][1] < WINDOW_S
               and 0 <= lines[j + 1][0][1] - lines[j][-1][2] < MAX_PAUSE_S):
            j += 1
        if lines[j][-1][2] - lines[k][0][1] < MAX_WINDOW_S:
            out.append([w for line in lines[k:j + 1] for w in line])
        k = j + 1
    return out


def training_songs(workdir: Path, language: str, dictionary: dict[str, int], excluded: set[str]) -> list[dict]:
    """The usable songs of the language: ``{"id", "audio", "lines", "duration"}``."""
    songs_path = workdir / "songs.json"
    if not songs_path.is_file():
        raise SystemExit(f"no songs.json in {workdir} - run 'tools/train_segmentation.py extract' first")
    try:
        songs = json.loads(songs_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:  # e.g. an extraction is writing it
        raise SystemExit(f"{songs_path} cannot be read ({e}); is an extraction running?") from e
    generated, _unread = cb.generated_song_ids(songs)
    out, unfit = [], 0
    for song in songs:
        sid = str(song["id"])
        example = workdir / "data" / f"{sid}.npz"
        if sid in excluded or sid in generated or not example.is_file():
            continue
        try:
            with np.load(example) as d:
                fit, offset_ms = float(d["ref_fit"]), float(d["offset_ms"])
                duration = float(d["duration"]) if "duration" in d.files else None
            lines, text = chart_lines(song["txt"], offset_ms, dictionary)
        except Exception as e:  # noqa: BLE001 - one broken song must not stop the run
            print(f"{sid}: left out ({e!r})", flush=True)
            continue
        if sum(map(len, lines)) < MIN_WORDS or detect_text_language(text) != language:
            continue
        if fit < MIN_REF_FIT:
            unfit += 1
            continue
        out.append({"id": sid, "audio": str(song.get("audio") or song["media"]), "lines": lines,
                    "duration": duration})
    if excluded:
        print(f"{len(excluded)} songs to be left out (--exclude)", flush=True)
    if generated:
        print(f"skipped {len(generated)} songs whose chart UltraSinger made", flush=True)
    if unfit:
        print(f"skipped {unfit} songs whose chart does not fit its vocal well enough", flush=True)
    return out


# ---------------------------------------------------------------------------
# Files that several runs may write
# ---------------------------------------------------------------------------

@contextmanager
def lock_in(folder: Path, name: str, busy: str, wait: bool = False):
    """Hold the lock file ``name`` in ``folder`` (made when missing). It is a lock
    of the operating system: gone when this process ends, however it ends. The
    message ``busy`` tells that another run has it, which ends this run, unless
    it is to ``wait``. A folder that cannot be locked ends it as well."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = locked_file(folder / name, 0)
        try:
            lock.__enter__()
        except LockTimeout as e:
            if not wait:
                raise SystemExit(busy) from e
            print(busy, flush=True)
            lock = locked_file(folder / name, LOCK_WAIT_S)
            try:
                lock.__enter__()
            except LockTimeout as still:
                raise SystemExit(f"another run still holds the lock {folder / name}: end it, or start this "
                                 f"one again later") from still
    except OSError as e:
        raise SystemExit(f"the folder {folder} cannot be locked against other runs ({e}): choose a folder "
                         f"that can be written to, on a disk that supports file locks") from e
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def part_of(path: Path) -> Path:
    """A name of this run only for the file in the making that becomes ``path``."""
    return path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")


def remove_left_parts(folder: Path, name_pattern: str) -> None:
    """Remove what killed runs left (see ``part_of``) of the files whose whole
    name matches. Only for the holder of the lock of these files."""
    for left in folder.iterdir():
        if re.fullmatch(rf"(?:{name_pattern})" + r"\.[0-9a-f]{8}\.part", left.name):
            with suppress(OSError):
                left.unlink()


def replace_file(part: Path, target: Path) -> None:
    """``os.replace``, tried for some seconds: on Windows it fails while a
    conversion or a virus scanner reads the target."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(part, target)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.25)


# ---------------------------------------------------------------------------
# Vocals
# ---------------------------------------------------------------------------

def vocal_length(path: Path) -> float | None:
    """The seconds of a stored vocal, None when there is none or it cannot be read
    to its end (each block of the file has a checksum)."""
    import soundfile as sf

    if not path.is_file():
        return None
    try:
        with sf.SoundFile(str(path)) as f:
            frames = sum(len(block) for block in f.blocks(1 << 18, dtype="int16"))
            good = f.samplerate == SAMPLE_RATE and f.channels == 1 and frames == f.frames > 0
    except (RuntimeError, OSError):
        return None
    return frames / SAMPLE_RATE if good else None


def content_of(path: str | Path) -> str | None:
    """The hash of the content of a file, None when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def read_sources(folder: Path) -> dict | None:
    """Which audio each stored vocal was made from, by the id of the song:
    ``{"audio": hash, "vocal": hash}``. A file without such notes, or none at
    all, has none; None when there is one that cannot be read."""
    try:
        content = (folder / SOURCES_FILE).read_bytes()
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    try:
        sources = json.loads(content)
    except ValueError:
        return {}
    return sources if isinstance(sources, dict) else {}


def write_sources(folder: Path, sources: dict) -> bool:
    """Replace the file of ``read_sources``; whether that worked. A damaged file is
    kept under another name. Only for the holder of the lock of the vocals, with
    all notes that were in the file when the lock was taken."""
    path = folder / SOURCES_FILE
    part = part_of(path)
    try:
        part.write_text(json.dumps(sources, indent=0), encoding="utf-8")
        if path.exists() and read_sources(folder) == {}:
            replace_file(path, path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.damaged"))
        replace_file(part, path)
        return True
    except OSError:
        return False
    finally:
        with suppress(OSError):
            part.unlink(missing_ok=True)


# What the stored vocal of a song is, see state_of_vocal
GOOD, NOT_NOTED, TO_SEPARATE, AUDIO_CHANGED = "good", "not noted", "to separate", "audio changed"


def state_of_vocal(song: dict, folder: Path, sources: dict) -> tuple[str, dict | None]:
    """Whether the stored vocal of a song can be used, and the note of what it is
    made from when it is ``NOT_NOTED``.

    It must be undamaged, made from the audio the song has now (the content
    counts, not the name or time of the file), and as long as the song was in
    the extraction. Made from this audio but of another length, it shows that
    the audio was replaced since the extraction (``AUDIO_CHANGED``): separating
    it again would change nothing.

    A vocal without a note, from a version that wrote none, is as good when its
    length is right and the audio is not newer than it (``NOT_NOTED``: the note
    is to be made up for). A note of another vocal than the one that is there
    is none."""
    path = folder / f"{song['id']}.flac"
    length, duration = vocal_length(path), song.get("duration")
    if length is None:
        return TO_SEPARATE, None
    fits = duration is None or abs(length - duration) < 1.0
    audio, vocal = content_of(song["audio"]), content_of(path)
    if audio is None:  # nothing to compare it with, or to make another one from
        return (GOOD if fits else TO_SEPARATE), None
    note = sources.get(song["id"])
    if vocal is None or not isinstance(note, dict) or note.get("vocal") != vocal:
        if fits and vocal and os.stat(song["audio"]).st_mtime_ns <= path.stat().st_mtime_ns:
            return NOT_NOTED, {"audio": audio, "vocal": vocal}
        return TO_SEPARATE, None
    if note.get("audio") != audio:
        return TO_SEPARATE, None
    return (GOOD if fits else AUDIO_CHANGED), None


def prepare_vocals(songs: list[dict], folder: Path) -> list[dict]:
    """Store the vocals that are missing, damaged or of another audio in
    ``folder`` (mono, 16 kHz, lossless). Returns the songs that have a good one.
    Runs that share the folder do this one after the other, so that none is
    separated twice.

    A song whose audio was replaced since the extraction is left out: the times
    of its chart may not fit the new audio."""
    def look(candidates: list[dict], sources: dict) -> tuple[dict[str, str], dict[str, dict]]:
        found = {s["id"]: state_of_vocal(s, folder, sources) for s in candidates}
        return {sid: state for sid, (state, _) in found.items()}, {sid: note for sid, (_, note) in found.items() if note}

    stored = sum((folder / f"{s['id']}.flac").is_file() for s in songs)
    if stored:
        print(f"checking {stored} stored vocals", flush=True)
    states, _ = look(songs, read_sources(folder) or {})
    unclear = [s for s in songs if states[s["id"]] in (NOT_NOTED, TO_SEPARATE)]
    if unclear:
        with lock_in(folder, ".vocals.lock",
                     f"another run is preparing vocals in {folder}: waiting for it", wait=True):
            remove_left_parts(folder, rf".+\.flac|{re.escape(SOURCES_FILE)}")
            # No other run writes the notes meanwhile. Notes that cannot be read are never
            # replaced by those of this run only.
            read = read_sources(folder)
            sources, written = dict(read or {}), read is not None

            def note(notes: dict[str, dict]) -> None:
                nonlocal written
                sources.update(notes)
                written = written and write_sources(folder, sources)

            found, not_noted = look(unclear, sources)
            states.update(found)
            if not_noted:
                note(not_noted)
            missing = [s for s in unclear if states[s["id"]] == TO_SEPARATE]
            if missing:
                print(f"{len(missing)} of {len(songs)} vocals to separate", flush=True)
                separate_vocals(missing, folder, note)
                states.update(look(missing, sources)[0])
            if not written and not (read is not None and write_sources(folder, sources)):
                print(f"Warning: the notes in {folder / SOURCES_FILE} cannot be {'read' if read is None else 'written'}: "
                      f"which audio the vocals of this run were made from is not noted", flush=True)
    changed = sorted(sid for sid, state in states.items() if state == AUDIO_CHANGED)
    if changed:
        print(f"{len(changed)} songs left out, their audio changed since the extraction: delete their files "
              f"in {folder.parent / 'data'} and run the extraction again ({', '.join(changed[:20])}"
              f"{', ...' if len(changed) > 20 else ''})", flush=True)
    return [s for s in songs if states[s["id"]] in (GOOD, NOT_NOTED)]


def separate_vocals(songs: list[dict], folder: Path, note: Callable[[dict[str, dict]], None]) -> None:
    """Separate the vocals of the songs and store them in ``folder``. ``note`` is
    told for each what it was made from (see ``read_sources``)."""
    import soundfile as sf
    from audio_separator.separator import Separator

    from modules.Audio.separation import DEFAULT_AUDIO_SEPARATOR_MODEL
    from modules.Segmentation.features import load_vocal

    tmp = Path(tempfile.mkdtemp(prefix="aligntrain_"))
    try:
        sep = Separator(output_dir=str(tmp), output_format="WAV", sample_rate=44100,
                        normalization_threshold=0.9, log_level=40)
        sep.load_model(model_filename=DEFAULT_AUDIO_SEPARATOR_MODEL.value)
        # "[i/n]" prefixes are parsed by the GUI's training window for its progress bar
        for i, song in enumerate(songs, 1):
            target = folder / f"{song['id']}.flac"
            part = part_of(target)
            try:
                for p in tmp.iterdir():
                    p.unlink()
                audio = content_of(song["audio"])
                sep.separate(song["audio"], custom_output_names={"Vocals": "vocals", "Instrumental": "no_vocals"})
                sf.write(str(part), load_vocal(str(next(tmp.glob("vocals*.wav")))), SAMPLE_RATE,
                         format="FLAC", subtype="PCM_16")
                if content_of(song["audio"]) != audio:
                    raise RuntimeError("the audio file was replaced meanwhile")
                vocal = content_of(part)
                replace_file(part, target)  # (an interrupted run leaves no cut-off vocal behind)
                if audio and vocal:
                    note({song["id"]: {"audio": audio, "vocal": vocal}})
                print(f"[{i}/{len(songs)}] {song['id']}: ok", flush=True)
            except Exception as e:  # noqa: BLE001 - one broken song must not stop the run
                print(f"[{i}/{len(songs)}] {song['id']}: ERROR {e!r}", flush=True)
            finally:
                with suppress(OSError):
                    part.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_examples(songs: list[dict], folder: Path) -> list[tuple[Path, list[Word]]]:
    """The windows of the songs (whose vocals are there, see ``prepare_vocals``)."""
    import soundfile as sf

    out = []
    for song in songs:
        vocal = folder / f"{song['id']}.flac"
        out += [(vocal, w) for w in windows(song["lines"], sf.info(str(vocal)).duration)]
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def targets(words: list[Word], dictionary: dict[str, int]) -> list[int]:
    """The letters of the words with the word separator between them."""
    ids: list[int] = []
    for text, _start, _end in words:
        if ids:
            ids.append(dictionary["|"])
        ids += [dictionary[c] for c in text]
    return ids


def allowed_letters(words: list[Word], start_s: float, n_frames: int, dictionary: dict[str, int]) -> np.ndarray:
    """Per frame and letter, whether the letter may be sung there: the letters of
    a word only around its time in the chart, the blank and the separator anywhere."""
    t = start_s + np.arange(n_frames) * FRAME_S
    mask = np.zeros((n_frames, len(dictionary)), dtype=bool)
    mask[:, [dictionary["-"], dictionary["|"]]] = True
    for text, start, end in words:
        frames = (t >= start - TOLERANCE_S) & (t <= end + TOLERANCE_S)
        for c in set(text):
            mask[frames, dictionary[c]] = True
    return mask


def read_window(vocal: Path, words: list[Word], before_s: float, after_s: float) -> tuple[np.ndarray, float]:
    """The audio of a window with a margin, and the time it starts at."""
    import soundfile as sf

    start = max(0.0, words[0][1] - before_s)
    audio, _ = sf.read(str(vocal), start=int(start * SAMPLE_RATE),
                       stop=int((words[-1][2] + after_s) * SAMPLE_RATE), dtype="float32")
    return np.pad(audio, (0, max(0, FIELD - len(audio)))), int(start * SAMPLE_RATE) / SAMPLE_RATE


def loss_of(model, examples, dictionary, rng, device):
    """The CTC loss of a batch, with the penalty for letters away from their word."""
    import torch

    audios, masks, labels = [], [], []
    for vocal, words in examples:
        audio, start = read_window(vocal, words, rng.uniform(0.3, 1.2), rng.uniform(0.3, 1.2))
        audios.append(audio * rng.uniform(0.5, 1.5))
        masks.append(allowed_letters(words, start, max((len(audio) - FIELD) // HOP + 1, 1), dictionary))
        labels.append(targets(words, dictionary))
    batch = np.zeros((len(audios), max(map(len, audios))), dtype=np.float32)
    for row, audio in zip(batch, audios):
        row[:len(audio)] = audio
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        out, frames = model(torch.from_numpy(batch).to(device),
                            torch.tensor([len(a) for a in audios], device=device))
    log_probs = torch.log_softmax(out.float(), -1)
    penalty = torch.zeros_like(log_probs)
    for k, mask in enumerate(masks):
        n = min(log_probs.shape[1], len(mask))
        penalty[k, :n] = torch.from_numpy(~mask[:n]).to(device).float() * -PENALTY
    lengths = torch.tensor([len(y) for y in labels])
    loss = torch.nn.functional.ctc_loss(
        (log_probs + penalty).transpose(0, 1), torch.tensor(sum(labels, [])), frames.cpu(), lengths,
        blank=dictionary["-"], zero_infinity=True, reduction="none")
    return (loss / lengths.to(device)).clamp(max=20).mean()


def word_starts(log_probs: np.ndarray, words: list[Word], start_s: float, dictionary: dict[str, int]) -> list[float]:
    """The start of each word in the best alignment of the letters."""
    import torch
    import torchaudio.functional as F

    labels = targets(words, dictionary)
    path, _ = F.forced_align(torch.from_numpy(log_probs)[None], torch.tensor([labels], dtype=torch.int32),
                             blank=dictionary["-"])
    first, token, last = [], -1, dictionary["-"]
    for frame, label in enumerate(path[0].tolist()):
        if label != dictionary["-"] and label != last:
            token += 1
            first.append(frame)
        last = label
    starts, k = [], 0
    for text, _start, _end in words:
        starts.append(start_s + first[k] * FRAME_S)
        k += len(text) + 1  # (and the separator)
    return starts


def share_of_hits(model, examples, dictionary, device) -> float:
    """Percentage of the word starts within ``HIT_S`` of the chart."""
    import torch

    model.eval()
    hits = total = 0
    for vocal, words in examples:
        audio, start = read_window(vocal, words, 1.0, 1.0)
        with torch.inference_mode():
            out, _ = model(torch.from_numpy(audio)[None].to(device))
        log_probs = torch.log_softmax(out.float(), -1)[0].cpu().numpy()
        labels = targets(words, dictionary)
        if len(log_probs) < len(labels) + sum(a == b for a, b in zip(labels, labels[1:])):
            continue  # more letters than frames
        found = word_starts(log_probs, words, start, dictionary)
        hits += sum(abs(f - w[1]) <= HIT_S for f, w in zip(found, words))
        total += len(words)
    return 100.0 * hits / total if total else 0.0


def fit(model, examples, dictionary, steps: int, batch_size: int, seed: int, device: str) -> None:
    """Train the model in place; the layers that turn the sound into features stay as they are."""
    import torch

    rng = random.Random(seed)
    torch.manual_seed(seed)
    for p in getattr(model, "model", model).feature_extractor.parameters():
        p.requires_grad = False
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, LEARNING_RATE, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    model.train()
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * min(1.0, step / WARMUP_STEPS) * max(0.02, 1 - (step - 1) / steps)
        loss = loss_of(model, [examples[rng.randrange(len(examples))] for _ in range(batch_size)],
                       dictionary, rng, device)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
        if step % 50 == 0 or step == steps:
            # (parsed by the GUI's training window for its progress bar)
            print(f"step {step}/{steps} loss {np.mean(losses[-50:]):.3f} ({time.time() - t0:.0f} s)", flush=True)
    model.eval()


def model_path(out: Path, language: str) -> Path:
    """``out`` itself when it names a model file, else the file of the language in the folder ``out``."""
    return out if out.suffix.lower() == ".npz" and not out.is_dir() else out / file_name(language)


@contextmanager
def only_run_for(path: Path):
    """Keep other runs from training the model ``path`` until this one is done:
    each compares its model with the one in place, which must not change in
    between."""
    with lock_in(path.parent, f".{path.name}.lock",
                 f"another run is training {path}: wait for it, or choose another --out"):
        remove_left_parts(path.parent, re.escape(path.name))
        yield


def check_existing(path: Path, language: str) -> None:
    """Refuse, before any work is done, to replace the file at ``path`` when it
    is the model of another language or cannot be read (it may be a good one)."""
    if not path.is_file():
        return
    try:
        with open(path, "rb") as f:
            f.read(1)
    except OSError as e:
        raise SystemExit(f"the existing file {path} cannot be read ({e}): not replaced") from e
    try:
        found = model_language(path)
    except ValueError:
        return  # damaged: see hits_of_existing
    if found != language:
        raise SystemExit(f"{path} is the model of another language ({found}): choose another --out")


def hits_of_file(path: Path, language: str, bundle, measuring, dictionary, device) -> float:
    """``share_of_hits`` of a model file as a conversion loads it: its changes
    applied to a fresh default model. Raises ValueError for a file that is no
    usable model."""
    model = bundle.get_model()
    apply_changes(model, load_changes(path, language))
    return share_of_hits(model.to(device), measuring, dictionary, device)


def hits_of_existing(path: Path, language: str, bundle, measuring, dictionary, device) -> float | None:
    """``hits_of_file`` of the model that is already at ``path``. None when
    there is none, or a file that is no usable model (it is replaced)."""
    if not path.is_file():
        return None
    try:
        hits = hits_of_file(path, language, bundle, measuring, dictionary, device)
    except ValueError as e:
        if isinstance(e.__cause__, (OSError, MemoryError)):  # it may be a good one
            raise SystemExit(f"{e}: not replaced") from e
        print(f"the existing file cannot be used and is replaced: {e}", flush=True)
        return None
    print(f"held-out songs, word starts within {HIT_S:g} s of the chart: {hits:.1f} % with the existing model "
          f"{path.name}. It may have been trained on some of these songs, which favours it.", flush=True)
    return hits


def train(args) -> int:
    workdir = require_outside_repo(Path(args.workdir), "work folder")
    out = require_outside_repo(model_path(Path(args.out), args.language), "model file")
    if args.min_songs < 4:
        raise SystemExit("--min-songs must be at least 4")
    with only_run_for(out):
        check_existing(out, args.language)
        return _train(args, workdir, out)


def _train(args, workdir: Path, out: Path) -> int:
    import torch
    import torchaudio

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    bundle = getattr(torchaudio.pipelines, BASE_MODELS[args.language])
    dictionary = {c.lower(): i for i, c in enumerate(bundle.get_labels())}

    songs = training_songs(workdir, args.language, dictionary, excluded_ids(args.exclude))

    def enough(count: int) -> None:
        if count < args.min_songs:
            raise SystemExit(f"only {count} usable songs in the language '{args.language}', a model needs at "
                             f"least {args.min_songs} (see docs/singing-aligner.md)")

    enough(len(songs))
    vocals = workdir / "vocals"
    songs = prepare_vocals(songs, vocals)
    enough(len(songs))

    held_out = set(random.Random(args.seed).sample([s["id"] for s in songs],
                                                   max(2, round(len(songs) * args.val_fraction))))
    training = load_examples([s for s in songs if s["id"] not in held_out], vocals)
    measuring = load_examples([s for s in songs if s["id"] in held_out], vocals)
    if not training or not measuring:
        raise SystemExit("the charts have no lines that can be trained on")
    hours = sum(w[-1][2] - w[0][1] for _, w in training) / 3600
    # the same share of passes over the songs for small and large libraries
    steps = args.steps or min(max(round(len(songs) * 5.5 / 250) * 250, 1000), 4000)
    print(f"{len(songs) - len(held_out)} training / {len(held_out)} held-out songs, {hours:.1f} hours of "
          f"singing, {steps} steps on {device}", flush=True)

    model = bundle.get_model().to(device)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    hits_before = share_of_hits(model, measuring, dictionary, device)
    print(f"held-out songs, word starts within {HIT_S:g} s of the chart: {hits_before:.1f} % before", flush=True)
    fit(model, training, dictionary, steps, args.batch_size, args.seed, device)
    # What counts is the file, whose 8-bit changes are not quite the trained weights
    part = part_of(out)
    try:
        save_changes(part, args.language, before, model.state_dict())
        del model
        hits_after = hits_of_file(part, args.language, bundle, measuring, dictionary, device)
        print(f"held-out songs, word starts within {HIT_S:g} s of the chart: {hits_before:.1f} % before, "
              f"{hits_after:.1f} % after", flush=True)
        if hits_after <= hits_before:
            raise SystemExit(f"the trained model places the words of the held-out songs no better "
                             f"({hits_before:.1f} % before, {hits_after:.1f} % after): not written")
        hits_existing = hits_of_existing(out, args.language, bundle, measuring, dictionary, device)
        if hits_existing is not None and hits_after <= hits_existing:
            print(f"the trained model places the words of the held-out songs no better than the existing "
                  f"{out.name} ({hits_existing:.1f} % existing, {hits_after:.1f} % new): the existing "
                  f"one is kept (another --out folder keeps both)", flush=True)
            return KEPT_EXISTING
        replace_file(part, out)
    finally:
        with suppress(OSError):
            part.unlink(missing_ok=True)
    print(f"model written to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("workdir", help="work folder of tools/train_segmentation.py extract")
    p.add_argument("--language", required=True, choices=sorted(BASE_MODELS), help="language of the model")
    p.add_argument("--out", required=True,
                   help="folder (or .npz file) to write the model to, outside the repository")
    p.add_argument("--exclude", nargs="*", metavar="NAME",
                   help="songs to leave out: names of the work folder (tr_00012), or JSON files that list names")
    p.add_argument("--steps", type=int, default=0,
                   help="training steps (default: by the number of songs, 1000 to 4000)")
    p.add_argument("--batch-size", type=int, default=8, help="lower it when the GPU memory is too small")
    p.add_argument("--val-fraction", type=float, default=0.05, help="share of the songs held out to measure")
    p.add_argument("--min-songs", type=int, default=MIN_TRAINING_SONGS,
                   help=f"refuse to train on fewer songs of the language (default {MIN_TRAINING_SONGS})")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cpu", action="store_true", help="train on the CPU even if a GPU is available (very slow)")
    return p


def main(argv: list[str] | None = None) -> int:
    return train(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
