"""Tests for tools/train_singing_aligner.py (without the real model or a separation)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import train_singing_aligner as tool  # noqa: E402

LABELS = ("-", "|", "a", "b", "l", "o", "v", "e", "t", "h", "n", "d", "i", "y", "u", "m", "'")
LOCK = ".singing_aligner_en.npz.lock"  # stays in the folder, empty
DICTIONARY = {c: i for i, c in enumerate(LABELS)}
CHART = """#TITLE:Song
#ARTIST:Artist
#BPM:300
#GAP:1000
{creator}: 0 20 0 I
: 25 20 0  love
: 50 20 0  the
- 75
: 80 10 0  ba
: 92 10 0 by
: 105 10 0  and
E
"""


class TinyModel(torch.nn.Module):
    """Letters from the sound with the frame rate of the real models."""

    def __init__(self):
        super().__init__()
        self.feature_extractor = torch.nn.Conv1d(1, 8, tool.FIELD, tool.HOP)
        self.aux = torch.nn.Linear(8, len(LABELS))

    def forward(self, x, lengths=None):
        out = self.aux(self.feature_extractor(x[:, None]).transpose(1, 2))
        return out, None if lengths is None else (lengths - tool.FIELD) // tool.HOP + 1


class Bundle:
    @staticmethod
    def get_labels():
        return LABELS

    @staticmethod
    def get_model():
        torch.manual_seed(0)
        model = TinyModel()
        with torch.no_grad():
            model.aux.bias[0] = 8.0  # mostly "no letter", as a trained model answers
        return model


def work_folder(folder, songs=8, fit=0.9, generated=()):
    root = Path(folder)
    (root / "data").mkdir()
    (root / "vocals").mkdir()
    listed = []
    for i in range(songs):
        sid = f"tr_{i:05d}"
        txt = root / f"{sid}.txt"
        creator = "#CREATOR:UltraSinger 1.0\n" if i in generated else ""
        txt.write_text(CHART.format(creator=creator), encoding="utf-8")
        np.savez(root / "data" / f"{sid}.npz", ref_fit=fit, offset_ms=100.0, duration=8.0)
        noise = np.random.default_rng(i).normal(0, 0.1, 16000 * 8)
        sf.write(str(root / "vocals" / f"{sid}.flac"), noise, 16000)
        listed.append({"id": sid, "folder": str(root), "txt": str(txt), "media": "song.mp3"})
    (root / "songs.json").write_text(json.dumps(listed), encoding="utf-8")
    return root


def line(start, end):
    return [("a", start, end)]


class TestExamples(unittest.TestCase):
    def test_words_with_their_times(self):
        with tempfile.TemporaryDirectory() as folder:
            txt = Path(folder) / "song.txt"
            txt.write_text(CHART.format(creator=""), encoding="utf-8")
            lines, text = tool.chart_lines(txt, 100.0, DICTIONARY)
        self.assertEqual([[w[0] for w in words] for words in lines], [["i", "love", "the"], ["baby", "and"]])
        beat = 60 / 300 / 4
        self.assertAlmostEqual(lines[0][1][1], 1.1 + 25 * beat)
        self.assertAlmostEqual(lines[1][0][2], 1.1 + 102 * beat)  # a word ends with its last syllable
        self.assertIn("love", text)

    def test_letters(self):
        self.assertEqual(tool.letters_of("Don’t!-|", DICTIONARY), "don't")

    def test_windows_of_whole_lines(self):
        lines = [line(1, 4), line(5, 9), line(10, 14), line(30, 33), line(40, 60), line(98, 101)]
        self.assertEqual(tool.windows(lines, 100.0), [line(1, 4) + line(5, 9), line(10, 14), line(30, 33)])

    def test_letters_are_allowed_around_their_word(self):
        mask = tool.allowed_letters([("a", 1.0, 1.2)], 0.5, 100, DICTIONARY)
        times = 0.5 + np.arange(100) * tool.FRAME_S
        allowed = times[mask[:, DICTIONARY["a"]]]
        self.assertAlmostEqual(allowed[0], 0.86, places=2)
        self.assertAlmostEqual(allowed[-1], 1.34, places=2)
        self.assertTrue(mask[:, [DICTIONARY["-"], DICTIONARY["|"]]].all())
        self.assertFalse(mask[:, DICTIONARY["b"]].any())

    def test_starts_of_an_alignment(self):
        words = [("all", 0.0, 0.0), ("a", 0.0, 0.0)]
        log_probs = np.full((20, len(LABELS)), -9.0, dtype=np.float32)
        log_probs[:, 0] = -1.0
        for frame, letter in ((3, "a"), (5, "l"), (8, "l"), (11, "|"), (14, "a")):
            log_probs[frame, DICTIONARY[letter]] = 0.0
        self.assertEqual(tool.word_starts(log_probs, words, 2.0, DICTIONARY),
                         [2.0 + 3 * tool.FRAME_S, 2.0 + 14 * tool.FRAME_S])


class TestTraining(unittest.TestCase):
    def _run(self, folder, *more, hits=None):
        out = io.StringIO()
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(out):
            stack.enter_context(patch("torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H", Bundle))
            stack.enter_context(patch.object(tool, "detect_text_language", return_value="en"))
            stack.enter_context(patch.object(tool, "MIN_WORDS", 1))
            separate = stack.enter_context(patch("audio_separator.separator.Separator"))
            if hits:
                stack.enter_context(patch.object(tool, "share_of_hits", side_effect=hits))
            arguments = [str(folder), "--language", "en", "--out", str(Path(folder) / "models"), "--cpu",
                         "--steps", "3", "--batch-size", "2", "--min-songs", "4", *more]
            try:
                code = tool.main(arguments)
            except SystemExit as e:
                code = str(e)
        self.assertFalse(separate.called)  # all vocals are there
        return code, out.getvalue()

    def test_a_model_the_conversion_loads(self):
        from modules.Speech_Recognition import singing_aligner as sa
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            code, out = self._run(root, hits=[50.0, 60.0])
            self.assertEqual(code, 0, out)
            model = root / "models" / "singing_aligner_en.npz"
            changes = sa.load_changes(model, "en")
            self.assertEqual({p.name for p in model.parent.iterdir()}, {model.name, LOCK})
        # (the layers that hear the sound are not trained)
        self.assertEqual(set(changes), {"aux.weight", "aux.bias"})
        self.assertIn("50.0 % before, 60.0 % after", out)
        # what the GUI's training window reads
        self.assertRegex(out, r"(?m)^step 3/3 loss ")

    def test_the_measuring_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            _code, out = self._run(work_folder(folder))
        self.assertRegex(out, r"word starts within 0.1 s of the chart: \d+\.\d % before, \d+\.\d % after")

    def test_a_model_that_is_no_better_is_not_written(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _ = self._run(work_folder(folder), hits=[50.0, 50.0])
            self.assertIn("no better", code)
            self.assertEqual([p.name for p in (Path(folder) / "models").iterdir()], [LOCK])

    def test_an_existing_model_is_only_replaced_by_a_better_one(self):
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            model = root / "models" / "singing_aligner_en.npz"
            self.assertEqual(self._run(root, hits=[50.0, 60.0])[0], 0)
            first = model.read_bytes()
            # measured are the default one, the new one and the existing one
            for new in (55.0, 60.0):
                code, out = self._run(root, "--seed", "2", hits=[50.0, new, 60.0])
                self.assertEqual(code, tool.KEPT_EXISTING)
                self.assertIn("the existing one is kept", out)
                self.assertIn("60.0 % with the existing model", out)
                self.assertIn("may have been trained on some of these songs", out)
                self.assertEqual(model.read_bytes(), first)
            # better than the existing one, but not than the default one
            self.assertIn("no better", self._run(root, "--seed", "2", hits=[50.0, 45.0, 40.0])[0])
            self.assertEqual(model.read_bytes(), first)
            self.assertEqual(self._run(root, "--seed", "2", hits=[50.0, 61.0, 60.0])[0], 0)
            self.assertNotEqual(model.read_bytes(), first)
            self.assertEqual({p.name for p in model.parent.iterdir()}, {model.name, LOCK})

    def test_the_existing_model_itself_is_measured(self):
        measured = []

        def share(model, *_args):
            measured.append({k: v.clone() for k, v in model.state_dict().items()})
            return float(50 + len(measured))

        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            self._run(root, hits=[50.0, 60.0])
            with patch.object(tool, "share_of_hits", share):
                self.assertEqual(self._run(root)[0], tool.KEPT_EXISTING)
        default, _new, existing = measured
        self.assertFalse(torch.equal(existing["aux.weight"], default["aux.weight"]))
        self.assertTrue(torch.equal(default["aux.weight"], Bundle.get_model().state_dict()["aux.weight"]))

    def test_measured_is_the_file_that_is_written(self):
        """Not the trained weights, which the 8-bit changes only come close to."""
        from modules.Speech_Recognition import singing_aligner as sa
        measured = []

        def share(model, *_args):
            measured.append({k: v.clone() for k, v in model.state_dict().items()})
            return float(50 + len(measured))

        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            with patch.object(tool, "share_of_hits", share):
                self.assertEqual(self._run(root)[0], 0)
            loaded = Bundle.get_model()
            sa.apply_changes(loaded, sa.load_changes(root / "models" / "singing_aligner_en.npz", "en"))
        for name, weight in loaded.state_dict().items():
            self.assertTrue(torch.equal(measured[1][name], weight), name)

    def test_the_held_out_songs_are_not_trained_on(self):
        trained, measured, fit = [], [], tool.fit

        def fitting(model, examples, *args):
            trained.append({vocal.stem for vocal, _ in examples})
            return fit(model, examples, *args)

        def share(_model, examples, *_args):
            measured.append(examples)
            return float(50 + len(measured))

        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            with patch.object(tool, "fit", fitting), patch.object(tool, "share_of_hits", share):
                self._run(root)
                self._run(root)  # (now with an existing model)
        self.assertEqual(len(measured), 5)
        songs = {vocal.stem for vocal, _ in measured[0]}
        self.assertEqual(len(songs), 2)
        for examples in measured:
            self.assertEqual(examples, measured[0])
        for others in trained:
            self.assertEqual(others & songs, set())
            self.assertEqual(len(others | songs), 8)

    def test_one_run_per_model(self):
        """The lock is that of another process here, and gone when that is killed."""
        import subprocess
        code = ("import sys, time; from pathlib import Path; sys.path[:0] = sys.argv[1:3]\n"
                "import train_singing_aligner as tool\n"
                "with tool.only_run_for(Path(sys.argv[3])):\n    print('held', flush=True); time.sleep(120)")
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            model = root / "models" / "singing_aligner_en.npz"
            other = subprocess.Popen([sys.executable, "-c", code, str(REPO / "tools"), str(REPO / "src"), str(model)],
                                     stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(other.stdout.readline().strip(), "held")
                left = model.with_name(model.name + ".0123abcd.part")
                left.write_bytes(b"of the other run")
                self.assertIn("another run is training", self._run(root, hits=[50.0, 60.0])[0])
                self.assertTrue(left.exists())
                self.assertFalse(model.exists())
                # another model is no conflict
                self.assertEqual(self._run(root, "--out", str(root / "more"), hits=[50.0, 60.0])[0], 0)
            finally:
                other.kill()
                other.communicate()
            # (the system may take a moment to end the interpreter and give its lock free)
            with tool.lock_in(model.parent, f".{model.name}.lock", "", wait=True):
                pass
            self.assertEqual(self._run(root, hits=[50.0, 60.0])[0], 0)
            self.assertFalse(left.exists())
            self.assertTrue(model.exists())

    def test_a_disk_without_locks_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("modules.file_lock.try_lock", side_effect=OSError("not supported")):
            root = work_folder(folder)
            self.assertIn("cannot be locked against other runs (not supported)",
                          self._run(root, hits=[50.0, 60.0])[0])
            self.assertFalse((root / "models" / "singing_aligner_en.npz").exists())

    def test_only_the_files_of_killed_runs_of_this_model_are_removed(self):
        names = {"m.npz.0123abcd.part": True, "m.npz": False, "m.npz.b.npz.0123abcd.part": False,
                 "m.npz.0123abcd.npz": False, "m.npz.0123ABCDE.part": False, "xm.npz.0123abcd.part": False,
                 "mxnpz.0123abcd.part": False}
        with tempfile.TemporaryDirectory() as folder:
            for name in names:
                (Path(folder) / name).touch()
            with tool.only_run_for(Path(folder) / "m.npz"):
                self.assertEqual({n for n in names if not (Path(folder) / n).exists()},
                                 {n for n, removed in names.items() if removed})
            self.assertRegex(tool.part_of(Path(folder) / "m.npz").name, r"^m\.npz\.[0-9a-f]{8}\.part$")

    def test_a_target_that_is_being_read(self):
        """Windows does not replace a file that is open: tried again for a moment."""
        with tempfile.TemporaryDirectory() as folder, patch.object(tool.time, "sleep"):
            part, target = Path(folder) / "part", Path(folder) / "target"
            part.write_bytes(b"new")
            with patch.object(tool.os, "replace", side_effect=[PermissionError, PermissionError, None]) as tried:
                tool.replace_file(part, target)
            self.assertEqual(tried.call_count, 3)
            with patch.object(tool.os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                tool.replace_file(part, target)

    def test_a_song_list_that_is_being_written(self):
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            (root / "songs.json").write_text('[{"id": "tr_0', encoding="utf-8")
            self.assertIn("is an extraction running?", self._run(root)[0])

    def test_a_folder_named_like_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(tool.model_path(Path(folder) / "m.npz", "en"), Path(folder) / "m.npz")
            (Path(folder) / "m.npz").mkdir()
            self.assertEqual(tool.model_path(Path(folder) / "m.npz", "en"),
                             Path(folder) / "m.npz" / "singing_aligner_en.npz")

    def test_an_existing_file_that_is_damaged_is_replaced(self):
        from modules.Speech_Recognition import singing_aligner as sa
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            model = root / "models" / "singing_aligner_en.npz"
            model.parent.mkdir()
            model.write_bytes(b"damaged")
            self.assertIn("no better", self._run(root, hits=[50.0, 50.0])[0])
            self.assertEqual(model.read_bytes(), b"damaged")
            code, out = self._run(root, hits=[50.0, 60.0])
            self.assertEqual(code, 0, out)
            self.assertIn("cannot be used and is replaced", out)
            self.assertTrue(sa.load_changes(model, "en"))

    def test_an_existing_file_that_cannot_be_read_is_not_replaced(self):
        from modules.Speech_Recognition import singing_aligner as sa
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            self._run(root, hits=[50.0, 60.0])
            model = root / "models" / "singing_aligner_en.npz"
            content = model.read_bytes()
            with patch.object(sa, "_read_file", side_effect=PermissionError("locked")):
                self.assertRaisesRegex(SystemExit, "not replaced", tool.hits_of_existing, model, "en",
                                       Bundle, [], DICTIONARY, "cpu")
            with patch("builtins.open", side_effect=PermissionError("locked")), \
                    self.assertRaisesRegex(SystemExit, "not replaced"):
                tool.check_existing(model, "en")
            self.assertEqual(model.read_bytes(), content)

    def test_the_model_of_another_language_is_not_replaced(self):
        from modules.Speech_Recognition import singing_aligner as sa
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder)
            other = root / "mine.npz"
            sa.save_changes(other, "de", {"a": torch.zeros(2)}, {"a": torch.ones(2)})
            content = other.read_bytes()
            self.assertIn("another language (de)", self._run(root, "--out", str(other))[0])
            self.assertEqual(other.read_bytes(), content)

    def test_songs_that_are_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            root = work_folder(folder, generated=(0,))
            names = Path(folder) / "names.json"
            names.write_text('["tr_00001"]', encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), patch.object(tool, "MIN_WORDS", 1), \
                    patch.object(tool, "detect_text_language", side_effect=["de"] + ["en"] * 5):
                songs = tool.training_songs(root, "en", DICTIONARY, tool.excluded_ids([str(names)]))
            self.assertEqual([s["id"] for s in songs], [f"tr_{i:05d}" for i in range(3, 8)])
            code, _ = self._run(root, "--min-songs", "8")
            self.assertIn("only 7 usable songs", code)

    def test_charts_that_do_not_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            code, out = self._run(work_folder(folder, fit=0.6))
        self.assertIn("only 0 usable songs", code)
        self.assertIn("skipped 8 songs whose chart does not fit", out)

    def test_refused_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("no songs.json", self._run(folder)[0])
            with self.assertRaisesRegex(SystemExit, "outside the repository"):
                tool.main([folder, "--language", "en", "--out", str(REPO / "models")])


class TestVocals(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "vocals"
        self.separated = separated = []

        class Separator:
            def __init__(self, output_dir, **_kwargs):
                self.folder = Path(output_dir)

            def load_model(self, **_kwargs):
                pass

            def separate(self, audio, custom_output_names):
                separated.append(audio)
                if Path(audio).name == "broken.mp3":
                    raise RuntimeError("broken file")
                sf.write(str(self.folder / "vocals.wav"), np.random.default_rng(0).normal(0, 0.1, 44100 * 5), 44100)

        stack.enter_context(patch("audio_separator.separator.Separator", Separator))

    def prepare(self, *names, duration=5.0):
        """The names of the songs that have a vocal, and the output."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            songs = tool.prepare_vocals([{"id": n, "audio": f"{n}.mp3", "duration": duration} for n in names],
                                        self.folder)
        return [s["id"] for s in songs], out.getvalue()

    def test_missing_ones_are_separated_once(self):
        kept, out = self.prepare("a", "broken")
        self.assertEqual(kept, ["a"])
        self.assertIn("[2/2] broken: ERROR", out)
        self.assertEqual({p.name for p in self.folder.iterdir()}, {"a.flac", ".vocals.lock"})
        self.assertEqual(sf.info(str(self.folder / "a.flac")).samplerate, 16000)
        self.assertEqual(self.prepare("a"), (["a"], "checking 1 stored vocals\n"))
        self.assertEqual(self.separated, ["a.mp3", "broken.mp3"])

    def test_damaged_ones_are_made_again(self):
        self.prepare("a")
        vocal = self.folder / "a.flac"
        good = vocal.read_bytes()
        half = len(good) // 2
        other = io.BytesIO()
        sf.write(other, np.zeros(16000 * 3), 16000, format="FLAC")
        for name, content in (("cut off", good[:half]), ("empty", b""), ("no audio", b"junk" * 1000),
                              ("changed", good[:half] + bytes([good[half] ^ 255]) + good[half + 1:]),
                              ("of another song", other.getvalue())):
            with self.subTest(name):
                self.separated.clear()
                vocal.write_bytes(content)
                self.assertEqual(self.prepare("a")[0], ["a"])
                self.assertEqual(self.separated, ["a.mp3"])
                self.assertEqual(tool.vocal_length(vocal), 5.0)
        # one that cannot be made again is left out, and does not end the run
        (self.folder / "broken.flac").write_bytes(good[:half])
        self.assertEqual(self.prepare("a", "broken")[0], ["a"])

    def test_two_runs_share_the_folder(self):
        """The second waits and finds the vocals of the first; it is no matter that it
        has another output folder."""
        import threading
        held, go, result = threading.Event(), threading.Event(), []
        separate = tool.separate_vocals

        def slowly(*args):
            held.set()
            go.wait(20)
            return separate(*args)

        out = io.StringIO()
        with patch.object(tool, "separate_vocals", slowly), contextlib.redirect_stdout(out):
            songs = [{"id": "a", "audio": "a.mp3"}, {"id": "b", "audio": "b.mp3"}]
            runs = [threading.Thread(target=lambda: result.append(tool.prepare_vocals(songs, self.folder)))
                    for _ in range(2)]
            runs[0].start()
            held.wait(20)
            left = self.folder / "c.flac.0123abcd.part"
            left.touch()
            runs[1].start()
            while "waiting for it" not in out.getvalue() and runs[1].is_alive():
                tool.time.sleep(0.01)
            self.assertTrue(left.exists())
            go.set()
            for run in runs:
                run.join(20)
        self.assertEqual(result, [songs, songs])
        self.assertEqual(self.separated, ["a.mp3", "b.mp3"])

    def test_a_song_with_another_audio_than_in_the_extraction(self):
        """It is told, and not separated again in each run."""
        audio = self.folder.parent / "a.mp3"
        audio.write_bytes(b"the new audio")
        song = {"id": "a", "audio": str(audio), "duration": 8.0}

        def prepare(**changes):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                return tool.prepare_vocals([{**song, **changes}], self.folder), out.getvalue()

        for runs in (1, 1, 1):  # (separated once)
            kept, out = prepare()
            self.assertEqual(kept, [])
            self.assertIn("1 songs left out, their audio changed since the extraction", out)
            self.assertIn("run the extraction again (a)", out)
            self.assertEqual(len(self.separated), runs)
        # the vocal of the new audio is there already when the extraction was run again
        self.assertEqual(len(prepare(duration=5.0)[0]), 1)
        self.assertEqual(len(self.separated), 1)
        # another audio is another chance
        audio.write_bytes(b"yet another audio")
        prepare()
        self.assertEqual(len(self.separated), 2)
        # a song that could not be separated is not one with another audio
        (self.folder / "broken.flac").write_bytes((self.folder / "a.flac").read_bytes())
        broken = self.folder.parent / "broken.mp3"
        broken.touch()
        for _ in range(2):
            kept, out = prepare(id="broken", audio=str(broken))
            self.assertEqual(kept, [])
            self.assertIn("broken: ERROR", out)
            self.assertNotIn("left out", out)

    def test_a_vocal_belongs_to_its_audio(self):
        """Another recording of the same length under the same id gets a vocal of its own."""
        audio, moved = self.folder.parent / "a.mp3", self.folder.parent / "moved.mp3"
        audio.write_bytes(b"one recording")

        def separated(path=audio):
            self.separated.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                kept = tool.prepare_vocals([{"id": "a", "audio": str(path), "duration": 5.0}], self.folder)
            self.assertEqual(len(kept), 1)
            return len(self.separated)

        self.assertEqual([separated(), separated()], [1, 0])
        audio.write_bytes(b"another recording")
        self.assertEqual([separated(), separated()], [1, 0])
        # one of the same size and time
        times = audio.stat()
        audio.write_bytes(b"ANOTHER recording")
        os.utime(audio, ns=(times.st_atime_ns, times.st_mtime_ns))
        self.assertEqual([separated(), separated()], [1, 0])
        # the same file with another time and place, or not there any more
        os.utime(audio, (tool.time.time() + 1000,) * 2)
        audio.rename(moved)
        self.assertEqual([separated(moved), separated()], [0, 0])

    def _noted(self, *names):
        """Vocals separated from audio files of these names, and their songs."""
        songs = []
        for name in names:
            audio = self.folder.parent / f"{name}.mp3"
            audio.write_bytes(name.encode())
            os.utime(audio, (1e9, 1e9))
            songs.append({"id": name, "audio": str(audio), "duration": 5.0})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.prepare_vocals(songs, self.folder), songs)
        self.assertEqual(self.notes_of(songs), tool.read_sources(self.folder))
        self.separated.clear()
        return songs

    def notes_of(self, songs):
        return {s["id"]: {"audio": tool.content_of(s["audio"]),
                          "vocal": tool.content_of(self.folder / f"{s['id']}.flac")} for s in songs}

    def test_a_note_belongs_to_its_vocal(self):
        """A vocal that was put there without a note has none, whatever the old note says."""
        song, = self._noted("a")
        vocal, old = self.folder / "a.flac", tool.read_sources(self.folder)
        sf.write(str(vocal), np.zeros(16000 * 5), 16000)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.prepare_vocals([song], self.folder), [song])
        self.assertEqual(self.separated, [])
        self.assertEqual(tool.read_sources(self.folder), self.notes_of([song]))
        self.assertNotEqual(tool.read_sources(self.folder), old)

    def test_the_audio_is_replaced_during_the_separation(self):
        song, = self._noted("a")
        before = {p.name: p.read_bytes() for p in self.folder.iterdir() if p.suffix != ".lock"}
        Path(song["audio"]).write_bytes(b"new")
        from modules.Segmentation import features
        load = features.load_vocal

        def replaced(path):
            Path(song["audio"]).write_bytes(b"newer")
            return load(path)
        out = io.StringIO()
        with patch.object(features, "load_vocal", replaced), contextlib.redirect_stdout(out):
            self.assertEqual(tool.prepare_vocals([song], self.folder), [])
        self.assertIn("was replaced meanwhile", out.getvalue())
        self.assertEqual({p.name: p.read_bytes() for p in self.folder.iterdir() if p.suffix != ".lock"}, before)

    def test_notes_that_cannot_be_read_are_not_replaced(self):
        songs = self._noted("a", "b")
        new = self.folder.parent / "c.mp3"
        new.write_bytes(b"c")
        everything = [*songs, {"id": "c", "audio": str(new), "duration": 5.0}]
        file = self.folder / tool.SOURCES_FILE
        before, read = file.read_bytes(), Path.read_bytes

        def locked(path):
            if path.name == tool.SOURCES_FILE:
                raise PermissionError(13, "in use")
            return read(path)
        out = io.StringIO()
        with patch.object(Path, "read_bytes", locked), contextlib.redirect_stdout(out):
            self.assertEqual(tool.prepare_vocals(everything, self.folder), everything)
        self.assertEqual(out.getvalue().count("cannot be read"), 1)
        self.assertEqual(self.separated, [str(new)])
        self.assertEqual(file.read_bytes(), before)
        # the next run makes up for the note
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.prepare_vocals(everything, self.folder), everything)
        self.assertEqual(self.separated, [str(new)])
        self.assertEqual(tool.read_sources(self.folder), self.notes_of(everything))

    def test_notes_that_cannot_be_written(self):
        songs = self._noted("a")
        file = self.folder / tool.SOURCES_FILE
        before, replace = file.read_bytes(), os.replace
        for name in ("b", "c"):
            audio = self.folder.parent / f"{name}.mp3"
            audio.write_bytes(name.encode())
            songs.append({"id": name, "audio": str(audio), "duration": 5.0})

        def locked(source, target):
            if Path(target) == file:
                raise PermissionError(13, "in use")
            replace(source, target)
        out = io.StringIO()
        with patch.object(tool, "REPLACE_TRIES", 1), patch.object(tool.os, "replace", locked), \
                contextlib.redirect_stdout(out):
            self.assertEqual(tool.prepare_vocals(songs, self.folder), songs)
        self.assertEqual(out.getvalue().count("cannot be written"), 1)
        self.assertEqual(file.read_bytes(), before)
        self.assertEqual(list(self.folder.glob("*.part")), [])

    def test_damaged_notes_are_kept_aside(self):
        """And made anew, from the vocals that are there."""
        songs = self._noted("a", "b")
        file = self.folder / tool.SOURCES_FILE
        for content in (b'{"a": ', b"[]", b"\xff\xfe"):
            with self.subTest(content=content), contextlib.redirect_stdout(io.StringIO()):
                file.write_bytes(content)
                self.assertEqual(tool.prepare_vocals(songs, self.folder), songs)
                self.assertEqual(self.separated, [])
                self.assertEqual(tool.read_sources(self.folder), self.notes_of(songs))
                self.assertIn(content, [p.read_bytes() for p in self.folder.glob("*.damaged")])
        # a single one that is none
        file.write_text(json.dumps({**self.notes_of(songs), "a": [1, 2]}), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.prepare_vocals(songs, self.folder), songs)
        self.assertEqual(tool.read_sources(self.folder), self.notes_of(songs))

    def test_vocals_of_a_version_without_notes(self):
        """They are taken once by their length and noted then, not separated again."""
        self.folder.mkdir()
        old, songs = tool.time.time() - 1000, []
        for name, audio_time in (("a", old), ("b", old), ("newer", old + 500)):
            sf.write(str(self.folder / f"{name}.flac"), np.zeros(16000 * 5), 16000)
            os.utime(self.folder / f"{name}.flac", (old + 100, old + 100))
            audio = self.folder.parent / f"{name}.mp3"
            audio.write_bytes(name.encode())
            os.utime(audio, (audio_time, audio_time))
            songs.append({"id": name, "audio": str(audio), "duration": 5.0})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tool.prepare_vocals(songs[:2], self.folder), songs[:2])
            self.assertEqual(self.separated, [])
            self.assertEqual(tool.read_sources(self.folder), self.notes_of(songs[:2]))
            # from now on the audio counts, also when it looks older than the vocal
            Path(songs[0]["audio"]).write_bytes(b"another one")
            os.utime(songs[0]["audio"], (old, old))
            # and an audio that is newer than its vocal was replaced
            self.assertEqual(tool.prepare_vocals(songs, self.folder), songs)
        self.assertEqual(self.separated, [songs[0]["audio"], songs[2]["audio"]])
        self.assertEqual(tool.read_sources(self.folder), self.notes_of(songs))

    def test_the_other_run_never_ends(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(tool, "LOCK_WAIT_S", 0.05), \
                contextlib.redirect_stdout(io.StringIO()):
            with tool.lock_in(Path(folder), "x.lock", "busy"):
                with self.assertRaisesRegex(SystemExit, "another run still holds the lock"):
                    with tool.lock_in(Path(folder), "x.lock", "busy", wait=True):
                        pass
                with self.assertRaisesRegex(SystemExit, "^busy$"):
                    with tool.lock_in(Path(folder), "x.lock", "busy"):
                        pass

    def test_what_a_killed_run_left(self):
        self.folder.mkdir()
        (self.folder / "x.flac.0123abcd.part").touch()
        (self.folder / "mine.part").touch()
        self.prepare("a")
        self.assertEqual({p.name for p in self.folder.iterdir()}, {"a.flac", "mine.part", ".vocals.lock"})


if __name__ == "__main__":
    unittest.main()
