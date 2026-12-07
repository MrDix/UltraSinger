"""The title note (--title_note): it goes into the song folder name, the file
names derived from it and the chart's #TITLE, never into a lookup."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

import src.UltraSinger as us
from modules import os_helper
from modules.ProcessData import MediaInfo, ProcessData
from modules.Ultrastar.coverter.ultrastar_txt_converter import (
    create_ultrastar_txt_from_automation,
    create_ultrastar_txt_from_midi_segments,
)
from modules.Ultrastar.ultrastar_parser import _fetch_musicbrainz_cover, parse_ultrastar_txt
from modules.Ultrastar.ultrastar_txt import FormatVersion, UltrastarTxtValue
from src.modules.musicbrainz_client import SongInfo

NOTE = "[confidence on]"


@pytest.fixture(autouse=True)
def _fresh_settings():
    us.init_settings(["-i", "test.mp3"])
    yield
    us.init_settings(["-i", "test.mp3"])  # reset the shared settings


class TestHelpers:
    def test_the_note_after_the_title(self):
        assert os_helper.noted_title("Title", NOTE) == "Title [confidence on]"
        assert os_helper.noted_title("Title", "") == "Title"
        assert os_helper.noted_title("Title", None) == "Title"
        assert os_helper.noted_title("Title", "  \n ") == "Title"

    def test_the_note_is_one_line(self):
        assert os_helper.clean_title_note("  (live,\r\n 1999   tour) ") == "(live, 1999 tour)"
        assert os_helper.clean_title_note(None) == ""

    def test_the_folder_name_is_valid_as_a_file_name(self):
        assert os_helper.song_basename("Artist", "Title", NOTE) == "Artist - Title [confidence on]"
        assert os_helper.song_basename("Artist", "Title", "live: 1/2?") == "Artist - Title live 1-2"
        assert os_helper.song_basename("Artist", "Title") == "Artist - Title"


class TestCommandLine:
    def test_off_by_default(self):
        assert us.init_settings(["-i", "test.mp3"]).title_note is None

    def test_the_option(self):
        settings = us.init_settings(["-i", "test.mp3", "--title_note", " (live,\n 1999 tour) "])
        assert settings.title_note == "(live, 1999 tour)"
        assert us.init_settings(["-i", "test.mp3", "--title_note", "  "]).title_note is None
        assert us.init_settings(["-i", "test.mp3", "--title_note", "-x-"]).title_note == "-x-"

    def test_in_the_help(self, capsys):
        from modules.common_print import print_help
        print_help()
        out = capsys.readouterr().out
        assert "--title_note" in out
        assert "the note takes at most 30 characters (#TITLE keeps all of" in out


class TestFileInput:
    def test_folder_and_files_get_the_note_the_song_lookup_does_not(self, tmp_path, monkeypatch):
        source = tmp_path / "Artist - Title.mp3"
        source.write_bytes(b"ID3")
        lookups = []

        def lookup(title, artist, duration=None):
            lookups.append((artist, title))
            return SongInfo(title="Title", artist="Artist")
        monkeypatch.setattr(us, "search_musicbrainz", lookup)
        monkeypatch.setattr(us, "is_video_file", lambda path: False)
        monkeypatch.setattr(us.settings, "input_file_path", str(source))
        monkeypatch.setattr(us.settings, "output_folder_path", str(tmp_path / "out"))
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        basename, folder, audio_path, media_info = us.infos_from_audio_video_input_file()
        assert basename == "Artist - Title [confidence on]"
        assert os.path.basename(folder) == "Artist - Title [confidence on]"
        assert audio_path == os.path.join(folder, "Artist - Title [confidence on].mp3")
        assert lookups == [("Artist", "Title")]
        assert media_info.title == "Title"  # what every later lookup uses


class TestVideoInput:
    def test_folder_gets_the_note_the_song_lookup_does_not(self, tmp_path):
        from src.modules.Audio import video_platform
        found = []

        def find_song(artist, title, video_title, duration=None, description=""):
            found.append((artist, title))
            return SongInfo(title="Title", artist="Artist")

        def download(url, basename, folder, *args):
            path = os.path.join(folder, f"{basename}.mp4")
            open(path, "wb").close()
            return path
        with patch.object(video_platform, "get_video_info", return_value={"title": "Artist - Title"}), \
                patch.object(video_platform, "find_song", side_effect=find_song), \
                patch.object(video_platform, "__download_video_with_audio", side_effect=download), \
                patch.object(video_platform, "separate_audio_video",
                             return_value=("audio.mp3", "video.mp4", "mp3", "mp4")), \
                patch.object(video_platform, "__download_thumbnail", return_value=None):
            basename, folder, _, media_info = video_platform.download_from_video_platform(
                "https://video.example/watch?v=x", str(tmp_path), title_note=NOTE)
        assert basename == "Artist - Title [confidence on]"
        assert os.path.basename(folder) == basename
        assert found == [("Artist", "Title")]
        assert media_info.title == "Title"

    def test_the_conversion_passes_the_note(self, monkeypatch):
        monkeypatch.setattr(us.settings, "input_file_path", "https://video.example/watch?v=x")
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        download = MagicMock(return_value=("b", "f", "a", MediaInfo(title="Title", artist="Artist")))
        monkeypatch.setattr(us, "download_from_video_platform", download)
        us.InitProcessData()
        assert download.call_args.kwargs["title_note"] == NOTE


class TestUltraStarTxtInput:
    def test_folder_gets_the_note_the_chart_keeps_its_title(self, tmp_path):
        chart = UltrastarTxtValue()
        chart.mp3, chart.artist, chart.title = "song.mp3", "Artist", "Title"
        source = tmp_path / "in"
        source.mkdir()
        (source / "song.txt").write_text("")
        (source / "song.mp3").write_bytes(b"audio")
        with patch("modules.Ultrastar.ultrastar_parser.parse", return_value=chart), \
                patch("modules.Ultrastar.ultrastar_parser._fetch_musicbrainz_cover") as cover:
            basename, folder, _, parsed, _ = parse_ultrastar_txt(
                str(source / "song.txt"), str(tmp_path / "out"), title_note=NOTE)
        assert basename == "Artist - Title [confidence on]"
        assert os.path.basename(folder) == basename
        assert parsed.title == "Title"
        # a cover found online is named like the folder
        assert cover.call_args.args[2] == basename

    def test_the_cover_lookup_uses_the_title_without_the_note(self, tmp_path):
        chart = UltrastarTxtValue()
        chart.artist, chart.title = "Artist", "Title"
        with patch("modules.musicbrainz_client.search_musicbrainz",
                   return_value=SongInfo(title="Title", artist="Artist")) as lookup:
            _fetch_musicbrainz_cover(chart, str(tmp_path), "Artist - Title [confidence on]")
        lookup.assert_called_once_with("Title", "Artist")

    def test_the_repitched_chart_gets_the_note_in_its_title(self, tmp_path):
        source = tmp_path / "song.txt"
        source.write_text("#TITLE:Title\n#ARTIST:Artist\n#BPM:100\n: 0 4 5 la\nE\n", encoding="utf-8")
        from modules.Midi.MidiSegment import MidiSegment
        out = create_ultrastar_txt_from_midi_segments(
            str(tmp_path), str(source), "Artist - Title [confidence on]",
            [MidiSegment("C4", 0.0, 1.0, "la")], title="Title [confidence on]")
        text = open(out, encoding="utf-8").read()
        assert "#TITLE:Title [confidence on]\n" in text
        assert "#ARTIST:Artist\n" in text


class TestChartTitle:
    def _media(self):
        return MediaInfo(title="Title", artist="Artist", bpm=120.0, language="en", audio_extension="mp3")

    def test_the_title_tag_gets_the_note(self, tmp_path):
        from modules.Midi.MidiSegment import MidiSegment
        media = self._media()
        out = create_ultrastar_txt_from_automation(
            "Artist - Title [confidence on]", str(tmp_path), [MidiSegment("C4", 0.0, 1.0, "la ")],
            media, FormatVersion.V1_2_0, False, "1.0", title_note=NOTE)
        text = open(out, encoding="utf-8").read()
        assert "#TITLE:Title [confidence on]\n" in text
        assert "#ARTIST:Artist\n" in text
        assert os.path.basename(out) == "Artist - Title [confidence on].txt"
        assert media.title == "Title"  # the media info stays clean

    def test_without_a_note_the_title_stays(self, tmp_path):
        from modules.Midi.MidiSegment import MidiSegment
        out = create_ultrastar_txt_from_automation(
            "Artist - Title", str(tmp_path), [MidiSegment("C4", 0.0, 1.0, "la ")],
            self._media(), FormatVersion.V1_2_0, False, "1.0")
        assert "#TITLE:Title\n" in open(out, encoding="utf-8").read()

    def test_the_conversion_passes_the_note_to_the_writer(self, monkeypatch, tmp_path):
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        monkeypatch.setattr(us.settings, "output_folder_path", str(tmp_path))
        monkeypatch.setattr(us.settings, "create_karaoke", False)
        monkeypatch.setattr(us.settings, "use_separated_vocal", False)
        monkeypatch.setattr(us.settings, "write_metadata_tags", False)
        monkeypatch.setattr(us.settings, "calculate_score", False)
        writer = MagicMock(return_value=str(tmp_path / "x.txt"))
        monkeypatch.setattr(us, "create_ultrastar_txt_from_automation", writer)
        process_data = ProcessData()
        process_data.basename = "Artist - Title [confidence on]"
        process_data.media_info = self._media()
        us.CreateUltraStarTxt(process_data)
        assert writer.call_args.kwargs["title_note"] == NOTE
        assert writer.call_args.args[3].title == "Title"

    def test_the_repitch_passes_the_noted_title(self, monkeypatch, tmp_path):
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        monkeypatch.setattr(us.settings, "ignore_audio", True)
        monkeypatch.setattr(us.settings, "create_karaoke", False)
        monkeypatch.setattr(us.settings, "use_separated_vocal", False)
        monkeypatch.setattr(us.settings, "write_metadata_tags", False)
        monkeypatch.setattr(us.settings, "calculate_score", False)
        writer = MagicMock(return_value=str(tmp_path / "x.txt"))
        monkeypatch.setattr(us, "create_ultrastar_txt_from_midi_segments", writer)
        process_data = ProcessData()
        process_data.basename = "Artist - Title [confidence on]"
        process_data.media_info = self._media()
        chart = UltrastarTxtValue()
        chart.title = "Title"
        process_data.parsed_file = chart
        us.CreateUltraStarTxt(process_data)
        assert writer.call_args.kwargs["title"] == "Title [confidence on]"


class TestLookupsKeepTheCleanTitle:
    def test_the_lyrics_lookup(self, monkeypatch):
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        monkeypatch.setattr(us.settings, "repository_plugins", False)
        process_data = ProcessData()
        process_data.media_info = MediaInfo(title="Title", artist="Artist")
        process_data.process_data_paths.whisper_audio_path = "x.wav"
        monkeypatch.setattr(us, "audio_length", lambda path: 200.0)
        with patch("modules.lyrics_sources.find_song_lyrics", return_value=None) as find:
            us._lookup_lyrics(process_data)
        assert find.call_args.args[:2] == ("Artist", "Title")


class TestInfoFile:
    def test_the_note_is_in_the_info_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(us.settings, "title_note", NOTE)
        us._write_settings_info_file(str(tmp_path), None, None)
        text = (tmp_path / "ultrasinger_parameter.info").read_text(encoding="utf-8")
        assert "Title note:               [confidence on]" in text

    def test_no_line_without_a_note(self, tmp_path):
        us._write_settings_info_file(str(tmp_path), None, None)
        assert "Title note" not in (tmp_path / "ultrasinger_parameter.info").read_text(encoding="utf-8")


class TestLongNames:
    LONG_TITLE = "A Very Long Song Title That Goes On And On Forever"

    def test_without_a_note_the_name_is_as_before(self):
        for artist, title in (("Artist", "Title"), ("Artist", self.LONG_TITLE), ("A/B", "What?")):
            assert os_helper.song_basename(artist, title) == os_helper.sanitize_filename(f"{artist} - {title}")
            assert os_helper.song_basename(artist, title, "  ") == os_helper.sanitize_filename(f"{artist} - {title}")

    def test_the_note_stays_whole_at_the_end(self):
        name = os_helper.song_basename("Some Artist", self.LONG_TITLE, NOTE)
        assert name.endswith(" [confidence on]")
        assert os_helper.utf16_len(name) <= os_helper.MAX_NAME_CHARS
        # the shortened head is told apart by its hash, as without a note
        other = os_helper.song_basename("Some Artist", self.LONG_TITLE + " Part Two", NOTE)
        assert other != name and other.endswith(" [confidence on]")

    def test_a_very_long_note_is_cut_at_its_share(self):
        note = "(live at a very long festival name in some city, 1999 tour, second night)"
        name = os_helper.song_basename("Artist", "Title", note)
        assert os_helper.utf16_len(name) <= os_helper.MAX_NAME_CHARS
        tail = name[len("Artist - Title "):]
        assert note.startswith(tail.rstrip(" .")[:10])
        assert os_helper.utf16_len(tail) <= os_helper.MAX_NOTE_NAME_CHARS

    def test_a_short_name_with_a_note_is_unchanged(self):
        assert os_helper.song_basename("Artist", "Title", NOTE) == "Artist - Title [confidence on]"


class TestChartThatHasTheNoteAlready:
    def test_without_title_note(self):
        assert os_helper.without_title_note("Title [confidence on]", NOTE) == "Title"
        assert os_helper.without_title_note("Title", NOTE) == "Title"
        assert os_helper.without_title_note("Title[confidence on]", NOTE) == "Title[confidence on]"
        assert os_helper.without_title_note("Title [confidence on]", "") == "Title [confidence on]"

    def _parse(self, tmp_path, folder_name, file_name, title, note):
        chart = UltrastarTxtValue()
        chart.mp3, chart.artist, chart.title = "song.mp3", "Artist", title
        source = tmp_path / folder_name
        source.mkdir()
        (source / file_name).write_text("")
        (source / "song.mp3").write_bytes(b"audio")
        with patch("modules.Ultrastar.ultrastar_parser.parse", return_value=chart),                 patch("modules.musicbrainz_client.search_musicbrainz",
                      return_value=SongInfo(title="x", artist="Artist")) as lookup:
            basename, _, _, parsed, _ = parse_ultrastar_txt(
                str(source / file_name), str(tmp_path / "out"), title_note=note)
        return basename, parsed, lookup

    def test_named_with_title_note(self, tmp_path):
        out = "Artist - Title [confidence on]"
        noted = "Title [confidence on]"
        assert os_helper.named_with_title_note(str(tmp_path / "x" / f"{out}.txt"), "Artist", noted, NOTE)
        assert os_helper.named_with_title_note(str(tmp_path / f"{out} (2)" / "song.txt"), "Artist", noted, NOTE)
        assert not os_helper.named_with_title_note(str(tmp_path / "Songs" / "song.txt"), "Artist", noted, NOTE)
        assert not os_helper.named_with_title_note(str(tmp_path / "x" / f"{out}.txt"), "Artist", "Title", NOTE)
        assert not os_helper.named_with_title_note(str(tmp_path / "x" / f"{out}.txt"), "Artist", noted, "")
        # as the names have it: without characters a file name cannot hold
        assert os_helper.named_with_title_note(str(tmp_path / "x" / "Artist - Song live 1-2.txt"),
                                               "Artist", "Song live: 1/2?", "live: 1/2?")

    def test_a_title_that_ends_with_the_note_by_itself_is_kept(self, tmp_path):
        basename, parsed, lookup = self._parse(tmp_path, "Songs", "song.txt", "Song (Live)", "(Live)")
        assert parsed.title == "Song (Live)"
        assert basename == "Artist - Song (Live) (Live)"
        lookup.assert_called_once_with("Song (Live)", "Artist")

    def test_an_earlier_output_in_a_numbered_folder(self, tmp_path):
        basename, parsed, lookup = self._parse(tmp_path, "Artist - Title [confidence on] (1)", "song.txt",
                                               "Title [confidence on]", NOTE)
        assert parsed.title == "Title"
        assert basename == "Artist - Title [confidence on]"

    def test_the_note_is_applied_once_and_the_lookup_gets_the_title(self, tmp_path):
        chart = UltrastarTxtValue()
        chart.mp3, chart.artist, chart.title = "song.mp3", "Artist", "Title [confidence on]"
        source = tmp_path / "Artist - Title [confidence on]"
        source.mkdir()
        (source / "song.txt").write_text("")
        (source / "song.mp3").write_bytes(b"audio")
        with patch("modules.Ultrastar.ultrastar_parser.parse", return_value=chart), \
                patch("modules.musicbrainz_client.search_musicbrainz",
                      return_value=SongInfo(title="Title", artist="Artist")) as lookup:
            basename, folder, _, parsed, _ = parse_ultrastar_txt(
                str(source / "song.txt"), str(tmp_path / "out"), title_note=NOTE)
        assert basename == "Artist - Title [confidence on]"
        assert parsed.title == "Title"
        lookup.assert_called_once_with("Title", "Artist")
        # the re-pitched chart's #TITLE gets the note once
        assert os_helper.noted_title(parsed.title, NOTE) == "Title [confidence on]"

    def test_another_note_is_kept_in_the_title(self, tmp_path):
        chart = UltrastarTxtValue()
        chart.mp3, chart.artist, chart.title = "song.mp3", "Artist", "Title [other]"
        source = tmp_path / "in"
        source.mkdir()
        (source / "song.txt").write_text("")
        (source / "song.mp3").write_bytes(b"audio")
        with patch("modules.Ultrastar.ultrastar_parser.parse", return_value=chart), \
                patch("modules.Ultrastar.ultrastar_parser._fetch_musicbrainz_cover"):
            basename, _, _, parsed, _ = parse_ultrastar_txt(
                str(source / "song.txt"), str(tmp_path / "out"), title_note=NOTE)
        assert parsed.title == "Title [other]"
        assert basename == "Artist - Title [other] [confidence on]"
