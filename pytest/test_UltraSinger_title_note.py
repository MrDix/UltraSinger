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
        assert "clear or change the note" in out


class TestFileInput:
    def test_folder_and_files_get_the_note_the_song_lookup_does_not(self, tmp_path, monkeypatch):
        source = tmp_path / "Artist - Title.mp3"
        source.write_bytes(b"ID3")
        lookups = []

        def lookup(title, artist, duration=None, fallback=False, **kwargs):
            # (a file without a video has no remembered name: the lookup may wait long)
            assert fallback is False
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

        def find_song(artist, title, video_title, duration=None, description="", video_id=""):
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
        lookup.assert_called_once_with("Title", "Artist", fallback=True)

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


class TestUltraStarTxtTitleAsItIs:
    """For a txt input the chart's title is taken as it is and gets the note once."""

    def test_a_title_that_ends_with_the_note_text(self, tmp_path):
        chart = UltrastarTxtValue()
        chart.mp3, chart.artist, chart.title = "song.mp3", "Artist", "Song (Live)"
        source = tmp_path / "Artist - Song (Live)"
        source.mkdir()
        (source / "Artist - Song (Live).txt").write_text("")
        (source / "song.mp3").write_bytes(b"audio")
        with patch("modules.Ultrastar.ultrastar_parser.parse", return_value=chart), \
                patch("modules.musicbrainz_client.search_musicbrainz",
                      return_value=SongInfo(title="x", artist="Artist")) as lookup:
            basename, folder, _, parsed, _ = parse_ultrastar_txt(
                str(source / "Artist - Song (Live).txt"), str(tmp_path / "out"), title_note="(Live)")
        assert parsed.title == "Song (Live)"
        lookup.assert_called_once_with("Song (Live)", "Artist", fallback=True)
        assert basename == "Artist - Song (Live) (Live)"
        assert os.path.basename(folder) == basename
        assert os_helper.noted_title(parsed.title, "(Live)") == "Song (Live) (Live)"  # the #TITLE

    def test_the_repitched_title_tag(self, tmp_path):
        source = tmp_path / "Artist - Song (Live).txt"
        source.write_text("#TITLE:Song (Live)\n#ARTIST:Artist\n#BPM:100\n: 0 4 5 la\nE\n", encoding="utf-8")
        from modules.Midi.MidiSegment import MidiSegment
        out = create_ultrastar_txt_from_midi_segments(
            str(tmp_path), str(source), "Artist - Song (Live) (Live)",
            [MidiSegment("C4", 0.0, 1.0, "la")], title=os_helper.noted_title("Song (Live)", "(Live)"))
        assert "#TITLE:Song (Live) (Live)\n" in open(out, encoding="utf-8").read()


class TestControlCharactersOnTheCommandLine:
    def test_removed(self):
        assert os_helper.clean_title_note(f"[a{chr(0)}b]{chr(31)}") == "[a b]"
        assert us.init_settings(["-i", "test.mp3", "--title_note", chr(0)]).title_note is None

    def test_invisible_characters_of_a_text_are_kept(self):
        """Format characters (a zero-width non-joiner in a word, the joiner of an emoji
        sequence) and characters of any Unicode version stay; line separators do not."""
        from gui.config import clean_title_note as gui_clean

        zwnj, zwj = chr(0x200C), chr(0x200D)
        for note in (f"mi{zwnj}xa", f"{chr(0x1F468)}{zwj}{chr(0x1F469)}", f"{chr(0x1FAE9)} [x]"):
            assert os_helper.clean_title_note(note) == note
            assert gui_clean(note) == note
        for separator in (chr(0x2028), chr(0x2029), chr(0xD800)):
            assert os_helper.clean_title_note(f"a{separator}b") == "a b"
            assert gui_clean(f"a{separator}b") == "a b"


class TestMetadataTagsOfATxtInput:
    def test_the_main_audio_of_the_chart_is_tagged(self, monkeypatch, tmp_path):
        """Its name is the one the chart refers to, not the song folder's."""
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"ID3")
        (tmp_path / "chart cover.jpg").write_bytes(b"jpg")
        monkeypatch.setattr(us.settings, "output_folder_path", str(tmp_path))
        process_data = ProcessData()
        process_data.basename = "Artist - Title [confidence on]"
        process_data.media_info = MediaInfo(title="Title", artist="Artist", audio_extension="mp3")
        process_data.process_data_paths.audio_output_file_path = str(audio)
        chart = UltrastarTxtValue()
        chart.cover = "chart cover.jpg"
        process_data.parsed_file = chart
        tagged = []
        monkeypatch.setattr("modules.Audio.metadata_writer.write_metadata_to_audio",
                            lambda path, **kwargs: tagged.append((path, kwargs)) or True)
        us._write_metadata_tags(process_data)
        assert [path for path, _ in tagged] == [str(audio)]
        assert tagged[0][1]["title"] == "Title"
        assert tagged[0][1]["cover_image_path"] == str(tmp_path / "chart cover.jpg")

    def test_an_audio_outside_the_song_folder_is_not_tagged(self, monkeypatch, tmp_path):
        outside = tmp_path / "library" / "song.mp3"
        outside.parent.mkdir()
        outside.write_bytes(b"ID3")
        folder = tmp_path / "out"
        folder.mkdir()
        monkeypatch.setattr(us.settings, "output_folder_path", str(folder))
        process_data = ProcessData()
        process_data.basename = "Artist - Title"
        process_data.media_info = MediaInfo(title="Title", artist="Artist", audio_extension="mp3")
        process_data.process_data_paths.audio_output_file_path = str(outside)
        tagged = []
        monkeypatch.setattr("modules.Audio.metadata_writer.write_metadata_to_audio",
                            lambda path, **kwargs: tagged.append(path) or True)
        us._write_metadata_tags(process_data)
        assert tagged == []

    @pytest.mark.parametrize("cover", ["../private.jpg", "sub/../../private.jpg", "."])
    def test_a_chart_cover_outside_the_song_folder_is_never_embedded(self, monkeypatch, tmp_path, cover):
        (tmp_path / "private.jpg").write_bytes(b"secret")
        folder = tmp_path / "out"
        folder.mkdir()
        audio = folder / "song.mp3"
        audio.write_bytes(b"ID3")
        monkeypatch.setattr(us.settings, "output_folder_path", str(folder))
        process_data = ProcessData()
        process_data.basename = "Artist - Title [x]"
        process_data.media_info = MediaInfo(title="Title", artist="Artist", audio_extension="mp3")
        process_data.process_data_paths.audio_output_file_path = str(audio)
        chart = UltrastarTxtValue()
        chart.cover = cover
        process_data.parsed_file = chart
        tagged = []
        monkeypatch.setattr("modules.Audio.metadata_writer.write_metadata_to_audio",
                            lambda path, **kwargs: tagged.append(kwargs) or True)
        us._write_metadata_tags(process_data)
        assert len(tagged) == 1
        assert all("private" not in str(value) for value in tagged[0].values())
        assert tagged[0].get("cover_image_path") is None

    def test_a_chart_cover_in_a_subfolder_is_embedded(self, monkeypatch, tmp_path):
        folder = tmp_path / "out"
        (folder / "covers").mkdir(parents=True)
        (folder / "covers" / "front.jpg").write_bytes(b"jpg")
        audio = folder / "song.mp3"
        audio.write_bytes(b"ID3")
        monkeypatch.setattr(us.settings, "output_folder_path", str(folder))
        process_data = ProcessData()
        process_data.basename = "Artist - Title [x]"
        process_data.media_info = MediaInfo(title="Title", artist="Artist", audio_extension="mp3")
        process_data.process_data_paths.audio_output_file_path = str(audio)
        chart = UltrastarTxtValue()
        chart.cover = "covers/front.jpg"
        process_data.parsed_file = chart
        tagged = []
        monkeypatch.setattr("modules.Audio.metadata_writer.write_metadata_to_audio",
                            lambda path, **kwargs: tagged.append(kwargs) or True)
        us._write_metadata_tags(process_data)
        assert os.path.samefile(tagged[0]["cover_image_path"], folder / "covers" / "front.jpg")


class TestKaraokeChart:
    def test_the_karaoke_title_has_the_whole_note(self, tmp_path):
        from modules.Midi.MidiSegment import MidiSegment
        note = "(live at a very long festival name in some city, 1999 tour)"
        media = MediaInfo(title="Title", artist="Artist", bpm=120.0, language="en", audio_extension="mp3")
        basename = os_helper.song_basename("Artist", "Title", note)
        create_ultrastar_txt_from_automation(
            basename, str(tmp_path), [MidiSegment("C4", 0.0, 1.0, "la ")],
            media, FormatVersion.V1_0_0, True, "1.0", title_note=note)
        karaoke = (tmp_path / f"{basename} [Karaoke].txt").read_text(encoding="utf-8")
        assert f"#TITLE:Artist - Title {note} [Karaoke]" in karaoke
        assert f"#MP3:{basename} [Karaoke].mp3" in karaoke

    def test_without_a_note_the_karaoke_title_is_as_before(self, tmp_path):
        from modules.Midi.MidiSegment import MidiSegment
        media = MediaInfo(title="Title", artist="Artist", bpm=120.0, language="en", audio_extension="mp3")
        create_ultrastar_txt_from_automation(
            "Artist - Title", str(tmp_path), [MidiSegment("C4", 0.0, 1.0, "la ")],
            media, FormatVersion.V1_0_0, True, "1.0")
        karaoke = (tmp_path / "Artist - Title [Karaoke].txt").read_text(encoding="utf-8")
        assert "#TITLE:Artist - Title [Karaoke]" in karaoke
