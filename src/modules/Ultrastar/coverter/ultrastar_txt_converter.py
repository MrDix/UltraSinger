import os
import re

from packaging import version

from modules import os_helper
from modules.Midi.MidiSegment import MidiSegment
from modules.ProcessData import ProcessData, MediaInfo
from modules.Ultrastar.coverter.ultrastar_converter import ultrastar_bpm_to_real_bpm
from modules.Ultrastar.coverter.ultrastar_midi_converter import ultrastar_to_midi_segments, \
    convert_midi_notes_to_ultrastar_notes
from modules.Ultrastar.ultrastar_txt import UltrastarTxtValue, FormatVersion
from modules.Ultrastar.ultrastar_writer import create_repitched_txt_from_ultrastar_data, format_separated_string, \
    create_ultrastar_txt, DEFAULT_LINEBREAK_TIMING
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted


def from_ultrastar_txt(ultrastar_txt: UltrastarTxtValue) -> ProcessData:
    """Converts an Ultrastar txt to ProcessData"""
    process_data = ProcessData()
    process_data.parsed_file = ultrastar_txt
    # todo: is this the real bpm? or calculate it from file?
    real_bpm = ultrastar_bpm_to_real_bpm(float(ultrastar_txt.bpm.replace(",", ".")))
    process_data.media_info = MediaInfo(
        title=ultrastar_txt.title,
        artist=ultrastar_txt.artist,
        year=ultrastar_txt.year,
        genre=ultrastar_txt.genre,
        language=ultrastar_txt.language,
        bpm=real_bpm
    )
    process_data.midi_segments = ultrastar_to_midi_segments(ultrastar_txt)

    return process_data


def create_ultrastar_txt_from_midi_segments(
        song_folder_output_path: str,
        input_file_path: str,
        basename: str,
        midi_segments: list[MidiSegment],
        cover: str | None = None,
        cover_url: str | None = None,
        title: str | None = None,
) -> str:
    """Create Ultrastar txt from Ultrastar data, as ``<basename>.txt`` (a name
    that is valid as a file name, like the song folder's); ``cover`` and
    ``cover_url`` (the cover in the song folder) are written into its header,
    and ``title`` (the title with a title note) as its #TITLE"""
    output_repitched_ultrastar = os.path.join(song_folder_output_path, basename + ".txt")
    ultrastar_note_numbers = convert_midi_notes_to_ultrastar_notes(midi_segments)

    create_repitched_txt_from_ultrastar_data(
        input_file_path,
        ultrastar_note_numbers,
        output_repitched_ultrastar,
        cover,
        cover_url,
        title,
    )
    return output_repitched_ultrastar


def create_ultrastar_txt_from_automation(
        basename: str,
        song_folder_output_path: str,
        midi_segments: list[MidiSegment],
        media_info: MediaInfo,
        format_version: FormatVersion,
        create_karaoke: bool,
        app_version: str,
        linebreak_timing: str = DEFAULT_LINEBREAK_TIMING,
        split_lines: bool = False,
        title_note: str | None = None,
):
    """Create Ultrastar txt from automation. Its #TITLE is the title of
    ``media_info`` with ``title_note`` after it (see ``os_helper.noted_title``)."""
    print(f"{ULTRASINGER_HEAD} Using UltraStar {blue_highlighted(f'Format Version {format_version.value}')}")

    ultrastar_txt = UltrastarTxtValue()
    ultrastar_txt.version = format_version.value
    if media_info.audio_extension is None:
        raise Exception("Missing Audio extension. It is required to create Ultrastar txt")
    ultrastar_txt.mp3 = basename + "." + media_info.audio_extension
    ultrastar_txt.audio = basename + "." + media_info.audio_extension
    # The stems are only there when the vocals were separated
    vocals = basename + " [Vocals]." + media_info.audio_extension
    ultrastar_txt.vocals = (
        vocals if os_helper.check_file_exists(os.path.join(song_folder_output_path, vocals)) else None
    )
    instrumental = basename + " [Instrumental]." + media_info.audio_extension
    ultrastar_txt.instrumental = (
        instrumental if os_helper.check_file_exists(os.path.join(song_folder_output_path, instrumental)) else None
    )
    if media_info.video_extension is not None:
        ultrastar_txt.video = basename + "." + media_info.video_extension
    ultrastar_txt.language = media_info.language
    cover = basename + " [CO].jpg"
    ultrastar_txt.cover = (
        cover if os_helper.check_file_exists(os.path.join(song_folder_output_path, cover)) else None
    )
    ultrastar_txt.creator = f"{ultrastar_txt.creator} {app_version}"

    # Additional data
    ultrastar_txt.title = os_helper.noted_title(media_info.title, title_note)
    ultrastar_txt.artist = media_info.artist
    if media_info.year is not None:
        ultrastar_txt.year = extract_year(media_info.year)
    if media_info.genre is not None:
        ultrastar_txt.genre = format_separated_string(media_info.genre)
    if media_info.video_url is not None:
        ultrastar_txt.videoUrl = media_info.video_url
    if media_info.cover_url is not None:
        ultrastar_txt.coverUrl = media_info.cover_url
    if media_info.music_key is not None:
        # todo: as list add here?
        ultrastar_txt.tags = f"key: {media_info.music_key}"

    ultrastar_file_output_path = os.path.join(song_folder_output_path, basename + ".txt")
    create_ultrastar_txt(
        midi_segments,
        ultrastar_file_output_path,
        ultrastar_txt,
        media_info.bpm,
        linebreak_timing,
        split_lines,
    )
    if create_karaoke and version.parse(format_version.value) < version.parse(FormatVersion.V1_1_0.value):
        title = basename + " [Karaoke]"
        # (with a title note: the whole note, which the file name may have cut)
        ultrastar_txt.title = (f"{media_info.artist} - {ultrastar_txt.title} [Karaoke]"
                               if os_helper.clean_title_note(title_note) else title)
        ultrastar_txt.mp3 = title + "." + media_info.audio_extension
        karaoke_output_path = os.path.join(song_folder_output_path, title)
        karaoke_txt_output_path = karaoke_output_path + ".txt"
        create_ultrastar_txt(
            midi_segments,
            karaoke_txt_output_path,
            ultrastar_txt,
            media_info.bpm,
            linebreak_timing,
            split_lines,
        )
    if version.parse(format_version.value) < version.parse(FormatVersion.V1_2_0.value):
        ultrastar_txt.videoUrl = media_info.video_url

    return ultrastar_file_output_path


# Todo: Isnt it MusicBrainz? + Sanitize when parsing UltraStar?
def extract_year(date: str) -> str:
    match = re.search(r'\b\d{4}\b', date)
    if match:
        return match.group(0)
    else:
        return date
