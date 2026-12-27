"""UltraSinger uses AI to automatically create UltraStar song files"""

import copy
import getopt
import importlib.util
import logging
import math
import os
import sys
import warnings

# Suppress noisy third-party warnings that fire at import time.
# Must run before any transitive imports of requests, torchaudio, pyannote, etc.
warnings.filterwarnings("ignore", module="requests")
warnings.filterwarnings("ignore", module="pyannote")
warnings.filterwarnings("ignore", module="pydub")
warnings.filterwarnings("ignore", message="In 2\\.9.*torchaudio\\.save_with_torchcodec")

# Reconfigure console streams to UTF-8 on Windows to prevent UnicodeEncodeError
# when printing non-ASCII characters (e.g. ♪ from Whisper transcriptions)
if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

# With the ROCm build of PyTorch and several AMD GPUs: use the one with the
# most memory. Must run before anything initializes the GPU.
from modules.DeviceDetection.rocm_device import select_rocm_device

select_rocm_device(argv=sys.argv[1:])

import librosa
import soundfile as sf

from packaging import version

from modules import os_helper
from modules.init_interactive_mode import init_settings_interactive
from modules.Audio.denoise import denoise_vocal_audio
from modules.Audio.separation import (
    AudioSeparatorModel,
    DemucsModel,
    SeparatorBackend,
    separate_vocal_from_audio,
)
from modules.Audio.vocal_chunks import (
    create_audio_chunks_from_transcribed_data,
    create_audio_chunks_from_ultrastar_data,
)
from modules.Audio.key_detector import detect_key_from_audio, get_allowed_notes_for_key
from modules.Audio.silence_processing import remove_silence_from_transcription_data, mute_no_singing_parts
from modules.Audio.convert_audio import convert_audio_to_mono_wav, convert_audio_format
from modules.Audio.video_platform import (
    DownloadLimits,
    download_from_video_platform,
    strip_unmatched_suffixes,
)
from modules.Audio.bpm import get_bpm_from_file
from modules.name_matching import is_special_version, with_cover_mark, with_live_mark

from modules.console_colors import (
    ULTRASINGER_HEAD,
    blue_highlighted,
    gold_highlighted,
    red_highlighted,
    green_highlighted,
    cyan_highlighted,
    bright_green_highlighted,
)
from modules.Midi.midi_creator import (
    create_midi_segments_from_transcribed_data,
    create_repitched_midi_segments_from_ultrastar_txt,
    apply_octave_shift,
    correct_global_octave,
    correct_octave_outliers,
    enforce_octave_consistency,
    segment_midis,
    snap_isolated_octave_spikes,
    correct_vocal_center,
    join_held_repeats,
    create_midi_file,
)
from modules.Confidence import pipeline_numbers
from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.note_length_calculator import get_thirtytwo_note_second, get_sixteenth_note_second
from modules.Pitcher.Pitcher import (
    get_pitch_with_file,
)
from modules.Pitcher.pitched_data import PitchedData
from modules.Pitcher.pitch_change_splitter import split_notes_and_words_at_pitch_changes
from modules.note_models import choice as note_model_choice, entry as note_model_entry, store as note_model_store
from modules.Pitcher.pitch_context import (
    DEFAULT_STRENGTH as PITCH_CONTEXT_DEFAULT,
    STRENGTH_CHOICES as PITCH_CONTEXT_STRENGTHS,
    STRENGTH_OFF as PITCH_CONTEXT_OFF,
)
from modules.Speech_Recognition import singing_aligner
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult
from modules.Speech_Recognition.hyphenation import (
    hyphenate_each_word,
)
from modules.Speech_Recognition.Whisper import transcribe_with_whisper
from modules.Speech_Recognition.qwen3_asr import (
    PIECE_SECONDS as QWEN3_PIECE_SECONDS,
    QWEN3_MODEL,
    QWEN3_SIZE,
    TRANSCRIBERS,
    QwenFailed,
    QwenUnavailable,
    TranscriberChoice,
    choose_transcriber,
    transcribe_with_qwen3,
)
from modules.Speech_Recognition.text_language import CONFIDENT_AUDIO_LANGUAGE, check_lyrics_language
from modules.Speech_Recognition.remote_stt import (
    GEMINI_API_BASE_URL,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI_COMPATIBLE,
    PROVIDERS as REMOTE_STT_PROVIDERS,
    gemini_model_id,
    gives_word_times,
)
from modules.Ultrastar import (
    ultrastar_writer,
)
from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.Speech_Recognition.sung_text import sung_words
from modules.Speech_Recognition.Whisper import WhisperModel
from modules.Ultrastar.ultrastar_score_calculator import Score, calculate_score_points
from modules.Ultrastar.ultrastar_txt import FILE_ENCODING, FormatVersion
from modules.Ultrastar.coverter.ultrastar_txt_converter import from_ultrastar_txt, \
    create_ultrastar_txt_from_midi_segments, create_ultrastar_txt_from_automation
from modules.Ultrastar.ultrastar_parser import parse_ultrastar_txt
from modules.common_print import print_support, print_help, print_version
from modules import conversion_cache
from modules.os_helper import check_file_exists, get_unused_song_output_dir
from modules.plot import create_plots
from modules.musicbrainz_client import search_musicbrainz
from modules.sheet import create_sheet
from modules.ProcessData import ProcessData, ProcessDataPaths, MediaInfo
from modules.DeviceDetection.device_detection import (
    auto_whisper_batch_size,
    check_gpu_support,
    gpu_unusable,
    release_gpu_memory,
)
from modules.Image.image_helper import save_image
from modules.ffmpeg_helper import (
    is_ffmpeg_available,
    get_duration,
    get_ffmpeg_and_ffprobe_paths,
    is_video_file,
    separate_audio_video,
    convert_to_ultrastar_format,
)

from Settings import Settings

settings = Settings()


def add_hyphen_to_data(
        transcribed_data: list[TranscribedData], hyphen_words: list[list[str]]
):
    """Add hyphen to transcribed data return new data list"""
    new_data = []

    for i, data in enumerate(transcribed_data):
        if not hyphen_words[i]:
            new_data.append(data)
        else:
            chunk_duration = data.end - data.start
            chunk_duration = chunk_duration / (len(hyphen_words[i]))

            next_start = data.start
            for j in enumerate(hyphen_words[i]):
                hyphenated_word_index = j[0]
                dup = copy.copy(data)
                dup.start = next_start
                next_start = data.end - chunk_duration * (
                        len(hyphen_words[i]) - 1 - hyphenated_word_index
                )
                dup.end = next_start
                dup.word = hyphen_words[i][hyphenated_word_index]
                dup.is_hyphen = True
                if hyphenated_word_index == len(hyphen_words[i]) - 1:
                    dup.is_word_end = True
                else:
                    dup.is_word_end = False
                new_data.append(dup)

    return new_data



def remove_unecessary_punctuations(transcribed_data: list[TranscribedData]) -> None:
    """Remove unecessary punctuations from transcribed data"""
    punctuation = ".,"
    for i, data in enumerate(transcribed_data):
        data.word = data.word.translate({ord(i): None for i in punctuation})


def audio_length(path: str) -> float | None:
    """Length of an audio file in seconds, or None when it cannot be read."""
    try:
        return float(sf.info(path).duration)
    except Exception:  # noqa: BLE001 - the length only picks among found lyrics
        return None


def run() -> tuple[str, Score, Score]:
    """The processing function of this program"""
    #List selected options (can add more later)
    if settings.keep_numbers:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Numbers will be transcribed as numerics (i.e. 1, 2, 3, etc.)')}")
    if settings.create_plot:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Plot will be created')}")
    if settings.keep_cache:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Cache folder will be kept in the song folder')}")
    if settings.cache_folder:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Cache folders are made in {settings.cache_folder}')}")
    if settings.create_audio_chunks:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Audio chunks will be created')}")
    if not settings.create_karaoke:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Karaoke txt will not be created')}")
    if not settings.use_separated_vocal:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Vocals will not be separated')}")
    if not settings.hyphenation:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Hyphenation will not be applied')}")
    if settings.quantize_to_key:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Notes will be quantized to the detected musical key')}")
    if settings.bpm_override is not None:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'BPM override: {settings.bpm_override}')}")
    if settings.octave_shift is not None:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Octave shift: {settings.octave_shift:+d}')}")
    if not settings.lyrics_lookup:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Lyrics lookup disabled')}")
    if settings.lyrics_file:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Lyrics from the file {settings.lyrics_file}')}")
    if settings.llm_correct_lyrics:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'LLM lyric correction enabled (model: {settings.llm_model})')}")
    if settings.remote_stt:
        _print_remote_stt_option()
    if settings.syllable_split:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Syllable-level note splitting enabled')}")
    if settings.vocal_gap_fill:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Vocal gap fill enabled')}")
    if settings.pitch_change_split:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Pitch-change split enabled')}")
    if settings.linebreak_timing != ultrastar_writer.DEFAULT_LINEBREAK_TIMING:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Line break timing: {settings.linebreak_timing}')}")
    if not settings.split_lines:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Line splitting disabled')}")
    if not settings.notes_without_lyrics:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} "
              f"{cyan_highlighted('Every model note gets lyrics (no notes without lyrics)')}")
    if not settings.join_held_repeats:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} "
              f"{cyan_highlighted('Hold notes on the pitch of the note before are not joined')}")
    if settings.disable_reference_lyrics:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Reference-lyrics-first pipeline disabled')}")
    if settings.pitch_notes:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Pitch-based note generation enabled (notes from pitch contour)')}")
    # Where the notes come from is decided here, once: the installation of the
    # downloadable model can change while the conversion runs
    note_model = _note_model()
    if note_model.problem:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {note_model.problem} - "
              f"{_note_model_name(note_model.source)}")
    if note_model.source == note_model_choice.OWN:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Model-based note segmentation: {os.path.basename(settings.segmentation_model)}')}")
    elif note_model.source == note_model_choice.REPOSITORY:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Model-based note segmentation: model from repository {settings.segmentation_model_repo}')}")
    elif note_model.source == note_model_choice.DOWNLOADED:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Notes from {note_model_entry.TITLE}')}")
    elif settings.note_model == note_model_choice.NONE:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Notes follow the word timing (no note model)')}")
    if (settings.pitch_context != PITCH_CONTEXT_OFF and not _pitch_context_cannot_apply()
            and not _pitch_context_model_optional()):  # (told once the repository had the model)
        _print_pitch_context_option()
    if settings.repository_plugins:
        if _model_repository():
            print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Plugins from repository {_model_repository()}')}")
        else:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} --repository_plugins has no effect without a "
                  f"repository (--segmentation_model_repo)")
    if settings.golden_notes:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Golden note generation enabled')}")
    if settings.vocal_runs_as_notes:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Vocal runs, riffs and acrobatics as notes (harder)')}")
    if settings.write_settings_info:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Settings info file will be written')}")

    if settings.chart_confidence and settings.chart_confidence_model:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Chart confidence: {os.path.basename(settings.chart_confidence_model)}')}")
    if settings.whisper_align_model:
        pass  # a model of the user's own aligns the words, a singing aligner is not used
    elif not settings.singing_aligner:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted('Words are aligned with the default model (no singing aligner)')}")
    elif settings.singing_aligner_model:
        print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Singing aligner: {os.path.basename(os.path.normpath(settings.singing_aligner_model))}')}")

    # (the numbers the steps note about their work are those of this conversion)
    pipeline_numbers.reset()
    singing_aligner.configure(settings.singing_aligner, settings.singing_aligner_model, _model_repository(),
                              settings.segmentation_model_token)

    # (before anything is downloaded or made)
    lyrics_of_option = _check_lyrics_options()

    process_data = InitProcessData()
    process_data.lyrics_file, process_data.own_lyrics = _own_lyrics(lyrics_of_option)

    process_data.process_data_paths.cache_folder_path = setup_cache_folder()

    # Create process audio — two separate paths:
    # whisper_audio_path: un-muted mono for Whisper, BPM, key detection
    # processing_audio_path: muted for pitch detection (SwiftF0)
    whisper_audio_path, pitch_audio_path = CreateProcessAudio(process_data)
    process_data.process_data_paths.whisper_audio_path = whisper_audio_path
    process_data.process_data_paths.processing_audio_path = pitch_audio_path

    # Get BPM — manual override takes precedence over auto-detection and .txt BPM
    if settings.bpm_override is not None:
        process_data.media_info.bpm = settings.bpm_override
        print(f"{ULTRASINGER_HEAD} Using manual BPM: {blue_highlighted(str(settings.bpm_override))}")
    elif not settings.input_file_is_ultrastar_txt:
        # Auto-detect from wav file (use un-muted audio — muting can distort librosa.tempo)
        process_data.media_info.bpm = get_bpm_from_file(process_data.process_data_paths.whisper_audio_path)

    # Detect key (use un-muted audio)
    detected_key, detected_mode = detect_key_from_audio(process_data.process_data_paths.whisper_audio_path)
    if process_data.media_info.music_key is None:
        process_data.media_info.music_key = f"{detected_key} {detected_mode}"

    # Remote speech-to-text replaces the local transcription: that only runs
    # (as the fallback below) when neither found lyrics nor the remote text
    # could be aligned
    remote_first = (not settings.ignore_audio and settings.remote_stt
                    and not settings.disable_reference_lyrics)
    # A provider without word times (the hosted multimodal model) replaces only
    # the text: the local transcription runs as without remote speech-to-text
    # (also for the language), its words place the lines of plain lyrics and of
    # the remote text, and the remote text makes the notes only when no found
    # lyrics could be aligned. From here on, remote_first means a provider that
    # replaces the local transcription (the OpenAI-compatible one).
    remote_text_only = remote_first and not gives_word_times(settings.remote_stt_provider)
    remote_first = remote_first and not remote_text_only

    # Audio transcription
    # Language: --language, else the one the transcription detects (when it
    # runs); until then, and when it is skipped, a fast detection with Whisper
    # tiny, or the video platform metadata for synced lyrics unless a remote
    # speech-to-text provider replaces the local transcription (remote_first;
    # the hosted-model provider does not, it follows the path without remote
    # speech-to-text)
    if settings.language is not None:
        process_data.media_info.language = settings.language
        print(
            f"{ULTRASINGER_HEAD} Language set: "
            f"{blue_highlighted(settings.language)} (--language)"
        )
    elif process_data.media_info.language and remote_first:
        print(
            f"{ULTRASINGER_HEAD} Video platform language metadata "
            f"{blue_highlighted(process_data.media_info.language)} is not used with remote "
            f"speech-to-text that replaces the local transcription: the language is detected "
            f"from the singing"
        )
    elif process_data.media_info.language:
        # Video platform metadata language already set by download_from_video_platform()
        print(
            f"{ULTRASINGER_HEAD} Using video platform language metadata: "
            f"{blue_highlighted(process_data.media_info.language)}"
        )
    lyrics_lookup_result = None
    llm_result = None
    whisper_skipped = False
    # Track language source for info file
    _lang_source = (
        "manual" if settings.language is not None
        else "video_platform" if process_data.media_info.language
        else "pending"  # will be set to "whisper_fast" or "transcription" later
    )
    _initial_language = None  # tracks pre-correction language
    _reference_recovered = False  # tracks recovery after language correction
    _remote_stt_used = False  # tracks whether remote STT supplied the lyrics text
    _remote_stt_words_used = False  # whether its words placed the lines of the plain lyrics
    _remote_stt_answer = None  # when it was asked: "answered" or "failed"
    _plain_lyrics_used = False  # tracks whether aligned plain lyrics made the notes
    _plain_lyrics_placement = None  # how their lines were placed (PlainLyricsPlacement)

    # Early LRCLIB lookup: if synced lyrics are available, we can skip the
    # expensive Whisper transcription entirely (~2 min saved per song).
    # Language detection uses Whisper tiny (~2-3s) when not explicitly set.
    if (not settings.ignore_audio
            and not settings.disable_reference_lyrics
            and _lyrics_wanted(process_data)):
        try:
            early_lyrics_info = _lookup_lyrics(process_data)
            # (kept for the lookup of the transcription: the same search, of the same audio)
            process_data.lyrics_found = early_lyrics_info
            early_synced = early_lyrics_info.synced_lyrics if early_lyrics_info is not None else None
            if early_synced or (early_lyrics_info is not None and early_lyrics_info.plain_lyrics):
                process_data.lyrics_source = getattr(early_lyrics_info, "source", "LRCLIB")
            # Plain lyrics are kept here when they can make the notes before a
            # transcription: when the synced ones fail to align, or instead of
            # the remote text. Otherwise the transcription's own lookup takes them.
            early_plain = (early_lyrics_info.plain_lyrics
                           if early_lyrics_info is not None and (early_synced or remote_first) else None)
            if early_synced or early_plain:
                # Detect language if not explicitly set and no video platform hint.
                # Platform metadata is deliberately NOT trusted for rejecting
                # lyrics: it reflects upload settings and is often a default
                # (e.g. "en") for songs in other languages. With a remote
                # speech-to-text provider that replaces the local transcription
                # (remote_first: the OpenAI-compatible one) it is not used at all:
                # no transcription replaces it later, and plain lyrics or the
                # remote text have no line times that would show a wrong
                # alignment. The hosted-model provider follows the path without
                # remote speech-to-text here.
                language_is_confident = settings.language is not None
                if (process_data.media_info.language is None
                        or (remote_first and _lang_source == "video_platform")):
                    from modules.Speech_Recognition.Whisper import detect_language_with_confidence
                    process_data.media_info.language, probability = detect_language_with_confidence(
                        process_data.process_data_paths.whisper_audio_path,
                        device=settings.pytorch_device,
                        compute_type=settings.whisper_compute_type,
                    )
                    language_is_confident = probability >= CONFIDENT_AUDIO_LANGUAGE
                    _lang_source = "whisper_fast"
            if early_synced:
                # Lyrics in another language than the (confidently known) sung
                # language are another version of the song - aligning them
                # would put wrong words onto the vocals.
                use_lyrics, lyrics_language = _lyrics_language_check(
                    early_lyrics_info, early_synced, process_data.media_info.language, language_is_confident,
                )
                if not use_lyrics:
                    process_data.synced_lyrics_other_language = lyrics_language
                    print(
                        f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the found synced lyrics are in "
                        f"{blue_highlighted(lyrics_language)}, not in the sung language "
                        f"({blue_highlighted(process_data.media_info.language)}) — ignoring them"
                    )
                else:
                    if lyrics_language:
                        print(
                            f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the lyrics look like "
                            f"{blue_highlighted(lyrics_language)} while the song language was detected as "
                            f"{blue_highlighted(process_data.media_info.language)}; if the result is poor, "
                            f"set the language with --language"
                        )
                    process_data.synced_lyrics = early_synced
                    process_data.synced_lyrics_length = early_lyrics_info.duration
                    whisper_skipped = True
                    print(
                        f"{ULTRASINGER_HEAD} "
                        f"{cyan_highlighted('Synced lyrics found — skipping the transcription')}"
                        + (" (it may run to check their times)"
                           if settings.check_synced_lyrics and not remote_first else "")
                    )
                    pipeline_numbers.note(pipeline_numbers.SYNCED_LYRICS_FOUND)
            if early_plain and (whisper_skipped or remote_first):
                use_lyrics, lyrics_language = _lyrics_language_check(
                    early_lyrics_info, early_plain, process_data.media_info.language, language_is_confident,
                )
                if use_lyrics:
                    if lyrics_language:
                        print(
                            f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the plain lyrics look like "
                            f"{blue_highlighted(lyrics_language)} while the song language was detected as "
                            f"{blue_highlighted(process_data.media_info.language)}; if the result is poor, "
                            f"set the language with --language"
                        )
                    process_data.plain_lyrics = early_plain
                else:
                    print(
                        f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the found plain lyrics are in "
                        f"{blue_highlighted(lyrics_language)}, not in the sung language "
                        f"({blue_highlighted(process_data.media_info.language)}) — ignoring them"
                    )
        except Exception as e:
            print(f"{ULTRASINGER_HEAD} Early lyrics lookup failed: {e}")

    if remote_first and not whisper_skipped:
        whisper_skipped = True
        print(
            f"{ULTRASINGER_HEAD} "
            f"{cyan_highlighted('Remote speech-to-text is on — found lyrics or the remote text make the notes; the local transcription only runs when neither can be aligned')}"
        )

    if not settings.ignore_audio and not whisper_skipped:
        lyrics_lookup_result, llm_result = TranscribeAudio(process_data)
        # Without --language, the language the transcription detected replaces
        # the video platform metadata and the fast detection
        if settings.language is None:
            _lang_source = "transcription"

    # Onset correction — snap note starts to audio onsets for better timing
    if not settings.ignore_audio and not whisper_skipped and settings.onset_correction:
        try:
            from modules.Audio.onset_correction import detect_vocal_onsets, snap_to_onsets
            onset_times = detect_vocal_onsets(
                process_data.process_data_paths.whisper_audio_path
            )
            process_data.transcribed_data = snap_to_onsets(
                process_data.transcribed_data, onset_times
            )
        except Exception as e:
            print(f"{ULTRASINGER_HEAD} Onset correction skipped: {e}")

    # Split syllables into segments (skip when Whisper was skipped — no transcribed_data yet)
    if not settings.ignore_audio and not whisper_skipped:
        process_data.transcribed_data = split_syllables_into_segments(process_data.transcribed_data,
                                                                  process_data.media_info.bpm)

    # Pitch audio
    process_data.pitched_data = pitch_audio(process_data.process_data_paths)

    # Fill vocal gaps (skip when Whisper was skipped — no transcribed_data yet)
    if not settings.ignore_audio and not whisper_skipped and settings.vocal_gap_fill:
        try:
            from modules.Audio.vocal_gap_fill import fill_vocal_gaps
            process_data.transcribed_data = fill_vocal_gaps(
                process_data.transcribed_data, process_data.pitched_data
            )
        except Exception as e:
            print(f"{ULTRASINGER_HEAD} Vocal gap fill skipped: {e}")

    # Allowed keys for quantization
    allowed_notes_for_key = None
    if settings.quantize_to_key and not settings.ignore_audio:
        allowed_notes_for_key = get_allowed_notes_for_key(detected_key, detected_mode)

    # Create Midi_Segments
    reference_first_used = False
    if not settings.ignore_audio:
        # Reference-Lyrics-First pipeline: use LRCLIB synced lyrics + forced alignment
        # when available (produces dramatically better lyrics coverage and timing)
        if process_data.synced_lyrics and not settings.disable_reference_lyrics:
            try:
                ref_language = process_data.media_info.language
                if not ref_language:
                    ref_language = "en"
                    print(
                        f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} "
                        f"Language unknown — falling back to English alignment model"
                    )
                ref_segments = _align_synced_lyrics(process_data, ref_language, allowed_notes_for_key)
                if ref_segments:
                    process_data.midi_segments = ref_segments
                    reference_first_used = True
                    # Rebuild transcribed_data to match reference-derived segments
                    process_data.transcribed_data = [
                        TranscribedData(
                            word=seg.word,
                            start=seg.start,
                            end=seg.end,
                            confidence=1.0,
                            is_word_end=not seg.word.strip().startswith("~"),
                        )
                        for seg in process_data.midi_segments
                    ]
            except Exception as e:
                print(f"{ULTRASINGER_HEAD} Reference-first pipeline failed: {e}")
                print(f"{ULTRASINGER_HEAD} Falling back to standard pipeline")

        # Remote speech-to-text replaces the local transcription. It is asked
        # once, when no synced lyrics made the notes: its words give plain
        # lyrics their line times, and its text makes the notes when no
        # lyrics could be aligned (below)
        remote_transcription = None
        if not reference_first_used and remote_first:
            remote_transcription, _lang_source = _transcribe_remote(process_data, _lang_source)
            _remote_stt_answer = "answered" if remote_transcription is not None else "failed"

        # Fallback: Plain lyrics alignment when no synced lyrics available.
        # The words of the transcription, or of a remote speech-to-text
        # provider that replaces it, give their lines times; there are none when the transcription was skipped
        # for synced lyrics found before it that failed to align. The text of
        # synced lyrics of another recording waits for these words: they place
        # its lines, and (those of the local transcription) sing what it does not have
        if (not reference_first_used and process_data.plain_lyrics and not settings.disable_reference_lyrics
                and not (process_data.synced_lyrics_other_recording and not process_data.transcription_words
                         and remote_transcription is None)):
            try:
                ref_language = process_data.media_info.language
                if not ref_language:
                    ref_language = "en"
                    print(
                        f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} "
                        f"Language unknown — falling back to English alignment model"
                    )
                plain_segments, plain_placement, remote_words = _align_plain_lyrics(
                    process_data, ref_language, allowed_notes_for_key, remote_transcription)
                if plain_segments:
                    process_data.midi_segments = plain_segments
                    reference_first_used = True
                    _plain_lyrics_used = True
                    _plain_lyrics_placement = plain_placement
                    _remote_stt_words_used = remote_words and plain_placement.line_by_line
                    process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)
            except Exception as e:
                print(f"{ULTRASINGER_HEAD} Plain lyrics alignment failed: {e}")
                print(f"{ULTRASINGER_HEAD} Falling back to standard pipeline")

        # A remote text without word times, placed by the words of the local
        # transcription (it ran: no synced lyrics were found before it)
        if not reference_first_used and remote_text_only and not whisper_skipped:
            remote_segments, _remote_stt_answer, _lang_source = _notes_of_remote_text(
                process_data, _lang_source, allowed_notes_for_key)
            if remote_segments:
                process_data.midi_segments = remote_segments
                reference_first_used = True
                _remote_stt_used = True
                process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)

        # Remote STT fallback: an external OpenAI-compatible speech-to-text
        # API supplies the text, which is then aligned locally via the exact
        # same wav2vec2 CTC path used for LRCLIB plain lyrics: each segment it
        # heard is a line, and its words give the lines their times. Its times
        # never make the notes themselves (see docs/remote-stt-design.md §2).
        # This lets GPU-less users skip local Whisper entirely.
        if not reference_first_used and remote_first:
            try:
                if remote_transcription is not None:
                    remote_segments = _align_remote_text(
                        process_data, process_data.media_info.language or "en", allowed_notes_for_key,
                        remote_transcription)
                    if remote_segments:
                        process_data.midi_segments = remote_segments
                        reference_first_used = True
                        _remote_stt_used = True
                        process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)
                        print(
                            f"{ULTRASINGER_HEAD} "
                            f"{cyan_highlighted('Remote STT transcription aligned locally')}"
                        )
                    else:
                        print(f"{ULTRASINGER_HEAD} Remote STT alignment produced no segments — falling back")
                else:
                    print(f"{ULTRASINGER_HEAD} Remote STT unavailable — falling back to the local transcription")
            except Exception as e:
                print(f"{ULTRASINGER_HEAD} Remote STT failed: {e}")
                print(f"{ULTRASINGER_HEAD} Falling back to local Whisper")

        if not reference_first_used:
            # If the transcription was skipped (synced lyrics found early, or a
            # remote speech-to-text provider that replaces it) but nothing could
            # be aligned, run it now
            if whisper_skipped:
                print(f"{ULTRASINGER_HEAD} Running Whisper as fallback")
                initial_language = process_data.media_info.language
                _initial_language = initial_language
                instead_before = process_data.lyrics_instead
                lyrics_lookup_result, llm_result = TranscribeAudio(process_data)
                # whether its lookup replaced found lyrics that the singing does not have
                lyrics_replaced = process_data.lyrics_instead is not instead_before
                whisper_skipped = False
                if settings.language is None:
                    _lang_source = "transcription"

                # If Whisper detected a DIFFERENT language, retry the reference
                # pipeline with the corrected language.  This recovers from
                # fast-detect misidentification (e.g. "cy" -> "en") and still
                # delivers maximum quality from synced lyrics. Synced lyrics that
                # replaced found ones the singing does not have are aligned too.
                corrected_language = process_data.media_info.language
                language_corrected = bool(corrected_language) and corrected_language != initial_language
                if (process_data.synced_lyrics
                        and not settings.disable_reference_lyrics
                        and corrected_language
                        and (language_corrected or lyrics_replaced)):
                    if language_corrected:
                        print(
                            f"{ULTRASINGER_HEAD} Language corrected: "
                            f"{blue_highlighted(initial_language)} -> {blue_highlighted(corrected_language)} "
                            f"— retrying reference pipeline"
                        )
                    else:
                        print(f"{ULTRASINGER_HEAD} Aligning the synced lyrics that replaced the found ones")
                    try:
                        # (the synced lyrics may only have been found by the transcription's lookup)
                        ref_segments = _align_synced_lyrics(process_data, corrected_language, allowed_notes_for_key)
                        if ref_segments:
                            process_data.midi_segments = ref_segments
                            reference_first_used = True
                            process_data.transcribed_data = [
                                TranscribedData(
                                    word=seg.word,
                                    start=seg.start,
                                    end=seg.end,
                                    confidence=1.0,
                                    is_word_end=not seg.word.strip().startswith("~"),
                                )
                                for seg in process_data.midi_segments
                            ]
                            if language_corrected:
                                _reference_recovered = True
                                print(
                                    f"{ULTRASINGER_HEAD} "
                                    f"{cyan_highlighted('Reference pipeline recovered after language correction')}"
                                )
                    except Exception as e:
                        print(f"{ULTRASINGER_HEAD} Reference retry also failed: {e}")

                # The plain lyrics, else the text of remote speech-to-text, aligned
                # again in the corrected language: the plain lyrics now with the
                # words of the transcription; the remote answer is reused, the
                # audio is not sent again. The text of synced lyrics of another
                # recording waited for these words (also without a new language), as
                # did lyrics that replaced found ones the singing does not have
                other_recording_text = bool(process_data.synced_lyrics_other_recording and process_data.plain_lyrics)
                if (not reference_first_used
                        and not settings.disable_reference_lyrics
                        and (language_corrected or other_recording_text or lyrics_replaced)
                        and (process_data.plain_lyrics or remote_transcription is not None)):
                    plain_language = corrected_language or "en"
                    if language_corrected:
                        print(
                            f"{ULTRASINGER_HEAD} Aligning the "
                            f"{'plain lyrics' if process_data.plain_lyrics else 'remote text'} in the corrected "
                            f"language ({blue_highlighted(corrected_language)})"
                        )
                    elif lyrics_replaced:
                        print(f"{ULTRASINGER_HEAD} Aligning the lyrics that replaced the found ones with the words "
                              f"of the transcription")
                    else:
                        print(f"{ULTRASINGER_HEAD} Aligning the text of the lyrics with the words of the transcription")
                    try:
                        if process_data.plain_lyrics:
                            plain_segments, plain_placement, remote_words = _align_plain_lyrics(
                                process_data, plain_language, allowed_notes_for_key, remote_transcription)
                            if plain_segments:
                                process_data.midi_segments = plain_segments
                                reference_first_used = True
                                _plain_lyrics_used = True
                                _plain_lyrics_placement = plain_placement
                                _remote_stt_words_used = remote_words and plain_placement.line_by_line
                        if not reference_first_used and remote_transcription is not None:
                            remote_segments = _align_remote_text(
                                process_data, plain_language, allowed_notes_for_key, remote_transcription)
                            if remote_segments:
                                process_data.midi_segments = remote_segments
                                reference_first_used = True
                                _remote_stt_used = True
                                print(
                                    f"{ULTRASINGER_HEAD} "
                                    f"{cyan_highlighted('Remote STT transcription aligned locally')}"
                                )
                        if reference_first_used:
                            process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)
                            if language_corrected:
                                _reference_recovered = True
                                print(
                                    f"{ULTRASINGER_HEAD} "
                                    f"{cyan_highlighted('Lyrics alignment recovered after language correction')}"
                                )
                    except Exception as e:
                        print(f"{ULTRASINGER_HEAD} Lyrics alignment retry also failed: {e}")

                # A remote text without word times, now that the transcription
                # ran for the synced lyrics that failed to align
                if not reference_first_used and remote_text_only and _remote_stt_answer is None:
                    remote_segments, _remote_stt_answer, _lang_source = _notes_of_remote_text(
                        process_data, _lang_source, allowed_notes_for_key)
                    if remote_segments:
                        process_data.midi_segments = remote_segments
                        reference_first_used = True
                        _remote_stt_used = True
                        process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)

                # Run the intermediate steps we skipped (not for the notes of a
                # recovered reference pipeline: they are final, as in its first try)
                if not reference_first_used:
                    if settings.onset_correction:
                        try:
                            from modules.Audio.onset_correction import detect_vocal_onsets, snap_to_onsets
                            onset_times = detect_vocal_onsets(
                                process_data.process_data_paths.whisper_audio_path
                            )
                            process_data.transcribed_data = snap_to_onsets(
                                process_data.transcribed_data, onset_times
                            )
                        except Exception as e:
                            print(f"{ULTRASINGER_HEAD} Onset correction skipped: {e}")
                    process_data.transcribed_data = split_syllables_into_segments(
                        process_data.transcribed_data, process_data.media_info.bpm
                    )
                    if settings.vocal_gap_fill:
                        try:
                            from modules.Audio.vocal_gap_fill import fill_vocal_gaps
                            process_data.transcribed_data = fill_vocal_gaps(
                                process_data.transcribed_data, process_data.pitched_data
                            )
                        except Exception as e:
                            print(f"{ULTRASINGER_HEAD} Vocal gap fill skipped: {e}")

        # Notes from the transcription, unless the retry above recovered the
        # reference pipeline
        if not reference_first_used:
            if settings.pitch_notes:
                from modules.Pitcher.pitch_based_note_generator import (
                    create_midi_segments_from_pitch,
                    fill_lyrics_from_reference,
                )
                process_data.midi_segments = create_midi_segments_from_pitch(
                    process_data.pitched_data,
                    process_data.transcribed_data,
                    allowed_notes_for_key,
                )
                # Fill remaining ~ placeholders with LRCLIB reference lyrics
                if process_data.plain_lyrics:
                    process_data.midi_segments = fill_lyrics_from_reference(
                        process_data.midi_segments,
                        process_data.transcribed_data,
                        process_data.plain_lyrics,
                    )
                # Rebuild transcribed_data to match pitch-derived midi_segments 1:1
                # (downstream merge_syllable_segments requires same length)
                process_data.transcribed_data = [
                    TranscribedData(
                        word=seg.word,
                        start=seg.start,
                        end=seg.end,
                        confidence=1.0,
                        is_word_end=not seg.word.strip().startswith("~"),
                    )
                    for seg in process_data.midi_segments
                ]
            else:
                process_data.midi_segments = create_midi_segments_from_transcribed_data(
                    process_data.transcribed_data,
                    process_data.pitched_data,
                    allowed_notes_for_key
                )
    else:
        process_data.midi_segments = create_repitched_midi_segments_from_ultrastar_txt(process_data.pitched_data,
                                                                                       process_data.parsed_file)

    # An instrumental, or a transcription that found no words: nothing to write
    if not process_data.midi_segments:
        reason = ("the UltraStar txt has no notes" if settings.ignore_audio
                  else "no sung words were found in the audio")
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} no notes to write - {reason}")
        finish_cache_folder(process_data.process_data_paths.cache_folder_path)
        sys.exit(1)

    # Word starts from the sounds of the words: a word sung on a vowel held
    # from the word before starts where its sounds begin, not at the end of
    # the held note (see phoneme_word_starts). Before the note segmentation,
    # so the model's notes get the words at their new starts.
    phoneme_word_starts_result = None
    if (
        settings.phoneme_word_starts
        and reference_first_used
        and not settings.ignore_audio
        and settings.use_separated_vocal
        and process_data.process_data_paths.vocals_audio_file_path
        and process_data.midi_segments
    ):
        from modules.Speech_Recognition.phoneme_word_starts import correct_word_starts

        corrected, phoneme_word_starts_result = correct_word_starts(
            process_data.midi_segments,
            process_data.process_data_paths.vocals_audio_file_path,
            process_data.media_info.language,
            device=settings.pytorch_device,
        )
        if corrected is not process_data.midi_segments:
            process_data.midi_segments = corrected
            process_data.transcribed_data = _transcribed_data_of(process_data.midi_segments)
    elif settings.phoneme_word_starts:
        if settings.ignore_audio:
            phoneme_word_starts_result = "not run, the audio was not analysed"
        elif not reference_first_used:
            phoneme_word_starts_result = "not run, the words were not placed from reference lyrics"
        else:
            phoneme_word_starts_result = "not run, it needs the separated vocal"

    # Word starts where the transcription heard the words: with the notes of a
    # segmentation model (see heard_starts), as a part of the lyrics placement.
    # Only for words placed from reference lyrics: the words of a transcription
    # already are where it heard them.
    heard_word_starts_result = None
    if settings.heard_word_starts:
        heard_word_starts_result = ("not run, the model segmentation was not used"
                                    if note_model.source != note_model_choice.NONE
                                    else "not run, it needs a segmentation model")

    # Create audio chunks after transcribed_data is finalized
    if settings.create_audio_chunks:
        create_audio_chunks(process_data)

    # Model-based note segmentation: a trained model predicts the notes on the
    # separated vocal; the word segments above only provide lyrics and timing.
    # Fails open: on any problem the word-based segments are kept.
    model_segmentation_used = False
    notes_from = note_model_choice.NONE  # the model whose notes the chart has
    segmentation_frames = None  # what the model saw on the vocal stem (for the chart confidence)
    # Audio the note pitches come from. The steps below that compare the notes
    # with the singing (refinement, ptAKF refit, game score) use the same audio,
    # so they do not pull lead-vocal pitches back to a louder backing voice.
    note_pitch_audio = (
        process_data.process_data_paths.vocals_audio_file_path
        or process_data.process_data_paths.whisper_audio_path
    )
    # The melody the downloaded note model wrote down, once it was needed: its
    # notes here, or the pitches of the notes of another model below
    melody = None
    if (
        note_model.source != note_model_choice.NONE
        and not settings.ignore_audio
        and settings.use_separated_vocal
        and process_data.midi_segments
    ):
        from modules.Segmentation.segmenter import segment_with_model

        # A local model file wins; otherwise fetch (or reuse the cached copy of)
        # the model from the configured repository.
        model_path = settings.segmentation_model if note_model.source == note_model_choice.OWN else None
        if note_model.source == note_model_choice.DOWNLOADED:
            melody = _melody_of_song(process_data, "keeping word-based notes")
        elif note_model.source == note_model_choice.REPOSITORY:
            from modules.Segmentation.model_source import fetch_model
            model_path = fetch_model(settings.segmentation_model_repo, settings.segmentation_model_token)
        heard_words = None
        if settings.heard_word_starts and reference_first_used:
            heard_words = process_data.transcription_words
        model_result = segment_with_model(
            process_data.midi_segments,
            vocals_path=process_data.process_data_paths.vocals_audio_file_path,
            model_path=model_path,
            language=process_data.media_info.language,
            device=settings.pytorch_device,
            lead_vocal_pitch=settings.lead_vocal_pitch,
            cache_folder=process_data.process_data_paths.cache_folder_path,
            force_cpu=settings.force_cpu,
            split_words=settings.hyphenation,
            heard_words=heard_words,
            without_lyrics=settings.notes_without_lyrics,
            **({} if melody is None else {"melody": melody}),
        ) if model_path or melody is not None else None
        if model_result:
            process_data.midi_segments = model_result.segments
            note_pitch_audio = model_result.pitch_audio_path
            model_segmentation_used = True
            notes_from = note_model.source
            segmentation_frames = getattr(model_result, "frames", None)
            heard_starts = getattr(model_result, "heard_starts", None)
            if heard_starts is not None:
                heard_word_starts_result = f"{heard_starts} words start where they were heard"
            elif not settings.heard_word_starts:
                pass
            elif not reference_first_used:
                heard_word_starts_result = "not run, the words were not placed from reference lyrics"
            elif not heard_words:
                heard_word_starts_result = "not run, there are no transcribed words"
            else:
                heard_word_starts_result = "not run, the comparison with the transcription failed"

    # Split notes at pitch change boundaries (melismas, runs)
    # (Skip when reference_first, pitch_notes or the segmentation model is active —
    # they already handle pitch segmentation)
    # The transcribed syllables are split along: the merge below pairs them
    # with the notes by index.
    if (not settings.ignore_audio and settings.pitch_change_split and not reference_first_used
            and not settings.pitch_notes and not model_segmentation_used):
        process_data.midi_segments, process_data.transcribed_data = split_notes_and_words_at_pitch_changes(
            process_data.midi_segments, process_data.transcribed_data, process_data.pitched_data
        )

    # Correct global octave shift (e.g. sub-harmonic detection)
    process_data.midi_segments = correct_global_octave(process_data.midi_segments)
    # (where the notes were measured, for the notes of a held tone: see enforce_octave_consistency)
    measured_midis = segment_midis(process_data.midi_segments)

    # Correct local octave outliers (whole phrases, so a run into the low or high
    # end of a wide-range song is not folded toward its middle; model notes are
    # compared only with the notes up to the next rest)
    process_data.midi_segments = correct_octave_outliers(
        process_data.midi_segments, phrase_aware=model_segmentation_used
    )

    # Optional: fold isolated single-note octave spikes onto the melody
    if settings.octave_snap:
        process_data.midi_segments = snap_isolated_octave_spikes(process_data.midi_segments)

    # Per-note Viterbi octave assignment for a consistent melody line (by
    # default for model notes, after their phrase-aware outlier pass above)
    if octave_consistency_wanted(settings.octave_consistency, model_segmentation_used):
        process_data.midi_segments = enforce_octave_consistency(process_data.midi_segments,
                                                                measured=measured_midis)

    # Safety-net: shift notes toward vocal centre if still concentrated
    # outside the expected range (catches 100%-consistent wrong-octave)
    if settings.vocal_center_correction:
        process_data.midi_segments = correct_vocal_center(process_data.midi_segments)

    # Apply manual octave shift (after automatic correction, so user gets final say)
    if settings.octave_shift is not None:
        process_data.midi_segments = apply_octave_shift(process_data.midi_segments, settings.octave_shift)

    # Merge syllable segments
    # (Skip when reference_first, pitch_notes or the segmentation model is active —
    # notes are already correctly segmented; merging would undo that)
    if (not settings.ignore_audio and not reference_first_used and not settings.pitch_notes
            and not model_segmentation_used):
        process_data.midi_segments, process_data.transcribed_data = merge_syllable_segments(
            process_data.midi_segments,
            process_data.transcribed_data,
            process_data.media_info.bpm,
            preserve_syllables=settings.syllable_split,
        )

    # Freestyle detection — notes sung without a pitch (harsh vocals, shouting,
    # whispering) become freestyle notes (rap notes with --unpitched_as_rap,
    # which the passes below leave as they leave freestyle notes). Before the
    # passes below that compare the notes with the singing: a note without a
    # pitch has nothing to be compared with. In the full vocal stem, also when
    # the note pitches come from the lead vocal: several voices at once are
    # told from a scream by their partials, and the lead stem drops singing it
    # takes for backing.
    # Only on isolated vocals (in the full mix the instruments have the pitch).
    vocal_stem = process_data.process_data_paths.vocals_audio_file_path
    if (settings.freestyle_detection and not settings.ignore_audio and settings.use_separated_vocal
            and vocal_stem):
        from modules.Pitcher.unpitched_notes import mark_unpitched_notes

        process_data.midi_segments = mark_unpitched_notes(
            process_data.midi_segments, _stem_pitch_track(process_data, vocal_stem), vocal_stem,
            as_rap=settings.unpitched_as_rap,
        )

    # Pre-compute ptAKF pitch frames once, up front, for reuse across every
    # scoring/refinement pass below. Without this, the reverse-scoring
    # refinement (~34 score_song calls for the GAP sweep alone), the ptAKF
    # refit, and the final game-score report each re-run load_audio +
    # ptAKF pitch detection on the exact same vocal audio from scratch.
    # Same vocal-path fallback and use_separated_vocal gate as the passes
    # below — only meaningful against isolated vocals.
    # Fails open: on any error (including an older ultrastar-score without
    # this API) pitch_frames stays None and every call site below falls
    # back to its own per-call audio analysis.
    pitch_frames = None
    if (
        not settings.ignore_audio
        and settings.use_separated_vocal
        and (
            settings.refine_from_vocal
            or settings.ptakf_refit
            or settings.calculate_score
        )
    ):
        try:
            from ultrastar_score import detect_pitch_frames

            pitch_frames = detect_pitch_frames(note_pitch_audio)
        except (ImportError, OSError, ValueError, RuntimeError,
                AttributeError, KeyError, TypeError) as e:
            print(
                f"{ULTRASINGER_HEAD} Warning: could not pre-compute ptAKF "
                f"pitch frames ({e}); falling back to per-call analysis."
            )
            pitch_frames = None

    # With lead-vocal pitches, the game's pitch detection finds nothing in the
    # separated lead stem where that dropped the singing (it loses frames,
    # and takes harmonies and choirs for backing). There the notes are
    # compared with the full vocal stem instead: by the refinement for notes
    # without a tone in the lead stem, by the game score for its frames
    # without one.
    vocals_path = (
        process_data.process_data_paths.vocals_audio_file_path
        or process_data.process_data_paths.whisper_audio_path
    )
    fallback_audio = vocals_path if note_pitch_audio != vocals_path else None
    fallback_frames = None
    if (
        fallback_audio
        and not settings.ignore_audio
        and settings.use_separated_vocal
        and ((settings.refine_from_vocal and settings.refine_pitch) or game_score_wanted(settings))
    ):
        try:
            from ultrastar_score import detect_pitch_frames

            fallback_frames = detect_pitch_frames(fallback_audio)
        except (ImportError, OSError, ValueError, RuntimeError,
                AttributeError, KeyError, TypeError):
            fallback_frames = None

    # Reverse-scoring refinement pass.
    # Only meaningful against isolated vocals: without separation the
    # processing audio is the full mix, and correcting notes toward what
    # ptAKF hears in the full mix would damage the chart.
    if (
        not settings.ignore_audio
        and settings.refine_from_vocal
        and settings.use_separated_vocal
    ):
        from modules.Refinement.refine_from_vocal import refine_notes

        # NOTE: skipping this phase's pitch correction when ptakf_refit is
        # enabled (since refit overwrites all pitches anyway) was measured
        # and rejected — see refine_gap_enabled docstring in
        # refine_from_vocal.refine_notes for why the two phases are kept
        # independently controllable regardless.
        process_data.midi_segments = refine_notes(
            midi_segments=process_data.midi_segments,
            pitched_data=process_data.pitched_data,
            vocal_audio_path=note_pitch_audio,
            bpm=process_data.media_info.bpm,
            refine_pitch_enabled=settings.refine_pitch,
            refine_timing_enabled=timing_pass_wanted(settings.refine_timing, model_segmentation_used),
            refine_gap_enabled=timing_pass_wanted(settings.refine_gap, model_segmentation_used),
            timing_threshold_ms=settings.refine_timing_threshold,
            hit_ratio_threshold=settings.refine_hit_ratio,
            pitch_frames=pitch_frames,
            fallback_audio_path=fallback_audio,
            fallback_pitch_frames=fallback_frames,
            # note boundaries come from the full vocal stem, so do their onsets
            onset_audio_path=vocals_path,
        )

    # ptAKF chart refit — rebuild note boundaries and pitches from the
    # scorer's own detector (score-first chart). Same vocal-only rule as
    # the refinement pass above.
    notes_refit = False  # whether the refit made the notes that are there now
    if (
        not settings.ignore_audio
        and settings.ptakf_refit
        and settings.use_separated_vocal
    ):
        from modules.Refinement.ptakf_refit import refit_notes_ptakf

        refit_segments = refit_notes_ptakf(
            process_data.midi_segments,
            vocal_audio_path=note_pitch_audio,
            bpm=process_data.media_info.bpm,
            min_note_ms=settings.ptakf_refit_min_note_ms,
            fill=settings.ptakf_refit_fill,
            fill_min_ms=settings.ptakf_refit_fill_min_ms,
            language=process_data.media_info.language,
            pitch_frames=pitch_frames,
        )
        # The refit fails open: when it cannot run (its package is missing, the
        # notes do not match the chart it parses, any error) it hands back the
        # very list it was given; new notes come in a new list
        notes_refit = refit_segments is not process_data.midi_segments
        process_data.midi_segments = refit_segments

    # A note made from a word that is charted beside the pitch the singing
    # clearly stays on takes that pitch. After the refinement, which can move
    # a note to a tone the games' pitch detection mishears. Not for the notes
    # of the segmentation model (they have their pitch from the vocal stem
    # already), nor for the score-first chart of the ptAKF refit, whose
    # pitches are meant to be the ones the games' pitch detection hears, nor
    # for notes made from the pitch contour instead of the words.
    word_notes_on_vocals = (
        not settings.ignore_audio
        and settings.use_separated_vocal
        and not model_segmentation_used
        and not settings.ptakf_refit
        and not settings.pitch_notes
    )
    if word_notes_on_vocals and settings.refine_from_vocal and settings.refine_pitch:
        from modules.Pitcher.steady_pitch import follow_steady_sung_pitch

        process_data.midi_segments = follow_steady_sung_pitch(
            process_data.midi_segments, _stem_pitch_track(process_data, note_pitch_audio)
        )

    # Vocal runs, riffs and acrobatics as notes — split a note where the
    # singing settles on another pitch or briefly flips to one and back, on
    # the final note boundaries and pitches; before the golden notes, which
    # pick from the notes that are left held. Only on isolated vocals (in the
    # full mix an instrument line would pass for a run), and in the pitch
    # track of the stem the note pitches come from (a backing voice is no run)
    if settings.vocal_runs_as_notes and not settings.ignore_audio and settings.use_separated_vocal:
        from modules.Pitcher.vocal_runs import split_notes_at_vocal_runs

        process_data.midi_segments = split_notes_at_vocal_runs(
            process_data.midi_segments,
            _stem_pitch_track(process_data, note_pitch_audio),
            bpm=process_data.media_info.bpm,
            # like the other notes, flips only go to the key when notes are quantized to it
            music_key=process_data.media_info.music_key if settings.quantize_to_key else None,
            threshold=settings.vocal_runs_threshold,
        )
    elif word_notes_on_vocals and settings.pitch_change_split:
        # Without the option, only the clearest steps, and only in notes made
        # from words (as the steady sung pitch above): the pitch-change split
        # of these notes works in the pitch of the denoised vocal and misses
        # steps that professional charts have as notes of their own. The
        # notes of the segmentation model have them already.
        from modules.Pitcher.vocal_runs import split_notes_at_clear_steps

        process_data.midi_segments = split_notes_at_clear_steps(
            process_data.midi_segments,
            _stem_pitch_track(process_data, note_pitch_audio),
            bpm=process_data.media_info.bpm,
        )

    # Note pitches from their musical context — a trained model moves single
    # notes of the segmentation model by up to two semitones, from the pitch
    # that was sung to the pitch a hand-made chart would write. The last step
    # that changes pitches: after the octave steps, the refinement and the
    # split at vocal runs, before the golden notes, the chart and the game
    # score. "balanced" by default; without its model nothing happens.
    pitch_context_result = None
    midis_before_context = segment_midis(process_data.midi_segments)
    if settings.pitch_context != PITCH_CONTEXT_OFF:
        pitch_context_result = _note_pitches_from_context(
            process_data, note_pitch_audio, notes_from, notes_refit)

    # A second opinion on the pitches of the segmentation model's notes: the
    # melody SheetSage2 writes down. Only for users who downloaded it.
    second_pitch_result = None
    if settings.second_pitch and notes_from in (note_model_choice.OWN, note_model_choice.REPOSITORY):
        second_pitch_result = _second_opinion_on_pitches(process_data, midis_before_context, notes_refit)

    # A "~" that repeats the pitch of the note before it without a rest only
    # cuts one sung tone in two: joined to that note, on the final pitches
    if held_note_joining_wanted(settings.join_held_repeats, settings.ignore_audio):
        process_data.midi_segments, _ = join_held_repeats(process_data.midi_segments)

    # Golden notes — mark long held notes the singing stays on, spread over
    # the song, as golden ("*") bonus notes. Runs last, on the final note
    # boundaries/pitches (after refinement and ptAKF refit), so it never gets
    # overwritten by a later pass.
    if settings.golden_notes:
        from modules.Ultrastar.golden_notes import mark_golden_notes

        process_data.midi_segments = mark_golden_notes(
            process_data.midi_segments,
            bpm=process_data.media_info.bpm,
            pitched_data=process_data.pitched_data,
        )

    # Create plot
    if settings.create_plot:
        create_plots(process_data, settings.output_folder_path)

    # The lyrics are settled: a special version gets the video's thumbnail as
    # its cover before the cover goes into the tags and the chart
    _cover_of_special_version(process_data)

    # Create Ultrastar txt
    accurate_score, simple_score, ultrastar_file_output = CreateUltraStarTxt(process_data)

    # Real game score (ptAKF via ultrastar-score) — the metric the games
    # actually use. The internal simple/accurate score (fallback only, see
    # CreateUltraStarTxt) measures against SwiftF0 data and can rank charts
    # differently.
    uscore_result = None
    if game_score_wanted(settings):
        from modules.uscore_report import (
            calculate_uscore_report,
            format_uscore_report,
            with_fallback_frames,
        )

        # With lead-vocal pitches: where the lead stem has no tone (it dropped
        # harmonies or a choir as backing), the singing of the full vocal stem
        # counts - else a chorus sung by several voices scores as all missed
        uscore_result = calculate_uscore_report(
            ultrastar_file_output, note_pitch_audio,
            pitch_frames=with_fallback_frames(pitch_frames, fallback_frames),
        )
        if uscore_result:
            print(
                f"{ULTRASINGER_HEAD} Game score (ptAKF): "
                f"{blue_highlighted(format_uscore_report(uscore_result))}"
            )
            if (settings.chart_style == "singable" and not settings.ptakf_refit
                    and not settings.input_file_is_ultrastar_txt):
                # The scorer rewards charts that trace the vocal exactly, so a
                # singable chart lands near the level a professional chart
                # reaches (~77% Medium on isolated vocals) - not a defect.
                print(
                    f"{ULTRASINGER_HEAD} (Singable chart style - this is the "
                    "level professional charts reach here; 'score' style "
                    "reports higher but is harder to sing.)"
                )
            # The game score can only be computed after the TXT is written,
            # so the header suffix is appended here instead of inside
            # CreateUltraStarTxt (which only knows the internal fallback score).
            ultrastar_writer.add_game_score_to_ultrastar_txt(
                ultrastar_file_output, uscore_result["medium"]["total_pct"]
            )

    # Chart confidence — how close the finished chart is expected to be to a
    # hand-made one, and which of its lines are doubtful. Only told (log, a
    # JSON file next to the chart, the info file): the chart stays as it is.
    chart_confidence_result = _chart_confidence(
        process_data, ultrastar_file_output, segmentation_frames, notes_from, notes_refit,
        uscore_result)

    # Create Midi
    if settings.create_midi:
        create_midi_file(process_data.media_info.bpm, settings.output_folder_path, process_data.midi_segments,
                         process_data.basename)

    # Sheet music
    create_sheet(process_data.midi_segments, settings.output_folder_path,
                 process_data.process_data_paths.cache_folder_path, settings.musescore_path, process_data.basename,
                 process_data.media_info)

    # Write settings info file
    if settings.write_settings_info:
        _write_settings_info_file(
            settings.output_folder_path, simple_score, accurate_score,
            uscore_result=uscore_result,
            detected_language=process_data.media_info.language,
            lyrics_lookup_result=lyrics_lookup_result,
            llm_result=llm_result,
            reference_first_used=reference_first_used,
            whisper_skipped=whisper_skipped,
            has_synced_lyrics=process_data.synced_lyrics is not None,
            lang_source=_lang_source,
            initial_language=_initial_language,
            reference_recovered=_reference_recovered,
            remote_stt_used=_remote_stt_used,
            remote_stt_words_used=_remote_stt_words_used,
            remote_stt_answer=_remote_stt_answer,
            plain_lyrics_used=_plain_lyrics_used,
            plain_lyrics_placement=_plain_lyrics_placement,
            rejected_synced_language=process_data.synced_lyrics_other_language,
            synced_of_other_recording=process_data.synced_lyrics_other_recording,
            synced_lyrics_check=process_data.synced_lyrics_check,
            plain_from_synced=process_data.plain_lyrics_from_synced,
            model_segmentation_used=model_segmentation_used,
            note_model=note_model,
            pitch_context_result=pitch_context_result,
            second_pitch_result=second_pitch_result,
            chart_confidence_result=chart_confidence_result,
            phoneme_word_starts_result=phoneme_word_starts_result,
            heard_word_starts_result=heard_word_starts_result,
            lyrics_source=process_data.lyrics_source,
            lyrics_heard=process_data.lyrics_heard,
            lyrics_file=process_data.lyrics_file,
        )

    # Cleanup
    finish_cache_folder(process_data.process_data_paths.cache_folder_path)

    # Print Support
    print_support()
    return ultrastar_file_output, simple_score, accurate_score


def _stem_pitch_track(process_data: ProcessData, stem_path: str) -> PitchedData | None:
    """Pitch track of a stem as it was separated: of the vocal stem, or of the
    lead vocal the note pitches come from.

    Not the pitch data of the denoised vocal the notes were made from: its
    noise reduction smears quick changes (a whole tone sung for 100 ms
    measures as half a tone or less there). Pitched once per conversion and
    cached next to the other pitch data. None when the stem cannot be
    pitched: the passes that need the track then leave the notes as they are.
    """
    if stem_path in process_data.stem_pitch_tracks:
        return process_data.stem_pitch_tracks[stem_path]
    cache_folder = process_data.process_data_paths.cache_folder_path
    try:
        # Not "swiftf0_stem_...": tracks cached under that name were made of
        # stereo stems that reached the pitch detection far too loud
        cache_path = os.path.join(
            cache_folder, f"swiftf0_separated_{conversion_cache.content_key(stem_path)}.json")
        pitched_data = None
        if not settings.skip_cache_pitch_detection and check_file_exists(cache_path):
            pitched_data = conversion_cache.read_result(cache_path, PitchedData)
        if pitched_data is None:
            pitched_data = get_pitch_with_file(stem_path)
            conversion_cache.write_result(cache_path, pitched_data)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"{ULTRASINGER_HEAD} Warning: no pitch track of {stem_path} ({e}); "
              "the notes are not compared with it")
        pitched_data = None
    process_data.stem_pitch_tracks[stem_path] = pitched_data
    return pitched_data


def _singing_aligner_info() -> str:
    """What the settings info file says about the alignment model for singing."""
    if not settings.singing_aligner:
        return "off"
    if settings.whisper_align_model:
        return "not used (--whisper_align_model is set)"
    models = singing_aligner.used_models()
    models += [f"{name} (words of the cached transcription)" for name in singing_aligner.cached_models()]
    return ", ".join(models) or "not used (default model)"


def _reusable_transcription(path: str) -> TranscriptionResult | None:
    """The cached transcription at ``path``, unless it cannot be read or its
    words were aligned with another model than this conversion has for the
    language of that alignment."""
    cached = conversion_cache.read_result(path, TranscriptionResult)
    if cached is None:
        return None
    # Results of earlier versions do not tell it: the words are aligned in the given language, if there is one
    language = cached.aligned_language or settings.language or cached.detected_language
    if not singing_aligner.accept_cached(cached.aligner, language, settings.whisper_align_model):
        print(f"{ULTRASINGER_HEAD} The words of the cached transcription were aligned with another model: "
              f"transcribing again")
        return None
    print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached transcribed data")
    return cached


def _write_transcription(path: str, result: TranscriptionResult) -> None:
    """Keep the transcription for the next conversion, unless its words may be
    of two alignment models."""
    if result.aligner is not None:
        conversion_cache.write_result(path, result)


def _model_repository() -> str | None:
    """The model repository (``owner/repo``): the one of
    ``--segmentation_model_repo``. The plugins only ever come from it, never
    from the repository of ``--pitch_context_model_repo`` (that one names a
    model file, which may lie in a repository of someone else). None when no
    repository is set."""
    from modules.repository import repository_of

    return repository_of(settings.segmentation_model_repo)


def _note_model() -> note_model_choice.NoteModel:
    """Where the notes of this conversion are to come from (``--note_model``).
    Asked once, at the start: what it answers can change meanwhile."""
    return note_model_choice.choose(settings.note_model, settings.segmentation_model, settings.segmentation_model_repo)


def _note_model_name(source: str) -> str:
    """What the messages say about the source of the notes."""
    return {
        note_model_choice.OWN: "the notes come from the segmentation model file",
        note_model_choice.REPOSITORY: "the notes come from the segmentation model of the repository",
        note_model_choice.DOWNLOADED: f"the notes come from {note_model_entry.TITLE}",
        note_model_choice.NONE: "the notes follow the word timing",
    }[source]


def _melody_of_song(process_data: ProcessData, otherwise: str) -> list[list[float]] | None:
    """The vocal melody SheetSage2 writes down for the song. None when it
    cannot; the message then tells why and what the conversion does
    (``otherwise``)."""
    from modules.note_models.melody import melody_notes

    paths = process_data.process_data_paths
    try:
        if not paths.vocals_audio_file_path or not paths.instrumental_audio_file_path:
            raise ValueError("it needs the separated vocal and accompaniment")
        notes = melody_notes(paths.vocals_audio_file_path, paths.instrumental_audio_file_path,
                             paths.cache_folder_path, force_cpu=settings.force_cpu)
        if not notes:
            raise ValueError("it found no vocal melody")
    except Exception as e:  # noqa: BLE001 - fail open, never lose the chart
        reason = str(e) if type(e) in (ValueError, note_model_store.StoreError, note_model_store.NoConsent) else repr(e)
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} {note_model_entry.TITLE} could not be used: "
              f"{reason} - {otherwise}")
        return None
    return notes


def _second_opinion_on_pitches(process_data: ProcessData, midis_before_context: list[int | None],
                               notes_refit: bool) -> "SecondPitchResult | str | None":
    """Give the notes of the segmentation model the pitches of the melody
    SheetSage2 writes down (``modules.note_models.second_pitch``), in place.

    Returns what it did, or why it did nothing; None without a message when
    SheetSage2 is not (completely) downloaded, as for most users.
    """
    state = note_model_store.state()
    if state in (note_model_store.MISSING, note_model_store.UNFINISHED):
        return None
    reason = None
    if state != note_model_store.READY:
        reason = note_model_choice.why_not_ready()
    elif notes_refit:
        # (as for the pitch context: these pitches are meant to be the ones the games hear)
        reason = "the notes are refit to the games' pitch detection (ptAKF refit)"
    if reason:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} no second opinion on the note pitches: {reason}")
        return f"not applied, {reason}"
    melody = _melody_of_song(process_data, "the note pitches stay as they are")
    if melody is None:
        return f"not applied, {note_model_entry.TITLE} could not be used"
    notes_before = [segment.note for segment in process_data.midi_segments]
    try:
        from modules.note_models.second_pitch import apply_second_pitch

        result = apply_second_pitch(process_data.midi_segments, midis_before_context, melody)
    except Exception as e:  # noqa: BLE001 - fail open, never lose the chart
        for segment, note in zip(process_data.midi_segments, notes_before, strict=True):
            segment.note = note
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the second opinion on the note pitches failed: "
              f"{e!r} - the note pitches stay as they are")
        return f"not applied, it failed ({type(e).__name__})"
    print(f"{ULTRASINGER_HEAD} Second opinion on the note pitches ({note_model_entry.TITLE}): {result}")
    return result


def _pitch_context_repo_spec() -> str | None:
    """The repository reference of the pitch context model, None when a local
    model file is set (it wins) or no repository is."""
    from modules.Pitcher.pitch_context_source import repo_spec

    if settings.pitch_context_model:
        return None
    return repo_spec(settings.pitch_context_model_repo, settings.segmentation_model_repo)


def _pitch_context_model_name() -> str | None:
    """What names the pitch context model in the messages: the name of the
    local file, else the file of the repository. None when neither is set."""
    from modules.Pitcher.pitch_context_source import describe

    if settings.pitch_context_model:
        return os.path.basename(settings.pitch_context_model)
    spec = _pitch_context_repo_spec()
    return f"repository {describe(spec)}" if spec else None


def _pitch_context_by_default() -> bool:
    """Whether the pitch context step is on only because that is the default
    (``--pitch_context`` was not given)."""
    return settings.pitch_context == PITCH_CONTEXT_DEFAULT and not settings.pitch_context_asked


def _pitch_context_model_optional() -> bool:
    """Whether the repository of the segmentation model may have a pitch context
    model or not, and nobody asked for the step: no message without the model."""
    return (_pitch_context_by_default() and not settings.pitch_context_model
            and not settings.pitch_context_model_repo)


def _print_pitch_context_option() -> None:
    model = _pitch_context_model_name() or "no model file set"
    print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} "
          f"{cyan_highlighted(f'Note pitches from their musical context ({settings.pitch_context}): {model}')}")


def _pitch_context_cannot_apply() -> str | None:
    """Why the pitch context step, on by default, has nothing to work with:
    no segmentation model or no model of its own is set. None when it has, or
    when the step was asked for (then it tells what is missing)."""
    if not _pitch_context_by_default():
        return None
    if not (settings.segmentation_model or settings.segmentation_model_repo):
        return "no segmentation model is set"
    if settings.note_model == note_model_choice.NONE:
        return "the notes follow the word timing"
    return None if _pitch_context_model_name() else "no pitch context model is set"


def _repository_plugins_dir():
    """The local copy of the plugins folder of the repository (see
    ``modules.repository_plugins``). None unless the user asked for the
    plugins of the repository (``--repository_plugins``) and set one."""
    if not settings.repository_plugins or not _model_repository():
        return None
    from modules.repository_plugins import repository_plugins_folder

    return repository_plugins_folder(_model_repository(), settings.segmentation_model_token)


def _note_pitches_from_context(process_data: ProcessData, note_pitch_audio: str,
                               notes_from: str, notes_refit: bool = False) -> "PitchContextResult":
    """Run the pitch context step (``--pitch_context``) where it applies; the
    notes that move are changed in place.

    Only for the notes of the segmentation model: the step is trained and
    measured on their pitches, the upper middle of the pitch frames inside a
    note. When the step is on by default only, not being able to run is no
    message: most users have no model for it. Not for notes the ptAKF refit made (``notes_refit``; the score chart
    style switches the refit on unless ``--disable_ptakf_refit`` is given):
    their pitches are meant to be the ones the games' pitch detection hears.
    A refit that was asked for but kept the notes as they were (it fails
    open) is no reason to skip the step. The notes are compared with the
    pitch track of the stem their pitches come from.
    """
    from modules.Pitcher.pitch_context import PitchContextResult, correct_note_pitches

    by_default = _pitch_context_by_default()
    reason = _pitch_context_cannot_apply()
    if reason:
        return PitchContextResult(False, reason=reason)
    if notes_from == note_model_choice.NONE:
        reason = "the notes are not from a segmentation model"
    elif notes_from == note_model_choice.DOWNLOADED:
        # (the step corrects sung pitches; these are the charted ones already)
        reason = f"{note_model_entry.TITLE} writes the pitches of a chart by itself"
    elif notes_refit:
        reason = "the notes are refit to the games' pitch detection (ptAKF refit)"
    if reason:
        if not by_default:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} pitch context not applied: {reason}")
        return PitchContextResult(False, reason=reason)
    # A local model file wins; otherwise fetch (or reuse the cached copy of)
    # the model from the repository, if one is set.
    model_path = settings.pitch_context_model
    repo_spec = _pitch_context_repo_spec()
    if repo_spec:
        from modules.Pitcher.pitch_context_source import fetch_pitch_context_model

        # (the repository of the segmentation model need not have the model of a default)
        optional = _pitch_context_model_optional()
        try:
            model_path = fetch_pitch_context_model(repo_spec, settings.segmentation_model_token, optional=optional)
        except Exception as e:  # noqa: BLE001 - the step is an improvement, never a requirement
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the pitch context model could not be "
                  f"fetched ({e!r})")
            model_path = None
        if not model_path:
            reason = f"no model could be had from the {_pitch_context_model_name()}"
            if not optional:
                print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} pitch context not applied: {reason} "
                      f"- the note pitches stay as they are")
            return PitchContextResult(False, reason=reason)
        if optional:
            _print_pitch_context_option()
    # The stem is only pitched for a model file that is there (without one the step says so)
    track = None
    if model_path and os.path.isfile(model_path):
        try:
            track = _stem_pitch_track(process_data, note_pitch_audio)
        except Exception as e:  # noqa: BLE001 - the step is an improvement, never a requirement
            reason = f"no pitch track of the vocal ({e!r})"
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} pitch context not applied: {reason} "
                  f"- the note pitches stay as they are")
            return PitchContextResult(False, reason=reason)
    return correct_note_pitches(
        process_data.midi_segments, track, model_path, settings.pitch_context)


def _chart_confidence_model_name() -> str | None:
    """What names the chart confidence model in the messages: the name of the
    local file, else the file of the model repository. None when neither is set."""
    from modules.Confidence.model import DEFAULT_MODEL_FILE

    if settings.chart_confidence_model:
        return os.path.basename(settings.chart_confidence_model)
    repo = _model_repository()
    return f"repository {repo}/{DEFAULT_MODEL_FILE}" if repo else None


def _chart_confidence(process_data: ProcessData, ultrastar_file_output: str, segmentation_frames,
                      notes_from: str, notes_refit: bool,
                      uscore_result: "dict[str, dict] | None") -> "ChartConfidence | str | None":
    """Rate the finished chart (see ``modules.Confidence``): the result, the
    reason why there is none, or None when the step is off or no model is set
    at all (nothing is told then). Never raises and never changes the chart.

    Only for the notes of the segmentation model as the conversion makes them
    by default: the estimator is trained on such charts and needs what the
    model saw. A local model file wins; otherwise the model is the file
    ``chart_confidence.npz`` of the model repository, if one is set.
    """
    if not settings.chart_confidence:
        return None
    repo = _model_repository()
    if not settings.chart_confidence_model and not (settings.segmentation_model or repo):
        return None
    try:
        from modules.Confidence.chart_confidence import estimate

        reason = None
        if settings.ignore_audio or notes_from == note_model_choice.NONE:
            reason = "the notes are not from a segmentation model"
        elif notes_from == note_model_choice.DOWNLOADED:
            reason = f"it rates the notes of a segmentation model, these are from {note_model_entry.TITLE}"
        elif segmentation_frames is None:
            reason = "what the segmentation model saw could not be kept"
        elif notes_refit:
            reason = "the notes are refit to the games' pitch detection (ptAKF refit)"
        elif not settings.chart_confidence_model and not repo:
            reason = "no model is set (--chart_confidence_model, or chart_confidence.npz in a model repository)"
        if reason:
            print(f"{ULTRASINGER_HEAD} Chart confidence: not estimated - {reason}")
            return f"not estimated - {reason}"
        model_path = settings.chart_confidence_model
        if not model_path:
            from modules.Confidence.model import fetch_chart_confidence_model

            why: list[str] = []
            model_path = fetch_chart_confidence_model(repo, settings.segmentation_model_token, reasons=why)
            if not model_path:
                reason = f"no model could be had from the {_chart_confidence_model_name()}"
                if why:
                    reason += f": {why[0]}"
                print(f"{ULTRASINGER_HEAD} Chart confidence: not estimated - {reason}")
                return f"not estimated - {reason}"
        if uscore_result:
            pipeline_numbers.note(pipeline_numbers.GAME_SCORE,
                                  *(uscore_result[level]["total_pct"] for level in ("easy", "medium", "hard")))
        return estimate(ultrastar_file_output, model_path, process_data.pitched_data, segmentation_frames,
                        pipeline_numbers.snapshot())
    except Exception as e:  # noqa: BLE001 - a rating of the chart must never cost the conversion
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the chart confidence could not be estimated "
              f"({e!r})")
        return f"not estimated - failed ({e!r})"


def _cover_of_special_version(process_data: ProcessData) -> None:
    """The video's thumbnail as the cover when the used synced lyrics are of
    a version whose length does not fit the audio (see ``other_recording``):
    the audio is a special version of the song (a live one, an extended
    one), which the cover from the song database does not show. Also when
    their text was used without their times (taken for another recording's).

    Only with a video (its URL), and once per run: not when the thumbnail
    was taken or tried already. The cover from the song database stays when
    the thumbnail cannot be had. With the thumbnail's URL from the video's
    info, only the image is requested.
    """
    from modules.lrclib_client import other_recording
    media = process_data.media_info
    lyrics_used = process_data.synced_lyrics or (process_data.synced_lyrics_other_recording
                                                 and process_data.plain_lyrics)
    if (settings.input_file_is_ultrastar_txt or media is None or not media.video_url or media.cover_from_video
            or media.video_thumbnail_tried or not lyrics_used or not process_data.basename):
        return
    audio_s = audio_length(process_data.process_data_paths.whisper_audio_path)
    if not other_recording(process_data.synced_lyrics_length, audio_s):
        return
    from modules.Audio.video_platform import download_thumbnail
    media.video_thumbnail_tried = True
    thumbnail_url = download_thumbnail(
        media.video_url, process_data.basename, settings.output_folder_path, settings.cookiefile,
        settings.yt_po_token, without="the cover from the song database stays",
        thumbnail_url=media.video_thumbnail_url,
    )
    if not thumbnail_url:
        return
    media.cover_url, media.cover_from_video = thumbnail_url, True
    print(
        f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the synced lyrics are "
        f"{process_data.synced_lyrics_length:.0f} s long, the audio {audio_s:.0f} s: a special version, "
        f"the video's thumbnail is its cover"
    )


def _write_metadata_tags(process_data: ProcessData) -> None:
    """Write metadata tags (ID3/Vorbis) to all output audio files."""
    from modules.Audio.metadata_writer import write_metadata_to_audio

    media = process_data.media_info
    if not media:
        return

    # Find cover image
    cover_path = None
    if process_data.basename:
        cover_candidate = os.path.join(
            settings.output_folder_path,
            process_data.basename + " [CO].jpg",
        )
        if os.path.exists(cover_candidate):
            cover_path = cover_candidate
    # The cover of an UltraStar txt input keeps the name its chart refers to
    chart = getattr(process_data, "parsed_file", None)
    if cover_path is None and chart is not None and getattr(chart, "cover", None):
        # (only a file inside the song folder: the name comes from the chart, which
        # may point anywhere, e.g. with "..", and the file is embedded in the audio)
        song_folder = os.path.realpath(settings.output_folder_path)
        chart_cover = os.path.realpath(os.path.join(song_folder, chart.cover))
        try:
            inside = os.path.commonpath([song_folder, chart_cover]) == song_folder
        except ValueError:  # another drive
            inside = False
        if inside and chart_cover != song_folder and os.path.isfile(chart_cover):
            cover_path = chart_cover

    # Collect all output audio files
    audio_ext = media.audio_extension or "ogg"
    output_files = []

    # Main audio: the file in the song folder (for an UltraStar txt input it keeps
    # the name its chart refers to, not the song folder's name)
    main_audio = os.path.join(
        settings.output_folder_path,
        process_data.basename + "." + audio_ext,
    )
    copied_audio = process_data.process_data_paths.audio_output_file_path
    if copied_audio and os.path.isfile(copied_audio) and os.path.normcase(
            os.path.dirname(os.path.abspath(copied_audio))) == os.path.normcase(
            os.path.abspath(settings.output_folder_path)):
        main_audio = copied_audio
    if os.path.exists(main_audio):
        output_files.append(main_audio)

    # Instrumental
    instrumental = os.path.join(
        settings.output_folder_path,
        process_data.basename + " [Instrumental]." + audio_ext,
    )
    if os.path.exists(instrumental):
        output_files.append(instrumental)

    # Vocals
    vocals = os.path.join(
        settings.output_folder_path,
        process_data.basename + " [Vocals]." + audio_ext,
    )
    if os.path.exists(vocals):
        output_files.append(vocals)

    tagged_count = 0
    for audio_path in output_files:
        success = write_metadata_to_audio(
            audio_path,
            title=media.title,
            artist=media.artist,
            year=media.year,
            genre=media.genre,
            cover_image_path=cover_path,
        )
        if success:
            tagged_count += 1

    if tagged_count > 0:
        print(
            f"{ULTRASINGER_HEAD} Wrote metadata tags to "
            f"{tagged_count} audio file{'s' if tagged_count != 1 else ''}"
        )


def timing_pass_wanted(enabled: bool, model_segmentation_used: bool) -> bool:
    """Whether to run a refinement pass that moves notes in time.

    That is the timing refinement (note starts snapped to audio onsets) and
    the GAP sweep (all notes shifted together to the offset with the best game
    score). Notes from the segmentation model already start more precisely
    than either pass would place them, so both are skipped for them.
    """
    return enabled and not model_segmentation_used


def game_score_wanted(run_settings: Settings) -> bool:
    """Whether to score the written chart as the games do (ultrastar-score).

    Only meaningful against isolated vocals: without separation the processing
    audio is the full mix, so the report is skipped then. A re-pitched chart
    (UltraStar txt input) is scored as well.
    """
    return bool(
        run_settings.calculate_score
        and (not run_settings.ignore_audio or run_settings.input_file_is_ultrastar_txt)
        and run_settings.use_separated_vocal
    )


def octave_consistency_wanted(setting: bool | None, model_segmentation_used: bool) -> bool:
    """Whether to run the octave consistency pass (``enforce_octave_consistency``).

    ``--octave_consistency`` (True) runs it for all notes and
    ``--disable_octave_consistency`` (False) for none. By default (None) it
    runs for the notes of the segmentation model only, whose phrase-aware
    octave outlier pass leaves the scattered wrong-octave notes to it.
    """
    return model_segmentation_used if setting is None else setting


def held_note_joining_wanted(setting: bool, ignore_audio: bool) -> bool:
    """Whether to join the "~" notes on the pitch of the note before
    (``join_held_repeats``). Not when an UltraStar txt is re-pitched
    (``ignore_audio``): its writer keeps every note line of the original and
    needs one pitch for each, so the notes must not be fewer."""
    return setting and not ignore_audio


def _limit_text(value: int, unit: str) -> str:
    """A download limit as the settings info file shows it, e.g. "1080p"; 0 is none."""
    return f"{value}{unit}" if value else "no limit"


def _write_settings_info_file(
        output_folder: str,
        simple_score: "Score | None",
        accurate_score: "Score | None",
        *,
        uscore_result: "dict[str, dict] | None" = None,
        detected_language: str | None = None,
        lyrics_lookup_result=None,
        llm_result: "LLMResult | None" = None,
        reference_first_used: bool = False,
        whisper_skipped: bool = False,
        has_synced_lyrics: bool = False,
        lang_source: str = "pending",
        initial_language: str | None = None,
        reference_recovered: bool = False,
        remote_stt_used: bool = False,
        remote_stt_words_used: bool = False,
        remote_stt_answer: str | None = None,
        plain_lyrics_used: bool = False,
        plain_lyrics_placement: "PlainLyricsPlacement | None" = None,
        rejected_synced_language: str | None = None,
        synced_of_other_recording: str | None = None,
        synced_lyrics_check: "SyncedLyricsCheck | str | None" = None,
        plain_from_synced: bool = False,
        model_segmentation_used: bool = False,
        note_model: note_model_choice.NoteModel = note_model_choice.NoteModel(note_model_choice.NONE),
        pitch_context_result: "PitchContextResult | None" = None,
        second_pitch_result: "SecondPitchResult | str | None" = None,
        chart_confidence_result: "ChartConfidence | str | None" = None,
        phoneme_word_starts_result: str | None = None,
        heard_word_starts_result: str | None = None,
        lyrics_source: str | None = None,
        lyrics_heard: str | None = None,
        lyrics_file: str | None = None,
) -> None:
    """Write ultrasinger_parameter.info with all conversion settings and score results.

    ``lyrics_source`` names where the found lyrics come from (LRCLIB when not given),
    ``lyrics_heard`` how many of the transcribed words they had (see ``_lyrics_the_singing_has``),
    ``lyrics_file`` the user's lyrics file of the song, when there is one.
    """
    from datetime import datetime, timezone

    info_path = os.path.join(output_folder, "ultrasinger_parameter.info")
    try:
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"UltraSinger v{settings.APP_VERSION} — Conversion Settings\n")
            f.write(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")
            f.write("=" * 60 + "\n\n")

            # Input / Output
            f.write("[Input / Output]\n")
            f.write(f"  Input:                    {settings.input_file_path}\n")
            f.write(f"  Output folder:            {settings.output_folder_path}\n")
            if settings.title_note:
                f.write(f"  Title note:               {settings.title_note}\n")
            f.write(f"  Format version:           {settings.format_version.value}\n")
            f.write(f"  Line break timing:        {settings.linebreak_timing}\n")
            f.write(f"  Line splitting:           {settings.split_lines}\n")
            f.write(f"  PO token used:            {bool(settings.yt_po_token)}\n")
            f.write(f"  Download rate limit:      {_limit_text(settings.download_rate_limit, ' KiB/s')}\n")
            f.write(f"  Max video resolution:     {_limit_text(settings.max_video_resolution, 'p')}\n")
            f.write(f"  Max video fps:            {_limit_text(settings.max_video_fps, ' fps')}\n")
            f.write("\n")

            # Transcription
            f.write("[Transcription]\n")
            f.write(f"  Transcriber:              {settings.transcriber}"
                    f"{f' -> {settings.transcriber_used}' if settings.transcriber_used else ''}\n")
            f.write(f"  Whisper model:            {settings.whisper_model.value if hasattr(settings.whisper_model, 'value') else settings.whisper_model}\n")
            f.write(f"  Whisper batch size:       {settings.whisper_batch_size}\n")
            f.write(f"  Whisper compute type:     {settings.whisper_compute_type or 'auto'}\n")
            f.write(f"  Whisper align model:      {settings.whisper_align_model or '(default)'}\n")
            f.write(f"  Singing aligner:          {_singing_aligner_info()}\n")
            f.write(f"  Separator backend:        {settings.separator_backend.value}\n")
            if settings.separator_backend == SeparatorBackend.AUDIO_SEPARATOR:
                model_name = settings.audio_separator_model.value if hasattr(settings.audio_separator_model, 'value') else settings.audio_separator_model
            else:
                model_name = settings.demucs_model.value if hasattr(settings.demucs_model, 'value') else settings.demucs_model
            f.write(f"  Separator model:          {model_name}\n")
            lang_display = settings.language or "auto-detect"
            if not settings.language and detected_language:
                lang_display = f"auto-detect → {detected_language}"
            f.write(f"  Language:                 {lang_display}\n")
            f.write(f"  Keep numbers:             {settings.keep_numbers}\n")
            f.write(f"  VAD onset:                {settings.vad_onset}\n")
            f.write(f"  VAD offset:               {settings.vad_offset}\n")
            f.write(f"  No-speech threshold:      {settings.no_speech_threshold}\n")
            f.write("\n")

            # Pipeline: what made the notes. The transcription is skipped while
            # synced lyrics found before it, or a remote speech-to-text provider
            # that replaces it (the OpenAI-compatible one), can make them
            # (whisper_skipped); it only runs when they fail. A re-pitch of
            # an UltraStar txt never transcribes.
            transcription_ran = not whisper_skipped and not settings.ignore_audio
            f.write("[Pipeline]\n")
            # "  LRCLIB synced lyrics:     " (or the lyrics' source), the values in one column
            synced_label = f"  {(lyrics_source or 'LRCLIB') + ' synced lyrics:':<25} "
            plain_label = f"  {(lyrics_source or 'LRCLIB') + ' plain lyrics:':<25} "
            if has_synced_lyrics:
                synced_line = f"{synced_label}found (but alignment failed)\n"
            elif rejected_synced_language:
                synced_line = (f"{synced_label}found but rejected (in {rejected_synced_language}, "
                               "another language than the singing)\n")
            elif synced_of_other_recording:
                synced_line = (f"{synced_label}found, of another recording ({synced_of_other_recording}): "
                               "their times were not used\n")
            else:
                synced_line = f"{synced_label}not found\n"
            if settings.ignore_audio:
                f.write("  Pipeline:                 Re-pitch (notes and lyrics of the UltraStar txt)\n")
                f.write("  Transcription:            skipped\n")
            elif settings.disable_reference_lyrics:
                f.write("  Pipeline:                 Standard transcription (reference lyrics disabled)\n")
                f.write(f"{synced_label}found (not aligned: reference lyrics disabled)\n"
                        if has_synced_lyrics else synced_line)
                f.write("  Transcription:            full\n")
                f.write("  Alignment:                WhisperX wav2vec2\n")
            elif reference_first_used and reference_recovered and not (remote_stt_used or plain_lyrics_used):
                f.write("  Pipeline:                 Reference-Lyrics-First (recovered after language correction)\n")
                f.write(f"{synced_label}found\n")
                if synced_lyrics_check is not None:
                    f.write(f"  Synced lyrics checked:    {synced_lyrics_check}\n")
                f.write("  Transcription:            full (for language correction)\n")
                f.write("  Alignment:                wav2vec2 CTC forced alignment\n")
            elif reference_first_used and remote_stt_used:
                f.write("  Pipeline:                 Remote STT (text) + local alignment\n")
                f.write(synced_line)
                if whisper_skipped:
                    f.write("  Transcription:            skipped\n")
                elif not gives_word_times(settings.remote_stt_provider):
                    f.write("  Transcription:            full (its words placed the lines of the remote text)\n")
                else:
                    f.write("  Transcription:            full (for language correction)\n")
                f.write("  Alignment:                wav2vec2 CTC forced alignment\n")
            elif reference_first_used and plain_lyrics_used:
                f.write("  Pipeline:                 Reference-Lyrics-First (plain)\n")
                f.write(synced_line)
                f.write(f"{plain_label}the text of the synced lyrics\n" if plain_from_synced
                        else f"{plain_label}found\n")
                if plain_lyrics_placement is not None:
                    f.write(f"  Plain lyrics placed:      {plain_lyrics_placement}\n")
                if not whisper_skipped:
                    f.write("  Transcription:            full (its text replaced by the plain lyrics)\n")
                elif (plain_lyrics_placement is not None and plain_lyrics_placement.with_words
                      and plain_lyrics_placement.words_from == "transcription"):
                    # it ran to check the synced lyrics, which then failed to align
                    f.write("  Transcription:            for the check of the synced lyrics only\n")
                else:
                    f.write("  Transcription:            skipped\n")
                f.write("  Alignment:                wav2vec2 CTC forced alignment\n")
            elif reference_first_used and has_synced_lyrics:
                f.write("  Pipeline:                 Reference-Lyrics-First (synced)\n")
                f.write(f"{synced_label}found\n")
                if synced_lyrics_check is not None:
                    f.write(f"  Synced lyrics checked:    {synced_lyrics_check}\n")
                    if whisper_skipped and not isinstance(synced_lyrics_check, str):
                        f.write("  Transcription:            for the check only (its words check the line times)\n")
            elif has_synced_lyrics:
                f.write("  Pipeline:                 Transcription (reference-first failed, fell back)\n")
                f.write(synced_line)
                f.write("  Transcription:            full\n")
            else:
                f.write("  Pipeline:                 Standard transcription\n")
                f.write(synced_line)
                f.write("  Transcription:            full\n")
                f.write("  Alignment:                WhisperX wav2vec2\n")
            if lyrics_heard:
                f.write(f"  Lyrics heard:             {lyrics_heard}\n")
            # Language detection method
            _LANG_SOURCE_LABELS = {
                "manual": f"manual (--language {settings.language})",
                "video_platform": f"video platform metadata -> {detected_language}",
                "whisper_fast": f"Whisper tiny (fast) -> {detected_language}",
                "transcription": f"full transcription -> {detected_language}",
                "pending": "unknown",
            }
            lang_method = _LANG_SOURCE_LABELS.get(lang_source, lang_source)
            f.write(f"  Language detection:        {lang_method}\n")
            f.write(f"  Language used:             {detected_language or '(none)'}\n")

            # Language hint: did the transcriber receive an explicit language?
            # Only --language is passed to it; it detects the language itself otherwise.
            whisper_had_hint = settings.language is not None
            if transcription_ran:
                if whisper_had_hint:
                    hint_lang = settings.language or detected_language or "?"
                    f.write(f"  Transcriber language hint: yes (--language {hint_lang})\n")
                else:
                    f.write("  Transcriber language hint: no (auto-detect)\n")

            # Language correction (if initial fast-detect was wrong)
            if initial_language and initial_language != detected_language:
                f.write(f"  Language correction:       {initial_language} -> {detected_language}\n")
                if reference_recovered:
                    f.write("  Reference recovery:        yes (retried with corrected language)\n")
                else:
                    f.write("  Reference recovery:        no (stayed on Whisper pipeline)\n")
            f.write("\n")

            # Post-processing
            f.write("[Post-Processing]\n")
            f.write(f"  Hyphenation:              {settings.hyphenation}\n")
            f.write(f"  Vocal separation:         {settings.use_separated_vocal}\n")
            f.write(f"  Quantize to key:          {settings.quantize_to_key}\n")
            f.write(f"  Vocal center correction:  {settings.vocal_center_correction}\n")
            f.write(f"  Onset correction:         {settings.onset_correction}\n")
            phoneme_note = f" ({phoneme_word_starts_result})" if phoneme_word_starts_result else ""
            f.write(f"  Phoneme word starts:      {settings.phoneme_word_starts}{phoneme_note}\n")
            heard_note = f" ({heard_word_starts_result})" if heard_word_starts_result else ""
            f.write(f"  Heard word starts:        {settings.heard_word_starts}{heard_note}\n")
            f.write(f"  Syllable split:           {settings.syllable_split}\n")
            f.write(f"  Vocal gap fill:           {settings.vocal_gap_fill}\n")
            f.write(f"  Pitch-change split:       {settings.pitch_change_split}\n")
            f.write(f"  Join same-pitch holds:    {settings.join_held_repeats}\n")
            f.write(f"  Reference lyrics:         {not settings.disable_reference_lyrics}\n")
            f.write(f"  Pitcher backend:          {settings.pitcher}\n")
            f.write(f"  Pitch-based notes:        {settings.pitch_notes}\n")
            f.write(f"  Octave spike snap:        {settings.octave_snap}\n")
            consistency = octave_consistency_wanted(settings.octave_consistency, model_segmentation_used)
            consistency_note = (" (default for the segmentation-model notes)"
                                if model_segmentation_used and settings.octave_consistency is None else "")
            f.write(f"  Octave consistency:       {consistency}{consistency_note}\n")
            if settings.note_model != note_model_choice.AUTO:
                f.write(f"  Note model:               {settings.note_model}"
                        f"{f' ({note_model.problem})' if note_model.problem else ''}\n")
            if note_model.source != note_model_choice.NONE:
                status = "applied" if model_segmentation_used else "not applied (word-based notes kept)"
                source = {note_model_choice.OWN: os.path.basename(settings.segmentation_model or ""),
                          note_model_choice.REPOSITORY: f"repository {settings.segmentation_model_repo}",
                          note_model_choice.DOWNLOADED: note_model_entry.TITLE}[note_model.source]
                f.write(f"  Segmentation model:       {source} ({status})\n")
                f.write(f"  Lead-vocal pitch:         {settings.lead_vocal_pitch}\n")
                f.write(f"  Notes without lyrics:     {settings.notes_without_lyrics}\n")
            else:
                f.write(f"  Segmentation model:       (none, word-based notes)\n")
            if settings.pitch_context == PITCH_CONTEXT_OFF:
                f.write("  Pitch context:            off\n")
            else:
                pitch_context_model = _pitch_context_model_name() or "no model file"
                f.write(f"  Pitch context:            {settings.pitch_context} ({pitch_context_model}): "
                        f"{pitch_context_result or 'not applied'}\n")
            if second_pitch_result is not None:
                f.write(f"  Second pitch opinion:     {note_model_entry.TITLE}: {second_pitch_result}\n")
            elif not settings.second_pitch:
                f.write("  Second pitch opinion:     off\n")
            # The attribution the licence asks for, where the model had a part in the notes
            if (second_pitch_result is not None and not isinstance(second_pitch_result, str)
                    or note_model.source == note_model_choice.DOWNLOADED and model_segmentation_used):
                for line in note_model_entry.credit_lines():
                    f.write(f"  Note model credits:       {line}\n")
            if not settings.chart_confidence:
                f.write("  Chart confidence:         off\n")
            elif chart_confidence_result is None:
                f.write("  Chart confidence:         not estimated (no model)\n")
            else:
                told = (chart_confidence_result if isinstance(chart_confidence_result, str)
                        else chart_confidence_result.summary())
                model_name = _chart_confidence_model_name()
                f.write(f"  Chart confidence:         {told}{f' ({model_name})' if model_name else ''}\n")
            rap_info = (" (notes without a pitch as rap notes)"
                        if settings.freestyle_detection and settings.unpitched_as_rap else "")
            f.write(f"  Freestyle detection:      {settings.freestyle_detection}{rap_info}\n")
            f.write(f"  Noise reduction:          {settings.denoise_noise_reduction} dB\n")
            f.write(f"  Noise floor:              {settings.denoise_noise_floor} dB\n")
            f.write(f"  Noise floor tracking:     {settings.denoise_track_noise}\n")
            f.write("\n")

            # Overrides
            f.write("[Overrides]\n")
            f.write(f"  BPM override:             {settings.bpm_override or '(none)'}\n")
            f.write(f"  Octave shift:             {settings.octave_shift if settings.octave_shift is not None else '(none)'}\n")
            f.write("\n")

            # Output options
            f.write("[Output Options]\n")
            f.write(f"  Create MIDI:              {settings.create_midi}\n")
            f.write(f"  Create plots:             {settings.create_plot}\n")
            f.write(f"  Create audio chunks:      {settings.create_audio_chunks}\n")
            f.write(f"  Create karaoke:           {settings.create_karaoke}\n")
            f.write(f"  Write metadata tags:      {settings.write_metadata_tags}\n")
            f.write(f"  Keep audio in video:      {settings.keep_audio_in_video}\n")
            f.write(f"  Keep cache:               {settings.keep_cache}\n")
            f.write(f"  Cache folder:             {settings.cache_folder or 'default'}\n")
            f.write("\n")

            # Device
            f.write("[Device]\n")
            f.write(f"  PyTorch device:           {settings.pytorch_device}\n")
            f.write(f"  Force CPU:                {settings.force_cpu}\n")
            f.write(f"  Force Whisper CPU:        {settings.force_whisper_cpu}\n")
            import torch
            f.write(f"  PyTorch build:            {torch.__version__}\n")
            f.write(f"  cuDNN deterministic:      {torch.backends.cudnn.deterministic}\n")
            f.write(f"  cuDNN benchmark:          {torch.backends.cudnn.benchmark}\n")
            f.write(f"  Deterministic algorithms: {torch.are_deterministic_algorithms_enabled()}\n")
            f.write(f"  CUBLAS_WORKSPACE_CONFIG:  {os.environ.get('CUBLAS_WORKSPACE_CONFIG', '(not set)')}\n")
            from modules.DeviceDetection.device_detection import nondeterministic_warnings
            if nondeterministic_warnings:
                f.write(f"  Non-deterministic ops:    {len(nondeterministic_warnings)} detected (would crash in strict mode)\n")
                for w in nondeterministic_warnings:
                    f.write(f"    - {w}\n")
            else:
                f.write("  Non-deterministic ops:    none detected\n")
            f.write("\n")

            # Refinement
            f.write("[Refinement]\n")
            f.write(f"  Enabled:                  {settings.refine_from_vocal}\n")
            if settings.refine_from_vocal:
                pitch_note = (" (well-tracked segmentation-model notes keep their pitch)"
                              if model_segmentation_used and settings.refine_pitch else "")
                f.write(f"  Pitch refinement:         {settings.refine_pitch}{pitch_note}\n")
                model_note = " (skipped for segmentation-model notes)" if model_segmentation_used else ""
                timing_note = model_note if settings.refine_timing else ""
                gap_note = model_note if settings.refine_gap else ""
                f.write(f"  Timing refinement:        {settings.refine_timing}{timing_note}\n")
                f.write(f"  GAP refinement:           {settings.refine_gap}{gap_note}\n")
                f.write(f"  Hit ratio threshold:      {settings.refine_hit_ratio}\n")
                f.write(f"  Timing threshold:         {settings.refine_timing_threshold} ms\n")
            f.write(f"  Chart style:              {settings.chart_style}\n")
            f.write(f"  ptAKF refit:              {settings.ptakf_refit}\n")
            if settings.ptakf_refit:
                f.write(f"  Refit min note length:    {settings.ptakf_refit_min_note_ms} ms\n")
                f.write(f"  Refit fill:               {settings.ptakf_refit_fill}\n")
                if settings.ptakf_refit_fill:
                    f.write(f"  Refit fill min run:       {settings.ptakf_refit_fill_min_ms} ms\n")
            f.write(f"  Golden notes:             {settings.golden_notes}\n")
            f.write(f"  Vocal runs as notes:      {settings.vocal_runs_as_notes}\n")
            if settings.vocal_runs_as_notes:
                f.write(f"  Vocal runs threshold:     {settings.vocal_runs_threshold} semitones\n")
            f.write("\n")

            # Lyrics Lookup
            f.write("[Lyrics Lookup]\n")
            f.write(f"  Enabled:                  {settings.lyrics_lookup}\n")
            f.write(f"  Lyrics file:              {lyrics_file or 'none'}\n")
            f.write(f"  Lyrics sources folder:    {settings.lyrics_sources_dir or 'default'}\n")
            if settings.repository_plugins:
                f.write(f"  Repository plugins:       {_model_repository() or 'no repository set'}\n")
            else:
                f.write("  Repository plugins:       off\n")
            if lyrics_lookup_result is not None:
                f.write(f"  Words corrected:          {lyrics_lookup_result.words_corrected}\n")
                f.write(f"  Words kept:               {lyrics_lookup_result.words_kept}\n")
                f.write(f"  Words total:              {lyrics_lookup_result.words_total}\n")
                f.write(f"  Reference words:          {lyrics_lookup_result.reference_words}\n")
            f.write("\n")

            # LLM
            f.write("[LLM Lyric Correction]\n")
            f.write(f"  Enabled:                  {settings.llm_correct_lyrics}\n")
            if settings.llm_correct_lyrics:
                f.write(f"  API base URL:             {settings.llm_api_base_url}\n")
                f.write(f"  Model:                    {settings.llm_model}\n")
                retry_str = f"yes ({settings.llm_retry_max}x, {settings.llm_retry_wait}s wait)" if settings.llm_retry_on_rate_limit else "no"
                f.write(f"  Retry on rate limit:      {retry_str}\n")
                if llm_result is not None:
                    retry_info = f", {llm_result.retries} retries" if llm_result.retries > 0 else ""
                    if llm_result.errors == 0:
                        f.write(f"  Status:                   OK ({llm_result.chunks_ok}/{llm_result.chunks_total} chunks, {llm_result.corrections} corrections{retry_info})\n")
                    elif llm_result.chunks_ok > 0:
                        f.write(f"  Status:                   PARTIAL ({llm_result.chunks_ok}/{llm_result.chunks_total} chunks OK, {llm_result.errors} errors, {llm_result.corrections} corrections{retry_info})\n")
                    else:
                        f.write(f"  Status:                   FAILED (all {llm_result.chunks_total} chunks failed{retry_info})\n")
                    if llm_result.last_error:
                        f.write(f"  Last error:               {llm_result.last_error}\n")
                elif not transcription_ran:
                    # It corrects the words of the local transcription
                    f.write("  Status:                   not run (no local transcription to correct)\n")
            f.write("\n")

            # Remote STT
            f.write("[Remote Speech-to-Text]\n")
            f.write(f"  Enabled:                  {settings.remote_stt}\n")
            if settings.remote_stt:
                remote_url, remote_model = _remote_stt_endpoint()
                f.write(f"  Provider:                 {settings.remote_stt_provider}"
                        + ("" if gives_word_times(settings.remote_stt_provider)
                           else " (text only; its lines placed by the words of the local transcription)") + "\n")
                f.write(f"  API base URL:             {remote_url}\n")
                f.write(f"  Model:                    {remote_model}\n")
                f.write(f"  Timeout:                  {settings.remote_stt_timeout}s\n")
                remote_retry_str = (
                    f"yes ({settings.remote_stt_retry_max}x, {settings.remote_stt_retry_wait}s wait)"
                    if settings.remote_stt_retry_on_rate_limit else "no"
                )
                f.write(f"  Retry on rate limit:      {remote_retry_str}\n")
                if remote_stt_used:
                    remote_use = "yes (its text made the notes)"
                elif remote_stt_words_used:
                    remote_use = "yes (its words placed the lines of the plain lyrics)"
                elif remote_stt_answer == "answered":
                    remote_use = "asked, its answer not used"
                elif remote_stt_answer == "failed":
                    remote_use = "asked, no usable answer (see the console)"
                else:
                    remote_use = "no"
                f.write(f"  Used this run:            {remote_use}\n")
            f.write("\n")

            # Score results
            if uscore_result:
                f.write("=" * 60 + "\n")
                f.write("[Score Results]\n")
                f.write("  Game score (ptAKF vs vocals):\n")
                for name in ("easy", "medium", "hard"):
                    diff_result = uscore_result.get(name)
                    if diff_result is None:
                        continue
                    f.write(f"  {name.capitalize()}:\n")
                    f.write(f"    Total:                  {diff_result['total_pct']:.1f}%\n")
                    f.write(f"    Notes points:           {diff_result['notes_points']}\n")
                    f.write(f"    Line bonus:             {diff_result['line_bonus']}\n")
                    f.write(f"    Golden points:          {diff_result['golden_points']}\n")
                    f.write(f"    Beats hit/total:        {diff_result['beats_hit']}/{diff_result['beats_total']}\n")
            elif simple_score is not None or accurate_score is not None:
                # Fallback: no ultrastar-score package available, only the
                # internal simple/accurate estimate (measured against
                # SwiftF0 data, not the actual game scoring algorithm).
                f.write("=" * 60 + "\n")
                f.write("[Score Results]\n")
                if simple_score is not None:
                    pct = round(simple_score.score / 100, 2)
                    f.write("  Simple (octave-ignoring):\n")
                    f.write(f"    Total:                  {simple_score.score} ({pct}%)\n")
                    f.write(f"    Notes:                  {simple_score.notes}\n")
                    f.write(f"    Golden notes:           {simple_score.golden}\n")
                    f.write(f"    Line bonus:             {simple_score.line_bonus}\n")
                    f.write(f"    Max possible:           {simple_score.max_score}\n")
                if accurate_score is not None:
                    pct = round(accurate_score.score / 100, 2)
                    f.write("  Accurate (octave-matched):\n")
                    f.write(f"    Total:                  {accurate_score.score} ({pct}%)\n")
                    f.write(f"    Notes:                  {accurate_score.notes}\n")
                    f.write(f"    Golden notes:           {accurate_score.golden}\n")
                    f.write(f"    Line bonus:             {accurate_score.line_bonus}\n")
                    f.write(f"    Max possible:           {accurate_score.max_score}\n")

        print(f"{ULTRASINGER_HEAD} Settings info written to {blue_highlighted(info_path)}")
    except OSError as e:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Could not write settings info: {e}")


def split_syllables_into_segments(
        transcribed_data: list[TranscribedData],
        real_bpm: float) -> list[TranscribedData]:
    """Split every syllable into sub-segments

    This splits long syllables (including hyphenated ones) into smaller segments
    to allow detect for pitch changes within a syllable (e.g., singing a scale).
    """
    syllable_segment_size = get_sixteenth_note_second(real_bpm)
    thirtytwo_note = get_thirtytwo_note_second(real_bpm)

    segment_size_decimal_points = len(str(syllable_segment_size).split(".")[1])
    new_data = []

    for i, data in enumerate(transcribed_data):
        duration = data.end - data.start

        # If duration is less than or equal to a 16th note, don't split
        if duration <= syllable_segment_size:
            new_data.append(data)
            continue

        has_space = str(data.word).endswith(" ")
        first_segment = copy.deepcopy(data)
        filler_words_start = data.start + syllable_segment_size
        remainder = data.end - filler_words_start
        first_segment.end = filler_words_start
        if has_space:
            first_segment.word = first_segment.word[:-1]

        first_segment.is_word_end = False
        new_data.append(first_segment)

        full_segments, partial_segment = divmod(remainder, syllable_segment_size)

        if full_segments >= 1:
            first_segment.is_hyphen = True
            for i in range(int(full_segments)):
                segment = TranscribedData()
                segment.word = "~"
                segment.start = filler_words_start + round(
                    i * syllable_segment_size, segment_size_decimal_points
                )
                segment.end = segment.start + syllable_segment_size
                segment.is_hyphen = True
                segment.is_word_end = False
                new_data.append(segment)

        # Only add a partial_segment if it's at least as long as a 32nd note
        # Otherwise add it to the last note
        if partial_segment >= thirtytwo_note:
            first_segment.is_hyphen = True
            segment = TranscribedData()
            segment.word = "~"
            segment.start = filler_words_start + round(
                full_segments * syllable_segment_size, segment_size_decimal_points
            )
            segment.end = segment.start + partial_segment
            segment.is_hyphen = True
            segment.is_word_end = False
            new_data.append(segment)
        elif full_segments >= 1 or len(new_data) > 0:
            # Add remaining time to the last note
            new_data[-1].end += partial_segment

        if has_space:
            new_data[-1].word += " "
            new_data[-1].is_word_end = True
    return new_data


def merge_syllable_segments(midi_segments: list[MidiSegment],
                            transcribed_data: list[TranscribedData],
                            real_bpm: float,
                            preserve_syllables: bool = False) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Merge sub-segments of a syllable where the pitch is the same

    This function handles three cases:
    1. Merge consecutive ~ segments with the SAME pitch (same note held)
    2. Detect and merge SLIDES: short ~ segments with ±1-2 semitone jumps between syllables
    3. Merge ANY consecutive segments (including regular syllables) with the SAME pitch into one word

    When *preserve_syllables* is ``True``, case 3 is skipped so that
    hyphenated syllables stay as separate notes even when they share
    the same pitch.  After the main merge loop, any surviving ``~``
    markers are absorbed into adjacent real syllables.

    Raises ``ValueError`` when the lists differ in length: they are paired
    by index, so the words would shift against the notes and the last notes
    would be lost.
    """
    if len(midi_segments) != len(transcribed_data):
        raise ValueError(
            f"{len(midi_segments)} notes but {len(transcribed_data)} transcribed "
            "syllables - they must pair up one to one"
        )

    sixteenth_note = get_sixteenth_note_second(real_bpm)
    # Slides are typically very short (1-2 16th notes)
    max_slide_duration = sixteenth_note * 2

    new_data = []
    new_midi_notes = []

    previous_data = None

    for i, data in enumerate(transcribed_data):
        # Check if previous element exists
        is_same_note = i > 0 and midi_segments[i].note == midi_segments[i - 1].note
        has_breath_pause = False

        if previous_data is not None:
            has_breath_pause = (data.start - previous_data.end) > sixteenth_note

        # Check if current word is a ~ segment (continuation marker)
        current_word_stripped = str(data.word).strip()
        is_tilde_segment = current_word_stripped == "~"

        # Slide detection: Detect short ~ segments with small pitch jumps
        is_potential_slide = False
        if i > 0 and is_tilde_segment:
            duration = data.end - data.start

            # Calculate pitch jump in semitones
            try:
                prev_midi = librosa.note_to_midi(midi_segments[i - 1].note)
                curr_midi = librosa.note_to_midi(midi_segments[i].note)
                semitone_diff = abs(curr_midi - prev_midi)

                # Slide: Short duration AND small pitch jump (1-2 semitones)
                is_potential_slide = (duration <= max_slide_duration and
                                     semitone_diff <= 2 and
                                     semitone_diff > 0)
            except:
                # Ignore slide detection on error
                pass

        # Check if current segment should be merged with previous due to same pitch
        should_merge_same_pitch = False
        if (i > 0 and
            previous_data is not None and
            not is_tilde_segment and  # Not a ~ segment
            is_same_note and
            not has_breath_pause and
            not previous_data.is_word_end and  # Don't merge across word boundaries
            not preserve_syllables):  # Skip when preserving syllables
            should_merge_same_pitch = True

        should_merge_tilde = (is_tilde_segment and
                             previous_data is not None and
                             (is_same_note or is_potential_slide) and
                             not has_breath_pause)

        if should_merge_tilde:
            new_data[-1].end = data.end
            new_midi_notes[-1].end = data.end

            # For slides: Keep the original note (not the transition note)
            if is_potential_slide and not is_same_note:
                new_midi_notes[-1].note = midi_segments[i - 1].note

            # Propagate LRCLIB metadata from merged segment
            if data.line_break_after:
                new_data[-1].line_break_after = True
                new_midi_notes[-1].line_break_after = True
            if data.is_freestyle:
                new_data[-1].is_freestyle = True
                new_midi_notes[-1].note_type = "F"

            # Take over space and word_end flag from current segment
            # "~ " means end of word - add space to previous segment
            if str(data.word).endswith(" "):
                if not new_data[-1].word.endswith(" "):
                    new_data[-1].word += " "
                if not new_midi_notes[-1].word.endswith(" "):
                    new_midi_notes[-1].word += " "
                new_data[-1].is_word_end = True

        elif should_merge_same_pitch:
            # Merge regular syllable with previous syllable (same pitch)
            new_data[-1].end = data.end
            new_midi_notes[-1].end = data.end

            # Propagate LRCLIB metadata from merged segment
            if data.line_break_after:
                new_data[-1].line_break_after = True
                new_midi_notes[-1].line_break_after = True
            if data.is_freestyle:
                new_data[-1].is_freestyle = True
                new_midi_notes[-1].note_type = "F"

            # Check if current word has space at end before stripping
            has_space = str(data.word).endswith(" ")

            # Concatenate the words (remove trailing space from previous, add current word)
            prev_word = new_data[-1].word.rstrip()
            curr_word = data.word.rstrip()

            # Remove ~ from BOTH previous and current word if present
            if prev_word == "~":
                prev_word = ""
            if curr_word.startswith("~"):
                curr_word = curr_word[1:]

            # Concatenate
            new_data[-1].word = prev_word + curr_word
            new_midi_notes[-1].word = prev_word + curr_word

            # Preserve space at end if current segment had it
            if has_space:
                new_data[-1].word += " "
                new_midi_notes[-1].word += " "

            if data.is_word_end:
                new_data[-1].is_word_end = True
                new_data[-1].is_hyphen = False
            else:
                # Keep hyphen status if either segment was hyphenated
                new_data[-1].is_hyphen = new_data[-1].is_hyphen or data.is_hyphen

        else:
            # Add as new segment
            new_data.append(data)
            new_midi_notes.append(midi_segments[i])

        previous_data = data

    # When preserving syllables, absorb any surviving ~ markers into
    # adjacent real segments so no tilde text appears in the output.
    if preserve_syllables:
        new_midi_notes, new_data = _absorb_tilde_segments(new_midi_notes, new_data)

    return new_midi_notes, new_data


def _absorb_tilde_segments(
    midi_segments: list[MidiSegment],
    transcribed_data: list[TranscribedData],
) -> tuple[list[MidiSegment], list[TranscribedData]]:
    """Absorb surviving ``~`` segments into the nearest real syllable.

    After the main merge loop with ``preserve_syllables=True``, some
    ``~`` markers may survive when they have a large pitch jump from
    the previous segment.  This function merges each ``~`` into the
    adjacent segment whose pitch matches best (preferring the next
    real syllable, falling back to the previous one).
    """
    if not transcribed_data:
        return midi_segments, transcribed_data

    result_data: list[TranscribedData] = []
    result_midi: list[MidiSegment] = []

    for i, data in enumerate(transcribed_data):
        is_tilde = str(data.word).strip() == "~"
        if not is_tilde:
            result_data.append(data)
            result_midi.append(midi_segments[i])
            continue

        # Try to absorb into previous segment
        if result_data:
            result_data[-1].end = data.end
            result_midi[-1].end = data.end
            # Propagate LRCLIB metadata from absorbed segment
            if data.line_break_after:
                result_data[-1].line_break_after = True
                result_midi[-1].line_break_after = True
            if data.is_freestyle:
                result_data[-1].is_freestyle = True
                result_midi[-1].note_type = "F"
            # Carry over word_end and trailing space
            if str(data.word).endswith(" "):
                if not result_data[-1].word.endswith(" "):
                    result_data[-1].word += " "
                result_data[-1].is_word_end = True
        else:
            # No previous segment — keep as-is (shouldn't normally happen)
            result_data.append(data)
            result_midi.append(midi_segments[i])

    return result_midi, result_data


def create_audio_chunks(process_data):
    if not settings.ignore_audio:
        create_audio_chunks_from_transcribed_data(
            process_data.process_data_paths,
            process_data.transcribed_data)
    else:
        create_audio_chunks_from_ultrastar_data(
            process_data.process_data_paths,
            process_data.parsed_file
        )


def is_url(path: str) -> bool:
    """Whether the input (-i) is a link to a video, not a local file."""
    return path.lower().startswith(("http://", "https://"))


def _check_lyrics_options():
    """The lyrics (LyricsInfo) of the file of ``--lyrics_file``, None without
    the option. The file has to hold lyrics: no other lyrics are looked up in
    its place, so a file that cannot be used ends the conversion. The lyrics
    are read here once and kept: the file is not needed again. A folder of
    ``--lyrics_sources_dir`` that is not there is told (it may be a typing
    error), and the conversion goes on without it."""
    from modules.lyrics_sources import read_lyrics_file

    lyrics = None
    if settings.lyrics_file:
        try:
            lyrics = read_lyrics_file(settings.lyrics_file)
        except (OSError, ValueError) as error:
            print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} the lyrics file "
                  f"{blue_highlighted(settings.lyrics_file)} cannot be used ({error})")
            sys.exit(1)
    if settings.lyrics_sources_dir and not os.path.isdir(settings.lyrics_sources_dir):
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the folder of lyrics sources "
              f"{blue_highlighted(settings.lyrics_sources_dir)} does not exist: no lyrics source is asked")
    return lyrics


def _own_lyrics(lyrics_of_option=None) -> tuple:
    """The user's lyrics file of the song and its lyrics (LyricsInfo): the one
    given with ``--lyrics_file`` (``lyrics_of_option``, see
    ``_check_lyrics_options``), else the one that lies next to a local input
    file under its name. ``(None, None)`` when there is none, and for the
    re-pitch of an UltraStar txt, which keeps the lyrics of its chart."""
    from modules.lyrics_sources import sidecar_lyrics

    if settings.ignore_audio:
        return None, None
    if settings.lyrics_file and lyrics_of_option is not None:
        return settings.lyrics_file, lyrics_of_option
    if settings.input_file_path and not is_url(settings.input_file_path) and os.path.isfile(settings.input_file_path):
        return sidecar_lyrics(settings.input_file_path) or (None, None)
    return None, None


def _lyrics_language_check(lyrics_info, text: str, language, language_is_confident: bool):
    """``check_lyrics_language`` for found lyrics. Lyrics the user gave for the
    song are used whatever language the audio was taken for (see
    ``LyricsInfo.trusted``); the language they look like is still told."""
    use_lyrics, lyrics_language = check_lyrics_language(text, language, language_is_confident)
    return use_lyrics or getattr(lyrics_info, "trusted", False) is True, lyrics_language


def _lyrics_wanted(process_data: ProcessData) -> bool:
    """Whether the song gets lyrics from outside: from the user's file, or
    looked up by its artist and title."""
    return bool(getattr(process_data, "own_lyrics", None) is not None
                or (settings.lyrics_lookup and process_data.media_info.artist and process_data.media_info.title))


def _lookup_lyrics(process_data: ProcessData):
    """The lyrics of the song (LyricsInfo or None): of the user's file, else
    of the lyrics databases and the user's lyrics sources (the local ones
    and, with ``--repository_plugins``, those of the repository)."""
    from modules.lyrics_sources import default_sources_dir, find_song_lyrics

    # The plugins are only brought up to date for a lookup that asks them: not for the
    # user's own lyrics, nor for a song without artist or title (it is not looked up)
    plugins = {}
    if (settings.lyrics_lookup and getattr(process_data, "own_lyrics", None) is None
            and (process_data.media_info.artist or "").strip() and (process_data.media_info.title or "").strip()):
        try:
            plugins_dir = _repository_plugins_dir()
        except Exception as e:  # noqa: BLE001 - the lyrics are looked up without the plugins then
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the plugins of the repository are not "
                  f"used ({e!r})")
            plugins_dir = None
        if plugins_dir is not None:
            plugins["repository_plugins_dir"] = plugins_dir
    return find_song_lyrics(
        process_data.media_info.artist, process_data.media_info.title,
        duration=audio_length(process_data.process_data_paths.whisper_audio_path),
        own_lyrics=getattr(process_data, "own_lyrics", None),
        own_lyrics_file=getattr(process_data, "lyrics_file", None),
        sources_dir=settings.lyrics_sources_dir or default_sources_dir(),
        lookup=settings.lyrics_lookup,
        **plugins,
    )


def InitProcessData():
    if not is_url(settings.input_file_path) and not os.path.isfile(settings.input_file_path):
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} the input file "
              f"{blue_highlighted(settings.input_file_path)} does not exist")
        sys.exit(1)
    settings.input_file_is_ultrastar_txt = settings.input_file_path.lower().endswith(".txt")
    if settings.input_file_is_ultrastar_txt:
        # Parse Ultrastar txt
        (
            basename,
            settings.output_folder_path,
            audio_file_path,
            ultrastar_class,
            audio_extension,
        ) = parse_ultrastar_txt(settings.input_file_path, settings.output_folder_path,
                                title_note=settings.title_note)
        process_data = from_ultrastar_txt(ultrastar_class)
        process_data.basename = basename
        process_data.process_data_paths.audio_output_file_path = audio_file_path
        process_data.media_info.audio_extension = audio_extension
        # todo: ignore transcribe
        settings.ignore_audio = True

    elif settings.ignore_audio:
        # Re-pitching keeps the notes of an UltraStar txt: other inputs have none
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} --ignore_audio needs an UltraStar .txt as "
            f"input (-i): it keeps the lyrics and timing of that file and only recomputes the pitch"
        )
        sys.exit(1)

    elif is_url(settings.input_file_path):
        # Video URL input
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Full Automatic Mode')}")
        process_data = ProcessData()
        (
            process_data.basename,
            settings.output_folder_path,
            process_data.process_data_paths.audio_output_file_path,
            process_data.media_info
        ) = download_from_video_platform(
            settings.input_file_path, settings.output_folder_path, settings.cookiefile,
            keep_audio_in_video=settings.keep_audio_in_video,
            po_token=settings.yt_po_token,
            limits=DownloadLimits(settings.download_rate_limit, settings.max_video_resolution,
                                  settings.max_video_fps),
            title_note=settings.title_note,
        )
    else:
        # Audio/Video File
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Full Automatic Mode')}")
        process_data = ProcessData()

        # If a video URL was provided (e.g. from browser interceptor),
        # fetch metadata BEFORE deriving the local song identity so that
        # the song is looked up, and the output folder and all its files are
        # named, by the video's artist/title instead of the temporary
        # intercepted filename.
        yt_artist, yt_title, yt_video_title, yt_language, yt_duration = None, None, None, None, None
        video_description, video_thumbnail_url, video_id = "", None, ""
        if settings.video_url:
            try:
                from modules.Audio.video_platform import get_video_info, video_title_from_info
                # The title and the length of the video, from one extraction
                info = get_video_info(settings.video_url, settings.cookiefile, settings.yt_po_token)
                yt_artist, yt_title, yt_video_title, yt_language = video_title_from_info(info)
                yt_duration = info.get("duration") or None
                video_description = info.get("description") or ""
                video_thumbnail_url = info.get("thumbnail") or None
                from modules.song_name_memory import video_key
                video_id = video_key(info)
                print(
                    f"{ULTRASINGER_HEAD} Video platform metadata: "
                    f"{yt_artist} - {yt_title}"
                )
            except Exception as e:
                print(
                    f"{ULTRASINGER_HEAD} Warning: video platform metadata lookup "
                    f"failed: {e}"
                )

        (
            process_data.basename,
            settings.output_folder_path,
            process_data.process_data_paths.audio_output_file_path,
            process_data.media_info,
        ) = infos_from_audio_video_input_file(yt_artist, yt_title, yt_video_title, yt_duration,
                                              video_description, video_thumbnail_url, video_id=video_id)

        if yt_language and not process_data.media_info.language:
            process_data.media_info.language = yt_language
        if settings.video_url:
            process_data.media_info.video_url = settings.video_url

    return process_data


def _align_synced_lyrics(process_data, language: str, allowed_notes) -> list:
    """The notes of the synced lyrics aligned in ``language`` (none when they
    could not be aligned).

    Synced lyrics of a recording much longer or shorter than the audio may be
    of another recording (see ``other_recording``): when their lines then
    mostly miss their LRC times, these times are not used. The synced lyrics
    are dropped, and their text becomes the plain lyrics (unless LRCLIB had
    plain lyrics): the words of the transcription place its lines and sing
    the passages it does not have.

    Synced lyrics of LRCLIB that the singing does not have are replaced by
    the lyrics of the second lyrics database when these fit it clearly
    better (see ``_lyrics_the_singing_has``); without synced lyrics there,
    none are aligned here, and its plain ones are aligned as such.
    """
    from modules.lrclib_client import lrc_text, other_recording
    from modules.Speech_Recognition.reference_lyrics_aligner import (
        LyricsOfOtherRecording,
        create_midi_segments_from_checked_synced_lyrics,
        create_midi_segments_from_reference_lyrics,
    )
    audio_s = audio_length(process_data.process_data_paths.whisper_audio_path)
    of_other_recording = other_recording(process_data.synced_lyrics_length, audio_s)
    # Synced lyrics of this recording are checked by the words of the
    # transcription (lyrics of another recording go their own way: below)
    heard_words = None if of_other_recording else _words_to_check_synced_lyrics(process_data)
    if heard_words:
        _lyrics_the_singing_has(process_data, heard_words, synced=True)
        if not process_data.synced_lyrics:
            return []
        if other_recording(process_data.synced_lyrics_length, audio_s):
            # The lyrics that replaced them are of another recording
            heard_words, of_other_recording = None, True
    if heard_words:
        segments, check = create_midi_segments_from_checked_synced_lyrics(
            synced_lyrics=process_data.synced_lyrics,
            audio_path=process_data.process_data_paths.whisper_audio_path,
            language=language,
            pitched_data=process_data.pitched_data,
            transcription_words=heard_words,
            device=settings.pytorch_device,
            allowed_notes=allowed_notes,
            melisma_split=settings.pitch_change_split,
            align_model_name=settings.whisper_align_model,
        )
        process_data.synced_lyrics_check = check
        return segments
    try:
        return create_midi_segments_from_reference_lyrics(
            synced_lyrics=process_data.synced_lyrics,
            audio_path=process_data.process_data_paths.whisper_audio_path,
            language=language,
            pitched_data=process_data.pitched_data,
            device=settings.pytorch_device,
            allowed_notes=allowed_notes,
            melisma_split=settings.pitch_change_split,
            align_model_name=settings.whisper_align_model,
            other_recording=of_other_recording,
        )
    except LyricsOfOtherRecording as e:
        lengths = f"{process_data.synced_lyrics_length:.0f} s long, the audio {audio_s:.0f} s"
        process_data.synced_lyrics_other_recording = f"{lengths}, {e}"
        print(
            f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the found synced lyrics are of another recording "
            f"({lengths}, {e}): their times are not used, transcribed words place their lines"
        )
        if not process_data.plain_lyrics:
            process_data.plain_lyrics = lrc_text(process_data.synced_lyrics)
            process_data.plain_lyrics_from_synced = True
        process_data.synced_lyrics = None
        return []


def _words_to_check_synced_lyrics(process_data) -> list:
    """The transcribed words that check the times of synced lyrics: those of
    the transcription when it ran, else of one made now (from the cache when
    there is one; the transcription itself stays skipped). None when the
    check is off, with a remote speech-to-text provider that replaces the
    transcription (the OpenAI-compatible one) when it did not run (it is not
    run for the check then), or when the transcription fails:
    the lyrics keep their times."""
    if not settings.check_synced_lyrics:
        process_data.synced_lyrics_check = "no (--disable_synced_lyrics_check)"
        return None
    if process_data.transcription_words:
        return process_data.transcription_words
    if settings.remote_stt and gives_word_times(settings.remote_stt_provider):
        process_data.synced_lyrics_check = "no (not with --remote_stt)"
        return None
    print(f"{ULTRASINGER_HEAD} Transcribing the song to check the times of the synced lyrics")
    try:
        result = transcribe_audio(process_data.process_data_paths.cache_folder_path,
                                  process_data.process_data_paths.whisper_audio_path)
    except Exception as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the transcription failed ({e}): "
              f"the synced lyrics keep their times")
        process_data.synced_lyrics_check = "no (the transcription failed)"
        release_gpu_memory()
        return None
    process_data.check_transcription = result
    process_data.transcription_words = [(w.word, w.start, w.end) for w in sung_words(result.transcribed_data)]
    return process_data.transcription_words


def _lyrics_the_singing_has(process_data, heard_words: list, synced: bool) -> None:
    """Replace lyrics of LRCLIB that the singing does not have (another song,
    a few lines of it only) by the lyrics of the second lyrics database, when
    these clearly have more of the transcribed words (``heard_words``: text,
    start s, end s, in order).

    Of a transcription of at least ``MIN_HEARD_WORDS`` words, fewer than
    ``POOR_HEARD_SHARE`` in the found lyrics (``heard_share``; the synced
    ones when ``synced``, else the plain ones) let the second database be
    asked; its lyrics replace them with at least ``HEARD_SHARE_GAIN`` more.
    A transcription that misheard the song has few words of any lyrics: the
    found ones are kept then. The lyrics are compared once, not in languages
    written without spaces (their words are not split).

    Synced lyrics replace synced ones. In place of plain lyrics (also of the
    text of synced lyrics of another recording), the text of the others is
    taken, and the transcription's words place its lines.
    """
    from modules.lrclib_client import SECOND_DB_NAME, find_on_second_db, lrc_text, report_found_lyrics
    from modules.Speech_Recognition.lyrics_alignment import (
        HEARD_SHARE_GAIN,
        LANGUAGES_WITHOUT_SPACES,
        MIN_HEARD_WORDS,
        POOR_HEARD_SHARE,
        heard_share,
    )
    if (process_data.lyrics_heard is not None or (process_data.lyrics_source or "LRCLIB") != "LRCLIB"
            or process_data.media_info.language in LANGUAGES_WITHOUT_SPACES):
        return
    text = lrc_text(process_data.synced_lyrics) if synced else process_data.plain_lyrics
    share, heard = heard_share((text or "").split(), heard_words)
    if heard < MIN_HEARD_WORDS:
        return
    process_data.lyrics_heard = f"LRCLIB {share:.0%} of the {heard} transcribed words"
    if share >= POOR_HEARD_SHARE:
        return
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the lyrics of LRCLIB have only {share:.0%} of the "
          f"{heard} transcribed words: searching {SECOND_DB_NAME} for lyrics")
    audio_s = audio_length(process_data.process_data_paths.whisper_audio_path)
    try:
        other = find_on_second_db(process_data.media_info.artist, process_data.media_info.title, audio_s)
    except Exception as e:
        print(f"{ULTRASINGER_HEAD} The search on {SECOND_DB_NAME} failed ({e}): keeping the lyrics of LRCLIB")
        return
    # Synced lyrics replace synced ones; else the plain ones, or the text of the synced ones
    other_text = None
    if other is not None:
        other_text = (lrc_text(other.synced_lyrics) if synced and other.synced_lyrics
                      else other.plain_lyrics or lrc_text(other.synced_lyrics or ""))
    if not (other_text or "").strip():
        process_data.lyrics_heard += f"; none found on {SECOND_DB_NAME}"
        print(f"{ULTRASINGER_HEAD} {SECOND_DB_NAME} has no lyrics of the song: keeping the ones of LRCLIB")
        return
    other_share, _ = heard_share(other_text.split(), heard_words)
    process_data.lyrics_heard += f"; {SECOND_DB_NAME} {other_share:.0%}"
    if other_share < share + HEARD_SHARE_GAIN:
        process_data.lyrics_heard += ": kept the ones of LRCLIB"
        print(f"{ULTRASINGER_HEAD} The lyrics on {SECOND_DB_NAME} have {other_share:.0%} of the transcribed words: "
              f"keeping the ones of LRCLIB")
        return
    process_data.lyrics_heard += ": taken"
    print(f"{ULTRASINGER_HEAD} The lyrics on {SECOND_DB_NAME} have {other_share:.0%} of the transcribed words: "
          f"taking them")
    report_found_lyrics(other, audio_s)
    process_data.lyrics_source = other.source
    process_data.lyrics_instead = other
    process_data.synced_lyrics_other_recording = None
    process_data.synced_lyrics_length = other.duration
    if synced and other.synced_lyrics:
        process_data.synced_lyrics = other.synced_lyrics
        process_data.plain_lyrics = other.plain_lyrics
        process_data.plain_lyrics_from_synced = False
    else:
        # Their text placed by the words of the transcription
        process_data.synced_lyrics = None
        process_data.plain_lyrics = other_text
        process_data.plain_lyrics_from_synced = not other.plain_lyrics


def _align_plain_lyrics(process_data, language: str, allowed_notes, remote_transcription):
    """The notes of the plain lyrics aligned in ``language``, how their lines
    were placed, and whether the words of remote speech-to-text placed them:
    the words of the transcription, else those of the remote answer, give
    the lines their times. Plain lyrics of LRCLIB that the singing does not
    have are replaced by the lyrics of the second lyrics database when these
    fit it clearly better (see ``_lyrics_the_singing_has``)."""
    from modules.Speech_Recognition.reference_lyrics_aligner import create_midi_segments_from_plain_lyrics
    heard_words, remote_words = process_data.transcription_words, False
    if not heard_words and remote_transcription is not None:
        heard_words, remote_words = remote_transcription.words, True
    if heard_words:
        _lyrics_the_singing_has(process_data, heard_words, synced=False)
    segments, placement = create_midi_segments_from_plain_lyrics(
        plain_lyrics=process_data.plain_lyrics,
        audio_path=process_data.process_data_paths.whisper_audio_path,
        language=language,
        pitched_data=process_data.pitched_data,
        device=settings.pytorch_device,
        allowed_notes=allowed_notes,
        melisma_split=settings.pitch_change_split,
        align_model_name=settings.whisper_align_model,
        transcription_words=heard_words,
        words_from="remote transcription" if remote_words else "transcription",
        word_times=not remote_words,
    )
    return segments, placement, remote_words


def _align_remote_text(process_data, language: str, allowed_notes, remote_transcription) -> list:
    """The notes of the text of remote speech-to-text aligned in ``language``:
    each segment it heard is a line, its words give the lines their times; an
    answer without words gets those of the local transcription, when it ran."""
    from modules.Speech_Recognition.reference_lyrics_aligner import create_midi_segments_from_plain_lyrics
    heard_words, words_from = remote_transcription.words, "remote transcription"
    if not heard_words and process_data.transcription_words:
        heard_words, words_from = process_data.transcription_words, "transcription"
    segments, _ = create_midi_segments_from_plain_lyrics(
        plain_lyrics=remote_transcription.lines(),
        audio_path=process_data.process_data_paths.whisper_audio_path,
        language=language,
        pitched_data=process_data.pitched_data,
        device=settings.pytorch_device,
        allowed_notes=allowed_notes,
        melisma_split=settings.pitch_change_split,
        align_model_name=settings.whisper_align_model,
        transcription_words=heard_words,
        words_from=words_from,
        passages_from_words=False,
    )
    return segments


def _transcribed_data_of(midi_segments) -> list:
    """The words of aligned notes, one per note, as the transcription's data."""
    return [
        TranscribedData(
            word=seg.word,
            start=seg.start,
            end=seg.end,
            confidence=1.0,
            is_word_end=not seg.word.strip().startswith("~"),
        )
        for seg in midi_segments
    ]


def _remote_stt_endpoint() -> tuple[str, str]:
    """The API base URL and the model remote speech-to-text asks (those of the
    chosen provider)."""
    if settings.remote_stt_provider == PROVIDER_GEMINI:
        return GEMINI_API_BASE_URL, settings.remote_stt_gemini_model
    return settings.remote_stt_api_base_url, settings.remote_stt_model


def _notes_of_remote_text(process_data, lang_source: str, allowed_notes) -> tuple[list, str, str]:
    """Remote speech-to-text of a provider without word times, asked after the
    local transcription ran: the notes of its text (none when it failed or
    could not be aligned), placed by the transcription's words; whether it
    "answered" or "failed"; and where the song's language came from."""
    remote_transcription, lang_source = _transcribe_remote(process_data, lang_source)
    if remote_transcription is None:
        print(f"{ULTRASINGER_HEAD} Remote STT unavailable — keeping the local transcription")
        return [], "failed", lang_source
    try:
        segments = _align_remote_text(process_data, process_data.media_info.language or "en", allowed_notes,
                                      remote_transcription)
    except Exception as e:
        print(f"{ULTRASINGER_HEAD} Remote STT alignment failed: {e} — keeping the local transcription")
        return [], "answered", lang_source
    if segments:
        print(f"{ULTRASINGER_HEAD} {cyan_highlighted('Remote STT text aligned locally, its lines placed by the words of the local transcription')}")
    else:
        print(f"{ULTRASINGER_HEAD} Remote STT alignment produced no segments — keeping the local transcription")
    return segments, "answered", lang_source


def _transcribe_remote(process_data, lang_source: str) -> tuple["RemoteTranscription | None", str]:
    """The song as remote speech-to-text heard it (None when that failed), and
    where the song's language came from: it is detected first when only the
    video platform metadata, or nothing, set it."""
    try:
        # Each provider has its own key: one is never sent to the other's host
        if settings.remote_stt_provider == PROVIDER_GEMINI:
            remote_api_key = settings.remote_stt_gemini_api_key or os.environ.get(
                "ULTRASINGER_REMOTE_STT_GEMINI_API_KEY", ""
            )
        else:
            remote_api_key = settings.remote_stt_api_key or os.environ.get(
                "ULTRASINGER_REMOTE_STT_API_KEY", ""
            )

        # Local CTC alignment needs a language code; remote STT
        # responses aren't guaranteed to include a reliable one,
        # so fast-detect locally first (mirrors the early-LRCLIB
        # synced-lyrics path; video platform metadata is not
        # trusted for it either)
        if process_data.media_info.language is None or lang_source == "video_platform":
            from modules.Speech_Recognition.Whisper import detect_language_from_audio
            process_data.media_info.language = detect_language_from_audio(
                process_data.process_data_paths.whisper_audio_path,
                device=settings.pytorch_device,
                compute_type=settings.whisper_compute_type,
            )
            lang_source = "whisper_fast"

        from modules.Speech_Recognition.remote_stt import transcribe_remote
        api_base_url, model = _remote_stt_endpoint()
        return transcribe_remote(
            audio_path=process_data.process_data_paths.whisper_audio_path,
            api_base_url=api_base_url,
            api_key=remote_api_key,
            model=model,
            language=process_data.media_info.language,
            timeout=settings.remote_stt_timeout,
            retry_on_rate_limit=settings.remote_stt_retry_on_rate_limit,
            retry_wait=settings.remote_stt_retry_wait,
            retry_max=settings.remote_stt_retry_max,
            provider=settings.remote_stt_provider,
        ), lang_source
    except Exception as e:
        print(f"{ULTRASINGER_HEAD} Remote STT failed: {e}")
        return None, lang_source


def TranscribeAudio(process_data):
    # Use un-muted audio for Whisper — muted audio causes WhisperX's wav2vec2
    # forced alignment to lose sync at zero→audio transitions
    # (the transcription made to check synced lyrics, when there is one: it is not made twice)
    transcription_result = process_data.check_transcription or transcribe_audio(
        process_data.process_data_paths.cache_folder_path, process_data.process_data_paths.whisper_audio_path)

    # The full transcription settles the language (Whisper large-v2's detection,
    # or the language Qwen3-ASR transcribed in): it replaces Whisper tiny
    # fast-detect and video platform metadata unless the user explicitly set
    # --language.
    if transcription_result.detected_language:
        if settings.language is not None:
            # User specified --language: keep it (Whisper warns when its detection disagrees)
            pass
        else:
            process_data.media_info.language = transcription_result.detected_language

    # Words with nothing to sing, like the music note Whisper writes for an
    # instrumental part, are no notes; a transcription that an earlier version
    # cached may still hold them
    process_data.transcribed_data = sung_words(transcription_result.transcribed_data)
    # The words where the transcriber placed them, before the corrections below
    # change transcribed_data (the lyrics correction rewrites its words in
    # place): their times anchor the lines of plain lyrics
    process_data.transcription_words = [(w.word, w.start, w.end) for w in process_data.transcribed_data]

    # Lyrics lookup correction (before LLM — uses verified reference lyrics)
    lyrics_lookup_result = None
    if _lyrics_wanted(process_data):
        try:
            from modules.Speech_Recognition.lyrics_corrector import correct_transcription_from_lyrics
            # (not the found lyrics that the singing did not have: the ones that replaced them).
            # What the lookup before the transcription found is not searched again; when it
            # found nothing (or failed), the lyrics databases are asked once more.
            lyrics_info = (process_data.lyrics_instead or process_data.lyrics_found
                           or _lookup_lyrics(process_data))
            synced_lyrics = lyrics_info.synced_lyrics if lyrics_info is not None else None
            plain_lyrics = lyrics_info.plain_lyrics if lyrics_info is not None else None
            if synced_lyrics or plain_lyrics:
                process_data.lyrics_source = getattr(lyrics_info, "source", "LRCLIB")
            # The language here normally comes from the full transcription (or
            # the user), so lyrics in another language are another version of
            # the song and must not be used for correction or alignment. Without
            # a detected language it may still be the platform metadata, which
            # is not trusted for that. Synced and plain lyrics are checked on
            # their own: one matching field must not let the other one through.
            language_is_confident = (
                settings.language is not None or bool(transcription_result.detected_language)
            )
            for kind, text in (("synced", synced_lyrics), ("plain", plain_lyrics)):
                if not text:
                    continue
                use_lyrics, lyrics_language = _lyrics_language_check(
                    lyrics_info, text, process_data.media_info.language, language_is_confident,
                )
                if not use_lyrics:
                    print(
                        f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the found {kind} lyrics are in "
                        f"{blue_highlighted(lyrics_language)}, not in the sung language "
                        f"({blue_highlighted(process_data.media_info.language)}) — ignoring them"
                    )
                    # Also the ones the early lookup kept for the language it
                    # knew then: a retry must not align them
                    if kind == "synced":
                        synced_lyrics = None
                        process_data.synced_lyrics = None
                        process_data.synced_lyrics_other_language = lyrics_language
                        # nor their text, kept as plain lyrics when they were taken for another recording's
                        if process_data.plain_lyrics_from_synced:
                            process_data.plain_lyrics = None
                            process_data.plain_lyrics_from_synced = False
                    else:
                        plain_lyrics = None
                        process_data.plain_lyrics = None
            # Save synced lyrics for reference-first pipeline (independent of plain
            # lyrics); not the ones found again that were taken for another recording's
            if synced_lyrics and not process_data.synced_lyrics_other_recording:
                process_data.synced_lyrics = synced_lyrics
                process_data.synced_lyrics_length = lyrics_info.duration
            if plain_lyrics:
                process_data.plain_lyrics = plain_lyrics
                process_data.plain_lyrics_from_synced = False
            # Found lyrics that the singing does not have are replaced before they correct the words
            if process_data.transcription_words and (process_data.synced_lyrics or process_data.plain_lyrics):
                _lyrics_the_singing_has(process_data, process_data.transcription_words,
                                        synced=bool(process_data.synced_lyrics))
                if process_data.lyrics_instead is not None:
                    plain_lyrics = process_data.plain_lyrics
            if plain_lyrics:
                process_data.transcribed_data, lyrics_lookup_result = correct_transcription_from_lyrics(
                    process_data.transcribed_data, plain_lyrics
                )
        except Exception as e:
            print(f"{ULTRASINGER_HEAD} Lyrics lookup correction skipped: {e}")

    # LLM lyric correction (optional, before punctuation removal for context)
    llm_result = None
    if settings.llm_correct_lyrics:
        try:
            from modules.Speech_Recognition.llm_corrector import correct_lyrics_with_llm, LLMConfig
            llm_config = LLMConfig(
                api_base_url=settings.llm_api_base_url,
                api_key=settings.llm_api_key or os.environ.get("LLM_API_KEY", ""),
                model=settings.llm_model,
                language=process_data.media_info.language,
                artist=process_data.media_info.artist,
                title=process_data.media_info.title,
                retry_on_rate_limit=settings.llm_retry_on_rate_limit,
                retry_wait=settings.llm_retry_wait,
                retry_max=settings.llm_retry_max,
            )
            process_data.transcribed_data, llm_result = correct_lyrics_with_llm(
                process_data.transcribed_data, llm_config
            )
        except Exception as e:
            print(f"{ULTRASINGER_HEAD} LLM lyric correction skipped: {e}")

    # Hyphen
    # Todo: Is it really unnecessary?
    remove_unecessary_punctuations(process_data.transcribed_data)
    if settings.hyphenation:
        hyphen_words = hyphenate_each_word(process_data.media_info.language, process_data.transcribed_data)

        if hyphen_words is not None:
            process_data.transcribed_data = add_hyphen_to_data(process_data.transcribed_data, hyphen_words)

    # Use un-muted audio for silence detection — running on muted audio
    # detects more silence than actually exists in the original
    process_data.transcribed_data = remove_silence_from_transcription_data(
        process_data.process_data_paths.whisper_audio_path, process_data.transcribed_data
    )

    return lyrics_lookup_result, llm_result


def CreateUltraStarTxt(process_data: ProcessData):
    # Move instrumental and vocals
    if settings.create_karaoke and version.parse(settings.format_version.value) < version.parse(
            FormatVersion.V1_1_0.value):
        karaoke_output_path = os.path.join(settings.output_folder_path, process_data.basename + " [Karaoke]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.instrumental_audio_file_path, karaoke_output_path)

    # The stems exist only when the separation ran: it is skipped with
    # --disable_separation and --disable_karaoke together (the TXT then names none)
    stems_separated = settings.use_separated_vocal or settings.create_karaoke
    if stems_separated and version.parse(settings.format_version.value) >= version.parse(FormatVersion.V1_1_0.value):
        instrumental_output_path = os.path.join(settings.output_folder_path,
                                                process_data.basename + " [Instrumental]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.instrumental_audio_file_path, instrumental_output_path)
        vocals_output_path = os.path.join(settings.output_folder_path, process_data.basename + " [Vocals]." + process_data.media_info.audio_extension)
        convert_audio_format(process_data.process_data_paths.vocals_audio_file_path, vocals_output_path)

    # Write metadata tags to output audio files
    if settings.write_metadata_tags:
        _write_metadata_tags(process_data)

    # Create Ultrastar txt
    if not settings.ignore_audio:
        ultrastar_file_output = create_ultrastar_txt_from_automation(
            process_data.basename,
            settings.output_folder_path,
            process_data.midi_segments,
            process_data.media_info,
            settings.format_version,
            settings.create_karaoke,
            settings.APP_VERSION,
            linebreak_timing=settings.linebreak_timing,
            split_lines=settings.split_lines,
            title_note=settings.title_note,
        )
    else:
        # The cover in the song folder: the original's, or one found online when it was missing
        chart = process_data.parsed_file
        ultrastar_file_output = create_ultrastar_txt_from_midi_segments(
            settings.output_folder_path, settings.input_file_path, process_data.basename,
            process_data.midi_segments,
            cover=chart.cover if chart else None,
            cover_url=chart.coverUrl if chart else None,
            # (the chart's own title, with the title note)
            title=(os_helper.noted_title(chart.title, settings.title_note)
                   if chart and os_helper.clean_title_note(settings.title_note) else None),
        )

    # Calc Points
    # The internal simple/accurate estimator only runs as a fallback when the
    # optional ultrastar-score package (real game/ptAKF scoring, see
    # modules/uscore_report.py) is not installed — otherwise the game-score
    # report computed later in run() is the authoritative result.
    simple_score = None
    accurate_score = None
    if settings.calculate_score and importlib.util.find_spec("ultrastar_score") is None:
        simple_score, accurate_score = calculate_score_points(process_data, ultrastar_file_output)

    # Add calculated score to Ultrastar txt header (fallback only; when
    # ultrastar-score is available, add_game_score_to_ultrastar_txt is used
    # instead, after the game score has been computed in run())
    #Todo: Missing Karaoke
    if simple_score is not None:
        ultrastar_writer.add_score_to_ultrastar_txt(ultrastar_file_output, simple_score)
    return accurate_score, simple_score, ultrastar_file_output


def CreateProcessAudio(process_data) -> tuple[str, str]:
    """Create processed audio files.

    Returns two paths:
    - whisper_audio_path: denoised mono audio (no muting) for Whisper transcription,
      BPM detection, key detection, and silence-based transcription cleanup.
    - pitch_audio_path: muted audio for pitch detection (SwiftF0).

    Muting zeroes silent sections which helps pitch detection focus on singing,
    but destroys onset information that WhisperX's forced alignment needs.
    """
    os.makedirs(process_data.process_data_paths.cache_folder_path, exist_ok=True)

    # Separate vocal from audio
    # Choose model based on backend
    if settings.separator_backend == SeparatorBackend.AUDIO_SEPARATOR:
        sep_model = settings.audio_separator_model
    else:
        sep_model = settings.demucs_model
    audio_separation_folder_path = separate_vocal_from_audio(
        process_data.process_data_paths.cache_folder_path,
        process_data.process_data_paths.audio_output_file_path,
        settings.use_separated_vocal,
        settings.create_karaoke,
        settings.pytorch_device,
        sep_model,
        settings.skip_cache_vocal_separation,
        settings.separator_backend,
        force_cpu=settings.force_cpu,
    )
    process_data.process_data_paths.vocals_audio_file_path = os.path.join(audio_separation_folder_path, "vocals.wav")
    process_data.process_data_paths.instrumental_audio_file_path = os.path.join(audio_separation_folder_path,
                                                                                "no_vocals.wav")

    if settings.use_separated_vocal:
        input_path = process_data.process_data_paths.vocals_audio_file_path
    else:
        input_path = process_data.process_data_paths.audio_output_file_path

    # Denoise vocal audio
    # Include denoise parameters in cache filename so changed settings invalidate the cache
    # ("aligned": files cached before the noise filter's delay was removed are not reused),
    # and the key of the input: the vocals of another separation, or the unseparated audio
    denoise_config = f"nr{float(settings.denoise_noise_reduction):.1f}_nf{float(settings.denoise_noise_floor):.1f}_tn{int(settings.denoise_track_noise)}_aligned"
    denoised_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path,
        process_data.basename + f"_denoised_{denoise_config}_{conversion_cache.content_key(input_path)}.wav"
    )
    denoise_vocal_audio(input_path, denoised_output_path,
                        skip_cache=settings.skip_cache_denoise_vocal_audio,
                        noise_reduction=settings.denoise_noise_reduction,
                        noise_floor=settings.denoise_noise_floor,
                        track_noise=settings.denoise_track_noise)

    # Convert to mono audio — this is the Whisper path (no muting)
    mono_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + "_mono.wav"
    )
    convert_audio_to_mono_wav(denoised_output_path, mono_output_path)
    whisper_audio_path = mono_output_path

    # Mute silence sections — this is the pitch detection path
    mute_output_path = os.path.join(
        process_data.process_data_paths.cache_folder_path, process_data.basename + "_mute.wav"
    )
    mute_no_singing_parts(mono_output_path, mute_output_path)
    pitch_audio_path = mute_output_path

    return whisper_audio_path, pitch_audio_path


def transcribe_audio(cache_folder_path: str, audio_path: str) -> TranscriptionResult:
    """Transcribe audio with AI: Qwen3-ASR or Whisper (see --transcriber)"""
    transcription_result = None
    whisper_align_model_string = None
    if settings.whisper_align_model is not None:
        whisper_align_model_string = settings.whisper_align_model.replace("/", "_")
    whisper_device = "cpu" if settings.force_whisper_cpu else settings.pytorch_device
    # The key of the audio: a transcription of another song, separation or denoising is not reused
    audio_key = conversion_cache.content_key(audio_path)
    if settings.transcriber != "whisper":
        # A cached Qwen3-ASR transcription needs no GPU: reused whatever memory is free now
        # "kn": numbers are written as words unless --keep_numbers, before the result is cached
        # "tl": the language was found from the transcribed words (earlier results took the
        # model's language tags, which can name the wrong language, and are not reused)
        # "rg": sung parts left without words were transcribed once more
        qwen3_path = os.path.join(cache_folder_path, f"qwen3_{QWEN3_SIZE}_{whisper_align_model_string}_"
                                                     f"{settings.language}_p{QWEN3_PIECE_SECONDS}_tl_rg_"
                                                     f"kn{int(settings.keep_numbers)}_aligned_{audio_key}.json")
        if not settings.skip_cache_transcription and check_file_exists(qwen3_path):
            cached = _reusable_transcription(qwen3_path)
            if cached is not None:
                settings.transcriber_used = f"qwen3 ({QWEN3_MODEL})"
                return cached
        if settings.force_whisper_cpu:
            choice = TranscriberChoice("whisper", reason="--force_whisper_cpu keeps the transcription on the CPU")
        else:
            choice = choose_transcriber(settings.transcriber, whisper_device, settings.language)
        failed = False
        if choice.name == "qwen3":
            try:
                transcription_result = transcribe_with_qwen3(
                    audio_path, choice, whisper_device, settings.language, settings.whisper_align_model,
                    settings.keep_numbers,
                )
            except QwenUnavailable as e:
                # Another language, or Qwen3-ASR failed (QwenFailed: out of GPU memory, no download, ...)
                failed = isinstance(e, QwenFailed)
                choice = TranscriberChoice("whisper", reason=str(e))
            if transcription_result is not None:
                settings.transcriber_used = f"qwen3 ({QWEN3_MODEL})"
                _write_transcription(qwen3_path, transcription_result)
                return transcription_result
            # What the attempt left on the GPU; the error, and with it its frames, is gone by now
            release_gpu_memory()
        if settings.transcriber == "qwen3" or failed:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} transcribing with Whisper: {choice.reason}")
        else:
            print(f"{ULTRASINGER_HEAD} Transcribing with Whisper: {choice.reason}")
    settings.transcriber_used = f"whisper ({settings.whisper_model.value})"
    # "aligned": transcriptions of the delayed denoised vocal (before the filter delay was removed) are not reused;
    # "kn" and the key of the audio: as for Qwen3-ASR above; "sung" in place of a given language: the language
    # was found as sung_language finds it (transcriptions in a rare language found in a silent intro are not reused)
    transcription_config = f"whisper_{settings.whisper_model.value}_{whisper_device}_{whisper_align_model_string}_{settings.whisper_batch_size}_{settings.whisper_compute_type}_{settings.language or 'sung'}_vad{settings.vad_onset}_{settings.vad_offset}_nst{settings.no_speech_threshold}_unmuted_kn{int(settings.keep_numbers)}_aligned_{audio_key}"
    transcription_path = os.path.join(cache_folder_path, f"{transcription_config}.json")
    if not settings.skip_cache_transcription and check_file_exists(transcription_path):
        transcription_result = _reusable_transcription(transcription_path)
    if transcription_result is None:
        transcription_result = transcribe_with_whisper(
            audio_path,
            settings.whisper_model,
            whisper_device,
            settings.whisper_align_model,
            settings.whisper_batch_size,
            settings.whisper_compute_type,
            settings.language,
            settings.keep_numbers,
            vad_onset=settings.vad_onset,
            vad_offset=settings.vad_offset,
            no_speech_threshold=settings.no_speech_threshold,
        )
        _write_transcription(transcription_path, transcription_result)
    return transcription_result


def infos_from_audio_video_input_file(
        artist: str | None = None,
        title: str | None = None,
        video_title: str | None = None,
        duration: float | None = None,
        description: str = "",
        thumbnail_url: str | None = None,
        video_id: str = "",
) -> tuple[str, str, str, MediaInfo]:
    """Infos from audio/video input file

    The song is looked up by ``artist`` and ``title`` when a title is given
    (the metadata of the --video_url video, whose raw title is
    ``video_title`` and whose description is ``description``), else by the
    file name. The song folder and its files are named after what the
    lookup finds. The lookup gets the length of the audio: ``duration``,
    the length of the --video_url video, or else the length of the file.
    The cover of a live recording is the video's thumbnail (at
    ``thumbnail_url``, from the video's info), as for a video URL input.
    The lookup is that of ``song_lookup.look_up`` for the --video_url
    video (its key ``video_id``, see ``song_name_memory.video_key``): not
    made again within a day, and a name found for the video before is taken
    when the song database does not answer (which is then waited for a
    minute only).
    """
    basename = os.path.basename(settings.input_file_path)
    basename_without_ext = os.path.splitext(basename)[0]
    # The title in the file name ("Artist - Title.ext")
    file_title = basename_without_ext.split(" - ", 1)[1] if " - " in basename_without_ext else basename_without_ext

    if not title:
        artist, title = None, None
        if " - " in basename_without_ext:
            artist = basename_without_ext.split(" - ", 1)[0]
        title = file_title

    from modules.song_lookup import look_up
    # Not looked up again for the video within a day, nor while another UltraSinger
    # looks it up; a name found for it before stands in when there is no answer
    song_info = look_up(video_id, title, artist or None,
                        duration or get_duration(settings.input_file_path), search=search_musicbrainz)
    # As for a video URL input (-i, see find_song): the song lookup may
    # re-introduce suffixes that the video title (without a video: the file
    # name) does not have; a cover keeps the cover mark of the video title, of
    # the title it was looked up with or of the file name; a live recording is
    # marked as such (by the video, or without one by the file name)
    song_info.title = strip_unmatched_suffixes(song_info.title, video_title or file_title)
    song_info.title = with_cover_mark(song_info.title, video_title, title, file_title)
    song_info.title = with_live_mark(song_info.title, video_title or file_title, description)
    # Metadata titles may contain characters that are invalid in paths (e.g. "?" or "/");
    # the title note only goes into the names (song_info keeps the title for lookups)
    basename_without_ext = os_helper.song_basename(song_info.artist, song_info.title, settings.title_note)

    song_folder_output_path = os.path.join(settings.output_folder_path, basename_without_ext)
    song_folder_output_path = get_unused_song_output_dir(song_folder_output_path)
    os_helper.create_folder(song_folder_output_path)

    extension = os.path.splitext(basename)[1]
    if is_video_file(settings.input_file_path):
        print(f"{ULTRASINGER_HEAD} Video file detected - separating audio and video")

        video_with_audio_basename = f"{basename_without_ext}{extension}"
        video_with_audio_path = os.path.join(song_folder_output_path, video_with_audio_basename)
        os_helper.copy(settings.input_file_path, video_with_audio_path)

        # Separate audio and video
        ultrastar_audio_input_path, final_video_path, audio_ext, video_ext = separate_audio_video(
            video_with_audio_path, basename_without_ext, song_folder_output_path,
            keep_audio_in_video=settings.keep_audio_in_video,
        )
    else:
        # Audio file
        basename_with_ext = f"{basename_without_ext}{extension}"
        audio_ext = extension.lstrip('.')
        video_ext = None
        # Copied under its new name at once: in the song folder, the input file's
        # own name could make the path too long
        ultrastar_audio_input_path = os.path.join(song_folder_output_path, basename_with_ext)
        os_helper.copy(settings.input_file_path, ultrastar_audio_input_path)

        # Convert to UltraStar-compatible format if needed
        ultrastar_audio_input_path, audio_ext = convert_to_ultrastar_format(
            ultrastar_audio_input_path, basename_without_ext, song_folder_output_path, audio_ext
        )

    # Todo: Read ID3 tags
    # As for a video URL input: the cover of a live recording or of a cover
    # is the video's thumbnail, the song database's only when there is no
    # thumbnail (without the video's metadata, the file name tells)
    cover_url, cover_from_video, thumbnail_tried = song_info.cover_url, False, False
    if settings.video_url and is_special_version(video_title or file_title, song_info.title, description):
        from modules.Audio.video_platform import download_thumbnail
        thumbnail_tried = True
        downloaded_url = download_thumbnail(
            settings.video_url, basename_without_ext, song_folder_output_path, settings.cookiefile,
            settings.yt_po_token,
            without="the cover from the song database is taken instead" if song_info.cover_image_data is not None
            else "the song gets no cover",
            thumbnail_url=thumbnail_url,
        )
        if downloaded_url:
            cover_url, cover_from_video = downloaded_url, True
    if song_info.cover_image_data is not None and not cover_from_video:
        save_image(song_info.cover_image_data, basename_without_ext, song_folder_output_path)

    return (
        basename_without_ext,
        song_folder_output_path,
        ultrastar_audio_input_path,
        MediaInfo(
            artist=song_info.artist,
            title=song_info.title,
            year=song_info.year,
            genre=song_info.genres,
            cover_url=cover_url,
            cover_from_video=cover_from_video,
            video_thumbnail_tried=thumbnail_tried,
            video_thumbnail_url=thumbnail_url,
            audio_extension=audio_ext,
            video_extension=video_ext
        ),
    )


def pitch_audio(
        process_data_paths: ProcessDataPaths) -> PitchedData:
    """Pitch audio"""

    # "aligned": pitch of the delayed denoised vocal (before the filter delay was removed) is not reused;
    # the key of the audio: pitch of another song, separation or denoising is not reused
    audio_key = conversion_cache.content_key(process_data_paths.processing_audio_path)
    pitching_config = f"{settings.pitcher}_{settings.ignore_audio}_aligned_{audio_key}"
    pitched_data_path = os.path.join(process_data_paths.cache_folder_path, f"{pitching_config}.json")
    pitched_data = None
    if not settings.skip_cache_pitch_detection and check_file_exists(pitched_data_path):
        pitched_data = conversion_cache.read_result(pitched_data_path, PitchedData)

    if pitched_data is None:
        if settings.pitcher == "fcpe":
            from modules.Pitcher.Pitcher import get_pitch_with_file_fcpe
            pitched_data = get_pitch_with_file_fcpe(
                process_data_paths.processing_audio_path
            )
        else:
            pitched_data = get_pitch_with_file(
                process_data_paths.processing_audio_path
            )

        conversion_cache.write_result(pitched_data_path, pitched_data)
    else:
        print(f"{ULTRASINGER_HEAD} {green_highlighted('cache')} reusing cached pitch data")

    return pitched_data


def main(argv: list[str]) -> None:
    """Main function"""
    # Corporate-proxy friendliness (loopback bypass + OS certificate store).
    # Must run before the first HTTPS connection (MusicBrainz, downloads, ...).
    from modules.proxy_setup import setup_proxy_environment
    setup_proxy_environment()
    print_version(settings.APP_VERSION)
    init_settings(argv)
    if settings.interactive_mode:
        init_settings_interactive(settings)
    # After the interactive mode: its answers (Force CPU, FFmpeg path, batch
    # size) decide what is checked and set up here
    check_requirements()
    run()
    sys.exit()


def check_requirements() -> None:
    if not settings.force_cpu:
        settings.pytorch_device = check_gpu_support()
        if gpu_unusable():
            # A GPU the installed PyTorch build cannot run on: the libraries
            # that look for a GPU themselves would still take it
            settings.force_cpu = True

    # Resolve the automatic Whisper batch size now that the device (and
    # its VRAM) is known. An explicit --whisper_batch_size wins.
    if settings.whisper_batch_size is None:
        whisper_device = (
            "cpu" if settings.force_whisper_cpu else settings.pytorch_device
        )
        settings.whisper_batch_size = auto_whisper_batch_size(whisper_device)
        print(
            f"{ULTRASINGER_HEAD} Whisper batch size: "
            f"{blue_highlighted(str(settings.whisper_batch_size))} "
            f"(auto, scaled to GPU memory)"
        )
    print(f"{ULTRASINGER_HEAD} ----------------------")

    if not is_ffmpeg_available(settings.user_ffmpeg_path):
        print(
            f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {blue_highlighted('FFmpeg')} {red_highlighted('is not available. Provide --ffmpeg ‘path’ or install FFmpeg with PATH')}")
        sys.exit(1)
    else:
        ffmpeg_path, ffprobe_path = get_ffmpeg_and_ffprobe_paths()
        print(f"{ULTRASINGER_HEAD} {blue_highlighted('FFmpeg')} - using {red_highlighted(ffmpeg_path)}")
        print(f"{ULTRASINGER_HEAD} {blue_highlighted('FFprobe')} - using {red_highlighted(ffprobe_path)}")

    print(f"{ULTRASINGER_HEAD} ----------------------")

def remove_cache_folder(cache_folder_path: str) -> None:
    """Remove cache folder"""
    os_helper.remove_folder(cache_folder_path)


def setup_cache_folder() -> str:
    """Cache folder for the intermediate files of this conversion: a new one
    outside the song folder (see modules.conversion_cache), unless a fixed one
    is set with ``cache_override_path``."""
    if settings.cache_override_path is not None:
        return settings.cache_override_path
    song_name = os.path.basename(os.path.normpath(settings.output_folder_path))
    try:
        folder = conversion_cache.create(song_name, settings.cache_folder)
    except OSError as e:
        # Never fail a conversion over the cache: fall back to a new folder in the song folder
        folder = conversion_cache.create_in_song_folder(settings.output_folder_path)
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not make a cache folder ({e!r}) "
              f"- using {blue_highlighted(folder)}")
        return folder
    print(f"{ULTRASINGER_HEAD} Cache folder: {blue_highlighted(folder)}")
    return folder


def finish_cache_folder(cache_folder_path: str) -> None:
    """Delete the cache folder, or with --keep_cache move it into the song folder."""
    if settings.cache_override_path is not None:
        if not settings.keep_cache:
            remove_cache_folder(cache_folder_path)
        return
    kept = conversion_cache.finish(cache_folder_path, settings.output_folder_path, settings.keep_cache)
    if kept:
        print(f"{ULTRASINGER_HEAD} Kept the cache folder: {blue_highlighted(kept)}")


# Options of the earlier freestyle detection, which had thresholds to set. They
# are still accepted, so a saved command line keeps working, and do nothing.
RETIRED_FREESTYLE_FLAGS = ("--no_freestyle_spectral",)
RETIRED_FREESTYLE_OPTIONS = (
    "--freestyle_harmonicity", "--freestyle_energy", "--freestyle_confidence",
    "--freestyle_pitch_stdev", "--freestyle_spectral_flatness", *RETIRED_FREESTYLE_FLAGS,
)


def _option_number(opt: str, arg: str, kind: type = float):
    """The number given to an option; a clear error and exit when it is none
    (also for "inf" and "nan")."""
    try:
        value = kind(arg)
        # (an int is finite; a very long one would not even fit a float)
        if kind is int or math.isfinite(value):
            return value
    except ValueError:
        pass
    what = "a whole number" if kind is int else "a number"
    print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {opt} needs {what}, got {blue_highlighted(arg)}")
    sys.exit(1)


def _option_limit(opt: str, arg: str) -> int:
    """The limit given to an option, a whole number with 0 for no limit; a
    clear error and exit for a negative one."""
    value = _option_number(opt, arg, int)
    if value < 0:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {opt} needs 0 (no limit) or more, "
              f"got {blue_highlighted(arg)}")
        sys.exit(1)
    return value


def _manage_note_model(opts: list[tuple[str, str]]) -> None:
    """Download or delete the note model where the options ask for it, and exit then.

    The licence is only agreed to by naming it: ``--accept_note_model_license``
    without the exact name, or a download without the option (and without an
    earlier consent), shows what there is to agree to and downloads nothing.
    """
    asked = dict(opts)
    if "--remove_note_model" not in asked and "--download_note_model" not in asked:
        if "--accept_note_model_license" in asked:
            print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} --accept_note_model_license only goes with "
                  f"--download_note_model")
            sys.exit(1)
        return
    try:
        if "--remove_note_model" in asked:
            note_model_store.remove()
            print(f"{ULTRASINGER_HEAD} {note_model_entry.TITLE} is deleted")
            sys.exit()
        if asked.get("--accept_note_model_license") == note_model_entry.LICENCE:
            note_model_store.give_consent()
        elif not note_model_store.has_consent():
            print(f"{ULTRASINGER_HEAD} {note_model_entry.TITLE} consists of two works "
                  f"({note_model_entry.size_text(note_model_entry.TOTAL_BYTES)}):")
            for line in note_model_entry.credit_lines():
                print(f"  {line}")
            print(f"{note_model_entry.CONDITIONS}\nBy accepting the licence you declare: {note_model_entry.CONSENT}\n"
                  f"To accept and download: --download_note_model --accept_note_model_license "
                  f"\"{note_model_entry.LICENCE}\"")
            sys.exit(1)
        print(f"{ULTRASINGER_HEAD} Downloading {note_model_entry.TITLE} "
              f"({note_model_entry.size_text(note_model_entry.TOTAL_BYTES)}) to {note_model_store.model_dir()}")
        told = -1

        def progress(done: int) -> None:
            nonlocal told
            percent = done * 100 // note_model_entry.TOTAL_BYTES
            if percent > told:
                told = percent
                print(f"\r{percent} %", end="", flush=True)

        note_model_store.download(progress)
        print(f"\n{ULTRASINGER_HEAD} {note_model_entry.TITLE} is ready")
    except note_model_store.StoreError as e:
        print(f"\n{ULTRASINGER_HEAD} {red_highlighted('Error:')} {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print(f"\n{ULTRASINGER_HEAD} Stopped; the next --download_note_model goes on from here")
        sys.exit(1)
    sys.exit()


def init_settings(argv: list[str]) -> Settings:
    """Init settings"""
    # settings is a reused module singleton: every run starts from the class
    # defaults, so no option of an earlier run in this process carries over
    vars(settings).clear()
    transcriber_option = None
    long, short = arg_options()
    try:
        opts, args = getopt.getopt(argv, short, long)
    except getopt.GetoptError as e:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {e} (see -h for the options)")
        sys.exit(1)
    if len(opts) == 0:
        print_help()
        sys.exit()
    _manage_note_model(opts)
    for opt, arg in opts:
        if opt == "-h":
            print_help()
            sys.exit()
        elif opt in ("-i", "--ifile"):
            settings.input_file_path = arg
        elif opt in ("-o", "--ofile"):
            settings.output_folder_path = arg
        elif opt == "--bpm":
            try:
                val = float(arg)
            except ValueError:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} --bpm must be a positive number, got {arg}")
                sys.exit(1)
            if not math.isfinite(val) or val <= 0:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} --bpm must be a positive number, got {val}")
                sys.exit(1)
            settings.bpm_override = val
        elif opt == "--octave":
            try:
                val = int(arg)
            except ValueError:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} --octave must be an integer, got {arg}")
                sys.exit(1)
            settings.octave_shift = val
        elif opt == "--transcriber":
            if arg not in TRANSCRIBERS:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Transcriber')} {blue_highlighted(arg)} "
                    f"{red_highlighted('is not supported, use one of: ' + ', '.join(TRANSCRIBERS))}"
                )
                sys.exit(1)
            transcriber_option = arg
        elif opt in ("--whisper"):
            # Choosing a Whisper model chooses Whisper, unless --transcriber says otherwise
            settings.transcriber = "whisper"

            #Addition of whisper model choice. Added error handling for unknown models.
            try:
                settings.whisper_model = WhisperModel(arg)
            except ValueError as ve:
                print(f"{ULTRASINGER_HEAD} The model {arg} is not a valid whisper model selection. Please use one of the following models: {blue_highlighted(', '.join([m.value for m in WhisperModel]))}")
                sys.exit(1)
        elif opt in ("--whisper_align_model"):
            settings.whisper_align_model = arg
        elif opt == "--disable_singing_aligner":
            settings.singing_aligner = False
        elif opt == "--singing_aligner_model":
            # A missing path is not fatal: the words are aligned with the default model
            # and a warning tells (e.g. a stale path in a saved GUI config).
            settings.singing_aligner_model = arg or None
        elif opt in ("--whisper_batch_size"):
            if arg.strip().lower() == "auto":
                settings.whisper_batch_size = None
            else:
                val = _option_number(opt, arg, int)
                if val < 1:
                    print(
                        f"{ULTRASINGER_HEAD} Error: --whisper_batch_size must "
                        f"be a positive integer or 'auto', got {val}")
                    sys.exit(1)
                settings.whisper_batch_size = val
        elif opt in ("--whisper_compute_type"):
            settings.whisper_compute_type = arg
        elif opt in ("--keep_numbers"):
            settings.keep_numbers = True
        elif opt in ("--vad_onset"):
            val = _option_number(opt, arg)
            if not 0.0 <= val <= 1.0:
                print(f"{ULTRASINGER_HEAD} Error: --vad_onset must be between 0.0 and 1.0, got {val}")
                sys.exit(1)
            settings.vad_onset = val
        elif opt in ("--vad_offset"):
            val = _option_number(opt, arg)
            if not 0.0 <= val <= 1.0:
                print(f"{ULTRASINGER_HEAD} Error: --vad_offset must be between 0.0 and 1.0, got {val}")
                sys.exit(1)
            settings.vad_offset = val
        elif opt in ("--no_speech_threshold"):
            val = _option_number(opt, arg)
            if not 0.0 <= val <= 1.0:
                print(f"{ULTRASINGER_HEAD} Error: --no_speech_threshold must be between 0.0 and 1.0, got {val}")
                sys.exit(1)
            settings.no_speech_threshold = val
        elif opt in ("--language"):
            settings.language = arg
        elif opt in ("--plot"):
            settings.create_plot = True
        elif opt in ("--midi"):
            settings.create_midi = True
        elif opt in ("--disable_midi"):
            settings.create_midi = False
        elif opt in ("--disable_hyphenation"):
            settings.hyphenation = False
        elif opt in ("--disable_separation"):
            settings.use_separated_vocal = False
        elif opt in ("--disable_karaoke"):
            settings.create_karaoke = False
        elif opt in ("--create_audio_chunks"):
            settings.create_audio_chunks = True
        elif opt in ("--ignore_audio"):
            settings.ignore_audio = True
        elif opt in ("--force_cpu"):
            settings.force_cpu = True
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            os.environ["HIP_VISIBLE_DEVICES"] = "-1"  # the ROCm build
        elif opt in ("--force_whisper_cpu"):
            settings.force_whisper_cpu = True
        elif opt == "--linebreak_timing":
            if arg not in ultrastar_writer.LINEBREAK_TIMINGS:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Line break timing')} {blue_highlighted(arg)} "
                    f"{red_highlighted('is not supported, use one of: ' + ', '.join(ultrastar_writer.LINEBREAK_TIMINGS))}"
                )
                sys.exit(1)
            settings.linebreak_timing = arg
        elif opt == "--disable_line_splitting":
            settings.split_lines = False
        elif opt == "--disable_notes_without_lyrics":
            settings.notes_without_lyrics = False
        elif opt == "--disable_held_note_joining":
            settings.join_held_repeats = False
        elif opt in ("--format_version"):
            if arg == FormatVersion.V0_3_0.value:
                settings.format_version = FormatVersion.V0_3_0
            elif arg == FormatVersion.V1_0_0.value:
                settings.format_version = FormatVersion.V1_0_0
            elif arg == FormatVersion.V1_1_0.value:
                settings.format_version = FormatVersion.V1_1_0
            elif arg == FormatVersion.V1_2_0.value:
                settings.format_version = FormatVersion.V1_2_0
            else:
                print(
                    f"{ULTRASINGER_HEAD} {red_highlighted('Error: Format version')} {blue_highlighted(arg)} {red_highlighted('is not supported.')}"
                )
                sys.exit(1)
        elif opt in ("--keep_cache"):
            settings.keep_cache = True
        elif opt == "--cache_folder":
            settings.cache_folder = arg or None
        elif opt in ("--musescore_path"):
            settings.musescore_path = arg
        elif opt in ("--separator"):
            try:
                settings.separator_backend = SeparatorBackend(arg)
            except ValueError:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown separator backend '{arg}'. Use: {blue_highlighted(', '.join([b.value for b in SeparatorBackend]))}")
                sys.exit(1)
        elif opt in ("--audio_separator_model"):
            try:
                settings.audio_separator_model = AudioSeparatorModel(arg)
            except ValueError:
                # Allow raw model filename for custom models
                settings.audio_separator_model = arg
        #Addition of demucs model choice. Work seems to be needed to make sure syntax is same for models. Added error handling for unknown models
        elif opt in ("--demucs"):
            try:
                settings.demucs_model = DemucsModel(arg)
            except ValueError:
                print(f"{ULTRASINGER_HEAD} The model {arg} is not a valid demucs model selection. Please use one of the following models: {blue_highlighted(', '.join([m.value for m in DemucsModel]))}")
                sys.exit(1)
        elif opt in ("--cookiefile"):
            settings.cookiefile = arg
        elif opt == "--download_rate_limit":
            settings.download_rate_limit = _option_limit(opt, arg)
        elif opt == "--max_video_resolution":
            settings.max_video_resolution = _option_limit(opt, arg)
        elif opt == "--max_video_fps":
            settings.max_video_fps = _option_limit(opt, arg)
        elif opt in ("--interactive"):
            settings.interactive_mode = True
        elif opt in ("--disable_quantization"):
            settings.quantize_to_key = False
        elif opt in ("--disable_vocal_center"):
            settings.vocal_center_correction = False
        elif opt in ("--octave_snap"):
            settings.octave_snap = True
        elif opt in ("--octave_consistency"):
            settings.octave_consistency = True
        elif opt in ("--disable_octave_consistency"):
            settings.octave_consistency = False
        elif opt in ("--disable_onset_correction"):
            settings.onset_correction = False
        elif opt in ("--disable_phoneme_word_starts"):
            settings.phoneme_word_starts = False
        elif opt in ("--disable_heard_word_starts"):
            settings.heard_word_starts = False
        elif opt in ("--disable_synced_lyrics_check"):
            settings.check_synced_lyrics = False
        elif opt in ("--syllable_split"):
            settings.syllable_split = True
        elif opt in ("--vocal_gap_fill"):
            settings.vocal_gap_fill = True
        elif opt in ("--pitch_change_split"):
            settings.pitch_change_split = True
        elif opt in ("--no_pitch_change_split"):
            settings.pitch_change_split = False
        elif opt in ("--pitcher"):
            valid_pitchers = ("swiftf0", "fcpe")
            if arg.lower() not in valid_pitchers:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown pitcher '{arg}'. Use: {blue_highlighted(', '.join(valid_pitchers))}")
                sys.exit(1)
            settings.pitcher = arg.lower()
        elif opt in ("--pitch_notes"):
            settings.pitch_notes = True
        elif opt == "--disable_lead_vocal_pitch":
            settings.lead_vocal_pitch = False
        elif opt == "--segmentation_model":
            # A missing file is not fatal: the segmentation step warns and keeps
            # the word-based notes (e.g. a stale path in a saved GUI config).
            settings.segmentation_model = arg
        elif opt == "--segmentation_model_repo":
            settings.segmentation_model_repo = arg or None
        elif opt == "--note_model":
            if arg.strip().lower() not in note_model_choice.NOTE_MODEL_CHOICES:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown note model '{arg}'. "
                      f"Use: {blue_highlighted(', '.join(note_model_choice.NOTE_MODEL_CHOICES))}")
                sys.exit(1)
            settings.note_model = arg.strip().lower()
        elif opt == "--disable_second_pitch":
            settings.second_pitch = False
        elif opt == "--segmentation_model_token":
            settings.segmentation_model_token = arg or None
        elif opt == "--repository_plugins":
            settings.repository_plugins = True
        elif opt == "--pitch_context":
            if arg.strip().lower() not in PITCH_CONTEXT_STRENGTHS:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown pitch context strength '{arg}'. "
                      f"Use: {blue_highlighted(', '.join(PITCH_CONTEXT_STRENGTHS))}")
                sys.exit(1)
            settings.pitch_context = arg.strip().lower()
            settings.pitch_context_asked = True
        elif opt == "--pitch_context_model":
            # A missing file is not fatal: the step warns and leaves the note pitches
            # as they are (e.g. a stale path in a saved GUI config).
            settings.pitch_context_model = arg or None
        elif opt == "--pitch_context_model_repo":
            settings.pitch_context_model_repo = arg or None
        elif opt == "--disable_chart_confidence":
            settings.chart_confidence = False
        elif opt == "--chart_confidence_model":
            # A missing file is not fatal: the step says so and the chart is not rated
            # (e.g. a stale path in a saved GUI config).
            settings.chart_confidence_model = arg or None
        elif opt in ("--disable_lyrics_lookup"):
            settings.lyrics_lookup = False
        elif opt == "--lyrics_file":
            settings.lyrics_file = arg or None
        elif opt == "--title_note":
            settings.title_note = os_helper.clean_title_note(arg) or None
        elif opt == "--lyrics_sources_dir":
            settings.lyrics_sources_dir = arg or None
        elif opt in ("--disable_reference_lyrics"):
            settings.disable_reference_lyrics = True
        elif opt in ("--no_metadata_tags"):
            settings.write_metadata_tags = False
        elif opt == "--disable_freestyle_detection":
            settings.freestyle_detection = False
        elif opt == "--detect_freestyle":
            # Enabled by default now; the option of when it was not stays accepted
            settings.freestyle_detection = True
        elif opt == "--unpitched_as_rap":
            settings.unpitched_as_rap = True
        elif opt in RETIRED_FREESTYLE_OPTIONS:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {opt} is no longer used: the freestyle "
                  "detection needs no thresholds")
        elif opt in ("--ffmpeg"):
            settings.user_ffmpeg_path = arg
        elif opt in ("--denoise_nr"):
            val = _option_number(opt, arg)
            if not (0.01 <= val <= 97):
                print(f"Error: --denoise_nr must be between 0.01 and 97, got {val}")
                sys.exit(1)
            settings.denoise_noise_reduction = val
        elif opt in ("--denoise_nf"):
            val = _option_number(opt, arg)
            if not (-80 <= val <= -20):
                print(f"Error: --denoise_nf must be between -80 and -20, got {val}")
                sys.exit(1)
            settings.denoise_noise_floor = val
        elif opt in ("--disable_denoise_track_noise"):
            settings.denoise_track_noise = False
        elif opt in ("--keep_audio_in_video"):
            settings.keep_audio_in_video = True
        elif opt in ("--write_settings_info"):
            settings.write_settings_info = True
        elif opt in ("--llm_correct"):
            settings.llm_correct_lyrics = True
        elif opt in ("--llm_api_base_url"):
            settings.llm_api_base_url = arg
        elif opt in ("--llm_api_key"):
            settings.llm_api_key = arg
        elif opt in ("--llm_model"):
            settings.llm_model = arg
        elif opt in ("--llm_no_retry"):
            settings.llm_retry_on_rate_limit = False
        elif opt in ("--llm_retry_wait"):
            settings.llm_retry_wait = _option_number(opt, arg, int)
        elif opt in ("--llm_retry_max"):
            settings.llm_retry_max = _option_number(opt, arg, int)
        elif opt in ("--remote_stt"):
            settings.remote_stt = True
        elif opt == "--remote_stt_provider":
            if arg.strip().lower() not in REMOTE_STT_PROVIDERS:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} Unknown remote STT provider '{arg}'. "
                      f"Use: {blue_highlighted(', '.join(REMOTE_STT_PROVIDERS))}")
                sys.exit(1)
            settings.remote_stt_provider = arg.strip().lower()
            settings.remote_stt_provider_given = True
        elif opt == "--remote_stt_gemini_model":
            model_id = gemini_model_id(arg)
            if model_id is None:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} '{arg}' is no model id for "
                      f"--remote_stt_gemini_model (letters, digits, '.', '_' and '-', e.g. "
                      f"{blue_highlighted('gemini-flash-latest')})")
                sys.exit(1)
            settings.remote_stt_gemini_model = model_id
        elif opt == "--remote_stt_gemini_api_key":
            settings.remote_stt_gemini_api_key = arg
        elif opt in ("--remote_stt_api_base_url"):
            settings.remote_stt_api_base_url = arg
        elif opt in ("--remote_stt_api_key"):
            settings.remote_stt_api_key = arg
        elif opt in ("--remote_stt_model"):
            settings.remote_stt_model = arg
        elif opt in ("--remote_stt_timeout"):
            settings.remote_stt_timeout = int(_option_number(opt, arg))
        elif opt in ("--remote_stt_no_retry"):
            settings.remote_stt_retry_on_rate_limit = False
        elif opt in ("--remote_stt_retry_wait"):
            settings.remote_stt_retry_wait = _option_number(opt, arg, int)
        elif opt in ("--remote_stt_retry_max"):
            settings.remote_stt_retry_max = _option_number(opt, arg, int)
        elif opt in ("--video_url"):
            settings.video_url = arg
        elif opt in ("--youtube_url"):
            # Deprecated alias, kept for backward compatibility.
            print(
                f"{ULTRASINGER_HEAD} {red_highlighted('Warning:')} "
                "--youtube_url is deprecated, use --video_url instead"
            )
            settings.video_url = arg
        elif opt in ("--yt_po_token"):
            settings.yt_po_token = arg
        elif opt in ("--refine_from_vocal"):
            settings.refine_from_vocal = True
        elif opt in ("--disable_refine"):
            settings.refine_from_vocal = False
        elif opt in ("--disable_refine_pitch"):
            settings.refine_pitch = False
        elif opt in ("--disable_refine_timing"):
            settings.refine_timing = False
        elif opt == "--disable_refine_gap":
            settings.refine_gap = False
        elif opt in ("--refine_hit_ratio"):
            settings.refine_hit_ratio = _option_number(opt, arg)
        elif opt in ("--refine_timing_threshold"):
            settings.refine_timing_threshold = _option_number(opt, arg)
        elif opt in ("--chart_style"):
            settings.chart_style = arg.strip().lower()
        elif opt in ("--ptakf_refit"):
            settings.ptakf_refit = True
            settings.ptakf_refit_explicit = True
        elif opt in ("--ptakf_refit_min_note_ms"):
            settings.ptakf_refit_min_note_ms = _option_number(opt, arg)
        elif opt in ("--ptakf_refit_fill"):
            settings.ptakf_refit_fill = True
        elif opt in ("--ptakf_refit_fill_min_ms"):
            settings.ptakf_refit_fill_min_ms = _option_number(opt, arg)
        elif opt in ("--disable_ptakf_refit"):
            settings.ptakf_refit = False
            settings.ptakf_refit_explicit = True
        elif opt in ("--disable_ptakf_refit_fill"):
            settings.ptakf_refit_fill = False
        elif opt in ("--golden_notes"):
            settings.golden_notes = True
        elif opt in ("--vocal_runs_as_notes"):
            settings.vocal_runs_as_notes = True
        elif opt in ("--vocal_runs_threshold"):
            settings.vocal_runs_threshold = _option_number(opt, arg)
            if not 0.3 <= settings.vocal_runs_threshold <= 4.0:
                print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} {opt} needs 0.3 to 4.0 semitones, "
                      f"got {blue_highlighted(arg)}")
                sys.exit(1)
        elif opt in ("--disable_score"):
            settings.calculate_score = False
    if not any(opt == "--yt_po_token" for opt, _ in opts):
        # Also taken from the environment, which keeps it out of the process list
        settings.yt_po_token = os.environ.get("ULTRASINGER_YT_PO_TOKEN") or None
    if transcriber_option is not None:
        settings.transcriber = transcriber_option
    if settings.unpitched_as_rap and not settings.freestyle_detection:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} --unpitched_as_rap has no effect with "
              "--disable_freestyle_detection: no notes are found to be without a pitch")
    # Resolve the chart style into the ptAKF refit switch. An explicit
    # --ptakf_refit/--disable_ptakf_refit always wins (advanced override).
    if settings.chart_style not in ("singable", "score"):
        print(
            f"{ULTRASINGER_HEAD} Unknown --chart_style "
            f"'{settings.chart_style}', using 'singable'."
        )
        settings.chart_style = "singable"
    if not settings.ptakf_refit_explicit:
        settings.ptakf_refit = settings.chart_style == "score"
    _keep_the_endpoint_of_its_key()

    # The interactive mode asks for the input itself
    if not settings.input_file_path and not settings.interactive_mode:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Error:')} no input given: use -i with an audio or "
              f"video file, an UltraStar .txt or a video link (see -h for the options)")
        sys.exit(1)

    if settings.output_folder_path == "":
        if is_url(settings.input_file_path):
            dirname = os.getcwd()
        else:
            dirname = os.path.dirname(settings.input_file_path)
        settings.output_folder_path = os.path.join(dirname, "output")

    return settings


def _print_remote_stt_option() -> None:
    """The option line of remote speech-to-text, with a note when it kept the
    OpenAI-compatible endpoint for its key (see ``_keep_the_endpoint_of_its_key``)."""
    remote_url, remote_model = _remote_stt_endpoint()
    print(f"{ULTRASINGER_HEAD} {bright_green_highlighted('Option:')} {cyan_highlighted(f'Remote speech-to-text enabled ({settings.remote_stt_provider}, model: {remote_model}) — audio will be sent to {remote_url}')}")
    if settings.remote_stt_provider_kept_for_key:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} no --remote_stt_provider is given and only a "
              f"key of the OpenAI-compatible endpoint is set, so that endpoint is used (the default "
              f"provider is the hosted multimodal model, gemini, with its own key). Choose explicitly with "
              f"{blue_highlighted('--remote_stt_provider openai-compatible')} or "
              f"{blue_highlighted('--remote_stt_provider gemini')} (key: --remote_stt_gemini_api_key)")


def _keep_the_endpoint_of_its_key() -> None:
    """Remote STT without --remote_stt_provider, without a key of the hosted model
    (the default provider) but with one of the OpenAI-compatible endpoint (the default
    before): keep that endpoint, so such a command line goes on as it did (the
    option line at the start says so)."""
    settings.remote_stt_provider_kept_for_key = False
    if not settings.remote_stt or settings.remote_stt_provider_given:
        return
    if settings.remote_stt_provider != PROVIDER_GEMINI:
        return
    gemini_key = settings.remote_stt_gemini_api_key or os.environ.get("ULTRASINGER_REMOTE_STT_GEMINI_API_KEY")
    endpoint_key = settings.remote_stt_api_key or os.environ.get("ULTRASINGER_REMOTE_STT_API_KEY")
    if not gemini_key and endpoint_key:
        settings.remote_stt_provider = PROVIDER_OPENAI_COMPATIBLE
        settings.remote_stt_provider_kept_for_key = True


#For convenience, made True/False options into noargs
def arg_options():
    short = "hi:o:amv:"
    long = [
        "ifile=",
        "ofile=",
        "bpm=",
        "octave=",
        "separator=",
        "audio_separator_model=",
        "demucs=",
        "whisper=",
        "transcriber=",
        "whisper_align_model=",
        "disable_singing_aligner",
        "singing_aligner_model=",
        "whisper_batch_size=",
        "whisper_compute_type=",
        "vad_onset=",
        "vad_offset=",
        "no_speech_threshold=",
        "language=",
        "plot",
        "midi",
        "disable_hyphenation",
        "disable_separation",
        "disable_karaoke",
        "disable_midi",
        "create_audio_chunks",
        "ignore_audio",
        "force_cpu",
        "force_whisper_cpu",
        "format_version=",
        "linebreak_timing=",
        "disable_line_splitting",
        "disable_notes_without_lyrics",
        "disable_held_note_joining",
        "keep_cache",
        "cache_folder=",
        "musescore_path=",
        "keep_numbers",
        "disable_quantization",
        "disable_vocal_center",
        "octave_snap",
        "octave_consistency",
        "disable_octave_consistency",
        "disable_onset_correction",
        "disable_phoneme_word_starts",
        "disable_heard_word_starts",
        "disable_synced_lyrics_check",
        "syllable_split",
        "vocal_gap_fill",
        "pitch_change_split",
        "no_pitch_change_split",
        "pitcher=",
        "pitch_notes",
        "segmentation_model=",
        "segmentation_model_repo=",
        "segmentation_model_token=",
        "note_model=",
        "disable_second_pitch",
        "download_note_model",
        "accept_note_model_license=",
        "remove_note_model",
        "repository_plugins",
        "disable_lead_vocal_pitch",
        "pitch_context=",
        "pitch_context_model=",
        "pitch_context_model_repo=",
        "disable_chart_confidence",
        "chart_confidence_model=",
        "disable_lyrics_lookup",
        "lyrics_file=",
        "title_note=",
        "lyrics_sources_dir=",
        "disable_reference_lyrics",
        "no_metadata_tags",
        "disable_freestyle_detection",
        "detect_freestyle",
        "unpitched_as_rap",
        *(option[2:] + ("" if option in RETIRED_FREESTYLE_FLAGS else "=") for option in RETIRED_FREESTYLE_OPTIONS),
        "interactive",
        "cookiefile=",
        "download_rate_limit=",
        "max_video_resolution=",
        "max_video_fps=",
        "ffmpeg=",
        "denoise_nr=",
        "denoise_nf=",
        "disable_denoise_track_noise",
        "keep_audio_in_video",
        "write_settings_info",
        "llm_correct",
        "llm_api_base_url=",
        "llm_api_key=",
        "llm_model=",
        "llm_no_retry",
        "llm_retry_wait=",
        "llm_retry_max=",
        "remote_stt",
        "remote_stt_provider=",
        "remote_stt_gemini_model=",
        "remote_stt_gemini_api_key=",
        "remote_stt_api_base_url=",
        "remote_stt_api_key=",
        "remote_stt_model=",
        "remote_stt_timeout=",
        "remote_stt_no_retry",
        "remote_stt_retry_wait=",
        "remote_stt_retry_max=",
        "video_url=",
        "youtube_url=",  # deprecated alias for --video_url, kept for backward compatibility
        "yt_po_token=",
        "refine_from_vocal",
        "disable_refine",
        "disable_refine_pitch",
        "disable_refine_timing",
        "disable_refine_gap",
        "refine_hit_ratio=",
        "refine_timing_threshold=",
        "chart_style=",
        "ptakf_refit",
        "ptakf_refit_min_note_ms=",
        "ptakf_refit_fill",
        "ptakf_refit_fill_min_ms=",
        "disable_ptakf_refit",
        "disable_ptakf_refit_fill",
        "golden_notes",
        "vocal_runs_as_notes",
        "vocal_runs_threshold=",
        "disable_score",
    ]
    return long, short


def mark_log_levels() -> None:
    """Print what UltraSinger's modules log with its level ("WARNING: ...").

    Without a handler, Python prints only the message of a warning or an
    error; the console of the GUI finds them by such a marker.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    modules_logger = logging.getLogger("modules")
    modules_logger.addHandler(handler)
    # Printed once, also when a library gives the root logger a handler
    modules_logger.propagate = False


if __name__ == "__main__":
    mark_log_levels()
    main(sys.argv[1:])
