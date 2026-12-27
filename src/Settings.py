from dataclasses import dataclass

from dataclasses_json import dataclass_json

from modules.Audio.separation import (
    AudioSeparatorModel,
    DemucsModel,
    SeparatorBackend,
)
from modules.Speech_Recognition.Whisper import WhisperModel
from modules.Ultrastar.ultrastar_txt import FormatVersion


@dataclass_json
@dataclass
class Settings:
    # Every setting needs a plain class-level default (no default_factory, nothing
    # set only in __post_init__): init_settings() starts each run by clearing the
    # instance values (vars(settings).clear()), so the class defaults show again.

    APP_VERSION = "0.1.0.dev1"
    CONFIDENCE_THRESHOLD = 0.6
    CONFIDENCE_PROMPT_TIMEOUT = 4

    create_midi = True
    create_plot = False
    create_audio_chunks = False
    hyphenation = True
    use_separated_vocal = True
    create_karaoke = True
    ignore_audio = False
    input_file_is_ultrastar_txt = False # todo: to process_data
    keep_cache = False  # Move the cache folder into the song folder at the end instead of deleting it
    cache_folder = None  # Folder for the cache folders of the conversions; None = the user's local cache folder
    interactive_mode = False
    user_ffmpeg_path = ""
    quantize_to_key = True  # Quantize notes to the detected key of the song
    bpm_override = None  # Manual BPM override (float), skips auto-detection when set
    octave_shift = None  # Manual octave shift (int), shifts all notes by N octaves after detection
    vocal_center_correction = True  # Safety-net octave correction for consistently wrong-octave detection
    octave_snap = False  # Fold isolated single-note octave spikes back onto the melody (display polish; off by default)
    octave_consistency = None  # Viterbi octave assignment per note: removes scattered wrong-octave notes/short runs, keeps genuine octave passages (None: segmentation-model notes only, True: all notes, False: none)
    onset_correction = True  # Snap note start times to detected audio onsets
    check_synced_lyrics = True  # Check the times of synced lyrics by the words of a transcription (runs one)
    phoneme_word_starts = True  # Start a word sung on the held vowel of the word before where its sounds begin (phoneme recognizer)
    heard_word_starts = True  # Start a word where the transcription heard it, when a note of the segmentation model begins there and none where the alignment put the word
    syllable_split = False  # Preserve syllable-level note splits at pitch changes
    vocal_gap_fill = False  # Fill un-transcribed vocal gaps with placeholder notes
    pitch_change_split = True  # Split notes at pitch change boundaries (melismas, runs)
    pitcher = "swiftf0"  # Pitch detection backend: swiftf0|fcpe (swiftf0 default: ONNX, CPU-only)
    pitch_notes = False  # Generate notes from pitch contour instead of word timing
    segmentation_model = None  # Path to a trained note segmentation model (.pt, see tools/train_segmentation.py); None = word-based notes
    segmentation_model_repo = None  # GitHub repository "owner/repo[/path]" to download the model from (cached locally); used when segmentation_model is not set. Its repository is also the one of the pitch context model and of the plugins
    note_model = "auto"  # auto|own|repository|sheetsage2|none: where the notes come from; auto = segmentation_model, else segmentation_model_repo, else the downloaded SheetSage2 (see modules.note_models), else the word timing
    second_pitch = True  # With a segmentation model and SheetSage2 downloaded: give its notes the pitch SheetSage2 hears (nothing happens without the download)
    segmentation_model_token = None  # Access token for a private model repository, or set ULTRASINGER_MODEL_TOKEN env var
    repository_plugins = False  # Download the plugins folder of the model repository and load its plugins (code that runs on this computer; only for a repository the user controls)
    notes_without_lyrics = True  # With a segmentation model: notes in a gap of the lyrics may stay without lyrics (freestyle "~" notes in lines of their own) instead of pulling the next word onto them
    join_held_repeats = True  # Join a "~" note to the note before it when it repeats its pitch without a rest
    lead_vocal_pitch = True  # With a segmentation model: note pitches from a lead-vocal stem (karaoke separation) when it kept most of the singing
    pitch_context = "balanced"  # off|balanced|strong: move segmentation-model notes by up to 2 semitones to the pitch their musical context suggests (needs pitch_context_model)
    pitch_context_asked = False  # --pitch_context was given: say so when the step cannot run (the default cannot for everyone without a model, which is no message)
    pitch_context_model = None  # Path to a trained pitch context model (.npz, see tools/train_pitch_context.py); None = pitch_context.npz of the model repository, if one is set
    pitch_context_model_repo = None  # Repository "owner/repo[/path]" of the pitch context model, when it is not pitch_context.npz in the repository of segmentation_model_repo
    chart_confidence = True  # With a segmentation model and a chart confidence model: rate the finished chart (expected agreement with a hand-made chart, doubtful lines); the chart itself is never changed
    chart_confidence_model = None  # Path to a trained chart confidence model (.npz, see tools/train_chart_confidence.py); None = chart_confidence.npz of the model repository, if one is set
    lyrics_lookup = True  # Look up reference lyrics from LRCLIB and correct Whisper transcription
    lyrics_file = None  # Text file with the lyrics of the song (plain lines or LRC), used instead of a lookup; None = the file next to the input file under its name (.lrc, .txt), if there is one
    title_note = None  # Text added after the title (one space between) in the song folder name, its file names and the chart's #TITLE only, e.g. "[confidence on]"; every lookup, the audio tags and the other outputs keep the title without it
    lyrics_sources_dir = None  # Folder of the user's own lyrics sources (Python files with find_lyrics); None = lyrics_sources in the settings folder
    disable_reference_lyrics = False  # Disable reference-lyrics-first pipeline (forced alignment with LRCLIB synced lyrics)
    keep_audio_in_video = False  # Keep full audio (vocals+instrumental) embedded in the output video
    write_settings_info = False  # Write ultrasinger_parameter.info with settings + score to output dir
    write_metadata_tags = True  # Write ID3/Vorbis metadata tags to output audio files

    # Refinement (reverse-scoring polish via ultrastar-score C++ ptAKF)
    refine_from_vocal = True  # Reverse-scoring refinement pass (enabled by default)
    refine_pitch = True  # Correct note pitches from vocal audio (when refine is on)
    refine_timing = True  # Correct note timing from vocal audio (when refine is on)
    refine_gap = True  # Shift all notes to the offset with the best game score (when refine is on)
    refine_hit_ratio: float = 0.4  # Notes below this hit ratio are pitch-corrected (0.0-1.0)
    refine_timing_threshold: float = 30.0  # Milliseconds deviation before correcting

    # Chart style — the high-level trade-off between a singable chart and a
    # score-maximising one. "singable" (default) keeps the natural, held notes
    # of a professional chart; "score" rebuilds every note onto the game's
    # exact per-beat tones (higher in-game score number, but many short notes
    # tracing vibrato/ornaments — harder to actually sing). This drives
    # ptakf_refit below unless that flag is set explicitly.
    chart_style = "singable"

    # ptAKF chart refit (score-first chart: note boundaries/pitches from the game's detector)
    ptakf_refit = False  # Resolved from chart_style (singable->False, score->True) unless an explicit flag is passed
    ptakf_refit_explicit = False  # True once an explicit refit override flag was seen
    ptakf_refit_min_note_ms: float = 100.0  # Merge refit notes shorter than this when no beat is lost on Medium, leave out the rest
    ptakf_refit_fill = True  # Also chart sung regions outside all notes (ad-libs, vocalises) as freestyle "~" notes in lines of their own (enabled by default)
    ptakf_refit_fill_min_ms: float = 300.0  # Minimum uncharted voiced run length before it is filled

    # Golden notes (bonus notes worth double score in-game)
    golden_notes = False  # Mark 10 held notes (long, sung on pitch) as golden "*" bonus notes (disabled by default: changes score distribution)

    # Vocal runs, riffs and acrobatics as notes (harder to sing; professional charts mostly keep one held note)
    vocal_runs_as_notes = False  # Split a held note where the singing briefly flips to another pitch and back
    vocal_runs_threshold: float = 1.0  # Semitones the singing leaves the held pitch by to count as a flip (lower finds more)

    # Process data Paths
    input_file_path = ""
    output_folder_path = ""
    
    language = None
    format_version = FormatVersion.V1_2_0
    linebreak_timing = "yass"  # When the view changes to the next line: "yass", "usdx" or "after_last_note"
    split_lines = True  # Split lines at the pauses of the singing and long lines into shorter ones, repeated lines alike

    # Vocal separation
    separator_backend = SeparatorBackend.AUDIO_SEPARATOR  # audio_separator (default, deterministic) | demucs
    demucs_model = DemucsModel.HTDEMUCS  # htdemucs|htdemucs_ft|htdemucs_6s|hdemucs_mmi|mdx|mdx_extra|mdx_q|mdx_extra_q|SIG
    audio_separator_model = AudioSeparatorModel.MEL_BAND_ROFORMER  # Mel-Band-Roformer (default; better pipeline results than BS despite lower SDR)

    # Whisper
    transcriber = "auto"  # auto|qwen3|whisper: auto = Qwen3-ASR on a GPU with enough free memory, else Whisper
    transcriber_used = None  # set per run: the transcriber that ran, for the settings info file
    whisper_model = WhisperModel.LARGE_V2  # Multilingual model tiny|base|small|medium|large-v1|large-v2|large-v3
    # English-only model tiny.en|base.en|small.en|medium.en
    whisper_align_model = None   # Model for other languages from huggingface.co e.g -> "gigant/romanian-wav2vec2"
    singing_aligner = True  # Align words with a model fine-tuned on singing, for the languages there is one for (else the default model)
    singing_aligner_model = None  # Folder with such models (singing_aligner_<language>.npz, see tools/train_singing_aligner.py) or one file; None = those of the model repository, if one is set
    whisper_batch_size = None  # None = auto: scaled to GPU VRAM (16 / 8 / 4); set an int to override
    whisper_compute_type = None   # change to "int8" if low on GPU mem (may reduce accuracy)
    keep_numbers = False

    # VAD (Voice Activity Detection) — tuned for singing
    vad_onset: float = 0.35   # Speech activation threshold (WhisperX default: 0.5, lowered for singing)
    vad_offset: float = 0.20  # Speech deactivation threshold (WhisperX default: 0.363, lowered for singing)
    # ASR (Automatic Speech Recognition) — tuned for singing
    no_speech_threshold: float = 0.4  # No-speech probability threshold (WhisperX default: 0.6, lowered for singing)

    # Device
    pytorch_device = 'cpu'  # cpu|cuda
    force_cpu = False
    force_whisper_cpu = False

    # MuseScore
    musescore_path = None

    # yt-dlp
    cookiefile = None
    video_url: str | None = None  # For metadata when audio is pre-downloaded
    yt_po_token: str | None = None  # GVS PO token captured by the GUI browser; restores full yt-dlp formats
    # Gentle downloads of a video link, 0 = no limit: the video platform can slow
    # down or block a connection that downloads a lot
    download_rate_limit: int = 2000  # Highest download speed in KiB/s (about 16 Mbit/s)
    max_video_resolution: int = 1080  # Soft limit as in "1080p": the best format up to it, else the smallest above
    max_video_fps: int = 60  # Soft limit like the resolution, among the formats of the resolution

    # LLM lyric correction
    llm_correct_lyrics = False  # Enable LLM-based lyric post-correction
    llm_api_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None  # API key (or set LLM_API_KEY env var)
    llm_model: str = "gpt-4o-mini"  # Default to cheap, fast model
    llm_retry_on_rate_limit = True  # Retry on HTTP 429 rate limit errors
    llm_retry_wait: int = 60  # Seconds to wait between retries
    llm_retry_max: int = 3  # Maximum retries per chunk

    # Remote (cloud) speech-to-text — Whisper alternative for GPU-less
    # users. The notes are always timed by the local wav2vec2 CTC
    # forced-alignment model; the remote times only place the lines (see
    # docs/remote-stt-design.md).
    remote_stt = False  # Enable remote STT as a lyrics-source fallback
    # "gemini" (the default: a hosted multimodal model, text only, its lines
    # placed by the words of the local transcription, which then runs as without
    # remote STT) or "openai-compatible" (/audio/transcriptions at remote_stt_api_base_url)
    remote_stt_provider: str = "gemini"
    remote_stt_provider_given = False  # --remote_stt_provider was on the command line
    # The provider was not given and only a key of the OpenAI-compatible endpoint is set:
    # remote STT kept that endpoint (the default provider before) instead of the hosted model
    remote_stt_provider_kept_for_key = False
    remote_stt_gemini_model: str = "gemini-flash-latest"  # model id for the "gemini" provider
    # its own key (never the one of the other provider), or set the
    # ULTRASINGER_REMOTE_STT_GEMINI_API_KEY env var
    remote_stt_gemini_api_key: str | None = None
    remote_stt_api_base_url: str = "https://api.groq.com/openai/v1"
    remote_stt_api_key: str | None = None  # or set ULTRASINGER_REMOTE_STT_API_KEY env var
    remote_stt_model: str = "whisper-large-v3"
    remote_stt_timeout: int = 120  # seconds
    remote_stt_retry_on_rate_limit = True  # Retry on HTTP 429 rate limit errors
    remote_stt_retry_wait: int = 60  # Seconds to wait between retries
    remote_stt_retry_max: int = 3  # Maximum retries

    # Freestyle detection — notes that are sung without a pitch (harsh vocals,
    # shouting, whispering) become UltraStar freestyle notes (displayed but not scored)
    freestyle_detection = True
    # With the freestyle detection: the notes it finds to be without a pitch
    # become rap notes (scored by rhythm only) instead of freestyle notes; the
    # freestyle notes that were there before (backing vocals) stay freestyle
    unpitched_as_rap = False

    # Denoise
    denoise_noise_reduction = 20  # Noise reduction in dB (0.01-97, default: 20). Previous default was 70 which destroyed vocal nuances needed by Whisper.
    denoise_noise_floor = -80  # Noise floor in dB (-80 to -20, default: -80)
    denoise_track_noise = True  # Enable adaptive noise floor tracking

    # UltraSinger Evaluation Configuration
    test_songs_input_folder = None
    cache_override_path = None #"C:\\UltraSinger\\test_output"
    skip_cache_vocal_separation = False
    skip_cache_denoise_vocal_audio = False
    skip_cache_transcription = False
    skip_cache_pitch_detection = False
    calculate_score = True