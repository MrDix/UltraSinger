"""Common Prints"""

from modules.console_colors import ULTRASINGER_HEAD, gold_highlighted, light_blue_highlighted


def print_help() -> None:
    """Print help text"""
    help_string = """
    UltraSinger.py [opt] [mode] [transcription] [post-processing] [output]
    
    [opt]
    -h      This help text.
    -i      Ultrastar.txt
            audio/video like .mp3, .mp4, .wav, video link
    -o      Output folder
    
    [mode]
    ## INPUT is audio ##
    default (Full Automatic Mode) - Creates all, depending on command line options
    --interactive - Interactive Mode. All options are asked at runtime for easier configuration
    
    # Single file creation selection is in progress, you currently getting all!
    (-u      Create ultrastar txt file) # In Progress
    (-m      Create midi file) # In Progress
    (-s      Create sheet file) # In Progress
    
    ## INPUT is ultrastar.txt ##
    default  Creates all


    [metadata]
    --video_url             Video URL for metadata lookup (artist, title) when the input (-i)
                            is a local audio/video file instead of a URL. This is used by the
                            GUI's browser-based download: the audio is pre-downloaded via the
                            embedded browser (bypassing bot detection), so the input is a local
                            file, but the video URL is still needed for artist/title (the song is
                            looked up and named by them; the cover comes from that lookup).
                            Not needed when -i is already a video URL.
                            (--youtube_url is accepted as a deprecated alias.)
    --yt_po_token           GVS Proof-of-Origin token for yt-dlp (web.gvs). Without it the video
                            platform limits downloads to a reduced format set or blocks them (HTTP 403).
                            The GUI captures this token automatically from its embedded browser
                            and passes it through; for CLI use see yt-dlp's PO token guide.
                            Can also be given as ULTRASINGER_YT_PO_TOKEN environment variable, which keeps
                            it out of the process list.

    [separation]
    --separator             Vocal separation backend: demucs|audio_separator >> ((default) is audio_separator)
                            audio_separator runs deterministic Roformer-based models (same result every
                            run), Mel-Band-Roformer by default.
                            demucs uses Facebook's Hybrid Transformer Demucs (non-deterministic).
    --audio_separator_model Model for audio-separator backend. Presets: BS_ROFORMER|MEL_BAND_ROFORMER
                            or a raw model filename for custom models >> ((default) is MEL_BAND_ROFORMER)
    --demucs              Model name htdemucs|htdemucs_ft|htdemucs_6s|hdemucs_mmi|mdx|mdx_extra|mdx_q|mdx_extra_q >> ((default) is htdemucs)

    [transcription]
    --transcriber           auto|qwen3|whisper >> ((default) is auto)
                            auto: Qwen3-ASR 1.7B on a GPU with at least 5 GB free, for the 30 languages
                            it knows, else Whisper; qwen3: the same, with a note when Whisper has to
                            take over; whisper: always Whisper. Qwen3-ASR recognizes sung lyrics better
                            and is downloaded once (about 4.4 GB).
    --whisper               Multilingual model > tiny|base|small|medium|large-v1|large-v2|large-v3  >> ((default) is large-v2)
                            English-only model > tiny.en|base.en|small.en|medium.en
                            Choosing a Whisper model chooses Whisper, unless --transcriber is given too.
    --whisper_align_model   Custom wav2vec2 forced-alignment model from HuggingFace.
                            Useful for languages where the default model performs poorly.
                            Example: --whisper_align_model gigant/romanian-wav2vec2
    --singing_aligner_model  Folder with word alignment models fine-tuned on singing, or one such file
                            (singing_aligner_<language>.npz), made with tools/train_singing_aligner.py (see
                            docs/singing-aligner.md). They place the words more exactly than the default model,
                            which knows only speech. No model is shipped. For a language without a file there,
                            the file of the model repository is used when one is set
                            (--segmentation_model_repo), else the default model. Not used with
                            --whisper_align_model.
    --disable_singing_aligner  Always align the words with the default model.
    --language              Language of the singing (e.g. en, de) for the transcription, the alignment
                            and the hyphenation. Without it the language is detected: by the
                            transcription when it runs (this replaces any earlier guess), else quickly
                            via Whisper tiny (~2-3s). Only when found synced lyrics let the
                            transcription be skipped (without remote speech-to-text of the
                            OpenAI-compatible provider, which replaces the local transcription), the
                            language metadata of a video URL is used instead.
                            WARNING: setting this for non-matching songs will degrade
                            alignment quality (e.g. --language en for German songs).
    --whisper_batch_size    Segments processed in parallel. 'auto' (default) scales to GPU VRAM: 16 (~8GB and larger) / 8 (5-7GB) / 4 (smaller). Lower manually if still low on GPU mem: slower, but transcription is UNCHANGED (the safe lever)
    --whisper_compute_type  Change to "int8" to save more GPU mem at a small accuracy cost; use only if lowering the batch size is not enough >> ((default) is "float16" for cuda devices, "int8" for cpu)
                            With an AMD GPU (ROCm build of PyTorch) Whisper always runs on the CPU with "int8"; the other steps use the GPU.
    --keep_numbers          Numbers will be transcribed as numerics instead of as words >> True|False >> ((default) is False)
    --vad_onset             VAD (Voice Activity Detection) speech activation threshold (0.0-1.0). Lower
                            values capture more vocal segments including soft/breathy singing.
                            >> ((default) is 0.35, WhisperX default: 0.5)
    --vad_offset            VAD speech deactivation threshold (0.0-1.0). Lower values keep segments active
                            longer during vocal dips. >> ((default) is 0.20, WhisperX default: 0.363)
    --no_speech_threshold   No-speech probability threshold (0.0-1.0). Lower values prevent Whisper from
                            classifying singing as silence. >> ((default) is 0.4, WhisperX default: 0.6)
    --ignore_audio          Re-pitch mode: keep the lyrics and timing of an ultrastar.txt input (-i) and
                            only recompute the pitch. Set automatically for a .txt input; with an audio
                            or video input it stops with an error.

    [pitch detection]
    --pitcher               Pitch detection backend: swiftf0|fcpe >> ((default) is swiftf0)
                            swiftf0: ONNX-based, CPU-only, fast and lightweight.
                            fcpe: GPU-accelerated (torchfcpe), more stable pitch contours with fewer
                            outlier jumps. Better for difficult vocals (metal, screamo). Best
                            performance on CUDA, falls back to CPU if unavailable.

    [post-processing]
    --bpm                   Override auto-detected BPM with a manual value (e.g., --bpm 340)
    --octave                Shift all notes by N octaves after pitch detection (e.g., --octave 1 for up, --octave -1 for down)
    --disable_hyphenation   Disable word hyphenation: words are not split into syllables (also not on the
                            notes of a segmentation model). Hyphenation is enabled by default.
    --disable_separation    Disable track separation. Track separation is enabled by default.
    --disable_karaoke       Disable creation of karaoke style txt file. Karaoke is enabled by default.
    --disable_onset_correction  Disable onset-based timing correction. Enabled by default.
    --disable_phoneme_word_starts  Do not move word starts by their sounds. Enabled by default: a word sung
                            on the held vowel of the word before ("your" for a moment, then "eyes" held)
                            starts where a phoneme recognizer hears its sounds begin, not at the end of
                            the held note. Needs the separated vocal and found lyrics; downloads a
                            phoneme model (about 1.3 GB) on first use.
    --disable_heard_word_starts  Do not start words where the transcription heard them. Enabled by default:
                            with a segmentation model and found lyrics, a word that the alignment of the
                            lyrics starts where no note of the model begins starts where the
                            transcription heard it, when a note begins there.
    --disable_quantization  Disable key quantization. Key quantization is enabled by default and removes slides and out-of-key notes.
    --disable_vocal_center  Disable vocal-centre octave correction. Enabled by default.
    --octave_snap           Fold isolated single-note octave spikes back onto the melody line
                            (removes jarring single-note octave jumps left by pitch-tracking errors).
                            Conservative and octave-only, so it never changes the game score; it does
                            NOT fix whole-section octave shifts. Disabled by default.
    --octave_consistency    Pick each note's octave so the melody line is consistent to sing: keeps
                            every note's pitch class and removes scattered wrong-octave notes and
                            short runs (measured 507 -> 61 jarring >=10-semitone jumps on 8 reference
                            songs, matching professional chart level). Genuine octave passages and
                            wide-range songs are preserved; the game score is unaffected
                            (octave-folded scoring). By default applied to the notes of a
                            segmentation model only; this applies it to all notes.
    --disable_octave_consistency  Do not apply it, not even to the notes of a segmentation model
                            (it can flatten a sung leap of a note or two).
    --syllable_split        Preserve syllable-level note splits at pitch changes (experimental). Disabled by default.
    --vocal_gap_fill        Fill un-transcribed vocal gaps with placeholder notes (experimental). Disabled by default.
    --pitch_change_split    Split notes at pitch change boundaries within a syllable. Enabled by default.
                            Uses vibrato-aware detection (region median comparison) to avoid false splits.
                            A word-based note is also split where the singing clearly settles on another
                            pitch in the separated vocal (the clearest steps of --vocal_runs_as_notes).
    --no_pitch_change_split Disable pitch-change splitting (revert to one note per word).
    --pitch_notes           Generate notes from pitch contour instead of word timing (experimental). Disabled by
                            default. Best for melismatic songs with runs, slides and ornaments where word-level
                            timing produces flat, unusable notes. Notes are segmented by pitch stability, then
                            split at word boundaries. When lyrics lookup is active, reference lyrics fill remaining
                            placeholder notes. Whisper lyrics are overlaid by time alignment.
    --segmentation_model    Path to a trained note segmentation model (.pt). The model predicts note starts,
                            note lengths and which passages are charted at all directly from the separated vocal;
                            the lyrics are then placed onto these notes. Train your own model on your UltraStar
                            library with tools/train_segmentation.py (see docs/segmentation-model.md). No model is
                            shipped. Not set by default (see --note_model). Requires vocal separation.
    --segmentation_model_repo  GitHub repository to download the segmentation model from, as owner/repo or
                            owner/repo/path/to/model.pt (default file: segmentation.pt), e.g. my-account/my-models
                            or my-account/my-models/models/v2.pt. A github.com address of the repository or the file
                            works as well (the branch in it is ignored, the file always comes from the default
                            branch); a raw download link does not. The file is cached locally and only downloaded
                            again when it changed; without network access the cached copy is used.
                            A local --segmentation_model file is used in its place, unless --note_model
                            repository is given. The same repository
                            serves the pitch context model (pitch_context.npz in its root, see
                            --pitch_context_model_repo) and the plugins (see --repository_plugins).
    --note_model            auto|own|repository|sheetsage2|none, default auto. Which model makes the notes. auto takes
                            the --segmentation_model file, else the model of --segmentation_model_repo, else
                            SheetSage2 once it is downloaded (see --download_note_model), else none: the notes
                            made without a model, from the word timing (or with --pitch_notes, from the pitch).
                            Another choice wins over that order; when it is not set or not downloaded, the
                            conversion says so and goes on as with auto. When the model cannot be used in the
                            end (e.g. a repository without one), no other takes its place: the conversion keeps
                            the notes it has. The models need the separated vocal.
    --disable_second_pitch  Do not ask SheetSage2 for a second opinion on the note pitches. Enabled by default, but
                            only runs once SheetSage2 is downloaded, and only on the notes of a segmentation model
                            (--segmentation_model or --segmentation_model_repo): a note takes the pitch that the
                            melody SheetSage2 writes down has there, in the octave nearest to the note. Not
                            freestyle notes, notes the melody hardly covers, songs in which the two agree for less
                            than half of the note time, and charts with the ptAKF refit (see docs/note-models.md).
    --download_note_model   Download SheetSage2, a third-party model that writes down the melody of a song (2.8 GB),
                            and exit. It is licensed CC BY-NC 4.0 (non-commercial use, with attribution): as
                            long as you have not agreed to that, the option only shows the terms and downloads
                            nothing, unless --accept_note_model_license is given as well. After a stopped download,
                            the option goes on where it was. A conversion never downloads it.
    --accept_note_model_license  The exact name of the licence you agree to, "CC BY-NC 4.0". Only
                            with --download_note_model; the consent is kept for later downloads.
    --remove_note_model     Delete the files of SheetSage2, also of an unfinished download, and exit.
    --segmentation_model_token  Access token for a private model repository (read access to its contents).
                            Can also be given as ULTRASINGER_MODEL_TOKEN environment variable, which keeps
                            it out of the process list. Used for all downloads from the repository.
    --repository_plugins    Download the folder plugins of the repository (--segmentation_model_repo) and
                            load the plugins in it. The kind of a plugin is the ending of its file name:
                            plugins/name.lyrics.py is a lyrics source (see --lyrics_sources_dir); a file
                            whose ending no kind claims is not used. The subfolders are downloaded too, for
                            the files a plugin ships for itself. The folder is cached locally and only
                            changed files are downloaded again; without network access the cached copy is
                            used. WARNING: plugins are programs that run on this computer with your rights,
                            and everyone who can write to the repository can change them. Only use this
                            with a repository that you control. Off by default; no effect without a
                            repository.
    --disable_lead_vocal_pitch  With a segmentation model, note pitches are taken from a lead-vocal stem (an extra
                            karaoke separation of the vocal stem) whenever that stem kept at least 80 % of the
                            singing; this avoids charting harmonies or backing vocals. Use this flag to take the
                            pitches from the full vocal stem instead (saves the extra separation, e.g. on a CPU).
                            The separation is skipped when the GPU has less than about 2.5 GB free.
    --pitch_context         off|balanced|strong, default balanced. With a segmentation model and a pitch context model
                            (--pitch_context_model): move single notes by up to two semitones, from the pitch that
                            was sung to the pitch a hand-made chart would write, judged from the note's pitch
                            frames, its neighbour notes and the song's key. balanced moves about one note in eighteen:
                            more notes exactly on the charted pitch, as many within one semitone of it. strong
                            moves about one note in nine: the most exact pitches, a few less within one semitone.
                            The octave of a note stays; freestyle notes and the notes the pitch refinement moved
                            are never touched. Without a segmentation model or a pitch context model the default
                            does nothing; when the option is given, the conversion says what is missing and goes
                            on without the step.
    --pitch_context_model   Path to a trained pitch context model (.npz). Train your own on your UltraStar library
                            with tools/train_pitch_context.py (see docs/pitch-context-model.md). No model is shipped.
                            Only used together with --pitch_context balanced or strong. Without it, the
                            model of the repository is used when one is set (--segmentation_model_repo).
    --pitch_context_model_repo  Repository to download the pitch context model from, as owner/repo or
                            owner/repo/path/to/model.npz (default file: pitch_context.npz). Only needed when
                            the model is not the file pitch_context.npz in the root of the repository of
                            --segmentation_model_repo. Cached and checked like the segmentation model, with
                            the same access token. A local --pitch_context_model file is used in its place.
    --disable_chart_confidence  Do not rate the finished chart. Enabled by default: with a segmentation model and a
                            chart confidence model, the conversion tells how much agreement with a hand-made
                            chart it expects (in percent, with a traffic light: red for the charts it expects
                            among the worst fifth) and which chart lines are doubtful, by line number and first
                            words. The same is written next to the chart as "<song> [Confidence].json". The
                            chart itself is never changed. Without a model the conversion says so in one line.
    --chart_confidence_model  Path to a trained chart confidence model (.npz), made with
                            tools/train_chart_confidence.py (see docs/chart-confidence.md). No model is shipped.
                            Without it, the file chart_confidence.npz of the repository is used when one is
                            set (--segmentation_model_repo).
    --disable_lyrics_lookup Disable LRCLIB lyrics lookup and correction. Lyrics lookup is enabled by default
                            and fetches verified reference lyrics to correct Whisper transcription errors.
                            When LRCLIB has no lyrics of the song, far too few, only plain ones, or ones
                            with few of the transcribed words, the lyrics database of music.163.com is asked
                            too. A lyrics file of your own (--lyrics_file) is used all the same.
    --lyrics_file           Your own lyrics of the song: a text file with plain lines, or LRC lines with
                            times ("[01:23.45] line"). They are used instead of a lookup - for a song no
                            lyrics database knows, or one whose found lyrics are wrong. Default: the file
                            that lies next to the input file under its name (Song.mp3: Song.lrc, then
                            Song.txt when it looks like lyrics: at least four lines, none longer than 300
                            characters, no UltraStar chart), if there is one.
    --lyrics_sources_dir    Folder of lyrics sources of your own: Python files with a function
                            find_lyrics(artist, title, duration) that returns the lyrics as text (plain or
                            LRC) or None. They are asked for lyrics the lyrics databases do not have, or
                            before them with BEFORE_DATABASES = True in the file. A source is a program
                            that runs with your rights: only put files there that you trust. Default: the
                            folder lyrics_sources in the settings folder (~/.ultrasinger); not asked with
                            --disable_lyrics_lookup. With --repository_plugins the lyrics sources of the
                            repository (plugins/name.lyrics.py) are asked as well; a local file of the same
                            name (name.py or name.lyrics.py) is used in the place of the one of the
                            repository, and a name that starts with _ switches a source off.
    --disable_reference_lyrics  Disable the reference-lyrics-first pipeline. When LRCLIB provides synced
                            (timestamped) lyrics, they are used with wav2vec2 forced alignment to obtain precise
                            word-level timing — dramatically improving lyrics coverage and timing accuracy.
                            Without synced lyrics (or when their alignment fails), plain lyrics are aligned
                            the same way, with line times from the transcription's words, then a --remote_stt
                            text. When disabled, or when none of them can be aligned, the notes come from the
                            transcription.
    --disable_synced_lyrics_check  Use the times of synced lyrics as they are. Enabled by default: the
                            song is transcribed too (also when synced lyrics were found), and its words
                            check the lines: a line sung far from its time moves there, and a sung part
                            the lyrics lack (incomplete lyrics) gets the transcribed words, and a
                            line squeezed in where none of its words is heard is left out. Not with
                            --remote_stt --remote_stt_provider openai-compatible (it runs with the
                            default provider gemini, which keeps the local transcription); turning it
                            off saves the time of the transcription.

    [freestyle detection]
    --disable_freestyle_detection   Chart every note with a pitch. Enabled by default: notes that are sung
                                    without a pitch - screams, growls and other harsh vocals, shouted or
                                    whispered lines - become freestyle notes (displayed but not scored), on
                                    one pitch instead of the arbitrary ones the pitch detection gives them.
                                    A note has a pitch when the pitch detection is sure of one in the
                                    separated vocal, or when partials stand out of its spectrum (several
                                    voices at once); harsh vocals sung on a pitch keep their notes. Needs
                                    the separated vocal.
    --unpitched_as_rap              The notes the freestyle detection finds to be sung without a pitch
                                    become rap notes instead of freestyle notes: the games score them by
                                    rhythm only (any sound at the right time counts, the pitch is ignored).
                                    Notes that are freestyle already (backing vocals) stay freestyle notes.
                                    Off by default; only with the freestyle detection.

    [refinement]
    --disable_refine            Disable the reverse-scoring refinement pass. Refinement is enabled by default
                                and uses the game's C++ ptAKF (the pitch-detection algorithm the karaoke
                                games themselves use to score singing) to find and fix poorly-scoring notes.
    --refine_from_vocal         (legacy) Explicitly enable refinement (now the default)
    --disable_refine_pitch      Disable pitch refinement (enabled by default when refine is on; a note keeps
                                its octave, only its pitch class is corrected; notes from a segmentation
                                model keep a well-tracked pitch unless a second pitch track confirms the
                                correction). Part of it: a word-based note charted beside the pitch the
                                singing clearly stays on (steady and sure in the separated vocal) takes
                                the sung pitch
    --disable_refine_timing     Disable timing refinement (enabled by default when refine is on; always skipped
                                for notes from a segmentation model)
    --disable_refine_gap        Disable the GAP sweep, which shifts all notes together by up to 70 ms to where
                                the game scores them best (enabled by default when refine is on; always
                                skipped for notes from a segmentation model)
    --refine_hit_ratio         Notes below this hit ratio are pitch-corrected (0.0-1.0) >> ((default) is 0.4)
    --refine_timing_threshold   Milliseconds threshold before correcting timing >> ((default) is 30)
    --chart_style               singable|score >> ((default) is singable)
                                singable: natural, held notes like a professional chart - best to sing.
                                score: rebuild every note onto the game's exact per-beat tones for a
                                higher in-game score number, at the cost of many short notes tracing
                                vibrato/ornaments (harder to sing). Sets the ptAKF refit accordingly;
                                the --ptakf_refit/--disable_ptakf_refit flags below still override it.
    --ptakf_refit               (advanced) Force the ptAKF chart refit on (overrides --chart_style)
    --disable_ptakf_refit       (advanced) Force the ptAKF chart refit off (overrides --chart_style)
    --ptakf_refit_min_note_ms   Merge refit notes shorter than this into a neighbour when no beat is lost on
                                Medium (a tone that flutters between two semitones); one that is left is
                                left out, but for the first note of a syllable (0: keep all)
                                >> ((default) is 100)
    --ptakf_refit_fill          (legacy) Explicitly enable refit fill (now the default)
    --disable_ptakf_refit_fill  Disable charting sung regions outside all notes (ad-libs, vocalises,
                                melisma tails, as freestyle "~" lines; enabled by default when the refit is on)
    --ptakf_refit_fill_min_ms   Minimum uncharted voiced run length before it is filled >> ((default) is 300)
    --disable_score             Skip the score calculation (internal + game score) at the end of the
                                conversion. Scoring is enabled by default

    [golden notes]
    --golden_notes              Mark 10 held notes per song as golden "*" bonus notes, worth double score
                                in-game, like hand-made charts do (experimental). Disabled by default,
                                since it changes the score distribution. Long notes the singing stays on
                                pitch with are preferred (a golden note nobody can hit is worse than none),
                                with a bonus for the highest note of a phrase. Only normal notes held for
                                at least 200ms are eligible; freestyle and rap notes are never marked. At
                                most 15% of all scorable notes become golden (short songs), and at most 3
                                in each tenth of the song, so they do not pile up in one section.

    [vocal runs]
    --vocal_runs_as_notes       Vocal runs, riffs and acrobatics as notes (harder): split a note where the
                                singing goes to another pitch within the syllable - a step that is held,
                                a run over several pitches, or a quick flip to another pitch and back
                                (mordents, turns, grace notes, neighbour notes, trills) - and chart each
                                sung pitch as a note of its own. Makes the song noticeably harder to sing,
                                and professional charts rarely notate singing this finely - they mostly
                                keep the one held note. Unlike --chart_style score, every other note stays
                                as it is. Needs the separated vocal. Disabled by default.
    --vocal_runs_threshold      Semitones the singing has to leave a held note by to count as a flip, and
                                with it how clearly it has to settle on another pitch to count as a step
                                (0.3 to 4.0; lower finds more, also smaller ones) >> ((default) is 1.0)


    [llm lyric correction]
    --llm_correct           Enable LLM-based lyric correction (requires API key). It corrects the words of
                            the local transcription, so it does not run when that is skipped (synced
                            lyrics found before it, --remote_stt_provider openai-compatible).
    --llm_api_base_url      OpenAI-compatible API base URL >> ((default) is https://api.openai.com/v1)
    --llm_api_key           API key for LLM service (or set LLM_API_KEY env var)
    --llm_model             LLM model name >> ((default) is gpt-4o-mini)
    --llm_no_retry          Disable automatic retry on rate limit (HTTP 429). Retry is enabled by default.
    --llm_retry_wait        Seconds to wait between retries >> ((default) is 60)
    --llm_retry_max         Maximum retries per text chunk >> ((default) is 3)

    [remote speech-to-text]
    --remote_stt                 Enable remote (cloud) speech-to-text (disabled by default): a service
                                  writes down the sung lyrics; not asked when synced lyrics align at
                                  the first attempt (when it is asked, see --remote_stt_provider)
                                  (requires an API key of the provider, see --remote_stt_provider).
                                  The notes are always timed locally via wav2vec2 forced alignment.
                                  Falls open to the local transcription on any failure.
                                  Privacy note: the song's audio is uploaded to a third-party
                                  service — only enable this if you accept that.
    --remote_stt_provider        gemini|openai-compatible >> ((default) is gemini)
                                  gemini: a hosted multimodal model (generativelanguage.googleapis.com)
                                  transcribes the sung lyrics, one sung line per line (best results
                                  in our tests). It gives no times, so the local transcription runs
                                  as without --remote_stt (its words place the lines, also those of
                                  plain lyrics); the remote text only replaces its text when no found
                                  lyrics could be aligned (no audio is sent when they could at the
                                  first attempt). Key:
                                  --remote_stt_gemini_api_key.
                                  openai-compatible: the "/audio/transcriptions" endpoint at
                                  --remote_stt_api_base_url (key: --remote_stt_api_key). It replaces
                                  the local transcription (useful without a capable GPU) and gives
                                  rough word times that only place the lines (of its text, and of
                                  LRCLIB plain lyrics). Tried after LRCLIB lyrics.
                                  Without this option, no key of the hosted model but a key of the
                                  OpenAI-compatible endpoint, that endpoint is kept (with a note).
                                  Privacy note: the song's audio (vocals) is uploaded to the provider.
    --remote_stt_gemini_model    Model id for --remote_stt_provider gemini >> ((default) is gemini-flash-latest)
    --remote_stt_gemini_api_key  API key for --remote_stt_provider gemini, its own key (or set the
                                  ULTRASINGER_REMOTE_STT_GEMINI_API_KEY env var)
    --remote_stt_api_base_url    OpenAI-compatible API base URL >> ((default) is
                                  https://api.groq.com/openai/v1)
    --remote_stt_api_key         API key for the remote STT service (or set the
                                  ULTRASINGER_REMOTE_STT_API_KEY env var)
    --remote_stt_model           Remote STT model name >> ((default) is whisper-large-v3)
    --remote_stt_timeout         Seconds to wait for the remote STT response before falling back to
                                  local Whisper >> ((default) is 120)
    --remote_stt_no_retry        Disable automatic retry on rate limit (HTTP 429; with --remote_stt_provider
                                  gemini also on 503 "overloaded"). Retry is enabled by default.
    --remote_stt_retry_wait      Seconds to wait between retries >> ((default) is 60)
    --remote_stt_retry_max       Maximum retries >> ((default) is 3)

    [output]
    --title_note            Text added after the song title, e.g. "[confidence on]" or "(live, 1999 tour)":
                            only in the song folder name, its file names and the chart's #TITLE, so that
                            conversions of one song with other settings can be told apart. Every lookup
                            (song database, cover, lyrics, second lyrics database, LLM correction) and the
                            audio tags keep the title without it. Line breaks are removed. In the folder
                            and file names the note takes at most 30 characters (#TITLE keeps all of
                            it). For an UltraStar txt input the chart's title is kept as it is; when
                            converting an earlier output again, clear or change the note. Off by default
    --format_version        0.3.0|1.0.0|1.1.0|1.2.0 >> ((default) is 1.2.0)
    --linebreak_timing      yass|usdx|after_last_note: when the view changes to the next line >> ((default) is yass)
                            yass: in a pause of 2 s or more the sung line stays 1-2 s after its last note,
                            in shorter pauses the next line comes 2-4 beats before it starts (10 beats after
                            the line in pauses of more than 16 beats);
                            usdx: 2 beats after the line (1 beat in a pause of 2 beats, at the next line's
                            start in shorter pauses); after_last_note: right after the line's last note
    --disable_line_splitting  Keep the lines as the lyrics (or the pauses found) give them. Enabled by
                            default: lines are split at pauses of the singing (0.25 s or more) and lines
                            longer than 3 s at their best pause, and repeated lines are split alike
    --disable_notes_without_lyrics  With a segmentation model: give every note lyrics, as before. Enabled by
                            default: notes in a gap of the lyrics (an intro vocalise, an ad-lib, a backing
                            hook) stay without lyrics, as freestyle "~" notes in lines of their own,
                            instead of pulling the next word onto them seconds early
    --disable_held_note_joining  Keep a "~" note that repeats the pitch of the note before it without a rest.
                            Enabled by default: such a note is joined to the note before
    --create_audio_chunks   Enable creation of audio chunks. Audio chunks are disabled by default.
    --disable_midi          Disable MIDI file creation. MIDI is created by default.
    --no_metadata_tags      Skip writing ID3/Vorbis tags (title/artist/year/genre/cover) to output
                            audio. Tags are written by default.
    --keep_cache            Keep the cache folder (intermediate files) in the song folder. Removed by default.
    --cache_folder          Folder for the cache folders of the conversions, never the song folder
                            >> ((default) is %LOCALAPPDATA%\\UltraSinger\\cache, on Linux/macOS ~/.cache/ultrasinger/cache)
    --keep_audio_in_video   Keep full audio (vocals+instrumental) in the output video. Disabled by default.
    --write_settings_info   Write ultrasinger_parameter.info with all settings and scores to output dir. Disabled by default.
    --plot                  Enable creation of plots. Plots are disabled by default.

    [denoise]
    --denoise_nr            Noise reduction in dB (0.01-97). Lower preserves more vocal detail. >> ((default) is 20)
    --denoise_nf            Noise floor in dB (-80 to -20) >> ((default) is -80)
    --disable_denoise_track_noise  Disable adaptive noise floor tracking >> ((default) tracking is enabled)

    [yt-dlp]
    --cookiefile            File name where cookies should be read from and dumped to.
    --download_rate_limit   Highest download speed of a video link in KiB/s, 0 for no limit
                            >> ((default) is 2000, about 16 Mbit/s). The video platform can slow down
                            or block a connection that downloads a lot (also for watching videos on
                            the other devices of the network).
    --max_video_resolution  Highest resolution of the video, e.g. 1080 for 1080p: up to 1920x1080, or
                            1080x1920 for a portrait video. 0 for no limit >> ((default) is 1080).
                            4K videos are large. A soft limit: the best format at or below it is
                            taken, else the smallest one above, so that no video fails for it.
    --max_video_fps         Highest frame rate of the video, 0 for no limit >> ((default) is 60).
                            A soft limit like the resolution, among the formats of the resolution.

    [paths]
    --musescore_path        Path to MuseScore executable
    --ffmpeg                Path to ffmpeg and ffprobe executable

    [device]
    --force_cpu             Force all steps to be processed on CPU.
    --force_whisper_cpu     Force the transcription to be processed on CPU (so Whisper transcribes:
                            Qwen3-ASR needs the GPU).
    """
    print(help_string)


def print_support() -> None:
    """Print support text"""
    print()
    print(
        f"{ULTRASINGER_HEAD} {gold_highlighted('Do you like UltraSinger? Want it to be even better? Then help with your')} {light_blue_highlighted('support')}{gold_highlighted('!')}"
    )
    print(
        f"{ULTRASINGER_HEAD} See project page -> https://github.com/rakuri255/UltraSinger"
    )
    print(
        f"{ULTRASINGER_HEAD} {gold_highlighted('This will help a lot to keep this project alive and improved.')}"
    )


def print_version(app_version: str) -> None:
    """Print version text"""
    versiontext = (f"UltraSinger Version: {app_version}")    
    starquant = "*" * len(versiontext) # set star number to length of version
    print()
    print(f"{ULTRASINGER_HEAD} {gold_highlighted(starquant)}")
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('UltraSinger Version:')} {light_blue_highlighted(app_version)}")
    print(f"{ULTRASINGER_HEAD} {gold_highlighted(starquant)}")
