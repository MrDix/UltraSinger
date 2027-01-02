[![Discord](https://img.shields.io/discord/1048892118732656731?logo=discord)](https://discord.gg/rYz9wsxYYK)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MrDix/UltraSinger/blob/main/colab/UltraSinger.ipynb)
![Status](https://img.shields.io/badge/status-development-yellow)

![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/MrDix/UltraSinger/main.yml)
[![GitHub](https://img.shields.io/github/license/MrDix/UltraSinger)](https://github.com/MrDix/UltraSinger/blob/main/LICENSE)
[![Check Requirements](https://github.com/MrDix/UltraSinger/actions/workflows/main.yml/badge.svg)](https://github.com/MrDix/UltraSinger/actions/workflows/main.yml)
[![Tests (fork)](https://github.com/MrDix/UltraSinger/actions/workflows/tests.yml/badge.svg)](https://github.com/MrDix/UltraSinger/actions/workflows/tests.yml)

<p align="center" dir="auto">
<img src="https://repository-images.githubusercontent.com/594208922/4befe3da-a448-4cbc-b6ef-93899119071b" style="height: 300px;width: auto;" alt="UltraSinger Logo">
</p>

# UltraSinger

> ⚠️ _This project is still under development!_

UltraSinger is a tool to automatically create UltraStar.txt, midi and notes from music.
It automatically pitches UltraStar files, adding text and tapping to UltraStar files and creates separate UltraStar karaoke files.
It also can re-pitch current UltraStar files and calculates the possible in-game score.

Multiple AI models are used to extract text from the voice and to determine the pitch.

Please mention UltraSinger in your UltraStar.txt file if you use it. It helps others find this tool, and it helps this tool get improved and maintained.
You should only use it on Creative Commons licensed songs.

## ❤️ Support
There are many ways to support this project. Starring ⭐️ the repo is just one 🙏

You can also support this work on <a href="https://github.com/sponsors/rakuri255">GitHub sponsors</a> or <a href="https://patreon.com/Rakuri">Patreon</a> or <a href="https://www.buymeacoffee.com/rakuri255" target="_blank">Buy Me a Coffee</a>.

This will help me a lot to keep this project alive and improve it.

<a href="https://www.buymeacoffee.com/rakuri255" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee" style="height: 60px !important;width: 217px !important;" ></a>
<a href="https://patreon.com/Rakuri"><img src="https://raw.githubusercontent.com/rakuri255/UltraSinger/main/assets/patreon.png" alt="Become a Patron" style="height: 60px !important;width: 217px !important;"/> </a>
<a href="https://github.com/sponsors/rakuri255"><img src="https://raw.githubusercontent.com/rakuri255/UltraSinger/main/assets/mona-heart-featured.webp" alt="GitHub Sponsor" style="height: 60px !important;width: auto;"/> </a>

## Table of Contents

- [UltraSinger](#ultrasinger)
  - [❤️ Support](#️-support)
  - [Table of Contents](#table-of-contents)
  - [💻 How to use this source code](#-how-to-use-this-source-code)
    - [Installation](#installation)
    - [Run](#run)
  - [🌐 Corporate proxy / firewall](#-corporate-proxy--firewall)
  - [📖 How to use the App](#-how-to-use-the-app)
    - [🎶 Input](#-input)
      - [Audio (full automatic)](#audio-full-automatic)
        - [Local file](#local-file)
        - [Video URL](#video-url)
      - [UltraStar (re-pitch)](#ultrastar-re-pitch)
      - [Song folder](#song-folder)
    - [🗣 Transcriber](#-transcriber)
      - [Whisper](#whisper)
        - [Whisper languages](#whisper-languages)
      - [✍️ Hyphenation](#️-hyphenation)
    - [👂 Pitcher](#-pitcher)
    - [👄 Separation](#-separation)
    - [🥁 BPM Override](#-bpm-override)
    - [🎵 Octave Shift](#-octave-shift)
    - [Sheet Music](#sheet-music)
    - [Format Version](#format-version)
    - [Line Break Timing](#line-break-timing)
    - [Line Splitting](#line-splitting)
    - [Cache Folder](#cache-folder)
    - [Title Note](#title-note)
    - [Your Own Lyrics](#your-own-lyrics)
    - [Lyrics Sources of Your Own](#lyrics-sources-of-your-own)
    - [Freestyle Detection](#freestyle-detection)
    - [🧪 Experimental Features](#-experimental-features)
      - [Library Triage Tool](#library-triage-tool)
      - [Chart Benchmark Tool](#chart-benchmark-tool)
      - [Chart Review Tool](#chart-review-tool)
      - [Model-Based Note Segmentation](#model-based-note-segmentation---segmentation_model)
      - [Note Pitches from Their Musical Context](#note-pitches-from-their-musical-context---pitch_context)
      - [Downloadable Note Model](#downloadable-note-model---note_model)
      - [LLM Lyric Correction](#llm-lyric-correction---llm_correct)
      - [Remote Speech-to-Text](#remote-speech-to-text---remote_stt)
      - [Syllable-Level Note Splitting](#syllable-level-note-splitting---syllable_split)
      - [Vocal Gap Fill](#vocal-gap-fill---vocal_gap_fill)
      - [Golden Notes](#golden-notes---golden_notes)
      - [Vocal Runs, Riffs and Acrobatics as Notes](#vocal-runs-riffs-and-acrobatics-as-notes---vocal_runs_as_notes)
    - [🏆 Ultrastar Score Calculation](#-ultrastar-score-calculation)
    - [📟 Use GPU](#-use-gpu)
      - [Considerations for Windows users](#considerations-for-windows-users)
      - [Crashes due to low VRAM](#crashes-due-to-low-vram)
    - [🖥️ GUI](#️-run-gui)
    - [📦 Containerized](#containerized-docker-or-podman)

## 💻 How to use this source code

### Installation

**Prerequisites**

* [git](https://git-scm.com/downloads) — to get and update the source code.
* [ffmpeg](https://www.ffmpeg.org/download.html) — must be on your `PATH`.
* [Node.js](https://nodejs.org) 22 or newer — *recommended:* needed for full-quality video downloads (the install script builds the local PO-token provider with it; without Node.js, downloads fall back to reduced quality — you can install it later and re-run the install script).
* Python 3.12 or 3.13 ([Download](https://www.python.org/downloads/)) — *optional:* if neither is installed (e.g. you only have a newer version), the install scripts automatically download a portable, self-contained Python 3.12 via uv (into uv's per-user directory, or into an app-local `.uv-python/` folder if the global store is unusable); your system Python is never touched.
* Linux and macOS: a C compiler, because some dependencies are built from source; on Linux also the headers of the system Python 3.12/3.13, if one is used. Debian/Ubuntu: `sudo apt install build-essential python3-dev`; Fedora: `sudo dnf install gcc python3-devel`; macOS: `xcode-select --install`. The installer checks for them before it starts.
* Behind a corporate proxy? See [Corporate proxy / firewall](#-corporate-proxy--firewall) — the installer detects `HTTP(S)_PROXY` automatically.

**Install**

1. Get the source code:
   ```bash
   git clone https://github.com/MrDix/UltraSinger.git
   cd UltraSinger
   ```
2. Run the installer — `install\auto_install.bat` (Windows) or `install/auto_install.sh` (Linux/macOS). It takes care of everything:
   * detects your NVIDIA GPU via `nvidia-smi` and picks the CUDA or CPU build automatically (force with `--cuda` / `--cpu`); the CUDA build is the CUDA 12.8 one, or the CUDA 12.6 one when every NVIDIA GPU is older than compute capability 7.5 (with several GPUs the newest one decides; `nvidia-smi --query-gpu=compute_cap --format=csv` shows it); a GPU no CUDA build can run (compute capability below 5.0, or a driver without CUDA 12 support) gets the CPU build,
   * on Linux, without an NVIDIA GPU, detects an AMD GPU (via `rocminfo`, or via `lspci` when the `amdgpu` kernel driver runs it) and picks the ROCm build (force with `--rocm`) — see [Use GPU](#-use-gpu),
   * installs all dependencies including the GUI, scoring engine and PO-token plugin,
   * installs the newest `yt-dlp` release — video platforms change their internals often, so the version pinned in `uv.lock` soon fails to download; it is only used when the upgrade is not possible (e.g. offline),
   * builds the local PO-token provider when Node.js is available,
   * detects proxy environment variables and enables OS-store TLS for uv automatically,
   * and prints tailored advice when your GPU has little VRAM (< 8 GB) or none was found — including how a free cloud key can replace the slowest local step (`--remote_stt --remote_stt_provider openai-compatible`).

   An existing installation keeps working if the install fails (e.g. offline): the previous environment is only replaced once the new one is complete.

   You can also run a specific sub-script directly: `install/CUDA/…` (NVIDIA GPU, Windows/Linux), `install/ROCm/…` (AMD GPU, Linux) or `install/CPU/…` (no such GPU, or macOS — Apple Silicon has no CUDA).

**Update an existing installation**

Run `install\update.bat` (Windows) or `install/update.sh` (Linux/macOS). **This is the only command you need to update** — you never have to re-run `auto_install`. It pulls the latest changes, upgrades `yt-dlp` to its newest release (keeping the pinned version if that is not possible, e.g. offline), syncs the Python packages into `.venv` (so newer dependency versions land too), refreshes the PO-token provider, and re-checks ffmpeg — and it transparently handles the GPU case (CUDA or ROCm build), where the installer protects `pyproject.toml`/`uv.lock` from git resets (a plain `git pull` would refuse to update those files with "Your local changes ... would be overwritten"). The GPU variant of the PyTorch index you use (`cu128`, `cu126`, `rocm7.2`) is kept — except that an installation with `cu128` on a GPU older than compute capability 7.5 moves to `cu126`, the build that still supports it (on Linux only with the update after the one that brings this change, because the update that brings it still runs the previous `update.sh`: until then UltraSinger says at its start that the build does not support the GPU, and uses the CPU, so run `install/update.sh` a second time), and an installation with `cu126` on a GPU newer than compute capability 9.0 moves to `cu128`, unless a GPU older than compute capability 7.5 is in the machine as well (then `cu126` stays, and UltraSinger runs on that GPU); with several NVIDIA GPUs the newest one decides, and if `nvidia-smi` does not report the compute capability of every GPU within 30 s, the build is kept; `ULTRASINGER_PYTORCH_INDEX=cu126` (or `cu128`) chooses the build by hand for the update too; other local changes to `pyproject.toml` are replaced, and the update says where it kept a copy of your file. Local changes to `uv.lock` from the in-app **Update yt-dlp** button are replaced the same way, since the newest `yt-dlp` is locked again anyway. If the Python packages cannot be updated after the new code was pulled (e.g. no internet), the update says so: fix the cause and run it again. On Linux and macOS, if you made one of the scripts executable yourself (`chmod +x`) and the update stops with "Your local changes to the following files would be overwritten" for it: the scripts are executable in the repository now, so reset only the files the message lists with `git checkout -- <file> ...` (this also drops other edits you made to those files: save them first), then run the update again with `bash install/update.sh` (a reset script is executable again only after that update). `auto_install` is only for the first-time install.

The GUI looks for a new version on start (in the background, with `git fetch`) and asks whether to update, listing the new changes. **Update Now** saves the settings and the queue, closes the GUI, runs `install\update.bat` in a console window of its own and starts the GUI again when the update has completed (on Linux/macOS it tells you to run `install/update.sh`). **Later** asks again on the next start, **Skip This Version** only once there is a newer version still. While a conversion runs, it asks when the queue has finished. A checkout with commits of its own (a development checkout) or without an upstream branch is never asked. Switch the check off under **Settings → Updates**.

**Keeping everything on one drive (e.g. all development on `D:`)**

By default uv stores its package cache and, when it needs one, a downloaded Python interpreter under your user profile on `C:`. These are the two directories UltraSinger causes to grow (the package cache is several GB). If you keep your projects on another drive — for example because `C:` is wiped when the machine is replaced — you can move them there too. In a normal Command Prompt (these persist to your user environment; open a **new** terminal afterwards):

```bat
setx UV_CACHE_DIR "D:\dev\uv\cache"
setx UV_PYTHON_INSTALL_DIR "D:\dev\uv\python"
```

On Linux/macOS set the same variables in your shell profile. Nothing here is "your work" — it is cache and a runtime that uv rebuilds automatically — but relocating it keeps `C:` free of development data. A side benefit: when the cache and your project are on the same drive, uv can hardlink packages into the virtual environment instead of copying them (faster syncs, no "Failed to hardlink … falling back to full copy" warning).

### Run (CLI)

* In root folder just run `run_on_windows.bat`, `run_on_linux.sh` or `run_on_mac.command` to start the app.
* Or invoke it directly: `uv run python src/UltraSinger.py [opt] [mode] [transcription] [pitcher] [extra]`. See [How to use](#-how-to-use-the-app) for more information.

### 🖥️ Run (GUI)

UltraSinger includes an optional graphical interface with an embedded video browser,
full settings panel, and real-time conversion log.

#### GUI dependencies

The install scripts already set up everything the GUI needs ([PySide6](https://doc.qt.io/qtforpython-6/) / Qt 6 including WebEngine for the embedded browser) — no extra step required.

> Only if you installed manually and need to (re-)sync yourself, always include **all** extras — `uv sync` is exact and would *remove* extras you leave out (breaking scoring and full-quality downloads):
> ```bash
> uv sync --extra gui --extra scoring --extra potoken
> ```

#### Start the GUI

```bash
uv run python src/gui_main.py
```

Or use the platform-specific launcher scripts:

- **Windows:** `run_gui_on_windows.bat`
- **Linux:** `./run_gui_on_linux.sh`
- **macOS:** `./run_gui_on_mac.command`

The launchers start the GUI with the Python of the virtual environment (`.venv`) that the install
script created, and the GUI runs conversions and trainings with the same Python. uv is not started
for this, so security software that holds or reports the uv executable does not get in the way.
Before that they check that the environment's Python starts and can load Qt with WebEngine.
uv is only used when there is no such `.venv` yet (it then creates or completes it), when `UV_PROJECT_ENVIRONMENT` names another environment, by the install and update
scripts, which keep the environment up to date, and by the *Update yt-dlp* button. After pulling a new version by hand, run the update script (or
`uv sync` with all extras, see above) before starting the GUI.

#### Desktop shortcut (Windows)

The installer offers to create Desktop and Start Menu shortcuts for the GUI
(with the UltraSinger icon). You can also create them any time by running:

```bat
install\create_desktop_shortcut.bat
```

The shortcuts are taskbar-pinnable: right-click the shortcut — or the running
UltraSinger taskbar icon — and choose *Pin to taskbar*. The running window
groups onto the pinned icon.

#### Features

- **Video Browser** — Browse video platforms and send videos directly to conversion. Downloads work without an account; mainly age-restricted or members-only videos need one.
  - **Signing in is off by default:** the platform can restrict or lock accounts that are used for automated downloads. The browser then does not open the sign-in pages, it deletes the account cookies (anonymous ones stay; of the provider's country domains only your locale's one is covered), and no cookies go to yt-dlp; an exported cookie file is deleted.
  - **Settings → Video Platform Sign-in → Allow signing in to the video platform** turns it on after a warning. Then you can sign in, and the browser's cookies are exported and passed to every download. If you do, use at most a throwaway account, never your main account.
  - A **quality badge** next to the Queue button shows the best available download resolution, audio codec, duration, and LRCLIB lyrics availability — so you can evaluate video quality even when the embedded browser cannot play certain codecs. When a conversion downloads a lower resolution, mostly for the download limits (as last saved), the badge names it, e.g. "2160p AV1 (downloads 1080p)". When you save other limits, the badge of the video shown changes with them.
- **Settings Panel** — All CLI parameters available as form controls: Whisper model, language, post-processing options, experimental features, LLM lyric correction, and more. The **Output** card also holds the limits of a video download: **Download Rate Limit**, **Max Video Resolution** and **Max Video Frame Rate** (see [below](#full-quality-video-downloads-po-token)).
- **Conversion Queue** — Real-time color-coded log output with stage detection (Separating Vocals → Transcribing → Pitching → …), elapsed timer, and cancel support. After conversion, each song shows an **info line** with:
  - **Language badge** — detected language code with color-coded background: green = synced lyrics (best quality), orange = plain lyrics or fallback, red = transcribed only
  - **Lyrics source** — "Synced lyrics", "Plain lyrics", or "Transcribed"
  - **Info button** — view the settings used for this conversion
  - **Folder button** — open the output folder in your system file manager (hover to see the path)
  - **Re-queue button** — re-queue the song with different settings (opens per-song settings dialog; useful for correcting wrong language detection)
- **Retry** — A failed or cancelled song stays in the list: **↻** lets it wait again, in its place and with its per-song settings, and **Start All** converts it (a running queue converts it too). To do this for all failed and cancelled songs at once, e.g. after **Cancel All**, use **Retry Failed and Cancelled** in the menu button (**☰**) next to **Clear**.
- **Warnings & errors only** — The switch below the log shows only its warnings and errors (the red and orange lines), also those printed before it was switched on, and each Python traceback whole, with the message of its exception. Switched off, the log shows all lines again, also those printed in the meantime.
  - A log that follows the newest lines goes on following them.
  - In a log scrolled up, the line at the top stays at the top (switched on: the first warning or error after it), so that a warning you scrolled to is shown among the lines around it when you switch off.
  - Switched back without scrolling, the log is where it was.
- **Queue kept between sessions** — The queue is saved while you work and comes back the next time you start the GUI, also after an update. It never starts by itself: press **Start All**.
  - Waiting songs, the song that was running and songs stopped with **Cancel All** come back as waiting songs. Failed songs come back marked as failed: **↻** lets one wait again, and **×** removes it from the list. Finished songs are left out.
  - The menu button (**☰**) next to **Clear** also has **Export Queue…**, which saves the songs that are not finished to a file, and **Import Queue…**, which adds the songs of such a file as waiting songs. A song that already waits in the queue with the same settings is skipped. Both open in the folder of the last export or import.
  - Per-song settings are kept, API keys and tokens never. An imported file may come from someone else, so it does not set per-song settings that name a program, folder, web address or model or belong to an online service, and takes the other settings only with values the per-song settings dialog offers. Such a file can switch some steps off, but not on: remote speech-to-text and the LLM correction (they send data to an online service with your API key and can cost money), the online lyrics lookup, and the steps that can use a model of your repository or a downloaded one. Your own settings apply to everything that is not taken.
  - The queue is stored in `~/.ultrasinger/queue.json`. A queue file is read up to its 1000th song. If the GUI cannot read the file, or has to leave songs or settings in it out, it first keeps a copy as `queue.json.<date>-<time>.bak`; a file it cannot read starts an empty queue. If even the copy fails, the GUI tells you and saves the queue only once the copy works: it tries again with every change and when it closes.
- **Note model** — **Manage...** in the Note Models card downloads and deletes a [third-party note model](#downloadable-note-model---note_model), after you agreed to its licence.
- **Preferences** — Default output folder, LLM/Groq API configuration, the video platform sign-in switch and cookie management.
- **Model training** — **Train...** next to the Segmentation Model setting trains a [segmentation model](#model-based-note-segmentation---segmentation_model) on your own song library: pick the library, a work folder and the model file and follow the progress; the finished model is set for your conversions automatically. **Train...** next to the Pitch Context Model setting opens a window of its own that trains a [pitch context model](#note-pitches-from-their-musical-context---pitch_context) from the data the segmentation training extracted to the work folder and sets it as Pitch Context Model. **Train...** next to the Singing Aligner Models setting trains a [word alignment model for singing](#word-alignment-for-singing---singing_aligner_model) in one language from the same work folder. One training runs at a time. **Train...** next to the Chart Confidence Model only explains how that model is trained (the app cannot make its training data; see [docs/chart-confidence.md](docs/chart-confidence.md)). All of them learn only from hand-made charts: charts that UltraSinger made are skipped, and a library with too few usable songs is refused (see [Which songs to train on](#which-songs-to-train-on)).

> **Note:** The GUI is a native desktop application (Qt). It requires a display and cannot run inside a Docker container. Use the [CLI](#run-cli) for containerized workflows.

#### Full-quality video downloads (PO token)

The video platform now delivers its player streams via **SABR**, where the media data and the required *Proof-of-Origin* (PO) token are sent in binary POST bodies that an embedded browser cannot read. Without a PO token, `yt-dlp` is limited to a reduced format set (typically 360p) or blocked with HTTP 403.

To restore full-quality downloads UltraSinger uses the maintained [`bgutil-ytdlp-pot-provider`](https://github.com/Brainicism/bgutil-ytdlp-pot-provider) yt-dlp plugin (installed by the install scripts via the `potoken` extra). The plugin fetches PO tokens from a small local **provider server**.

- **Node.js (default, no Docker):** if [Node.js](https://nodejs.org) 22 or newer is installed, the install scripts build the provider automatically into `.potoken/` and the **GUI starts it on launch and stops it on exit** — nothing else to do. If Node.js was missing during install, install it and re-run the install script. The console tab reports the provider status (`[PO-Token] …`). The provider is always built from one fixed release (the one that matches the plugin version in `uv.lock`, checked by its commit, with the exact dependency versions of its lockfile); `install/update` moves an existing provider to it. The plugin only works with a provider of its own major version, so the GUI never starts an outdated build (it tries to rebuild it, else the console tab says what to do) and reports a provider of another version that is already running.
- **Docker (fallback):** if no Node.js provider is set up but Docker is available, the GUI auto-starts the container `brainicism/bgutil-ytdlp-pot-provider` on port 4416 instead. It uses the version of the installed plugin and is reachable only from this computer. You can also run it yourself. Replace `<version>` with the plugin's version (`uv pip show bgutil-ytdlp-pot-provider`): the plugin refuses a provider of another major version.
  ```bash
  docker run -d --rm -p 127.0.0.1:4416:4416 brainicism/bgutil-ytdlp-pot-provider:<version>
  ```

Once a provider responds on `http://127.0.0.1:4416`, `yt-dlp` uses it transparently for every download (GUI and CLI). If no provider is available the app still works, but video downloads fall back to the limited formats.

A download that breaks off is retried up to 10 times, with pauses of 1, 2, 4 … 30 s in between (about 3 minutes in all); the console shows each retry and pause. The platform's servers sometimes refuse one format of a video for hours while its player still plays the video. When a format (or one fragment of a fragmented format) still does not come after the retries, the download starts again with the next best format (another video or another audio format, up to 3 times) instead of leaving a gap in the video; it never falls back to the audio alone. When the format came over IPv6, which some networks (often Wi-Fi) carry worse than IPv4, the same format is first tried once more over IPv4, from where it stopped, and the next formats come over IPv4 as well. An error of this computer, such as a file that cannot be written, ends the download at once.

Downloads are kept gentle by default: the video platform can slow down or block a connection that downloads a lot, and then also for watching videos on the other devices of the network. So a video comes at up to 2000 KiB/s (about 16 Mbit/s), in up to 1080p and 60 fps; the 4K video of a song can be over 100 MB. 1080p is up to 1920x1080, also for a wide video, or 1080x1920 for a portrait one. Resolution and frame rate are soft limits, so that no video fails for them: the best format at or below them is taken, else the smallest one above, and the frame rate picks among the formats of the resolution. Change them with `--download_rate_limit`, `--max_video_resolution` and `--max_video_fps` (0 for no limit), in the GUI with **Download Rate Limit**, **Max Video Resolution** and **Max Video Frame Rate** in the **Output** card of the settings.

Provider behaviour can be tuned in the GUI config (`~/.ultrasinger`): `potoken_auto_start` (check on launch), `potoken_auto_start_node` / `potoken_auto_start_docker` (allow the respective auto-launch), `potoken_base_url` (custom server URL). Save `config.json` as UTF-8. If the GUI cannot read it, it starts with the default settings and keeps a copy of the file as `config.json.<date>-<time>.bak`; a single setting with a wrong value falls back to its default (see the log).

## 🌐 Corporate proxy / firewall

UltraSinger works behind a corporate proxy. There is nothing UltraSinger-specific to configure — it honors the same environment variables every standard tool does.

**CLI:** set `HTTP_PROXY` / `HTTPS_PROXY` (and `NO_PROXY` for exceptions, e.g. internal hosts) in the environment before running UltraSinger. Any casing works (`http_proxy` / `HTTP_PROXY`).

**GUI:** the Settings tab has a **Network Proxy** card with a `Mode` selector:
- **System / environment (default)** — uses your OS proxy settings or the `HTTP_PROXY`/`HTTPS_PROXY` environment variables, unchanged.
- **Manual** — enter a proxy URL (used for both `http://` and `https://` traffic) and optional no-proxy exceptions (comma-separated hosts/domains).
- **No proxy** — ignores any proxy configured elsewhere, even if the OS/shell has one set.

> ⚠️ **PAC files are not supported by the conversion pipeline.** Automatic proxy configuration (a `.pac` script) is only understood by the embedded browser tab (Chromium handles it natively) — yt-dlp, downloads, and LLM/remote-STT calls in the conversion pipeline cannot evaluate a PAC file. If your network uses one, switch the Network Proxy card to **Manual** and enter the proxy host directly.

**TLS-intercepting proxies** (which re-sign HTTPS traffic with an internal CA) are supported automatically: UltraSinger uses [`truststore`](https://pypi.org/project/truststore/) to read certificates from the operating system's trust store instead of Python's bundled `certifi` bundle — no extra configuration needed, as long as your IT department has installed the CA in Windows/macOS/Linux.

**Installer:** if `auto_install.sh`/`auto_install.bat` detects an `HTTP_PROXY`/`HTTPS_PROXY` environment variable and `UV_SYSTEM_CERTS` isn't already set, it automatically sets `UV_SYSTEM_CERTS=1` before running the CUDA/CPU sub-script, so `uv sync`/`uv lock` trust the OS certificate store too (opt out with `UV_SYSTEM_CERTS=0`). If the install still fails (e.g. a proxy configured only via the Windows registry, with no environment variables set), set `HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY` and `UV_SYSTEM_CERTS=1` yourself and re-run. `git`/`npm` (used by the optional PO-token provider setup) honor the same variables.

**Provider behind an HTTP proxy:** older provider releases had an axios bug (missing `proxy: false`) that made the provider send absolute-form GETs to the proxy instead of CONNECT tunnels — enterprise proxies answer those with 502 and token generation fails even though the same URLs work via `curl`. The provider release the install scripts build includes the fix; `install/update` moves an older provider to it.

**DNS/content filters (AdGuard Home, Pi-hole, filtering proxies):** the PO-token provider must reach **three** hosts to generate tokens: `jnn-pa.googleapis.com` (BotGuard API), `www.youtube.com` (challenge), and `www.google.com` (the BotGuard interpreter script under `/js/th/…` — confirmed blocked by some corporate proxies with a 502). The symptom of any of these being blocked is a *running* provider whose token requests fail with HTTP 500, and yt-dlp warning `Error fetching PO Token from "bgutil:http" provider`. Verify each with `curl -x $HTTPS_PROXY -sI https://<host>/ | grep HTTP` (any HTTP status, including 404, means reachable; 502 or no output means blocked — whitelist that host in your filter/proxy). The server's own log is written to `.potoken/provider.log`; note that this log only exists when the app itself started the server — a provider left running from an earlier session logs to wherever it was started.

**Local PO-token provider:** the loopback connection to the local PO-token provider (`http://127.0.0.1:4416`) is automatically excluded from the proxy, so a corporate proxy never breaks full-quality downloads.

## 📖 How to use the App

_Not all options working now!_
```commandline
    UltraSinger.py [opt] [mode] [transcription] [pitcher] [extra]

    [opt]
    -h      This help text.
    -i      Ultrastar.txt
            audio/video like .mp3, .mp4, .wav, video platform link
    -o      Output folder

    [mode]
    ## if INPUT is audio ##
    default (Full Automatic Mode) - Creates all, depending on command line options
    --interactive - Interactive Mode. All options are asked at runtime for easier configuration

    # Single file creation selection is in progress, you currently getting all!
    (-u      Create ultrastar txt file) # In Progress
    (-m      Create midi file) # In Progress
    (-s      Create sheet file) # In Progress

    ## if INPUT is ultrastar.txt ##
    default  Creates all

    [separation]
    --separator           Vocal separation backend: demucs|audio_separator >> ((default) is audio_separator)
                          audio_separator runs deterministic Roformer-based models (same result every
                          run), Mel-Band-Roformer by default.
    --audio_separator_model  Model for audio-separator. Preset names or filenames from
                          https://github.com/nomadkaraoke/python-audio-separator >> ((default) is model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt)
    --demucs              Demucs model name htdemucs|htdemucs_ft|htdemucs_6s|hdemucs_mmi|mdx|mdx_extra|mdx_q|mdx_extra_q >> ((default) is htdemucs)

    [transcription]
    --transcriber           auto|qwen3|whisper >> ((default) is auto)
                            auto: Qwen3-ASR 1.7B on a GPU with at least 5 GB free, for the 30 languages
                            it knows, else Whisper; qwen3: the same, with a note when Whisper has to
                            take over; whisper: always Whisper. Qwen3-ASR recognizes sung lyrics better
                            and is downloaded once (about 4.4 GB).
    --whisper               Multilingual model > tiny|base|small|medium|large-v1|large-v2|large-v3  >> ((default) is large-v2)
                            English-only model > tiny.en|base.en|small.en|medium.en
                            Choosing a Whisper model chooses Whisper, unless --transcriber is given too.
    --whisper_align_model   Custom wav2vec2 forced-alignment model from HuggingFace
                            (e.g. --whisper_align_model gigant/romanian-wav2vec2)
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
    --keep_numbers          Numbers will be transcribed as numerics instead of as words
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
    --bpm                   Override auto-detected BPM with a manual value (e.g., --bpm 120)
    --octave                Shift all notes by N octaves after pitch detection (e.g., --octave 1 for up, --octave -1 for down)
    --disable_hyphenation   Disable word hyphenation: words are not split into syllables (also not on the
                            notes of a segmentation model). Hyphenation is enabled by default.
    --disable_separation    Disable track separation. Track separation is enabled by default.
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
    --disable_vocal_center  Disable vocal-centre octave correction. Enabled by default.
    --disable_quantization  Disable key quantization. Enabled by default, removes pitch slides and out-of-key notes.
    --syllable_split        Keep syllable-level note splits at pitch changes (experimental). Disabled by default.
    --vocal_gap_fill        Fill un-transcribed vocal gaps with placeholder notes (experimental). Disabled by default.
    --pitch_change_split    Split notes at pitch change boundaries within a syllable. Detects sustained pitch
                            changes (melismas, runs) and creates separate notes for each pitch region. Uses
                            vibrato-aware detection (region median comparison) to avoid false splits. Enabled
                            by default. A word-based note is also split where the singing clearly settles
                            on another pitch in the separated vocal (the clearest steps of
                            --vocal_runs_as_notes).
    --no_pitch_change_split Disable pitch-change splitting (revert to one note per word).
    --pitch_notes           Generate notes from pitch contour instead of word timing (experimental). Best for
                            melismatic songs with runs and slides. Notes are segmented by pitch stability, then
                            split at word boundaries so each word gets its own note. When lyrics lookup is active,
                            reference lyrics fill remaining placeholder notes. Disabled by default.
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
    --pitch_context_model   Path to a trained pitch context model (.npz). Train your own on the hand-made charts of
                            your UltraStar library with tools/train_pitch_context.py (see docs/pitch-context-model.md).
                            No model is shipped. Only used together with --pitch_context balanced or strong. Without
                            it, the model of the repository is used when one is set (--segmentation_model_repo).
    --pitch_context_model_repo  Repository of the pitch context model, as owner/repo[/path/model.npz] (default file
                            pitch_context.npz). Only needed when the model is not pitch_context.npz in the root
                            of the repository of --segmentation_model_repo.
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
    --repository_plugins    Download the folder plugins of the repository (--segmentation_model_repo) and load
                            the plugins in it (plugins/name.lyrics.py: a lyrics source). Plugins are programs
                            that run with your rights: only use this with a repository that you control.
                            Off by default.
    --disable_lyrics_lookup Disable LRCLIB lyrics lookup. Enabled by default, fetches verified reference
                            lyrics to correct Whisper transcription errors. No API key needed. When LRCLIB
                            has no lyrics of the song, far too few, only plain ones, or ones with few of the
                            transcribed words, the lyrics database of music.163.com is asked too.
    --lyrics_file           Your own lyrics of the song: a text file with plain lines or LRC lines with
                            times. Used instead of a lookup. Default: the file next to the input file under
                            its name (Song.mp3: Song.lrc, then Song.txt), if there is one.
    --lyrics_sources_dir    Folder of lyrics sources of your own (Python files with a find_lyrics function).
                            Default: lyrics_sources in the settings folder (~/.ultrasinger).
    --disable_reference_lyrics  Disable the reference-lyrics-first pipeline. When LRCLIB provides synced
                            (timestamped) lyrics, they are used with wav2vec2 forced alignment to obtain
                            precise word-level timing — dramatically improving lyrics coverage and timing
                            accuracy. Without synced lyrics (or when their alignment fails), plain lyrics
                            are aligned the same way, with line times from the transcription's words, then
                            a --remote_stt text. When disabled, or when none of them can be aligned, the
                            notes come from the transcription.
                            Enabled by default.
    --disable_synced_lyrics_check  Use the times of synced lyrics as they are. Enabled by default: the
                            song is transcribed too (also when synced lyrics were found), and its words
                            check the lines: a line sung far from its time moves there, and a sung part
                            the lyrics lack (incomplete lyrics) gets the transcribed words. Not with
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
    --refine_hit_ratio          Notes below this hit ratio are pitch-corrected (0.0-1.0) >> ((default) is 0.4)
    --refine_timing_threshold   Milliseconds threshold before correcting timing >> ((default) is 30)
    --ptakf_refit               (legacy) Explicitly enable the ptAKF chart refit (now the default)
    --disable_ptakf_refit       Disable the ptAKF chart refit (rebuilds note boundaries and pitches from
                                the game's own pitch detector; enabled by default)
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
    --llm_correct           Enable LLM-based lyric post-correction (disabled by default)
    --llm_api_base_url      LLM API base URL >> ((default) is https://api.openai.com/v1)
    --llm_api_key           LLM API key (or set LLM_API_KEY env var)
    --llm_model             LLM model name >> ((default) is gpt-4o-mini)
    --llm_no_retry          Disable automatic retry on rate limit (HTTP 429). Retry is enabled by default.
    --llm_retry_wait        Seconds to wait between retries >> ((default) is 60)
    --llm_retry_max         Maximum retries per text chunk >> ((default) is 3)

    [remote speech-to-text]
    --remote_stt                 Enable remote (cloud) speech-to-text (disabled by default): a service
                                  writes down the sung lyrics; not asked when synced lyrics align at
                                  the first attempt.
                                  The notes are always timed locally.
    --remote_stt_provider        gemini|openai-compatible >> ((default) is gemini)
                                  gemini: a hosted multimodal model transcribes the sung lyrics
                                  (text only, its lines placed by the words of the local
                                  transcription, which then still runs; its own API key)
                                  openai-compatible: an "/audio/transcriptions" endpoint that
                                  replaces the local transcription (useful without a capable GPU)
    --remote_stt_gemini_model    Model id for --remote_stt_provider gemini >> ((default) is gemini-flash-latest)
    --remote_stt_gemini_api_key  API key for --remote_stt_provider gemini, its own key (or set the
                                  ULTRASINGER_REMOTE_STT_GEMINI_API_KEY env var)
    --remote_stt_api_base_url    OpenAI-compatible API base URL >> ((default) is
                                  https://api.groq.com/openai/v1)
    --remote_stt_api_key         API key (or set ULTRASINGER_REMOTE_STT_API_KEY env var)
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
    --disable_karaoke       Disable creation of karaoke txt file. Karaoke is enabled by default.
    --create_audio_chunks   Enable creation of audio chunks. Disabled by default.
    --disable_midi          Disable MIDI file creation. MIDI is created by default.
    --no_metadata_tags      Skip writing ID3/Vorbis tags (title/artist/year/genre/cover) to output
                            audio. Tags are written by default.
    --keep_audio_in_video   Keep full audio (vocals+instrumental) in the output video. Disabled by default.
    --write_settings_info   Write ultrasinger_parameter.info with all settings and scores to output dir.
    --plot                  Enable creation of plots. Disabled by default.
    --keep_cache            Keep the cache folder (intermediate files) in the song folder. Removed by default.
    --cache_folder          Folder for the cache folders of the conversions, never the song folder
                            >> ((default) is %LOCALAPPDATA%\UltraSinger\cache, on Linux/macOS ~/.cache/ultrasinger/cache)

    [denoise]
    --denoise_nr            Noise reduction in dB (0.01-97). Lower preserves more vocal detail. >> ((default) is 20)
    --denoise_nf            Noise floor in dB (-80 to -20) >> ((default) is -80)
    --disable_denoise_track_noise  Disable adaptive noise floor tracking >> ((default) tracking is enabled)

    [yt-dlp / metadata]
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
    --video_url             Video URL for metadata lookup when -i is a local file.
                            When -i is a video URL, UltraSinger extracts artist/title
                            directly from the video platform. When -i is a local file,
                            UltraSinger parses the filename ("Artist - Title.ext") and
                            searches MusicBrainz for metadata and cover art. This works
                            well when the filename is descriptive but fails for generic
                            names like "video.avi".
                            --video_url provides a fallback: the audio is loaded from the
                            local file (-i), but artist/title are fetched from the video
                            URL instead of relying on the filename (the cover comes from
                            the lookup by them).
                            The GUI uses this automatically when downloading via the
                            embedded browser (pre-downloaded audio + video platform metadata).
                            Not needed when -i is already a video URL.
                            (--youtube_url is accepted as a deprecated alias.)
    --yt_po_token           GVS Proof-of-Origin token for yt-dlp (web.gvs). Without it the
                            video platform limits downloads to a reduced format set or blocks
                            them (HTTP 403). The GUI captures this token automatically from its
                            embedded browser while a video plays and passes it through (with the
                            cookies only while signing in is allowed), restoring full-quality
                            downloads. For manual CLI
                            use see yt-dlp's PO token guide
                            (https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide).
                            Can also be given as ULTRASINGER_YT_PO_TOKEN environment
                            variable, which keeps it out of the process list.

    [device]
    --force_cpu             Force all steps to be processed on CPU.
    --force_whisper_cpu     Only the transcription will be forced to cpu (so Whisper transcribes:
                            Qwen3-ASR needs the GPU)

    [paths]
    --musescore_path        Path to MuseScore executable
    --ffmpeg                Path to ffmpeg and ffprobe executable
```

For standard use, you only need to use [opt]. All other options are optional.

### 🎶 Input

### Mode
default (Full Automatic Mode) - Creates all, depending on command line options
--interactive - Interactive Mode. All options are asked at runtime for easier configuration
```commandline
--interactive
```
#### Audio / Video (full automatic)

##### Local file

```commandline
-i "input/music.mp3"
```

##### Video URL

```commandline
-i https://www.youtube.com/watch?v=YwNs1Z0qRY0
```

Note that if you run into a yt-dlp error such as `Sign in to confirm you’re not a bot. This helps protect our community` ([yt-dlp issue](https://github.com/yt-dlp/yt-dlp/issues/10128)): the platform usually asks this after many downloads from one connection. Wait a while (some hours) before you download more, or use another network. Downloads do not need an account.

`--cookiefile` passes the cookies of a signed-in browser to yt-dlp, for experts:

* generate a cookies.txt file with [yt-dlp](https://github.com/yt-dlp/yt-dlp/wiki/Installation) `yt-dlp --cookies cookies.txt --cookies-from-browser firefox`
* then pass the cookies.txt to UltraSinger `--cookiefile cookies.txt`

Downloads with an account's cookies can get that account restricted or locked by the platform: use at most a throwaway account, never your main account.

#### UltraStar (re-pitch)

This re-pitches the notes of an UltraStar txt file from its audio and writes the chart with the new pitches into a new song folder, as `Artist - Title.txt`. Normal and golden notes get new pitches; freestyle and rap notes keep theirs. Like a converted song, the new chart gets a [game score](#-ultrastar-score-calculation). The cover, background and video files the chart names are copied along; when the cover is missing, a cover found online is saved and written into the new chart.

Older hand-made charts are read as well: in CP1252 or in the encoding their `#ENCODING` tag names, and with relative beats (`#RELATIVE:YES`). The new file is always written in UTF-8 and with absolute beats.

```commandline
-i "input/ultrastar.txt"
```

#### Song folder

Each song gets a folder of its own in the output folder, named `Artist - Title` (`Artist - Title (1)` ... if that folder exists), and its files are named alike. When the download of a song from the video platform fails, its new folder is removed again, so that the next try does not leave `(1)`, `(2)` ... folders of partial downloads behind; a folder that holds other files stays. A name longer than 60 characters is shortened and ends with a short code made from the full name, so the paths of the song's files and of its cache folder stay within the Windows path length limit.

### 🗣 Transcriber

By default (`--transcriber auto`) the lyrics are transcribed by **Qwen3-ASR** when a GPU with enough free memory is available and the song is in one of its languages, otherwise by **Whisper**. `--transcriber qwen3` asks for Qwen3-ASR (with a note when Whisper has to take over), `--transcriber whisper` or a Whisper model (`--whisper large-v2`) for Whisper.

A word of the transcription that holds nothing to sing is no note, as in lyrics (see *Reading the lines* under [Reference-Lyrics-First Pipeline](#-reference-lyrics-first-pipeline)): Whisper writes a music note (`♪`) for an instrumental part, which is left out, as are dashes; closing punctuation that stands alone, like the `?` after a space in French, joins the word before it. This also holds for a transcription reused from the cache.

#### Qwen3-ASR

Qwen3-ASR 1.7B is an audio language model that is trained on singing as well. On 100 separated vocal tracks with hand-made charts it made 26.9 % word errors with the song's language given (27.7 % when it found the language itself), against 30.0 % for Whisper large-v2, mostly because it invents fewer words.

- It needs a GPU with at least 5 GB of free memory; with less, without a GPU, or with `--force_whisper_cpu`, Whisper transcribes. The variants that would fit less memory were less accurate than Whisper on the same tracks (the 0.6B model 31.9 %, the 1.7B model quantized to 4 bit 33.4 %), so they are not used.
- The vocal track is transcribed in pieces of about half a minute, cut at quiet points (given a whole song at once, the model leaves out repeated parts). The language comes from `--language`, else from a quick detection when that is sure, else the model finds it; the word timings come from the same forced alignment as Whisper's text.
- It knows 30 languages, among them English, German, French, Spanish, Italian, Portuguese, Dutch, Swedish, Danish, Finnish, Polish, Czech, Russian, Chinese, Japanese and Korean; for a song in another language (for example Norwegian or Ukrainian), Whisper transcribes.
- When Qwen3-ASR fails (for example when the first download of the model fails), Whisper transcribes, with a note.
- The model (about 4.4 GB) is downloaded on the first use.

```commandline
-i XYZ --transcriber qwen3
```

#### Whisper

Keep in mind that while a larger model is more accurate, it also takes longer to transcribe.

For the first test run, use the `tiny`, to be accurate use the `large-v2` model.

```commandline
-i XYZ --whisper large-v2
```

##### Whisper languages

Currently provided default language models are `en, fr, de, es, it, ja, zh, nl, uk, pt`.
If the language is not in this list, you need to find a phoneme-based ASR model from
[🤗 huggingface model hub](https://huggingface.co). It will download automatically.

Example for romanian:
```commandline
-i XYZ --whisper_align_model "gigant/romanian-wav2vec2"
```

##### Word alignment for singing (`--singing_aligner_model`)

The word times come from an alignment model that was trained on speech. Sung words are held and slurred, and it misplaces some of them. A model that was trained further on singing places them better: on 100 benchmark songs (72 in English, 14 in German) that it was not trained on, 88 % instead of 85 % of the words start within 0.1 s of the hand-made chart, and half as many are more than a second off. 69 songs got better by more than half a point, 8 got worse.

No model is shipped. Train one per language on your own song library (English, German, French, Spanish or Italian; only English and German are measured) with `tools/train_singing_aligner.py` or in the GUI, see [docs/singing-aligner.md](docs/singing-aligner.md). Name the folder that holds the files, or put them into the root of the [model repository](#model-based-note-segmentation---segmentation_model):

```commandline
-i XYZ --singing_aligner_model D:\Models
```

It is used by default when there is a model for the language of the song; otherwise the default model aligns the words as before. Switch it off with `--disable_singing_aligner`. GUI: Settings → Transcription → "Singing Aligner".

Without `--language`, Whisper finds the language of the song before it transcribes, in the first 30 s of the vocal track. An instrumental intro is near silence there, and for that Whisper may name a rare language (Norwegian Nynorsk for three songs in English, on a benchmark of 100 vocal tracks). So when the language found is not one of the languages listed above, it is detected again in the first 30 s of singing, and the song is transcribed in the language found there; on the benchmark, this gave English for the three songs and changed no other song.

#### ✍️ Hyphenation

Is on by default. Can also be deactivated if hyphenation does not produce
anything useful. Note that the word is simply split,
without paying attention to whether the separated word really
starts at the place or is heard. With a
[segmentation model](#model-based-note-segmentation---segmentation_model), the syllables are placed
on the notes the model hears, and a word on several notes shows the syllables it is spoken with.
To disable (all words stay whole, with or without a model):

```commandline
-i XYZ --disable_hyphenation
```

### 👂 Pitcher

UltraSinger supports two pitch detection backends:

- **SwiftF0** (default): ONNX-based, CPU-only, fast and lightweight.
  Detects pitch frequencies between 46.875 Hz (G1) and 2093.75 Hz (C7).
  UltraSinger uses 60 Hz and 400 Hz as detection range.

- **FCPE** (`--pitcher fcpe`): GPU-accelerated via [torchfcpe](https://github.com/CNChTu/FCPE).
  Produces more stable pitch contours with fewer outlier jumps (40-50% fewer pitch jumps >5 ST in benchmarks).
  Better for difficult vocals (metal, screamo, harsh vocals).
  Best performance on CUDA, falls back to CPU if unavailable.

```commandline
-i XYZ --pitcher fcpe
```

### 👄 Separation

The vocals are separated from the audio before they are passed to the models. If problems occur with this,
you have the option to disable this function; in which case the original audio file is used instead.

```commandline
-i XYZ --disable_separation
```

### 🎵 Key Quantization

By default, UltraSinger quantizes all detected notes to the detected musical key of the song. This helps to:
* Remove pitch slides and vocal transitions between notes
* Correct out-of-key notes from pitch detection errors

If you want to keep the raw pitch detection without quantization:

```commandline
-i XYZ --disable_quantization
```

For most songs, quantization produces better results.

### 🥁 BPM Override

UltraSinger automatically detects the BPM of the song. If the auto-detection gives an incorrect result, you can manually override it with the `--bpm` option. The value must be a positive number.

```commandline
-i XYZ --bpm 120
```

This skips the automatic BPM detection and uses the provided value instead. Decimal values are also supported. You can find the correct BPM for most songs on sites like [songbpm.com](https://songbpm.com/) or in the song's metadata.

### 🎵 Octave Shift

UltraSinger includes automatic octave correction, but in rare cases the pitch detector may consistently detect the wrong octave for an entire song. If all notes sound correct in relative pitch but are shifted by one or more octaves, use the `--octave` option to manually correct them.

```commandline
-i XYZ --octave 1
```

The value is an integer: positive values shift up, negative values shift down. For example, `--octave 1` shifts all notes up by one octave, `--octave -1` shifts down. The shift is applied after automatic octave correction, so it acts as a final override.

#### Isolated octave-spike snap (`--octave_snap`, GUI: Settings → Post-Processing → "Octave Spike Snap")

Separately from a whole-song shift, the pitch tracker occasionally lifts or drops a *single* note by an octave while its neighbours stay put — a lone note that jumps up and back down, jarring to sing and read. `--octave_snap` folds only those clear, isolated spikes back onto the melody: it acts on a note that sticks out above or below both of its immediate neighbours, sits in a stable local context, and is about an octave away. Genuine leaps, gradual movement and legitimately wide-range songs are left untouched, and because octave is scoring-irrelevant (the game folds octaves) it never changes the game score. It is a display/singability polish and does **not** fix a whole passage that is consistently an octave off (that is a separate, harder pitch-tracking problem). Disabled by default.

#### Octave consistency (`--octave_consistency` / `--disable_octave_consistency`, GUI: Settings → Post-Processing → "Octave Consistency")

The stronger octave repair: pitch trackers scatter individual notes *and short runs* into the wrong octave — measured against professional reference charts, generated charts contained about **10× as many jarring octave-size jumps** between adjacent notes (507 vs 47 across 8 songs), which makes passages extremely confusing to sing. `--octave_consistency` keeps every note's pitch class and re-chooses only its octave via dynamic programming over the whole song, balancing melodic smoothness against fidelity to what the tracker detected. The balance is self-limiting: short wrong-octave scatter (roughly 1–3 notes) is folded onto the melody line, while a genuine octave passage of about five notes or more is cheaper to keep — so real octave jumps and wide-range songs survive (validated on the same 8 reference songs: jumps dropped to professional-chart level while octave-sensitive pitch agreement with the references stayed within 1 percentage point). The game score is unaffected because scoring folds octaves. The octave outlier pass before it moves whole phrases (notes joined by small steps) instead of every single note that is an octave or more away from the middle of the song — which pulled a correctly sung run into the low or high end of a wide-range song, or a head-voice note of a singer who sings mostly low, an octave up or down — and only a phrase whose move turns the jump into or out of it into a small step. A single note needs a jump of at least 10 semitones there, so a high note reached by a sixth and left again keeps its octave. A word-based note far from its neighbours goes to the octave nearest the middle of the song, unless that octave is more than 7 semitones from the neighbours: then to the one nearest them, so a note read two octaves too high in a high phrase goes down one octave, not two. By default `--octave_consistency` is applied to the notes of a [segmentation model](#model-based-note-segmentation---segmentation_model) only: for them the outlier pass also compares a note only with the notes up to the next rest, so a part sung an octave higher or lower after a rest keeps its octave; this pass then removes the scattered wrong-octave notes. Measured on 99 benchmark songs: jumps of 10+ semitones that the reference chart does not have went down from 1.16 to 0.36 per 100 notes, while the share of notes in the same octave as the reference stayed within 0.2 points. `--octave_consistency` (GUI: "All notes") applies the pass to word-based notes as well, and `--disable_octave_consistency` (GUI: "Off") to no notes at all — it can flatten a sung leap of a note or two. A note of the segmentation model whose pitch two tracks agree on (the pitch track of the stem its pitch comes from held confident pitch in most of it, and the second stem measured it within a semitone, in the same octave) keeps its octave where the singing says so: the outlier pass does not move it, a phrase of mostly such notes is not moved toward the middle of the song, and the consistency pass moves it only for a much smoother melody. On 100 benchmark songs the notes in the octave of the reference rose from 93.9 % to 94.8 % (53 songs up, 15 down; the worst by 5.2 points, a phrase both tracks hear an octave from where the reference writes it), and jumps of 10 semitones or more went from 0.7 % to 1.4 % of the neighbouring notes (the reference charts: 1.1 %). The notes of a held tone keep one octave: notes that follow each other without a rest and were measured at most 2 semitones apart (one tone, or a step within it) all get the same move from where they were measured. The passes choose the octave note by note and phrase by phrase, and sometimes left a long note an octave below the short notes that carry its tone on. On the same 100 songs, 36 such pairs of notes in 21 songs were an octave apart and none is now; the notes in the octave of the reference went from 94.88 % to 94.93 % (10 songs up, 4 down). Keeping every note less than two octaves from where it was measured was tried as well and is not done: it cost 0.16 points of them (9 songs up, 20 down).

### Sheet Music

For Sheet Music generation you need to have `MuseScore` installed on your system.
Or provide the path to the `MuseScore` executable.

```commandline
-i XYZ --musescore_path "C:/Program Files/MuseScore 4/bin/MuseScore4.exe"
```

### Format Version

This defines the format version of the UltraStar.txt file. For more info see [Official UltraStar format specification](https://usdx.eu/format/).

You can choose between different format versions. The default is `1.2.0`.
* `0.3.0` is the first format version. Use this if you have an old UltraStar program and problems with the newer format.
* `1.0.0` should be supported by the most UltraStar programs. Use this if you have problems with the newest format version
* `1.1.0` is the current format version.
* `1.2.0` is the upcoming format version. It is not finished yet.
* `2.0.0` is the next format version. It is not finished yet.

```commandline
-i XYZ --format_version 1.2.0
```

### Line Break Timing

`--linebreak_timing` (GUI: **Line Break Timing**) sets when the view changes from a line to the next one. Which words make up a line does not change.

- `yass` (default), as the YASS editor does it: in a pause of 2 s or more, the sung line stays 1 s after its last note (2 s from a pause of 4 s on), so you can still see how well you hit its notes. In shorter pauses the next line appears 2 to 4 beats before it starts, or 10 beats after the line when the pause is longer than 16 beats.
- `usdx`, as the UltraStar Deluxe editor does it: 2 beats after the line (1 beat in a pause of 2 beats, at the next line's start in shorter pauses).
- `after_last_note`: right after the line's last note, so the next line is shown as early as possible.

Whatever the timing, a line of one or two words that would be on screen for less than a second (a short call like "Oh" between two lines) joins the neighbouring line it is sung closer to, or the other one when the joined line would get longer than 45 characters. Professional charts have short lines too, but at the places where such a line is joined, they mostly have no line break at all.

```commandline
-i XYZ --linebreak_timing after_last_note
```

### Line Splitting

Lines of found lyrics (and of the text of remote speech-to-text) are lines of a lyrics sheet: hand-made charts split them further, mostly where the singer takes a breath. On 100 songs with hand-made reference charts, a line of the references was about 1.6 s long, one of the lyrics about 2.5 s, and the charts had three lines for every four of the references. So the lines are split, by default:

- after a word followed by a pause of 0.25 s or more (a word boundary with a pause of 0.3 to 0.5 s starts a line of the references in about 70 % of the cases, one without a pause in about 25 %);
- a line longer than 3 s at its best place: the longest pause, a pause counting less the further it is off the middle of the line.

No piece is shorter than 0.4 s, a piece of one or two words is on screen for at least a second (shorter ones would be joined again, see above; a pause a line was split at is never joined again, also when a line longer than 45 characters is cut further), and each piece is split again the same way. Lines with the same words (a repeated chorus line of at least three words) are then split alike, as most of them were, so they look the same each time (a piece of such a line may then be 0.2 s short, and a pause may stay unsplit when most of the repeats are not split there); without this, about one in three of them was split differently somewhere. The lines that the pauses make when no lyrics were found are split the same way.

On the 100 songs, the share of the line starts of the references with a line start of the chart within 0.25 s rose from 59 % to 74 % with found lyrics (within 0.5 s: from 64 % to 82 %; of the line starts of the chart, 78 % instead of 88 % are within 0.5 s of one of the references), and the charts had about as many lines as the references; without lyrics, from 65 % to 70 %. The notes do not change. Turn it off with `--disable_line_splitting` (GUI: Settings → "Line Splitting").

### Cache Folder

While a song is converted, its intermediate files (separated vocals and instrumental, denoised and mono audio, transcription and pitch data; several hundred MB) are kept in a cache folder of their own, outside the song folder. A song folder in a folder that a file-sync client watches thus does not get these files uploaded while the conversion still uses them.

- The cache folders are made in `%LOCALAPPDATA%\UltraSinger\cache` on Windows and in `~/.cache/ultrasinger/cache` on Linux and macOS. The log names the folder of each conversion.
- When the conversion is done, its cache folder is deleted. With `--keep_cache` (GUI: **Keep Cache**) it is moved into the song folder as `cache` instead (`cache (1)` ... if the song folder has one already).
- `--cache_folder <folder>` (GUI: **Cache Folder**) makes the cache folders somewhere else, for example on a drive with more free space. Choose a local folder that no file-sync client watches.
- A conversion that is cancelled or crashes leaves its cache folder behind. Such folders are removed by a later conversion once nothing in them has changed for a day. Only folders that UltraSinger made are removed: their name ends with `.ultrasinger` and they contain a `.ultrasinger-cache` marker file (a kept cache has none).

```commandline
-i XYZ --cache_folder D:\UltraSinger\cache
```

### Settings Info File

When enabled, UltraSinger writes a `ultrasinger_parameter.info` file to the output directory containing all conversion settings and a detailed pipeline trace. The `[Pipeline]` section shows exactly how the song was processed:

- Which pipeline was used (Reference-Lyrics-First vs standard transcription)
- How the language was determined (manual / video platform metadata / Whisper fast-detect / full transcription)
- Whether the transcriber received an explicit language hint or used auto-detect
- Language correction history (if fast-detect was wrong and the full transcription corrected it)
- Whether the reference pipeline (synced or plain lyrics, or the remote text) was recovered after language correction
- LRCLIB lyrics availability (synced / plain / none)
- LLM correction results and score breakdown
- Whether a segmentation model was set and actually applied (`--segmentation_model`)
- Whether the pitch context step ran and how many note pitches it moved (`--pitch_context`)
- What the second opinion on the note pitches changed, and the credits of the downloadable note model when it was used (`--note_model`)

```commandline
-i XYZ --write_settings_info
```

### 🎤 Reference-Lyrics-First Pipeline

When LRCLIB provides **synced (timestamped) lyrics** for a song, UltraSinger uses them with wav2vec2 forced alignment instead of relying on Whisper transcription. This dramatically improves lyrics accuracy and timing:

- **100% lyrics coverage** — every word from the verified reference lyrics is included
- **Precise word-level timing** — wav2vec2 CTC alignment snaps words to the actual audio
- **~2 minutes faster** — the expensive Whisper transcription step is skipped entirely
- **Automatic language detection** — language is resolved in this order:
  1. `--language` CLI flag (highest priority, manual override)
  2. Video platform metadata (yt-dlp extracts the video's language automatically; not used with remote speech-to-text of the OpenAI-compatible provider, `--remote_stt --remote_stt_provider openai-compatible`, which replaces the local transcription)
  3. Whisper tiny fast-detect (~2-3 seconds)
  4. Full transcription, when the pipeline falls back to it: its detection then replaces 2. and 3.

The pipeline is **enabled by default** and falls back to the standard transcription (Qwen3-ASR or Whisper, see [Transcriber](#-transcriber)) when LRCLIB has no lyrics for the song or they cannot be aligned. Use `--disable_reference_lyrics` to force the transcription path.

**Note lengths:** The alignment often stretches a word over the pause after it, so each word is cut to the part where the pitch tracker hears singing, and a long word is split where the singing pauses. A head voice, a breathy line or a quiet ad-lib often has a pitch confidence of only 0.5–0.9, so it counts as sung from a confidence of 0.5; with the stricter 0.9 used before, such words were cut to a few frames. On 100 benchmark songs with professional reference charts, the share of the reference notes the generated notes cover went from 74.2 % to 79.3 %, and the agreement with the reference rose in 91 of the 100 songs.

**Naming the song:** The song folder, its files and the chart's `#ARTIST` and `#TITLE` are named after the song database (MusicBrainz), which also gives the year, the genres and the cover; a song it does not know keeps the artist and title it was looked up with (from the video or the file name). A live recording keeps a `(Live)` mark, and a cover keeps the cover mark of the video title or the file name (`Title (Somebody Vocal Cover)`, `Title [Cover by Somebody]`, `Title (Cover)`), whether the song database knows the song or not: someone else sings it, and its notes are not those of the song. Both get the video's thumbnail as their cover, and the cover from the song database only when there is no thumbnail. The requests name UltraSinger, its version and a random id of the installation (`UltraSinger/<version>+<id>`, 8 hex digits, kept in the file `instance_id` in the settings folder), as the song database asks of programs; the id tells installations apart and says nothing about the user. The song database answers at most one request per second from one address. All UltraSinger processes on the computer (the GUI with its quality badge, every conversion and every training run) take turns for their requests to it and to its cover archive, at most one request per 1.1 s together; the turn is kept in the file `song_database_turn.lock` in the settings folder (`~/.ultrasinger`). When that file cannot be used (or its lock stays taken for 30 s), the process keeps its own pace, says so once and tries the file again after a minute.

When the song database is busy or rate-limits (HTTP 503, and other server errors such as 500, 502, 504 or 429), the request is tried again every 15 s, for up to 20 minutes per song (at most about 80 tries, far below the one request per second that the song database allows): such errors pass, but can take many minutes, and each try has about the same chance however long the song has waited. For a video whose name a conversion found before (see below; a name that only the quality badge of an earlier version found does not count, since it has no year and no genres), the request is tried for up to 1 minute only, and the remembered name is taken when there is still no answer; so is the cover search for an UltraStar txt without a cover, whose chart is already named. A `Retry-After` of the server makes a pause longer (up to 300 s). The console names the error ("HTTP 503 (busy / rate limited)") and shows each pause, with the number of the next try and the time into the song's lookup at which it is made ("try 10 at 2:15 of up to 20 min"). The cover archive gets 2 s and then 4 s pauses, for up to 15 s for the whole cover search: a song without a cover gets the video's thumbnail. When there is no answer at all (a dropped connection, a silent server), a request that fails at once is tried again after 2, 4, 8, 16 and 32 s; one that fails slowly was already tried again by the client library, and then nothing more is asked. Once a request is given up, the other requests for the song are tried once only, and such failed requests may take at most 90 s per song. When it still gets no answer, the conversion warns "the song could not be looked up" and the song is named as given; for a video, the name that the song database gave the same video before (in a conversion or in the GUI) is taken instead, with its year and genres. These names are kept by video (its site and id) in `song_names.json` in the settings folder, for the last 5000 videos looked up.

**A song is looked up once:** A lookup that got all it asks for (the name, the year, the genres and which releases to ask for the cover, every request answered) is kept with the search it made (artist, title and length of the video), and for 24 hours a lookup of the same video with the same search takes it as it is: the song database is not asked again, only the cover archive for the cover. The GUI looks a video's song up as soon as the video is shown, in the background and with all a conversion needs; its quality badge waits up to 15 s for the song's name only (else it names the song as found before, or as given), while the lookup goes on for as long as a busy song database takes. So a conversion of a video whose song the GUI found less than a day before (also after a restart, or of a queue saved and loaded again) asks the song database nothing. When the song database answers that it does not know the song, that is kept for 24 hours as well: a lookup of the same video with the same search names the song as given and does not ask again; after a day it asks again, since songs are added to the song database all the time. A song database that does not answer, or a lookup that was stopped, says nothing about the song: that is not kept. One UltraSinger process at a time looks up the song of a video: a conversion that starts while the GUI still looks it up waits for the GUI's answer and takes it (for up to about 26 minutes, longer than any lookup takes; then it looks the song up itself; the locks are files in `song_lookups` in the settings folder; the system frees one when its process ends, however it ends). A lookup of the GUI stops before its next request only when the browser shows another video or a page without one, the video was not queued, and the song is not named yet; a lookup still running when the GUI is closed ends with it, and the conversion then looks the song up itself.

A video title "Title - Artist" without artist and track metadata on the artist's own channel (named exactly after the part after the dash, apart from case, spaces and the additions that channel names often carry, and not after the part before it or one of its artists; a one-word channel name in capitals only, as curators use, needs that part in capitals as well) is read as artist "Artist" and title "Title", for the lookup and for a song named as given.

**Finding the lyrics:** UltraSinger searches LRCLIB by artist and title. Titles taken from a video often carry additions like `(Official Video)`, `- US Version`, `- Live Performance`, `[HD]` or `feat. …`; when nothing is found with them, the search is repeated without them. Other parts of a title, like `(Part 2)`, are kept, since they can tell two songs apart. When still nothing is found and the title has a description of the video after a dash (`Title - Singer Name live in the studio`: at least three words, without a part or volume number and without another dash, which would rather make a medley), the search is repeated with the title before the dash. A part number may be written in many ways: `Title - I`, `Title, Part I`, `Title (Pt. 1)` and `Title Part One` all name the same part, and a title that ends with one is also searched on LRCLIB without it, to find that part under another name. Last, LRCLIB is searched with the title before the dash whatever follows it (`Title - Chapter 2`), but then only a version at most 5 s off the length of the audio is taken: `Title - Part 2` can be another song than `Title`, of another length. The song database is searched the same way. A found song is only used when its artist and its title match (also in the other order, for video titles that name the song first). When LRCLIB has several versions of the song (album, single, live), the one closest in length to the audio is taken, since versions of a different length often differ in their lyrics too. Of the versions about as close as that one (up to 5 s further off), one with synced lyrics is preferred. Apart from that last search, the length never rules a version out: when none has the length of the audio, the closest one is still used.

**Covers and stripped-down recordings:** A cover has the lyrics of the song it covers. A title ends with a cover mark in brackets when the part ends with "cover" or "cover version" or says who the cover is by (`Title (Somebody Cover)`, `Title [Cover by Somebody]`, `Title (Somebody Vocal Cover)`, `Title (Acoustic Cover Version by Somebody)`, `Title (Cover)`). An entry listed under that very title always comes first, since it can be a song of its own (`Title (Take Cover)`); when it is listed as instrumental (a piano cover has no singing), the song stays instrumental. Only when nothing is listed under that title (searched with the additions to it like `(Official Video)`, and without them), the song itself counts as a find: listed under the artist of the title or under the one the mark names, since such titles are written both ways (the artist of the song with the covering one in the mark, or the other way round). Words that only tell the kind of the cover name nobody (`(Piano Cover)`, `(Female Vocal Cover)`, `(Metal Cover)`, `(Japanese Cover)`, `(Full Band Cover)`), and nothing is searched under such a name. When nothing is found with the title of the cover, the lyrics are searched for the title without the mark, by both artists. Each lyrics database applies these rules to its own answers: the lyrics of the covered song that LRCLIB has are taken without asking the second database for the cover's own title. A find may carry a cover mark of its own (`Title (Somebody Vocal Cover)`; one that names a third artist is another cover and is not taken) or name one of the two artists before the title (`Artist - Title`). Of these, the one closest in length to the audio wins, as above, and lyrics of a clearly different length still count as those of another recording. A title that ends with `(Stripped)` or `- Stripped` is searched without that mark when nothing is found with it. A title without such a mark is matched as before: lyrics listed as `Title (Somebody Cover)` are not taken for `Title`.

**Look-alike letters:** Some lyrics are written with Cyrillic or Greek letters in place of the Latin letters they look like (a Cyrillic letter for the `o` in `love`). The text reads the same, but it matches no transcribed word, its language is not recognised, and the letters would end up in the chart. In found lyrics these letters are replaced by the Latin ones in every word that also has Latin letters. A word made of look-alikes only can be a word of either script; it is replaced only in a Latin text written with look-alikes: at least three of its words mix Latin letters with look-alikes, and at most 20 % of its letters are then not Latin. One or two mixed words are slips of a keyboard layout (among 429 lyrics looked at, 4 had two of them, the ones written with look-alikes 353 among 410 words): a short Russian or Greek word in an English text then stays as it is. A text in Cyrillic or Greek script stays as it is: when more than 10 % of its Cyrillic and Greek letters are no look-alikes (in Russian, Ukrainian, Bulgarian or Greek text a third and more are none), nothing is changed.

**A second lyrics database:** When LRCLIB has no lyrics of the song (and does not know it as instrumental), far too few for the length of the audio (fewer than 20 words per minute: some songs there have a few lines of each chorus only, for the whole song), or only plain ones, the lyrics database of the music service at music.163.com is searched as well, by artist and title (and again without the additions to the title, and without a cover or stripped mark). It has synced lyrics of many songs; only a version whose artist and title match is taken, the one closest in length to the audio, and its credit lines (writers, producers, players) are left out. Its lyrics are used when LRCLIB has none, and instead of far too few only when they have at least 1.5 times their words and are of a recording of about the length of the audio. Instead of plain lyrics, only its synced lyrics are used, when they are the same text and of the same recording: they have at least 75 % of the words of the plain ones (in a sure pair, see below), and their version is not much longer or shorter than the audio (than the version of the plain lyrics, when the length of the audio is not known) and at most 5 s further off its length than the plain ones (as among the versions on LRCLIB, plain lyrics of the length of the audio beat synced ones of another version). When the version closest in length does not fit, the next ones are looked at. Of 30 songs that both databases have, its text had at least 78 % of the words of LRCLIB's in all but one (median: 95 %), the text of another song never more than 6 %. The console and the settings info file name where the lyrics come from. Its synced lyrics are checked and aligned like those of LRCLIB.

It is also asked when the lyrics of LRCLIB have few of the words a transcription hears (another song under the same name, a few lines of the song only): of a transcription of at least 30 words, fewer than 40 % in a sure pair with a word of the lyrics (two words in a row that both have). Its lyrics then replace them when they have at least 25 percentage points more of these words; a transcription that misheard the song has few words of any lyrics, and the lyrics of LRCLIB are kept. In place of plain lyrics, the text of its lyrics is taken (placed by the words of the transcription). Lyrics in languages written without spaces are not compared. On a benchmark of 89 songs, the lyrics of the song had at least half of the transcribed words in all but a few songs (median: 86 %), the lyrics of another song in the same language never more than 8 %. The transcription runs for this anyway: it checks the times of synced lyrics and places the lines of plain ones (synced lyrics are not compared with --disable_synced_lyrics_check or with remote speech-to-text of the OpenAI-compatible provider, as they are not checked then; with the default provider `gemini` the transcription runs and compares them, unless the check is turned off). The settings info file names both shares ("Lyrics heard").

**Lyrics in another language are ignored:** LRCLIB sometimes returns another language version of a song (e.g. the English lyrics of a song sung in German). UltraSinger identifies the language of the found lyrics text and ignores them when it clearly differs from a reliably known sung language — set with `--language`, detected by the full transcription, or detected by the fast detection with at least 80 % confidence. Video platform metadata alone does not count, since it reflects upload settings and is often a default. When the language comes from the metadata or from a less certain detection, the lyrics are kept (and used for the alignment) and a note suggests setting `--language`.

**Auto-recovery from wrong language detection:** If the fast language detection (Whisper tiny, ~2-3s) misidentifies the language (e.g. "cy" instead of "en"), the reference pipeline may fail because no alignment model exists for that language. In this case, UltraSinger automatically runs the full transcription, which detects the correct language, then **retries the reference pipeline** with the corrected language — recovering to full synced-lyrics quality without user intervention. Plain lyrics are aligned again in the corrected language too, now with the words of the transcription to place their lines, and so is the text of remote speech-to-text, from the answer it already gave: the audio is not sent again.

**Reading the lines:** A line with several times (`[00:12.00][01:30.00] ...`, a repeated chorus) is sung at each of them. Word times of enhanced LRC (`<00:12.50>`), ID tags like `[ar:...]`, section labels at the start of a line, like `[Chorus]` or `[Verse 2]`, lines that are only a label, like `(Chorus)`, `Chorus:`, `Chorus` or `Chorus x2`, also between symbols (`=== Chorus ===`, `# Verse 2`, `** Bridge **`), also numbered or in German, Spanish or Italian (`1. Strophe`, `Coro`; but not `Break`, which may be shouted), repeat marks like `(x2)`, also inside a label (`[Refrain (2x)]`), an `x2` at the end of a line and a line that is only `x2` or `Repeat chorus` are not sung and are left out. Other words in brackets, like `(oh yeah)` or `[oh yeah]`, are backing vocals and become freestyle notes. Punctuation or a symbol standing alone between the words is no note of its own: closing punctuation joins the word before it (`Hello , world` is sung as `Hello, world`), dashes and music notes (`-`, `♪`) are left out, and symbols that are sung as words (`&`, `+`, `%`) stay.

**Placing the lines:** The words are placed with wav2vec2 forced alignment over the whole vocal track, and the LRC times of the lines check the result. Four alignments are made: with the model run over the whole song or over 30-s pieces, each with two ways of ending the path after the last word. The one with the most lines at their LRC times is used. A line that lands in a poor place moves to a clearly better place near its LRC time, and lines at the end that the recording does not have (lyrics of a longer version) are left out. On a benchmark of 89 songs, the share of words that start more than 1 s off went from 6.5 % to 4.9 %. When the free GPU memory does not hold the run over the whole song at once (about 2 GB for each 100 s of audio with the English model; it is measured on 40 s of the song first), or the memory runs out, the 30-s pieces are used alone. On Windows such a run would not run out of memory but go on in the shared system memory, many times slower and taking the memory from the rest of the system.

**Checking synced lyrics by a transcription:** Synced lyrics on LRCLIB are made by hand and can be wrong: a line at the wrong time, a chorus written where the singer sings something else, or only part of the song (some songs have only the chorus, at times that do not fit). The forced alignment puts every word somewhere, also onto whatever is sung there instead. So the song is also transcribed (Qwen3-ASR or Whisper, see [Transcriber](#-transcriber); this takes about half a minute on a GPU, several minutes on the CPU), and its words check the lines. A line is confirmed where the transcription heard two of its words in a row; with at least 5 confirmed lines, their median offset to the LRC times is the common offset. A confirmed line more than 5 s off its LRC time (after this offset) moves to where it is sung when at least two of its own words are in such pairs (a lone word heard by chance, such as an "I" right before a line that begins with "I", once moved a correct line 8 s; on 96 benchmark songs this took the words more than 1 s off from 3.4 % to 3.2 %), and a line without such words that then stands out of order is spread anew between the confirmed lines around it. Passages of the transcription that the lyrics do not have are sung with the transcribed words, as for plain lyrics (below), and lines whose time falls into such a passage and that it does not have are left out. Lines that are not sung where the alignment puts them are handled by two more rules, for synced and for plain lyrics (see *Lines that are not sung there* below). On the benchmark (89 songs), the share of words that start more than 1 s off went from 4.9 % to 4.4 % (more than 3 s off: from 3.1 % to 2.5 %); 11 songs got better, 3 worse (by at most 1.5 points). With fewer confirmed lines (another language than the transcriber's, a song the transcription hears badly), the lyrics keep their own times. The settings info file tells what the check changed. Turn it off with `--disable_synced_lyrics_check` (GUI: Settings → "Check Synced Lyrics") to save the time of the transcription; with remote speech-to-text of the OpenAI-compatible provider (`--remote_stt --remote_stt_provider openai-compatible`) it does not run (it does with the default provider `gemini`, see below).

**Plain lyrics** from LRCLIB (without timestamps) make the notes when no synced lyrics were found or the synced ones could not be aligned. Their lines are read as above, and each one becomes a line of the chart (split further where the singer pauses, see [Line Splitting](#line-splitting)). The words of the transcription give the lines their times: a line starts where the transcription heard the first of its words (counted back by the words before it in the line), and lines without a heard word are spread between the others by their number of words. When at least half of the lines (and at least 8) get a time this way, the lines are placed as synced lyrics are. Otherwise all lines are placed on one path over the whole vocal track; that is also the case when the transcription was skipped for synced lyrics found before it (and did not run to check them). With remote speech-to-text of the OpenAI-compatible provider (`--remote_stt --remote_stt_provider openai-compatible`), which replaces the transcription, the words the remote service heard give the lines their times in the same way; the hosted model (`--remote_stt_provider gemini`, the default) gives no word times, so the transcription runs and its words place the lines. On the benchmark, with the LRC lines without their times as plain lyrics, the share of words that start more than 1 s off went from 6.5 % to 4.8 % with the words of a local transcription, and to 5.0 % with those of remote speech-to-text. The settings info file (`--write_settings_info`) tells which way the lines were placed. Only when the plain lyrics cannot be aligned either do the words come from remote speech-to-text (`--remote_stt`) or the transcription. When the transcription runs, the plain lyrics also **post-correct** its words by comparing them against the verified lyrics text, improving recall by ~5 percentage points.

**Lines that are not sung there:** The forced alignment places every line it is given. Lyrics often have lines that the recording does not have at that place: the lyrics of the studio version for a live recording, a chorus written out more often than it is sung, a part that is sung twice and written once. Such a line is squeezed into the few frames left between its neighbours (four words on two notes), put onto whatever is sung there instead, or its few words are stretched over it (five words over half a minute), and what is sung gets the wrong text. With the words of a transcription (the one that checks synced lyrics, or the one that places plain lyrics), these rules follow the alignment:

- *A line that is not heard is left out.* The words of a line that are heard are those the transcription has, in the same order, from a second before the line to a second after it. Of synced lyrics, a line of which no word is heard is left out only when it was squeezed in: at least two words at more than 6 words per second (a fast line that is sung, such as rap, is heard and stays). Its LRC time places a slower line that the transcriber missed. On 91 benchmark songs with hand-made charts, 2 of the 294 words of such squeezed lines stood within 1 s of where the chart has them (of the lines at 4 to 6 words per second: 24 of 151 words, and of all lines without a heard word 31 %, so these stay); 60 lines in 13 songs were left out. The lines of plain lyrics have no times of their own (they get them from the transcribed words), so nothing but the path places a line that is not heard: it is left out at any pace, and so is a line of five or more words of which only one is heard (a common word is heard somewhere in a long line by chance). In the two benchmark songs with such lines, 4 of their 224 words stood within 1 s of the chart (of the words of the other lines in the three benchmark songs with plain lyrics: 75 %), and leaving them out took the words at a wrong place from 382 to 161, while 226 of the 227 at the right place stayed. The other lines are placed again without the squeezed lines, which took their frames from them (the other lines that are left out leave them where they are), and the notes there stay as notes without lyrics (with a [segmentation model](#model-based-note-segmentation---segmentation_model)).
- *A stretched word ends where something else is heard.* Where a word takes more than 2 s (up to the next word of its line) and the transcription heard three or more words in a row there that are none of the line's words, the word ends where they start, and a word that starts among them is left out. When at least 60 % of these heard words are words of the lyrics as they follow each other there (a part of the lyrics sung once more than written), they are sung with the transcribed words, as the passages without lyrics are; anything else that was heard gets no words (the transcription shows that the stretched word is not what is sung there, not reliably what is), and its notes stay without lyrics (with a [segmentation model](#model-based-note-segmentation---segmentation_model); without one, no notes are charted there). On the 91 songs this ended 26 words in 15 songs; 39 words were sung from the transcription, 33 of them within 1 s of the same word in the hand-made chart (with the words of every such passage: 64 of 152).

Over the whole conversion of 100 benchmark songs, the words that start more than 1 s from the same word of the hand-made chart went from 3.4 % to 2.9 % (fewer in 12 songs, more in none), and the word starts within 0.1 s of it from 84.6 % to 85.1 % (13 songs up, 1 down). 60 squeezed lines in 13 songs and 56 lines of plain lyrics in 2 songs were left out, and 23 words in 11 songs ended early. As notes without lyrics are not scored, 0.4 points less of the reference notes' time is charted with scored notes (in the two songs with plain lyrics, where about half of the lines were not heard, 20.6 and 6.6 points less).

Both need a transcription that could check the lyrics (at least 5 confirmed lines of synced lyrics; plain lyrics placed line by line), and words to compare (not in Japanese and Chinese, where every character is aligned as a word). `--disable_synced_lyrics_check` turns them off for synced lyrics only: plain lyrics placed line by line still use the words that place them. With remote speech-to-text of the OpenAI-compatible provider these are the words the remote service heard: they place the lines and can leave out a line that is not heard, but they time no word of the chart: no stretched word ends at them, and the passages without lyrics are only sung with the transcribed words when these come from the local transcription.

**Words sung on a held vowel:** A singer often changes the word on a held note: "your" for a moment, then "eyes" held for seconds on the same vowel. The alignment listens for the letters of the words and keeps such a note with the first word, so the next word starts only at its end. After the lyrics are placed, a phoneme recognizer (wav2vec2, many languages) aligns the sounds of the words of each line, as eSpeak NG spells them, accepting vowels that a singer colors differently. A word whose sounds clearly start at least 0.25 s earlier, inside the word before, starts there: the notes of the word before from that time on become its notes. On 100 benchmark songs with hand-made charts in five languages, 202 of the 233 word starts it moved came closer to the reference chart, and the share of them within 0.25 s of it went from 24 % to 87 %; over whole songs, the median share of word starts within 0.1 s of the reference rose from 83.2 % to 84.6 % (61 songs better, 4 worse). It needs the separated vocal and downloads the phoneme model (about 1.3 GB) on first use; languages without phonemes are left as they are. Turn it off with `--disable_phoneme_word_starts` (GUI: Settings → "Phoneme Word Starts").

**Word starts the transcription heard:** The alignment puts every word of the lyrics somewhere along one path of their letters, and on a held note the letters fit about as well anywhere, so a word often starts late there. The transcription that checks the lyrics hears each word by itself, and the notes of a [segmentation model](#model-based-note-segmentation---segmentation_model) tell where a sound begins. Where the alignment starts a word at a time at which no note of the model begins, and the transcription heard the same word start 0.1 to 3 seconds from there at a time at which one does, the word starts there, and the lyrics placement puts it onto that note. A word with a note at both starts stays where the alignment put it: there the alignment is right about as often as the transcription. On 100 songs with hand-made reference charts about one word in ninety starts elsewhere with it, and the share of words that start within 100 ms of the reference rises by 0.4 points (it rises in 40 songs and falls a little in 5); songs with many vocal runs gain the most (+0.5, none of them loses). It needs a segmentation model, found lyrics and the words of the transcription (there are none when the transcription is skipped: with `--remote_stt --remote_stt_provider openai-compatible` (not with the default provider `gemini`), or with `--disable_synced_lyrics_check` for synced lyrics that were found before it). Turn it off with `--disable_heard_word_starts` (GUI: Settings → "Heard Word Starts").

**The first word of a line:** In drawn-out singing the alignment often stretches the first word of a line back over the held end of the line before, so the word shows on the note that still holds the last word of that line. The first word of a line now starts at most 0.5 s before the line's time in the synced lyrics (after their common offset): a line that starts earlier is aligned again from there on, within its own end, and kept there unless its letters then fit the singing clearly worse. On 96 benchmark songs the share of the aligned words more than 1 s off fell from 3.9 % to 3.4 %, that of the first words of lines more than 0.5 s early from 8.2 % to 4.4 %, and the words within 0.1 s of the reference rose from 77.8 % to 78.3 % (46 songs up, 13 down, the worst by 4.5 points). Placing all repeats of a line alike (the pattern of word starts that the audio of all repeats fits best laid onto each of them) was tried as well and measured about the same as without, so it is not done.

The GUI's quality badge shows LRCLIB lyrics availability (✅ Synced lyrics / ⚠️ Plain lyrics only / 📝 No lyrics) so you can see at a glance whether the reference-lyrics-first pipeline will be used. It searches as a conversion of the video does: with the artist and title that the conversion takes from the video and looks up in the song database, and with the length of the video.

### Title Note

To convert the same song several times with different settings and tell the charts apart in the game's song selection, or to note details of a live performance, add a **title note**: a short text that is put after the title, with one space between.

```commandline
-i "Artist - Title.mp3" --title_note "[confidence on]"
```

makes the folder `Artist - Title [confidence on]` with the files `Artist - Title [confidence on].txt`, `.mp3`, ` [CO].jpg` and so on, and the chart's header `#TITLE:Title [confidence on]` (also for a link). The re-pitch of an UltraStar txt puts the note into the folder name, the name of the new txt and its `#TITLE`; the audio and the other files keep the names the chart refers to. For an UltraStar txt input the chart's title is kept as it is and gets the note once ("Song (Live)" with the note "(Live)" becomes "Song (Live) (Live)"); when converting an earlier output again, clear or change the note, or it is added a second time. A long name is shortened before the note, so the note stays whole; a note takes at most 30 characters of the folder and file names (the folder name has at most 60), a longer one is cut there; `#TITLE` keeps the whole note. Nothing else changes: the song database and cover lookup, the lyrics lookups and your lyrics sources, the second lyrics database and the LLM correction all get the title without the note (remote speech-to-text gets no title), and so do the metadata tags written into the audio files and the sheet music. Line breaks in the note are removed. The settings info file has a line `Title note:`.

- **In the GUI:** the settings of a song in the queue (the gear on its row) have the field **Title Note** at the top. It belongs to that song only (a note in the global settings is never used), and a saved queue file keeps it.

### Your Own Lyrics

For a song that no lyrics database knows, or one whose found lyrics are wrong, give UltraSinger the lyrics yourself. They are used instead of a lookup: nothing is searched, and what you give is taken as the lyrics of the song (also when the audio is taken for another language).

The lyrics are a text file, plain lines or LRC lines with times:

```
[00:12.40] first line of the song
[00:16.90] second line of it
```

Lines with times are used like found synced lyrics (the times are checked against the singing, see above), plain lines like found plain lyrics (their lines are placed by the transcription). The text is read as UTF-8, else in the Western European encoding of Windows. Section labels (`[Chorus]`), repeat marks and backing vocals in brackets are read as in found lyrics; the ID tags of an LRC file (`[ar:Artist]`) are no lyrics. The re-pitch of an UltraStar txt keeps the lyrics of its chart and uses no lyrics file.

- **Next to the audio file:** a file under the name of the input file is used on its own: `Song.lrc` (first) or `Song.txt` next to `Song.mp3`. A `.txt` file has to look like lyrics (at least four lines, none longer than 300 characters); an UltraStar chart of that name is no lyrics file and is left alone.
- **On the command line:** `--lyrics_file path/to/lyrics.txt`, also for a link. A file that cannot be used (missing, empty, an UltraStar chart) ends the conversion with an error, since no other lyrics are looked up in its place.
- **In the GUI:** the settings of a song in the queue (the gear on its row) have the field **Own Lyrics**: paste the lyrics, or load a file. They belong to that song only, and a saved queue file keeps them.

```commandline
-i "Song.mp3" --lyrics_file "lyrics of the song.lrc"
```

### Lyrics Sources of Your Own

Lyrics can also come from a source of your own: a collection of lyrics on your disk, or a service you have access to. A lyrics source is a small Python file in the folder `lyrics_sources` of the settings folder (`~/.ultrasinger/lyrics_sources`; GUI: Settings → **Lyrics Sources** → Open Folder; another folder with `--lyrics_sources_dir`). Each `*.py` file there (not those that start with `_`) is one source:

```python
NAME = "My lyrics collection"     # shown where found lyrics are reported (default: the file name)
BEFORE_DATABASES = False          # True: asked before the lyrics databases

def find_lyrics(artist, title, duration):
    """artist and title of the song, the length of its audio in seconds (None when unknown)."""
    path = f"D:/Lyrics/{artist} - {title}.lrc"
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()    # plain lines, or LRC lines with times
    except OSError:
        return None               # no lyrics of this song
```

`find_lyrics` returns the lyrics as text, `None`, or a dict `{"lyrics": text, "artist": ..., "title": ..., "duration": seconds}` when the source knows whose lyrics they are and how long that version is: lyrics of a song with another name are not taken, and the length tells lyrics of another recording.

- By default a source is asked for what the lyrics databases do not have: for lyrics when they have none, and for synced lyrics when they have only plain ones (then only synced lyrics of the same text are taken, as from the second lyrics database). With `BEFORE_DATABASES = True` it is asked first, and the databases only when it has nothing.
- Its lyrics are treated like found ones: checked against the language of the singing, their times against the transcription.
- A source that fails, or takes longer than 20 seconds to load or to answer, is reported and left out for the rest of the conversion, which goes on.
- No source is asked while the lyrics lookup is off (`--disable_lyrics_lookup`).

A file can also be named `<name>.lyrics.py`, as a lyrics source is named in a repository; the source is then called `<name>`.

**Lyrics sources from your repository:** to use the same sources on several computers, put them into the folder `plugins` of your [model repository](#model-based-note-segmentation---segmentation_model) as `plugins/<name>.lyrics.py` and switch the plugins on (`--repository_plugins`, GUI: "Repository Plugins"; off by default). Several lyrics sources can lie there side by side. They are asked along with the local ones, all in the order of their names. A local file of the same name (`<name>.py` or `<name>.lyrics.py`) is used in the place of the one of the repository, and a name that starts with `_` switches a source off — a local `_<name>.py` also the one of the repository.

**A lyrics source is a program that runs with your rights.** Only put files into that folder that you wrote or trust, and only switch the plugins on for a repository that you control. UltraSinger only ever loads sources from the folder you name and from the plugins folder of the repository you name, never from the folder of a song or a download.

### Freestyle Detection

On by default; `--disable_freestyle_detection` (GUI: Settings → "Freestyle Detection") turns it off.

Notes that are sung without a pitch become freestyle notes: screams, growls and other harsh vocals, shouted and whispered lines. A freestyle note shows its word and is not scored. There is no pitch in it that a singer could hit or a game could score: the pitch detection finds none, so such a note would be charted on an arbitrary pitch, and a passage of them as a zigzag nobody can sing. A run of freestyle notes is charted on one pitch instead, that of the last sung note before it.

A note counts as sung when, in the separated vocal, most of its loud frames have a pitch: the pitch detection is sure of one there, or partials stand clearly out of the spectrum. The second is for harmonies and choirs — several voices at once leave the pitch detection unsure which one to follow, but every voice keeps its partials, while a scream is noise shaped by the mouth. Harsh vocals that carry a pitch (a scream on a note, a distorted voice) therefore keep their notes. The notes are judged together in their order, each most likely of the kind of its neighbours: a short or unclear note within singing stays a sung note, one within a scream becomes freestyle with it, and the notes of one syllable are always of one kind. A passage without a pitch is at least a second long: a note or two among sung ones are far more often a quick, breathy or half-spoken syllable of a sung line than a scream, and stay sung notes (this halves the notes that hand-made charts have with a pitch and that become freestyle; in songs with harsh vocals 6 % fewer notes do).

On 100 songs with hand-made charts, 0.9 % of the notes that are charted with a pitch there became freestyle, most of them in two songs with shouted choruses; in more than half of the songs none did. On an annotated set of metal vocals (two hours from 57 songs), seven tenths of the screamed stretches were judged to be without a pitch, and 3 % of the cleanly sung ones — nearly all of those in a few songs with large choirs, which the pitch detection cannot follow and whose partials blur. In songs with harsh vocals, up to four fifths of the notes become freestyle.

Freestyle notes also come from words in brackets in the lyrics (backing vocals) and from a [segmentation model](#model-based-note-segmentation---segmentation_model); those stay freestyle notes, and next to notes without a pitch they are charted on one height with them. The detection needs the separated vocal. The pitch refinement does not re-pitch freestyle notes, and they do not count in the score the GAP is searched with.

```commandline
-i XYZ --disable_freestyle_detection
```

**As rap notes instead (`--unpitched_as_rap`, GUI: "Pitch-less Notes as Rap"; off by default):** the notes the detection finds to be sung without a pitch become rap notes (`R`) instead of freestyle notes. The games score a rap note by rhythm only: any sound at the right time counts, the pitch is ignored, so a screamed or rapped passage earns points for being there on time (a game that does not know rap notes treats them as freestyle notes). Only the notes the detection decides on become rap notes: backing vocals in brackets and the freestyle notes of a segmentation model stay freestyle notes and are never scored, and so does the rest of their syllables. The passes after the detection leave rap notes as they leave freestyle notes: they are neither re-pitched nor split, and they do not become golden notes; the score the GAP is searched with counts them by rhythm, as the games do. Only with the freestyle detection on.

```commandline
-i XYZ --unpitched_as_rap
```

The options of the earlier detection (`--detect_freestyle` and the `--freestyle_...` thresholds) are still accepted and do nothing.

### 🧪 Experimental Features

These features are experimental and disabled by default. They may change or be removed in future versions.

#### Library Triage Tool

`tools/library_triage.py` scans a song library and moves broken songs (or, optionally, ones that score badly against their own extracted vocals) into a separate directory. It defaults to a safe dry run that changes nothing. Because it **moves files on disk**, read the full documentation before using it:

* 📄 **[Library Triage Tool documentation](docs/library-triage.md)**

#### Chart Benchmark Tool

`tools/chart_benchmark.py` converts a reproducible sample of songs from your own UltraStar library and measures how close the generated charts come to the existing hand-made charts (note timing, length, pitch, which passages are charted at all and whether the lyrics sit under the right notes), including game-like piano-roll images. Use it to check whether a pipeline change actually improves the charts — the game score alone cannot tell. All data stays in a work directory outside the repository:

* 📄 **[Chart Benchmark Tool documentation](docs/chart-benchmark.md)**

#### Chart Review Tool

`tools/chart_review.py` lays the chart of a converted song over its separated vocal, so a chart can be looked at without singing it and without a hand-made chart to compare with. It writes pages with the spectrogram of the vocal, its pitch track and the notes, and below each stretch the same as a piano roll (the sung pitch in semitones against the notes, with the lyrics): sung passages show as stacked lines with a calm pitch track, harsh vocals as a cloud without either, a vocal run as steps the notes follow or do not. A report (`review.md`) lists every line of the chart with how much of its notes is sung with a sure pitch and how much of that is on the notes, and names the lines that stand out: scored notes that are sung without a pitch, notes beside the sung pitch, sung pitches without a note of their own, singing between the notes.

```commandline
python tools/chart_review.py "path/to/Artist - Title" path/to/review_folder
python tools/chart_review.py chart.txt review_folder --vocals vocals.wav --from 60 --to 120
```

It needs the separated vocal that UltraSinger writes next to the chart (the file of the `#VOCALS` tag), or one given with `--vocals`.

#### LLM Lyric Correction (`--llm_correct`)

Post-corrects WhisperX transcription using an OpenAI-compatible LLM API. The LLM sees sentence-level context and fixes misheard or misspelled words while preserving all timing data. If the API is unreachable or returns an error, the original lyrics are kept unchanged (fail-open). It corrects the words of the local transcription, so it does not run when that is skipped (synced lyrics found before it, or remote speech-to-text of the OpenAI-compatible provider).

Related flags:
* `--llm_api_base_url` -- Base URL of the API (default: `https://api.openai.com/v1`)
* `--llm_api_key` -- API key (can also be set via `LLM_API_KEY` environment variable)
* `--llm_model` -- Model name (default: `gpt-4o-mini`)
* `--llm_no_retry` -- Disable automatic retry on rate limit errors (retry is enabled by default)
* `--llm_retry_wait` -- Seconds to wait between retries (default: `60`)
* `--llm_retry_max` -- Maximum retries per text chunk (default: `3`)

When using free-tier APIs like Groq, you may encounter HTTP 429 (Too Many Requests) errors during peak usage.
By default, UltraSinger automatically waits and retries. The retry status is logged to the console and recorded
in the `ultrasinger_parameter.info` file (if `--write_settings_info` is enabled).

**Model recommendations based on benchmark testing:**

| Scenario | Provider | Model | Notes |
|----------|----------|-------|-------|
| Best quality | Groq | `qwen/qwen3-32b` | 99% accuracy, 0 degradations |
| Fastest | Groq | `meta-llama/llama-4-scout-17b-16e-instruct` | 96% accuracy, 0.2s latency |
| Safe choice | Groq | `llama-3.3-70b-versatile` | 90% accuracy, 0 degradations |
| Default | OpenAI | `gpt-4o-mini` | Good quality, pay-per-use |
| Local (Ollama) | Ollama | >=32B models recommended | ⚠️ 8B models may degrade lyrics |

**Cost:** Groq offers a free plan (no credit card required) that is sufficient for typical UltraSinger usage.
A typical song requires ~5 API requests and ~700 tokens. With the free plan limits for `qwen/qwen3-32b`
(1,000 requests/day, 500K tokens/day as of March 2026), you can process **~200 songs per day** at no cost.
Paid plans are only needed for bulk processing well beyond that. See
[Groq rate limits](https://console.groq.com/docs/rate-limits) for current limits.

```bash
# With Groq (free plan available, recommended)
UltraSinger.py -i song.mp3 --llm_correct \
  --llm_api_base_url https://api.groq.com/openai/v1 \
  --llm_api_key gsk_xxx \
  --llm_model qwen/qwen3-32b

# With OpenAI
UltraSinger.py -i song.mp3 --llm_correct --llm_api_key sk-xxx

# With local Ollama (>=32B model recommended)
UltraSinger.py -i song.mp3 --llm_correct \
  --llm_api_base_url http://localhost:11434/v1 \
  --llm_api_key ollama \
  --llm_model qwen2.5:32b

# API key via environment variable
export LLM_API_KEY=gsk_xxx
UltraSinger.py -i song.mp3 --llm_correct --llm_api_base_url https://api.groq.com/openai/v1
```

#### Remote Speech-to-Text (`--remote_stt`)

A service on the internet writes down the sung lyrics. It is **off by default**. When synced lyrics (found or your own) align at the first attempt, it is not asked and no audio is sent. Otherwise the separated vocal track (the whole song when the vocals are not separated) is sent: by the hosted multimodal model only when no found lyrics could be aligned, by the OpenAI-compatible endpoint whenever synced lyrics do not align at the first attempt, also when plain lyrics then make the notes (its words place their lines). Synced lyrics that align only later (after the local transcription corrected the song's language) still make the notes, but the audio may already have been sent then. There are two kinds of provider:

* **The hosted multimodal model** (`--remote_stt_provider gemini`, **the default**): best results in our tests, see [below](#hosted-multimodal-model). To use it, switch remote speech-to-text on and give its API key (an API key for the provider's Generative Language API): `--remote_stt --remote_stt_gemini_api_key <key>`, or the environment variable `ULTRASINGER_REMOTE_STT_GEMINI_API_KEY`.
* **An OpenAI-compatible endpoint** (`--remote_stt_provider openai-compatible`), described first below: it replaces the local transcription, for computers without a capable GPU.

In the GUI: Settings → **Remote Speech-to-Text**. The hosted multimodal model is preselected, so switching it on and entering the API Key is enough; the **?** at the top right of the card explains the providers and our measurements. A saved choice of provider stays as it is. A run with remote speech-to-text on but without a key for the chosen provider says which key is missing and goes on with the local transcription. On the command line, `--remote_stt` without `--remote_stt_provider`, without a key of the hosted model but with one of the OpenAI-compatible endpoint (`--remote_stt_api_key` or `ULTRASINGER_REMOTE_STT_API_KEY`) keeps using that endpoint, as before the default changed, and says so at the start; name the provider to choose explicitly.

**The OpenAI-compatible endpoint** sends the song's audio to an external OpenAI-compatible speech-to-text API (e.g. a hosted Whisper endpoint) instead of running local Whisper transcription. This is meant for machines without a capable GPU, where local Whisper large-v2 can take several minutes per song.

**Text and rough times; the notes are timed locally.** The remote service supplies the transcript *text* and, when it returns them, the rough times of its words and segments. The notes never take these times: the words are placed afterward by the same local wav2vec2 CTC forced-alignment model the reference-lyrics-first pipeline already uses for LRCLIB plain-text lyrics. This matters because prior testing (see the Groq API evaluation in project history) showed remote Whisper timestamps are roughly 3x worse than local wav2vec2 alignment. The remote times only tell that alignment where each line is sung: each remote segment becomes a line, and the remote words give the lines their times as the words of a local transcription give them to plain lyrics (see *Plain lyrics* above) — the lines of the remote text, and those of LRCLIB plain lyrics. On the benchmark of 89 songs, the share of words that start more than 1 s off went from 5.5 % to 3.7 % for the remote text, and from 6.5 % to 5.0 % for plain lyrics. A service that does not return times is asked for the text alone, which is then placed on one path over the whole song.

**Where it fits in the lyrics-source order:**
1. LRCLIB synced lyrics (unchanged, highest priority)
2. LRCLIB plain lyrics + local alignment, their lines placed by the remote words
3. **Remote STT text + local alignment** (only if enabled and no LRCLIB lyrics were found or could be aligned)
4. Local transcription, Qwen3-ASR or Whisper (default fallback, and still the default when remote STT is disabled)

With this provider, the local transcription is skipped: it only runs when none of the sources above could be aligned. The remote service is asked once per song, when synced lyrics did not make the notes at the first attempt (also when synced lyrics were found but could not be aligned); when synced lyrics align at the first attempt, no audio is sent. Synced lyrics that align only later (after the local transcription corrected the language) still make the notes, but the audio was sent before.

Any remote STT failure (network error, timeout, auth error, oversized file, empty response) fails open to the local transcription — a conversion never aborts because of it.

**Privacy note:** enabling this sends the song's audio to a third-party service. Only enable it if you accept your audio leaving your machine, and review the provider's data-retention policy.

**Cost/size note:** the audio is uploaded as 16 kHz mono FLAC (about 1 MB per minute of song). Most OpenAI-compatible providers cap uploads around 25 MB; UltraSinger checks the file size before uploading and falls back to local Whisper if it's too large rather than attempting to chunk it.

Related flags:
* `--remote_stt_provider` -- `gemini` (default) or `openai-compatible`; the flags below up to the model are those of `openai-compatible`
* `--remote_stt_api_base_url` -- Base URL of the API (default: `https://api.groq.com/openai/v1`)
* `--remote_stt_api_key` -- API key (can also be set via `ULTRASINGER_REMOTE_STT_API_KEY` environment variable)
* `--remote_stt_model` -- Model name (default: `whisper-large-v3`)
* `--remote_stt_no_retry` -- Disable automatic retry on rate limit errors (HTTP 429; with the hosted multimodal model also 503) (retry is enabled by default)
* `--remote_stt_retry_wait` -- Seconds to wait between retries (default: `60`)
* `--remote_stt_retry_max` -- Maximum retries (default: `3`)

When using free-tier APIs like Groq, you may encounter HTTP 429 (Too Many Requests) errors during peak usage.
By default, UltraSinger automatically waits and retries — honoring the `Retry-After` response header when the
provider sends one, otherwise waiting `--remote_stt_retry_wait` seconds. This is especially useful for GPU-less
users who would otherwise want to skip a multi-minute local Whisper fallback. The retry status is logged to the
console and recorded in the `ultrasinger_parameter.info` file (if `--write_settings_info` is enabled).

```bash
# With a hosted Whisper endpoint (the reference provider, whisper-large-v3)
UltraSinger.py -i song.mp3 --remote_stt --remote_stt_provider openai-compatible \
  --remote_stt_api_base_url https://api.groq.com/openai/v1 \
  --remote_stt_api_key gsk_xxx \
  --remote_stt_model whisper-large-v3

# API key via environment variable
export ULTRASINGER_REMOTE_STT_API_KEY=gsk_xxx
UltraSinger.py -i song.mp3 --remote_stt --remote_stt_provider openai-compatible
```

<a id="hosted-multimodal-model"></a>

**The hosted multimodal model (`--remote_stt_provider gemini`, the default).** Instead of an OpenAI-compatible endpoint, the vocals can go to a hosted multimodal model (Generative Language API, model `--remote_stt_gemini_model`, default `gemini-flash-latest`), which is asked for the sung lyrics verbatim, one sung line per line (lines that are only a section label, a description or an instrument, such as `[Verse 1]`, `(Chorus x2)` or `(Guitar solo)`, are dropped; sung backing vocals in parentheses stay). On 100 benchmark songs (vocal stems, word error rate against the lyrics of hand-made charts) it heard the lyrics clearly better than the local transcriber: 21.3 % against 26.9 % pooled, 12.6 % against 31.3 % for German songs. On the chart benchmark of 100 songs with the lyrics lookup off, the lyrics agreed 5.3 points better with it, 6.0 points more words were found and word starts were 2 points better; the notes stayed the same. It returns no times at all, so with this provider remote speech-to-text works differently:

* The local transcription runs as without `--remote_stt`: synced lyrics are checked by it, the lines of plain lyrics are placed by its words, and nothing is sent when found lyrics align at the first attempt (found lyrics that align only after the local transcription corrected the language may come after the model was asked).
* Only when no found lyrics could be aligned is the model asked; its text then replaces the text of the local transcription, each line it wrote is a line of the chart, and the words of the local transcription place these lines (the words themselves are placed by the local alignment, as always).
* An answer the provider stops (its filter for reproduced lyrics, `RECITATION`, or its safety filter), an empty answer, an exhausted quota (HTTP 429) or used-up prepaid credit (HTTP 402), and any other HTTP error print one line and keep the local transcription. HTTP 429 and 503 ("overloaded") are tried again with the retry settings above, waiting as long as the provider asks; not when its answer names a daily quota or a quota of zero, or asks for a wait of more than 300 s (another try could not help then).
* The audio goes inline as 16 kHz mono FLAC. A request takes about 20 MB; a longer recording (more than roughly a quarter of an hour) is sent in pieces of at most six minutes, each cut at the quietest moment of the 20 s before that length, and the transcription fails when one piece fails.
* This provider has its own key (`--remote_stt_gemini_api_key`, `ULTRASINGER_REMOTE_STT_GEMINI_API_KEY`, or the GUI's key field while this provider is chosen; kept in the system keyring), so that switching the provider never sends one provider's key to the other's host; `--remote_stt_api_base_url`, `--remote_stt_model` and `--remote_stt_api_key` are not used.

**Privacy note:** with this provider too, the song's vocals leave your machine (when the model is asked); review the provider's terms on how it uses uploaded data.

```bash
# the default provider; its key can also be given with --remote_stt_gemini_api_key
export ULTRASINGER_REMOTE_STT_GEMINI_API_KEY=xxx
UltraSinger.py -i song.mp3 --remote_stt
```

#### Syllable-Level Note Splitting (`--syllable_split`)

Splits word-level notes into syllable-level notes using hyphenation (pyhyphen). This produces output closer to how hand-made karaoke charts are usually formatted, where each syllable gets its own note instead of one note per word.

```commandline
-i XYZ --syllable_split
```

#### Vocal Gap Fill (`--vocal_gap_fill`)

Detects unrecognized vocal segments between transcribed words -- such as ad-libs, melismas, or sustained vowels ("oohs") -- and fills them with placeholder notes. Uses SwiftF0 pitch confidence to distinguish singing from silence. Gaps are filled with `~` marker notes.

```commandline
-i XYZ --vocal_gap_fill
```

#### Pitch-Based Note Generation (`--pitch_notes`)

Generates notes directly from the pitch contour (SwiftF0) instead of the word-level timing boundaries of the transcription. This is best for melismatic songs with runs, slides, and ornaments where word-level timing produces flat, unusable notes (e.g. R&B runs, opera, yodel passages).

Notes are segmented by pitch stability (sustained pitch changes of 2+ semitones held for 80ms+), then split at word boundaries. The transcribed lyrics are overlaid by time alignment, and when lyrics lookup is active, LRCLIB reference lyrics fill remaining placeholder notes.

```commandline
-i XYZ --pitch_notes
```

#### Model-Based Note Segmentation (`--segmentation_model`)

Instead of deriving notes from the word timing, a small neural network predicts directly on the separated vocal where notes start, how long they are, and which passages are charted at all (e.g. spoken parts become freestyle, background vocals are left out). The lyrics from the usual sources (synced lyrics or Whisper, with forced alignment) are then split into syllables and placed onto these notes; syllables held over several notes get `~` continuations, and syllables without a note of their own join a neighbouring note of the same line. A freestyle passage (spoken, shouted, screamed) is one stretch for the network, however many words it has; it is cut at the starts of its words, so every word shows when it is said instead of a whole line in one long note.

The network also finds notes that the lyrics have no words for: an intro vocalise, an ad-lib, a hook of the backing vocals that the separation leaves in the vocal stem. Such notes in a gap of the lyrics (at least 0.3 s after the end of the word before and 0.5 s before the next one, and only after the end of a word) may stay without lyrics; a syllable that has no note of its own and would stand right before them goes to the note after them, so they never cut a word in two. They become freestyle `~` notes in lines of their own (a long run of them is split at its pauses and into lines of at most 3 s), which the games show but do not score, instead of the next word being pulled onto the first of them, seconds early, and held on as `~` over the rest (a page with the first word of the song and thirty `~` notes before the song's first line). A run of them costs the placement as much as a word placed 1.2 s off its time (and 50 ms per note), so notes near a word keep it. On 100 benchmark songs the syllables placed more than 1 s before their aligned time fell from 82 to 32; as the notes without lyrics are not scored, the agreement with the reference notes fell by 1.0 point (in the song with the most such notes by 11.8; the benchmark run with all changes of this version, 98 songs). Turn it off with `--disable_notes_without_lyrics` (GUI: Settings → "Notes Without Lyrics").

A `~` note that repeats the pitch of the note before it without a rest only cuts one sung tone in two; hand-made charts write a `~` there for 1 % of their `~` notes, generated charts did so for a quarter. Such notes are joined to the note before (this holds for all notes, not only those of a model). On the benchmark run with all changes of this version (98 songs) such `~` notes fell from 26.7 % to 0.7 % of the `~` notes, but 2.1 points fewer note starts of the reference have a note start within 0.1 s (where the reference starts a syllable, the lyrics placement had held the word before on). Turn it off with `--disable_held_note_joining` (GUI: Settings → "Join Same-Pitch Holds").

No model is shipped with UltraSinger. You train your own on your UltraStar song library with `tools/train_segmentation.py` or with **Train...** next to the Segmentation Model setting in the GUI — the more well-timed charts it sees, the better. Keep the model and the extracted training data private. Measure the result on songs the model was not trained on with the [Chart Benchmark Tool](#chart-benchmark-tool).

##### Which songs to train on

Both trained models (this one and the [pitch context model](#note-pitches-from-their-musical-context---pitch_context)) learn how **hand-made** charts look, so train them on a library of charts made by people, well timed against their recordings: several hundred songs for the segmentation model; for the pitch context model, 80 songs already gave most of the gain of 1255. A folder of songs converted with UltraSinger is no training data: a model would learn the mistakes of the conversion and make the charts worse. Charts whose `#CREATOR` names UltraSinger (as every chart it converts does) or carries the score UltraSinger appends to it (as a chart it re-pitched with a score does) are therefore skipped, by the extraction and again by both trainings (for a work folder extracted before), and the training stops with a message when fewer usable songs are left than 100 for the segmentation model and 50 for the pitch context model (`--min-songs`). Charts edited by hand after a conversion still name UltraSinger and are skipped as well. A chart re-pitched without a score leaves no mark, and charts from other tools are not recognised, so keep them out of the library you train on.

* 📄 **[Segmentation model documentation](docs/segmentation-model.md)**

```commandline
-i XYZ --segmentation_model D:\Models\segmentation.pt
```

GUI: Settings → Experimental Features → "Segmentation Model". Requires vocal separation; if the model file is missing or the step fails, the conversion keeps the notes it has. With a model, the timing refinement (snapping note starts to audio onsets) and the GAP sweep (shifting all notes together to where the game scores them best) are skipped, because the model places note starts more precisely.

To share one model between computers, keep it in a (private) GitHub repository and let UltraSinger download it: `--segmentation_model_repo owner/repo[/path/model.pt]` (default file `segmentation.pt`) with the `ULTRASINGER_MODEL_TOKEN` environment variable (or `--segmentation_model_token <token>`) for private repositories. The model is cached locally and only downloaded again when it changed; a download is only kept when it arrived complete and loads as a model. GUI: "Model Repository" and "Repository Token" (stored in the system keyring).

```commandline
-i XYZ --segmentation_model_repo owner/models-repo
```

**One repository for the models and the plugins:** the same repository also serves the [pitch context model](#note-pitches-from-their-musical-context---pitch_context), the [chart confidence model](#chart-confidence---chart_confidence_model), the [word alignment models for singing](#word-alignment-for-singing---singing_aligner_model) and, when you switch that on, plugins. Its layout:

```
segmentation.pt                  the segmentation model
pitch_context.npz                the pitch context model
chart_confidence.npz             the chart confidence model
singing_aligner_en.npz           the word alignment model for singing in English (one file per language)
plugins/my_source.lyrics.py      a plugin: a lyrics source
plugins/my_source/words.json     a file a plugin ships for itself
```

- `segmentation.pt` and `pitch_context.npz` in the root are found by their names. `--segmentation_model_repo owner/repo/path/model.pt` and `--pitch_context_model_repo owner/repo/path/model.npz` name other files. A local model file (`--segmentation_model`, `--pitch_context_model`) is used in the place of the one of the repository.
- The folder `plugins` holds the plugins of all kinds side by side. The kind of a plugin is the ending of its file name:

| File name in `plugins/` | Kind of plugin | Used as |
|---|---|---|
| `<name>.lyrics.py` | Lyrics source | A Python file with `find_lyrics(artist, title, duration)`, asked like the files of the local lyrics sources folder |

- Only the files directly in `plugins` are plugins. Its subfolders are downloaded with them, so a plugin can read its own files next to itself (`Path(__file__).parent / "my_source" / "words.json"`). A file whose ending no kind claims is told and not used; a `README.md` there is passed over. A plugin whose name starts with `_` is switched off.
- The plugins are only downloaded and loaded with `--repository_plugins` (GUI: Settings → Experimental Features → "Repository Plugins"), which is off by default and does nothing without a repository. The folder is cached per user and mirrored as a whole: a file is only downloaded when its content changed (each file is checked against its SHA), a file deleted in the repository goes from the cache, and without network access the cached copy is used. Each conversion loads the plugins from a copy of its own of that folder, so a second conversion that updates the cache at the same time does not change the files under it. On a system where files cannot be locked, nothing is cached: models and plugins are downloaded for each conversion. A folder with more than 200 files or more than 20 MB is not taken.

**Plugins are programs that run on your computer with your rights, and everyone who can write to the repository can change them.** Only switch the plugins on for a repository that you control, and keep its access token to yourself.
**Syllables on the notes of a word:** the hyphenation that splits the words knows where a word is broken in print. It leaves short words whole ("only", "baby", "never") and splits off no single letter ("a-way"), so a word sung on two notes showed as `only` `~`. A word is therefore spread over its notes in as many syllables as it is spoken with (counted from its phonemes by eSpeak NG, which comes with UltraSinger): `on` `ly`. The words are placed onto the notes as before (the syllables of the hyphenation are placed; only a word with an apostrophe that the hyphenation cut there, like "you-'re", and the few words whose spoken syllables cut them at other places are placed as one), and a word on one note stays whole. Measured on 100 songs with hand-made reference charts (`syllable_notes_pct` of the [Chart Benchmark Tool](#chart-benchmark-tool), mean over the songs): of the words that a reference chart writes on two or more syllable notes, 83 % have as many in the generated chart (52 % before); in the English songs 81 % (40 %), in the German ones 88 % (86 %), in the 10 Spanish ones 89 % (84 %), in the 3 Italian ones 82 % (68 %). 93 songs gained, none lost; the notes are the same in 97 of the 100 songs (in the other three the note metrics differ by hundredths of a point), and 0.4 points more of the words start within 100 ms of the reference. Where eSpeak NG has no voice for the language of the song, the hyphenation alone splits the words, so a word such as "only" can stay whole. With `--disable_hyphenation` the words are placed whole.

**Lead-vocal pitch** (on by default with a model; `--disable_lead_vocal_pitch`, GUI: "Lead Vocal Pitch"): harmonies, backing vocals and duet parts make the pitch tracker follow the loudest voice. The vocal stem is therefore split once more into lead and backing vocals with a karaoke separation model, and the note pitches are taken from the lead vocal — but only when the lead stem kept at least 80 % of the singing (otherwise the separation misjudged the melody and the full vocal stem is used). The pitch refinement and the game-score report then compare the notes with the lead stem as well. Where the lead stem has no tone, the full vocal stem counts instead (for the refinement in notes without a detected tone, for the game score in every moment without one): the separation takes a chorus sung by several voices for backing vocals, and its notes would otherwise score as all missed. On a 100-song benchmark this raised the median agreement with hand-made charts by about 1.7 points, mainly on songs with several voices. The karaoke model (`mel_band_roformer_karaoke_gabox_v2.ckpt`) keeps more of the lead singing than the one used before: on the same benchmark the lead stem was used in 91 instead of 78 songs, and the mean agreement rose by another 0.5 points (27 songs better, 12 worse), the lyrics unchanged. The separation needs about 2.5 GB of free GPU memory; with less it is skipped, since it would run in shared system memory and take very long, and the note pitches come from the full vocal stem.

#### Note Pitches from Their Musical Context (`--pitch_context`)

A note of the [segmentation model](#model-based-note-segmentation---segmentation_model) has the pitch that was **sung**: the upper middle of the pitch frames inside it. A hand-made chart writes the pitch the melody **means**, and that is often the semitone next to it: a note sung flat, scooped into or left early still is the note of the scale it belongs to. Of the generated notes that sit one to one on a note of a hand-made chart, 71 % have exactly its pitch and 16 % are one semitone off.

With `--pitch_context`, a second small model moves single notes by up to two semitones. It judges each note from how its pitch frames lie around its pitch, from the two notes before and after it, and from the song as a whole (how often each pitch class is sung, the best-fitting scale, the tuning). `balanced` is the default; it does nothing (and says nothing) for conversions without a segmentation model or without a pitch context model. `--pitch_context off` switches the step off. There are two strengths:

- `balanced` moves about one note in eighteen. More notes are exactly on the pitch of a hand-made chart, and as many as before within one semitone of it (the tolerance of the games on Medium).
- `strong` moves about one note in nine. It gains the most exact pitches and gives a little of the agreement within one semitone for them.

Measured on 100 songs with hand-made reference charts, with a model trained on 1255 other songs (change against the same charts without the step, in points; the value without the step in brackets):

| | `balanced` | `strong` |
|---|---|---|
| Reference note time with exactly the reference pitch (68.6 %) | +2.3 | +4.5 |
| ... within one semitone of it (82.7 %) | ±0.0 | −0.5 |
| ... within two semitones of it (87.2 %) | ±0.0 | ±0.0 |
| Game score of the original singing, Easy (85.3 %) | −0.1 | −0.2 |
| ... Medium (79.0 %) | −0.3 | −0.6 |
| ... Hard (59.8 %) | −0.4 | −1.0 |
| Notes moved | 5.6 % | 11.1 % |
| Songs with more / fewer exact pitches | 92 / 7 | 96 / 4 |

So the step is a trade, not a pure gain: the chart reads more like a hand-made one, while a moved note leaves the pitch that was actually sung, and the original singing scores a little less on it. The game score is the one UltraSinger prints (the games' own pitch detection on the separated vocal). On 25 other songs it drops by 0.1 (Easy), 0.2 (Medium) and 0.1 (Hard) points with `balanced` and by 0.1, 0.4 and 0.2 with `strong`. Convert a song with `--pitch_context off` and without it and compare.

No model is shipped. Train your own with **Train...** next to the Pitch Context Model setting (it needs the work folder of a segmentation training, whose **Start Training** extracts the examples) or with `tools/train_pitch_context.py` from the same extracted examples as the segmentation model; it needs no audio and no GPU and takes a few minutes. In the training window, choose where to save the model file under **Model File** (for example `pitch_context.npz` in the work folder). It learns from hand-made charts only, as the segmentation model does (see [Which songs to train on](#which-songs-to-train-on)). Keep the model private.

* 📄 **[Pitch context model documentation](docs/pitch-context-model.md)**

```commandline
-i XYZ --segmentation_model D:\Models\segmentation.pt --pitch_context_model D:\Models\pitch_context.npz
```

With a [model repository](#model-based-note-segmentation---segmentation_model) (`--segmentation_model_repo`, GUI: "Model Repository") the pitch context model can come from it as well: without a local model file, the file `pitch_context.npz` in the root of the repository is downloaded with the same access token, cached, and only kept when it arrived complete and loads as a pitch context model. `--pitch_context_model_repo owner/repo[/path/model.npz]` names another file or repository. A repository without the file is no error: the step is left out. Only when you ask for it (`--pitch_context balanced` or `strong`, or a file or repository of its own) does the conversion say why it cannot use a model.

```commandline
-i XYZ --segmentation_model_repo owner/models-repo
```

GUI: Settings → Experimental Features → "Pitch Context Model" and "Pitch Context" (also in the settings of a single song). The step only runs for the notes of a segmentation model and runs after all other steps that change pitches, except the second opinion of the [downloadable note model](#downloadable-note-model---note_model) (off with `--disable_second_pitch`), which follows it; it is skipped when the ptAKF refit (`--ptakf_refit`, which the `score` chart style switches on) made the notes, whose pitches are then meant to be the ones the games' pitch detection hears. A note keeps its octave. Freestyle notes are never touched, and neither are the notes the pitch refinement moved: it puts a note on the tone the games' pitch detection hears, and moving it back to the sung pitch would undo that. When a model file that is set cannot be used, or anything else goes wrong, the conversion says so and keeps the note pitches as they are.

#### Downloadable Note Model (`--note_model`)

Without a segmentation model of your own you can download one that others trained: [SheetSage2](https://huggingface.co/m-a-p/SheetSage2), which listens to the whole song with the music encoder [MERT-v2](https://huggingface.co/m-a-p/MERT-v2-FullSong) and writes down its vocal melody. It has two uses:

- **The notes themselves**, for users without a segmentation model: the lyrics are placed onto its notes as onto those of a [segmentation model](#model-based-note-segmentation---segmentation_model).
- **A second opinion on the pitch**, for users with a segmentation model: that model finds the notes better, SheetSage2 knows more often which pitch a chart gives them. A note takes the pitch SheetSage2 hears there, in its own octave. Freestyle notes and notes the melody hardly covers stay as they are, and all notes do when the two melodies agree for less than half of the note time or the chart is made with the ptAKF refit (see the [detailed rules](docs/note-models.md#what-it-is-used-for)). Switch it off with `--disable_second_pitch`.

On 100 songs with hand-made charts (share of the charted time):

| | exactly on the pitch | within one semitone |
|---|---|---|
| Notes from the word timing | 53.5 % | 65.7 % |
| Notes from SheetSage2 | 75.3 % | 83.1 % |
| Own segmentation model (with pitch context) | 70.9 % | 82.0 % |
| Own segmentation model, with the second opinion | 80.4 % | 83.3 % |

Both works are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): for non-commercial use, with attribution. They are not part of UltraSinger. Nothing is downloaded (2.8 GB) before you agree to the licence, a conversion never downloads them by itself, and every file is checked against its known checksum before it is used. A conversion takes about half a minute longer on a GPU with 4 GB of free memory, one to two minutes on a CPU.

* 📄 **[Downloadable note model documentation](docs/note-models.md)**

```commandline
--download_note_model --accept_note_model_license "CC BY-NC 4.0"
-i XYZ --note_model sheetsage2
```

GUI: Settings → "Note Models". **Manage...** opens the window with the download, the licence, the authors and the removal; "Notes From" and "Second Opinion on Pitch" can also be set for a single song.

#### Chart Confidence (`--chart_confidence_model`)

A conversion always produces a chart, but not always a good one: a live recording, a duet or dense backing vocals can throw the notes off. With a [segmentation model](#model-based-note-segmentation---segmentation_model) and a **chart confidence model**, UltraSinger rates the chart it just wrote, without any reference chart:

```
[UltraSinger] Chart confidence: about 84% agreement with a hand-made chart expected - yellow
[UltraSinger] Chart confidence: 3 of 52 lines are doubtful (line number and first words): 7 "first words of", 12 "another line", 40 "and one more"
```

- **The song:** the agreement with a hand-made chart to expect, in percent (the main number of the [chart benchmark](#chart-benchmark-tool)), with a traffic light. **Red** marks the charts the estimator expects among the worst fifth, **yellow** the fifth after that, **green** the rest.
- **The lines:** for each chart line the probability that it is a bad one (less than half of it agrees with a hand-made chart). Lines from 50 % on are listed as doubtful: the places worth a look in an editor.
- The same goes into a small file next to the chart, `<song> [Confidence].json` (per line: number, start beat and time, probability, doubtful or not, first words), and into the settings info file. **The chart itself is never changed**, and the step can never stop a conversion.

The estimator looks at the notes, at the pitch track of the vocal, at what the segmentation model saw (how sure it was of its notes and their starts) and at numbers the conversion knows about its own work (the game score, the share of notes with a well-tracked pitch, how many lyrics lines the transcription confirmed, ...). Measured on charts of songs that no model had seen: of the songs shown as red, about six in ten really are among the worst fifth; of the green ones, about one in twenty. Of the lines listed as doubtful, a bit more than half really are bad, and they are a bit less than half of all bad lines. It is a pointer where to look first, not a verdict.

No model is shipped. A model is a file of plain numbers (`.npz`, read without running any code). Set it with `--chart_confidence_model`, or put it into the root of the [model repository](#model-based-note-segmentation---segmentation_model) as `chart_confidence.npz`: with a repository set and no local file, it is downloaded with the same access token, cached and only kept when it loads as a chart confidence model. The step is on by default and simply says in one line when there is no model; `--disable_chart_confidence` switches it off. It only runs for the notes of a segmentation model made with the default chart style, and needs the SwiftF0 pitch detection.

* 📄 **[Chart confidence documentation](docs/chart-confidence.md)**

```commandline
-i XYZ --segmentation_model D:\Models\segmentation.pt --chart_confidence_model D:\Models\chart_confidence.npz
```

GUI: Settings → Experimental Features → "Chart Confidence" and "Chart Confidence Model" (also in the settings of a single song).

#### ptAKF Chart Refit (`--ptakf_refit`)

Rebuilds every note's boundaries and pitch from the **game's own pitch detector** (ptAKF, via [ultrastar-score](https://github.com/MrDix/ultrastar-score)) instead of SwiftF0. The USDX-style scorer samples one ptAKF frame per beat — this pass charts exactly what that detector hears: only voiced beats are charted (breaths, consonants and reverb tails stay note-free), and notes are split at sustained pitch changes. Lyrics, line structure, BPM and GAP are kept; the first sub-note keeps the syllable, continuations become `~`.

This maximizes the score an exact-match singer (or the extracted vocal track itself) can achieve. Benchmark over 10 songs: Medium score 72.8% → 90.0%, Easy 81.1% → 94.2%. The trade-off is a higher note count (roughly +40%, many short `~` notes). Enabled by default (disable with `--disable_ptakf_refit`).

```commandline
-i XYZ --ptakf_refit
```

Notes shorter than `--ptakf_refit_min_note_ms` (default 100) are merged back into a neighbour whenever that loses no score, and then whenever it loses no beat on Medium, where a semitone beside the note still counts: the detector hears a held tone flutter between two semitones (a vibrato, a scoop), and cut it into notes of 70 ms that nobody sings one by one. Such a tone is one note now, on the semitone it is on most; a step that lasts longer stays a step. A short note that is left after that is left out, but for the first note of a syllable. On 100 benchmark songs the notes under 0.1 s fell from 35.6 % to 11.6 % of the pitched notes (714 to 537 notes per song); the notes' time in agreement with hand-made charts rose by 3.8 points and their pitch agreement by 1.0. The game score on the vocal stem went from 96.4 to 95.9 % on Medium and from 97.6 to 96.9 % on Easy. On Hard, which counts only the exact semitone, it went from 90.5 to 75.2 %: the flutter that is one note now was hit beat by beat before. Making every note at least that long was measured too and is not done: leaving out short first notes of syllables as well cost 1.7 points on Medium and 1.2 points of the word starts within 0.1 s of the reference, joining every short note to a neighbour at any loss 5.9 points on Medium. `0` keeps every note:
```commandline
-i XYZ --ptakf_refit --ptakf_refit_min_note_ms 150
```

The game's detector also mishears a tone as another pitch class, a fourth or a fifth off (a harmonic or a subharmonic of the sung tone), most of all high notes: from C6 on they lie above its range. The refit wrote such tones into the chart (an F where a C is held). Where the note that is refit is sure of its pitch (the two pitch tracks of a [segmentation model](#model-based-note-segmentation---segmentation_model) agree on it) or lies that high, a beat that the detector hears a fourth or more from the note's pitch class now counts as heard on the note's; smaller steps are the melody within the note and stay the detector's. On the benchmark, hand-made charts had the pitch class of the sure note in 94 % of the pieces that were a fourth or more off it. The pitch agreement with them rose by another 0.5 points, while the game score, which is measured with the same detector on the vocal stem, fell by another 1.2 points on Medium: a singer who sings the tone that is sung is heard right.

The game's detector often hears a voice an octave low, and the games ignore the octave when they score. So every note keeps the pitch class the detector hears, in the octave of the note it was cut from (whose octave the octave passes before have settled): on one song with wide jumps, the notes an octave off the sung pitch fell from 58 to 12 at the same score.

With `--ptakf_refit_fill`, sung passages that no note covers (ad-libs, vocalises, melisma tails beyond word boundaries) are additionally charted — the chart then covers everything the singer actually sings. These fill notes hold no word, so they are written as freestyle `~` notes in lines of their own, in the octave nearest the note before them (inside a word, where a line of their own would cut the word in two, they are left out). Only uncharted voiced runs of at least `--ptakf_refit_fill_min_ms` (default 300) are filled, so separation bleed and noise stay note-free:
```commandline
-i XYZ --ptakf_refit --ptakf_refit_fill
```

Measured end to end on 100 benchmark songs (score chart style, with the notes without lyrics, the joined holds and the octave and alignment steps described above): about a third fewer notes (2.36 to 1.62 times the notes of the reference charts), jumps of 10 semitones or more between neighbouring notes from 12.8 % to 1.6 % (the references: 1.0 %), lines that begin with a `~` from 10.6 % to none, the notes in the octave of the reference from 93.7 % to 95.3 %, the game score (Medium) from 95.8 % to 96.6 % (96 songs up, 1 down by 0.1); 3.9 points less of the reference notes' time is charted (the notes without lyrics and the short notes left out), while 7.9 points more of the charted time agrees with the reference.

Requires the optional scoring dependency (`pip install "ultrastar-score"` — already included by the install scripts). Without it the pass is skipped gracefully.

#### Golden Notes (`--golden_notes`)

Marks held notes as **golden** (`*`) bonus notes, which are worth double score in-game. UltraSinger's charts otherwise never contain any golden notes.

Hand-made professional charts mark only a handful of golden notes per song (typically about ten single notes, whatever the song's length), mostly long held notes spread over the whole song. This pass does the same: it marks 10 normal notes (`note_type == ":"`, held for at least 200ms; a long `~` continuation is a held vowel and counts too), but never more than 15% of all scorable notes (short songs) and at most 3 in each tenth of the song, so they do not pile up in one section — long notes tend to gather at the end of a song. Notes are ranked by duration, weighted by how well the singing stays on the note's pitch (the share of the note's pitch frames that are confident and within one semitone of it, octaves ignored), because a golden note nobody can hit is worse than none; the highest note of a phrase gets a bonus. Freestyle and rap notes are never marked. Runs last, after refinement and the ptAKF chart refit, so it always marks the final note boundaries.

```commandline
-i XYZ --golden_notes
```

Disabled by default, since it changes the in-game score distribution.

#### Vocal Runs, Riffs and Acrobatics as Notes (`--vocal_runs_as_notes`)

Singers often sing more than one pitch on a syllable: a step up or down that is held, a run over several pitches, or a quick flip a tone away and back. Depending on the style this is called a melisma, a mordent, a turn, a grace note, a neighbour note, a trill, or a vocal run or riff. UltraSinger charts such a syllable as one held note, or with fewer notes than are sung. With this option the note is split there, and every sung pitch becomes a note of its own (`~`).

**The song becomes noticeably harder to sing.** Professional charts rarely notate singing this finely: at most of these places they keep the one held note, so the option is off by default. Turn it on when the chart should follow the singer as closely as possible. Unlike the `score` [chart style](#chart-style-singable-vs-score---chart_style-gui-settings--post-processing--chart-style), which rebuilds every note from the recording, it keeps the singable chart and only adds these steps and flips.

Two things are found in each note:

- **Steps and runs.** The sung pitch of the note is cut into plateaus, stretches of at least 80 ms on one pitch; each plateau becomes a note. What the singing only passes through is no note: the glide between two pitches, the scoop into a note and the voice falling off at its end (a first or last plateau shorter than 150 ms). A wide vibrato is averaged out first, so its swings are no steps. Pitches count as the games score them, octaves folded, so an octave error of the pitch detection never splits a note; a jump of more than 4 semitones between two plateaus is taken for such an error. The note keeps its pitch on the plateau it has it from, and the other plateaus are charted by their distance to it.
- **Flips.** A quick departure that is too short for a plateau: a pitch change of at least `--vocal_runs_threshold` semitones that lasts 50 to 400 ms inside a note held for at least 350 ms, with the voice steady on the held pitch before and after it. In a note sung with vibrato, a flip has to leave the held pitch by one and a half times the extent of the vibrato. Jumps of more than 4 semitones are ignored. A quick flip is often sung short of its pitch, so the flipped note goes to the nearest note of the song's key within one semitone of what was measured (unless `--disable_quantization` is set).

`--vocal_runs_threshold` (default 1.0, GUI: **Vocal Runs Threshold**) sets how readily both are found: lower finds more and smaller flips, and steps the singing settles on less clearly. The pieces are placed on the beat grid. Freestyle and rap notes are never split. Runs on the final notes, before the golden notes are picked, and only on the separated vocal. The pitch is that of the separated vocal stem itself (the lead vocal when the note pitches come from it, so a backing voice is never charted as a run), not that of the denoised vocal the notes are made from: its noise reduction can smear a quick whole-tone flip to half a tone or less.

With a [segmentation model](#model-based-note-segmentation---segmentation_model) the notes follow runs closely already, and this option adds little.

**Without the option**, notes made from words still get the clearest of these steps (a pitch the singing stays on for long, or far away from the note's) — professional charts have those as notes of their own — and a word-based note that is charted beside the pitch the singing clearly stays on takes the sung pitch. Both compare the notes with the pitch of the separated vocal stem; the word notes themselves are made from the denoised vocal, and the pitch refinement can move a note to a tone the games' pitch detection mishears. On 94 songs with hand-made charts the two raised the agreement of the word-based charts with the hand-made ones by 1.0 points (78 songs gained, 13 lost). The steps are part of the pitch-change split (`--no_pitch_change_split`), the sung pitch of the pitch refinement (`--disable_refine_pitch`). The notes of a segmentation model get neither: they have their pitches and steps from the vocal stem already.

```commandline
-i XYZ --vocal_runs_as_notes
```

### 🏆 Ultrastar Score Calculation

The score that the singer in the audio would receive will be measured.

#### Game score (ptAKF)

UltraSinger reports the **game score**: the written chart scored against the extracted vocals with [ultrastar-score](https://github.com/MrDix/ultrastar-score) - the same C++ ptAKF pitch-detection and scoring algorithm the games (Vocaluxe/USDX) use - at all three difficulties (Easy +-2 / Medium +-1 / Hard 0 semitones, octave-folded):

```text
[UltraSinger] Game score (ptAKF): Easy 96.7% | Medium 87.1% | Hard 66.6%
```

**This is the number to trust when comparing conversions**, and it is UltraSinger's primary score output. It also appears with a per-difficulty breakdown (total %, notes/golden/line-bonus points, beats hit/total) in the settings info file, and the Medium score is appended to the chart's `#CREATOR` header line. It shows up in the GUI queue result line as well.

#### Chart style: singable vs score (`--chart_style`, GUI: Settings → Post-Processing → "Chart Style")

There is a real trade-off between a chart that *scores* high and one that is good to *sing*:

* **`singable`** (default): natural, held notes like a professionally-made karaoke chart. This is the best result to actually sing.
* **`score`**: rebuilds every note onto the game's exact per-beat tones (the "ptAKF refit"), which maximises the reported game score but produces many short notes that trace vibrato and ornaments — accurate to the recording, but harder to sing.

A measurement against professional reference charts makes the trade-off concrete: those hand-made charts score only ~77% Medium against the isolated vocals, and the `singable` style lands at that same level — because the scorer rewards tracing the vocal exactly, a simplified singable chart *cannot* score as high as one that traces every wiggle. So a lower game score in `singable` style is expected and is not a defect; the `score` style's higher number reflects over-fitting to the recording, not a better karaoke chart. Advanced users can still force the refit on or off directly with `--ptakf_refit` / `--disable_ptakf_refit`, which override `--chart_style`.

#### Simple / accurate score (fallback only)

Without the optional `ultrastar-score` package installed, UltraSinger falls back to an internal simple/accurate estimate instead. Ultrastar is not interested in pitch heights: as long as a note is in the pitch range A-G you get one point (simple), while accurate requires the exact octave. Golden notes count double, as in the games, and a chart sung right throughout reaches the full 10000 points. This fallback measures against the SwiftF0 pitch data the chart was built from rather than the actual in-game ptAKF detector, so it can rank charts differently — prefer the game score above whenever it is available.


### 📟 Use GPU

With a GPU you can speed up the process. Also the quality of the transcription and pitching is better.

You need an NVIDIA CUDA device (Windows, Linux) or an AMD GPU that ROCm supports (Linux only, see [AMD GPU (ROCm)](#amd-gpu-rocm) below) for this to work. Sorry, there is no CUDA device for macOS.

For GPU support on Windows and Linux, the installation script automatically installs PyTorch with CUDA support (CUDA 12.8; CUDA 12.6 for GPUs older than compute capability 7.5, which the CUDA 12.8 build no longer supports).

It is optional (but recommended) to install the CUDA driver for your GPU: see [CUDA driver](https://developer.nvidia.com/cuda-downloads).
Also check your GPU CUDA support. See [CUDA support](https://gist.github.com/standaloneSA/99788f30466516dbcc00338b36ad5acf)
The CUDA build needs a GPU with compute capability 5.0 or newer and a driver that supports CUDA 12 (`nvidia-smi` shows the supported CUDA version). `auto_install` checks both and installs the CPU build otherwise. GPUs with compute capability 7.5 or newer get the CUDA 12.8 build (`cu128`), older ones the CUDA 12.6 build (`cu126`; with several GPUs the newest one decides), which in turn has no kernels for GPUs newer than compute capability 9.0. To choose the build yourself, set `ULTRASINGER_PYTORCH_INDEX=cu126` (or `cu128`) before running the CUDA install script. If the installed build does not fit the GPU, UltraSinger says so when it starts and uses the CPU for every step; with several GPUs it first looks for another one the build supports and runs the models there. On GPUs without efficient 16-bit floating point (older than compute capability 7.0) Whisper uses `int8` unless `--whisper_compute_type` says otherwise.

For a manual installation, do what the CUDA install script does: in `pyproject.toml`, change the URL of the `pytorch` index from `https://download.pytorch.org/whl/cpu` to `https://download.pytorch.org/whl/cu128` (`cu126` for a GPU older than compute capability 7.5, see above), then run:
```bash
uv lock
uv sync --extra gui --extra scoring --extra potoken
```

#### AMD GPU (ROCm)

On Linux, UltraSinger runs on AMD GPUs with the ROCm build of PyTorch (ROCm 7.2, from `https://download.pytorch.org/whl/rocm7.2`). There is no such build for Windows or macOS.

* **Install:** `install/auto_install.sh` picks the ROCm build when it finds no NVIDIA GPU but an AMD one (`rocminfo` lists a `gfx…` device, or `lspci` shows an AMD graphics device that the `amdgpu` kernel driver runs; a machine whose AMD graphics devices all have less than 4 GB of memory — the graphics unit of a processor — gets the CPU build). Force it with `install/auto_install.sh --rocm`, or run `install/ROCm/linux_rocm_gpu.sh` directly. The script sets the `pytorch` index in `pyproject.toml` to `rocm7.2` and protects the file like the CUDA install does; `install/update.sh` keeps it.
* **System requirements:** the PyTorch package brings the ROCm libraries along, so no ROCm installation is needed — only the `amdgpu` kernel driver of a recent kernel and a user who may use the GPU (member of the groups `render` and `video`). Whether a GPU is supported is up to the build, and the installer does not check it: it has kernels for a list of `gfx…` architectures (`python -c "import torch; print(torch.cuda.get_arch_list())"` prints it). A GPU whose architecture is not on the list is not used: UltraSinger names the architecture at its start and uses the CPU.
* **What runs where:** PyTorch reports the AMD GPU as a `cuda` device, so the vocal separation, the Qwen3-ASR transcription, the alignment and the pitch models use it. Whisper runs in CTranslate2, which has no ROCm build here: with the ROCm build, the Whisper model always runs on the CPU with `int8` (`--whisper_compute_type` is ignored for it). Whisper is used for languages Qwen3-ASR does not know and with `--transcriber whisper`.
* **Several GPUs:** with more than one AMD GPU — typically the graphics unit of the processor next to a graphics card — UltraSinger uses the one with the most memory among those the build supports (it sets `HIP_VISIBLE_DEVICES` for itself when it starts). To pick another one, set `HIP_VISIBLE_DEVICES=<number>` (or `ROCR_VISIBLE_DEVICES`) yourself; a value you set is never changed.
* **Check:** at the start UltraSinger prints `Found GPU: <name> (ROCm) VRAM: … GB.` If it prints that there are no cuda devices, the GPU is not usable for PyTorch: check the kernel driver and the groups of your user.

#### Crashes due to low VRAM

At full batch size (16) the default Whisper model (`large-v2`) needs roughly
8 GB of VRAM. UltraSinger scales the batch size to the detected GPU memory
automatically (16 on ~8 GB and larger, 8 on 5-7 GB, 4 on smaller cards), so
most GPUs fit as-is. If it still runs out of memory, there are two independent
levers, in order of preference:

1. **Lower the batch size further** (`--whisper_batch_size 2`, or 1). This
   processes fewer audio segments in parallel: it is slower, but the
   transcription is **unchanged** — so this is the safe lever, try it first.
2. **Switch to int8** (`--whisper_compute_type int8`). This halves the model's
   memory at a small accuracy cost — add it only if lowering the batch size
   alone is not enough.

You can also offload transcription to the cloud with `--remote_stt --remote_stt_provider openai-compatible` (frees the
GPU entirely; see [Remote Speech-to-Text](#remote-speech-to-text---remote_stt)),
use a smaller Whisper model, or force CPU with `--force_cpu`.

### 📦 Containerized (Docker or Podman)

Run UltraSinger in a container — no local Python install required.

```bash
# Create the input and output folders (once, in the project root)
mkdir input
mkdir output

# Build the image (once)
docker compose -f container/compose-cpu.yml build

# Convert a video URL (CPU)
docker compose -f container/compose-cpu.yml run --rm ultrasinger \
    python3.12 /app/UltraSinger/src/UltraSinger.py \
    -i "https://www.youtube.com/watch?v=XXXXX" -o /app/UltraSinger/output/

# With NVIDIA GPU
docker compose -f container/compose-gpu.yml run --rm ultrasinger \
    python3.12 /app/UltraSinger/src/UltraSinger.py \
    -i "https://www.youtube.com/watch?v=XXXXX" -o /app/UltraSinger/output/
```

The image contains the conversion pipeline (CLI) with FFmpeg and PyTorch, but not the GUI, the game-score engine or the PO-token provider for full-quality video downloads. The models are downloaded on first use and kept between runs. For detailed setup (volumes, cookies, Podman), see [container/README.md](container/README.md)
