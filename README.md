# Local Shorts Maker

Turn long YouTube videos into shorts — **Parts 1, 2, 3A, 3B, 4, 5 & 6**.

Part 1 can download a YouTube video (or take a local video file) and play it
back in a local web UI. Part 2 transcribes the loaded video with
faster-whisper and shows a timestamped transcript. Part 3A picks the best
moments from the transcript and renders them as 1080x1920 (9:16) vertical
clips, either with a blurred background or a center crop. Part 3B burns
word-timed subtitles into those clips, with selectable fonts, style presets,
and font size. Part 4 makes 1-3 hour videos practical (chunked transcription
with resume, clips spread across the whole video, resumable rendering) and
adds ZIP export, paged results, cleanup, and a Cancel button. Part 5 can ask a
local Ollama model to score and title the clips, with an automatic fallback
to the keyword heuristic. Part 6 adds remembered settings, an optional title
overlay burned into the video, a one-click full pipeline, and a Windows
launcher. Everything runs locally.

## Requirements

- **Python 3.9+** (tested on 3.14)
- **ffmpeg** installed and on your `PATH`
  (see <https://ffmpeg.org/download.html>; on Windows, or use
  `winget install ffmpeg` / `choco install ffmpeg`, on macOS
  `brew install ffmpeg`, on Linux your package manager)
- Python packages in `requirements.txt` (`gradio`, `yt-dlp`, `faster-whisper`,
  `requests`)
- **Optional:** an up-to-date **NVIDIA driver** for GPU-accelerated
  transcription/encoding. Without one, everything still works on the CPU
  (slower).
- **Optional:** [Ollama](https://ollama.com) for **Smart (local AI)** clip
  selection, with at least one model pulled (e.g. `ollama pull qwen2.5:7b`)

## Run instructions

```bash
# 1. Create & activate a virtual environment (recommended)
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Make sure ffmpeg is available
ffmpeg -version

# 4. Start the app
python app.py
```

On Windows you can also double-click **`start.bat`**: it activates `venv`,
runs `python app.py`, and keeps the window open if the app exits with an
error.

Then open the local URL printed in the terminal (usually
<http://127.0.0.1:7860>) in your browser.

## Using the app

**Fastest path (Part 6):** paste a YouTube link and click **Create Shorts from
Link (one click)**. The app downloads the video, transcribes it, selects
clips, renders them, and shows the results, reporting each stage
(Downloading, Transcribing, Selecting, Rendering clip X of Y) in the Status
box. Cached transcripts and clips that already exist are reused. The manual
steps below do the same work one stage at a time.

1. Paste a **YouTube URL** in the textbox, **or** upload a **local video**
   file. (If both are given, the URL takes priority.)
2. Click **Load Video**.
3. Watch progress / errors in the **Status** box; the video appears in the
   player.
4. **(Part 2)** Choose a **Whisper model** (`tiny` / `base` / `small` /
   `medium`, default `small`) and click **Transcribe**. A timestamped
   transcript appears in the **Transcript** box; the detected language and
   progress (percent, elapsed, ETA) are shown in the **Status** box. The
   transcript is saved as JSON in `outputs/transcripts/`, named after the
   video file. The first transcription downloads the chosen Whisper model
   (cached afterwards). Long videos are transcribed in 10-minute chunks; a
   checkpoint is saved after each chunk, so a cancelled or interrupted run
   resumes from the last finished chunk when you click **Transcribe** again.
5. **(Part 3A)** Pick a **Clip length** (30 or 60 seconds) and a **Vertical
   style** (**Blur background** or **Crop to fill**). The **Number of clips**
   slider's maximum is set from the video length after transcription; short
   videos get a smaller maximum (and a note in the Status box).
6. **(Part 5)** Choose **Clip selection**:
   - **Fast (keywords)** — the built-in heuristic (default).
   - **Smart (local AI)** — shows an **Ollama model** dropdown and a
     **Refresh models** button. The dropdown lists models installed in a local
     Ollama server (`http://localhost:11434`). If Ollama is not running or has
     no models, the Status box shows a clear warning and generation falls back
     to Fast.
7. Click **Generate Shorts**. Clips are selected with a simple heuristic
   (speech density, `?`/`!`, hook words, a small bonus near the start, and a
   penalty for long silences), cut on sentence boundaries, and rendered as
   1080x1920 H.264/AAC MP4s. The video is divided into equal sections (one
   per requested clip) and the best window is taken from each, so results are
   spread across the whole video. With **Smart** selection the cached Whisper
   model is unloaded first to free GPU memory, the top candidates are scored
   by Ollama (0.7 AI / 0.3 heuristic), and each clip gets an AI title. Clips
   are rendered one at a time; existing files are reused and a failed clip
   doesn't stop the rest. Smart clips are named
   `clip_01_<ai-title>_final.mp4` (or `short_01_<ai-title>_<times>.mp4`
   without subtitles).
8. **(Part 3B + Part 6)** Subtitles are on by default. Choose a **Font**, a
   **Subtitle style** (`Classic`, `Yellow Bold`, `Highlight Word`, `Boxed`,
   `Neon`), and a **Font size** (50–120). Missing fonts fall back to Arial.
   The `Highlight Word` style colours the currently spoken word. Tick
   **Show title on video** to burn the clip title near the top of the frame
   for the first four seconds (bold white with a black outline, at most two
   lines). The title is the AI title in Smart mode; without one, no overlay is
   drawn. It is added to the same subtitle file, so there is no extra render
   pass, and it works even when **Add subtitles** is off.
9. Watch the clips in the **Generated shorts** gallery (8 per page) with
   **← Previous** / **Next →** and the page label. The **All clip files and
   times** box lists every clip path with its time range (including failures).
   With Smart selection the AI title and AI score are shown next to each clip
   in both places. Files are saved in `outputs/clips/`; subtitled clips are
   named `clip_01_final.mp4`, `clip_02_final.mp4`, ... (intermediate files
   live in `outputs/clips/temp/` and are removed after a successful burn).
   Uncheck **Add subtitles** for plain vertical clips.
10. **(Part 4)** **Cancel** stops transcription after the current chunk,
    clip rendering before the next clip, and AI scoring between candidates,
    keeping finished work. **Export all clips as ZIP** writes
    `outputs/shorts_export.zip` (MP4s stored without compression) and offers
    it for download. **Open outputs folder** opens `outputs/` in your file
    manager. **Clean up temp files** deletes `outputs/audio/` and partial
    transcript checkpoints; tick the checkbox to also delete the downloaded
    video (only files inside `downloads/`).

YouTube downloads are saved to `downloads/`, named after the video title
(sanitized for safe file names). `outputs/` is created for generated shorts.
Both folders are created automatically if missing. Before a download starts,
the app checks free disk space and warns in the Status box if less than 10 GB
is available.

**Remembered settings (Part 6):** every control (clip length, number of clips,
style, subtitles, font, subtitle style, font size, Whisper model, selection
method, Ollama model, title overlay) is saved to `settings.json` whenever you
click **Generate Shorts** or the one-click button, and loaded again at
startup. **Reset settings** restores the defaults and saves them. A missing or
broken `settings.json` simply falls back to the defaults.

## One-click pipeline (Part 6)

**Create Shorts from Link (one click)** runs the full flow in order with the
current settings:

1. **Downloading** — the YouTube URL (or the uploaded / already loaded video).
2. **Transcribing** — faster-whisper; a cached transcript is reused.
3. **Selecting** — fast keyword selection or Smart (local AI) scoring.
4. **Rendering** — each clip is cut, converted to 9:16, and has subtitles/title
   burned in.

The Status box names the current stage and the progress bar shows
`Rendering clip X of Y`. **Cancel** is respected between stages and inside
transcription/rendering, and errors are shown in the Status box instead of
crashing. Existing clips on disk are reused, so clicking again after a
cancel continues where it left off.

## Troubleshooting

- **`ffmpeg` not found** — install ffmpeg and make sure `ffmpeg -version`
  works in the same terminal (or after `start.bat`). yt-dlp, audio
  extraction, and rendering all need it.
- **Download fails** — check the URL, your internet connection, and that the
  video is not private/age-restricted. Try `yt-dlp <url>` in a terminal to see
  the underlying error.
- **Slow transcription / no GPU** — install/update the NVIDIA driver and the
  CUDA runtime; otherwise faster-whisper falls back to the CPU (still works,
  just slower). Smaller Whisper models (`tiny`, `base`) are much faster.
- **"Smart selection" warns about Ollama** — start it with `ollama serve`,
  pull a model (`ollama pull qwen2.5:7b`), then click **Refresh models**.
  Without Ollama the app automatically uses Fast selection.
- **Subtitles look wrong / font missing** — the app falls back to Arial for
  unavailable fonts; install the font or pick another one.
- **Out of disk space** — 1-3 hour videos need several GB. Use **Clean up temp
  files** and tick the box to delete the downloaded source when you are done.
- **App closes immediately** — run `start.bat` (it pauses on error) or
  `python app.py` from an activated `venv` to see the full error message.
- **Settings seem stale** — click **Reset settings**, or delete
  `settings.json` next to `app.py`.

## Reliability for long videos (Part 4)

- **Chunked transcription:** audio is split into 10-minute chunks; every
  finished chunk is checkpointed as
  `outputs/transcripts/<video>.<model>.partial.json`. A restarted app resumes
  from the last finished chunk, and the checkpoint is deleted once the final
  transcript is saved.
- **Progress:** the terminal and UI show percent, elapsed time, and estimated
  time remaining.
- **Spread clips:** `select_clips` divides the video into equal sections and
  picks the best window from each before filling leftover slots, so shorts
  don't all come from the busiest minute.
- **Resumable rendering:** `generate_clips` reuses final files that already
  exist, keeps going when one clip fails, and returns the error with that
  clip.
- **No timeouts:** the app uses `demo.queue()`; long jobs stream progress and
  the Cancel button runs as a separate listener so it can fire mid-job.

## Smart clip selection (Part 5)

Optional and local-only: it uses a running [Ollama](https://ollama.com)
server at `http://localhost:11434` through its HTTP API (via `requests`).

- **Shortlist:** the keyword heuristic keeps the top 3 candidates per section
  (at most ~60 in total), so 1-3 hour videos stay fast.
- **Scoring:** each candidate's text (first ~1500 characters) is sent to
  `/api/chat` with `stream=false`, `format="json"` and temperature 0.2. The
  model returns `hook`, `completeness`, `interest` (each 1-10) and a catchy
  title of at most 8 words.
- **Blend:** `final = 0.7 * (AI score / 10) + 0.3 * (heuristic / best
  heuristic)`. One non-overlapping clip is picked per section, then leftovers
  fill the remaining slots.
- **Retries:** a failed request or unparsable reply is retried once; after
  that the candidate gets a neutral 5/10 and the title `Clip`.
- **Fallback:** if Ollama is not running or every request fails, the app
  prints a warning and uses the fast heuristic instead.
- **VRAM:** the cached Whisper model is unloaded before scoring, and the
  Ollama model is unloaded (`keep_alive=0`) afterwards.
- **Cancel** stops scoring between candidates; an in-flight request is
  allowed to finish.

## Project layout

- `app.py` — Gradio web UI (Parts 1-6): load, transcribe, clip options,
  subtitle options, title overlay, fast/smart selection, one-click pipeline,
  remembered settings, Cancel, paged results, ZIP export, open folder,
  cleanup.
- `settings.py` — `load_settings()` / `save_settings(dict)` for
  `settings.json`; missing or broken files fall back to the defaults and
  never crash.
- `llm_selector.py` — optional Ollama client (Part 5): `is_ollama_running()`,
  `list_models()`, `score_candidates(candidates, model, progress=None)` and
  `unload_model(model)`; never raises on connection problems.
- `downloader.py` — `download_video(url, output_dir="downloads")`, uses
  yt-dlp's Python API; downloads best video+audio (capped at 720p) and merges
  to mp4 via ffmpeg; returns the full path; raises a clear error on invalid
  URL or failed download.
- `transcriber.py` — `transcribe_video(video_path, model_size="base",
  output_dir="outputs/transcripts", progress_callback=None,
  should_cancel=None)`, uses faster-whisper (`device="auto"`,
  `compute_type="int8"` on CPU / `"float16"` on CUDA,
  `word_timestamps=True`, `vad_filter=True`, cached model); extracts 16 kHz
  mono audio with ffmpeg, transcribes in 10-minute chunks with checkpoint +
  resume, reports percent/elapsed/ETA, and caches the final transcript per
  video + model; plus `format_transcript(result)` and `unload_whisper()`
  (Part 5).
- `clipper.py` — `build_candidates(transcript, clip_length)`,
  `select_clips(transcript, clip_length, num_clips)`,
  `select_clips_smart(transcript, clip_length, num_clips, model)`,
  `get_max_clips(duration, clip_length)`, `make_vertical_clip(video_path,
  start, end, output_path, mode="blur")` and `generate_clips(...)`. Picks
  non-overlapping sentence-aligned windows spread across the video, renders
  1080x1920 MP4s with ffmpeg (`h264_nvenc` when supported, else `libx264`),
  reuses existing outputs, and isolates per-clip failures. `show_title` passes
  the clip title to `build_ass` for the overlay.
- `subtitles.py` — `build_ass(words, clip_start, clip_end, style,
  output_path, title=None, show_title=False)` writes 1080x1920 ASS subtitles
  (short lines, lower third, optional karaoke word highlight) plus the Part 6
  title style (top, two lines, fade in/out); `burn_subtitles(video_path,
  ass_path, output_path)` burns them in with ffmpeg/libass and copies the
  audio; plus `FONT_OPTIONS`, `STYLE_PRESETS`, and `resolve_font`.
- `start.bat` — Windows launcher: activates `venv`, runs `python app.py`, and
  pauses on error.
- `settings.json` — saved UI settings (created on first Generate; safe to
  delete).
- `requirements.txt` — Python dependencies (including `requests` for Ollama).
- `downloads/` — downloaded source videos.
- `outputs/` — generated outputs.
- `outputs/transcripts/` — saved transcript JSON (Part 2) and
  `*.partial.json` checkpoints (Part 4).
- `outputs/audio/` — extracted 16 kHz mono wavs and temporary chunks.
- `outputs/clips/` — generated vertical shorts (Parts 3A/3B).
- `outputs/shorts_export.zip` — ZIP created by the export button (Part 4).
