"""Local Shorts Maker — Parts 1, 2, 3A, 3B, 4, 5 & 6.

Part 1: load a video (YouTube URL OR local upload) into a player.
Part 2: transcribe the loaded video with faster-whisper and show a
        timestamped transcript; pick the Whisper model size.
Part 3A: pick the best moments from the transcript and render them as
         1080x1920 (9:16) vertical MP4 clips, with a blurred background or
         a center crop.
Part 3B: burn word-timed subtitles into the clips, with selectable fonts,
         style presets, and font size.
Part 4: reliability for 1-3 hour videos (chunked transcription with resume,
        clips spread across the whole video, resumable rendering) plus
        export (ZIP), paged results, cleanup, and a Cancel button.
Part 5: optional local-AI clip selection through Ollama (scores + titles),
        with an automatic fallback to the keyword heuristic.
Part 6: final polish — remembered settings (`settings.json`), a title
        overlay burned into the video, a one-click full pipeline, and a
        Reset settings button.

Long-video friendly:
  * downloads capped at 720p,
  * audio extracted to 16 kHz mono wav before transcription,
  * transcription in 10-minute chunks with checkpoints + resume,
  * transcription progress (percent, elapsed, ETA) shown with `gr.Progress`,
  * files larger than 500 MB are not pushed into the player (name / duration
    / size shown in the status box instead),
  * `demo.queue()` + `max_file_size="5gb"`.

Run:
    python app.py
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import gradio as gr

from clipper import generate_clips, get_max_clips
from downloader import download_video
from settings import DEFAULT_SETTINGS, load_settings, save_settings
from subtitles import FONT_OPTIONS, STYLE_PRESETS

try:  # Part 5 is optional; keep the app usable without the `requests` package.
    from llm_selector import is_ollama_running, list_models
except Exception:  # pragma: no cover - only when requests is missing
    def is_ollama_running() -> bool:
        return False

    def list_models() -> list[str]:
        return []

from transcriber import (
    format_transcript,
    get_device_info,
    transcribe_video,
    unload_whisper,
)

# Folders used by the project (see AGENTS.md / README).
DOWNLOAD_DIR = "downloads"   # YouTube downloads land here
OUTPUT_DIR = "outputs"       # generated shorts will go here (Part 3)
CLIPS_DIR = os.path.join(OUTPUT_DIR, "clips")

# Part 4: results pagination, export and cleanup.
PAGE_SIZE = 8
EXPORT_ZIP = os.path.join(OUTPUT_DIR, "shorts_export.zip")
MIN_FREE_DISK_BYTES = 10 * 1024 ** 3   # warn below 10 GB free

# Set by the Cancel button; long jobs check it between safe steps.
CANCEL_EVENT = threading.Event()

# Video extensions accepted for local uploads.
VIDEO_EXTENSIONS = [
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg",
]

# Whisper model sizes offered in the dropdown.
WHISPER_MODELS = ["tiny", "base", "small", "medium"]
DEFAULT_WHISPER_MODEL = "small"

# Part 3A: clip options.
CLIP_LENGTHS = [30, 60]
DEFAULT_CLIP_LENGTH = 30
MIN_CLIP_COUNT = 5
# UI label -> clipper mode.
VERTICAL_MODES = {
    "Blur background": "blur",
    "Crop to fill": "crop",
    "Face tracking crop": "face",
}

# Part 3B: subtitle options.
DEFAULT_FONT = "Arial Black"
DEFAULT_SUBTITLE_STYLE = "Classic"
DEFAULT_FONT_SIZE = 80

# Part 5: clip selection method (UI label -> clipper value).
SELECTION_METHODS = {
    "Fast (keywords)": "fast",
    "Smart (local AI)": "smart",
}
DEFAULT_SELECTION_METHOD = "Fast (keywords)"

# Part 8: emoji stickers (UI label -> max emojis per clip).
EMOJI_AMOUNTS = {"Few": 4, "Normal": 8, "Many": 14}
DEFAULT_EMOJI_AMOUNT = "Normal"

# Don't push videos larger than this into the Gradio player.
LARGE_VIDEO_BYTES = 500 * 1024 * 1024   # 500 MB


# --- Part 6: remembered settings ---------------------------------------

# Loaded once at startup; used as the default value of every control.
SAVED_SETTINGS = load_settings()


def _saved_choice(key, options, default):
    """Return a saved value when it is one of ``options``, else ``default``."""
    try:
        value = SAVED_SETTINGS.get(key)
    except Exception:
        value = None
    return value if value in options else default


def _saved_int(key, default, low, high):
    """Return a saved integer clamped to ``low``..``high``."""
    try:
        value = int(SAVED_SETTINGS.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _settings_payload(clip_length, num_clips, vertical_style, add_subtitles,
                      font, subtitle_style, font_size, whisper_model,
                      selection_method, llm_model, show_title,
                      add_emojis=False, emoji_amount=DEFAULT_EMOJI_AMOUNT):
    """Build the dict stored in settings.json from the current UI values."""
    try:
        clip_length = int(clip_length or DEFAULT_CLIP_LENGTH)
    except (TypeError, ValueError):
        clip_length = DEFAULT_CLIP_LENGTH
    try:
        num_clips = int(num_clips or 1)
    except (TypeError, ValueError):
        num_clips = 1
    try:
        font_size = int(font_size or DEFAULT_FONT_SIZE)
    except (TypeError, ValueError):
        font_size = DEFAULT_FONT_SIZE
    return {
        "clip_length": clip_length,
        "num_clips": max(1, num_clips),
        "vertical_style": vertical_style or "Blur background",
        "add_subtitles": bool(add_subtitles),
        "font": font or DEFAULT_FONT,
        "subtitle_style": subtitle_style or DEFAULT_SUBTITLE_STYLE,
        "font_size": font_size,
        "whisper_model": whisper_model or DEFAULT_WHISPER_MODEL,
        "selection_method": selection_method or DEFAULT_SELECTION_METHOD,
        "llm_model": (str(llm_model).strip() or None) if llm_model else None,
        "show_title": bool(show_title),
        "title_position": SAVED_SETTINGS.get("title_position") or "top",
        "add_emojis": bool(add_emojis),
        "emoji_amount": emoji_amount or DEFAULT_EMOJI_AMOUNT,
    }


def _save_from_ui(*args):
    """Persist the current UI values; never raises."""
    try:
        save_settings(_settings_payload(*args))
        SAVED_SETTINGS.clear()
        SAVED_SETTINGS.update(load_settings())
    except Exception:
        pass


def _player_value(video_path):
    """Path for the player, or None for very large files (Part 1 rule)."""
    try:
        size = os.path.getsize(video_path)
    except OSError:
        size = 0
    return None if size > LARGE_VIDEO_BYTES else video_path


def _has_cached_transcript(video_path, model_size):
    """Whether a final transcript JSON for this video/model already exists."""
    try:
        stem = os.path.splitext(os.path.basename(video_path))[0]
        path = os.path.join(OUTPUT_DIR, "transcripts", stem + ".json")
        if not os.path.isfile(path):
            return False
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("model") == model_size and bool(data.get("segments"))
    except Exception:
        return False


# Output order for the one-click pipeline (see create_shorts_one_click).
ONE_CLICK_OUTPUTS = [
    "video_player", "status_box", "video_state", "transcript_box",
    "transcript_state", "clip_gallery", "clip_times", "all_clips_state",
    "page_state", "page_label", "num_clips",
]


def _one_click_yield(**overrides):
    """Build a one-click output tuple, skipping anything not provided.

    ``status`` is accepted as a short alias for the ``status_box`` output.
    """
    if "status" in overrides:
        overrides["status_box"] = overrides.pop("status")
    values = {name: gr.skip() for name in ONE_CLICK_OUTPUTS}
    values.update(overrides)
    return tuple(values[name] for name in ONE_CLICK_OUTPUTS)


def _ensure_dirs() -> None:
    """Create output folders if they don't exist (never raises)."""
    try:
        os.makedirs(DOWNLOAD_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "transcripts"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "audio"), exist_ok=True)
        os.makedirs(CLIPS_DIR, exist_ok=True)
    except OSError:
        pass  # a later step will surface any real permission problem


def _uploaded_path(uploaded) -> str | None:
    """Normalize whatever Gradio hands us for a file upload into a path."""
    if uploaded is None:
        return None
    if isinstance(uploaded, str):
        return uploaded or None
    if isinstance(uploaded, (list, tuple)):
        return _uploaded_path(uploaded[0]) if uploaded else None
    for attr in ("name", "path", "file_path"):
        value = getattr(uploaded, attr, None)
        if isinstance(value, str) and value:
            return value
    return None


def _format_size(num_bytes: float) -> str:
    """Human-readable file size."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} TB"


def _format_duration(seconds: float | None) -> str:
    """Format seconds as HH:MM:SS."""
    if seconds is None:
        return "unknown"
    total = int(round(max(0.0, float(seconds))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_elapsed(seconds: float) -> str:
    """Human-readable elapsed time."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.1f}s"
    hours = minutes // 60
    minutes %= 60
    return f"{hours}h {minutes}m {secs:.0f}s"


# --- Part 4 helpers ----------------------------------------------------

def _disk_space_warning() -> str | None:
    """Warn when the download folder's drive has less than 10 GB free."""
    try:
        usage = shutil.disk_usage(os.path.abspath(DOWNLOAD_DIR))
    except OSError:
        try:
            usage = shutil.disk_usage(os.path.abspath("."))
        except OSError:
            return None
    if usage.free < MIN_FREE_DISK_BYTES:
        return (
            f"Warning: only {_format_size(usage.free)} free on disk. "
            "A 1-3 hour video download may need several GB, so free up "
            "space if possible."
        )
    return None


def _is_within(path: str, folder: str) -> bool:
    """Whether ``path`` is inside ``folder`` (after resolving both)."""
    try:
        path = os.path.abspath(path)
        folder = os.path.abspath(folder)
        return os.path.commonpath([path, folder]) == folder
    except (OSError, ValueError):
        return False


def _remove_tree(path: str) -> int:
    """Delete a folder tree and return how many bytes were freed."""
    if not os.path.isdir(path):
        return 0
    freed = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                freed += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)
    return freed


def _clip_caption(clip: dict) -> str:
    """Short caption shown under a gallery video (Part 5 adds AI title/score)."""
    caption = (
        f"Clip {clip.get('index')}: "
        f"{_format_duration(clip.get('start'))} - "
        f"{_format_duration(clip.get('end'))}"
    )
    title = str(clip.get("title") or "").strip()
    if title:
        caption += f" | {title}"
    final_score = clip.get("final_score")
    if isinstance(final_score, (int, float)):
        caption += f" | final {float(final_score):.1f}/10"
    else:
        llm_score = clip.get("llm_score")
        if isinstance(llm_score, (int, float)):
            caption += f" | AI {float(llm_score):.1f}/10"
        else:
            score = clip.get("score")
            if isinstance(score, (int, float)):
                caption += f" | score {score:.2f}"
    if clip.get("skipped"):
        caption += " (already existed)"
    return caption


def _gallery_items(clips) -> list[tuple[str, str]]:
    """Gallery entries for clips that produced a usable file."""
    items = []
    for clip in clips or []:
        path = clip.get("path") if isinstance(clip, dict) else None
        if path and os.path.isfile(path):
            items.append((path, _clip_caption(clip)))
    return items


def _clips_text(clips) -> str:
    """One line per clip with its file path, times, and AI title/score."""
    lines = []
    for clip in clips or []:
        if not isinstance(clip, dict):
            continue
        times = (
            f"{_format_duration(clip.get('start'))} - "
            f"{_format_duration(clip.get('end'))}"
        )
        if clip.get("path"):
            details = [clip["path"], times]
            title = str(clip.get("title") or "").strip()
            if title:
                details.append(title)
            llm_score = clip.get("llm_score")
            final_score = clip.get("final_score")
            if isinstance(final_score, (int, float)):
                details.append(f"final {float(final_score):.1f}/10")
            elif isinstance(llm_score, (int, float)):
                details.append(f"AI {float(llm_score):.1f}/10")
            else:
                score = clip.get("score")
                if isinstance(score, (int, float)):
                    details.append(f"score {score:.2f}")
            suffix = " (already existed)" if clip.get("skipped") else ""
            lines.append("  |  ".join(details) + suffix)
        elif clip.get("error"):
            error = " ".join(str(clip["error"]).split())[:300]
            lines.append(
                f"Clip {clip.get('index')}: FAILED ({times}) - {error}"
            )
    return "\n".join(lines) if lines else "No clips yet."


def _page_slice(clips, page):
    """Return ``(gallery_items, page_index, label)`` for one results page."""
    clips = [c for c in (clips or []) if isinstance(c, dict)]
    total = len(clips)
    pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    try:
        page = int(page or 0)
    except (TypeError, ValueError):
        page = 0
    page = max(0, min(page, pages - 1))

    start = page * PAGE_SIZE
    items = _gallery_items(clips[start:start + PAGE_SIZE])
    if total == 0:
        label = "No clips yet."
    else:
        label = (
            f"Page {page + 1} of {pages} — showing clips "
            f"{start + 1}-{min(start + PAGE_SIZE, total)} of {total}"
        )
    return items, page, label


def _probe_duration(video_path: str) -> float | None:
    """Get duration in seconds via ffprobe; None if unavailable."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0:
            lines = (proc.stdout or "").strip().splitlines()
            if lines and lines[0].strip():
                return float(lines[0].strip())
    except Exception:
        pass
    return None


def _clip_slider_update(transcript, clip_length, current_value=None, reset=False):
    """Build the "Number of clips" slider update for a transcript.

    The maximum is how many ``clip_length`` windows fit in the video. When the
    video is shorter than the slider's normal minimum (5), the slider is
    reduced to the maximum instead (and a note is returned for the status
    box). Returns ``(update, note_or_None)``.
    """
    duration = float((transcript or {}).get("duration") or 0.0)
    if duration <= 0:
        return gr.skip(), None

    try:
        clip_length = int(clip_length or DEFAULT_CLIP_LENGTH)
    except (TypeError, ValueError):
        clip_length = DEFAULT_CLIP_LENGTH
    max_clips = get_max_clips(duration, clip_length)

    if max_clips < MIN_CLIP_COUNT:
        # A Slider needs minimum < maximum, so use 0..1 for a single clip.
        update = gr.update(
            minimum=0 if max_clips == 1 else 1,
            maximum=max_clips,
            value=max_clips,
            step=1,
        )
        note = (
            f"Note: this video only fits {max_clips} clip(s) at {clip_length}s, "
            f"so the clip count was set to {max_clips}."
        )
        return update, note

    if reset or current_value is None:
        value = MIN_CLIP_COUNT
    else:
        try:
            value = int(current_value)
        except (TypeError, ValueError):
            value = MIN_CLIP_COUNT
    value = max(MIN_CLIP_COUNT, min(value, max_clips))
    return gr.update(
        minimum=MIN_CLIP_COUNT, maximum=max_clips, value=value, step=1
    ), None


def update_clip_count(transcript, clip_length, current_value):
    """React to a "Clip length" change by updating the slider's maximum."""
    try:
        update, note = _clip_slider_update(
            transcript, clip_length, current_value, reset=False
        )
        return update, (note if note else gr.skip())
    except Exception as e:  # never let the app crash
        return gr.skip(), f"Error: {e}"


# --- Part 5: smart selection UI ---------------------------------------

def _preferred_model(models):
    """Pick the saved Ollama model when it is installed, else the first one."""
    try:
        saved = SAVED_SETTINGS.get("llm_model")
    except Exception:
        saved = None
    if saved and saved in models:
        return saved
    return models[0] if models else None


def _ollama_status(models):
    """Build the model dropdown update and a clear status message."""
    if not is_ollama_running():
        return (
            gr.update(choices=[], value=None, visible=True),
            "Warning: Ollama is not running at http://localhost:11434. "
            "Start it with `ollama serve`, then click Refresh models. "
            "Smart selection will fall back to fast selection.",
        )
    if not models:
        return (
            gr.update(choices=[], value=None, visible=True),
            "Warning: Ollama is running but no models are installed. "
            "Run e.g. `ollama pull qwen2.5:7b`, then click Refresh models.",
        )
    return (
        gr.update(choices=models, value=_preferred_model(models), visible=True),
        f"Ollama ready. {len(models)} model(s) available: "
        f"{', '.join(models)}.",
    )


def select_clip_method(method_label):
    """Show the Ollama controls only for "Smart (local AI)"."""
    try:
        if SELECTION_METHODS.get(method_label) != "smart":
            return gr.update(visible=False), gr.update(visible=False), gr.skip()

        dropdown, message = _ollama_status(list_models())
        return dropdown, gr.update(visible=True), message
    except Exception as e:  # never let the app crash
        return (
            gr.update(visible=True),
            gr.update(visible=True),
            f"Error while checking Ollama: {e}",
        )


def refresh_ollama_models(current_model=None):
    """Refresh the installed-model dropdown (Refresh models button)."""
    try:
        models = list_models()
        dropdown, message = _ollama_status(models)
        if models:
            value = current_model if current_model in models else models[0]
            dropdown = gr.update(choices=models, value=value, visible=True)
        return dropdown, message
    except Exception as e:  # never let the app crash
        return gr.update(), f"Error while checking Ollama: {e}"


def load_video(url, uploaded):
    """Handle the "Load Video" click (Part 1 + long-file handling).

    Generator streaming progress into the status box. URL takes priority;
    else use the uploaded local file. Everything wrapped in try/except so
    the app never crashes. Stores the loaded path in `gr.State` (3rd output);
    the transcript box/state are cleared because they belong to the old video.

    If the file is larger than 500 MB it is NOT pushed into the player;
    the status box shows file name, duration, and size instead (the path is
    still stored in state so transcription can use it).
    """
    try:
        _ensure_dirs()
        url = (url or "").strip()

        if url:
            # Part 4: warn early when the disk is nearly full.
            warning = _disk_space_warning()
            prefix = f"{warning}\n" if warning else ""
            yield gr.skip(), (
                f"{prefix}Downloading video from YouTube..."
            ), gr.skip(), "", None
            video_path = download_video(url, output_dir=DOWNLOAD_DIR)
            status = (
                f"{prefix}Downloaded video from YouTube.\n"
                f"Saved to: {video_path}"
            )
        else:
            local_path = _uploaded_path(uploaded)
            if not local_path:
                yield gr.skip(), (
                    "No YouTube URL provided and no local video uploaded. "
                    "Enter a URL or upload a video file."
                ), None, "", None
                return
            if not os.path.isfile(local_path):
                yield gr.skip(), f"Uploaded file not found: {local_path}", None, "", None
                return
            video_path = local_path
            status = f"Using uploaded local video.\nPath: {video_path}"

        yield gr.skip(), f"{status}\nLoading player...", gr.skip(), "", None

        # Part 1 placeholder: later parts can chain on the loaded video.

        # --- Long-video safety: don't push >500 MB into the player ----
        try:
            size_bytes = os.path.getsize(video_path)
        except OSError:
            size_bytes = 0
        name = os.path.basename(video_path)
        duration = _probe_duration(video_path)
        size_str = _format_size(size_bytes)
        duration_str = _format_duration(duration)

        if size_bytes > LARGE_VIDEO_BYTES:
            big = (
                "OK: large video loaded (not shown in player to avoid memory issues).\n"
                f"Name: {name}\n"
                f"Duration: {duration_str}\n"
                f"Size: {size_str}"
            )
            # video output = None (not pushed into player); still saved in state
            yield None, big, video_path, "", None
        else:
            yield video_path, f"OK: video loaded.\n{status}", video_path, "", None
    except Exception as e:  # never let the app crash
        yield gr.skip(), f"Error: {e}", None, "", None


def transcribe(video_path, model_size, clip_length, progress=gr.Progress()):
    """Handle the "Transcribe" click (Part 2 + Part 4 resume/cancel).

    Uses the video path stored in `gr.State`. Streams status; reports
    transcription progress (percent, elapsed, ETA) through `gr.Progress`.
    Chunk checkpoints let a cancelled or interrupted run resume later. On
    success the transcript dict is stored in `gr.State` and the "Number of
    clips" slider is updated from the video duration and clip length.
    """
    try:
        _ensure_dirs()
        CANCEL_EVENT.clear()

        if not video_path:
            yield gr.skip(), "No video loaded yet. Click \"Load Video\" first.", gr.skip(), gr.skip()
            return
        if not os.path.isfile(video_path):
            yield gr.skip(), f"Loaded video file not found: {video_path}", gr.skip(), gr.skip()
            return

        model_size = model_size or DEFAULT_WHISPER_MODEL
        yield gr.skip(), (
            f"Transcribing with Whisper model '{model_size}'...\n"
            "Long videos are processed in 10-minute chunks and can resume."
        ), gr.skip(), gr.skip()
        progress(0.0, desc="Transcribing...")

        def _on_progress(percent: float, message: str | None = None) -> None:
            pct = max(0.0, min(1.0, float(percent)))
            try:
                progress(
                    pct,
                    desc=message or f"Transcribing... {int(pct * 100)}%",
                )
            except Exception:
                pass

        start = time.perf_counter()
        result = transcribe_video(
            video_path,
            model_size=model_size,
            progress_callback=_on_progress,
            should_cancel=CANCEL_EVENT.is_set,
        )
        elapsed = time.perf_counter() - start

        if result.get("cancelled"):
            done = len(result.get("segments") or [])
            yield gr.skip(), (
                "Transcription cancelled. Finished chunks are saved, so "
                "clicking Transcribe again resumes from the last chunk.\n"
                f"Segments finished so far: {done}. "
                f"Elapsed time: {_format_elapsed(elapsed)}."
            ), gr.skip(), gr.skip()
            return

        formatted = format_transcript(result)
        language = result.get("language") or "unknown"
        progress(1.0, desc="Done")

        slider_update, clip_note = _clip_slider_update(
            result, clip_length, reset=True
        )
        status = (
            f"Transcription complete. Detected language: {language}. "
            f"Elapsed time: {_format_elapsed(elapsed)}.\n"
            f"{get_device_info()}"
        )
        if clip_note:
            status += f"\n{clip_note}"

        yield formatted, status, result, slider_update
    except Exception as e:  # never let the app crash
        yield gr.skip(), f"Error: {e}", gr.skip(), gr.skip()


def generate_shorts(video_path, transcript, clip_length, num_clips, style,
                    subtitles_enabled, font, subtitle_style, font_size,
                    selection_method=DEFAULT_SELECTION_METHOD, llm_model=None,
                    show_title=False, whisper_model=DEFAULT_WHISPER_MODEL,
                    emojis_enabled=False, emoji_amount=DEFAULT_EMOJI_AMOUNT,
                    progress=gr.Progress()):
    """Handle the "Generate Shorts" click (Parts 3A + 3B + 4 + 5 + 6).

    Selects the best windows spread across the transcript, cuts them with
    ffmpeg into 1080x1920 MP4s, optionally burns in word-timed subtitles and
    the clip title, and shows the results in a paged gallery plus a text list
    of every clip file and its times.

    Part 4: clips already on disk are reused, a failed clip doesn't stop the
    rest, and the Cancel button stops before the next clip. Progress goes
    through `gr.Progress`; errors go to the status box.

    Part 5: ``selection_method="smart"`` asks the chosen Ollama model to
    score and title the clips (the Whisper model is unloaded first to free
    VRAM). If Ollama is unavailable the app warns and falls back to the fast
    keyword heuristic.

    Part 6: the current control values are saved to ``settings.json`` and
    ``show_title`` burns the clip title into the video.

    Part 8: ``emojis_enabled`` adds emoji stickers to each clip; the amount
    dropdown (Few / Normal / Many) sets how many.
    """
    try:
        _ensure_dirs()
        CANCEL_EVENT.clear()

        # Part 6: remember what the user chose for next time.
        _save_from_ui(
            clip_length, num_clips, style, subtitles_enabled, font,
            subtitle_style, font_size, whisper_model, selection_method,
            llm_model, show_title, emojis_enabled, emoji_amount,
        )

        if not video_path or not os.path.isfile(video_path):
            yield gr.skip(), gr.skip(), (
                "No video loaded yet. Click \"Load Video\" first."
            ), gr.skip(), gr.skip(), gr.skip()
            return
        if not transcript or not transcript.get("segments"):
            yield gr.skip(), gr.skip(), (
                "No transcript yet. Click \"Transcribe\" first."
            ), gr.skip(), gr.skip(), gr.skip()
            return

        try:
            clip_length = int(clip_length or DEFAULT_CLIP_LENGTH)
        except (TypeError, ValueError):
            clip_length = DEFAULT_CLIP_LENGTH
        max_clips = get_max_clips(
            float(transcript.get("duration") or 0.0), clip_length
        )
        try:
            wanted = int(num_clips or 1)
        except (TypeError, ValueError):
            wanted = 1
        wanted = max(1, min(wanted, max_clips))

        mode = VERTICAL_MODES.get(style, "blur")
        subtitles_enabled = bool(subtitles_enabled)
        font = font or DEFAULT_FONT
        subtitle_style = subtitle_style or DEFAULT_SUBTITLE_STYLE
        try:
            font_size = int(font_size or DEFAULT_FONT_SIZE)
        except (TypeError, ValueError):
            font_size = DEFAULT_FONT_SIZE
        font_size = max(50, min(120, font_size))

        # --- Part 5: smart vs fast selection --------------------------
        method = SELECTION_METHODS.get(selection_method, "fast")
        llm_model = (llm_model or "").strip() or None
        selection_notes = []
        smart = method == "smart"
        if smart:
            if not llm_model:
                selection_notes.append(
                    "Smart selection needs an Ollama model; using fast "
                    "selection instead."
                )
                smart = False
            elif not is_ollama_running():
                selection_notes.append(
                    "Ollama is not running; using fast selection instead."
                )
                smart = False

        selection_label = (
            f"smart selection with {llm_model}" if smart else "fast selection"
        )
        initial_status = (
            f"Selecting clips ({selection_label}) and rendering {wanted} "
            f"short(s) at {clip_length}s ({style or 'Blur background'}, "
            f"subtitles {'on' if subtitles_enabled else 'off'})..."
        )
        if selection_notes:
            initial_status = "\n".join(selection_notes) + "\n" + initial_status

        yield gr.skip(), gr.skip(), initial_status, gr.skip(), gr.skip(), gr.skip()
        progress(0.0, desc="Generating shorts...")

        def _on_progress(fraction, desc=None) -> None:
            try:
                pct = max(0.0, min(1.0, float(fraction)))
                progress(pct, desc=desc or "Generating shorts...")
            except Exception:
                pass

        # Free GPU memory before the local AI model loads (Part 5).
        if smart:
            unload_whisper()

        start = time.perf_counter()
        clips = generate_clips(
            video_path,
            transcript,
            clip_length,
            wanted,
            mode,
            output_dir=CLIPS_DIR,
            progress=_on_progress,
            font=font,
            style_preset=subtitle_style,
            subtitles_enabled=subtitles_enabled,
            font_size=font_size,
            should_cancel=CANCEL_EVENT.is_set,
            selection_method="smart" if smart else "fast",
            llm_model=llm_model if smart else None,
            show_title=bool(show_title),
            emoji_max=(
                EMOJI_AMOUNTS.get(emoji_amount, EMOJI_AMOUNTS[DEFAULT_EMOJI_AMOUNT])
                if emojis_enabled else 0
            ),
        )
        elapsed = time.perf_counter() - start
        cancelled = CANCEL_EVENT.is_set()

        # Raw AI subscores go to the terminal to make scoring easy to debug.
        if smart:
            for clip in clips:
                raw = [clip.get(k) for k in ("hook", "completeness", "interest")]
                if not all(isinstance(v, (int, float)) for v in raw):
                    continue
                print(
                    f"[app] clip {clip.get('index')}: "
                    f"hook={float(raw[0]):.1f} "
                    f"completeness={float(raw[1]):.1f} "
                    f"interest={float(raw[2]):.1f} "
                    f"final={float(clip.get('final_score') or 0.0):.1f}",
                    flush=True,
                )

        if not clips:
            if cancelled:
                message = "Cancelled before any clip was rendered."
            else:
                message = (
                    "No clips could be selected from this transcript. Try a "
                    "longer video or a different clip length."
                )
            if selection_notes:
                message = "\n".join(selection_notes) + "\n" + message
            yield gr.skip(), gr.skip(), message, gr.skip(), gr.skip(), gr.skip()
            return

        successes = [c for c in clips if c.get("path")]
        failures = [c for c in clips if c.get("error")]
        reused = sum(1 for c in successes if c.get("skipped"))

        items, page_number, page_label = _page_slice(clips, 0)
        all_clips_text = _clips_text(clips)

        if subtitles_enabled:
            subtitle_status = (
                f"Subtitles: {font} / {subtitle_style}, {font_size}px."
            )
        else:
            subtitle_status = "Subtitles: off."
        if show_title:
            subtitle_status += " Title overlay: on."

        status_lines = [
            f"Generated {len(successes)} of {len(clips)} short(s) at "
            f"{clip_length}s in {_format_elapsed(elapsed)}.",
            f"Vertical style: {style or 'Blur background'}.",
            subtitle_status,
        ]
        if smart:
            status_lines.append(
                f"Clip selection: Smart (local AI, {llm_model})."
            )
            if not any("llm_score" in c for c in clips):
                status_lines.append(
                    "AI scoring failed; fell back to fast selection."
                )
        else:
            status_lines.append("Clip selection: Fast (keywords).")
        if selection_notes:
            status_lines.extend(selection_notes)
        if reused:
            status_lines.append(
                f"Reused {reused} clip(s) that already existed on disk."
            )
        if cancelled:
            status_lines.append(
                f"Cancelled: stopped after {len(clips)} clip(s). "
                "Click Generate again to continue where it left off."
            )
        if failures:
            status_lines.append(
                f"{len(failures)} clip(s) failed; details are in the clip list."
            )
            for clip in failures[:3]:
                error = " ".join(str(clip.get("error", "")).split())[:160]
                status_lines.append(f"ERROR clip {clip.get('index')}: {error}")

        yield (
            items,
            all_clips_text,
            "\n".join(status_lines),
            clips,
            page_number,
            page_label,
        )
    except Exception as e:  # never let the app crash
        yield gr.skip(), gr.skip(), f"Error: {e}", gr.skip(), gr.skip(), gr.skip()


# --- Part 6: reset settings + one-click pipeline ----------------------

def reset_settings(transcript=None):
    """Reset every control to its default and save the defaults.

    Returns 14 outputs (13 controls + the status box) so the UI can update
    in one click. Never raises.
    """
    try:
        defaults = dict(DEFAULT_SETTINGS)
        save_settings(defaults)
        SAVED_SETTINGS.clear()
        SAVED_SETTINGS.update(defaults)

        if transcript:
            num_update, _note = _clip_slider_update(
                transcript, defaults["clip_length"],
                defaults["num_clips"], reset=True,
            )
        else:
            num_update = gr.update(
                minimum=1, maximum=5,
                value=defaults["num_clips"], step=1,
            )

        return (
            gr.update(value=defaults["clip_length"]),
            num_update,
            gr.update(value=defaults["vertical_style"]),
            gr.update(value=defaults["add_subtitles"]),
            gr.update(value=defaults["font"]),
            gr.update(value=defaults["subtitle_style"]),
            gr.update(value=defaults["font_size"]),
            gr.update(value=defaults["whisper_model"]),
            gr.update(value=defaults["selection_method"]),
            gr.update(value=None, visible=False),
            gr.update(value=defaults["show_title"]),
            gr.update(value=defaults["add_emojis"]),
            gr.update(value=defaults["emoji_amount"]),
            "Settings reset to defaults.",
        )
    except Exception as e:  # never let the app crash
        return (gr.skip(),) * 13 + (f"Error: {e}",)


def create_shorts_one_click(url, uploaded, video_state, clip_length, num_clips,
                            style, subtitles_enabled, font, subtitle_style,
                            font_size, whisper_model, selection_method,
                            llm_model, show_title, emojis_enabled=False,
                            emoji_amount=DEFAULT_EMOJI_AMOUNT,
                            progress=gr.Progress()):
    """One-click pipeline: download/upload -> transcribe -> select -> render.

    Runs the whole flow in order with the current settings (which are saved):
    download the URL (or use the uploaded / already loaded video), transcribe
    (cached transcripts are reused), select clips, render them, and show the
    results. Each stage is reported in the Status box, Cancel is respected
    between stages and inside transcription/rendering, and any error is shown
    in the Status box instead of crashing the app.
    """
    try:
        _ensure_dirs()
        CANCEL_EVENT.clear()
        _save_from_ui(
            clip_length, num_clips, style, subtitles_enabled, font,
            subtitle_style, font_size, whisper_model, selection_method,
            llm_model, show_title, emojis_enabled, emoji_amount,
        )

        # --- Stage 1/4: get a video ---------------------------------
        url = (url or "").strip()
        video_path = None
        if url:
            warning = _disk_space_warning()
            prefix = f"{warning}\n" if warning else ""
            yield _one_click_yield(
                status=f"{prefix}Stage 1/4: Downloading video...",
            )
            progress(0.02, desc="Downloading...")
            video_path = download_video(url, output_dir=DOWNLOAD_DIR)
        else:
            video_path = _uploaded_path(uploaded) or (video_state or None)
            if not video_path or not os.path.isfile(video_path):
                yield _one_click_yield(status=(
                    "No YouTube URL, uploaded file, or loaded video. Paste a "
                    "link, upload a video, or click Load Video first."
                ))
                return
            yield _one_click_yield(
                status=f"Stage 1/4: Using {os.path.basename(video_path)}.",
            )

        player = _player_value(video_path)
        if CANCEL_EVENT.is_set():
            yield _one_click_yield(
                status="Cancelled before transcription.",
                video_player=player, video_state=video_path,
            )
            return

        # --- Stage 2/4: transcribe (cached transcripts are reused) ---
        model_size = whisper_model or DEFAULT_WHISPER_MODEL
        cached = _has_cached_transcript(video_path, model_size)
        note = (
            "Using the cached transcript."
            if cached
            else "Long videos are processed in 10-minute chunks."
        )
        yield _one_click_yield(
            status=(
                f"Stage 2/4: Transcribing with '{model_size}'... {note}"
            ),
            video_player=player, video_state=video_path,
        )
        progress(0.1, desc="Transcribing...")

        def _on_transcribe(percent, message=None):
            try:
                pct = max(0.0, min(1.0, float(percent)))
                progress(
                    0.1 + 0.4 * pct,
                    desc=message or f"Transcribing... {int(pct * 100)}%",
                )
            except Exception:
                pass

        transcript = transcribe_video(
            video_path,
            model_size=model_size,
            progress_callback=_on_transcribe,
            should_cancel=CANCEL_EVENT.is_set,
        )
        formatted = format_transcript(transcript)

        if transcript.get("cancelled"):
            yield _one_click_yield(
                status=(
                    "Transcription cancelled. Finished chunks are saved, so "
                    "click the button again to resume."
                ),
                video_player=player, video_state=video_path,
                transcript_box=formatted, transcript_state=gr.skip(),
            )
            return

        progress(0.5, desc="Transcription complete.")

        if CANCEL_EVENT.is_set():
            yield _one_click_yield(
                status="Cancelled before rendering.",
                video_player=player, video_state=video_path,
                transcript_box=formatted, transcript_state=transcript,
            )
            return

        # --- Stage 3/4 + 4/4: select and render ----------------------
        try:
            clip_length = int(clip_length or DEFAULT_CLIP_LENGTH)
        except (TypeError, ValueError):
            clip_length = DEFAULT_CLIP_LENGTH
        max_clips = get_max_clips(
            float(transcript.get("duration") or 0.0), clip_length
        )
        try:
            wanted = int(num_clips or 1)
        except (TypeError, ValueError):
            wanted = 1
        wanted = max(1, min(wanted, max_clips))

        mode = VERTICAL_MODES.get(style, "blur")
        subtitles_on = bool(subtitles_enabled)
        font = font or DEFAULT_FONT
        subtitle_style = subtitle_style or DEFAULT_SUBTITLE_STYLE
        try:
            font_size = int(font_size or DEFAULT_FONT_SIZE)
        except (TypeError, ValueError):
            font_size = DEFAULT_FONT_SIZE
        font_size = max(50, min(120, font_size))
        show_title = bool(show_title)

        method = SELECTION_METHODS.get(selection_method, "fast")
        llm_model_clean = (llm_model or "").strip() or None
        selection_notes = []
        smart = method == "smart"
        if smart:
            if not llm_model_clean:
                selection_notes.append(
                    "Smart selection needs an Ollama model; using fast "
                    "selection instead."
                )
                smart = False
            elif not is_ollama_running():
                selection_notes.append(
                    "Ollama is not running; using fast selection instead."
                )
                smart = False

        prefix = ("\n".join(selection_notes) + "\n") if selection_notes else ""
        yield _one_click_yield(
            status=(
                f"{prefix}Stage 3/4: Selecting clips, then Stage 4/4: "
                f"rendering {wanted} short(s) at {clip_length}s..."
            ),
            video_player=player, video_state=video_path,
            transcript_box=formatted, transcript_state=transcript,
            num_clips=gr.update(value=wanted, maximum=max(1, max_clips)),
        )

        def _on_render(fraction, desc=None):
            try:
                pct = max(0.0, min(1.0, float(fraction)))
                progress(0.5 + 0.5 * pct, desc=desc or "Rendering clips...")
            except Exception:
                pass

        if smart:
            unload_whisper()

        clips = generate_clips(
            video_path, transcript, clip_length, wanted, mode,
            output_dir=CLIPS_DIR,
            progress=_on_render,
            font=font,
            style_preset=subtitle_style,
            subtitles_enabled=subtitles_on,
            font_size=font_size,
            should_cancel=CANCEL_EVENT.is_set,
            selection_method="smart" if smart else "fast",
            llm_model=llm_model_clean if smart else None,
            show_title=show_title,
            emoji_max=(
                EMOJI_AMOUNTS.get(emoji_amount, EMOJI_AMOUNTS[DEFAULT_EMOJI_AMOUNT])
                if emojis_enabled else 0
            ),
        )
        cancelled = CANCEL_EVENT.is_set()

        if not clips:
            message = (
                "Cancelled before any clip was rendered." if cancelled
                else "No clips could be selected. Try a longer video or a "
                     "different clip length."
            )
            if selection_notes:
                message = "\n".join(selection_notes) + "\n" + message
            yield _one_click_yield(
                status=message,
                video_player=player, video_state=video_path,
                transcript_box=formatted, transcript_state=transcript,
            )
            return

        items, page_number, page_label_text = _page_slice(clips, 0)
        all_clips_text = _clips_text(clips)
        successes = [c for c in clips if c.get("path")]
        failures = [c for c in clips if c.get("error")]

        lines = [
            f"Done: {len(successes)} of {len(clips)} short(s) at "
            f"{clip_length}s.",
            f"Vertical style: {style or 'Blur background'}.",
            f"Subtitles: {'on' if subtitles_on else 'off'}"
            + (", title overlay on." if show_title else "."),
        ]
        if smart:
            lines.append(
                f"Clip selection: Smart (local AI, {llm_model_clean})."
            )
        else:
            lines.append("Clip selection: Fast (keywords).")
        if selection_notes:
            lines.extend(selection_notes)
        if cancelled:
            lines.append(
                "Cancelled; finished clips were kept. Click the button again "
                "to continue."
            )
        if failures:
            lines.append(
                f"{len(failures)} clip(s) failed; details are in the clip list."
            )
        progress(1.0, desc="Done")

        yield _one_click_yield(
            status="\n".join(lines),
            video_player=player, video_state=video_path,
            transcript_box=formatted, transcript_state=transcript,
            clip_gallery=items, clip_times=all_clips_text,
            all_clips_state=clips, page_state=page_number,
            page_label=page_label_text,
            num_clips=gr.update(value=wanted, maximum=max(1, max_clips)),
        )
    except Exception as e:  # never let the app crash
        yield _one_click_yield(status=f"Error: {e}")


# --- Part 4: cancel, paging, export, cleanup ---------------------------

def cancel_processing():
    """Cancel button: ask the running long job to stop at a safe point.

    Transcription checks between chunks/segments, clip rendering checks
    before each clip, so finished work is never corrupted.
    """
    CANCEL_EVENT.set()
    return (
        "Cancel requested. Transcription stops after the current chunk; clip "
        "rendering stops before the next clip. Finished chunks and clips are "
        "kept, so you can resume by starting the same step again."
    )


def show_page(all_clips, page):
    """Show one page of results in the gallery."""
    try:
        items, page, label = _page_slice(all_clips, page)
        return items, label, page
    except Exception as e:  # never let the app crash
        return gr.skip(), f"Error: {e}", gr.skip()


def show_previous_page(all_clips, page):
    try:
        page = int(page or 0) - 1
    except (TypeError, ValueError):
        page = 0
    return show_page(all_clips, page)


def show_next_page(all_clips, page):
    try:
        page = int(page or 0) + 1
    except (TypeError, ValueError):
        page = 0
    return show_page(all_clips, page)


def export_clips(all_clips):
    """Zip every generated clip into ``outputs/shorts_export.zip``.

    MP4 files are already compressed, so the archive is stored without
    compression (fast, and no size penalty).
    """
    try:
        clips = [
            clip for clip in (all_clips or [])
            if isinstance(clip, dict)
            and clip.get("path")
            and os.path.isfile(clip["path"])
        ]
        if not clips:
            return gr.skip(), "No clips to export. Generate shorts first."

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        tmp_path = EXPORT_ZIP + ".tmp"
        try:
            with zipfile.ZipFile(
                tmp_path, "w", compression=zipfile.ZIP_STORED
            ) as archive:
                for clip in clips:
                    archive.write(
                        clip["path"], arcname=os.path.basename(clip["path"])
                    )
            os.replace(tmp_path, EXPORT_ZIP)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

        size = os.path.getsize(EXPORT_ZIP)
        return os.path.abspath(EXPORT_ZIP), (
            f"Exported {len(clips)} clip(s) to {os.path.abspath(EXPORT_ZIP)} "
            f"({_format_size(size)}, stored without compression)."
        )
    except Exception as e:  # never let the app crash
        return gr.skip(), f"Error while exporting: {e}"


def open_outputs_folder():
    """Open ``outputs/`` in the OS file manager (os.startfile on Windows)."""
    try:
        path = os.path.abspath(OUTPUT_DIR)
        os.makedirs(path, exist_ok=True)
        if os.name == "nt":
            os.startfile(path)  # local desktop app: intentional
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return f"Opened: {path}"
    except Exception as e:  # never let the app crash
        return f"Could not open the outputs folder: {e}"


def cleanup_temp_files(delete_downloaded, video_path):
    """Delete ``outputs/audio`` and partial transcripts; optionally the video.

    Full transcripts and finished clips are kept. The downloaded video is only
    deleted when it actually lives in ``downloads/`` (uploads are never touched).
    """
    try:
        freed = 0
        notes = []

        size = _remove_tree(os.path.join(OUTPUT_DIR, "audio"))
        if size:
            freed += size
            notes.append(f"Deleted extracted audio ({_format_size(size)}).")

        partials = 0
        partial_size = 0
        transcripts_dir = os.path.join(OUTPUT_DIR, "transcripts")
        if os.path.isdir(transcripts_dir):
            for name in os.listdir(transcripts_dir):
                if not name.endswith(".partial.json"):
                    continue
                path = os.path.join(transcripts_dir, name)
                try:
                    partial_size += os.path.getsize(path)
                    os.remove(path)
                    partials += 1
                except OSError as e:
                    notes.append(f"Could not delete {name}: {e}")
        if partials:
            freed += partial_size
            notes.append(
                f"Deleted {partials} partial transcript checkpoint(s) "
                f"({_format_size(partial_size)})."
            )

        clear_video = False
        if delete_downloaded:
            if (
                video_path
                and os.path.isfile(video_path)
                and _is_within(video_path, DOWNLOAD_DIR)
            ):
                try:
                    video_size = os.path.getsize(video_path)
                    os.remove(video_path)
                    freed += video_size
                    clear_video = True
                    notes.append(
                        f"Deleted downloaded video "
                        f"{os.path.basename(video_path)} "
                        f"({_format_size(video_size)})."
                    )
                except OSError as e:
                    notes.append(f"Could not delete the downloaded video: {e}")
            elif video_path:
                notes.append(
                    "Skipped video deletion: the loaded file is not in "
                    f"{os.path.abspath(DOWNLOAD_DIR)}."
                )

        if not notes:
            notes.append("Nothing to clean up.")
        notes.append(f"Total freed: {_format_size(freed)}.")

        if clear_video:
            # The loaded video no longer exists; clear the player and state.
            return "\n".join(notes), None, None, "", None
        return "\n".join(notes), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    except Exception as e:  # never let the app crash
        return f"Error: {e}", gr.skip(), gr.skip(), gr.skip(), gr.skip()


# --- Build the UI ------------------------------------------------------
with gr.Blocks(title="Local Shorts Maker") as demo:
    gr.Markdown(
        "# Local Shorts Maker\n"
        "**Parts 1-6 — Load, transcribe, make vertical shorts, burn in "
        "subtitles, AI clip selection, title overlay, export**"
    )

    with gr.Accordion("How to use", open=False):
        gr.Markdown(
            "1. Paste a YouTube link (or upload a video) and click "
            "**Create Shorts from Link (one click)**.\n"
            "2. The app downloads, transcribes, selects and renders vertical "
            "shorts automatically.\n"
            "3. Adjust clip length, style, subtitles and the title overlay "
            "below if you want to customize.\n"
            "4. Finished MP4s are in `outputs/clips/`; use **Export all clips "
            "as ZIP** to download them."
        )

    # Part 6: the whole pipeline in one click (settings are remembered).
    one_click_button = gr.Button(
        "Create Shorts from Link (one click)",
        variant="primary",
        size="lg",
    )

    # Holds the currently loaded video path for later steps.
    video_state = gr.State(value=None)
    # Holds the transcript dict returned by transcriber.py.
    transcript_state = gr.State(value=None)
    # Part 4: every generated clip (for paging and ZIP export).
    all_clips_state = gr.State(value=[])
    # Part 4: current results page (0-based).
    page_state = gr.State(value=0)

    with gr.Row():
        url_box = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            info="If a URL is given it takes priority over the uploaded file.",
            scale=3,
        )
        file_upload = gr.File(
            label="Optional: upload a local video",
            type="filepath",
            file_count="single",
            file_types=VIDEO_EXTENSIONS,
            scale=2,
        )

    load_button = gr.Button("Load Video", variant="primary")

    video_player = gr.Video(label="Loaded video")

    # --- Part 2: transcription (below the video player) ----------------
    with gr.Row():
        whisper_model = gr.Dropdown(
            choices=WHISPER_MODELS,
            value=_saved_choice(
                "whisper_model", WHISPER_MODELS, DEFAULT_WHISPER_MODEL
            ),
            label="Whisper model",
            info="tiny = fastest, medium = most accurate. First use downloads the model.",
        )

    transcribe_button = gr.Button("Transcribe")

    transcript_box = gr.Textbox(
        label="Transcript",
        value="",
        lines=12,
        interactive=False,
    )

    # --- Part 3A: clip selection + vertical conversion -----------------
    gr.Markdown("## Make vertical shorts\nChoose a clip length and style, then generate.")
    with gr.Row():
        clip_length = gr.Radio(
            choices=CLIP_LENGTHS,
            value=_saved_choice(
                "clip_length", CLIP_LENGTHS, DEFAULT_CLIP_LENGTH
            ),
            label="Clip length (seconds)",
            info="Clips start and end on complete transcript segments.",
        )
        vertical_style = gr.Radio(
            choices=list(VERTICAL_MODES.keys()),
            value=_saved_choice(
                "vertical_style", list(VERTICAL_MODES.keys()),
                "Blur background",
            ),
            label="Vertical style",
            info="Blur background keeps the whole frame visible; crop fills "
                 "the screen. Face tracking crop follows the speaker: best for "
                 "talking-head videos. Falls back to center crop if no face is "
                 "found.",
        )

    num_clips = gr.Slider(
        minimum=1,
        maximum=5,
        value=_saved_int("num_clips", 5, 1, 5),
        step=1,
        label="Number of clips",
        info="Maximum is updated after transcription, based on the video length.",
    )

    # --- Part 5: clip selection method ---------------------------------
    selection_method = gr.Radio(
        choices=list(SELECTION_METHODS.keys()),
        value=_saved_choice(
            "selection_method", list(SELECTION_METHODS.keys()),
            DEFAULT_SELECTION_METHOD,
        ),
        label="Clip selection",
        info="Fast uses keywords and speech density. Smart asks a local "
             "Ollama model to score and title each clip.",
    )
    with gr.Row():
        llm_model = gr.Dropdown(
            choices=[],
            value=(SAVED_SETTINGS.get("llm_model") or None),
            label="Ollama model",
            info="Installed models reported by Ollama (http://localhost:11434).",
            visible=False,
            scale=3,
            allow_custom_value=True,
        )
        refresh_models = gr.Button("Refresh models", visible=False, scale=1)

    # --- Part 3B: burned-in subtitles ----------------------------------
    with gr.Row():
        subtitles_enabled = gr.Checkbox(
            value=bool(SAVED_SETTINGS.get("add_subtitles", True)),
            label="Add subtitles",
            scale=1,
        )
        subtitle_font = gr.Dropdown(
            choices=list(FONT_OPTIONS.keys()),
            value=_saved_choice("font", list(FONT_OPTIONS.keys()), DEFAULT_FONT),
            label="Font",
            info="Falls back to Arial if the font is not installed.",
            scale=2,
        )
        subtitle_style = gr.Dropdown(
            choices=list(STYLE_PRESETS.keys()),
            value=_saved_choice(
                "subtitle_style", list(STYLE_PRESETS.keys()),
                DEFAULT_SUBTITLE_STYLE,
            ),
            label="Subtitle style",
            scale=2,
        )

    font_size = gr.Slider(
        minimum=50,
        maximum=120,
        value=_saved_int("font_size", DEFAULT_FONT_SIZE, 50, 120),
        step=1,
        label="Font size",
        info="Subtitle text size in the 1080x1920 frame.",
    )

    # --- Part 6: title overlay -----------------------------------------
    show_title = gr.Checkbox(
        value=bool(SAVED_SETTINGS.get("show_title", False)),
        label="Show title on video",
        info="Burns the clip title near the top for the first 4 seconds "
             "(uses the AI title with Smart selection).",
    )

    # --- Part 8: emoji stickers ----------------------------------------
    with gr.Row():
        emojis_enabled = gr.Checkbox(
            value=bool(SAVED_SETTINGS.get("add_emojis", False)),
            label="Add emojis",
            info="Stickers for keywords in the clip (downloaded once and "
                 "cached locally).",
            scale=1,
        )
        emoji_amount = gr.Dropdown(
            choices=list(EMOJI_AMOUNTS.keys()),
            value=_saved_choice(
                "emoji_amount", list(EMOJI_AMOUNTS.keys()),
                DEFAULT_EMOJI_AMOUNT,
            ),
            label="Emoji amount",
            info="How many emojis one clip may get.",
            scale=1,
        )

    with gr.Row():
        generate_button = gr.Button(
            "Generate Shorts", variant="primary", scale=3
        )
        reset_button = gr.Button("Reset settings", scale=1)
        cancel_button = gr.Button("Cancel", variant="stop", scale=1)

    clip_gallery = gr.Gallery(
        label="Generated shorts (8 per page)",
        columns=3,
        object_fit="contain",
        allow_preview=True,
    )

    with gr.Row():
        prev_button = gr.Button("← Previous", scale=1)
        page_label = gr.Markdown("No clips yet.")
        next_button = gr.Button("Next →", scale=1)

    clip_times = gr.Textbox(
        label="All clip files and times",
        value="",
        lines=10,
        interactive=False,
    )

    # --- Part 4: export + cleanup --------------------------------------
    gr.Markdown("## Export & cleanup")
    with gr.Row():
        export_button = gr.Button("Export all clips as ZIP")
        open_folder_button = gr.Button("Open outputs folder")
        cleanup_button = gr.Button("Clean up temp files")
    delete_downloaded = gr.Checkbox(
        value=False,
        label="Also delete the downloaded video (only files in downloads/)",
    )
    export_file = gr.File(label="Download ZIP", interactive=False)

    status_box = gr.Textbox(
        label="Status",
        value="",
        lines=5,
        interactive=False,
    )

    load_button.click(
        fn=load_video,
        inputs=[url_box, file_upload],
        outputs=[
            video_player, status_box, video_state, transcript_box, transcript_state
        ],
    )

    # Part 6: one-click pipeline (download -> transcribe -> select -> render).
    one_click_button.click(
        fn=create_shorts_one_click,
        inputs=[
            url_box, file_upload, video_state, clip_length, num_clips,
            vertical_style, subtitles_enabled, subtitle_font, subtitle_style,
            font_size, whisper_model, selection_method, llm_model, show_title,
            emojis_enabled, emoji_amount,
        ],
        outputs=[
            video_player, status_box, video_state, transcript_box,
            transcript_state, clip_gallery, clip_times, all_clips_state,
            page_state, page_label, num_clips,
        ],
    )

    transcribe_button.click(
        fn=transcribe,
        inputs=[video_state, whisper_model, clip_length],
        outputs=[transcript_box, status_box, transcript_state, num_clips],
    )

    # Keep the clip-count maximum in sync with the chosen clip length.
    clip_length.change(
        fn=update_clip_count,
        inputs=[transcript_state, clip_length, num_clips],
        outputs=[num_clips, status_box],
    )

    # Part 5: show Ollama models only when Smart selection is chosen.
    selection_method.change(
        fn=select_clip_method,
        inputs=[selection_method],
        outputs=[llm_model, refresh_models, status_box],
    )

    refresh_models.click(
        fn=refresh_ollama_models,
        inputs=[llm_model],
        outputs=[llm_model, status_box],
    )

    generate_button.click(
        fn=generate_shorts,
        inputs=[
            video_state, transcript_state, clip_length, num_clips,
            vertical_style, subtitles_enabled, subtitle_font, subtitle_style,
            font_size, selection_method, llm_model, show_title, whisper_model,
            emojis_enabled, emoji_amount,
        ],
        outputs=[
            clip_gallery, clip_times, status_box, all_clips_state, page_state,
            page_label,
        ],
    )

    # Part 6: restore every control to its default and save the defaults.
    reset_button.click(
        fn=reset_settings,
        inputs=[transcript_state],
        outputs=[
            clip_length, num_clips, vertical_style, subtitles_enabled,
            subtitle_font, subtitle_style, font_size, whisper_model,
            selection_method, llm_model, show_title, emojis_enabled,
            emoji_amount, status_box,
        ],
    )

    # Part 4: cancel runs as its own listener so it can fire mid-job.
    cancel_button.click(
        fn=cancel_processing,
        inputs=None,
        outputs=[status_box],
        concurrency_limit=None,
    )

    prev_button.click(
        fn=show_previous_page,
        inputs=[all_clips_state, page_state],
        outputs=[clip_gallery, page_label, page_state],
    )

    next_button.click(
        fn=show_next_page,
        inputs=[all_clips_state, page_state],
        outputs=[clip_gallery, page_label, page_state],
    )

    export_button.click(
        fn=export_clips,
        inputs=[all_clips_state],
        outputs=[export_file, status_box],
    )

    open_folder_button.click(
        fn=open_outputs_folder,
        inputs=None,
        outputs=[status_box],
    )

    cleanup_button.click(
        fn=cleanup_temp_files,
        inputs=[delete_downloaded, video_state],
        outputs=[
            status_box, video_player, video_state, transcript_box,
            transcript_state,
        ],
    )

_ensure_dirs()

if __name__ == "__main__":
    # Queue so long transcriptions don't block; allow large local uploads.
    # Different listeners (e.g. Cancel) run concurrently, and Gradio's queue
    # has no job timeout, so 1-3 hour jobs are fine.
    demo.queue()
    demo.launch(max_file_size="5gb")
