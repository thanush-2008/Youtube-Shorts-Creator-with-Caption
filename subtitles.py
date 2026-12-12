"""Burned-in subtitles (Part 3B).

Builds ASS subtitle files from faster-whisper word timestamps and burns them
into a vertical clip with ffmpeg's ``ass`` filter.

Design notes:
  * ``build_ass`` only keeps words inside the requested clip and shifts their
    times so the clip starts at 0.
  * Lines are short (up to 4 words) and break on punctuation or a pause.
  * Karaoke-style highlighting is done with ASS colour override tags: one
    Dialogue event per word, each showing the whole line with the active word
    in the highlight colour.
  * Font availability is checked against the OS font list; missing fonts fall
    back to Arial.

Everything runs locally with ffmpeg (libass). No extra Python packages.
"""

import os
import re
import shutil
import subprocess
import tempfile

# --- Fonts --------------------------------------------------------------

# Display name -> ASS font family. "Verdana Bold" maps to the Verdana family
# (the presets enable bold) because fontconfig/libass match on family names.
FONT_OPTIONS = {
    "Arial Black": "Arial Black",
    "Impact": "Impact",
    "Verdana Bold": "Verdana",
    "Segoe UI Black": "Segoe UI Black",
    "Bahnschrift": "Bahnschrift",
    "Comic Sans MS": "Comic Sans MS",
    "Trebuchet MS": "Trebuchet MS",
}

FALLBACK_FONT = "Arial"

# Installed font names (normalized) and a flag so a failed lookup is cached.
_installed_fonts = None
_fonts_loaded = False


def _normalize_font_name(name: str) -> str:
    """Lowercase and collapse whitespace for font-name comparisons."""
    return re.sub(r"\s+", " ", str(name or "")).strip().casefold()


def _windows_font_names() -> set[str]:
    """Font face names from the Windows font registry."""
    import winreg

    names = set()
    key_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(root, key_path)
        except OSError:
            continue
        try:
            index = 0
            while True:
                try:
                    value_name, _value, _kind = winreg.EnumValue(key, index)
                except OSError:
                    break
                # Values look like "Arial Black (TrueType)".
                cleaned = re.sub(
                    r"\s*\((?:TrueType|OpenType|Type 1)\)\s*$",
                    "",
                    value_name,
                    flags=re.IGNORECASE,
                )
                if cleaned.strip():
                    names.add(_normalize_font_name(cleaned))
                index += 1
        finally:
            try:
                winreg.CloseKey(key)
            except OSError:
                pass
    return names


def _fontconfig_font_names() -> set[str] | None:
    """Font family names reported by fontconfig (Linux/macOS, if present)."""
    try:
        proc = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True, text=True, timeout=30,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    names = set()
    for line in (proc.stdout or "").splitlines():
        for family in line.split(","):
            if family.strip():
                names.add(_normalize_font_name(family))
    return names


def _get_installed_fonts() -> set[str] | None:
    """Cached set of installed font names, or None if detection is unavailable."""
    global _installed_fonts, _fonts_loaded
    if _fonts_loaded:
        return _installed_fonts

    names = set()
    found_any_source = False

    if os.name == "nt":
        try:
            names |= _windows_font_names()
            found_any_source = True
        except Exception:
            pass

    fc_names = _fontconfig_font_names()
    if fc_names is not None:
        names |= fc_names
        found_any_source = True

    _installed_fonts = names if found_any_source else None
    _fonts_loaded = True
    return _installed_fonts


def is_font_installed(font_name: str) -> bool:
    """Whether ``font_name`` (or its ASS family) is installed.

    If the OS font list cannot be read, assume it is installed and let libass
    do its own fallback rather than forcing Arial unnecessarily.
    """
    installed = _get_installed_fonts()
    if installed is None:
        return True
    family = FONT_OPTIONS.get(font_name, font_name)
    return (
        _normalize_font_name(font_name) in installed
        or _normalize_font_name(family) in installed
    )


def resolve_font(font_name: str) -> str:
    """Return the ASS font family to use, falling back to Arial if missing."""
    font_name = font_name or "Arial Black"
    if not is_font_installed(font_name):
        return FALLBACK_FONT
    return FONT_OPTIONS.get(font_name, font_name)


# --- Subtitle styles ----------------------------------------------------

# Each preset: font size ~80, colours, outline width, and highlight flag.
# Colours are "#RRGGBB"; back_alpha is the ASS alpha for the box/shadow
# (0x00 = opaque, 0xFF = fully transparent).
STYLE_PRESETS = {
    "Classic": {
        "font_size": 80,
        "primary_color": "#FFFFFF",
        "outline_color": "#000000",
        "back_color": "#000000",
        "back_alpha": 0x00,
        "outline": 5,
        "shadow": 2,
        "bold": True,
        "border_style": 1,
        "highlight": False,
        "highlight_color": "#FFFF00",
        "blur": 0,
    },
    "Yellow Bold": {
        "font_size": 80,
        "primary_color": "#FFD400",
        "outline_color": "#000000",
        "back_color": "#000000",
        "back_alpha": 0x00,
        "outline": 5,
        "shadow": 2,
        "bold": True,
        "border_style": 1,
        "highlight": False,
        "highlight_color": "#FFFFFF",
        "blur": 0,
    },
    "Highlight Word": {
        "font_size": 80,
        "primary_color": "#FFFFFF",
        "outline_color": "#000000",
        "back_color": "#000000",
        "back_alpha": 0x00,
        "outline": 4,
        "shadow": 2,
        "bold": True,
        "border_style": 1,
        "highlight": True,
        "highlight_color": "#FFFF00",
        "blur": 0,
    },
    "Boxed": {
        "font_size": 80,
        "primary_color": "#FFFFFF",
        "outline_color": "#000000",
        "back_color": "#000000",
        "back_alpha": 0x80,
        "outline": 2,
        "shadow": 0,
        "bold": True,
        "border_style": 3,
        "highlight": False,
        "highlight_color": "#FFFF00",
        "blur": 0,
    },
    "Neon": {
        "font_size": 80,
        "primary_color": "#00FFFF",
        "outline_color": "#00FFFF",
        "back_color": "#00FFFF",
        "back_alpha": 0x60,
        "outline": 4,
        "shadow": 4,
        "bold": True,
        "border_style": 1,
        "highlight": False,
        "highlight_color": "#FFFFFF",
        "blur": 2,
    },
}

# Lower third: 20% of the 1920px height from the bottom.
DEFAULT_MARGIN_V = int(round(1920 * 0.20))   # 384

PLAY_RES_X = 1080
PLAY_RES_Y = 1920
MAX_WORDS_PER_LINE = 4
PAUSE_BREAK = 0.5      # seconds
PUNCTUATION = ".!?,;:"

# --- Part 6: title overlay ----------------------------------------------
# The title is a second ASS style in the same file, so no extra ffmpeg pass
# is needed. It sits near the top of the frame, is bold white with a thick
# black outline, wraps to at most two lines, and fades in/out over the first
# few seconds of the clip.
TITLE_FONT_SIZE = 70
TITLE_MARGIN_V = int(round(PLAY_RES_Y * 0.12))   # ~230 px from the top
TITLE_SHOW_SECONDS = 4.0
TITLE_FADE_MS = 300
TITLE_OUTLINE = 8
TITLE_MAX_LINES = 2
# Titles equal to one of these (case-insensitive) are placeholders, not real
# titles, so no overlay is drawn for them.
TITLE_SKIP_WORDS = {"", "clip"}


# --- Helpers ------------------------------------------------------------

def _ass_time(seconds: float) -> str:
    """Format seconds as ASS ``H:MM:SS.cc``."""
    centiseconds = int(round(max(0.0, float(seconds)) * 100))
    hours, rem = divmod(centiseconds, 360000)
    minutes, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert ``#RRGGBB`` to ASS ``&HAABBGGRR``."""
    value = str(hex_color or "#FFFFFF").lstrip("#")
    if len(value) != 6:
        value = "FFFFFF"
    try:
        red = int(value[0:2], 16)
        green = int(value[2:4], 16)
        blue = int(value[4:6], 16)
    except ValueError:
        red, green, blue = 255, 255, 255
    alpha = max(0, min(255, int(alpha)))
    return f"&H{alpha:02X}{blue:02X}{green:02X}{red:02X}"


def _escape_text(text: str) -> str:
    """Make a word safe for ASS dialogue text (no override/line-break tags)."""
    text = str(text or "").strip()
    return (
        text.replace("\\", "/")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _wrap_title(text: str, max_lines: int = TITLE_MAX_LINES) -> str:
    """Wrap a title into at most ``max_lines`` balanced ASS lines.

    Words are escaped first, then joined with ASS's hard line break (``\\N``),
    so the overlay never spills past the requested number of lines. A single
    word (or ``max_lines <= 1``) stays on one line.
    """
    words = [w for w in (_escape_text(w) for w in str(text or "").split()) if w]
    if not words:
        return ""
    if len(words) == 1 or max_lines <= 1:
        return " ".join(words)

    lines = []
    remaining = words
    while remaining and len(lines) < max_lines - 1:
        total = sum(len(word) + 1 for word in remaining)
        half = total / 2.0
        acc = 0
        split = len(remaining) - 1
        for index, word in enumerate(remaining[:-1]):
            acc += len(word) + 1
            if acc >= half:
                split = index + 1
                break
        lines.append(" ".join(remaining[:split]))
        remaining = remaining[split:]

    if remaining:
        lines.append(" ".join(remaining))
    return "\\N".join(lines)


def _collect_clip_words(words: list, clip_start: float, clip_end: float) -> list[dict]:
    """Keep words overlapping the clip and shift their times to start at 0."""
    clip_start = max(0.0, float(clip_start))
    clip_end = float(clip_end)
    collected = []

    for word in words or []:
        if not isinstance(word, dict):
            continue
        text = word.get("word", word.get("text", ""))
        try:
            start = float(word.get("start"))
            end = float(word.get("end"))
        except (TypeError, ValueError):
            continue
        text = _escape_text(text)
        if not text or end <= clip_start or start >= clip_end:
            continue

        start = max(start, clip_start)
        end = min(end, clip_end)
        if end <= start:
            end = start + 0.05

        collected.append({
            "start": start - clip_start,
            "end": end - clip_start,
            "word": text,
        })

    collected.sort(key=lambda w: w["start"])
    return collected


def _ends_with_punctuation(text: str) -> bool:
    """Whether a word ends a sentence/clause (ignoring a closing quote)."""
    cleaned = str(text or "").rstrip("\"'")
    return bool(cleaned) and cleaned[-1] in PUNCTUATION


def _group_words(words: list[dict]) -> list[list[dict]]:
    """Group words into short lines (max 4; break on punctuation or a pause)."""
    groups = []
    current = []
    previous_end = None

    for word in words:
        if current and previous_end is not None:
            if word["start"] - previous_end > PAUSE_BREAK:
                groups.append(current)
                current = []

        current.append(word)
        previous_end = word["end"]

        if len(current) >= MAX_WORDS_PER_LINE or _ends_with_punctuation(word["word"]):
            groups.append(current)
            current = []

    if current:
        groups.append(current)
    return groups


def _line_text(group: list[dict], style: dict, active: int | None = None) -> str:
    """Build the dialogue text, optionally colouring one active word."""
    primary = _ass_color(style.get("primary_color", "#FFFFFF"))
    highlight = _ass_color(style.get("highlight_color", "#FFFF00"))
    parts = []

    for index, word in enumerate(group):
        text = word["word"]
        if active is not None and index == active:
            text = f"{{\\c{highlight}&}}{text}{{\\c{primary}&}}"
        parts.append(text)

    line = " ".join(parts)
    blur = int(style.get("blur", 0) or 0)
    if blur > 0:
        line = f"{{\\blur{blur}}}{line}"
    return line


def build_ass(
    words: list,
    clip_start: float,
    clip_end: float,
    style: dict,
    output_path: str,
    title: str | None = None,
    show_title: bool = False,
) -> str:
    """Write an ASS subtitle file for one clip and return its path.

    ``words`` is the transcript's word list (``{"start", "end", "word"}``);
    only words inside ``clip_start``..``clip_end`` are used and their times
    are shifted so the clip starts at 0. ``style`` is a STYLE_PRESETS dict,
    optionally with ``"font"`` and ``"font_size"`` set.

    Part 6: when ``show_title`` is true and ``title`` is a real title (not
    empty or the placeholder ``"Clip"``), a second ASS style called ``Title``
    is written into the same file. It is bold white with a thick black
    outline, sits about 12% from the top, wraps to at most two lines, and is
    shown for the first four seconds with a short fade in/out. If ``words``
    is empty the file contains only the title, so subtitles can stay off
    while the title is still burned in.
    """
    style = dict(style or STYLE_PRESETS["Classic"])
    font = resolve_font(style.get("font") or "Arial Black")
    font_size = int(style.get("font_size") or 80)
    font_size = max(20, min(200, font_size))

    primary = _ass_color(style.get("primary_color", "#FFFFFF"))
    outline_color = _ass_color(style.get("outline_color", "#000000"))
    back_color = _ass_color(
        style.get("back_color", "#000000"),
        alpha=style.get("back_alpha", 0x00),
    )
    bold = -1 if style.get("bold", True) else 0
    border_style = int(style.get("border_style", 1))
    outline_width = float(style.get("outline", 4))
    shadow = float(style.get("shadow", 2))
    margin_v = int(style.get("margin_v", DEFAULT_MARGIN_V))
    highlight = bool(style.get("highlight", False))

    clip_words = _collect_clip_words(words, clip_start, clip_end)
    groups = _group_words(clip_words)

    events = []
    for group in groups:
        if not group:
            continue
        if highlight:
            # One event per word: full line, active word in highlight colour.
            for index, word in enumerate(group):
                start = word["start"]
                if index + 1 < len(group):
                    end = group[index + 1]["start"]
                else:
                    end = max(word["end"], group[-1]["end"])
                if end <= start:
                    end = start + 0.05
                events.append((start, end, _line_text(group, style, active=index)))
        else:
            start = group[0]["start"]
            end = group[-1]["end"]
            if end <= start:
                end = start + 0.05
            events.append((start, end, _line_text(group, style)))

    # --- Part 6: title overlay -----------------------------------------
    clip_duration = max(0.0, float(clip_end) - float(clip_start))
    title_text = ""
    if show_title and clip_duration > 0:
        raw_title = " ".join(str(title or "").split())
        if raw_title and raw_title.strip().casefold() not in TITLE_SKIP_WORDS:
            title_text = _wrap_title(raw_title)

    output_path = str(output_path)
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)

    header = [
        "[Script Info]",
        "Title: Local Shorts Maker subtitles",
        "ScriptType: v4.00+",
        f"PlayResX: {PLAY_RES_X}",
        f"PlayResY: {PLAY_RES_Y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Default,{font},{font_size},{primary},{primary},"
            f"{outline_color},{back_color},{bold},0,0,0,100,100,0,0,"
            f"{border_style},{outline_width},{shadow},2,40,40,{margin_v},1"
        ),
    ]

    if title_text:
        title_primary = _ass_color("#FFFFFF")
        title_outline = _ass_color("#000000")
        title_back = _ass_color("#000000", alpha=0xFF)  # no shadow/box
        header.append(
            f"Style: Title,{font},{TITLE_FONT_SIZE},{title_primary},"
            f"{title_primary},{title_outline},{title_back},-1,0,0,0,"
            f"100,100,0,0,1,{TITLE_OUTLINE},0,8,40,40,{TITLE_MARGIN_V},1"
        )

    header += [
        "",
        "[Events]",
        (
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text"
        ),
    ]

    if title_text:
        title_end = min(TITLE_SHOW_SECONDS, clip_duration)
        if title_end <= 0:
            title_end = clip_duration
        if title_end > 0:
            fade = f"{{\\fad({TITLE_FADE_MS},{TITLE_FADE_MS})}}"
            header.append(
                f"Dialogue: 0,{_ass_time(0)},{_ass_time(title_end)},Title,,"
                f"0,0,0,,{fade}{title_text}"
            )

    for start, end, text in events:
        header.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{text}"
        )

    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(header) + "\n")

    return output_path


# --- Burning subtitles into a video ------------------------------------

_SAFE_FILTER_NAME = re.compile(r"^[A-Za-z0-9._ -]+$")


def _escape_filter_filename(name: str) -> str:
    """Escape a bare file name for use inside an ffmpeg filter argument."""
    return (
        str(name)
        .replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(";", "\\;")
    )


def _prepare_ass_for_filter(ass_path: str):
    """Pick a safe folder/file name for the ffmpeg ``ass`` filter.

    Returns ``(working_directory, file_name, cleanup_directory)``. Most names
    are used directly (ffmpeg runs in the subtitle's folder). Names with
    characters that are hard to escape inside an ffmpeg filter (quotes,
    commas, brackets) are copied to a temporary folder under a safe name;
    ``cleanup_directory`` is then that folder.
    """
    name = os.path.basename(ass_path)
    if _SAFE_FILTER_NAME.match(name):
        return os.path.dirname(ass_path), name, None

    temp_dir = tempfile.mkdtemp(prefix="shorts_subs_")
    safe_path = os.path.join(temp_dir, "subtitles.ass")
    shutil.copyfile(ass_path, safe_path)
    return temp_dir, "subtitles.ass", temp_dir


def burn_subtitles(video_path, ass_path, output_path) -> str:
    """Burn ``ass_path`` into ``video_path`` and save ``output_path``.

    ffmpeg runs with its working directory set to the subtitle folder and only
    the subtitle's file name in the filter, which avoids Windows drive-colon
    and backslash escaping problems. Audio is copied (not re-encoded).
    """
    video_path = os.path.abspath(str(video_path))
    ass_path = os.path.abspath(str(ass_path))
    output_path = os.path.abspath(str(output_path))

    if not os.path.isfile(video_path):
        raise RuntimeError(f"Video file not found: {video_path}")
    if not os.path.isfile(ass_path):
        raise RuntimeError(f"Subtitle file not found: {ass_path}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Reuse clipper's encoder detection (functional NVENC test included).
    from clipper import _detect_video_encoder

    encoder = _detect_video_encoder()
    ass_dir, ass_name, cleanup_dir = _prepare_ass_for_filter(ass_path)
    filter_arg = f"ass=filename='{_escape_filter_filename(ass_name)}'"

    def _command(video_encoder: str) -> list[str]:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_path,
            "-vf", filter_arg,
            "-map", "0:v:0",
            "-map", "0:a?",
            "-c:v", video_encoder,
            "-pix_fmt", "yuv420p",
        ]
        if video_encoder == "h264_nvenc":
            cmd += ["-preset", "p4", "-cq", "23", "-b:v", "0"]
        else:
            cmd += ["-preset", "veryfast", "-crf", "20"]
        cmd += [
            "-c:a", "copy",
            "-movflags", "+faststart",
            output_path,
        ]
        return cmd

    def _run(command: list[str]):
        try:
            return subprocess.run(
                command,
                cwd=ass_dir,
                capture_output=True,
                text=True,
                timeout=3600,
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                "ffmpeg was not found on PATH. Install ffmpeg and try again."
            ) from e
        except Exception as e:
            raise RuntimeError(f"Could not run ffmpeg: {e}") from e

    try:
        proc = _run(_command(encoder))

        # If NVENC fails at runtime, retry once with the software encoder.
        if encoder == "h264_nvenc" and (
            proc.returncode != 0 or not os.path.isfile(output_path)
        ):
            try:
                import clipper
                clipper._video_encoder = "libx264"
            except Exception:
                pass
            proc = _run(_command("libx264"))

        if proc.returncode != 0 or not os.path.isfile(output_path):
            stderr = (proc.stderr or "").strip()
            if len(stderr) > 4000:
                stderr = "..." + stderr[-4000:]
            raise RuntimeError(
                f"ffmpeg failed while burning subtitles into "
                f"{os.path.basename(output_path)} (exit code {proc.returncode}).\n"
                f"{stderr or 'No ffmpeg error output.'}"
            )

        return output_path
    finally:
        if cleanup_dir:
            shutil.rmtree(cleanup_dir, ignore_errors=True)
