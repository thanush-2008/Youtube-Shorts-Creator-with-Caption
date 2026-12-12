"""Download a YouTube video with yt-dlp (Part 1).

Uses yt-dlp's Python API to fetch the best video+audio streams and merge
them into a single mp4 file (requires ffmpeg on your PATH).
"""

import re
import shutil
from pathlib import Path

import yt_dlp

# Characters that are unsafe in file names across Windows / macOS / Linux.
_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Names Windows reserves for devices; can't be used as file names.
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _sanitize_filename(name: str, max_length: int = 150) -> str:
    """Turn an arbitrary title into a safe cross-platform file name.

    - strips OS-unsafe characters (``<>:"/\\|?*`` and control chars)
    - removes ``%`` so it can't clash with yt-dlp's output templates
    - collapses whitespace, trims leading/trailing dots & spaces
    - avoids Windows reserved device names (CON, PRN, ...)
    - caps length and falls back to "video" if nothing usable remains
    """
    name = _UNSAFE_CHARS.sub("", name or "")
    name = name.replace("%", "")
    name = re.sub(r"\s+", " ", name).strip()
    name = name.strip(" .")

    if not name:
        name = "video"

    # Windows blocks reserved names even with an extension (e.g. CON.mp4).
    base = name.split(".")[0].upper()
    if base in _WINDOWS_RESERVED:
        name = "_" + name

    # Leave room for the ".mp4" extension; re-trim after cutting.
    if len(name) > max_length:
        name = name[:max_length].rstrip(" .") or "video"

    return name


def _default_progress_printer(d: dict) -> None:
    """Simple built-in progress hook: print download progress to stderr."""
    import sys
    if d.get("status") == "downloading":
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        downloaded = d.get("downloaded_bytes", 0)
        pct = (downloaded / total * 100) if total else 0.0
        speed = d.get("speed") or 0
        sys.stderr.write(
            f"\rDownloading: {pct:5.1f}%  {downloaded/1_048_576:,.1f} MiB"
            + (f"/{total/1_048_576:,.1f} MiB" if total else "")
            + f"  {speed/1_048_576:,.1f} MiB/s"
        )
        sys.stderr.flush()
    elif d.get("status") == "finished":
        sys.stderr.write("\nDownload finished; merging...\n")


def download_video(
    url: str,
    output_dir: str = "downloads",
    progress_hook=None,
) -> str:
    """Download a video and return the full path of the saved mp4.

    Args:
        url: A valid http(s) video URL (e.g. a YouTube link).
        output_dir: Folder to save into; created if missing.
        progress_hook: Optional callable receiving yt-dlp progress dicts
            (``status``, ``downloaded_bytes``, ``total_bytes`` /
            ``total_bytes_estimate``, ``speed``, ``eta``, ``filename``...).
            Called via yt-dlp's ``progress_hooks``. If omitted, a simple
            progress printer is used. Use it to show download progress.

    Returns:
        The absolute path of the downloaded mp4 file. The file name is
        based on the video title, sanitized for safe cross-platform use.
        Video is capped at 720p (``bestvideo[height<=720]+bestaudio/
        best[height<=720]``) and merged to mp4.

    Raises:
        ValueError: If ``url`` is empty or not a valid http(s) URL.
        RuntimeError: If ffmpeg is missing, the URL can't be read, the
            download fails, or the output file can't be found.
    """
    # --- 1. Validate the URL -------------------------------------------
    if not isinstance(url, str) or not url.strip():
        raise ValueError(
            "No URL provided. Pass a valid http(s) YouTube URL."
        )
    url = url.strip()
    if not re.match(r"^https?://", url, re.IGNORECASE):
        raise ValueError(
            f"Invalid URL {url!r}: expected an http(s) link "
            "(e.g. https://www.youtube.com/watch?v=...)."
        )

    # --- 2. Make sure ffmpeg is available for merging ------------------
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on your PATH. Install ffmpeg "
            "(https://ffmpeg.org) so video+audio can be merged to mp4."
        )

    # --- 3. Create the output folder -----------------------------------
    output_path = Path(output_dir).expanduser()
    try:
        output_path.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(
            f"Could not create output folder {output_path!s}: {e}"
        ) from e
    output_path = output_path.resolve()

    # --- 4. Read metadata first (also validates the URL) ---------------
    probe_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,   # a single video, not a whole playlist
        "skip_download": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except Exception as e:
            raise RuntimeError(
                f"Invalid URL or could not read video info from {url!r}: {e}"
            ) from e

    if not info:
        raise RuntimeError(f"Could not read video info from URL: {url!r}")

    title = _sanitize_filename(
        str(info.get("title") or info.get("id") or "video")
    )
    target = output_path / f"{title}.mp4"

    # --- 5. Download best video+audio (max 720p) and merge to mp4 ------
    # `title` is already sanitized and contains no '%', so it's safe to
    # embed literally; `%(ext)s` is the only template field we use.
    hook = progress_hook if progress_hook is not None else _default_progress_printer

    def _safe_hook(d: dict) -> None:
        try:
            hook(d)
        except Exception:
            pass  # progress reporting must never break the download

    download_opts = {
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]",
        "merge_output_format": "mp4",
        "outtmpl": str(output_path / (title + ".%(ext)s")),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,           # we report progress via progress_hooks
        "progress_hooks": [_safe_hook],  # show download progress through a hook
    }
    with yt_dlp.YoutubeDL(download_opts) as ydl:
        try:
            result = ydl.extract_info(url, download=True)
        except Exception as e:
            raise RuntimeError(f"Download failed for {url!r}: {e}") from e

    # --- 6. Locate the final output file -------------------------------
    candidates: list[Path] = []

    # yt-dlp reports exactly what it produced in `requested_downloads`.
    for item in (result or {}).get("requested_downloads") or []:
        filepath = item.get("filepath") or item.get("_filename")
        if filepath:
            candidates.append(Path(filepath))

    candidates.append(target)  # our predicted name

    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())

    # Last resort: scan the folder for anything matching our title.
    for match in sorted(output_path.glob(title + "*.mp4")):
        if match.exists():
            return str(match.resolve())

    raise RuntimeError(
        "Download appeared to finish but the output file was not found. "
        f"Expected something like: {target}"
    )
