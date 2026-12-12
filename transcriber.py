"""Transcribe a video's audio with faster-whisper (Parts 2 & 4).

Flow for long videos:
  1. extract audio with ffmpeg -> 16 kHz mono wav in ``outputs/audio``
     (subprocess, no extra Python libraries),
  2. transcribe that wav (not the video) in 10-minute chunks, adding each
     chunk's offset back to every segment and word timestamp,
  3. after every finished chunk, save a checkpoint JSON in
     ``outputs/transcripts`` (``<video>.<model>.partial.json``) so a
     restarted app can resume instead of starting over,
  4. cache: if a final transcript JSON for this video AND model already
     exists, load it instead of transcribing again.

The loaded Whisper model is cached in a module-level variable. Progress is
reported per segment via an optional ``progress_callback`` (percent, plus a
message with elapsed time and ETA) and printed to the terminal.
"""

import json
import os
import site
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

from faster_whisper import WhisperModel

# --- Module-level model cache (loaded once, reused across calls) --------
_model = None          # cached WhisperModel instance
_model_size = None     # which model_size `_model` was loaded with

# Which device/compute type the cached model actually runs on (for reporting).
_active_device = None        # "cuda" or "cpu"
_active_compute_type = None  # e.g. "float16" / "int8"

# Keep os.add_dll_directory() handles alive for the process lifetime.
_dll_dir_handles = []


def _cuda_available() -> bool:
    """Return True if a CUDA device is visible to CTranslate2."""
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _select_device() -> tuple[str, str]:
    """Pick (device, compute_type) from CUDA availability.

    CUDA -> device="cuda", compute_type="float16".
    CPU  -> device="cpu",  compute_type="int8".
    """
    if _cuda_available():
        return "cuda", "float16"
    return "cpu", "int8"


def _add_nvidia_dll_directories() -> None:
    """On Windows, add pip-installed NVIDIA DLL folders to the DLL search path.

    Adds the ``bin`` folders inside ``site-packages/nvidia/*`` (from the pip
    packages ``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` etc.) via
    ``os.add_dll_directory`` and also prepends them to ``PATH``.
    No-op on non-Windows systems.
    """
    if os.name != "nt" and sys.platform != "win32":
        return

    # Collect site-packages roots (venv, user site, sysconfig purelib).
    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    try:
        purelib = sysconfig.get_paths().get("purelib")
        if purelib:
            roots.append(purelib)
    except Exception:
        pass

    # Find nvidia/<package>/bin folders.
    bin_dirs = []
    for root in roots:
        if not root:
            continue
        nvidia_root = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia_root):
            continue
        try:
            packages = os.listdir(nvidia_root)
        except OSError:
            continue
        for pkg in packages:
            bin_dir = os.path.join(nvidia_root, pkg, "bin")
            if os.path.isdir(bin_dir):
                bin_dirs.append(os.path.normpath(bin_dir))

    # De-duplicate (case-insensitive on Windows) while preserving order.
    seen = set()
    unique_dirs = []
    for d in bin_dirs:
        key = os.path.normcase(d)
        if key not in seen:
            seen.add(key)
            unique_dirs.append(d)

    # Register with the Windows DLL loader; keep the handles alive.
    for d in unique_dirs:
        try:
            _dll_dir_handles.append(os.add_dll_directory(d))
        except (OSError, AttributeError):
            pass

    # Also prepend to PATH (some DLLs are resolved via PATH).
    if unique_dirs:
        existing = os.environ.get("PATH", "")
        current = existing.split(os.pathsep) if existing else []
        current_keys = {os.path.normcase(p) for p in current}
        prepend = [d for d in unique_dirs if os.path.normcase(d) not in current_keys]
        if prepend:
            os.environ["PATH"] = os.pathsep.join(prepend + current)


def _device_label(device: str) -> str:
    """'cuda' -> 'GPU', anything else -> 'CPU'."""
    return "GPU" if device == "cuda" else "CPU"


def _print_device(device: str, compute_type: str) -> None:
    """Print which device and compute type are being used."""
    print(f"Using {_device_label(device)} ({device}, {compute_type})")


def get_device_info() -> str:
    """Human-readable active device, e.g. 'Using GPU (cuda, float16)'."""
    if _active_device is not None:
        device = _active_device
        compute_type = _active_compute_type or ("float16" if device == "cuda" else "int8")
    else:
        device, compute_type = _select_device()
    return f"Using {_device_label(device)} ({device}, {compute_type})"


def _load_model(model_size: str, device: str, compute_type: str) -> WhisperModel:
    """Construct a WhisperModel.

    On Windows, first adds pip-installed NVIDIA DLL folders
    (nvidia-cublas-cu12 / nvidia-cudnn-cu12) to the DLL search path.
    CPU loads get `cpu_threads=os.cpu_count()`; CUDA loads do not.
    """
    # Windows-only; no-op elsewhere. Must run before loading the model.
    _add_nvidia_dll_directories()

    if device == "cpu":
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=os.cpu_count(),
        )
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
    )


def _get_model(
    model_size: str,
    device: str | None = None,
    compute_type: str | None = None,
    force_reload: bool = False,
) -> WhisperModel:
    """Return a cached WhisperModel, loading it once per `model_size`.

    `device=None` picks CUDA ("cuda", "float16") when
    `ctranslate2.get_cuda_device_count() > 0`, else CPU ("cpu", "int8").
    If loading on CUDA raises, the error is printed and loading is
    automatically retried on CPU (device="cpu", compute_type="int8",
    cpu_threads=os.cpu_count()).
    """
    global _model, _model_size, _active_device, _active_compute_type

    if not force_reload and _model is not None and _model_size == model_size:
        return _model

    # --- Device selection ---------------------------------------------
    if device is None or device == "auto":
        device, compute_type = _select_device()
    elif compute_type is None:
        compute_type = "float16" if device == "cuda" else "int8"

    # --- Load the model; on CUDA failure, print error and retry on CPU -
    try:
        model = _load_model(model_size, device, compute_type)
    except Exception as e:
        if device != "cuda":
            raise RuntimeError(
                f"Could not load Whisper model {model_size!r} "
                f"(device={device!r}, compute_type={compute_type!r}): {e}"
            ) from e
        print(f"Error loading Whisper model on CUDA: {e}")
        print("Falling back to CPU (device='cpu', compute_type='int8').")
        device, compute_type = "cpu", "int8"
        try:
            model = _load_model(model_size, device, compute_type)
        except Exception as e2:
            raise RuntimeError(
                f"Could not load Whisper model {model_size!r} "
                f"(device='cpu', compute_type='int8'): {e2}"
            ) from e2

    # Print which device and compute type are being used.
    _print_device(device, compute_type)

    _model = model
    _model_size = model_size
    _active_device = device
    _active_compute_type = compute_type
    return _model


def unload_whisper() -> None:
    """Drop the cached Whisper model and free its GPU memory (Part 5).

    Called before smart clip selection so the local Ollama model has VRAM to
    load into. The model reloads automatically the next time transcription
    runs. ``torch`` is optional (faster-whisper uses CTranslate2), so it is
    only imported when available.
    """
    global _model, _model_size, _active_device, _active_compute_type

    _model = None
    _model_size = None
    _active_device = None
    _active_compute_type = None

    import gc
    gc.collect()

    try:
        import torch  # optional: not required by faster-whisper
    except Exception:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_audio(video_path: str, audio_dir: Path) -> Path:
    """Extract audio with ffmpeg to a 16 kHz mono wav in `audio_dir`.

    Uses `subprocess` (no extra Python libraries). Returns the wav path.
    Raises RuntimeError if ffmpeg fails or no output is produced.
    """
    audio_dir.mkdir(parents=True, exist_ok=True)
    wav_path = audio_dir / (Path(video_path).stem + ".wav")

    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",                 # drop video
        "-ac", "1",            # mono
        "-ar", "16000",        # 16 kHz
        "-c:a", "pcm_s16le",   # wav PCM
        str(wav_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffmpeg was not found on your PATH; it is required to extract audio."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Audio extraction failed for {video_path!r}: {e}") from e

    if proc.returncode != 0 or not wav_path.exists():
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"Audio extraction failed for {video_path!r}: {err or 'no output produced'}"
        )
    return wav_path


# Audio is transcribed in 10-minute chunks (Part 4).
CHUNK_SECONDS = 600.0

# Checkpoint suffix: "<video name>.<model>.partial.json".
PARTIAL_SUFFIX = ".partial.json"


def _report(progress_callback, percent: float, message: str | None = None) -> None:
    """Call progress_callback(percent[, message]) safely; never raises.

    The message is optional so both two-argument callbacks (new) and
    one-argument callbacks (old callers) keep working.
    """
    if progress_callback is None:
        return
    value = max(0.0, min(1.0, float(percent)))
    try:
        progress_callback(value, message)
    except TypeError:
        try:
            progress_callback(value)
        except Exception:
            pass
    except Exception:
        pass  # progress reporting must never break transcription


class _ProgressReporter:
    """Percent + elapsed time + ETA, sent to the UI callback and terminal.

    Terminal output is throttled (every 5% or 5 seconds) so 1-3 hour videos
    don't flood the console.
    """

    def __init__(self, progress_callback, total_chunks: int):
        self.progress_callback = progress_callback
        self.total_chunks = max(1, int(total_chunks))
        self.started = time.perf_counter()
        self._last_print_at = 0.0
        self._last_print_pct = -1.0

    def update(self, chunk_index: int, chunk_fraction: float = 0.0) -> None:
        """Report progress while ``chunk_index`` is being transcribed."""
        fraction = (
            chunk_index + max(0.0, min(1.0, float(chunk_fraction)))
        ) / self.total_chunks
        fraction = max(0.0, min(1.0, fraction))

        elapsed = time.perf_counter() - self.started
        if fraction > 0.001:
            eta = elapsed * (1.0 - fraction) / fraction
            eta_text = _format_timestamp(eta)
        else:
            eta_text = "--:--:--"

        message = (
            f"Transcribing chunk {min(chunk_index + 1, self.total_chunks)}"
            f"/{self.total_chunks} | {int(round(fraction * 100))}% | "
            f"elapsed {_format_timestamp(elapsed)} | ETA {eta_text}"
        )
        _report(self.progress_callback, fraction, message)

        now = time.perf_counter()
        percent = fraction * 100.0
        if (
            self._last_print_pct < 0
            or percent - self._last_print_pct >= 5.0
            or now - self._last_print_at >= 5.0
        ):
            print(f"[transcribe] {message}", flush=True)
            self._last_print_pct = percent
            self._last_print_at = now

    def finish(self) -> None:
        """Report 100% (called only after a successful, complete run)."""
        _report(self.progress_callback, 1.0, "Transcription complete.")
        print("[transcribe] 100% | done", flush=True)


def _probe_duration(path: str) -> float:
    """Duration of a media file in seconds via ffprobe (0.0 if unknown)."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode == 0:
            lines = (proc.stdout or "").strip().splitlines()
            if lines and lines[0].strip():
                return max(0.0, float(lines[0].strip()))
    except Exception:
        pass
    return 0.0


def _extract_chunk(
    wav_path: Path,
    start: float,
    length: float | None,
    output_path: Path,
) -> Path:
    """Cut one chunk out of the extracted wav with ffmpeg.

    ``-ss`` is placed before ``-i`` (input seeking) so seeking is fast even
    for 1-3 hour files. The chunk is re-encoded as 16 kHz mono PCM, which is
    cheap and keeps timestamps exact.
    """
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{float(start):.3f}",
    ]
    if length is not None:
        cmd += ["-t", f"{float(length):.3f}"]
    cmd += [
        "-i", str(wav_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffmpeg was not found on your PATH; it is required to extract audio."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Could not extract an audio chunk: {e}") from e

    if proc.returncode != 0 or not output_path.exists():
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(
            f"Could not extract an audio chunk at {start:.1f}s: "
            f"{err or 'no output produced'}"
        )
    return output_path


def _transcribe_chunk(
    model: WhisperModel,
    audio_path: str,
    offset: float,
    chunk_length: float | None,
    progress_callback=None,
    should_cancel=None,
):
    """Transcribe one chunk and shift timestamps by ``offset`` seconds.

    Returns ``(segments, info, cancelled)``. ``segments`` use absolute times
    (chunk offset already added) so chunks can simply be concatenated.
    """
    segments_iter, info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        vad_filter=True,
        beam_size=1,
    )
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    if duration <= 0 and chunk_length:
        duration = float(chunk_length)

    offset = max(0.0, float(offset))
    segments = []
    for seg in segments_iter:
        if callable(should_cancel):
            try:
                if should_cancel():
                    return segments, info, True
            except Exception:
                pass

        words = []
        for w in (seg.words or []):
            words.append({
                "start": float(w.start) + offset,
                "end": float(w.end) + offset,
                "word": str(w.word),
            })
        segments.append({
            "start": float(seg.start) + offset,
            "end": float(seg.end) + offset,
            "text": (seg.text or "").strip(),
            "words": words,
        })

        if duration > 0 and callable(progress_callback):
            try:
                progress_callback(min(1.0, float(seg.end) / duration))
            except Exception:
                pass

    return segments, info, False


def _partial_path(out_dir: Path, stem: str, model_size: str) -> Path:
    """Checkpoint path: ``<video name>.<model>.partial.json``."""
    return out_dir / f"{stem}.{model_size}{PARTIAL_SUFFIX}"


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON to a temp file, then atomically replace ``path``."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_partial(
    path: Path,
    video_path: str,
    model_size: str,
    duration: float,
) -> dict | None:
    """Load a checkpoint if it belongs to this video/model; else discard it."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None

    usable = False
    if isinstance(data, dict):
        try:
            same_video = (
                os.path.normcase(os.path.abspath(str(data.get("video") or "")))
                == os.path.normcase(os.path.abspath(video_path))
            )
            same_duration = (
                abs(float(data.get("duration") or 0.0) - float(duration or 0.0))
                <= 2.0
            )
            usable = (
                data.get("model") == model_size
                and same_video
                and same_duration
                and int(data.get("chunk_seconds") or 0) == int(CHUNK_SECONDS)
                and isinstance(data.get("segments"), list)
            )
        except (TypeError, ValueError):
            usable = False

    if not usable:
        # Stale or foreign checkpoint: remove it so it can't confuse a retry.
        try:
            path.unlink()
        except OSError:
            pass
        return None

    try:
        chunks_done = max(0, int(data.get("chunks_done") or 0))
    except (TypeError, ValueError):
        chunks_done = 0

    return {
        "segments": data.get("segments") or [],
        "chunks_done": chunks_done,
        "language": str(data.get("language") or ""),
    }


def transcribe_video(
    video_path: str,
    model_size: str = "base",
    output_dir: str = "outputs/transcripts",
    progress_callback=None,
    should_cancel=None,
) -> dict:
    """Transcribe `video_path` and return a timestamped transcript dict.

    Long-video friendly (Part 4):
      * extracts audio with ffmpeg to 16 kHz mono wav in ``outputs/audio``
        and transcribes that wav instead of the video;
      * transcribes in 10-minute chunks and adds each chunk's offset back to
        all segment and word timestamps;
      * saves ``<video>.<model>.partial.json`` after every finished chunk and
        resumes from the last finished chunk if the app was restarted;
      * reports percent + elapsed + ETA via ``progress_callback(percent,
        message)`` and prints the same to the terminal;
      * **cache**: if a final transcript JSON already exists for this video
        AND model in `output_dir`, it is loaded instead of transcribing again.

    Args:
        video_path: Path to an existing video (or audio) file.
        model_size: Whisper model size, e.g. "tiny", "base", "small", "medium".
        output_dir: Folder for the JSON output; created if missing. The JSON
            file is named after the video file, e.g. ``myvideo.json``.
        progress_callback: Optional callable ``fn(percent, message)``; plain
            ``fn(percent)`` callbacks are still accepted.
        should_cancel: Optional callable returning True to stop safely. The
            finished chunks remain checkpointed for a later resume.

    Returns:
        {"language": str, "duration": float,
         "segments": [{"start": float, "end": float, "text": str,
                       "words": [{"start": float, "end": float, "word": str}]}]}
        A cancelled run also includes ``"cancelled": True`` and the segments
        from finished chunks.

    Raises:
        FileNotFoundError: If `video_path` does not exist.
        RuntimeError: If audio extraction, model loading, or transcription
            fails, or the transcript can't be saved.
    """
    # --- 1. Validate input file ---------------------------------------
    if not isinstance(video_path, str) or not video_path.strip():
        raise ValueError("No video path provided. Pass a path to an existing video file.")
    video_path = video_path.strip()
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Video file does not exist: {video_path!r}")

    # --- 2. Output locations ------------------------------------------
    out_dir = Path(output_dir).expanduser()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"Could not create output folder {output_dir!r}: {e}") from e
    out_dir = out_dir.resolve()

    stem = Path(video_path).stem
    json_path = out_dir / (stem + ".json")
    audio_dir = out_dir.parent / "audio"   # outputs/audio

    # --- 3. Cache: keyed by video AND model ---------------------------
    if json_path.exists():
        try:
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            if saved.get("model") == model_size:
                _report(progress_callback, 1.0, "Loaded cached transcript.")
                return {
                    "language": saved["language"],
                    "duration": saved["duration"],
                    "segments": saved["segments"],
                }
        except (OSError, ValueError, KeyError, TypeError):
            pass  # unreadable/incomplete cache -> re-transcribe

    # --- 4. Extract audio (16 kHz mono wav) ---------------------------
    try:
        wav_path = _extract_audio(video_path, audio_dir)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Audio extraction failed for {video_path!r}: {e}") from e

    total_duration = _probe_duration(str(wav_path))

    # Build the 10-minute chunk plan (last chunk may be shorter).
    if total_duration > 0:
        chunk_specs = []
        offset = 0.0
        while offset < total_duration - 0.05:
            chunk_specs.append(
                (offset, min(CHUNK_SECONDS, total_duration - offset))
            )
            offset += CHUNK_SECONDS
        if not chunk_specs:
            chunk_specs = [(0.0, None)]
    else:
        # Unknown duration: one chunk covering the whole file.
        chunk_specs = [(0.0, None)]
    total_chunks = len(chunk_specs)

    # --- 5. Resume from the last finished chunk ----------------------
    partial_path = _partial_path(out_dir, stem, model_size)
    partial = _load_partial(partial_path, video_path, model_size, total_duration)
    segments: list = []
    chunks_done = 0
    language = ""
    if partial:
        segments = list(partial["segments"])
        chunks_done = min(partial["chunks_done"], total_chunks)
        language = partial["language"]
        if chunks_done:
            print(
                f"[transcribe] resuming at chunk "
                f"{min(chunks_done + 1, total_chunks)}/{total_chunks}",
                flush=True,
            )

    # --- 6. Load the model and transcribe chunk by chunk -------------
    # CUDA can be visible but not usable (missing cuBLAS, etc.); fall back
    # to CPU automatically, both on load and during a chunk.
    device, compute_type = _select_device()
    try:
        model = _get_model(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        raise RuntimeError(
            f"Could not load Whisper model {model_size!r}: {e}"
        ) from e

    reporter = _ProgressReporter(progress_callback, total_chunks)
    if chunks_done:
        reporter.update(min(chunks_done, total_chunks - 1), 0.0)
    else:
        _report(progress_callback, 0.0, "Transcribing...")

    cancelled = False
    chunks_dir = audio_dir / "chunks"
    created_chunks: list[Path] = []

    try:
        chunks_dir.mkdir(parents=True, exist_ok=True)

        for index, (offset, length) in enumerate(chunk_specs):
            if index < chunks_done:
                continue

            if callable(should_cancel):
                try:
                    if should_cancel():
                        cancelled = True
                        break
                except Exception:
                    pass

            chunk_path = chunks_dir / f"{stem}.part{index:03d}.wav"
            _extract_chunk(wav_path, offset, length, chunk_path)
            created_chunks.append(chunk_path)
            chunk_length = float(length) if length is not None else total_duration

            def _on_chunk_progress(fraction, _index=index):
                reporter.update(_index, fraction)

            try:
                chunk_segments, info, chunk_cancelled = _transcribe_chunk(
                    model,
                    str(chunk_path),
                    offset,
                    chunk_length,
                    progress_callback=_on_chunk_progress,
                    should_cancel=should_cancel,
                )
            except Exception as first_error:
                if device != "cuda":
                    raise RuntimeError(
                        f"Transcription failed for {video_path!r}: {first_error}"
                    ) from first_error
                print(
                    f"[transcribe] CUDA failed ({first_error}); retrying on CPU.",
                    flush=True,
                )
                device, compute_type = "cpu", "int8"
                try:
                    model = _get_model(
                        model_size, device="cpu", compute_type="int8",
                        force_reload=True,
                    )
                    chunk_segments, info, chunk_cancelled = _transcribe_chunk(
                        model,
                        str(chunk_path),
                        offset,
                        chunk_length,
                        progress_callback=_on_chunk_progress,
                        should_cancel=should_cancel,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Transcription failed for {video_path!r}: {e}"
                    ) from e

            if chunk_cancelled:
                cancelled = True
                break

            if info is not None and not language:
                language = str(getattr(info, "language", "") or "")

            segments.extend(chunk_segments)
            chunks_done = index + 1

            # --- Checkpoint after every finished chunk ---------------
            try:
                _write_json_atomic(partial_path, {
                    "video": os.path.abspath(video_path),
                    "model": model_size,
                    "chunk_seconds": int(CHUNK_SECONDS),
                    "duration": total_duration,
                    "language": language,
                    "chunks_done": chunks_done,
                    "segments": segments,
                })
            except OSError as e:
                raise RuntimeError(
                    f"Could not save transcription checkpoint to "
                    f"{str(partial_path)!r}: {e}"
                ) from e

            reporter.update(index, 1.0)
    finally:
        # Chunk wavs are only needed during this run.
        for chunk_file in created_chunks:
            try:
                chunk_file.unlink()
            except OSError:
                pass
        try:
            os.rmdir(chunks_dir)   # only succeeds when empty
        except OSError:
            pass

    duration = total_duration
    if duration <= 0 and segments:
        duration = float(segments[-1]["end"])

    # --- 7. Cancelled: keep the checkpoint for a later resume ---------
    if cancelled:
        print(
            "[transcribe] cancelled; finished chunks are saved for resume.",
            flush=True,
        )
        return {
            "language": language,
            "duration": duration,
            "segments": segments,
            "cancelled": True,
        }

    # --- 8. Save the merged transcript, then drop the checkpoint ------
    result = {
        "language": language,
        "duration": duration,
        "segments": segments,
    }
    try:
        _write_json_atomic(json_path, {**result, "model": model_size})
    except OSError as e:
        raise RuntimeError(
            f"Transcription succeeded but could not save JSON to "
            f"{output_dir!r}: {e}"
        ) from e

    try:
        partial_path.unlink()
    except OSError:
        pass

    reporter.finish()
    return result


def _format_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS``."""
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = 0.0
    total = int(round(max(0.0, seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_transcript(result: dict) -> str:
    """Render a transcript dict as readable text.

    One line per segment: ``[HH:MM:SS - HH:MM:SS] text here``.
    """
    lines = []
    for seg in (result or {}).get("segments", []) or []:
        text = (seg.get("text") or "").strip()
        start = _format_timestamp(seg.get("start", 0.0))
        end = _format_timestamp(seg.get("end", 0.0))
        lines.append(f"[{start} - {end}] {text}")
    return "\n".join(lines)
