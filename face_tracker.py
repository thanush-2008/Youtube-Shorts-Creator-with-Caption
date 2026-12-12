"""Face tracking for the 9:16 crop (Part 7).

Finds the main speaker's face in one clip window with OpenCV's Haar cascade
(``cv2.CascadeClassifier`` plus the ``haarcascade_frontalface_default.xml``
file that ships with OpenCV), smooths the horizontal position, and turns it
into a crop path that ffmpeg can follow.

Only ``opencv-python`` (``cv2``) and ``numpy`` are used, and everything fails
softly: when OpenCV, the cascade, or the video is unavailable the caller gets
``[]`` back and falls back to a centered crop.

Usage (see ``clipper.make_vertical_clip``)::

    path = get_face_path(video, start, end)          # [(time, x ratio)]
    x = crop_x_pixels(path[0][1], width, height)     # first crop x
    cmd = write_sendcmd_file(path, width, height, "track.cmd", start=start)
"""

import os

import cv2
import numpy as np

# --- Tuning constants ---------------------------------------------------

# Frames analysed per second. Four is plenty for a talking head and keeps
# detection fast even for 60 second clips.
SAMPLE_FPS = 4

# Frames are shrunk to this width before detection (speed over precision).
ANALYSIS_WIDTH = 480

# Faces smaller than this (pixels in the shrunk frame) are ignored as noise.
MIN_FACE_SIZE = 30

# Smoothing: median filter window, exponential weight, dead zone (fraction
# of frame width) and the maximum speed the crop may travel (per second).
MEDIAN_WINDOW = 5
SMOOTHING_ALPHA = 0.35
DEAD_ZONE = 0.06
MAX_STEP_PER_SECOND = 0.30

# Crop geometry, matching clipper.OUTPUT_WIDTH / OUTPUT_HEIGHT.
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920

# How often the sendcmd file updates the crop x (seconds). Ten steps per
# second looks smooth without making a huge command list.
SENDCMD_STEP = 0.1

# The Haar cascade classifier, loaded once per process (None = unavailable).
_CASCADE = None
_CASCADE_TRIED = False


# --- Face detection -----------------------------------------------------

def _load_cascade():
    """Return the built-in frontal-face cascade, or None when unusable."""
    global _CASCADE, _CASCADE_TRIED
    if not _CASCADE_TRIED:
        _CASCADE_TRIED = True
        try:
            path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            classifier = cv2.CascadeClassifier(path)
            _CASCADE = None if classifier.empty() else classifier
        except Exception:
            _CASCADE = None
    return _CASCADE


def _open_capture(video_path):
    """Open a video with cv2, returning None when it cannot be read.

    On Windows cv2's FFmpeg backend rejects non-ASCII paths (emoji in a
    YouTube title, for example), but accepts the same path as UTF-8 bytes, so
    that is tried as a fallback.
    """
    path = str(video_path)
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        return cap
    cap.release()
    try:
        cap = cv2.VideoCapture(path.encode("utf-8"))
        if cap.isOpened():
            return cap
        cap.release()
    except Exception:
        pass
    return None


def video_size(video_path) -> tuple[int, int]:
    """Return ``(width, height)`` of a video, or ``(0, 0)`` when unreadable."""
    cap = _open_capture(video_path)
    if cap is None:
        return 0, 0
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    except Exception:
        width = height = 0
    finally:
        cap.release()
    return max(0, width), max(0, height)


def _shrink(frame):
    """Downscale a frame to ``ANALYSIS_WIDTH`` for faster detection."""
    height, width = frame.shape[:2]
    if width <= ANALYSIS_WIDTH or height <= 0:
        return frame
    scale = ANALYSIS_WIDTH / float(width)
    size = (ANALYSIS_WIDTH, max(1, int(round(height * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _largest_face_ratio(classifier, frame):
    """Center x of the biggest detected face as 0..1, or None if no face.

    The biggest face is assumed to be the main speaker.
    """
    try:
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = classifier.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
        )
        if len(faces) == 0:
            return None
        # (x, y, w, h) per face; the largest area wins.
        x, _y, face_w, face_h = max(
            faces, key=lambda f: int(f[2]) * int(f[3])
        )
        return (float(x) + float(face_w) / 2.0) / float(width)
    except Exception:
        return None


def _sample_frames(video_path, start, end, sample_fps):
    """Yield ``(seconds, frame)`` from ``start``..``end`` at ``sample_fps``.

    The capture is seeked once to the clip start and frames are skipped with
    ``grab()`` (cheap) so only sampled frames are decoded.
    """
    cap = _open_capture(video_path)
    if cap is None:
        return
    try:
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        except Exception:
            fps = 0.0
        if fps != fps or fps <= 0:  # NaN or missing
            fps = 25.0
        step = max(1, int(round(fps / max(0.1, float(sample_fps)))))
        first = max(0, int(round(float(start) * fps)))
        last = int(round(float(end) * fps))
        if last <= first:
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        while index <= last:
            if not cap.grab():
                break
            if (index - first) % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                yield index / fps, frame
            index += 1
    finally:
        cap.release()


# --- Smoothing ----------------------------------------------------------

def _median_filter(values, window: int = MEDIAN_WINDOW):
    """Median-filter the position samples (edges repeat the outer values)."""
    if len(values) < 3:
        return [float(v) for v in values]
    half = max(1, window // 2)
    padded = [values[0]] * half + list(values) + [values[-1]] * half
    return [
        float(np.median(padded[i:i + window]))
        for i in range(len(values))
    ]


def _smooth_positions(values, dt, dead_zone=DEAD_ZONE,
                      alpha=SMOOTHING_ALPHA,
                      max_speed=MAX_STEP_PER_SECOND):
    """Ease the crop towards the face without jumping.

    Exponential smoothing plus a dead zone (small movements are ignored so
    the crop stays still) and a speed limit (the crop never races across the
    frame).
    """
    if not values:
        return []
    limit = max_speed * dt
    current = min(1.0, max(0.0, float(values[0])))
    smoothed = []
    for target in values:
        delta = float(target) - current
        if abs(delta) <= dead_zone:
            step = 0.0            # dead zone: keep the camera where it is
        else:
            step = alpha * delta  # ease towards the face
        step = max(-limit, min(limit, step))
        current = min(1.0, max(0.0, current + step))
        smoothed.append(current)
    return smoothed


# --- Public API ---------------------------------------------------------

def get_face_path(video_path, start, end, sample_fps: float = SAMPLE_FPS):
    """Follow the main speaker's face through one clip window.

    Samples the window at ``sample_fps`` frames per second, picks the largest
    face in every sampled frame, and smooths the horizontal position (median
    filter, then exponential smoothing with a dead zone and a speed limit).

    Returns a list of ``(time_in_seconds, center_x_ratio)`` pairs, where the
    ratio is 0 (left edge) to 1 (right edge) of the source frame and the time
    is absolute in the video. Missing detections reuse the previous position;
    before the first face a neutral 0.5 (center) is used. Returns ``[]`` when
    the video cannot be read or no face is found anywhere in the window, so
    the caller should fall back to a centered crop.
    """
    try:
        start = max(0.0, float(start))
        end = float(end)
    except (TypeError, ValueError):
        return []
    if end <= start:
        return []

    classifier = _load_cascade()
    if classifier is None:
        print(
            "[face] OpenCV Haar cascade unavailable; skipping face tracking.",
            flush=True,
        )
        return []

    times = []
    ratios = []
    found = False
    for seconds, frame in _sample_frames(video_path, start, end, sample_fps):
        ratio = _largest_face_ratio(classifier, _shrink(frame))
        times.append(seconds)
        if ratio is None:
            # Reuse the previous position; 0.5 (center) until the first face.
            ratios.append(ratios[-1] if ratios else 0.5)
        else:
            ratios.append(ratio)
            found = True

    if not found or not times:
        return []

    smoothed = _smooth_positions(
        _median_filter(ratios), 1.0 / max(0.1, float(sample_fps))
    )
    return [
        (float(t), round(float(r), 4))
        for t, r in zip(times, smoothed)
    ]


def crop_width_pixels(src_height: int,
                      output_width: int = OUTPUT_WIDTH,
                      output_height: int = OUTPUT_HEIGHT) -> int:
    """Width of the 9:16 crop window in source pixels (always even)."""
    try:
        width = int(round(output_width * float(src_height) / float(output_height)))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0
    width = max(2, width)
    return width - (width % 2)


def crop_x_pixels(ratio, src_width: int, src_height: int,
                  output_width: int = OUTPUT_WIDTH,
                  output_height: int = OUTPUT_HEIGHT) -> float:
    """Crop x in source pixels for a face ``ratio``, clamped inside the frame.

    The crop window is centered on the face unless that would leave the
    frame, in which case it stops at the edge.
    """
    src_width = max(0, int(src_width))
    crop_width = crop_width_pixels(src_height, output_width, output_height)
    try:
        center = max(0.0, min(1.0, float(ratio))) * src_width
    except (TypeError, ValueError):
        center = 0.5 * src_width
    x = center - crop_width / 2.0
    return max(0.0, min(x, float(src_width - crop_width)))


def _ratio_at(path, seconds: float) -> float:
    """Linearly interpolate the smoothed path at ``seconds``."""
    times = [t for t, _ in path]
    if seconds <= times[0]:
        return float(path[0][1])
    if seconds >= times[-1]:
        return float(path[-1][1])
    # Small lists (4 samples per second), so a simple scan is fine.
    for i in range(1, len(path)):
        t1, r1 = path[i]
        if seconds <= t1:
            t0, r0 = path[i - 1]
            if t1 <= t0:
                return float(r1)
            return float(r0) + (float(r1) - float(r0)) * (
                (seconds - t0) / (t1 - t0)
            )
    return float(path[-1][1])


def write_sendcmd_file(path, src_width: int, src_height: int, cmd_path,
                       start: float = 0.0,
                       step: float = SENDCMD_STEP):
    """Write the ffmpeg ``sendcmd`` file that moves ``crop`` x along ``path``.

    ``path`` comes from ``get_face_path`` (absolute times); ``start`` is the
    clip's start time so the commands begin at 0, relative to the clip's first
    frame. Only changes are written, so a still speaker needs one command at
    most. Returns ``cmd_path`` on success and ``None`` when there is nothing
    to follow (no path, no horizontal room, or no movement).
    """
    if not path:
        return None
    src_width = max(0, int(src_width))
    crop_width = crop_width_pixels(src_height)
    if crop_width <= 0 or src_width - crop_width < 1:
        return None

    try:
        try:
            start = float(start)
        except (TypeError, ValueError):
            start = 0.0
        duration = max(0.0, float(path[-1][0]) - start)

        lines = []
        last_x = None
        position = 0.0
        while position <= duration + 1e-6:
            x = int(round(
                crop_x_pixels(_ratio_at(path, start + position),
                              src_width, src_height)
            ))
            if x != last_x:
                lines.append(f"{position:.3f} crop x {x};")
                last_x = x
            position += step

        # Always end on the final known position.
        final_x = int(round(
            crop_x_pixels(_ratio_at(path, start + duration),
                          src_width, src_height)
        ))
        if final_x != last_x:
            lines.append(f"{duration:.3f} crop x {final_x};")

        if not lines:
            return None  # nothing moves: a fixed crop is enough

        directory = os.path.dirname(os.path.abspath(cmd_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(cmd_path, "w", encoding="ascii", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
        return cmd_path
    except Exception as e:
        print(f"[face] could not write the crop path ({e}).", flush=True)
        return None
