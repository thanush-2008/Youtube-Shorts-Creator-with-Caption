"""Optional emoji stickers for shorts (Part 8).

Maps transcript keywords to emoji, downloads the matching Twemoji PNG once
into ``emoji_cache/`` and returns the ones worth showing for a clip.

Only ``requests`` and ``os`` are used (plus the constants below), and every
function fails softly: when the network, the CDN, or a file is unavailable the
caller simply gets no emoji and the clip is rendered without them.

Usage (see ``clipper.generate_clips``)::

    emojis = pick_emojis(words, clip["start"], max_per_clip=8)
"""

import os

import requests

# Twemoji 72x72 PNGs (Twitter's emoji artwork, CC-BY 4.0).
CDN_URL = (
    "https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72"
)

# Emoji PNGs live next to this module so they survive restarts.
EMOJI_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "emoji_cache"
)

# Per-download timeout (seconds).
REQUEST_TIMEOUT = 15

# How long each emoji stays on screen (seconds).
EMOJI_SECONDS = 1.2

# Hex digits allowed in a codepoint (keeps the cache file names clean).
_HEX_DIGITS = set("0123456789abcdef")

# Keywords -> Twemoji codepoint (file name without ".png"). Keywords are
# matched against lowercased, punctuation-stripped transcript words.
EMOJI_MAP = {
    # money / business
    "money": "1f4b0",
    "dollar": "1f4b0",
    "rich": "1f4b0",
    # love
    "love": "2764",
    "heart": "2764",
    # excitement
    "fire": "1f525",
    "hot": "1f525",
    "amazing": "1f525",
    # laughing
    "laugh": "1f602",
    "funny": "1f602",
    # thinking
    "think": "1f9e0",
    "idea": "1f9e0",
    "brain": "1f9e0",
    # caution
    "warning": "26a0",
    "danger": "26a0",
    "mistake": "26a0",
    # winning
    "win": "1f3c6",
    "best": "1f3c6",
    "success": "1f3c6",
    # growth
    "rocket": "1f680",
    "fast": "1f680",
    "grow": "1f680",
    # shock
    "shock": "1f92f",
    "wow": "1f92f",
    "crazy": "1f92f",
    # questions
    "question": "2753",
    "why": "2753",
    # time
    "time": "23f0",
    "clock": "23f0",
    # quality
    "star": "2b50",
    # food & drink
    "food": "1f354",
    "eat": "1f354",
    "drink": "1f37a",
    # fun
    "party": "1f389",
    "gift": "1f381",
    # media
    "music": "1f3b5",
    "movie": "1f3ac",
    "game": "1f3ae",
    # learning & work
    "book": "1f4da",
    "study": "1f393",
    "work": "1f4bc",
    # travel & tech
    "phone": "1f4f1",
    "car": "1f697",
    "travel": "2708",
    # people & animals
    "family": "1f46a",
    "baby": "1f476",
    "dog": "1f436",
    "cat": "1f431",
    "snake": "1f40d",
    # moods
    "cool": "1f60e",
    "happy": "1f600",
    "sad": "1f622",
    "angry": "1f621",
    "sick": "1f912",
    "tired": "1f634",
    # strength & status
    "gym": "1f4aa",
    "king": "1f451",
    # misc
    "secret": "1f92b",
    "stop": "26d4",
    "yes": "1f44d",
}

# Characters stripped from the ends of a word before matching.
_PUNCTUATION = ".,!?;:\"'`()[]{}<>…—–-/\\*_+="


def _normalize(word) -> str:
    """Lowercase a transcript word and strip surrounding punctuation."""
    return str(word or "").strip().lower().strip(_PUNCTUATION)


def get_emoji_png(codepoint) -> str | None:
    """Return a local path to the emoji PNG, downloading it once if needed.

    The file is cached in ``emoji_cache/<codepoint>.png`` and reused on later
    runs. Returns ``None`` on any failure (bad codepoint, no network, CDN
    error, empty file); never raises.
    """
    code = str(codepoint or "").strip().lower()
    if not code or not all(char in _HEX_DIGITS for char in code):
        return None

    path = os.path.join(EMOJI_CACHE_DIR, code + ".png")
    try:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    except OSError:
        pass

    partial = path + ".part"
    try:
        os.makedirs(EMOJI_CACHE_DIR, exist_ok=True)
        response = requests.get(
            f"{CDN_URL}/{code}.png", timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        content = response.content or b""
        if not content:
            return None
        with open(partial, "wb") as handle:
            handle.write(content)
        os.replace(partial, path)
        return path
    except Exception:
        try:
            os.remove(partial)
        except OSError:
            pass
        return None


def pick_emojis(words, clip_start, max_per_clip: int = 8,
                min_gap: float = 2.5) -> list[dict]:
    """Choose emoji for one clip from its transcript words.

    Scans ``words`` (``{"start", "end", "word"}`` dicts with absolute times)
    for keywords in ``EMOJI_MAP`` that fall inside the clip, keeps at least
    ``min_gap`` seconds between two emojis, and stops after ``max_per_clip``.

    Returns ``[{"time": seconds_relative_to_clip_start, "png": path}, ...]``
    in time order; each emoji is meant to stay on screen for
    ``EMOJI_SECONDS``. Words whose emoji cannot be downloaded are skipped;
    a bad input returns ``[]``. Never raises.
    """
    try:
        clip_start = float(clip_start or 0.0)
    except (TypeError, ValueError):
        clip_start = 0.0
    try:
        limit = int(max_per_clip or 0)
    except (TypeError, ValueError):
        limit = 0
    try:
        gap = max(0.0, float(min_gap or 0.0))
    except (TypeError, ValueError):
        gap = 2.5
    if limit <= 0:
        return []

    picks = []
    last_time = None
    for word in words or []:
        if not isinstance(word, dict):
            continue
        key = _normalize(word.get("word", word.get("text")))
        codepoint = EMOJI_MAP.get(key)
        if not codepoint:
            continue
        try:
            start = float(word.get("start"))
        except (TypeError, ValueError):
            continue
        if start < clip_start:
            continue

        time = start - clip_start
        if last_time is not None and time - last_time < gap:
            continue

        png = get_emoji_png(codepoint)
        if not png:
            continue

        picks.append({"time": round(time, 3), "png": png})
        last_time = time
        if len(picks) >= limit:
            break

    return picks
