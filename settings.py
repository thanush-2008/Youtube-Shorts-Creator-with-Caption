"""Persist user settings in ``settings.json`` (Part 6).

The file lives next to the app so a checkout keeps its own settings. Loading
and saving are deliberately forgiving: a missing, unreadable, or malformed
file returns the defaults instead of raising, because a broken settings file
must never stop the app from starting.
"""

import json
import os

# settings.json sits next to this module (the project folder).
SETTINGS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "settings.json"
)

# Every value the UI can remember. Keys match the names used by app.py.
DEFAULT_SETTINGS = {
    "clip_length": 30,
    "num_clips": 5,
    "vertical_style": "Blur background",
    "add_subtitles": True,
    "font": "Arial Black",
    "subtitle_style": "Classic",
    "font_size": 80,
    "whisper_model": "small",
    "selection_method": "Fast (keywords)",
    "llm_model": None,
    "show_title": False,
    "title_position": "top",
    "add_emojis": False,
    "emoji_amount": "Normal",
}


def _clean_value(key: str, value):
    """Coerce one loaded value to the type of its default.

    Unknown keys are ignored by the callers. Bad values fall back to the
    default so a hand-edited file can't break the UI.
    """
    default = DEFAULT_SETTINGS[key]

    if default is None:  # llm_model: a model name or nothing
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return default

    if isinstance(default, int):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    if isinstance(default, str):
        return value if isinstance(value, str) else default

    return value


def load_settings() -> dict:
    """Return the saved settings merged over the defaults.

    Missing file, unreadable file, or invalid JSON -> defaults. Never raises.
    """
    settings = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return settings

    if isinstance(data, dict):
        for key in DEFAULT_SETTINGS:
            if key in data:
                try:
                    settings[key] = _clean_value(key, data[key])
                except Exception:
                    pass
    return settings


def save_settings(settings: dict) -> bool:
    """Write ``settings`` to ``settings.json``; return True on success.

    Only known keys are stored, values are coerced to their expected types,
    and the file is replaced atomically. Never raises.
    """
    merged = dict(DEFAULT_SETTINGS)
    try:
        if isinstance(settings, dict):
            for key in DEFAULT_SETTINGS:
                if key in settings:
                    try:
                        merged[key] = _clean_value(key, settings[key])
                    except Exception:
                        pass

        tmp_path = SETTINGS_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, indent=2, ensure_ascii=False)
        os.replace(tmp_path, SETTINGS_PATH)
        return True
    except Exception:
        return False
