"""Optional local-AI clip scoring through Ollama (Part 5).

This module talks to a local Ollama server over its HTTP API
(``http://localhost:11434``) and asks a chat model to rate transcript
windows as short-form video clips.

Nothing here is required for the app to work: every function fails softly so
the clipper can fall back to its keyword heuristic when Ollama is missing.

Only the ``requests`` library is used (no Ollama Python SDK).
"""

import json
import re
import time

import requests

# Where a default local Ollama install listens.
OLLAMA_URL = "http://localhost:11434"

# Per-request timeout (seconds), as required for slow local models.
REQUEST_TIMEOUT = 120

# Very short connection timeout for the "is it running?" checks so the UI
# never hangs when Ollama is not installed.
PING_TIMEOUT = 3

# Only the beginning of a window is sent to the model; long windows waste
# context and slow small local models down.
MAX_TEXT_CHARS = 1500

# Neutral values used when the model cannot be reached or returns junk.
NEUTRAL_SCORE = 5.0
NEUTRAL_TITLE = "Clip"

# How many words the requested title may contain.
MAX_TITLE_WORDS = 8

# The exact JSON shape we ask the model for.
SYSTEM_PROMPT = (
    "You are an expert short-form video editor who picks clips for TikTok, "
    "Reels and YouTube Shorts. You rate transcript windows and reply with "
    "JSON only."
)

USER_PROMPT = """Here is the transcript of one candidate clip:

\"\"\"
{text}
\"\"\"

First write one sentence giving your "reason", then rate the clip.

Rubric (use it for every score, 1-10):
- 1-3: boring, rambling, or cut off mid-thought.
- 4-6: average.
- 7-8: good.
- 9-10: exceptional, rare.

Most clips should score between 3 and 7. Do not give the same score to
everything. Be harsh.

- "hook": how strongly does the first sentence grab attention?
- "completeness": does the clip make sense on its own and end cleanly?
- "interest": how much value, emotion, humor or insight does it have?
- "title": a catchy title of at most {max_words} words.

Return ONLY JSON in exactly this shape, with "reason" first:
{{"reason": "One sentence explaining the scores.", "hook": 5, "completeness": 6, "interest": 4, "title": "A catchy title"}}
"""


# --- Ollama availability -------------------------------------------------

def is_ollama_running() -> bool:
    """Return True when an Ollama server answers on the local port.

    Any connection error, timeout, or unexpected response means False; this
    function never raises.
    """
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=PING_TIMEOUT)
        return response.status_code == 200
    except Exception:
        return False


def list_models() -> list[str]:
    """Return the names of the models installed in Ollama.

    Returns an empty list when Ollama is not running or the response is not
    what we expect; never raises.
    """
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=PING_TIMEOUT)
        response.raise_for_status()
        data = response.json()
        models = data.get("models") or []
        names = []
        for entry in models:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("model")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
        # Stable order for the dropdown.
        return sorted(set(names), key=str.lower)
    except Exception:
        return []


# --- JSON parsing helpers ------------------------------------------------

def _parse_json_object(content: str) -> dict:
    """Parse a JSON object out of a model reply.

    Handles plain JSON and models that wrap it in Markdown fences or add a
    sentence around it. Raises ``ValueError`` when no object can be found.
    """
    text = (content or "").strip()
    if not text:
        raise ValueError("empty response")

    # Fast path: the whole reply is JSON.
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass

    # Fallback: take the outermost {...} block (covers ```json fences).
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass

    raise ValueError(f"no JSON object in model reply: {text[:200]!r}")


def _clamp_score(value) -> float:
    """Turn one model score into a float clamped to 1..10."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"score is not a number: {value!r}")
    if number != number:  # NaN
        raise ValueError("score is NaN")
    return max(1.0, min(10.0, number))


def _clean_title(value) -> str:
    """Normalize a model title: one line, at most 8 words, never empty."""
    text = " ".join(str(value or "").split())
    if not text:
        return NEUTRAL_TITLE
    words = text.split(" ")
    if len(words) > MAX_TITLE_WORDS:
        text = " ".join(words[:MAX_TITLE_WORDS])
    return text[:120] or NEUTRAL_TITLE


def _clean_result(payload: dict) -> dict:
    """Validate the model's JSON and compute the blended ``llm_score``."""
    if not isinstance(payload, dict):
        raise ValueError("model reply is not a JSON object")

    hook = _clamp_score(payload.get("hook"))
    completeness = _clamp_score(payload.get("completeness"))
    interest = _clamp_score(payload.get("interest"))
    title = _clean_title(payload.get("title"))

    return {
        "hook": hook,
        "completeness": completeness,
        "interest": interest,
        "title": title,
        "llm_score": round(hook * 0.4 + completeness * 0.3 + interest * 0.3, 3),
        "llm_ok": True,
    }


# --- Scoring -------------------------------------------------------------

def _apply_rank_scores(candidates: list[dict]) -> None:
    """Spread the AI scores out using each candidate's rank among the others.

    Local models tend to hand out the same number to every clip, which makes
    the AI component useless for ranking. Every scored candidate therefore
    gets:

        ``llm_rank_score`` - percentile rank of ``llm_score`` from 0 (worst)
            to 1 (best); ties are broken by the heuristic ``score``;
        ``llm_combined``   - 0.5 * (llm_score / 10) + 0.5 * llm_rank_score.

    A single candidate (or no candidates) gets a neutral 0.5 rank. The list is
    mutated in place.
    """
    scored = [
        c for c in candidates
        if isinstance(c.get("llm_score"), (int, float))
    ]
    count = len(scored)
    if count == 0:
        return

    # Sort from worst to best; the heuristic score only matters for ties.
    ordered = sorted(
        scored,
        key=lambda c: (
            float(c.get("llm_score") or 0.0),
            float(c.get("score") or 0.0),
        ),
    )
    for position, candidate in enumerate(ordered):
        rank = position / (count - 1) if count > 1 else 0.5
        raw = max(
            0.0, min(1.0, float(candidate.get("llm_score") or 0.0) / 10.0)
        )
        candidate["llm_rank_score"] = round(rank, 4)
        candidate["llm_combined"] = round(0.5 * raw + 0.5 * rank, 4)


def _score_once(model: str, text: str) -> dict:
    """Send one /api/chat request and return cleaned scores."""
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": USER_PROMPT.format(
                        text=text, max_words=MAX_TITLE_WORDS
                    ),
                },
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.5},
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()

    message = data.get("message") or {}
    content = message.get("content") or ""
    # A few "thinking" models put the answer in `thinking` when content is
    # empty; try it as a last resort instead of failing outright.
    if not str(content).strip() and message.get("thinking"):
        content = message.get("thinking")

    payload = _parse_json_object(content)
    return _clean_result(payload)


def _report_progress(progress, fraction: float, message: str) -> None:
    """Call ``progress(fraction, message)`` safely (accepts 1-arg callbacks)."""
    if not callable(progress):
        return
    value = max(0.0, min(1.0, float(fraction)))
    try:
        progress(value, message)
    except TypeError:
        try:
            progress(value)
        except Exception:
            pass
    except Exception:
        pass


def _is_cancelled(should_cancel) -> bool:
    """Whether the caller asked to stop (never raises)."""
    if not callable(should_cancel):
        return False
    try:
        return bool(should_cancel())
    except Exception:
        return False


def score_candidates(
    candidates: list[dict],
    model: str,
    progress=None,
    should_cancel=None,
) -> list[dict]:
    """Ask Ollama to score every candidate window in place.

    Each candidate must have a ``"text"`` key. For each one a chat request is
    sent with ``stream=false``, ``format="json"`` and temperature 0.5, asking
    for a one-sentence reason first and then a harsh rubric-based rating. The
    reply is validated, retried once on any error, and then falls back to a
    neutral score of 5 and the title ``"Clip"``.

    The following keys are added to every scored candidate:
        ``hook``, ``completeness``, ``interest``, ``llm_score``, ``title``,
        ``llm_ok`` (False when the neutral fallback was used).

    Once every candidate is scored the scores are spread out across the
    candidates (see ``_apply_rank_scores``), adding ``llm_rank_score`` (0-1
    percentile rank) and ``llm_combined`` (0.5 raw + 0.5 rank).

    Args:
        candidates: Window dicts from ``clipper.build_candidates``.
        model: Ollama model name, e.g. ``"qwen2.5:7b"``.
        progress: Optional callable ``fn(fraction, message)``.
        should_cancel: Optional callable returning True to stop between
            candidates (an in-flight request is allowed to finish).

    Returns the same list, mutated. Never raises.
    """
    candidates = list(candidates or [])
    total = len(candidates)
    if total == 0:
        return candidates

    for position, candidate in enumerate(candidates):
        if _is_cancelled(should_cancel):
            print("[llm] scoring cancelled.", flush=True)
            break

        text = str(candidate.get("text") or "")[:MAX_TEXT_CHARS]
        _report_progress(
            progress,
            position / total,
            f"Scoring clip {position + 1}/{total} with {model}...",
        )
        print(
            f"[llm] scoring clip {position + 1}/{total} with {model}...",
            flush=True,
        )

        result = None
        last_error = None
        for attempt in range(2):
            try:
                result = _score_once(model, text)
                break
            except Exception as e:  # connection error, bad JSON, timeout...
                last_error = e
                if attempt == 0:
                    # A brief pause makes a retry after a transient error
                    # (e.g. the model was still loading) more likely to work.
                    time.sleep(0.25)

        if result is None:
            print(
                f"[llm]   fallback to neutral score ({last_error})",
                flush=True,
            )
            result = {
                "hook": NEUTRAL_SCORE,
                "completeness": NEUTRAL_SCORE,
                "interest": NEUTRAL_SCORE,
                "title": NEUTRAL_TITLE,
                "llm_score": NEUTRAL_SCORE,
                "llm_ok": False,
            }
        else:
            print(
                f"[llm]   hook={result['hook']:.1f} "
                f"complete={result['completeness']:.1f} "
                f"interest={result['interest']:.1f} "
                f"score={result['llm_score']:.2f} "
                f"title={result['title']!r}",
                flush=True,
            )

        candidate.update(result)

    # Every candidate now has an AI score; rank them so identical model
    # scores still produce a usable ordering.
    _apply_rank_scores(candidates)

    _report_progress(progress, 1.0, "AI scoring complete.")
    return candidates


def unload_model(model: str) -> bool:
    """Tell Ollama to unload ``model`` and free its VRAM (keep_alive=0)."""
    model = (model or "").strip()
    if not model:
        return False
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=10,
        )
        if response.status_code == 200:
            return True
        # Older Ollama builds want a prompt with the request.
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0},
            timeout=10,
        )
        return response.status_code == 200
    except Exception:
        return False
