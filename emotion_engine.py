from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Tuple

from transformers import pipeline


# ── Granular emotion set ──────────────────────────────────────────────
SUPPORTED_EMOTIONS = (
    "joy", "sadness", "anger", "surprise", "neutral",
    "fear", "disgust", "inquisitive", "concerned",
)


@dataclass(frozen=True)
class EmotionResult:
    emotion: str
    intensity: float
    raw_label: str
    raw_score: float
    all_scores: Dict[str, float] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _emotion_pipeline():
    return pipeline(
        task="text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
    )


def detect_emotion(text: str) -> EmotionResult:
    if not text or not text.strip():
        return EmotionResult(
            emotion="neutral", intensity=0.0,
            raw_label="neutral", raw_score=1.0,
            all_scores={"neutral": 1.0},
        )

    t = text.strip()
    results = _emotion_pipeline()(t)
    # top_k=None returns [[{label, score}, ...]] — unwrap the outer list
    outputs = results[0] if results and isinstance(results[0], list) else results

    # Collect all scores for UI display
    all_scores = {str(o["label"]).lower(): round(float(o["score"]), 4) for o in outputs}

    best = max(outputs, key=lambda x: float(x["score"]))
    raw_label = str(best["label"]).lower()
    raw_score = float(best["score"])

    # ── Derived / contextual emotions ─────────────────────────────
    emotion = _classify_granular(t, raw_label, raw_score, all_scores)
    intensity = intensity_scale(t, base_score=raw_score)

    return EmotionResult(
        emotion=emotion, intensity=intensity,
        raw_label=raw_label, raw_score=raw_score,
        all_scores=all_scores,
    )


_CONCERN_KEYWORDS = {
    "worried", "worry", "worrying", "concerned", "concern", "careful",
    "dangerous", "risky", "risks", "safety", "safe", "check in",
    "check on", "alright", "okay", "ok", "are you", "oh no",
    "deadline", "afraid", "uneasy",
}


def _has_concern_cues(text: str) -> bool:
    """Check if text contains keywords suggesting concern."""
    t = text.lower()
    return any(kw in t for kw in _CONCERN_KEYWORDS)


def _classify_granular(text: str, raw_label: str, raw_score: float,
                       all_scores: Dict[str, float]) -> str:
    """Map model output + textual cues into the 9-class granular set."""
    label = raw_label.lower()

    # ── Concerned: keyword-based + model signals ──
    # Concerned is subtle — the model often says fear/sadness/neutral,
    # but the *intent* is worry about someone/something.
    if _has_concern_cues(text):
        if label in {"fear", "sadness", "neutral"}:
            return "concerned"

    # Also trigger on fear+sadness co-occurrence even without keywords.
    fear_score = all_scores.get("fear", 0.0)
    sad_score = all_scores.get("sadness", 0.0)
    if label == "fear" and sad_score > 0.08:
        return "concerned"
    if label == "sadness" and fear_score > 0.10:
        return "concerned"

    # ── Inquisitive: question-mark text, but NOT when model is confident
    #    about a strong emotion (surprise, anger, joy) ──
    has_question = "?" in text
    if has_question:
        # Only override to inquisitive when model is neutral or unsure.
        # Don't steal from surprise when model is confident about it.
        if label == "neutral":
            return "inquisitive"
        if label == "surprise" and raw_score < 0.50:
            return "inquisitive"
        if raw_score < 0.40:
            return "inquisitive"

    # ── Direct model labels ──
    if label in {"joy", "happiness"}:
        return "joy"
    if label in {"sadness", "sad"}:
        return "sadness"
    if label in {"anger", "angry"}:
        return "anger"
    if label in {"surprise", "surprised"}:
        return "surprise"
    if label == "fear":
        return "fear"
    if label == "disgust":
        return "disgust"
    if label == "neutral":
        return "neutral"

    return "neutral"


# ── Intensifier / diminisher word sets ────────────────────────────────
_INTENSIFIERS = {
    "very", "extremely", "so", "really", "incredibly", "absolutely",
    "totally", "completely", "literally", "insanely", "super",
    "best", "worst", "most", "utterly", "deeply", "terribly",
    "enormously", "immensely", "frantically", "desperately",
}
_DIMINISHERS = {
    "slightly", "somewhat", "a bit", "kind of", "sort of",
    "mildly", "fairly", "rather",
}


def intensity_scale(text: str, base_score: float) -> float:
    """Returns an intensity in [0, 1].

    Enhanced scaling that creates dramatic contrast between mild text
    ('This is good') and emphatic text ('This is the BEST NEWS EVER!!!').

    Heuristics:
    - exclamation/question marks
    - ALL CAPS words
    - repeated characters ('soooo')
    - intensifier words ('extremely', 'absolutely')
    - diminisher words lower the score
    - sentence length / word count
    """

    t = text.strip()

    exclam = min(t.count("!"), 5) / 5.0
    quest = min(t.count("?"), 5) / 5.0

    words = re.findall(r"\b\w+\b", t)
    n_words = max(len(words), 1)

    # ALL CAPS
    caps_words = sum(1 for w in words if len(w) >= 3 and w.isupper())
    caps_ratio = caps_words / n_words

    # Elongation ("soooo", "nooo")
    elongated = len(re.findall(r"(\w)\1{2,}", t.lower()))
    elongated_score = min(elongated, 3) / 3.0

    # Intensifiers push up, diminishers push down
    intens = sum(1 for w in words if w.lower() in _INTENSIFIERS)
    intens_score = min(intens, 4) / 4.0
    dimin = sum(1 for w in words if w.lower() in _DIMINISHERS)
    dimin_score = min(dimin, 3) / 3.0

    # Longer emphatic sentences get a small boost
    length_boost = min(n_words / 20.0, 0.2)

    punctuation_emphasis = max(exclam, quest)

    # Emphasis factor: combines all heuristics
    emphasis = (
        0.35 * punctuation_emphasis
        + 0.25 * caps_ratio
        + 0.15 * elongated_score
        + 0.15 * intens_score
        + 0.10 * length_boost
        - 0.20 * dimin_score
    )
    emphasis = max(0.0, min(1.0, emphasis))

    # Model confidence tells us *which* emotion, not *how intense*.
    # Emphasis heuristics are the primary intensity driver.
    # Apply sqrt so even moderate emphasis creates a noticeable bump.
    emphasis_boosted = emphasis ** 0.5 if emphasis > 0.0 else 0.0

    # 30% model confidence + 70% emphasis-driven
    blended = 0.30 * float(base_score) + 0.70 * emphasis_boosted

    return float(max(0.0, min(1.0, blended)))


# ── Voice parameter mapping per emotion ───────────────────────────────

def tts_parameters(emotion: str, intensity: float) -> Dict[str, float]:
    """Map (emotion, intensity) to vocal parameters.

    Returned keys:
    - rate:       speed multiplier (1.0 = baseline)
    - pitch:      semitone shift (0 = baseline, negative = lower)
    - volume_db:  dB change applied to the waveform (0 = baseline)
    - pause_ms:   silence (ms) inserted between sentences (SSML feature)
    - emphasis:   word-level volume boost factor (SSML feature)
    """

    e = emotion if emotion in SUPPORTED_EMOTIONS else "neutral"
    i = float(max(0.0, min(1.0, intensity)))

    if e == "joy":
        return {
            "rate": 1.0 + 0.15 * i,
            "pitch": 0.0 + 1.2 * i,
            "volume_db": 0.0 + 1.5 * i,
            "pause_ms": 100.0,
            "emphasis": 1.0 + 0.15 * i,
        }

    if e == "sadness":
        return {
            "rate": 1.0 - 0.05 * i,
            "pitch": 0.0 - 0.6 * i,
            "volume_db": 0.0 - 1.5 * i,
            "pause_ms": 350.0 + 200.0 * i,   # longer pauses convey heaviness
            "emphasis": 1.0 - 0.1 * i,
        }

    if e == "anger":
        return {
            "rate": 1.0 + 0.18 * i,
            "pitch": 0.0 + 2.5 * i,
            "volume_db": 0.0 + 5.0 * i,
            "pause_ms": 80.0,                 # short, clipped pauses
            "emphasis": 1.0 + 0.3 * i,        # punch key words
        }

    if e == "surprise":
        return {
            "rate": 1.0 + 0.12 * i,
            "pitch": 0.0 + 1.5 * i,
            "volume_db": 0.0 + 1.0 * i,
            "pause_ms": 200.0,
            "emphasis": 1.0 + 0.2 * i,
        }

    if e == "fear":
        return {
            "rate": 1.0 + 0.10 * i,          # slightly rushed
            "pitch": 0.0 + 0.8 * i,          # slightly higher, tense
            "volume_db": 0.0 - 1.0 * i,      # quieter, whispery
            "pause_ms": 250.0 + 150.0 * i,   # hesitant pauses
            "emphasis": 1.0,
        }

    if e == "disgust":
        return {
            "rate": 1.0 - 0.05 * i,          # slow, deliberate
            "pitch": 0.0 - 0.5 * i,          # lower, disdainful
            "volume_db": 0.0 + 1.5 * i,      # slightly louder, assertive
            "pause_ms": 200.0,
            "emphasis": 1.0 + 0.15 * i,
        }

    if e == "inquisitive":
        return {
            "rate": 1.0 + 0.05 * i,
            "pitch": 0.0 + 1.8 * i,          # rising intonation
            "volume_db": 0.0,
            "pause_ms": 250.0,
            "emphasis": 1.0,
        }

    if e == "concerned":
        return {
            "rate": 1.0 - 0.06 * i,          # measured, careful
            "pitch": 0.0 - 0.3 * i,          # slightly lower
            "volume_db": 0.0 - 0.5 * i,
            "pause_ms": 300.0 + 100.0 * i,   # thoughtful pauses
            "emphasis": 1.0,
        }

    # neutral
    return {
        "rate": 1.0, "pitch": 0.0, "volume_db": 0.0,
        "pause_ms": 150.0, "emphasis": 1.0,
    }


def clamp_tts_params(params: Dict[str, float]) -> Dict[str, float]:
    """Guardrails so the audio remains understandable."""
    rate = float(params.get("rate", 1.0))
    pitch = float(params.get("pitch", 0.0))
    vol = float(params.get("volume_db", 0.0))

    rate = max(0.70, min(1.45, rate))
    pitch = max(-6.0, min(6.0, pitch))
    vol = max(-10.0, min(10.0, vol))

    result: Dict[str, float] = {"rate": rate, "pitch": pitch, "volume_db": vol}
    # Pass through SSML & extra fields untouched.
    for key in ("pause_ms", "emphasis", "male_base_pitch"):
        if key in params:
            result[key] = float(params[key])
    return result


def pitch_semitones_to_rate(semitones: float) -> float:
    """Convert semitone shift to frame_rate multiplier."""
    return float(2 ** (float(semitones) / 12.0))
