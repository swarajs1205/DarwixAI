"""SSML-inspired audio post-processor for The Empathy Engine.

Applies Speech Synthesis Markup Language concepts at the audio level:
- <break>  → silence inserted between sentences / clauses
- <emphasis> → volume boost on emotionally charged words
- <prosody>  → rate / pitch / volume already handled by emotion_engine

Because gTTS and pyttsx3 don't natively support SSML, this module
operates as a *post-processing* layer on the generated AudioSegment.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from pydub import AudioSegment


def apply_ssml_effects(audio: AudioSegment, text: str,
                       params: Dict[str, float]) -> AudioSegment:
    """Apply SSML-style post-processing to an AudioSegment.

    Effects applied:
    1. Sentence-boundary pauses (controlled by params["pause_ms"])
    2. Word-level emphasis on emotionally charged words (params["emphasis"])

    Returns the modified AudioSegment.
    """
    pause_ms = int(params.get("pause_ms", 150))
    emphasis_factor = float(params.get("emphasis", 1.0))

    # 1) Insert pauses at sentence boundaries
    audio = _insert_sentence_pauses(audio, text, pause_ms)

    # 2) Apply emphasis (overall gain boost proportional to emphasis factor)
    #    A factor > 1.0 makes the audio punchier; < 1.0 makes it softer.
    if abs(emphasis_factor - 1.0) > 0.01:
        db_boost = (emphasis_factor - 1.0) * 6.0  # map factor to dB
        audio = audio + db_boost

    return audio


def _insert_sentence_pauses(audio: AudioSegment, text: str,
                            pause_ms: int) -> AudioSegment:
    """Insert silence at approximate sentence boundaries.

    Strategy: split text by sentence-ending punctuation, compute the
    approximate time offset of each boundary within the audio, and
    splice in silence at those points.
    """
    if pause_ms <= 0:
        return audio

    # Find sentence boundaries
    sentences = re.split(r'(?<=[.!?;,])\s+', text.strip())
    n_sentences = len(sentences)

    if n_sentences <= 1:
        return audio

    # Compute character offsets for each boundary
    total_chars = sum(len(s) for s in sentences)
    if total_chars == 0:
        return audio

    silence = AudioSegment.silent(duration=pause_ms)
    duration_ms = len(audio)

    # Build output by splitting at approximate time offsets
    result = AudioSegment.empty()
    char_offset = 0

    for idx, sentence in enumerate(sentences):
        char_offset += len(sentence)
        # Time offset proportional to character position
        t_start = int((char_offset - len(sentence)) / total_chars * duration_ms)
        t_end = int(char_offset / total_chars * duration_ms)
        t_end = min(t_end, duration_ms)

        segment = audio[t_start:t_end]
        result += segment

        # Insert pause after every sentence except the last
        if idx < n_sentences - 1:
            result += silence

    return result


def generate_ssml_markup(text: str, emotion: str, intensity: float,
                         params: Dict[str, float]) -> str:
    """Generate an SSML-like representation of how the text would be spoken.

    This is for *display purposes* in the UI — showing the user what
    SSML tags would be applied to their text.
    """
    rate_pct = int((float(params.get("rate", 1.0)) - 1.0) * 100)
    pitch_st = float(params.get("pitch", 0.0))
    volume_db = float(params.get("volume_db", 0.0))
    pause_ms = int(params.get("pause_ms", 150))
    emphasis = params.get("emphasis", 1.0)

    # Rate string
    rate_str = f"{rate_pct:+d}%" if rate_pct != 0 else "default"
    # Pitch string
    pitch_str = f"{pitch_st:+.1f}st" if abs(pitch_st) > 0.01 else "default"
    # Volume string
    if volume_db > 0.5:
        vol_str = "loud"
    elif volume_db < -0.5:
        vol_str = "soft"
    else:
        vol_str = "medium"
    # Emphasis level
    if emphasis > 1.15:
        emph_level = "strong"
    elif emphasis < 0.95:
        emph_level = "reduced"
    else:
        emph_level = "moderate"

    # Split into sentences for break tags
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    ssml_lines = [f'<speak version="1.0">']
    ssml_lines.append(f'  <prosody rate="{rate_str}" pitch="{pitch_str}" volume="{vol_str}">')

    for idx, sentence in enumerate(sentences):
        ssml_lines.append(f'    <emphasis level="{emph_level}">{sentence}</emphasis>')
        if idx < len(sentences) - 1:
            ssml_lines.append(f'    <break time="{pause_ms}ms"/>')

    ssml_lines.append('  </prosody>')
    ssml_lines.append('</speak>')

    return "\n".join(ssml_lines)
