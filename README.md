# The Empathy Engine (AI Audio Service)

An emotion-aware Text-to-Speech (TTS) service that **detects granular emotion + intensity from text** and **dynamically modulates synthesized speech** (rate, pitch, volume, pauses, emphasis) accordingly.

Built for a DARWIX AI assessment challenge. Bridges **NLP emotion classification** into **expressive, SSML-enhanced audio output**.

---

## Features

- **9 Granular Emotions** — joy, sadness, anger, surprise, fear, disgust, inquisitive, concerned, neutral
- **Intensity Scaling** — heuristic-enhanced scoring that dramatically differentiates "good" from "BEST NEWS EVER!!!"
- **Dual TTS Engines** — `gTTS` (Google) for most emotions; `pyttsx3` with a native **male voice** (Daniel) for anger / disgust
- **5 Vocal Parameters** — rate, pitch, volume, sentence pauses, word emphasis — all driven by emotion + intensity
- **SSML Integration** — post-processing layer that inserts `<break>`, `<emphasis>`, and `<prosody>` effects at the audio level; generates displayable SSML markup
- **FastAPI Backend** — serves the API and web UI
- **Modern Web Interface** — Tailwind CSS, color-coded emotion badges, animated intensity bar, emotion breakdown chart, TTS parameter cards, collapsible SSML view, embedded HTML5 audio player

---

## Project Structure

```text
windsurf-project/
├── main.py                 # FastAPI app, routing, TTS generation
├── emotion_engine.py       # Emotion detection, intensity scaling, voice mapping
├── ssml_processor.py       # SSML post-processing (pauses, emphasis, markup)
├── tts_worker.py           # pyttsx3 subprocess worker (macOS NSRunLoop fix)
├── requirements.txt        # Python dependencies
├── README.md
├── templates/
│   └── index.html          # Web interface (Tailwind CSS)
├── static/                 # Static assets (auto-created)
└── generated_audio/        # Generated MP3 files (auto-created)
```

---

## Local Setup

### 1) Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Install FFmpeg (required by pydub)

On macOS:

```bash
brew install ffmpeg
```

On Ubuntu/Debian:

```bash
sudo apt install ffmpeg
```

### 4) Run the server

```bash
uvicorn main:app --reload
```

Open: http://127.0.0.1:8000

---

## API

### `POST /api/generate`

**Request:**

```json
{ "text": "This is the BEST NEWS EVER!!!" }
```

**Response:**

```json
{
  "emotion": "joy",
  "intensity": 0.712,
  "raw_label": "joy",
  "raw_score": 0.981,
  "all_scores": {
    "joy": 0.981, "surprise": 0.008, "neutral": 0.005,
    "anger": 0.003, "disgust": 0.001, "sadness": 0.001, "fear": 0.001
  },
  "tts": {
    "rate": 1.107, "pitch": 0.854, "volume_db": 1.068,
    "pause_ms": 100, "emphasis": 1.107
  },
  "ssml": "<speak version=\"1.0\">\n  <prosody rate=\"+11%\" ...>...</prosody>\n</speak>",
  "audio_url": "/audio/abc123.mp3"
}
```

---

## Architecture & Design Choices

### 1. Granular Emotion Detection

Implemented in `emotion_engine.py` using:

- **Model**: `j-hartmann/emotion-english-distilroberta-base` via HuggingFace `transformers`
- **Base labels**: anger, disgust, fear, joy, neutral, sadness, surprise (7-class)

On top of the model output, we derive **two additional contextual emotions**:

- **Inquisitive** — triggered when the text contains `?` and the model predicts neutral or surprise. Captures questions like "What do you think about this?"
- **Concerned** — triggered when the model detects fear with a secondary sadness signal (or vice-versa). Captures texts like "I'm worried about the test results."

This gives us a **9-class granular emotion set**.

### 2. Intensity Scaling

Intensity is a float in **[0, 1]** blending model confidence (50%) with textual emphasis heuristics (50%):

| Heuristic | Weight | Example |
|---|---|---|
| Punctuation (!!! ???) | 35% | "This is amazing!!!" |
| ALL CAPS words | 25% | "THIS IS AMAZING" |
| Intensifier words | 15% | "extremely", "absolutely", "best" |
| Elongated characters | 15% | "soooo", "nooo" |
| Sentence length | 10% | Longer emphatic text |
| Diminisher penalty | -20% | "slightly", "somewhat" |

**Contrast example:**
- "This is good" → intensity ≈ 0.25
- "This is the BEST NEWS EVER!!!" → intensity ≈ 0.75

### 3. Emotion → Voice Parameter Mapping

Each emotion maps to **5 parameters** scaled by intensity:

| Emotion | Rate | Pitch | Volume | Pause | Emphasis |
|---|---|---|---|---|---|
| **Joy** | faster | higher | louder | short | moderate |
| **Sadness** | slower | lower | softer | long (heavy) | reduced |
| **Anger** | fast | raised | loud (shout) | clipped | strong |
| **Surprise** | faster | higher | louder | medium | strong |
| **Fear** | rushed | tense/high | quiet | hesitant | normal |
| **Disgust** | slow | lower | assertive | medium | moderate |
| **Inquisitive** | normal | rising | normal | medium | normal |
| **Concerned** | measured | slightly low | slightly soft | thoughtful | normal |
| **Neutral** | baseline | baseline | baseline | standard | normal |

Guardrails clamp all parameters to safe ranges.

### 4. Dual TTS Engine

- **gTTS** (Google Text-to-Speech) — used for joy, sadness, surprise, fear, inquisitive, concerned, neutral. Natural-sounding female voice. Rate and pitch modulated via `pydub` frame_rate manipulation.
- **pyttsx3** (offline, macOS NSSpeechSynthesizer) — used for anger and disgust. Selects the **Daniel** voice (British male) with native WPM rate control. Runs in a **subprocess** (`tts_worker.py`) to avoid macOS NSRunLoop threading issues with FastAPI's async event loop.

### 5. SSML Integration

Implemented in `ssml_processor.py` as a **post-processing layer** (since gTTS/pyttsx3 don't natively support SSML):

- **`<break>`** — silence inserted at sentence boundaries. Duration varies per emotion (80ms for clipped anger → 550ms for heavy sadness).
- **`<emphasis>`** — overall volume boost/reduction based on emphasis factor. Strong emphasis for anger, reduced for sadness.
- **`<prosody>`** — rate, pitch, and volume already applied at the frame_rate/gain level.
- **SSML Markup Display** — the API returns a generated SSML string showing what tags would be applied, viewable in the UI's collapsible panel.

### 6. Web Interface

Built with **Tailwind CSS** (CDN), served by FastAPI:

- Text input area
- Color-coded emotion badge (9 distinct colors)
- Animated intensity progress bar
- Emotion breakdown chart (horizontal bars for all model scores)
- TTS parameter cards (rate, pitch, volume, pause, emphasis)
- Embedded HTML5 audio player
- Collapsible SSML markup viewer

---

## Notes / Troubleshooting

- **First request is slow** — the Transformers model (~300 MB) is downloaded and cached on first use.
- **FFmpeg required** — `pydub` needs ffmpeg for MP3 encoding. Install via `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux).
- **macOS voice dependency** — anger/disgust use the macOS "Daniel" voice via pyttsx3. On Linux, pyttsx3 uses espeak; the voice ID in `main.py` would need updating.
- **`audioop-lts`** — required on Python 3.13+ since the `audioop` stdlib module was removed.

---

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Emotion NLP | HuggingFace Transformers (`distilroberta`) |
| TTS (online) | gTTS (Google Text-to-Speech) |
| TTS (offline) | pyttsx3 (macOS NSSpeechSynthesizer) |
| Audio processing | pydub + FFmpeg |
| Frontend | HTML + Tailwind CSS + vanilla JS |
| SSML | Custom post-processing layer |
