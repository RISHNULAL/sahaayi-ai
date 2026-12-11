# Sahaaya AI — Your Psych Mentor

[![Repository](https://img.shields.io/badge/GitHub-RISHNULAL%2Fsahaayi--ai-blue)](https://github.com/RISHNULAL/sahaayi-ai)

**Sahaaya AI** is a privacy-first, locally hosted conversational mental-wellness companion (*"Your Psych Mentor"*) supporting both text chat and voice input. It pairs a lightweight vanilla HTML/CSS/JS frontend (`client/`) with a FastAPI backend (`server/`) designed to run on a dedicated local machine (such as a Linux laptop on your LAN or mobile hotspot) so no conversation data ever leaves your local network.

---

## 1. Key Features

- **Local LLM Inference & Multi-Turn Memory (`server/ai_engine.py`, `server/database.py`):** Supports local GGUF inference (`server/models/sahaaya.gguf` via `llama-cpp-python`) with a warm, spoken-friendly mentor system prompt and per-session multi-turn context (last 10 turns / 20 messages kept in ephemeral memory, or persisted to SQLite when opted in), plus a context-aware bilingual fallback when no GGUF model is loaded.
- **Bilingual English & Malayalam (`ml_IN`) Support:** Automatically detects Malayalam script (`\u0D00`–`\u0D7F`) or uses the UI language switcher (`EN | മലയാളം`) for transcription, replies, crisis responses, and speech synthesis.
- **Offline Speech-to-Text & Piper TTS (`POST /talk`, `POST /tts`):** Converts browser audio via `ffmpeg` to 16 kHz mono WAV, transcribes speech with `faster-whisper` (`small`, `int8`), and synthesizes replies with `piper-tts` using `en_US-amy-medium.onnx` (English) or `ml_IN-meera-medium.onnx` (Malayalam).
- **Hands-Free Live Voice Mode & Audio-Reactive Orb (`client/`):** Features a Web Audio API `AnalyserNode` waveform orb, automatic Voice Activity Detection (silence detection) for continuous live voice conversations, Push-to-Talk (`#micBtn`), an `Auto-Speak` toggle, and per-message speaker replay buttons.
- **Real-Time Mood Classification & Crisis Safety (`server/safety.py`):** Classifies incoming mood (`mood_classifier.joblib`) and screens English and Malayalam crisis cues before reply generation, returning immediate helpline guidance (`988`, India Tele-MANAS `14416`, `findahelpline.com`).
- **Distributed LAN / Hotspot Architecture:** Run the AI backend on a dedicated Linux server and connect from any browser client over Wi-Fi/hotspot via `DEFAULT_SERVER` in `client/app.js` or the header **Connection Settings** modal (`#settingsBtn`).

---

## 2. Architecture & Directory Structure

```text
sahaaya-platform/
├── README.md
├── client/
│   ├── app.js                 # Client state, health check, chat & voice recording logic
│   ├── index.html             # Responsive single-page UI + connection & care dialogs
│   └── styles.css             # Dark theme styling and connection status indicators
└── server/
    ├── ai_engine.py           # Zero-template sahaaya.gguf LLM, calibrated mood classifier, Whisper STT & Piper TTS
    ├── build_dataset.py       # Generates 50,000 deduplicated EN / ML / Manglish samples + stats JSON
    ├── database.py            # SQLite WAL store for 10-message session history & emotional trajectory
    ├── main.py                # FastAPI app, CORS, /chat, /talk, /tts, /health, ffmpeg audio normalization
    ├── requirements.txt       # Python backend dependencies
    ├── safety.py              # Self-harm & violence crisis detection (Tele-MANAS, Kiran, 112)
    ├── setup.sh               # Linux setup helper (venv, pip install, ffmpeg check, training)
    ├── train_classifier.py    # Trains TF-IDF + Calibrated LinearSVC classifier on 50k samples
    ├── data/
    │   ├── dataset_stats.json # Stratified 80/20 split & category/language distribution summary
    │   ├── mood_dataset.csv
    │   └── sahaaya_dataset_50k.jsonl  # 50,000 EN, Malayalam & Manglish samples across 10 categories
    └── models/
        ├── .gitkeep
        └── mood_classifier.joblib        # Trained calibrated classifier model
```

### Client–Server Communication

On page load, `client/app.js` resolves the server URL from `localStorage` (`sahaaya.server`)—automatically clearing any stale `http://localhost:8000` entry and falling back to `DEFAULT_SERVER`—and checks connectivity before user interaction:

| Method & Path | Purpose | Request / Response Summary |
| :--- | :--- | :--- |
| `GET /health` *(and `/api/health`)* | Server health probe | Returns `{"status": "ok", "service": "sahaaya"}`. |
| `POST /chat` *(and `/api/chat`)* | Text conversation | JSON `{session_id, message, lang, speak, save_history}` → `{reply, mood, confidence, crisis, lang, audio_base64}` |
| `POST /talk` *(and `/api/talk`, `/api/voice`)* | Voice conversation turn | `multipart/form-data` (`file`, `lang`, `session_id`, `save_history`) → `{transcript, reply, mood, confidence, crisis, audio_base64, lang}` |
| `POST /tts` *(and `/api/tts`)* | On-demand speech synthesis | JSON `{text, lang}` → `{audio_base64, lang, mime_type: "audio/wav"}` |
| `GET /history/{session_id}` *(and `/api/history/{session_id}`)* | Read saved session | Returns `{"messages": [...]}` when `SAHAAYA_HISTORY_ENABLED=true` (otherwise `403`) |
| `DELETE /history/{session_id}` *(and `/api/history/{session_id}`)* | Erase session history | Clears both ephemeral memory and SQLite rows for `session_id` |

---

## 3. Setup & Installation

### Prerequisites

- **Python 3.10+** (tested with virtual environments via `venv`)
- **`ffmpeg`** installed on the backend host (required by `POST /api/voice` for audio conversion)

### Backend (`server/`)

#### Option A — Quick setup script (Linux)

```bash
cd server
chmod +x setup.sh
./setup.sh
```

#### Option B — Manual setup

1. **Install `ffmpeg` (Debian / Ubuntu / Parrot OS):**
   ```bash
   sudo apt update && sudo apt install -y ffmpeg python3-venv
   ```

2. **Create and activate a virtual environment & install dependencies:**
   ```bash
   cd server
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   *(Windows PowerShell alternative: `python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt`)*

3. **Train the mood classifier (`server/models/mood_classifier.joblib`):**
   ```bash
   python3 train_classifier.py
   ```
   Verify that `server/models/mood_classifier.joblib` is created.

4. **Start the FastAPI server on your LAN / hotspot interface:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   Find your server laptop's local IP (for example on Linux via `hostname -I`, typically `192.168.137.x` on a Windows/mobile hotspot or `192.168.x.x` on Wi-Fi).

#### Optional Server Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SAHAAYA_ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins allowed by FastAPI |
| `SAHAAYA_WHISPER_MODEL` | `small` | `faster-whisper` model size/name cached in `server/models/` |
| `SAHAAYA_LLM_MODEL` | `server/models/sahaaya.gguf` | Path to local GGUF model for `llama-cpp-python` |
| `SAHAAYA_PIPER_EN_MODEL` | `server/models/en_US-amy-medium.onnx` | Piper ONNX voice model for English |
| `SAHAAYA_PIPER_ML_MODEL` | `server/models/ml_IN-meera-medium.onnx` | Piper ONNX voice model for Malayalam |
| `SAHAAYA_HISTORY_ENABLED` | `false` | Enables `GET /history/{session_id}` when set to `true` |
| `SAHAAYA_DB_PATH` | `server/data/sahaaya.sqlite3` | Custom path for the SQLite conversation database |

> **Local Models Directory (`server/models/`):** Place `sahaaya.gguf`, `en_US-amy-medium.onnx` (+ `.onnx.json`), and `ml_IN-meera-medium.onnx` (+ `.onnx.json`) inside `server/models/` for full local LLM and bilingual Piper TTS support.

---

### Frontend (`client/`)

1. **Set your server address (choose either method):**
   - **In code:** Edit `DEFAULT_SERVER` at the top of `client/app.js`:
     ```js
     const DEFAULT_SERVER = "http://192.168.137.x:8000";
     ```
   - **In the UI:** Open the web app, click the gear icon (`#settingsBtn`) in the top-right header, enter `http://<server-ip>:8000`, and click **Save address**.

2. **Serve the static client locally:**
   ```bash
   cd client
   python3 -m http.server 3000
   ```
   *(On Windows, `python -m http.server 3000` works equivalently.)*

3. **Open in your browser:**
   Visit `http://localhost:3000` (recommended if using microphone voice recording, as browsers require a secure context such as `localhost` or HTTPS for `navigator.mediaDevices.getUserMedia`).

---

## 4. Disclaimer

Sahaaya AI is an experimental AI mental-wellness companion intended for reflection and gentle support. It is **not** a therapist, medical device, clinical assessment tool, or emergency service, and should never be used as a substitute for professional medical or psychiatric care.

If you or someone you know is in immediate danger or experiencing a crisis, please seek human support immediately:
- **India:** Call Tele-MANAS at **14416**
- **US / Canada:** Call or text **988**
- **Worldwide:** Find local crisis services at [findahelpline.com](https://findahelpline.com)

---

## 5. Author

Developed by **Rishnu Lal N (`suryaputhran`)**  
- Portfolio: [rishnulaln.vercel.app](https://rishnulaln.vercel.app)  
- Repository: [github.com/RISHNULAL/sahaayi-ai](https://github.com/RISHNULAL/sahaayi-ai)
