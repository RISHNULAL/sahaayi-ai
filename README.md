# Sahaaya AI — Your Psych Mentor

[![Repository](https://img.shields.io/badge/GitHub-RISHNULAL%2Fsahaayi--ai-blue)](https://github.com/RISHNULAL/sahaayi-ai)

**Sahaaya AI** is a privacy-first, locally hosted conversational mental-wellness companion (*"Your Psych Mentor"*) supporting both text chat and voice input. It pairs a lightweight vanilla HTML/CSS/JS frontend (`client/`) with a FastAPI backend (`server/`) designed to run on a dedicated local machine (such as a Linux laptop on your LAN or mobile hotspot) so no conversation data ever leaves your local network.

---

## 1. Key Features

- **Privacy-First Local Hosting:** All inference, transcription, and optional session storage run on your own hardware over HTTP on your local network—zero external cloud APIs for chat or audio.
- **Real-Time Mood Classification:** A lightweight `scikit-learn` TF-IDF + Logistic Regression pipeline (`server/train_classifier.py` → `server/models/mood_classifier.joblib`) trained on `server/data/mood_dataset.csv` classifies incoming messages (`positive`, `neutral`, `anxious`, `low`) with confidence scores.
- **High-Precision Safety & Crisis Detection:** Regex-based crisis screening (`server/safety.py`) intercepts high-risk cues before response generation and immediately returns grounded human-support resources (`988`, India Tele-MANAS `14416`, `findahelpline.com`).
- **Offline Voice-to-Text (`POST /api/voice`):** Accepts WebM/OGG/WAV/MP4/MP3 browser recordings (up to 12 MB / 120 s), normalizes audio with `ffmpeg` to 16 kHz mono PCM WAV, and transcribes speech locally on CPU via `faster-whisper` (`tiny`, `int8`).
- **Opt-In Ephemeral Persistence:** Conversation saving is off by default (`sahaaya.save` in the browser). When enabled, messages are stored locally in SQLite (`server/database.py`) and can be cleared per session via `DELETE /api/history/{session_id}`.
- **Distributed LAN / Hotspot Client:** Serve the static frontend from any browser device and connect to your backend host over Wi-Fi/hotspot via `DEFAULT_SERVER` in `client/app.js` or the in-app **Connection Settings** modal (`#settingsBtn` / `#settingsDialog`).

> **Current Implementation Note & Planned Extensions:**  
> In the current codebase, `generate_reply()` in `server/ai_engine.py` uses deterministic mood- and keyword-guided supportive templates, and voice interaction supports local speech-to-text (`faster-whisper`) returning text replies. Local GGUF LLM inference (`sahaaya.gguf` / `llama-cpp-python`) and offline speech synthesis with Piper TTS (`en_US-amy-medium.onnx`) are **not yet wired** into `server/ai_engine.py` or `server/requirements.txt` and are noted here as planned extensions.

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
    ├── ai_engine.py           # Mood classifier loader, faster-whisper STT, supportive reply engine
    ├── database.py            # Opt-in SQLite WAL message store (server/data/sahaaya.sqlite3)
    ├── main.py                # FastAPI app, CORS, /api/* routes, ffmpeg audio normalization
    ├── requirements.txt       # Python backend dependencies
    ├── safety.py              # Regex crisis detection & immediate helpline response
    ├── setup.sh               # Linux setup helper (venv, pip install, ffmpeg check, training)
    ├── train_classifier.py    # Trains TF-IDF + LogisticRegression mood classifier
    ├── data/
    │   └── mood_dataset.csv   # Labeled mood training examples
    └── models/
        └── .gitkeep           # Target directory for mood_classifier.joblib & cached models
```

### Client–Server Communication

On page load, `client/app.js` resolves the server URL from `localStorage` (`sahaaya.server`)—automatically clearing any stale `http://localhost:8000` entry and falling back to `DEFAULT_SERVER`—and checks connectivity before user interaction:

| Method & Path | Purpose | Request / Response Summary |
| :--- | :--- | :--- |
| `GET /api/health` | Server health probe | Returns `{"status": "ok", "service": "sahaaya"}`. (`client/app.js` checks `/api/health` and falls back to `/health` on `404`.) |
| `POST /api/chat` | Text conversation | JSON `{session_id, message, save_history}` → `{reply, mood, confidence, crisis}` |
| `POST /api/voice` | Voice message & reply | `multipart/form-data` (`session_id`, `save_history`, `audio`) → `{transcript, reply, mood, confidence, crisis}` |
| `GET /api/history/{session_id}` | Read saved session | Returns `{"messages": [...]}` when `SAHAAYA_HISTORY_ENABLED=true` (otherwise `403`) |
| `DELETE /api/history/{session_id}` | Erase session history | Deletes stored rows for `session_id` and returns `{"deleted": true}` |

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
| `SAHAAYA_WHISPER_MODEL` | `tiny` | `faster-whisper` model size/name cached in `server/models/` |
| `SAHAAYA_HISTORY_ENABLED` | `false` | Enables `GET /api/history/{session_id}` when set to `true` |
| `SAHAAYA_DB_PATH` | `server/data/sahaaya.sqlite3` | Custom path for the SQLite conversation database |

> **Note on Planned Local LLM / TTS Models:** If you extend `server/ai_engine.py` in the future with `llama-cpp-python` and Piper TTS, place your GGUF model (`sahaaya.gguf`) and Piper ONNX voice files (`en_US-amy-medium.onnx` / `.onnx.json`) inside `server/models/`.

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
