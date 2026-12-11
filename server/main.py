"""Sahaaya local mental wellness companion API."""
import os
import tempfile
import subprocess
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import database
from ai_engine import classify_mood, generate_reply, transcribe_wav
from safety import CRISIS_REPLY, assess_safety

MAX_TEXT_CHARS = 4000
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_HISTORY = 12
ALLOWED_AUDIO_TYPES = {"audio/webm", "audio/ogg", "audio/wav", "audio/x-wav", "audio/mp4", "audio/mpeg", "application/octet-stream"}

app = FastAPI(title="Sahaaya — Your Psych Mentor", version="1.0.0", docs_url=None, redoc_url=None)
origins = [value.strip().rstrip("/") for value in os.getenv("SAHAAYA_ALLOWED_ORIGINS", "*").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins or ["*"], allow_credentials=False, allow_methods=["GET", "POST", "DELETE", "OPTIONS"], allow_headers=["Content-Type"])


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=16, max_length=64, pattern=r"^[a-f0-9-]+$")
    message: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    save_history: bool = False


@app.on_event("startup")
def startup() -> None:
    database.initialize()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "sahaaya"}


def process_message(session_id: str, message: str, save_history: bool) -> dict[str, object]:
    message = message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please enter a message.")
    safety = assess_safety(message)
    if safety["crisis"]:
        if save_history:
            database.add_message(session_id, "user", message)
            database.add_message(session_id, "assistant", CRISIS_REPLY)
        return {"reply": CRISIS_REPLY, "mood": "support needed", "confidence": 1.0, "crisis": True}
    mood, confidence = classify_mood(message)
    history = database.get_messages(session_id, MAX_HISTORY) if save_history else []
    reply = generate_reply(message, mood, history)
    if save_history:
        database.add_message(session_id, "user", message)
        database.add_message(session_id, "assistant", reply)
    return {"reply": reply, "mood": mood, "confidence": round(confidence, 3), "crisis": False}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, object]:
    return process_message(payload.session_id, payload.message, payload.save_history)


@app.get("/api/history/{session_id}")
def history(session_id: str) -> dict[str, object]:
    if not os.getenv("SAHAAYA_HISTORY_ENABLED", "false").lower() == "true":
        raise HTTPException(status_code=403, detail="Conversation history is disabled by the server.")
    if not _valid_session(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")
    return {"messages": database.get_messages(session_id, 100)}


def _valid_session(value: str) -> bool:
    return len(value) >= 16 and len(value) <= 64 and all(char in "abcdef0123456789-" for char in value)


@app.delete("/api/history/{session_id}")
def delete_history(session_id: str) -> dict[str, bool]:
    if not _valid_session(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")
    database.clear_session(session_id)
    return {"deleted": True}


@app.post("/api/voice")
async def voice(
    session_id: Annotated[str, Form()],
    save_history: Annotated[bool, Form()] = False,
    audio: UploadFile = File(...),
) -> dict[str, object]:
    if not _valid_session(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")
    if audio.content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Upload WebM, OGG, WAV, MP4, or MP3 audio.")
    raw = await audio.read(MAX_AUDIO_BYTES + 1)
    if not raw or len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 12 MB.")
    tmpdir = Path(tempfile.mkdtemp(prefix="sahaaya-audio-"))
    input_path = tmpdir / "upload"
    output_path = tmpdir / "normalized.wav"
    try:
        input_path.write_bytes(raw)
        try:
            result = subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-t", "120", str(output_path)],
                capture_output=True, timeout=45, check=False,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="Audio service unavailable: ffmpeg is not installed on the server.") from exc
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=422, detail="Audio conversion timed out. Try a shorter recording.") from exc
        if result.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 44:
            raise HTTPException(status_code=422, detail="Could not read that recording. Please try again.")
        text = transcribe_wav(str(output_path))
        if not text:
            raise HTTPException(status_code=422, detail="I couldn’t hear any words. Please try again.")
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS]
        answer = process_message(session_id, text, save_history)
        return {"transcript": text, **answer}
    except HTTPException:
        raise
    except Exception as exc:
        # Never include exception detail or user audio/text in response/logs.
        raise HTTPException(status_code=503, detail="Speech recognition is unavailable. Check that the local model is installed and try again.") from exc
    finally:
        try:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)
            tmpdir.rmdir()
        except OSError:
            pass


@app.exception_handler(Exception)
async def safe_exception_handler(_request, _exc):
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})
