"""Sahaaya local mental wellness companion API."""
import base64
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import database
from ai_engine import (
    classify_emotion,
    detect_language,
    generate_reply,
    normalize_lang,
    synthesize_speech,
    transcribe_wav,
)
from safety import assess_safety, get_crisis_reply

MAX_TEXT_CHARS = 4000
MAX_AUDIO_BYTES = 12 * 1024 * 1024
MAX_HISTORY = 10  # Last 10 messages passed into create_chat_completion()
ALLOWED_AUDIO_TYPES = {
    "audio/webm",
    "audio/ogg",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mp4",
    "audio/mpeg",
    "audio/aac",
    "application/octet-stream",
}

app = FastAPI(title="Sahaaya — Your Psych Mentor", version="2.1.0", docs_url=None, redoc_url=None)
origins = [value.strip().rstrip("/") for value in os.getenv("SAHAAYA_ALLOWED_ORIGINS", "*").split(",") if value.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=8,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    message: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    lang: str = Field(default="auto", max_length=16)
    speak: bool = False
    save_history: bool = False


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    lang: str = Field(default="auto", max_length=16)


@app.on_event("startup")
def startup() -> None:
    database.initialize()


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "sahaaya"}


def _safe_synthesize_base64(text: str, lang: str) -> str:
    try:
        wav_bytes, _ = synthesize_speech(text, lang=lang)
        return base64.b64encode(wav_bytes).decode("ascii")
    except Exception:
        return ""


def process_message(
    session_id: str,
    message: str,
    save_history: bool = False,
    lang: str = "auto",
    speak: bool = False,
) -> dict[str, object]:
    message = message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please enter a message.")

    database.initialize()
    reply_lang = detect_language(message, lang)
    safety = assess_safety(message)
    if safety["crisis"]:
        crisis_reply = get_crisis_reply(reply_lang)
        database.add_message(session_id, "user", message, mood="crisis_self_harm_violence", intensity="high")
        database.add_message(session_id, "assistant", crisis_reply, mood="crisis_self_harm_violence", intensity="high")
        audio_b64 = _safe_synthesize_base64(crisis_reply, reply_lang) if speak else ""
        return {
            "reply": crisis_reply,
            "mood": "crisis_self_harm_violence",
            "intensity": "high",
            "confidence": 1.0,
            "crisis": True,
            "lang": reply_lang,
            "audio_base64": audio_b64,
        }

    emotion = classify_emotion(message)
    mood = str(emotion["label"])
    confidence = float(emotion["confidence"])
    intensity = str(emotion["intensity"])
    counseling_cue = str(emotion["counseling_cue"])

    # If the trained classifier flags crisis_self_harm_violence with high confidence, intercept safely as well.
    if mood == "crisis_self_harm_violence" and confidence >= 0.85:
        crisis_reply = get_crisis_reply(reply_lang)
        database.add_message(session_id, "user", message, mood="crisis_self_harm_violence", intensity="high")
        database.add_message(session_id, "assistant", crisis_reply, mood="crisis_self_harm_violence", intensity="high")
        audio_b64 = _safe_synthesize_base64(crisis_reply, reply_lang) if speak else ""
        return {
            "reply": crisis_reply,
            "mood": "crisis_self_harm_violence",
            "intensity": "high",
            "confidence": round(confidence, 3),
            "crisis": True,
            "lang": reply_lang,
            "counseling_cue": counseling_cue,
            "audio_base64": audio_b64,
        }

    history = database.get_messages(session_id, MAX_HISTORY)
    session_emotion = database.get_session_emotion(session_id)

    try:
        reply = generate_reply(
            message,
            mood=mood,
            history=history,
            lang=reply_lang,
            intensity=intensity,
            confidence=confidence,
            counseling_cue=counseling_cue,
            session_emotion=session_emotion,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    final_lang = detect_language(reply, reply_lang)
    database.add_message(session_id, "user", message, mood=mood, intensity=intensity)
    database.add_message(session_id, "assistant", reply, mood=mood, intensity=intensity)

    audio_b64 = _safe_synthesize_base64(reply, final_lang) if speak else ""
    return {
        "reply": reply,
        "mood": mood,
        "intensity": intensity,
        "confidence": round(confidence, 3),
        "crisis": False,
        "lang": final_lang,
        "counseling_cue": counseling_cue,
        "audio_base64": audio_b64,
    }


@app.post("/chat")
@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict[str, object]:
    return process_message(
        payload.session_id,
        payload.message,
        save_history=payload.save_history,
        lang=payload.lang,
        speak=payload.speak,
    )


@app.post("/tts")
@app.post("/api/tts")
def tts(payload: TTSRequest) -> dict[str, str]:
    clean = payload.text.strip()
    if not clean:
        raise HTTPException(status_code=422, detail="Text cannot be empty.")
    try:
        wav_bytes, target_lang = synthesize_speech(clean, lang=payload.lang)
    except (FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "lang": target_lang,
        "mime_type": "audio/wav",
    }


def _valid_session(value: str) -> bool:
    return 8 <= len(value) <= 64 and all(char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in value)


@app.get("/history/{session_id}")
@app.get("/api/history/{session_id}")
def history(session_id: str) -> dict[str, object]:
    if os.getenv("SAHAAYA_HISTORY_ENABLED", "false").lower() != "true":
        raise HTTPException(status_code=403, detail="Conversation history is disabled by the server.")
    if not _valid_session(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")
    database.initialize()
    return {"messages": database.get_messages(session_id, 100)}


@app.delete("/history/{session_id}")
@app.delete("/api/history/{session_id}")
def delete_history(session_id: str) -> dict[str, bool]:
    if not _valid_session(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")
    database.initialize()
    database.clear_session(session_id)
    return {"deleted": True}


@app.post("/talk")
@app.post("/api/talk")
@app.post("/api/voice")
async def talk(
    session_id: Annotated[str, Form()] = "",
    lang: Annotated[str, Form()] = "auto",
    save_history: Annotated[bool, Form()] = False,
    file: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
) -> dict[str, object]:
    upload = file or audio
    if upload is None:
        raise HTTPException(status_code=422, detail="Please attach an audio file.")
    sid = session_id.strip() or str(uuid.uuid4())
    if not _valid_session(sid):
        raise HTTPException(status_code=422, detail="Invalid session id.")

    content_type = (upload.content_type or "application/octet-stream").split(";")[0].strip().lower()
    if content_type not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Upload WebM, OGG, WAV, MP4, or MP3 audio.")

    raw = await upload.read(MAX_AUDIO_BYTES + 1)
    if not raw or len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 12 MB.")

    tmpdir = Path(tempfile.mkdtemp(prefix="sahaaya-audio-"))
    input_path = tmpdir / "upload"
    output_path = tmpdir / "normalized.wav"
    try:
        input_path.write_bytes(raw)
        try:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(input_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    "-t",
                    "120",
                    str(output_path),
                ],
                capture_output=True,
                timeout=45,
                check=False,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Audio service unavailable: ffmpeg is not installed on the server.",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=422, detail="Audio conversion timed out. Try a shorter recording.") from exc

        if result.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 44:
            raise HTTPException(status_code=422, detail="Could not read that recording. Please try again.")

        normalized_lang = normalize_lang(lang)
        transcript, detected_lang = transcribe_wav(str(output_path), lang=normalized_lang)
        if not transcript:
            raise HTTPException(status_code=422, detail="I couldn't hear any words. Please try again.")
        if len(transcript) > MAX_TEXT_CHARS:
            transcript = transcript[:MAX_TEXT_CHARS]

        effective_lang = normalized_lang if normalized_lang != "auto" else detected_lang
        answer = process_message(
            sid,
            transcript,
            save_history=save_history,
            lang=effective_lang,
            speak=True,
        )
        return {"transcript": transcript, **answer}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Speech recognition is unavailable. Check that the local model is installed and try again.",
        ) from exc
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
