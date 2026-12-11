"""CPU and RAM bounded local AI helpers; optional model download is disabled by default."""
import os
import threading
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "mood_classifier.joblib"
_model: Any = None
_model_lock = threading.Lock()
_whisper: Any = None
_whisper_lock = threading.Lock()


def classify_mood(text: str) -> tuple[str, float]:
    global _model
    if _model is None and MODEL_PATH.exists():
        with _model_lock:
            if _model is None:
                _model = joblib.load(MODEL_PATH)
    if _model is None:
        return "unknown", 0.0
    probabilities = _model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    return str(_model.classes_[index]), float(probabilities[index])


def _get_whisper() -> Any:
    global _whisper
    if _whisper is None:
        with _whisper_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel
                # Tiny/int8 CPU inference fits the machine. Download only when explicitly enabled.
                model_name = os.getenv("SAHAAYA_WHISPER_MODEL", "tiny")
                _whisper = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=2, num_workers=1, download_root=str(ROOT / "models"))
    return _whisper


def transcribe_wav(path: str) -> str:
    model = _get_whisper()
    segments, _info = model.transcribe(path, beam_size=1, vad_filter=True, condition_on_previous_text=False)
    return " ".join(segment.text.strip() for segment in segments).strip()


def generate_reply(text: str, mood: str, history: list[dict[str, Any]]) -> str:
    """Grounded supportive responses without claiming to be a clinician."""
    lowered = text.lower()
    if mood == "anxious" or any(term in lowered for term in ("anxious", "panic", "worried", "overwhelmed", "stress")):
        return ("That sounds like a lot to carry. We can take this one step at a time. "
                "Would it help to name the most pressing thing on your mind, then choose one small next step? "
                "If you’d like a quick reset, try breathing out slowly for a little longer than you breathe in, three times.")
    if mood == "low" or any(term in lowered for term in ("sad", "lonely", "down", "hopeless", "exhausted")):
        return ("I’m sorry this feels heavy. You don’t have to solve everything in this moment. "
                "What has felt hardest today? If you can, consider letting someone you trust know how you’re doing.")
    if any(term in lowered for term in ("exam", "deadline", "work", "study", "assignment", "presentation")):
        return ("It makes sense that this is weighing on you. What is the next task that would make a difference if you spent just ten minutes on it? "
                "We can break it into a manageable first step.")
    if any(term in lowered for term in ("sleep", "tired", "insomnia")):
        return ("Sleep difficulties can make everything feel harder. What has your evening been like lately? "
                "A small, repeatable wind-down routine can be a useful place to start.")
    if any(term in lowered for term in ("hello", "hi", "hey", "good morning", "good evening")):
        return "Hi, I’m glad you’re here. What’s on your mind today?"
    if len(history) > 2:
        return ("Thanks for sharing that with me. I’m listening. What part of this feels most important for us to focus on right now?")
    return ("Thank you for sharing that. How has this been affecting you day to day? "
            "We can take it at your pace, and you can skip anything you don’t want to discuss.")
