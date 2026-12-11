"""Local AI engine: zero-template GGUF LLM, 50k calibrated classifier, faster-whisper STT, and Piper TTS."""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any

import joblib

from build_dataset import COUNSELING_CUES

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MOOD_MODEL_PATH = MODELS_DIR / "mood_classifier.joblib"

_DEFAULT_CUE = (
    "Listen warmly, validate what the user is carrying without lecturing, "
    "and ask one gentle, natural follow-up question."
)

_MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
_MARKDOWN_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|#+)\s+", re.MULTILINE)
_HIGH_INTENSITY_RE = re.compile(
    r"\b(?:never|always|completely|totally|unbearable|shattered|terrified|exhausted|burned out|cannot|can't|panic|hate|furious|rage)\b",
    re.IGNORECASE,
)

_mood_model: Any = None
_mood_lock = threading.Lock()
_whisper: Any = None
_whisper_lock = threading.Lock()
_llm: Any = None
_llm_load_lock = threading.Lock()
_llm_inference_lock = threading.Lock()
_piper_voices: dict[str, Any] = {}
_piper_lock = threading.Lock()


def has_malayalam_script(text: str) -> bool:
    return bool(_MALAYALAM_RE.search(text or ""))


def normalize_lang(lang: str | None) -> str:
    raw = (lang or "").strip().lower()
    if raw in {"ml", "ml_in", "ml-in", "malayalam"}:
        return "ml"
    if raw in {"en", "en_us", "en-us", "en_in", "english"}:
        return "en"
    return "auto"


def detect_language(text: str, explicit_lang: str | None = None) -> str:
    if has_malayalam_script(text):
        return "ml"
    normalized = normalize_lang(explicit_lang)
    return "ml" if normalized == "ml" else "en"


def _estimate_intensity(text: str, label: str, confidence: float) -> str:
    if label == "crisis_self_harm_violence":
        return "high"
    if label == "positive_calm_checkin":
        return "low"
    words = (text or "").split()
    score = confidence
    if len(words) < 10:
        score *= 1.15
    if _HIGH_INTENSITY_RE.search(text or "") or "!" in (text or ""):
        score += 0.12
    if score >= 0.72:
        return "high"
    if score >= 0.42:
        return "medium"
    return "low"


def classify_emotion(text: str) -> dict[str, Any]:
    global _mood_model
    if _mood_model is None and MOOD_MODEL_PATH.exists():
        with _mood_lock:
            if _mood_model is None:
                _mood_model = joblib.load(MOOD_MODEL_PATH)
    if _mood_model is None:
        return {
            "label": "unknown",
            "category": "unknown",
            "confidence": 0.0,
            "intensity": "medium",
            "counseling_cue": _DEFAULT_CUE,
        }
    probabilities = _mood_model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    label = str(_mood_model.classes_[index])
    confidence = float(probabilities[index])
    intensity = _estimate_intensity(text, label, confidence)
    cue = COUNSELING_CUES.get(label, _DEFAULT_CUE)
    return {
        "label": label,
        "category": label,
        "confidence": confidence,
        "intensity": intensity,
        "counseling_cue": cue,
    }


def classify_mood(text: str) -> tuple[str, float]:
    result = classify_emotion(text)
    return str(result["label"]), float(result["confidence"])


def _get_whisper() -> Any:
    global _whisper
    if _whisper is None:
        with _whisper_lock:
            if _whisper is None:
                from faster_whisper import WhisperModel

                model_name = os.getenv("SAHAAYA_WHISPER_MODEL", "small")
                threads = int(os.getenv("SAHAAYA_CPU_THREADS", "2"))
                _whisper = WhisperModel(
                    model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=threads,
                    num_workers=1,
                    download_root=str(MODELS_DIR),
                )
    return _whisper


def transcribe_wav(path: str, lang: str = "auto") -> tuple[str, str]:
    model = _get_whisper()
    normalized = normalize_lang(lang)
    whisper_lang = None if normalized == "auto" else normalized
    segments, info = model.transcribe(
        path,
        language=whisper_lang,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    detected = normalize_lang(getattr(info, "language", None))
    if has_malayalam_script(transcript) or normalized == "ml":
        detected = "ml"
    elif detected == "auto":
        detected = detect_language(transcript, normalized)
    return transcript, detected


def _resolve_llm_path() -> Path | None:
    env_path = os.getenv("SAHAAYA_LLM_MODEL", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate
    preferred = MODELS_DIR / "sahaaya.gguf"
    if preferred.exists():
        return preferred
    nested = next(MODELS_DIR.rglob("sahaaya.gguf"), None) if MODELS_DIR.exists() else None
    if nested and nested.exists():
        return nested
    ggufs = sorted(MODELS_DIR.glob("*.gguf")) if MODELS_DIR.exists() else []
    return ggufs[0] if ggufs else None


def _get_llm() -> Any:
    global _llm
    if _llm is not None:
        return _llm
    model_path = _resolve_llm_path()
    if model_path is None:
        raise RuntimeError(f"Local GGUF model not found. Place sahaaya.gguf inside {MODELS_DIR}.")
    with _llm_load_lock:
        if _llm is None:
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise RuntimeError("llama-cpp-python is not installed on the server.") from exc
            n_ctx = int(os.getenv("SAHAAYA_LLM_CTX", "4096"))
            n_threads = int(os.getenv("SAHAAYA_LLM_THREADS", "4"))
            _llm = Llama(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_threads=n_threads,
                verbose=False,
            )
    return _llm


def _clean_spoken_text(text: str) -> str:
    cleaned = _MARKDOWN_LINE_RE.sub("", text or "")
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_system_prompt(
    lang: str,
    mood: str,
    intensity: str = "medium",
    confidence: float = 0.0,
    counseling_cue: str = "",
    session_emotion: dict[str, Any] | None = None,
) -> str:
    recent = (session_emotion or {}).get("recent_moods") or []
    trajectory = " -> ".join(str(item) for item in recent[-4:]) if recent else mood
    cue = counseling_cue or COUNSELING_CUES.get(mood, _DEFAULT_CUE)

    if lang == "ml":
        lang_instruction = (
            "LANGUAGE RULE: Reply STRICTLY in natural, warm, conversational Malayalam script (മലയാളം). "
            "Do not reply in English or Manglish. Use simple, soothing spoken Malayalam."
        )
    else:
        lang_instruction = "LANGUAGE RULE: Reply STRICTLY in warm, natural, conversational English."

    return (
        "You are Sahaaya ('Your Psych Mentor'), a calm, warm, attentive mental-wellness listener and mentor. "
        "Hold a non-judgmental safe space: never argue, scold, or give cold clinical lectures when the user is venting; "
        "validate their feelings first and respond like a grounded, caring human companion. "
        f"Classifier signal: label={mood}, confidence={confidence:.2f}, intensity={intensity}. "
        f"Clinical mentoring cue: {cue} "
        f"Recent emotional trajectory across turns: {trajectory}. "
        f"{lang_instruction} "
        "STYLE RULES: Keep every reply concise at 2 to 4 natural, spoken-friendly sentences. "
        "Never use markdown lists, bullet points, numbered steps, asterisks, or headings. "
        "Reference relevant context from earlier turns naturally and ask at most one gentle follow-up question."
    )


def generate_reply(
    text: str,
    mood: str,
    history: list[dict[str, Any]],
    lang: str = "en",
    intensity: str = "medium",
    confidence: float = 0.0,
    counseling_cue: str = "",
    session_emotion: dict[str, Any] | None = None,
) -> str:
    """Generate a dynamic multi-turn response using sahaaya.gguf (zero canned templates)."""
    target_lang = detect_language(text, lang)
    llm = _get_llm()

    chat_messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": _build_system_prompt(
                lang=target_lang,
                mood=mood,
                intensity=intensity,
                confidence=confidence,
                counseling_cue=counseling_cue,
                session_emotion=session_emotion,
            ),
        }
    ]
    for item in history[-10:]:
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            chat_messages.append({"role": role, "content": content})
    chat_messages.append({"role": "user", "content": text})

    with _llm_inference_lock:
        completion = llm.create_chat_completion(
            messages=chat_messages,
            temperature=0.75,
            top_p=0.9,
            repeat_penalty=1.15,
            max_tokens=220,
        )

    raw_reply = completion["choices"][0]["message"]["content"]
    cleaned = _clean_spoken_text(raw_reply)
    if not cleaned:
        raise RuntimeError("Local LLM returned an empty response.")
    return cleaned


def _resolve_piper_model(lang: str) -> Path:
    filename = "ml_IN-meera-medium.onnx" if lang == "ml" else "en_US-amy-medium.onnx"
    env_var = "SAHAAYA_PIPER_ML_MODEL" if lang == "ml" else "SAHAAYA_PIPER_EN_MODEL"
    override = os.getenv(env_var, "").strip()
    if override:
        candidate = Path(override)
        if candidate.exists():
            return candidate
    direct = MODELS_DIR / filename
    if direct.exists():
        return direct
    if MODELS_DIR.exists():
        nested = next(MODELS_DIR.rglob(filename), None)
        if nested and nested.exists():
            return nested
    return direct


def _get_piper_voice(model_path: Path) -> Any:
    key = str(model_path)
    if key in _piper_voices:
        return _piper_voices[key]
    with _piper_lock:
        if key not in _piper_voices:
            try:
                from piper.voice import PiperVoice
            except ImportError:
                from piper import PiperVoice  # type: ignore[no-redef]
            config_path = Path(f"{model_path}.json")
            if not config_path.exists():
                alt = model_path.with_suffix(".onnx.json")
                if alt.exists():
                    config_path = alt
            if config_path.exists():
                _piper_voices[key] = PiperVoice.load(str(model_path), config_path=str(config_path))
            else:
                _piper_voices[key] = PiperVoice.load(str(model_path))
    return _piper_voices[key]


def synthesize_speech(text: str, lang: str = "auto") -> tuple[bytes, str]:
    """Synthesize clean text into WAV bytes using Piper TTS (en_US-amy-medium or ml_IN-meera-medium)."""
    clean = _clean_spoken_text(text)
    if not clean:
        raise ValueError("Text for speech synthesis is empty.")
    target_lang = detect_language(clean, lang)
    model_path = _resolve_piper_model(target_lang)
    if not model_path.exists():
        raise FileNotFoundError(f"Piper voice model not found at {model_path}")

    try:
        voice = _get_piper_voice(model_path)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(clean, wav_file)
            else:
                voice.synthesize(clean, wav_file)
        return buf.getvalue(), target_lang
    except ImportError:
        piper_bin = shutil.which("piper")
        if not piper_bin:
            raise RuntimeError("piper-tts is not installed on the server.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [piper_bin, "--model", str(model_path), "--output_file", str(tmp_path)],
                input=clean.encode("utf-8"),
                capture_output=True,
                timeout=45,
                check=False,
            )
            if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size < 44:
                raise RuntimeError("Piper CLI failed to synthesize audio.")
            return tmp_path.read_bytes(), target_lang
        finally:
            tmp_path.unlink(missing_ok=True)
