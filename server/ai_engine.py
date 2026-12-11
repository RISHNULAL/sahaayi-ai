"""Local AI engine: multi-turn GGUF LLM, faster-whisper STT, Piper TTS, and mood classifier."""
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

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
MOOD_MODEL_PATH = MODELS_DIR / "mood_classifier.joblib"

_MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
_MARKDOWN_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|#+)\s+", re.MULTILINE)

_mood_model: Any = None
_mood_lock = threading.Lock()
_whisper: Any = None
_whisper_lock = threading.Lock()
_llm: Any = None
_llm_lock = threading.Lock()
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


def classify_mood(text: str) -> tuple[str, float]:
    global _mood_model
    if _mood_model is None and MOOD_MODEL_PATH.exists():
        with _mood_lock:
            if _mood_model is None:
                _mood_model = joblib.load(MOOD_MODEL_PATH)
    if _mood_model is None:
        return "unknown", 0.0
    probabilities = _mood_model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    return str(_mood_model.classes_[index]), float(probabilities[index])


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
    if detected == "auto":
        detected = detect_language(transcript, normalized)
    elif has_malayalam_script(transcript):
        detected = "ml"
    return transcript, detected


def _resolve_llm_path() -> Path | None:
    env_path = os.getenv("SAHAAYA_LLM_MODEL", "").strip()
    if env_path:
        candidate = Path(env_path)
        return candidate if candidate.exists() else None
    preferred = MODELS_DIR / "sahaaya.gguf"
    if preferred.exists():
        return preferred
    ggufs = sorted(MODELS_DIR.glob("*.gguf"))
    return ggufs[0] if ggufs else None


def _get_llm() -> Any:
    global _llm
    if _llm is not None:
        return _llm
    model_path = _resolve_llm_path()
    if model_path is None:
        return None
    with _llm_lock:
        if _llm is None:
            try:
                from llama_cpp import Llama
            except ImportError:
                return None
            n_ctx = int(os.getenv("SAHAAYA_LLM_CTX", "2048"))
            n_threads = int(os.getenv("SAHAAYA_LLM_THREADS", "4"))
            _llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, verbose=False)
    return _llm


def _clean_spoken_text(text: str) -> str:
    cleaned = _MARKDOWN_LINE_RE.sub("", text or "")
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_system_prompt(lang: str, mood: str) -> str:
    lang_instruction = (
        "Respond naturally in fluent, conversational Malayalam (മലയാളം script) suitable for speaking aloud. "
        "Keep your tone gentle, warm, and natural without overly formal bookish phrasing."
        if lang == "ml"
        else "Respond naturally in warm, conversational English suitable for speaking aloud."
    )
    return (
        "You are Sahaaya, a calm, empathetic, grounded mental-wellness companion. "
        "You listen attentively, remember earlier details from this conversation, and help the user feel heard without claiming to be a licensed clinician or therapist. "
        f"Detected emotional tone for the latest message: {mood}. "
        f"{lang_instruction} "
        "Keep every reply concise at 2 to 4 natural sentences. "
        "Never use bullet points, numbered lists, headings, asterisks, or markdown formatting because your words may be read aloud. "
        "Ask at most one gentle, natural follow-up question when helpful."
    )


def _fallback_reply(text: str, mood: str, history: list[dict[str, Any]], lang: str) -> str:
    lowered = text.lower()
    last_assistant = next((item.get("content", "") for item in reversed(history) if item.get("role") == "assistant"), "")
    has_prior_turns = len(history) >= 2

    if lang == "ml":
        if mood == "anxious" or any(term in lowered for term in ("anxious", "panic", "worried", "overwhelmed", "stress")) or any(
            term in text for term in ("ഭയം", "ടെൻഷൻ", "ആശങ്ക", "സമ്മർദ്ദം", "പേടി", "വിഷമം")
        ):
            return (
                "ഇപ്പോൾ മനസ്സിന് വലിയ ഭാരം തോന്നുന്നുണ്ടെന്ന് എനിക്ക് മനസ്സിലാകുന്നു. "
                "ഒരുമിച്ച് എല്ലാം പരിഹരിക്കാൻ ശ്രമിക്കാതെ, സാവധാനം ഒരു ചെറിയ ശ്വാസം എടുക്കാം. "
                "ഈ നിമിഷം നിങ്ങളെ ഏറ്റവും കൂടുതൽ അലട്ടുന്ന കാര്യം എന്താണ്?"
            )
        if mood == "low" or any(term in lowered for term in ("sad", "lonely", "down", "hopeless", "exhausted")) or any(
            term in text for term in ("സങ്കടം", "ഒറ്റപ്പെടൽ", "ക്ഷീണം", "മടുപ്പ്", "കഴിയുന്നില്ല")
        ):
            return (
                "ഇതൊരു പ്രയാസമുള്ള ദിവസമാണെന്ന് തോന്നുന്നു, അത് തുറന്നുപറഞ്ഞതിന് നന്ദി. "
                "നിങ്ങൾ ഒറ്റയ്ക്കല്ല, നമുക്ക് നിങ്ങളുടെ വേഗത്തിൽ തന്നെ മുന്നോട്ട് പോകാം. "
                "ഇന്ന് ഏറ്റവും കൂടുതൽ ഭാരം തോന്നിയത് എപ്പോഴാണ്?"
            )
        if any(term in lowered for term in ("hello", "hi", "hey", "namaskaram")) or any(term in text for term in ("ഹലോ", "നമസ്കാരം", "സുഖമാണോ")):
            return "നമസ്കാരം, നിങ്ങളോട് സംസാരിക്കാൻ കഴിഞ്ഞതിൽ സന്തോഷം. ഇന്ന് മനസ്സിൽ എന്തൊക്കെയാണ് ഉള്ളത്?"
        if has_prior_turns:
            alt = (
                "നിങ്ങൾ നേരത്തെ പറഞ്ഞ കാര്യങ്ങളോടൊപ്പം ഇതും കൂടി മനസ്സിലാക്കാൻ ഞാൻ ശ്രമിക്കുകയാണ്. "
                "ഇപ്പോൾ നിങ്ങൾക്ക് ഏറ്റവും ആശ്വാസം നൽകുന്നത് എന്തായിരിക്കും എന്ന് തോന്നുന്നു?"
            )
            if alt != last_assistant:
                return alt
        return (
            "ഇത് എന്നോട് പങ്കുവെച്ചതിന് നന്ദി, ഞാൻ ശ്രദ്ധയോടെ കേൾക്കുന്നുണ്ട്. "
            "നമുക്ക് ഇതെല്ലാം സാവധാനം ഓരോന്നായി സംസാരിക്കാം. "
            "ഇപ്പോൾ നിങ്ങളുടെ മനസ്സിൽ ഏറ്റവും പ്രധാനമായി തോന്നുന്നത് എന്താണ്?"
        )

    if mood == "anxious" or any(term in lowered for term in ("anxious", "panic", "worried", "overwhelmed", "stress")):
        reply = (
            "That sounds like a lot to carry right now, and it makes sense that your mind feels stretched thin. "
            "Before we figure anything out, take one slow breath out longer than you breathe in. "
            "What feels like the heaviest piece on your mind at this moment?"
        )
        if reply != last_assistant:
            return reply
    if mood == "low" or any(term in lowered for term in ("sad", "lonely", "down", "hopeless", "exhausted")):
        reply = (
            "I hear how heavy things feel right now, and I'm glad you didn't keep it all to yourself. "
            "You don't have to fix everything today or force yourself to feel okay. "
            "Has something specific been weighing on you, or has it just built up over time?"
        )
        if reply != last_assistant:
            return reply
    if any(term in lowered for term in ("exam", "deadline", "work", "study", "assignment", "presentation")):
        return (
            "It is completely understandable to feel pressured with that coming up. "
            "Instead of looking at the whole mountain at once, what is one tiny ten-minute step that would give you a little breathing room?"
        )
    if any(term in lowered for term in ("sleep", "tired", "insomnia")):
        return (
            "Running on poor sleep makes every worry feel twice as loud. "
            "What has been happening in the hour before you try to rest lately?"
        )
    if any(term in lowered for term in ("hello", "hi", "hey", "good morning", "good evening")):
        return "Hi, I'm really glad you're here. How has your day been feeling so far?"
    if has_prior_turns:
        prior_user = next((item.get("content", "") for item in reversed(history) if item.get("role") == "user"), "")
        if prior_user and len(prior_user) < 120:
            return (
                "Thank you for trusting me with more of what you're going through. "
                "Building on what you shared just before, what kind of support would feel most helpful to you right now?"
            )
    return (
        "Thank you for sharing that with me, I'm right here with you. "
        "We can take this slowly at your pace. What part of this feels most important to talk through next?"
    )


def generate_reply(text: str, mood: str, history: list[dict[str, Any]], lang: str = "en") -> str:
    """Generate a concise, spoken-friendly empathetic response with multi-turn context."""
    target_lang = detect_language(text, lang)
    llm = _get_llm()
    if llm is not None:
        chat_messages: list[dict[str, str]] = [{"role": "system", "content": _build_system_prompt(target_lang, mood)}]
        for item in history[-16:]:
            role = item.get("role")
            content = str(item.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                chat_messages.append({"role": role, "content": content})
        chat_messages.append({"role": "user", "content": text})
        try:
            completion = llm.create_chat_completion(
                messages=chat_messages,
                max_tokens=180,
                temperature=0.65,
                top_p=0.9,
            )
            raw_reply = completion["choices"][0]["message"]["content"]
            cleaned = _clean_spoken_text(raw_reply)
            if cleaned:
                return cleaned
        except Exception:
            pass
    return _fallback_reply(text, mood, history, target_lang)


def _resolve_piper_model(lang: str) -> Path:
    if lang == "ml":
        override = os.getenv("SAHAAYA_PIPER_ML_MODEL", "").strip()
        return Path(override) if override else MODELS_DIR / "ml_IN-meera-medium.onnx"
    override = os.getenv("SAHAAYA_PIPER_EN_MODEL", "").strip()
    return Path(override) if override else MODELS_DIR / "en_US-amy-medium.onnx"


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
        raise FileNotFoundError(f"Piper voice model not found: {model_path.name}")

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
