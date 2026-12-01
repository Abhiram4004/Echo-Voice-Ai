from pathlib import Path
from typing import Dict, Any, List, Union, Optional, Tuple
import whisper
import torch
import numpy as np
import soundfile as sf
import librosa

from app.core.config import settings
from app.schemas.models import (
    SupportedLanguage,
    ISO_TO_LANGUAGE,
    LANGUAGE_TO_ISO,
    resolve_language
)

_whisper_model = None


def get_whisper_model():
    """Lazy loader and singleton cache for multilingual Whisper ASR model."""
    global _whisper_model
    if _whisper_model is None:
        torch.set_num_threads(1)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ASR] Loading Multilingual Whisper model '{settings.WHISPER_MODEL_SIZE}' on device: {device}")
        _whisper_model = whisper.load_model(settings.WHISPER_MODEL_SIZE, device=device)
    return _whisper_model


def load_audio_for_asr(audio_input: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Loads and resamples audio to 16kHz float32 single-channel array."""
    if isinstance(audio_input, (str, Path)):
        from app.services.audio_processing import load_audio_signal
        try:
            audio_array, sr = sf.read(str(audio_input), dtype="float32")
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)
            if sr != 16000:
                audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
        except Exception:
            audio_array, _ = load_audio_signal(str(audio_input), target_sr=16000)
    else:
        audio_array = audio_input

    return np.asarray(audio_array, dtype=np.float32)


def detect_spoken_language(audio_array: np.ndarray) -> Tuple[str, float]:
    """
    Identifies the language of speech directly from audio features using Whisper.
    Constrains candidate detection to the project's supported language set:
    English ('en'), Telugu ('te'), Hindi ('hi'), Tamil ('ta'), Malayalam ('ml').
    Returns (detected_iso_code, confidence_score).
    """
    model = get_whisper_model()
    audio_trimmed = whisper.pad_or_trim(audio_array)
    mel = whisper.log_mel_spectrogram(
        audio_trimmed,
        model.dims.n_mels
    )
    if torch.cuda.is_available():
        mel = mel.cuda()
    
    with torch.no_grad():
        _, probs = model.detect_language(mel)

    # Constrain to the 5 EchoVoice project languages to avoid noise-induced wandering
    # into irrelevant languages (like Malay 'ms' or Spanish 'es')
    supported_isos = ["en", "te", "hi", "ta", "ml"]
    filtered_probs = {iso: probs.get(iso, 0.0) for iso in supported_isos}
    total_supported = sum(filtered_probs.values())
    
    if total_supported > 0.001:
        best_iso = max(filtered_probs, key=filtered_probs.get)
        confidence = float(filtered_probs[best_iso] / total_supported)
    else:
        best_iso = max(probs, key=probs.get)
        confidence = float(probs[best_iso])
        
    return best_iso, confidence


def transcribe_speech(
    audio_path: Union[str, Path, np.ndarray],
    source_language: Optional[str] = "auto"
) -> Dict[str, Any]:
    """
    Transcribes spoken speech in its ORIGINAL language and native script (Telugu, Hindi, Tamil, Malayalam, English).
    Uses automatic speech language identification when source_language is 'auto' or None.
    
    Returns:
        dict containing:
            text: str (original language transcript in native script)
            transcript: str
            language: str (Flores code, e.g. 'tel_Telu')
            detected_iso: str (e.g. 'te')
            confidence: float (detection confidence)
            segments: List[dict] (timestamped segments in native script)
            duration: float
    """
    model = get_whisper_model()
    audio_array = load_audio_for_asr(audio_path)

    # 1. Determine language
    detected_iso = "en"
    confidence = 1.0
    lang_to_use = None

    if not source_language or source_language.lower() in ("auto", "detect", "auto_detect"):
        print("[ASR] Running automatic speech language identification...")
        detected_iso, confidence = detect_spoken_language(audio_array)
        resolved_enum = resolve_language(detected_iso)
        if resolved_enum:
            lang_to_use = LANGUAGE_TO_ISO.get(resolved_enum, detected_iso)
            print(f"[ASR] Detected language: {resolved_enum.value} (ISO: '{detected_iso}', Confidence: {confidence:.2%})")
        else:
            print(f"[ASR] Language '{detected_iso}' not in primary Indian/English set. Defaulting to detected ISO.")
            lang_to_use = detected_iso
    else:
        resolved_enum = resolve_language(source_language)
        if resolved_enum:
            lang_to_use = LANGUAGE_TO_ISO.get(resolved_enum, "en")
            detected_iso = lang_to_use
            print(f"[ASR] User specified source language: {resolved_enum.value} (ISO: '{lang_to_use}')")
        else:
            lang_to_use = source_language
            detected_iso = source_language

    # 2. Run native-script transcription
    # Note: task="transcribe" ensures output remains in native script, not translated to English
    result = model.transcribe(
        audio_array,
        language=lang_to_use,
        task="transcribe",
        fp16=torch.cuda.is_available()
    )

    clean_text = result.get("text", "").strip()
    segments = [
        {
            "id": s.get("id"),
            "start": round(s.get("start", 0.0), 2),
            "end": round(s.get("end", 0.0), 2),
            "text": s.get("text", "").strip()
        }
        for s in result.get("segments", [])
    ]

    # Map back to SupportedLanguage Flores code if possible
    effective_enum = resolve_language(lang_to_use or detected_iso)
    effective_flores = effective_enum.value if effective_enum else (source_language or "eng_Latn")

    return {
        "text": clean_text,
        "transcript": clean_text,
        "language": effective_flores,
        "detected_iso": detected_iso,
        "confidence": round(confidence, 4),
        "segments": segments,
        "duration": segments[-1]["end"] if segments else round(len(audio_array) / 16000.0, 2)
    }


class ASRService:
    @property
    def model(self):
        return _whisper_model

    def transcribe(
        self,
        audio_path: Union[str, Path, np.ndarray],
        source_language: Optional[str] = "auto"
    ) -> Dict[str, Any]:
        return transcribe_speech(audio_path, source_language=source_language)


asr_service = ASRService()
