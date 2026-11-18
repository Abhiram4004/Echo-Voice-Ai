from pathlib import Path
from typing import Dict, Any, List, Union
import whisper
import torch
from app.core.config import settings

_whisper_model = None


def get_whisper_model():
    """Lazy loader and singleton cache for Whisper ASR model."""
    global _whisper_model
    if _whisper_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ASR] Loading Whisper model '{settings.WHISPER_MODEL_SIZE}' on device: {device}")
        _whisper_model = whisper.load_model(settings.WHISPER_MODEL_SIZE, device=device)
    return _whisper_model


def transcribe_english_speech(audio_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Transcribes spoken English from an audio file using OpenAI Whisper.
    Loads audio array directly to avoid external subprocess ffmpeg dependency on Windows.
    Returns:
        dict containing:
            text: str
            language: str
            segments: List[dict] (with timestamps)
            duration: float
    """
    model = get_whisper_model()
    
    # Load into 16kHz float32 numpy array directly
    import soundfile as sf
    import numpy as np
    import librosa

    if isinstance(audio_path, (str, Path)):
        from app.services.audio_processing import load_audio_signal
        try:
            audio_array, sr = sf.read(str(audio_path), dtype="float32")
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)
            if sr != 16000:
                audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
        except Exception:
            audio_array, _ = load_audio_signal(str(audio_path), target_sr=16000)
    else:
        audio_array = audio_path

    # Ensure float32 array
    audio_array = np.asarray(audio_array, dtype=np.float32)

    # Run transcription with English language hint and timestamp extraction
    result = model.transcribe(
        audio_array,
        language="en",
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
    
    return {
        "text": clean_text,
        "transcript": clean_text,
        "language": result.get("language", "en"),
        "segments": segments,
        "duration": segments[-1]["end"] if segments else 0.0
    }


class ASRService:
    @property
    def model(self):
        return _whisper_model

    def transcribe(self, audio_path: Union[str, Path]) -> Dict[str, Any]:
        return transcribe_english_speech(audio_path)


asr_service = ASRService()
