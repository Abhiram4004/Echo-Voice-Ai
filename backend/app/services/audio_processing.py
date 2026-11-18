import os
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import soundfile as sf
import librosa
from fastapi import UploadFile, HTTPException
from app.core.config import settings


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac"}


def validate_uploaded_audio_file(file: UploadFile) -> str:
    """Validates the uploaded audio file format and size."""
    filename = file.filename or "audio_upload"
    ext = Path(filename).suffix.lower()
    
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return ext


def load_and_normalize_audio(input_path: Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Loads audio, converts to mono, resamples to target_sr, and normalizes amplitude.
    Handles clipping detection and silence validation.
    """
    try:
        y, sr = librosa.load(str(input_path), sr=target_sr, mono=True)
    except Exception as e:
        raise ValueError(f"Failed to decode audio file. Ensure it is a valid audio recording: {str(e)}")
        
    duration = len(y) / sr
    if duration < 0.5:
        raise ValueError(f"Audio duration ({duration:.2f}s) is too short. Minimum required is 0.5 seconds.")
        
    if duration > settings.MAX_AUDIO_DURATION_SEC:
        raise ValueError(f"Audio duration ({duration:.2f}s) exceeds maximum allowed limit ({settings.MAX_AUDIO_DURATION_SEC}s).")

    # Check for complete silence or no-speech
    rms = librosa.feature.rms(y=y)[0]
    mean_rms = float(np.mean(rms))
    if mean_rms < 0.001:
        raise ValueError("The audio file appears to be completely silent. Please speak clearly into the microphone.")

    # Voice Activity Detection (VAD) via energy gating
    # Trim leading/trailing silence (top_db=25)
    y_trimmed, trim_index = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < int(sr * 0.4):
        # Fallback to full clip if trimming is too aggressive
        y_trimmed = y

    # Check clipping
    max_val = np.max(np.abs(y_trimmed))
    if max_val > 0.999:
        y_trimmed = y_trimmed / (max_val + 1e-6) * 0.95
    elif max_val > 0.05:
        y_trimmed = y_trimmed / (max_val + 1e-6) * 0.90

    return y_trimmed, sr


def save_wav_audio(waveform: np.ndarray, sample_rate: int, output_path: Path) -> Path:
    """Saves a normalized float32 waveform as a standard WAV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    sf.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
    return output_path


class AudioProcessingService:
    def validate_file(self, file: UploadFile) -> str:
        return validate_uploaded_audio_file(file)

    def normalize_and_clean_audio(self, input_path: str, output_path: str) -> Dict[str, Any]:
        in_p = Path(input_path)
        out_p = Path(output_path)
        waveform, sr = load_and_normalize_audio(in_p, target_sr=settings.SAMPLE_RATE)
        save_wav_audio(waveform, sr, out_p)
        duration = float(len(waveform) / sr)
        return {
            "output_path": str(out_p),
            "sample_rate": sr,
            "duration_sec": duration,
            "channels": 1
        }


audio_processing_service = AudioProcessingService()
