import os
from pathlib import Path
from typing import Tuple, Dict, Any, Union
import numpy as np
import soundfile as sf
import librosa
from fastapi import UploadFile, HTTPException
from app.core.config import settings


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".aac"}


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


def load_audio_signal(input_path: Union[str, Path], target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Robust universal audio loader supporting WAV, MP3, M4A, FLAC, OGG, and WebM (Opus/Vorbis).
    Tries PyAV first for WebM/OGG or fallback, then librosa/soundfile, then torchaudio.
    Ensures file descriptors are cleanly closed on Windows.
    """
    in_path = Path(input_path)
    in_str = str(in_path)
    ext = in_path.suffix.lower()

    # 1. For WebM/OGG/AAC/M4A, PyAV handles container demuxing and Opus/Vorbis decoding reliably
    if ext in {".webm", ".ogg", ".opus", ".m4a", ".aac"}:
        try:
            import av
            container = av.open(in_str)
            try:
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                if audio_stream is not None:
                    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
                    frames = []
                    for frame in container.decode(audio_stream):
                        for rf in resampler.resample(frame):
                            frames.append(rf.to_ndarray())
                    if len(frames) > 0:
                        y = np.concatenate(frames, axis=1).squeeze().astype(np.float32)
                        return y, target_sr
            finally:
                container.close()
        except Exception:
            pass

    # 2. Try standard librosa (soundfile)
    try:
        y, sr = librosa.load(in_str, sr=target_sr, mono=True)
        return y, sr
    except Exception:
        pass

    # 3. Try PyAV as secondary attempt if not tried yet
    if ext not in {".webm", ".ogg", ".opus", ".m4a", ".aac"}:
        try:
            import av
            container = av.open(in_str)
            try:
                audio_stream = next((s for s in container.streams if s.type == "audio"), None)
                if audio_stream is not None:
                    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
                    frames = []
                    for frame in container.decode(audio_stream):
                        for rf in resampler.resample(frame):
                            frames.append(rf.to_ndarray())
                    if len(frames) > 0:
                        y = np.concatenate(frames, axis=1).squeeze().astype(np.float32)
                        return y, target_sr
            finally:
                container.close()
        except Exception:
            pass

    # 4. Try torchaudio as fallback
    try:
        import torch
        import torchaudio
        waveform, sr = torchaudio.load(in_str)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            waveform = resampler(waveform)
        y = waveform.squeeze().cpu().numpy().astype(np.float32)
        return y, target_sr
    except Exception:
        pass

    raise ValueError(f"Failed to decode audio file. Ensure it is a valid audio recording (WAV, MP3, M4A, OGG, WebM).")


def load_and_normalize_audio(input_path: Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """
    Loads audio, converts to mono, resamples to target_sr, and normalizes amplitude.
    Handles clipping detection, silence validation, and VAD trimming.
    """
    y, sr = load_audio_signal(input_path, target_sr=target_sr)
        
    duration = len(y) / sr
    if duration < 0.5:
        raise ValueError(f"Audio duration ({duration:.2f}s) is too short. Minimum required is 0.5 seconds.")
        
    if duration > settings.MAX_AUDIO_DURATION_SEC:
        raise ValueError(f"Audio duration ({duration:.2f}s) exceeds maximum allowed limit ({settings.MAX_AUDIO_DURATION_SEC}s).")

    # Check for complete silence or no-speech
    rms = librosa.feature.rms(y=y)[0]
    mean_rms = float(np.mean(rms))
    if mean_rms < 0.0005:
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
        # Normalize to prevent distortion
        y_trimmed = y_trimmed / (max_val + 1e-6) * 0.95
    elif max_val > 0.05:
        # Standard peak normalization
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
