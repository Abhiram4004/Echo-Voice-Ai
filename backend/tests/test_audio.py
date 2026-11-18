import pytest
import numpy as np
import soundfile as sf
from pathlib import Path
from app.services.audio_processing import audio_processing_service
from app.core.config import settings


@pytest.fixture
def sample_wav(tmp_path):
    wav_path = tmp_path / "test_tone.wav"
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 440 Hz sine wave tone
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t)
    # Add 0.5s of silence at the beginning and end
    silence = np.zeros(int(sr * 0.5))
    full_audio = np.concatenate([silence, waveform, silence])
    sf.write(str(wav_path), full_audio, sr)
    return str(wav_path)


def test_audio_normalization_and_vad(sample_wav, tmp_path):
    out_path = str(tmp_path / "normalized.wav")
    info = audio_processing_service.normalize_and_clean_audio(sample_wav, out_path)
    
    assert Path(out_path).exists()
    assert info["sample_rate"] == 16000
    assert info["channels"] == 1
    # Check that silence trimming reduced duration from 3.0s to ~2.0s
    assert info["duration_sec"] < 3.0
    assert info["duration_sec"] >= 1.5


def test_invalid_audio_rejection(tmp_path):
    invalid_file = tmp_path / "corrupt.wav"
    with open(invalid_file, "w") as f:
        f.write("not a real audio file content")
        
    out_path = str(tmp_path / "out.wav")
    with pytest.raises(ValueError):
        audio_processing_service.normalize_and_clean_audio(str(invalid_file), out_path)
