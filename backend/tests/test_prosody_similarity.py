import pytest
import numpy as np
import soundfile as sf
from app.services.prosody import prosody_service
from app.services.speaker_similarity import speaker_similarity_service


@pytest.fixture
def test_audios(tmp_path):
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # Audio 1: 220Hz harmonic tone
    audio1 = 0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t)
    path1 = str(tmp_path / "audio1.wav")
    sf.write(path1, audio1, sr)
    
    # Audio 2: Slightly different 230Hz tone
    audio2 = 0.5 * np.sin(2 * np.pi * 230 * t) + 0.25 * np.sin(2 * np.pi * 460 * t)
    path2 = str(tmp_path / "audio2.wav")
    sf.write(path2, audio2, sr)
    
    return path1, path2


def test_prosody_analysis(test_audios):
    path1, _ = test_audios
    metrics = prosody_service.analyze_prosody(path1)
    
    assert metrics.f0_mean > 0
    assert metrics.total_duration_sec > 1.5
    assert metrics.rms_energy_mean > 0
    assert 0 <= metrics.pause_duration_ratio <= 1.0


def test_speaker_similarity_comparison(test_audios):
    path1, path2 = test_audios
    similarity = speaker_similarity_service.compare_speakers(path1, path2)
    
    assert -1.0 <= similarity.cosine_similarity <= 1.0
    assert len(similarity.interpretation_note) > 10
    # Must contain research disclaimer
    assert "cross-language" in similarity.interpretation_note.lower() or "similarity" in similarity.interpretation_note.lower()
