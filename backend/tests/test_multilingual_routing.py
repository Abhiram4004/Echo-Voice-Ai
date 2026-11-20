import pytest
import numpy as np
from pathlib import Path
from app.schemas.models import (
    SupportedLanguage,
    LANGUAGE_NAMES,
    ISO_TO_LANGUAGE,
    LANGUAGE_TO_ISO,
    resolve_language
)
from app.services.voice_reference import check_reference_audio_quality, enroll_voice_profile, list_voice_profiles, delete_voice_profile
from app.services.audio_processing import save_wav_audio
from app.core.config import settings


def test_language_resolution():
    # Test Flores codes
    assert resolve_language("tel_Telu") == SupportedLanguage.TELUGU
    assert resolve_language("hin_Deva") == SupportedLanguage.HINDI
    assert resolve_language("tam_Taml") == SupportedLanguage.TAMIL
    assert resolve_language("mal_Mlym") == SupportedLanguage.MALAYALAM
    assert resolve_language("eng_Latn") == SupportedLanguage.ENGLISH

    # Test ISO codes
    assert resolve_language("te") == SupportedLanguage.TELUGU
    assert resolve_language("hi") == SupportedLanguage.HINDI
    assert resolve_language("ta") == SupportedLanguage.TAMIL
    assert resolve_language("ml") == SupportedLanguage.MALAYALAM
    assert resolve_language("en") == SupportedLanguage.ENGLISH

    # Test names
    assert resolve_language("Telugu") == SupportedLanguage.TELUGU
    assert resolve_language("తెలుగు") == SupportedLanguage.TELUGU
    assert resolve_language("English") == SupportedLanguage.ENGLISH
    assert resolve_language("invalid_xyz") is None


def test_iso_bidirectional_mapping():
    for iso, lang in ISO_TO_LANGUAGE.items():
        assert LANGUAGE_TO_ISO[lang] == iso


def test_voice_quality_checks():
    sr = 24000
    # 1. Too short
    short_audio = np.zeros(sr // 2, dtype=np.float32)
    valid, msg = check_reference_audio_quality(short_audio, sr)
    assert not valid
    assert "too short" in msg.lower()

    # 2. Silent audio
    silent_audio = np.zeros(sr * 2, dtype=np.float32)
    valid, msg = check_reference_audio_quality(silent_audio, sr)
    assert not valid
    assert "quiet" in msg.lower() or "silent" in msg.lower()

    # 3. Severely clipped audio
    clipped_audio = np.ones(sr * 2, dtype=np.float32)
    valid, msg = check_reference_audio_quality(clipped_audio, sr)
    assert not valid
    assert "clipped" in msg.lower()

    # 4. Clean speech-like audio
    t = np.linspace(0, 2, sr * 2, endpoint=False)
    clean_audio = (0.2 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    valid, msg = check_reference_audio_quality(clean_audio, sr)
    assert valid


def test_voice_profile_lifecycle():
    sr = 24000
    t = np.linspace(0, 3, sr * 3, endpoint=False)
    # Generate 125 Hz test tone with harmonics
    sample_wav = (0.15 * np.sin(2 * np.pi * 125 * t) + 0.05 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    
    temp_path = settings.TEMP_DIR / "test_enroll_sample.wav"
    save_wav_audio(sample_wav, sr, temp_path)

    try:
        profile = enroll_voice_profile(
            audio_path=temp_path,
            name="Unit Test Voice",
            consent_given=True,
            user_transcript="Test speech sentence for unit verification.",
            source_language="eng_Latn"
        )

        assert profile.profile_id.startswith("prof_")
        assert profile.name == "Unit Test Voice"
        assert profile.duration_sec >= 2.0
        assert profile.consent_given is True

        # Check listed
        all_profs = list_voice_profiles()
        assert any(p.profile_id == profile.profile_id for p in all_profs)

        # Delete profile
        deleted = delete_voice_profile(profile.profile_id)
        assert deleted is True

        # Verify deletion
        all_profs_after = list_voice_profiles()
        assert not any(p.profile_id == profile.profile_id for p in all_profs_after)
    finally:
        if temp_path.exists():
            temp_path.unlink()
