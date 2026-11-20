import pytest
from app.api.routes import get_health, get_model_status, get_languages
from app.schemas.models import SupportedLanguage
from app.services.voice_reference import list_voice_profiles


def test_health_endpoint():
    res = get_health()
    assert res.status == "healthy"
    assert res.project == "EchoVoice AI"


def test_models_status_endpoint():
    res = get_model_status()
    assert res.whisper["model_size"] == "tiny"
    assert "translation" in res.model_dump()
    assert "tts" in res.model_dump()
    assert "speaker_encoder" in res.model_dump()
    assert "emotion_classifier" in res.model_dump()
    assert len(res.emotion_classifier["classes"]) == 5


def test_languages_endpoint():
    languages = get_languages()
    assert len(languages) == 5
    lang_ids = [l.id for l in languages]
    assert "tel_Telu" in lang_ids
    assert "hin_Deva" in lang_ids
    assert "tam_Taml" in lang_ids
    assert "mal_Mlym" in lang_ids
    assert "eng_Latn" in lang_ids
    
    # Check primary language is Telugu
    telugu = next(l for l in languages if l.id == "tel_Telu")
    assert telugu.is_primary is True
    assert telugu.native_name == "తెలుగు"


def test_voice_profiles_list():
    profiles = list_voice_profiles()
    assert isinstance(profiles, list)
