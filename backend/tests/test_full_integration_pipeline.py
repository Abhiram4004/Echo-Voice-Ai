import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import numpy as np

from app.main import app
from app.schemas.models import SupportedLanguage, resolve_language
from app.core.config import settings
from app.services.audio_processing import save_wav_audio
from app.services.translation import translate_text

client = TestClient(app)


def test_api_languages_list():
    res = client.get("/api/v1/languages")
    assert res.status_code == 200
    langs = res.json()
    assert len(langs) == 5
    ids = [l["id"] for l in langs]
    assert "eng_Latn" in ids
    assert "tel_Telu" in ids
    assert "hin_Deva" in ids
    assert "tam_Taml" in ids
    assert "mal_Mlym" in ids


def test_api_models_status():
    res = client.get("/api/v1/models/status")
    assert res.status_code == 200
    data = res.json()
    assert "whisper" in data
    assert "translation" in data
    assert "many_to_many_routing" in data["translation"]
    assert "tts" in data
    assert len(data["tts"]["supported_output_languages"]) == 5


def test_many_to_many_translation_routes():
    # 1. English -> Telugu + Hindi
    en_sample = "Hello, good morning."
    res_en = translate_text(en_sample, "eng_Latn", ["tel_Telu", "hin_Deva"])
    assert SupportedLanguage.TELUGU in res_en
    assert SupportedLanguage.HINDI in res_en
    assert len(res_en[SupportedLanguage.TELUGU]) > 0
    assert len(res_en[SupportedLanguage.HINDI]) > 0

    # 2. Telugu -> English + Tamil
    te_sample = "హలో, శుభోదయం."
    res_te = translate_text(te_sample, "tel_Telu", ["eng_Latn", "tam_Taml"])
    assert SupportedLanguage.ENGLISH in res_te
    assert SupportedLanguage.TAMIL in res_te
    assert len(res_te[SupportedLanguage.ENGLISH]) > 0
    assert len(res_te[SupportedLanguage.TAMIL]) > 0

    # 3. Hindi -> Telugu + Malayalam
    hi_sample = "नमस्ते, शुभ प्रभात।"
    res_hi = translate_text(hi_sample, "hin_Deva", ["tel_Telu", "mal_Mlym"])
    assert SupportedLanguage.TELUGU in res_hi
    assert SupportedLanguage.MALAYALAM in res_hi
    assert len(res_hi[SupportedLanguage.TELUGU]) > 0
    assert len(res_hi[SupportedLanguage.MALAYALAM]) > 0

    # 4. Same language re-synthesis route
    res_same = translate_text(te_sample, "tel_Telu", ["tel_Telu"])
    assert res_same[SupportedLanguage.TELUGU] == te_sample


def test_voice_profile_api():
    sr = 24000
    t = np.linspace(0, 3, sr * 3, endpoint=False)
    wav_data = (0.2 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    test_wav = settings.TEMP_DIR / "api_test_enroll.wav"
    save_wav_audio(wav_data, sr, test_wav)

    try:
        with open(test_wav, "rb") as f:
            res = client.post(
                "/api/v1/voice-profiles/enroll",
                data={
                    "name": "Integration Profile",
                    "consent": "true",
                    "transcript": "Test profile transcript",
                    "source_language": "eng_Latn"
                },
                files={"file": ("profile.wav", f, "audio/wav")}
            )
        assert res.status_code == 200
        pdata = res.json()
        prof_id = pdata["profile_id"]
        assert prof_id.startswith("prof_")
        assert pdata["name"] == "Integration Profile"
        assert pdata["f0_median"] > 50

        # List
        l_res = client.get("/api/v1/voice-profiles")
        assert l_res.status_code == 200
        assert any(p["profile_id"] == prof_id for p in l_res.json())

        # Audio stream
        a_res = client.get(f"/api/v1/voice-profiles/{prof_id}/audio")
        assert a_res.status_code == 200

        # Delete
        d_res = client.delete(f"/api/v1/voice-profiles/{prof_id}")
        assert d_res.status_code == 200
    finally:
        if test_wav.exists():
            test_wav.unlink()
