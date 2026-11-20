import os
from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
MODELS_DIR = BASE_DIR / "models"
TEMP_DIR = BASE_DIR / "temp_audio"
PROFILES_DIR = BASE_DIR / "voice_profiles"

for d in [UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR, TEMP_DIR, PROFILES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


class Settings(BaseModel):
    PROJECT_NAME: str = "EchoVoice AI"
    VERSION: str = "1.1.0"
    API_V1_STR: str = "/api/v1"
    
    # Storage Paths
    BASE_DIR: Path = BASE_DIR
    UPLOAD_DIR: Path = UPLOAD_DIR
    OUTPUT_DIR: Path = OUTPUT_DIR
    MODELS_DIR: Path = MODELS_DIR
    TEMP_DIR: Path = TEMP_DIR
    PROFILES_DIR: Path = PROFILES_DIR
    
    # Models
    WHISPER_MODEL_SIZE: str = os.getenv("WHISPER_MODEL_SIZE", "tiny")
    NLLB_MODEL_NAME: str = os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M")
    INDICTRANS2_MODEL_NAME: str = os.getenv("INDICTRANS2_MODEL_NAME", "ai4bharat/indictrans2-en-indic-dist-200M")
    INDICF5_MODEL_NAME: str = os.getenv("INDICF5_MODEL_NAME", "ai4bharat/IndicF5")
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")
    
    # Processing Limits
    MAX_AUDIO_SIZE_BYTES: int = 25 * 1024 * 1024  # 25 MB
    MAX_AUDIO_DURATION_SEC: float = 60.0  # 60 seconds
    SAMPLE_RATE: int = 16000  # Normalized processing sample rate
    TTS_SAMPLE_RATE: int = 24000  # TTS output sample rate


settings = Settings()
