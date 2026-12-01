from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from enum import Enum


class SupportedLanguage(str, Enum):
    ENGLISH = "eng_Latn"
    TELUGU = "tel_Telu"
    HINDI = "hin_Deva"
    TAMIL = "tam_Taml"
    MALAYALAM = "mal_Mlym"


LANGUAGE_NAMES: Dict[SupportedLanguage, Dict[str, str]] = {
    SupportedLanguage.ENGLISH: {
        "name": "English",
        "native": "English",
        "code": "en",
        "edge_voice": "en-IN-PrabhatNeural",
        "edge_voice_female": "en-IN-NeerjaNeural"
    },
    SupportedLanguage.TELUGU: {
        "name": "Telugu",
        "native": "తెలుగు",
        "code": "te",
        "edge_voice": "te-IN-MohanNeural",
        "edge_voice_female": "te-IN-ShrutiNeural"
    },
    SupportedLanguage.HINDI: {
        "name": "Hindi",
        "native": "हिन्दी",
        "code": "hi",
        "edge_voice": "hi-IN-MadhurNeural",
        "edge_voice_female": "hi-IN-SwaraNeural"
    },
    SupportedLanguage.TAMIL: {
        "name": "Tamil",
        "native": "தமிழ்",
        "code": "ta",
        "edge_voice": "ta-IN-ValluvarNeural",
        "edge_voice_female": "ta-IN-PallaviNeural"
    },
    SupportedLanguage.MALAYALAM: {
        "name": "Malayalam",
        "native": "മലയാളം",
        "code": "ml",
        "edge_voice": "ml-IN-MidhunNeural",
        "edge_voice_female": "ml-IN-SobhanaNeural"
    }
}

# ISO code <-> SupportedLanguage lookup tables
ISO_TO_LANGUAGE: Dict[str, SupportedLanguage] = {
    "en": SupportedLanguage.ENGLISH,
    "te": SupportedLanguage.TELUGU,
    "hi": SupportedLanguage.HINDI,
    "ta": SupportedLanguage.TAMIL,
    "ml": SupportedLanguage.MALAYALAM,
}

LANGUAGE_TO_ISO: Dict[SupportedLanguage, str] = {
    v: k for k, v in ISO_TO_LANGUAGE.items()
}


def resolve_language(lang_input: Any) -> Optional[SupportedLanguage]:
    """
    Resolves an enum, Flores code ('tel_Telu'), ISO code ('te'), enum member name ('TELUGU'),
    or display name ('Telugu' / 'తెలుగు') into a valid SupportedLanguage enum.
    """
    if lang_input is None:
        return None
    if isinstance(lang_input, SupportedLanguage):
        return lang_input
        
    cleaned = str(lang_input).strip()
    if not cleaned:
        return None
        
    # Handle string representations like 'SupportedLanguage.TELUGU'
    if "." in cleaned:
        cleaned = cleaned.split(".")[-1].strip()
        
    # 1. Match enum member name (e.g. 'TELUGU', 'ENGLISH')
    for name, member in SupportedLanguage.__members__.items():
        if name.lower() == cleaned.lower():
            return member

    # 2. Check direct enum value match (e.g. 'tel_Telu')
    for l in SupportedLanguage:
        if l.value.lower() == cleaned.lower():
            return l

    # 3. Check ISO code match (e.g. 'te', 'hi', 'en', 'ta', 'ml')
    if cleaned.lower() in ISO_TO_LANGUAGE:
        return ISO_TO_LANGUAGE[cleaned.lower()]

    # 4. Check language name or native name match (e.g. 'Telugu', 'తెలుగు')
    for l, meta in LANGUAGE_NAMES.items():
        if meta["name"].lower() == cleaned.lower() or meta["native"].lower() == cleaned.lower():
            return l

    return None


class LanguageInfo(BaseModel):
    id: str
    name: str
    native_name: str
    code: str
    is_primary: bool = False


class VoiceProfileInfo(BaseModel):
    profile_id: str
    name: str
    transcript: str
    duration_sec: float
    created_at: float
    f0_median: float
    consent_given: bool = True
    audio_url: str


class HealthResponse(BaseModel):
    status: str
    version: str
    project: str


class ModelStatusResponse(BaseModel):
    whisper: Dict[str, Any]
    translation: Dict[str, Any]
    tts: Dict[str, Any]
    speaker_encoder: Dict[str, Any]
    emotion_classifier: Dict[str, Any]


class ProsodyMetrics(BaseModel):
    f0_mean: float = Field(description="Mean fundamental frequency (Hz)")
    f0_std: float = Field(description="Standard deviation of fundamental frequency (Hz)")
    f0_min: float = Field(description="Minimum fundamental frequency (Hz)")
    f0_max: float = Field(description="Maximum fundamental frequency (Hz)")
    rms_energy_mean: float = Field(description="Mean Root Mean Square energy")
    speech_rate_syllables_per_sec: float = Field(description="Estimated syllables per second")
    pause_duration_ratio: float = Field(description="Ratio of silence/pause duration to total duration")
    total_duration_sec: float = Field(description="Total duration in seconds")


class SpeakerSimilarityMetrics(BaseModel):
    cosine_similarity: float = Field(description="Raw cosine similarity between ECAPA-TDNN embeddings")
    interpretation_note: str = Field(description="Scientific interpretation note regarding cross-language comparability")


class EmotionPrediction(BaseModel):
    predicted_emotion: str
    confidence: float
    probabilities: Dict[str, float]


class AudioAnalytics(BaseModel):
    prosody: ProsodyMetrics
    speaker_similarity: Optional[SpeakerSimilarityMetrics] = None
    emotion: Optional[EmotionPrediction] = None


class LanguageOutput(BaseModel):
    language_id: str
    language_name: str
    translated_text: str
    audio_url: Optional[str] = None
    sample_rate: int = 24000
    duration_sec: float = 0.0
    status: str = "completed"  # completed, failed, unsupported
    synthesis_model: str = "EchoVoice Voice-Preservation Engine"
    voice_conditioned: bool = True
    error: Optional[str] = None
    analytics: Optional[AudioAnalytics] = None


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TranslationJobResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: float
    updated_at: float
    source_language: str = "auto"
    detected_source_language: Optional[str] = None
    detected_language_confidence: Optional[float] = None
    source_transcript: Optional[str] = None
    source_analytics: Optional[AudioAnalytics] = None
    outputs: Dict[str, LanguageOutput] = Field(default_factory=dict)
    errors: Dict[str, str] = Field(default_factory=dict)
    stages_completed: List[str] = Field(default_factory=list)
    total_processing_time_sec: Optional[float] = None
    voice_consent_given: bool = True
    voice_profile_id: Optional[str] = None
