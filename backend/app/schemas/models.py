from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field
from enum import Enum


class SupportedLanguage(str, Enum):
    TELUGU = "tel_Telu"
    HINDI = "hin_Deva"
    TAMIL = "tam_Taml"
    MALAYALAM = "mal_Mlym"


LANGUAGE_NAMES = {
    SupportedLanguage.TELUGU: {"name": "Telugu", "native": "తెలుగు", "code": "te", "edge_voice": "te-IN-MohanNeural"},
    SupportedLanguage.HINDI: {"name": "Hindi", "native": "हिन्दी", "code": "hi", "edge_voice": "hi-IN-MadhurNeural"},
    SupportedLanguage.TAMIL: {"name": "Tamil", "native": "தமிழ்", "code": "ta", "edge_voice": "ta-IN-ValluvarNeural"},
    SupportedLanguage.MALAYALAM: {"name": "Malayalam", "native": "മലയാളം", "code": "ml", "edge_voice": "ml-IN-MidhunNeural"}
}


class LanguageInfo(BaseModel):
    id: str
    name: str
    native_name: str
    code: str
    is_primary: bool = False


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
    audio_url: str
    sample_rate: int
    duration_sec: float
    analytics: AudioAnalytics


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
    source_transcript: Optional[str] = None
    source_analytics: Optional[AudioAnalytics] = None
    outputs: Dict[str, LanguageOutput] = Field(default_factory=dict)
    errors: Dict[str, str] = Field(default_factory=dict)
    stages_completed: List[str] = Field(default_factory=list)
    total_processing_time_sec: Optional[float] = None
    voice_consent_given: bool = True
