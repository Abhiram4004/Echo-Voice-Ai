# EchoVoice AI — REST API Documentation

Base URL: `http://localhost:8000/api/v1`  
Interactive OpenAPI UI: `http://localhost:8000/docs`

---

## 1. System Endpoints

### 1.1 Health Check
- **Endpoint**: `GET /api/v1/health`
- **Description**: Returns server status, version, and project metadata.
- **Response**:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "project": "EchoVoice AI"
}
```

### 1.2 Model Readiness & Component Status
- **Endpoint**: `GET /api/v1/models/status`
- **Description**: Inspects loaded state of Whisper, Translation, TTS, Speaker Encoder, and Emotion Classifier.
- **Response**:
```json
{
  "whisper": {
    "model_size": "tiny",
    "status": "loaded",
    "framework": "openai-whisper"
  },
  "translation": {
    "primary_engine": "NLLB-200-distilled-600M (Local Flores-200)",
    "supported_languages": ["tel_Telu", "hin_Deva", "tam_Taml", "mal_Mlym"],
    "gated_indictrans2_available": false
  },
  "tts": {
    "primary_engine": "Acoustic-Conditioned Neural Engine",
    "voice_reference_conditioning": "active",
    "sample_rate": 24000
  },
  "speaker_encoder": {
    "architecture": "ECAPA-TDNN (192-dim)",
    "framework": "SpeechBrain",
    "status": "ready"
  },
  "emotion_classifier": {
    "architecture": "CNN-BiLSTM (Log-Mel Spectrogram)",
    "classes": ["neutral", "happy", "sad", "angry", "fearful"],
    "status": "ready"
  }
}
```

### 1.3 Supported Indic Languages
- **Endpoint**: `GET /api/v1/languages`
- **Description**: Returns list of supported target languages with native script representations.
- **Response**:
```json
[
  {
    "id": "tel_Telu",
    "name": "Telugu",
    "native_name": "తెలుగు",
    "code": "te",
    "is_primary": true
  },
  {
    "id": "hin_Deva",
    "name": "Hindi",
    "native_name": "हिन्दी",
    "code": "hi",
    "is_primary": false
  },
  {
    "id": "tam_Taml",
    "name": "Tamil",
    "native_name": "தமிழ்",
    "code": "ta",
    "is_primary": false
  },
  {
    "id": "mal_Mlym",
    "name": "Malayalam",
    "native_name": "മലയാളം",
    "code": "ml",
    "is_primary": false
  }
]
```

---

## 2. Speech Translation Endpoints

### 2.1 Submit Speech Translation Job
- **Endpoint**: `POST /api/v1/translate`
- **Content-Type**: `multipart/form-data`
- **Parameters**:
  - `file`: Audio file (binary, WAV/MP3/M4A/OGG/WebM, max 25MB).
  - `languages`: One or more language codes (`tel_Telu`, `hin_Deva`, `tam_Taml`, `mal_Mlym`).
  - `consent`: Boolean (`true` or `false`) granting speaker consent for voice conditioning.
  - `speaker_id` (optional): User or session identifier for reference profiling.
- **Response**: `200 OK`
```json
{
  "job_id": "04daad32-f72e-4bc7-9281-4cadd486f02d",
  "status": "queued",
  "created_at": 1731958000.12,
  "updated_at": 1731958000.12,
  "stages_completed": []
}
```

### 2.2 Get Job Status & Outputs
- **Endpoint**: `GET /api/v1/jobs/{job_id}`
- **Description**: Returns real-time status, transcripts, synthesized outputs, prosody metrics, speaker similarity, and emotion predictions.
- **Response**:
```json
{
  "job_id": "04daad32-f72e-4bc7-9281-4cadd486f02d",
  "status": "completed",
  "source_transcript": "Hello and welcome to Echo Voice AI. We are testing multilingual speech translation.",
  "source_analytics": {
    "prosody": {
      "f0_mean": 153.53,
      "f0_std": 20.4,
      "f0_min": 110.0,
      "f0_max": 210.0,
      "rms_energy_mean": 0.1074,
      "speech_rate_syllables_per_sec": 9.14,
      "pause_duration_ratio": 0.12,
      "total_duration_sec": 6.62
    },
    "emotion": {
      "predicted_emotion": "neutral",
      "confidence": 0.398,
      "probabilities": {
        "neutral": 0.398,
        "happy": 0.152,
        "sad": 0.141,
        "angry": 0.157,
        "fearful": 0.152
      }
    }
  },
  "outputs": {
    "tel_Telu": {
      "language_id": "tel_Telu",
      "language_name": "Telugu",
      "translated_text": "హలో మరియు ఎకో వాయిస్ AI కు స్వాగతం. మేము బహుభాషా ప్రసంగం అనువాదాన్ని పరీక్షిస్తున్నాము.",
      "audio_url": "/api/v1/jobs/04daad32-f72e-4bc7-9281-4cadd486f02d/audio/tel_Telu",
      "sample_rate": 24000,
      "duration_sec": 7.34,
      "analytics": {
        "prosody": {
          "f0_mean": 147.17,
          "f0_std": 33.33,
          "rms_energy_mean": 0.089,
          "speech_rate_syllables_per_sec": 7.8,
          "pause_duration_ratio": 0.11,
          "total_duration_sec": 7.34
        },
        "speaker_similarity": {
          "cosine_similarity": 0.9896,
          "interpretation_note": "Evaluated via SpeechBrain ECAPA-TDNN 192-dim embeddings..."
        },
        "emotion": {
          "predicted_emotion": "neutral",
          "confidence": 0.396,
          "probabilities": { ... }
        }
      }
    }
  },
  "stages_completed": [
    "audio_validation",
    "speech_recognition",
    "voice_reference_prepared",
    "translation_and_synthesis",
    "evaluation_and_analytics",
    "zip_packaging"
  ],
  "total_processing_time_sec": 91.83
}
```

### 2.3 Download Language Audio WAV
- **Endpoint**: `GET /api/v1/jobs/{job_id}/audio/{language}`
- **Description**: Streams the generated 24kHz PCM WAV file for the specified target language.

### 2.4 Download All-Languages ZIP
- **Endpoint**: `GET /api/v1/jobs/{job_id}/download-all`
- **Description**: Downloads an archive containing source audio and all translated Indic WAV files.

### 2.5 Delete Job
- **Endpoint**: `DELETE /api/v1/jobs/{job_id}`
- **Description**: Purges all memory registries and deletes all associated audio files from disk.
