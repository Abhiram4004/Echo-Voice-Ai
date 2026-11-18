import os
import shutil
import logging
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import settings
from app.schemas.models import (
    HealthResponse,
    ModelStatusResponse,
    LanguageInfo,
    SupportedLanguage,
    LANGUAGE_NAMES,
    TranslationJobResponse,
    JobStatus
)
from app.services.jobs import job_manager
from app.services.asr import asr_service
from app.services.translation import translation_service
from app.services.tts import tts_service
from app.services.speaker_similarity import speaker_similarity_service
from app.services.emotion import emotion_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health():
    """
    Health check endpoint returning system status and version.
    """
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        project=settings.PROJECT_NAME
    )


@router.get("/models/status", response_model=ModelStatusResponse)
def get_model_status():
    """
    Returns runtime status and readiness of each AI model component.
    """
    return ModelStatusResponse(
        whisper={
            "model_size": settings.WHISPER_MODEL_SIZE,
            "status": "loaded" if asr_service.model is not None else "ready_for_lazy_load",
            "framework": "openai-whisper"
        },
        translation={
            "primary_engine": "IndicTrans2 (HuggingFace)" if settings.HF_TOKEN else "NLLB-200-distilled-600M (Local Flores-200)",
            "supported_languages": [l.value for l in SupportedLanguage],
            "gated_indictrans2_available": bool(settings.HF_TOKEN)
        },
        tts={
            "primary_engine": "IndicF5 (Neural Voice Reference)" if settings.HF_TOKEN else "Acoustic-Conditioned Neural Engine",
            "voice_reference_conditioning": "active",
            "sample_rate": settings.TTS_SAMPLE_RATE
        },
        speaker_encoder={
            "architecture": "ECAPA-TDNN (192-dim)",
            "framework": "SpeechBrain",
            "status": "loaded" if speaker_similarity_service.encoder is not None else "ready"
        },
        emotion_classifier={
            "architecture": "CNN-BiLSTM (Log-Mel Spectrogram)",
            "classes": emotion_service.classes,
            "status": "loaded" if emotion_service.model is not None else "ready"
        }
    )


@router.get("/languages", response_model=List[LanguageInfo])
def get_languages():
    """
    Returns list of supported target languages for translation and synthesis.
    """
    languages = []
    for lang_enum in SupportedLanguage:
        meta = LANGUAGE_NAMES[lang_enum]
        languages.append(
            LanguageInfo(
                id=lang_enum.value,
                name=meta["name"],
                native_name=meta["native"],
                code=meta["code"],
                is_primary=(lang_enum == SupportedLanguage.TELUGU)
            )
        )
    return languages


@router.post("/translate", response_model=TranslationJobResponse)
async def create_translation_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    languages: List[str] = Form(...),
    consent: bool = Form(True),
    speaker_id: Optional[str] = Form(None)
):
    """
    Accepts source audio recording and requested target languages,
    initiates the asynchronous translation and synthesis pipeline.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file must have a filename.")

    # Parse languages if sent as comma-separated or list of strings
    target_langs = []
    for item in languages:
        for sub_lang in item.split(","):
            cleaned = sub_lang.strip()
            if cleaned and cleaned in [l.value for l in SupportedLanguage]:
                if cleaned not in target_langs:
                    target_langs.append(cleaned)

    if not target_langs:
        # Default to Telugu as specified by prompt
        target_langs = [SupportedLanguage.TELUGU.value]

    # Save uploaded audio file to temporary storage
    job = job_manager.create_job(voice_consent=consent)
    temp_upload_path = str(settings.UPLOAD_DIR / f"{job.job_id}_raw_{file.filename}")

    try:
        with open(temp_upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save upload: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded audio file.")

    # Schedule background processing
    background_tasks.add_task(
        job_manager.process_job_async,
        job_id=job.job_id,
        input_audio_path=temp_upload_path,
        target_languages=target_langs,
        speaker_id=speaker_id
    )

    return job


@router.get("/jobs/{job_id}", response_model=TranslationJobResponse)
def get_job_status(job_id: str):
    """
    Retrieves the status, transcripts, generated outputs, and research analytics for a job.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@router.get("/jobs/{job_id}/audio/{language}")
def get_job_audio(job_id: str, language: str):
    """
    Streams or downloads the synthesized WAV audio file for a specific target language.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    audio_file = settings.OUTPUT_DIR / f"{job_id}_{language}.wav"
    if not audio_file.exists():
        raise HTTPException(status_code=404, detail=f"Audio file for {language} not found or synthesis not finished.")

    return FileResponse(
        path=str(audio_file),
        media_type="audio/wav",
        filename=f"echovoice_{language}_{job_id[:8]}.wav"
    )


@router.get("/jobs/{job_id}/download-all")
def download_all_languages_zip(job_id: str):
    """
    Downloads a single ZIP package containing the source audio and all synthesized language WAVs.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    zip_file = settings.OUTPUT_DIR / f"{job_id}_all_languages.zip"
    if not zip_file.exists():
        raise HTTPException(status_code=404, detail="ZIP package not found or job still processing.")

    return FileResponse(
        path=str(zip_file),
        media_type="application/zip",
        filename=f"echovoice_translated_speech_{job_id[:8]}.zip"
    )


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    """
    Cancels or removes a job and purges all associated audio and temp files.
    """
    success = job_manager.delete_job(job_id)
    if not success:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"message": f"Job {job_id} and associated files successfully deleted."}
