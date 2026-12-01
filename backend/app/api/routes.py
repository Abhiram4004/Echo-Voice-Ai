import os
import shutil
import logging
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import settings
from app.schemas.models import (
    HealthResponse,
    ModelStatusResponse,
    LanguageInfo,
    VoiceProfileInfo,
    SupportedLanguage,
    LANGUAGE_NAMES,
    TranslationJobResponse,
    JobStatus,
    resolve_language
)
from app.services.jobs import job_manager
from app.services.asr import asr_service
from app.services.translation import translation_service
from app.services.tts import tts_service
from app.services.voice_reference import voice_reference_service
from app.services.speaker_similarity import speaker_similarity_service
from app.services.emotion import emotion_service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health():
    """Health check endpoint returning system status and version."""
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        project=settings.PROJECT_NAME
    )


@router.get("/models/status", response_model=ModelStatusResponse)
def get_model_status():
    """Returns runtime status and readiness of each AI model component."""
    return ModelStatusResponse(
        whisper={
            "model_size": settings.WHISPER_MODEL_SIZE,
            "status": "loaded" if asr_service.model is not None else "ready_for_lazy_load",
            "framework": "openai-whisper (Multilingual)"
        },
        translation={
            "primary_engine": "IndicTrans2 (HuggingFace)" if settings.HF_TOKEN else "NLLB-200-distilled-600M (Local Meta AI / FLORES-200)",
            "supported_languages": [l.value for l in SupportedLanguage],
            "many_to_many_routing": "English <-> Telugu, Hindi, Tamil, Malayalam",
            "gated_indictrans2_available": bool(settings.HF_TOKEN)
        },
        tts={
            "primary_engine": tts_service.engine_type,
            "voice_reference_conditioning": "active (VTLN & Mel Timbre Resynthesis)",
            "sample_rate": settings.TTS_SAMPLE_RATE,
            "supported_output_languages": [l.value for l in SupportedLanguage]
        },
        speaker_encoder={
            "architecture": "ECAPA-TDNN (192-dim) / MFCC Spectral Liftering",
            "framework": "SpeechBrain",
            "status": "ready"
        },
        emotion_classifier={
            "architecture": "CNN-BiLSTM (Log-Mel Spectrogram)",
            "classes": emotion_service.classes,
            "status": "loaded" if emotion_service.model is not None else "ready"
        }
    )


@router.get("/languages", response_model=List[LanguageInfo])
def get_languages():
    """Returns list of all supported languages for transcription, translation, and synthesis."""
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


# -------------------------------------------------------------------------
# Voice Profile Management Endpoints
# -------------------------------------------------------------------------

@router.post("/voice-profiles/enroll", response_model=VoiceProfileInfo)
async def enroll_voice_profile_endpoint(
    file: UploadFile = File(...),
    name: str = Form("My Voice Profile"),
    consent: bool = Form(True),
    transcript: Optional[str] = Form(None),
    source_language: Optional[str] = Form("auto")
):
    """
    Enrolls an authorized, clean 10–30 second reference voice sample with consent,
    stores it locally with verified transcript and F0 baseline.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file must have a filename.")

    temp_enroll_path = settings.TEMP_DIR / f"enroll_{file.filename}"
    try:
        with open(temp_enroll_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        profile_info = voice_reference_service.enroll(
            audio_path=temp_enroll_path,
            name=name,
            consent_given=consent,
            user_transcript=transcript,
            source_language=source_language
        )
        return profile_info
    finally:
        if temp_enroll_path.exists():
            temp_enroll_path.unlink(missing_ok=True)


@router.get("/voice-profiles", response_model=List[VoiceProfileInfo])
def list_voice_profiles_endpoint():
    """Lists all enrolled user voice profiles available for reference conditioning."""
    return voice_reference_service.list_profiles()


@router.get("/voice-profiles/{profile_id}/audio")
def get_voice_profile_audio(profile_id: str):
    """Streams the reference WAV audio of an enrolled voice profile."""
    profile = voice_reference_service.get_profile(profile_id)
    if not profile or not Path(profile.get("audio_path", "")).exists():
        raise HTTPException(status_code=404, detail="Voice profile audio not found.")

    return FileResponse(
        path=profile["audio_path"],
        media_type="audio/wav",
        filename=f"voice_profile_{profile_id}.wav"
    )


@router.delete("/voice-profiles/{profile_id}")
def delete_voice_profile_endpoint(profile_id: str):
    """Permanently deletes an enrolled voice profile and clears its audio references."""
    success = voice_reference_service.delete(profile_id)
    if not success:
        raise HTTPException(status_code=404, detail="Voice profile not found.")
    return {"message": f"Voice profile {profile_id} successfully deleted."}


# -------------------------------------------------------------------------
# Translation & Synthesis Pipeline Endpoints
# -------------------------------------------------------------------------

@router.post("/translate", response_model=TranslationJobResponse)
async def create_translation_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    languages: List[str] = Form(...),
    source_language: str = Form("auto"),
    consent: bool = Form(True),
    voice_profile_id: Optional[str] = Form(None),
    speaker_id: Optional[str] = Form(None)
):
    """
    Accepts source audio recording in ANY supported language,
    initiates multilingual transcription, neural translation to each target language,
    and voice-conditioned speech synthesis matching the user's vocal characteristics.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file must have a filename.")

    # Parse and validate target languages
    target_langs = []
    for item in languages:
        for sub_lang in item.split(","):
            cleaned = sub_lang.strip()
            resolved = resolve_language(cleaned)
            if resolved:
                if resolved.value not in target_langs:
                    target_langs.append(resolved.value)

    if not target_langs:
        # Default to Telugu
        target_langs = [SupportedLanguage.TELUGU.value]

    # Save uploaded audio file to temporary storage
    job = job_manager.create_job(
        source_language=source_language,
        voice_consent=consent,
        voice_profile_id=voice_profile_id
    )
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
        source_language=source_language,
        voice_profile_id=voice_profile_id
    )

    return job


@router.get("/jobs/{job_id}", response_model=TranslationJobResponse)
def get_job_status(job_id: str):
    """Retrieves status, transcripts, outputs, and research analytics for a job."""
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@router.get("/jobs/{job_id}/audio/{language}")
def get_job_audio(job_id: str, language: str):
    """Streams or downloads the synthesized WAV audio file for a specific target language."""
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
    """Downloads a single ZIP package containing source audio and all synthesized language WAVs."""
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
    """Cancels or removes a job and purges all associated audio and temp files."""
    success = job_manager.delete_job(job_id)
    if not success:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"message": f"Job {job_id} and associated files successfully deleted."}
