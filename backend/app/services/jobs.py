import os
import time
import uuid
import shutil
import zipfile
import logging
import asyncio
from typing import Dict, List, Optional
from pathlib import Path

from app.core.config import settings
from app.schemas.models import (
    JobStatus,
    TranslationJobResponse,
    LanguageOutput,
    AudioAnalytics,
    SupportedLanguage,
    LANGUAGE_NAMES,
)
from app.services.audio_processing import audio_processing_service
from app.services.asr import asr_service
from app.services.translation import translation_service
from app.services.tts import tts_service
from app.services.voice_reference import voice_reference_service
from app.services.prosody import prosody_service
from app.services.speaker_similarity import speaker_similarity_service
from app.services.emotion import emotion_service

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, TranslationJobResponse] = {}

    def create_job(self, voice_consent: bool = True) -> TranslationJobResponse:
        job_id = str(uuid.uuid4())
        now = time.time()
        job = TranslationJobResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            created_at=now,
            updated_at=now,
            voice_consent_given=voice_consent,
            stages_completed=[]
        )
        self._jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[TranslationJobResponse]:
        return self._jobs.get(job_id)

    def delete_job(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]

        # Cleanup files associated with this job
        for p in settings.OUTPUT_DIR.glob(f"{job_id}*"):
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                logger.warning(f"Failed to delete {p}: {e}")
        return True

    async def process_job_async(
        self,
        job_id: str,
        input_audio_path: str,
        target_languages: List[str],
        speaker_id: Optional[str] = None
    ):
        """
        Asynchronously runs the full EchoVoice AI pipeline for the given job.
        """
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.PROCESSING
        job.updated_at = time.time()
        start_time = time.time()

        try:
            # -------------------------------------------------------------
            # Stage 1: Audio Validation & Normalization
            # -------------------------------------------------------------
            norm_audio_path = str(settings.TEMP_DIR / f"{job_id}_norm.wav")
            audio_info = audio_processing_service.normalize_and_clean_audio(
                input_path=input_audio_path,
                output_path=norm_audio_path
            )
            job.stages_completed.append("audio_validation")
            job.updated_at = time.time()

            # Analyze source prosody, speaker embedding, emotion
            logger.info(f"[{job_id}] Analyzing source audio prosody & acoustics...")
            source_prosody = prosody_service.analyze_prosody(norm_audio_path)
            source_embedding = speaker_similarity_service.extract_embedding(norm_audio_path)
            source_emotion = emotion_service.predict_emotion(norm_audio_path)

            job.source_analytics = AudioAnalytics(
                prosody=source_prosody,
                speaker_similarity=None,
                emotion=source_emotion
            )

            # -------------------------------------------------------------
            # Stage 2: Whisper Speech Recognition (English ASR)
            # -------------------------------------------------------------
            logger.info(f"[{job_id}] Transcribing source English audio with Whisper...")
            asr_result = asr_service.transcribe(norm_audio_path)
            transcript = asr_result["text"].strip()
            if not transcript:
                raise ValueError("No intelligible speech detected in the audio recording.")
            
            job.source_transcript = transcript
            job.stages_completed.append("speech_recognition")
            job.updated_at = time.time()

            # -------------------------------------------------------------
            # Stage 3: Speaker Consent Verification & Reference Profile
            # -------------------------------------------------------------
            ref_path = None
            if job.voice_consent_given:
                ref_profile = voice_reference_service.prepare_reference(
                    audio_path=norm_audio_path,
                    transcript=transcript,
                    speaker_id=speaker_id or f"user_{job_id[:8]}",
                    consent_confirmed=True
                )
                ref_path = ref_profile["reference_audio_path"]
                job.stages_completed.append("voice_reference_prepared")
            else:
                logger.info(f"[{job_id}] Voice consent was not granted. Using generic synthesis parameters.")

            # -------------------------------------------------------------
            # Stage 4 & 5: Multilingual Translation & Voice Synthesis
            # -------------------------------------------------------------
            for lang_code in target_languages:
                try:
                    lang_enum = SupportedLanguage(lang_code)
                except ValueError:
                    logger.warning(f"Unsupported language requested: {lang_code}")
                    job.errors[lang_code] = f"Unsupported language: {lang_code}"
                    continue

                lang_meta = LANGUAGE_NAMES.get(lang_enum, {"name": lang_code})
                lang_display_name = lang_meta.get("name", lang_code)

                logger.info(f"[{job_id}] Translating to {lang_display_name} ({lang_code})...")
                translation_res = translation_service.translate(
                    text=transcript,
                    target_language=lang_enum
                )
                translated_text = translation_res["translated_text"]

                logger.info(f"[{job_id}] Synthesizing {lang_display_name} voice...")
                out_audio_filename = f"{job_id}_{lang_enum.value}.wav"
                out_audio_path = str(settings.OUTPUT_DIR / out_audio_filename)

                # Acoustic voice-conditioned synthesis
                await tts_service.synthesize_speech_async(
                    text=translated_text,
                    target_language=lang_enum,
                    output_path=out_audio_path,
                    reference_audio_path=ref_path if job.voice_consent_given else None,
                    reference_transcript=transcript if job.voice_consent_given else None
                )

                # Validate and analyze generated speech
                out_prosody = prosody_service.analyze_prosody(out_audio_path)
                out_similarity = speaker_similarity_service.compare_speakers(
                    reference_audio=norm_audio_path,
                    target_audio=out_audio_path
                )
                out_emotion = emotion_service.predict_emotion(out_audio_path)

                job.outputs[lang_code] = LanguageOutput(
                    language_id=lang_code,
                    language_name=lang_display_name,
                    translated_text=translated_text,
                    audio_url=f"/api/v1/jobs/{job_id}/audio/{lang_code}",
                    sample_rate=settings.TTS_SAMPLE_RATE,
                    duration_sec=out_prosody.total_duration_sec,
                    analytics=AudioAnalytics(
                        prosody=out_prosody,
                        speaker_similarity=out_similarity,
                        emotion=out_emotion
                    )
                )

            job.stages_completed.append("translation_and_synthesis")
            job.stages_completed.append("evaluation_and_analytics")

            # -------------------------------------------------------------
            # Stage 6: Create All-Languages ZIP Archive
            # -------------------------------------------------------------
            zip_filename = f"{job_id}_all_languages.zip"
            zip_path = settings.OUTPUT_DIR / zip_filename
            with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zipf:
                # Add source audio
                zipf.write(norm_audio_path, arcname=f"source_english_{job_id[:8]}.wav")
                # Add each generated language audio
                for lang_code, output in job.outputs.items():
                    target_wav = settings.OUTPUT_DIR / f"{job_id}_{lang_code}.wav"
                    if target_wav.exists():
                        zipf.write(str(target_wav), arcname=f"{output.language_name}_{lang_code}.wav")

            job.stages_completed.append("zip_packaging")
            job.status = JobStatus.COMPLETED

        except Exception as e:
            logger.error(f"Job {job_id} encountered an error: {e}", exc_info=True)
            job.status = JobStatus.FAILED
            job.errors["pipeline"] = str(e)
        finally:
            job.total_processing_time_sec = float(round(time.time() - start_time, 2))
            job.updated_at = time.time()
            # Clean up raw temp file
            if os.path.exists(input_audio_path):
                try:
                    os.unlink(input_audio_path)
                except Exception:
                    pass


job_manager = JobManager()
