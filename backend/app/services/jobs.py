import os
import time
import uuid
import shutil
import zipfile
import logging
import asyncio
from typing import Dict, List, Optional, Union
from pathlib import Path

from app.core.config import settings
from app.schemas.models import (
    JobStatus,
    TranslationJobResponse,
    LanguageOutput,
    AudioAnalytics,
    SupportedLanguage,
    LANGUAGE_NAMES,
    resolve_language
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

    def create_job(
        self,
        source_language: str = "auto",
        voice_consent: bool = True,
        voice_profile_id: Optional[str] = None
    ) -> TranslationJobResponse:
        job_id = str(uuid.uuid4())
        now = time.time()
        job = TranslationJobResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            created_at=now,
            updated_at=now,
            source_language=source_language,
            voice_consent_given=voice_consent,
            voice_profile_id=voice_profile_id,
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
                
        for p in settings.TEMP_DIR.glob(f"{job_id}*"):
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                logger.warning(f"Failed to delete temp file {p}: {e}")

        return True

    async def process_job_async(
        self,
        job_id: str,
        input_audio_path: str,
        target_languages: List[str],
        source_language: Optional[str] = "auto",
        voice_profile_id: Optional[str] = None,
        **kwargs
    ):
        """
        Asynchronously runs the full EchoVoice AI multilingual pipeline for the given job.
        Supports any-to-any translation across English, Telugu, Hindi, Tamil, and Malayalam.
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
            source_emotion = emotion_service.predict_emotion(norm_audio_path)

            job.source_analytics = AudioAnalytics(
                prosody=source_prosody,
                speaker_similarity=None,
                emotion=source_emotion
            )

            # -------------------------------------------------------------
            # Stage 2: Multilingual Speech Recognition (Whisper)
            # -------------------------------------------------------------
            logger.info(f"[{job_id}] Transcribing source audio with Multilingual Whisper (source_lang='{source_language}')...")
            asr_result = asr_service.transcribe(norm_audio_path, source_language=source_language)
            transcript = asr_result.get("text", "").strip()
            if not transcript:
                raise ValueError("No intelligible speech detected in the audio recording.")
            
            detected_flores = asr_result.get("language", "eng_Latn")
            detected_confidence = asr_result.get("confidence", 1.0)
            
            job.source_transcript = transcript
            job.detected_source_language = detected_flores
            job.detected_language_confidence = detected_confidence
            job.stages_completed.append("speech_recognition")
            job.updated_at = time.time()

            # -------------------------------------------------------------
            # Stage 3: Speaker Consent Verification & Reference Voice
            # -------------------------------------------------------------
            ref_path = None
            ref_transcript = None
            if job.voice_consent_given:
                ref_path, ref_transcript = voice_reference_service.prepare_reference(
                    job_id=job_id,
                    audio_path=Path(norm_audio_path),
                    transcript=transcript,
                    consent_given=True,
                    voice_profile_id=voice_profile_id or job.voice_profile_id
                )
                if ref_path and ref_path.exists():
                    job.stages_completed.append("voice_reference_prepared")
                else:
                    logger.warning(f"[{job_id}] Reference voice preparation produced no valid reference.")
            else:
                logger.info(f"[{job_id}] Voice consent was not granted. Using generic synthesis parameters.")

            # -------------------------------------------------------------
            # Stage 4 & 5: Multilingual Many-to-Many Translation & Voice Synthesis
            # -------------------------------------------------------------
            effective_src_lang = resolve_language(job.detected_source_language) or SupportedLanguage.ENGLISH

            for lang_str in target_languages:
                lang_enum = resolve_language(lang_str)
                if not lang_enum:
                    logger.warning(f"Unsupported language requested: {lang_str}")
                    job.errors[lang_str] = f"Unsupported language: {lang_str}"
                    continue

                lang_meta = LANGUAGE_NAMES.get(lang_enum, {"name": lang_str})
                lang_display_name = lang_meta.get("name", lang_str)

                try:
                    # Neural Translation
                    logger.info(f"[{job_id}] Translating from {effective_src_lang.value} to {lang_display_name} ({lang_enum.value})...")
                    translation_res = translation_service.translate(
                        text=transcript,
                        source_language=effective_src_lang,
                        target_language=lang_enum
                    )
                    translated_text = translation_res["translated_text"]
                    if not translated_text or not translated_text.strip():
                        raise ValueError(f"Translation produced empty text for {lang_display_name}")

                    # Voice-Conditioned Synthesis
                    logger.info(f"[{job_id}] Synthesizing {lang_display_name} voice conditioned on user reference...")
                    out_audio_filename = f"{job_id}_{lang_enum.value}.wav"
                    out_audio_path = str(settings.OUTPUT_DIR / out_audio_filename)

                    out_path, engine_desc, is_conditioned = await tts_service.synthesize_speech_async(
                        text=translated_text,
                        target_language=lang_enum,
                        output_path=out_audio_path,
                        reference_audio_path=str(ref_path) if ref_path else None,
                        reference_transcript=ref_transcript
                    )

                    # Validate and analyze generated speech
                    out_prosody = prosody_service.analyze_prosody(out_audio_path)
                    out_similarity = speaker_similarity_service.compare_speakers(
                        reference_audio=str(ref_path) if ref_path else norm_audio_path,
                        target_audio=out_audio_path
                    )
                    out_emotion = emotion_service.predict_emotion(out_audio_path)

                    job.outputs[lang_enum.value] = LanguageOutput(
                        language_id=lang_enum.value,
                        language_name=lang_display_name,
                        translated_text=translated_text,
                        audio_url=f"/api/v1/jobs/{job_id}/audio/{lang_enum.value}",
                        sample_rate=settings.TTS_SAMPLE_RATE,
                        duration_sec=out_prosody.total_duration_sec,
                        status="completed",
                        synthesis_model=engine_desc,
                        voice_conditioned=is_conditioned,
                        analytics=AudioAnalytics(
                            prosody=out_prosody,
                            speaker_similarity=out_similarity,
                            emotion=out_emotion
                        )
                    )
                except Exception as lang_err:
                    logger.error(f"[{job_id}] Failed generating {lang_display_name}: {lang_err}", exc_info=True)
                    job.errors[lang_enum.value] = str(lang_err)
                    job.outputs[lang_enum.value] = LanguageOutput(
                        language_id=lang_enum.value,
                        language_name=lang_display_name,
                        translated_text=translated_text if ("translated_text" in locals() and translated_text) else "",
                        audio_url=None,
                        status="failed",
                        synthesis_model="None",
                        voice_conditioned=False,
                        error=str(lang_err)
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
                zipf.write(norm_audio_path, arcname=f"source_{effective_src_lang.value}_{job_id[:8]}.wav")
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
            # Clean up raw temp upload file
            if os.path.exists(input_audio_path):
                try:
                    os.unlink(input_audio_path)
                except Exception:
                    pass


job_manager = JobManager()
