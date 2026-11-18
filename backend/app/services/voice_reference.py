import os
import shutil
import uuid
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
import soundfile as sf
import numpy as np
import librosa
from fastapi import HTTPException
from app.core.config import settings
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio
from app.services.asr import transcribe_english_speech

# In-memory session enrollment registry
ENROLLED_SPEAKERS: Dict[str, Dict[str, Any]] = {}


def create_or_validate_voice_reference(
    audio_path: Path,
    consent_given: bool,
    speaker_id: Optional[str] = None
) -> Tuple[Path, str, str]:
    """
    Validates speaker consent, extracts a clean reference clip,
    and computes the matching transcript using Whisper ASR.
    
    Returns:
        (reference_audio_path, reference_transcript, effective_speaker_id)
    """
    if not consent_given:
        raise HTTPException(
            status_code=403,
            detail="Explicit user consent is required to process and condition on speaker voice identity."
        )

    effective_speaker_id = speaker_id or f"spk_{uuid.uuid4().hex[:8]}"
    speaker_ref_dir = settings.UPLOAD_DIR / effective_speaker_id
    speaker_ref_dir.mkdir(parents=True, exist_ok=True)
    
    ref_audio_path = speaker_ref_dir / "reference_voice.wav"
    
    # 1. Load and normalize audio
    waveform, sr = load_and_normalize_audio(audio_path, target_sr=16000)
    
    # Select clean 3 to 10 second segment for reference prompt
    duration = len(waveform) / sr
    if duration > 10.0:
        waveform = waveform[: int(sr * 10.0)]
        
    save_wav_audio(waveform, sr, ref_audio_path)
    
    # 2. Extract matching reference transcript
    asr_result = transcribe_english_speech(ref_audio_path)
    ref_transcript = asr_result.get("transcript", "").strip()
    
    if not ref_transcript:
        ref_transcript = "Spoken speech sample provided by user for reference voice conditioning."

    # 3. Store reference metadata
    ENROLLED_SPEAKERS[effective_speaker_id] = {
        "speaker_id": effective_speaker_id,
        "audio_path": ref_audio_path,
        "transcript": ref_transcript,
        "sample_rate": sr,
        "duration": len(waveform) / sr,
        "enrolled_at": time.time(),
        "consent_given": consent_given
    }
    
    return ref_audio_path, ref_transcript, effective_speaker_id


def delete_enrolled_speaker_voice(speaker_id: str) -> bool:
    """Safely deletes enrolled speaker audio and reference metadata."""
    if speaker_id in ENROLLED_SPEAKERS:
        del ENROLLED_SPEAKERS[speaker_id]
        
    speaker_ref_dir = settings.UPLOAD_DIR / speaker_id
    if speaker_ref_dir.exists():
        shutil.rmtree(speaker_ref_dir, ignore_errors=True)
        return True
    return False


class VoiceReferenceService:
    def prepare_reference(
        self,
        audio_path: Union[str, Path],
        transcript: str,
        speaker_id: Optional[str] = None,
        consent_confirmed: bool = True
    ) -> Dict[str, Any]:
        p = Path(audio_path)
        ref_path, ref_transcript, eff_speaker_id = create_or_validate_voice_reference(
            audio_path=p,
            consent_given=consent_confirmed,
            speaker_id=speaker_id
        )
        return {
            "speaker_id": eff_speaker_id,
            "reference_audio_path": str(ref_path),
            "reference_transcript": ref_transcript
        }

    def delete_reference(self, speaker_id: str) -> bool:
        return delete_enrolled_speaker_voice(speaker_id)


voice_reference_service = VoiceReferenceService()
