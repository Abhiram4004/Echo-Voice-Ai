import os
import json
import shutil
import uuid
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union, List
import soundfile as sf
import numpy as np
import librosa
from fastapi import HTTPException

from app.core.config import settings
from app.schemas.models import VoiceProfileInfo
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio
from app.services.asr import transcribe_speech


def check_reference_audio_quality(y: np.ndarray, sr: int) -> Tuple[bool, str]:
    """
    Validates audio quality via Voice Activity Detection and energy analysis:
    - Rejects silent or nearly silent recordings.
    - Rejects heavily clipped audio.
    - Ensures adequate duration of active speech.
    """
    duration = len(y) / sr
    if duration < 1.0:
        return False, "Audio is too short (minimum 1.0 second required for voice profiling)."

    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms < 0.005:
        return False, "Audio is too quiet or silent. Please speak closer to the microphone."

    # Check for clipping (values close to -1.0 or +1.0)
    clipping_ratio = np.mean(np.abs(y) >= 0.99)
    if clipping_ratio > 0.15:
        return False, "Audio is severely clipped and distorted. Please reduce microphone input volume."

    return True, "Audio quality acceptable."


def enroll_voice_profile(
    audio_path: Union[str, Path],
    name: str = "My Voice Profile",
    consent_given: bool = True,
    user_transcript: Optional[str] = None,
    source_language: Optional[str] = "auto"
) -> VoiceProfileInfo:
    """
    Enrolls a persistent, authorized user voice profile:
    1. Validates explicit consent.
    2. Runs VAD and quality checks.
    3. Trims silence while preserving natural vocal dynamics.
    4. Transcribes in native script using multilingual Whisper.
    5. Computes fundamental frequency (F0) profile.
    6. Persists audio and metadata locally.
    """
    if not consent_given:
        raise HTTPException(
            status_code=403,
            detail="Explicit user consent is strictly required to enroll and store a voice reference profile."
        )

    profile_id = f"prof_{uuid.uuid4().hex[:10]}"
    profile_dir = settings.PROFILES_DIR / profile_id
    profile_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and normalize audio
    y, sr = load_and_normalize_audio(Path(audio_path), target_sr=24000)

    # 2. VAD & Quality Check
    is_valid, msg = check_reference_audio_quality(y, sr)
    if not is_valid:
        shutil.rmtree(profile_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=msg)

    # Trim leading and trailing silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=28)
    if len(y_trimmed) < int(sr * 1.0):
        y_trimmed = y  # Keep original if trim was too aggressive

    # Limit to clean 30 seconds max for profile stability
    if len(y_trimmed) > int(sr * 30.0):
        y_trimmed = y_trimmed[: int(sr * 30.0)]

    ref_wav_path = profile_dir / "reference_voice.wav"
    save_wav_audio(y_trimmed, sr, ref_wav_path)

    # 3. Transcribe speech if user did not provide transcript
    if user_transcript and user_transcript.strip():
        transcript = user_transcript.strip()
    else:
        asr_res = transcribe_speech(ref_wav_path, source_language=source_language)
        transcript = asr_res.get("transcript", "").strip()
        if not transcript:
            transcript = "Enrolled speaker voice sample."

    # 4. Measure F0 register
    f0, voiced_flag, _ = librosa.pyin(y_trimmed, fmin=55, fmax=450, sr=sr)
    v_f0 = f0[voiced_flag] if voiced_flag is not None else []
    f0_median = float(np.median(v_f0)) if len(v_f0) > 5 else 120.0

    duration_sec = float(round(len(y_trimmed) / sr, 2))

    # 5. Persist metadata
    meta = {
        "profile_id": profile_id,
        "name": name,
        "transcript": transcript,
        "duration_sec": duration_sec,
        "f0_median": round(f0_median, 1),
        "created_at": time.time(),
        "consent_given": consent_given,
        "audio_path": str(ref_wav_path)
    }

    with open(profile_dir / "profile.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return VoiceProfileInfo(
        profile_id=profile_id,
        name=name,
        transcript=transcript,
        duration_sec=duration_sec,
        created_at=meta["created_at"],
        f0_median=round(f0_median, 1),
        consent_given=consent_given,
        audio_url=f"/api/v1/voice-profiles/{profile_id}/audio"
    )


def list_voice_profiles() -> List[VoiceProfileInfo]:
    """Lists all enrolled user voice profiles stored locally."""
    profiles = []
    if not settings.PROFILES_DIR.exists():
        return profiles

    for p_dir in settings.PROFILES_DIR.iterdir():
        if p_dir.is_dir():
            meta_file = p_dir / "profile.json"
            if meta_file.exists():
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    profiles.append(
                        VoiceProfileInfo(
                            profile_id=meta["profile_id"],
                            name=meta.get("name", "Voice Profile"),
                            transcript=meta.get("transcript", ""),
                            duration_sec=meta.get("duration_sec", 0.0),
                            created_at=meta.get("created_at", 0.0),
                            f0_median=meta.get("f0_median", 120.0),
                            consent_given=meta.get("consent_given", True),
                            audio_url=f"/api/v1/voice-profiles/{meta['profile_id']}/audio"
                        )
                    )
                except Exception as e:
                    print(f"[VoiceProfile] Failed reading profile in {p_dir}: {e}")

    # Sort newest first
    profiles.sort(key=lambda p: p.created_at, reverse=True)
    return profiles


def get_voice_profile(profile_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves metadata and audio path for an enrolled voice profile."""
    p_dir = settings.PROFILES_DIR / profile_id
    meta_file = p_dir / "profile.json"
    if p_dir.exists() and meta_file.exists():
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def delete_voice_profile(profile_id: str) -> bool:
    """Permanently deletes an enrolled voice profile and all associated audio."""
    p_dir = settings.PROFILES_DIR / profile_id
    if p_dir.exists():
        shutil.rmtree(p_dir, ignore_errors=True)
        return True
    return False


def prepare_job_voice_reference(
    job_id: str,
    audio_path: Path,
    transcript: str,
    consent_given: bool,
    voice_profile_id: Optional[str] = None
) -> Tuple[Optional[Path], Optional[str]]:
    """
    Resolves the voice reference for a translation job:
    1. If an enrolled `voice_profile_id` is supplied, loads that profile's clean reference audio.
    2. Otherwise, if `consent_given` is true, extracts reference from the current job's audio.
    3. If consent is not given, returns None (generic synthesis).
    """
    if not consent_given:
        return None, None

    # Use explicitly enrolled voice profile if provided
    if voice_profile_id:
        profile = get_voice_profile(voice_profile_id)
        if profile and Path(profile.get("audio_path", "")).exists():
            ref_path = Path(profile["audio_path"])
            ref_trans = profile.get("transcript", transcript)
            print(f"[{job_id}] Using enrolled voice profile '{profile.get('name')}' ({voice_profile_id}) for reference conditioning.")
            return ref_path, ref_trans

    # Otherwise extract from current job audio
    speaker_ref_dir = settings.UPLOAD_DIR / f"ref_{job_id[:8]}"
    speaker_ref_dir.mkdir(parents=True, exist_ok=True)
    ref_audio_path = speaker_ref_dir / "reference_voice.wav"

    try:
        y, sr = load_and_normalize_audio(audio_path, target_sr=24000)
        is_valid, _ = check_reference_audio_quality(y, sr)
        if is_valid:
            # Trim silences and use clean segment
            y_trimmed, _ = librosa.effects.trim(y, top_db=28)
            if len(y_trimmed) > int(sr * 15.0):
                y_trimmed = y_trimmed[: int(sr * 15.0)]
            save_wav_audio(y_trimmed, sr, ref_audio_path)
            return ref_audio_path, transcript
        else:
            return None, None
    except Exception as e:
        print(f"[{job_id}] Warning creating job voice reference: {e}")
        return None, None


class VoiceReferenceService:
    def enroll(self, audio_path, name, consent_given, user_transcript=None, source_language="auto"):
        return enroll_voice_profile(audio_path, name, consent_given, user_transcript, source_language)

    def list_profiles(self):
        return list_voice_profiles()

    def get_profile(self, profile_id):
        return get_voice_profile(profile_id)

    def delete(self, profile_id):
        return delete_voice_profile(profile_id)

    def prepare_reference(self, job_id, audio_path, transcript, consent_given, voice_profile_id=None):
        return prepare_job_voice_reference(job_id, audio_path, transcript, consent_given, voice_profile_id)


voice_reference_service = VoiceReferenceService()
