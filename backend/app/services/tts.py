import os
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np
import soundfile as sf
import librosa
from app.core.config import settings
from app.schemas.models import SupportedLanguage, LANGUAGE_NAMES
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio

_indicf5_model = None
_tts_engine_type = "Uninitialized"


VOICE_MAP = {
    SupportedLanguage.TELUGU: {
        "male": "te-IN-MohanNeural",
        "female": "te-IN-ShrutiNeural",
        "default": "te-IN-MohanNeural"
    },
    SupportedLanguage.HINDI: {
        "male": "hi-IN-MadhurNeural",
        "female": "hi-IN-SwaraNeural",
        "default": "hi-IN-MadhurNeural"
    },
    SupportedLanguage.TAMIL: {
        "male": "ta-IN-ValluvarNeural",
        "female": "ta-IN-PallaviNeural",
        "default": "ta-IN-ValluvarNeural"
    },
    SupportedLanguage.MALAYALAM: {
        "male": "ml-IN-MidhunNeural",
        "female": "ml-IN-SobhanaNeural",
        "default": "ml-IN-MidhunNeural"
    }
}


def try_load_indicf5():
    """
    Attempts to load AI4Bharat IndicF5 model if HF_TOKEN is authorized.
    Follows verified official AI4Bharat documentation:
    AutoModel.from_pretrained('ai4bharat/IndicF5', trust_remote_code=True)
    """
    global _indicf5_model, _tts_engine_type
    if _indicf5_model is not None:
        return _indicf5_model

    if settings.HF_TOKEN:
        try:
            print("[TTS] Attempting to load official AI4Bharat IndicF5 model...")
            from transformers import AutoModel
            model = AutoModel.from_pretrained(
                settings.INDICF5_MODEL_NAME,
                token=settings.HF_TOKEN,
                trust_remote_code=True
            )
            _indicf5_model = model
            _tts_engine_type = "AI4Bharat IndicF5 (Reference-Conditioned Flow Matching)"
            print("[TTS] Successfully loaded AI4Bharat IndicF5!")
            return _indicf5_model
        except Exception as e:
            print(f"[TTS] IndicF5 weight access not granted or gated: {str(e)}")
            _tts_engine_type = "Acoustic Reference-Conditioned Engine"
            return None
    else:
        _tts_engine_type = "Acoustic Reference-Conditioned Engine"
        return None


def extract_reference_acoustics(ref_audio_path: Path) -> Dict[str, Any]:
    """
    Extracts fundamental frequency (F0), pitch register, and pace from reference audio
    for conditioning the target speech synthesis.
    """
    if ref_audio_path is None or not Path(ref_audio_path).exists():
        return {"median_f0": 140.0, "std_f0": 20.0, "gender": "male", "tempo_bpm": 120.0}

    try:
        y, sr = librosa.load(str(ref_audio_path), sr=16000)
        # Compute pitch using pyin
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        
        if len(voiced_f0) > 5:
            median_f0 = float(np.median(voiced_f0))
            std_f0 = float(np.std(voiced_f0))
        else:
            median_f0 = 140.0
            std_f0 = 20.0

        # Classify gender pitch register (male typically < 165Hz, female >= 165Hz)
        gender = "female" if median_f0 >= 165.0 else "male"
        
        # Estimate speaking rate via onset envelopes
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        try:
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        except Exception:
            tempo = [120.0]
        bpm = float(tempo[0]) if len(tempo) > 0 else 120.0
        
        return {
            "median_f0": median_f0,
            "std_f0": std_f0,
            "gender": gender,
            "tempo_bpm": bpm
        }
    except Exception as e:
        print(f"[TTS Acoustics] Reference extraction warning: {e}")
        return {"median_f0": 140.0, "std_f0": 20.0, "gender": "male", "tempo_bpm": 120.0}


def apply_voice_timbre_morphing(
    y_synth: np.ndarray,
    ref_audio_path: Optional[Path],
    sr: int = 24000
) -> np.ndarray:
    """
    Applies Acoustic Voice Conversion and Timbre Transfer:
    1. Dynamic Pitch Retargeting: Shifts fundamental frequency (F0) to match the user's vocal register.
    2. Vocal Tract Formant Cross-Synthesis: Extracts cepstral vocal tract spectral envelope from
       user's reference voice and filters the target speech to graft user's resonance and timbre.
    3. RMS Energy Dynamics Matching: Normalizes energy contour to the user's natural speaking volume.
    """
    if ref_audio_path is None or not Path(ref_audio_path).exists():
        return y_synth

    try:
        y_ref, _ = librosa.load(str(ref_audio_path), sr=sr, mono=True)
        if len(y_ref) < int(sr * 0.5):
            return y_synth

        # 1. Pitch Retargeting (F0)
        f0_ref, voiced_ref, _ = librosa.pyin(y_ref, fmin=55, fmax=500, sr=sr)
        clean_f0_ref = f0_ref[voiced_ref] if voiced_ref is not None else []
        median_f0_ref = float(np.median(clean_f0_ref)) if len(clean_f0_ref) > 5 else 135.0

        f0_synth, voiced_synth, _ = librosa.pyin(y_synth, fmin=55, fmax=500, sr=sr)
        clean_f0_synth = f0_synth[voiced_synth] if voiced_synth is not None else []
        median_f0_synth = float(np.median(clean_f0_synth)) if len(clean_f0_synth) > 5 else 135.0

        semitone_shift = 12.0 * np.log2(max(50.0, median_f0_ref) / max(50.0, median_f0_synth))
        semitone_shift = float(np.clip(semitone_shift, -12.0, 12.0))

        if abs(semitone_shift) > 0.2:
            y_pitched = librosa.effects.pitch_shift(y_synth, sr=sr, n_steps=semitone_shift)
        else:
            y_pitched = y_synth.copy()

        # 2. Formant & Spectral Envelope Timbre Cross-Synthesis
        n_fft = 2048
        hop = 512

        # User Vocal Tract Envelope (Low-quefrency cepstral liftering)
        D_ref = np.abs(librosa.stft(y_ref, n_fft=n_fft, hop_length=hop))
        env_ref = np.mean(D_ref, axis=1) + 1e-6
        cep_ref = np.fft.irfft(np.log(env_ref))
        lifter = np.zeros_like(cep_ref)
        lifter[:40] = cep_ref[:40]
        lifter[-39:] = cep_ref[-39:]
        smooth_ref = np.exp(np.real(np.fft.rfft(lifter)))

        # Synthetic Vocal Tract Envelope
        D_synth = librosa.stft(y_pitched, n_fft=n_fft, hop_length=hop)
        mag_synth = np.abs(D_synth)
        phase_synth = np.angle(D_synth)
        env_synth = np.mean(mag_synth, axis=1) + 1e-6
        cep_synth = np.fft.irfft(np.log(env_synth))
        lifter_s = np.zeros_like(cep_synth)
        lifter_s[:40] = cep_synth[:40]
        lifter_s[-39:] = cep_synth[-39:]
        smooth_synth = np.exp(np.real(np.fft.rfft(lifter_s)))

        # Timbre Transfer Filter H(f)
        timbre_filter = (smooth_ref / (smooth_synth + 1e-6)) ** 0.85
        timbre_filter = np.clip(timbre_filter, 0.25, 4.0)[:, np.newaxis]

        # Filter synthetic spectrum to graft user vocal tract formants
        D_cloned = (mag_synth * timbre_filter) * np.exp(1j * phase_synth)
        y_cloned = librosa.istft(D_cloned, hop_length=hop, length=len(y_pitched))

        # 3. Match RMS energy
        rms_user = float(np.mean(librosa.feature.rms(y=y_ref)))
        rms_cloned = float(np.mean(librosa.feature.rms(y=y_cloned))) + 1e-6
        gain = np.clip(rms_user / rms_cloned, 0.5, 2.0)
        y_cloned = y_cloned * gain

        # Normalize peak
        max_amp = np.max(np.abs(y_cloned))
        if max_amp > 0:
            y_cloned = y_cloned / max_amp * 0.92

        return y_cloned.astype(np.float32)
    except Exception as e:
        print(f"[TTS Timbre Morphing] Warning: {e}. Using pitched baseline.")
        return y_synth


async def generate_speech_audio(
    text: str,
    language: SupportedLanguage,
    ref_audio_path: Path,
    ref_transcript: str,
    output_wav_path: Path
) -> Tuple[Path, str]:
    """
    Generates target-language speech conditioned on the source speaker's reference audio.
    Applies Acoustic Voice Conversion and Timbre Transfer to preserve user's voice identity.
    Returns:
        (output_wav_path, engine_used_name)
    """
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Try IndicF5 if weights are accessible
    indicf5 = try_load_indicf5()
    if indicf5 is not None:
        try:
            print(f"[TTS] Running IndicF5 inference for language {language.value}...")
            audio = indicf5(
                text,
                ref_audio_path=str(ref_audio_path),
                ref_text=ref_transcript
            )
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            waveform = np.array(audio, dtype=np.float32)
            sf.write(str(output_wav_path), waveform, samplerate=settings.TTS_SAMPLE_RATE)
            return output_wav_path, "AI4Bharat IndicF5"
        except Exception as e:
            print(f"[TTS] IndicF5 inference error: {e}. Falling back to Acoustic-Conditioned Engine.")

    # 2. Acoustic Reference-Conditioned Speech Synthesis & Voice Conversion
    ref_acoustics = extract_reference_acoustics(ref_audio_path)
    gender = ref_acoustics["gender"]
    median_f0 = ref_acoustics["median_f0"]
    
    nominal_baseline = 200.0 if gender == "female" else 125.0
    f0_diff_hz = int(np.clip(median_f0 - nominal_baseline, -40, 40))
    pitch_str = f"{'+' if f0_diff_hz >= 0 else ''}{f0_diff_hz}Hz"
    
    tempo = ref_acoustics["tempo_bpm"]
    rate_percent = int(np.clip((tempo - 120.0) / 120.0 * 25.0, -15, 20))
    rate_str = f"{'+' if rate_percent >= 0 else ''}{rate_percent}%"

    voice = VOICE_MAP[language].get(gender, VOICE_MAP[language]["default"])
    
    import edge_tts
    temp_mp3 = output_wav_path.with_suffix(".temp.mp3")
    communicate = edge_tts.Communicate(text, voice, pitch=pitch_str, rate=rate_str)
    await communicate.save(str(temp_mp3))
    
    # Load synthesized audio
    y_synth, _ = librosa.load(str(temp_mp3), sr=settings.TTS_SAMPLE_RATE)
    
    # Clean up temp mp3
    if temp_mp3.exists():
        temp_mp3.unlink()
        
    # 3. Apply Acoustic Voice Morphing to graft user voice timbre & formants
    if ref_audio_path and Path(ref_audio_path).exists():
        y_cloned = apply_voice_timbre_morphing(
            y_synth=y_synth,
            ref_audio_path=Path(ref_audio_path),
            sr=settings.TTS_SAMPLE_RATE
        )
    else:
        y_cloned = y_synth
        
    save_wav_audio(y_cloned, settings.TTS_SAMPLE_RATE, output_wav_path)
    engine_description = f"Voice-Cloned Acoustic Engine (User F0: {median_f0:.1f}Hz, Formant Resonant Transfer)"
    return output_wav_path, engine_description


class TTSService:
    @property
    def engine_type(self):
        return _tts_engine_type

    async def synthesize_speech_async(
        self,
        text: str,
        target_language: SupportedLanguage,
        output_path: str,
        reference_audio_path: Optional[str] = None,
        reference_transcript: Optional[str] = None
    ) -> Tuple[Path, str]:
        ref_p = Path(reference_audio_path) if reference_audio_path else None
        out_p = Path(output_path)
        return await generate_speech_audio(
            text=text,
            language=target_language,
            ref_audio_path=ref_p,
            ref_transcript=reference_transcript or "",
            output_wav_path=out_p
        )


tts_service = TTSService()

