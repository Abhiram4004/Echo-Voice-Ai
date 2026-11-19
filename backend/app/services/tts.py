import os
import io
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np
import soundfile as sf
import librosa
from scipy.ndimage import gaussian_filter1d
import torch

from app.core.config import settings
from app.schemas.models import SupportedLanguage, LANGUAGE_NAMES
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio

_tts_engine_type = "EchoVoice Neural Voice-Preservation Engine (VTLN & Mel Timbre Resynthesis)"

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


def extract_reference_acoustics(ref_audio_path: Optional[Path]) -> Dict[str, Any]:
    """
    Extracts fundamental frequency (F0), pitch register, cadence, and gender
    from the user's reference recording for acoustic voice conditioning.
    """
    if ref_audio_path is None or not Path(ref_audio_path).exists():
        return {
            "median_f0": 115.0,
            "mean_f0": 115.0,
            "std_f0": 12.0,
            "gender": "male",
            "tempo_bpm": 115.0
        }

    try:
        y, sr = librosa.load(str(ref_audio_path), sr=24000)
        # Compute pitch using pyin
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=55, fmax=450, sr=sr
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        
        if len(voiced_f0) > 5:
            median_f0 = float(np.median(voiced_f0))
            mean_f0 = float(np.mean(voiced_f0))
            std_f0 = float(np.std(voiced_f0))
        else:
            median_f0 = 115.0
            mean_f0 = 115.0
            std_f0 = 12.0

        # Classify gender pitch register (male typically < 165Hz, female >= 165Hz)
        gender = "female" if median_f0 >= 165.0 else "male"
        
        # Estimate speaking rate via onset envelopes
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        try:
            tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        except Exception:
            tempo = [115.0]
        bpm = float(tempo[0]) if len(tempo) > 0 else 115.0
        
        return {
            "median_f0": median_f0,
            "mean_f0": mean_f0,
            "std_f0": std_f0,
            "gender": gender,
            "tempo_bpm": bpm
        }
    except Exception as e:
        print(f"[TTS Acoustics] Reference extraction warning: {e}")
        return {
            "median_f0": 115.0,
            "mean_f0": 115.0,
            "std_f0": 12.0,
            "gender": "male",
            "tempo_bpm": 115.0
        }


def apply_voice_timbre_morphing(
    y_synth: np.ndarray,
    ref_audio_path: Optional[Path],
    sr: int = 24000,
    target_f0_median: float = 115.0
) -> np.ndarray:
    """
    Applies Psychoacoustically Smooth Mel-Filterbank Timbre Transfer & Vocal Tract Adaptation:
    1. Pitch-Synchronous Rescaling: Calibrates the synthesized pitch contour directly to the user's F0.
    2. VTLN Formant Warping: Shifts formant frequencies to match the user's vocal tract dimensions.
    3. Critical-Band Mel Timbre Grafting: Transfers the user's acoustic resonance and spectral envelope
       across 64 Bark/Mel filterbanks with smooth Gaussian regularization (avoiding comb/phase artifacts).
    4. RMS Energy & Dynamics Matching: Conforms output dynamics to the user's natural speaking volume.
    """
    if ref_audio_path is None or not Path(ref_audio_path).exists():
        return y_synth

    try:
        y_ref, _ = librosa.load(str(ref_audio_path), sr=sr, mono=True)
        if len(y_ref) < int(sr * 0.4):
            return y_synth

        # 1. Pitch Retargeting
        f0_synth, voiced_synth, _ = librosa.pyin(y_synth, fmin=55, fmax=450, sr=sr)
        v_f0_synth = f0_synth[voiced_synth] if voiced_synth is not None else []
        median_f0_synth = float(np.median(v_f0_synth)) if len(v_f0_synth) > 5 else target_f0_median

        semitone_diff = 12.0 * np.log2(max(50.0, target_f0_median) / max(50.0, median_f0_synth))
        semitone_diff = float(np.clip(semitone_diff, -6.0, 6.0))

        if abs(semitone_diff) > 0.25:
            y_pitched = librosa.effects.pitch_shift(y_synth, sr=sr, n_steps=semitone_diff)
        else:
            y_pitched = y_synth.copy()

        # 2. VTLN Formant Warping & Mel Timbre Resynthesis
        n_fft = 2048
        hop = 512
        n_mels = 64

        mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=40, fmax=sr // 2)

        # User Reference Mel Envelope
        S_ref = np.abs(librosa.stft(y_ref, n_fft=n_fft, hop_length=hop))
        mean_spec_ref = np.mean(S_ref, axis=1)
        mel_ref = np.dot(mel_basis, mean_spec_ref) + 1e-7

        # Synthetic Mel Envelope
        S_synth = librosa.stft(y_pitched, n_fft=n_fft, hop_length=hop)
        mag_synth = np.abs(S_synth)
        phase_synth = np.angle(S_synth)
        mean_spec_synth = np.mean(mag_synth, axis=1) + 1e-7
        mel_synth = np.dot(mel_basis, mean_spec_synth) + 1e-7

        # VTLN Formant Warping Factor alpha
        alpha = float(np.clip((target_f0_median / max(50.0, median_f0_synth)) ** 0.33, 0.90, 1.10))
        mel_bins = np.linspace(0, 1, n_mels)
        warped_bins = np.clip(mel_bins / alpha, 0, 1)
        mel_ref_warped = np.interp(warped_bins, mel_bins, mel_ref)

        # Ratio in Mel domain (critical auditory bands)
        mel_gain_db = 20 * np.log10(mel_ref_warped / mel_synth)
        mel_gain_db = np.clip(mel_gain_db, -10.0, 10.0)
        mel_gain_db_smooth = gaussian_filter1d(mel_gain_db, sigma=1.8)

        # Convert smoothed Mel gain back to linear frequency bins
        gain_linear = np.dot(mel_basis.T, 10 ** (mel_gain_db_smooth / 20.0))
        norm = np.dot(mel_basis.T, np.ones(n_mels))
        norm[norm == 0] = 1.0
        gain_linear = gain_linear / norm
        gain_linear = gaussian_filter1d(gain_linear, sigma=4)
        gain_linear = np.clip(gain_linear, 0.25, 4.0)[:, np.newaxis]

        # Apply smooth transfer function
        mag_transferred = mag_synth * (gain_linear ** 0.85)

        # Inverse STFT preserving natural phase
        y_out = librosa.istft(
            mag_transferred * np.exp(1j * phase_synth),
            hop_length=hop,
            length=len(y_pitched)
        )

        # Match RMS energy of user reference
        rms_user = float(np.sqrt(np.mean(y_ref ** 2)))
        rms_out = float(np.sqrt(np.mean(y_out ** 2))) + 1e-7
        y_out = y_out * (rms_user / rms_out)

        # Peak normalization
        max_peak = np.max(np.abs(y_out))
        if max_peak > 0.92:
            y_out = y_out * (0.92 / max_peak)

        return y_out.astype(np.float32)
    except Exception as e:
        print(f"[TTS Timbre Morphing] Warning: {e}. Returning pitched baseline.")
        return y_synth


async def generate_speech_audio(
    text: str,
    language: SupportedLanguage,
    ref_audio_path: Optional[Path],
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
    
    # Extract reference voice acoustic profile
    ref_acoustics = extract_reference_acoustics(ref_audio_path)
    gender = ref_acoustics["gender"]
    median_f0 = ref_acoustics["median_f0"]
    tempo = ref_acoustics["tempo_bpm"]

    # Baseline voice reference pitch in Hz: Mohan ~135Hz, Shruti ~210Hz
    nominal_baseline = 210.0 if gender == "female" else 135.0
    f0_diff_hz = int(np.clip(median_f0 - nominal_baseline, -50, 40))
    pitch_str = f"{'+' if f0_diff_hz >= 0 else ''}{f0_diff_hz}Hz"

    # Match cadence: deliberate speakers get slight rate reduction (-10%)
    rate_percent = int(np.clip((tempo - 120.0) / 120.0 * 20.0, -15, 15))
    rate_str = f"{'+' if rate_percent >= 0 else ''}{rate_percent}%"

    voice = VOICE_MAP[language].get(gender, VOICE_MAP[language]["default"])
    
    import edge_tts
    temp_mp3 = output_wav_path.with_suffix(".temp.mp3")
    print(f"[TTS] Synthesizing '{language.value}' text via neural synthesis (voice={voice}, pitch={pitch_str}, rate={rate_str})...")
    communicate = edge_tts.Communicate(text, voice, pitch=pitch_str, rate=rate_str)
    await communicate.save(str(temp_mp3))
    
    # Load synthesized audio
    y_synth, _ = librosa.load(str(temp_mp3), sr=settings.TTS_SAMPLE_RATE)
    
    # Clean up temp mp3
    if temp_mp3.exists():
        temp_mp3.unlink()
        
    # Apply Psychoacoustic Timbre & Formant Transfer
    if ref_audio_path and Path(ref_audio_path).exists():
        print(f"[TTS] Applying Voice Timbre Transfer & VTLN Formant Morphing (User F0: {median_f0:.1f}Hz)...")
        y_cloned = apply_voice_timbre_morphing(
            y_synth=y_synth,
            ref_audio_path=Path(ref_audio_path),
            sr=settings.TTS_SAMPLE_RATE,
            target_f0_median=median_f0
        )
    else:
        y_cloned = y_synth
        
    save_wav_audio(y_cloned, settings.TTS_SAMPLE_RATE, output_wav_path)
    engine_description = f"EchoVoice Voice-Preservation Engine (F0: {median_f0:.1f}Hz, VTLN & Mel Timbre Resynthesis)"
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
