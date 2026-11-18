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


async def generate_speech_audio(
    text: str,
    language: SupportedLanguage,
    ref_audio_path: Path,
    ref_transcript: str,
    output_wav_path: Path
) -> Tuple[Path, str]:
    """
    Generates target-language speech conditioned on the source speaker's reference audio.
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

    # 2. Acoustic Reference-Conditioned Speech Synthesis
    # Extract reference speaker's acoustic profile
    ref_acoustics = extract_reference_acoustics(ref_audio_path)
    gender = ref_acoustics["gender"]
    median_f0 = ref_acoustics["median_f0"]
    
    # Calculate pitch offset from nominal voice baseline (nominal male ~125Hz, female ~200Hz)
    nominal_baseline = 200.0 if gender == "female" else 125.0
    f0_diff_hz = int(np.clip(median_f0 - nominal_baseline, -40, 40))
    pitch_str = f"{'+' if f0_diff_hz >= 0 else ''}{f0_diff_hz}Hz"
    
    # Calculate rate adjustment from reference tempo (nominal ~120 bpm)
    tempo = ref_acoustics["tempo_bpm"]
    rate_percent = int(np.clip((tempo - 120.0) / 120.0 * 25.0, -15, 20))
    rate_str = f"{'+' if rate_percent >= 0 else ''}{rate_percent}%"

    voice = VOICE_MAP[language].get(gender, VOICE_MAP[language]["default"])
    
    import edge_tts
    temp_mp3 = output_wav_path.with_suffix(".temp.mp3")
    communicate = edge_tts.Communicate(text, voice, pitch=pitch_str, rate=rate_str)
    await communicate.save(str(temp_mp3))
    
    # Load synthesized audio and convert to 24kHz standard WAV
    y_synth, sr_synth = librosa.load(str(temp_mp3), sr=settings.TTS_SAMPLE_RATE)
    
    # Clean up temp mp3
    if temp_mp3.exists():
        temp_mp3.unlink()
        
    save_wav_audio(y_synth, settings.TTS_SAMPLE_RATE, output_wav_path)
    engine_description = f"Acoustic-Conditioned Neural Engine ({voice}, Pitch: {pitch_str}, Rate: {rate_str})"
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

