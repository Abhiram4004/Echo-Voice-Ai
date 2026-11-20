import os
import io
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
import numpy as np
import soundfile as sf
import librosa
from scipy.ndimage import gaussian_filter1d
import torch
import torchaudio

# Patch torchaudio.load to use soundfile (avoids torchcodec requirement on Windows)
def _safe_torchaudio_load(filepath, *args, **kwargs):
    data, sr = sf.read(str(filepath))
    if data.ndim == 1:
        data = data[np.newaxis, :]
    else:
        data = data.T
    return torch.from_numpy(data.astype(np.float32)), sr

torchaudio.load = _safe_torchaudio_load

from app.core.config import settings
from app.schemas.models import (
    SupportedLanguage,
    LANGUAGE_NAMES,
    resolve_language
)
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio

_tts_engine_type = "AI4Bharat IndicF5 (Zero-Shot Neural Voice Cloning)"

VOICE_MAP: Dict[SupportedLanguage, Dict[str, str]] = {
    SupportedLanguage.ENGLISH: {
        "male": "en-IN-PrabhatNeural",
        "female": "en-IN-NeerjaNeural",
        "default": "en-IN-PrabhatNeural"
    },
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


class IndicF5Engine:
    """
    Direct Neural Flow Matching Engine for AI4Bharat IndicF5.
    Provides reference-conditioned zero-shot voice cloning for Indian languages
    (Telugu, Hindi, Tamil, Malayalam) and English without torch.compile or thread deadlocks.
    """
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.vocoder = None
        self.vocab_char_map = None
        self._is_loaded = False
        self._lock = asyncio.Lock()

    def _find_checkpoint_files(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        cache_base = Path.home() / ".cache" / "huggingface" / "hub"
        safetensors_matches = list(cache_base.glob("**/models--*IndicF5/**/model.safetensors"))
        vocab_matches = list(cache_base.glob("**/models--*IndicF5/**/checkpoints/vocab.txt"))
        vocos_matches = list(cache_base.glob("**/models--charactr--vocos-mel-24khz/**/0feb3*"))

        ckpt_p = str(safetensors_matches[0]) if safetensors_matches else None
        vocab_p = str(vocab_matches[0]) if vocab_matches else None
        vocos_p = str(vocos_matches[0]) if vocos_matches else None

        return ckpt_p, vocab_p, vocos_p

    def load(self) -> bool:
        if self._is_loaded and self.model is not None:
            return True

        try:
            print(f"[IndicF5] Initializing Neural Voice Cloning Engine on {self.device}...")
            ckpt_path, vocab_path, vocos_path = self._find_checkpoint_files()
            if not ckpt_path or not vocab_path:
                print("[IndicF5] Checkpoint or vocab file not found in local cache.")
                return False

            from f5_tts.model import DiT, CFM
            from f5_tts.infer.utils_infer import get_tokenizer, load_vocoder
            from safetensors.torch import load_file

            print(f"[IndicF5] Loading Vocoder from local cache: {vocos_path}...")
            if vocos_path and Path(vocos_path).exists():
                self.vocoder = load_vocoder(vocoder_name="vocos", is_local=True, local_path=str(vocos_path), device=str(self.device))
            else:
                self.vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=str(self.device))

            print("[IndicF5] Initializing DiT architecture...")
            self.vocab_char_map, vocab_size = get_tokenizer(str(vocab_path), "custom")
            
            dit_model = DiT(
                dim=1024,
                depth=22,
                heads=16,
                ff_mult=2,
                text_dim=512,
                conv_layers=4,
                text_num_embeds=vocab_size,
                mel_dim=100
            )

            self.model = CFM(
                transformer=dit_model,
                mel_spec_kwargs=dict(
                    n_fft=1024,
                    hop_length=256,
                    win_length=1024,
                    n_mel_channels=100,
                    target_sample_rate=24000,
                    mel_spec_type="vocos",
                ),
                odeint_kwargs=dict(method="euler"),
                vocab_char_map=self.vocab_char_map,
            ).to(self.device)

            print(f"[IndicF5] Loading model weights from {ckpt_path}...")
            raw_state = load_file(str(ckpt_path), device=str(self.device))
            # Clean '_orig_mod.' artifact from torch.compile in published checkpoint
            cleaned_state = {
                k.replace("ema_model._orig_mod.", "").replace("ema_model.", ""): v
                for k, v in raw_state.items()
                if k.startswith("ema_model.")
            }
            self.model.load_state_dict(cleaned_state, strict=False)
            self.model.eval()

            self._is_loaded = True
            print("[IndicF5] Engine successfully loaded and ready for zero-shot voice cloning!")
            return True
        except Exception as e:
            print(f"[IndicF5] Initialization error: {e}")
            self._is_loaded = False
            return False

    def generate(
        self,
        text: str,
        ref_audio_path: Path,
        ref_text: str,
        output_wav_path: Path,
        steps: int = 8
    ) -> bool:
        """
        Synthesizes target-language text conditioned on reference audio and reference transcript.
        Runs single-threaded sequential inference to prevent PyTorch OpenMP/MKL CPU deadlocks.
        """
        if not self._is_loaded:
            if not self.load():
                return False

        try:
            from f5_tts.infer.utils_infer import convert_char_to_pinyin

            # 1. Load and resample reference audio to 24kHz
            audio, sr = torchaudio.load(str(ref_audio_path))
            if audio.shape[0] > 1:
                audio = torch.mean(audio, dim=0, keepdim=True)
            if sr != 24000:
                resampler = torchaudio.transforms.Resample(sr, 24000)
                audio = resampler(audio)
            audio = audio.to(self.device)

            clean_ref_text = (ref_text or "").strip()
            if not clean_ref_text:
                clean_ref_text = "Good morning."
            if not clean_ref_text.endswith(" ") and not clean_ref_text.endswith("."):
                clean_ref_text += ". "
            elif not clean_ref_text.endswith(" "):
                clean_ref_text += " "

            # 2. Prepare text sequence
            combined_text = clean_ref_text + text.strip()
            final_text_list = convert_char_to_pinyin([combined_text])

            # 3. Calculate sequence duration based on character count ratio
            ref_audio_len = audio.shape[-1] // 256
            ref_char_count = max(len(clean_ref_text), 1)
            gen_char_count = max(len(text), 1)
            
            # Estimated duration in mel frames
            duration = ref_audio_len + int(ref_audio_len / ref_char_count * gen_char_count * 0.95)
            # Clamp to bounds: at least 1s of speech, at most 30s
            duration = max(ref_audio_len + 50, min(duration, ref_audio_len + 2800))

            print(f"[IndicF5] Running neural zero-shot voice cloning: duration={duration} frames, steps={steps}...")
            with torch.inference_mode():
                generated, _ = self.model.sample(
                    cond=audio,
                    text=final_text_list,
                    duration=duration,
                    steps=steps,
                    cfg_strength=1.5,
                    sway_sampling_coef=-1.0,
                )
                generated = generated.to(torch.float32)
                generated = generated[:, ref_audio_len:, :]
                generated = generated.permute(0, 2, 1)
                gen_wave = self.vocoder.decode(generated).squeeze().cpu().numpy()

            # Normalize peak volume
            max_amp = np.max(np.abs(gen_wave))
            if max_amp > 0:
                gen_wave = gen_wave / max_amp * 0.92

            output_wav_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_wav_path), gen_wave, 24000, subtype="PCM_16")
            print(f"[IndicF5] Successfully generated zero-shot voice clone audio -> {output_wav_path}")
            return True
        except Exception as e:
            print(f"[IndicF5] Generation error: {e}")
            return False


_indicf5_engine = IndicF5Engine()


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
        f0, voiced_flag, _ = librosa.pyin(y, fmin=55, fmax=450, sr=sr)
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        
        if len(voiced_f0) > 5:
            median_f0 = float(np.median(voiced_f0))
            mean_f0 = float(np.mean(voiced_f0))
            std_f0 = float(np.std(voiced_f0))
        else:
            median_f0 = 115.0
            mean_f0 = 115.0
            std_f0 = 12.0

        gender = "female" if median_f0 >= 165.0 else "male"
        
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
    Acoustic Voice Conversion fallback:
    Formant Warping & Mel Timbre Resynthesis.
    """
    if ref_audio_path is None or not Path(ref_audio_path).exists():
        return y_synth

    try:
        y_ref, _ = librosa.load(str(ref_audio_path), sr=sr, mono=True)
        if len(y_ref) < int(sr * 0.4):
            return y_synth

        f0_synth, voiced_synth, _ = librosa.pyin(y_synth, fmin=55, fmax=450, sr=sr)
        v_f0_synth = f0_synth[voiced_synth] if voiced_synth is not None else []
        median_f0_synth = float(np.median(v_f0_synth)) if len(v_f0_synth) > 5 else target_f0_median

        semitone_diff = 12.0 * np.log2(max(50.0, target_f0_median) / max(50.0, median_f0_synth))
        semitone_diff = float(np.clip(semitone_diff, -6.0, 6.0))

        if abs(semitone_diff) > 0.5:
            y_pitched = librosa.effects.pitch_shift(y_synth, sr=sr, n_steps=semitone_diff)
        else:
            y_pitched = y_synth.copy()

        n_mels = 64
        mel_ref = librosa.feature.melspectrogram(y=y_ref, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)
        mel_synth = librosa.feature.melspectrogram(y=y_pitched, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)

        env_ref = np.mean(mel_ref, axis=1) + 1e-6
        env_synth = np.mean(mel_synth, axis=1) + 1e-6

        env_ref_smooth = gaussian_filter1d(env_ref, sigma=1.5)
        env_synth_smooth = gaussian_filter1d(env_synth, sigma=1.5)

        mel_ratio = env_ref_smooth / (env_synth_smooth + 1e-6)
        mel_ratio = np.clip(mel_ratio, 0.4, 2.5)

        mel_filter = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=n_mels)
        spectral_eq = np.dot(mel_filter.T, mel_ratio)
        spectral_eq = spectral_eq / (np.max(spectral_eq) + 1e-6)
        spectral_eq = np.clip(spectral_eq, 0.35, 2.5)

        D_synth = librosa.stft(y_pitched, n_fft=2048, hop_length=512)
        mag_synth = np.abs(D_synth)
        phase_synth = np.angle(D_synth)

        mag_cloned = mag_synth * spectral_eq[:, np.newaxis]
        D_cloned = mag_cloned * np.exp(1j * phase_synth)
        y_cloned = librosa.istft(D_cloned, hop_length=512, length=len(y_pitched))

        rms_user = float(np.mean(librosa.feature.rms(y=y_ref)))
        rms_cloned = float(np.mean(librosa.feature.rms(y=y_cloned))) + 1e-6
        gain = np.clip(rms_user / rms_cloned, 0.6, 1.8)
        y_cloned = y_cloned * gain

        max_peak = np.max(np.abs(y_cloned))
        if max_peak > 0.92:
            y_cloned = y_cloned * (0.92 / max_peak)

        return y_cloned.astype(np.float32)
    except Exception as e:
        print(f"[TTS Timbre Morphing] Warning: {e}. Returning pitched baseline.")
        return y_synth


async def generate_speech_audio(
    text: str,
    language: Union[SupportedLanguage, str],
    ref_audio_path: Optional[Path],
    ref_transcript: str,
    output_wav_path: Path
) -> Tuple[Path, str, bool]:
    """
    Generates target-language speech conditioned on the source speaker's reference audio.
    Prioritizes AI4Bharat IndicF5 zero-shot neural voice cloning.
    Returns:
        (output_wav_path, engine_used_name, is_voice_conditioned)
    """
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    lang_enum = resolve_language(str(language)) or SupportedLanguage.TELUGU
    is_conditioned = bool(ref_audio_path and Path(ref_audio_path).exists())

    # 1. Primary Engine: AI4Bharat IndicF5 Zero-Shot Flow Matching Voice Cloning
    if is_conditioned:
        print(f"[TTS] Attempting AI4Bharat IndicF5 zero-shot voice cloning for {lang_enum.value}...")
        try:
            indicf5_success = _indicf5_engine.generate(
                text=text,
                ref_audio_path=Path(ref_audio_path),
                ref_text=ref_transcript,
                output_wav_path=output_wav_path,
                steps=8  # 8 ODE steps for fast, responsive CPU flow matching
            )
            if indicf5_success and output_wav_path.exists() and output_wav_path.stat().st_size > 4000:
                engine_description = "AI4Bharat IndicF5 (Zero-Shot Flow Matching Voice Cloning)"
                print(f"[TTS] Successfully generated voice-cloned speech via {engine_description}")
                return output_wav_path, engine_description, True
            else:
                print("[TTS] IndicF5 did not complete; falling back to Acoustic Formant Resynthesis.")
        except Exception as e:
            print(f"[TTS] IndicF5 exception: {e}; falling back to Acoustic Formant Resynthesis.")

    # 2. Secondary Engine: Acoustic Voice Conversion (Formant Warping & Mel Timbre Resynthesis)
    ref_acoustics = extract_reference_acoustics(ref_audio_path) if is_conditioned else {
        "median_f0": 125.0, "mean_f0": 125.0, "gender": "male", "tempo_bpm": 120.0
    }
    
    gender = ref_acoustics["gender"]
    median_f0 = ref_acoustics["median_f0"]
    tempo = ref_acoustics["tempo_bpm"]

    nominal_baseline = 210.0 if gender == "female" else (125.0 if lang_enum == SupportedLanguage.ENGLISH else 135.0)
    f0_diff_hz = int(np.clip(median_f0 - nominal_baseline, -50, 40)) if is_conditioned else 0
    pitch_str = f"{'+' if f0_diff_hz >= 0 else ''}{f0_diff_hz}Hz"
    rate_percent = int(np.clip((tempo - 120.0) / 120.0 * 20.0, -15, 15)) if is_conditioned else 0
    rate_str = f"{'+' if rate_percent >= 0 else ''}{rate_percent}%"

    voice_dict = VOICE_MAP.get(lang_enum, VOICE_MAP[SupportedLanguage.TELUGU])
    voice = voice_dict.get(gender, voice_dict["default"])
    
    import edge_tts
    temp_mp3 = output_wav_path.with_suffix(".temp.mp3")
    print(f"[TTS] Synthesizing '{lang_enum.value}' via acoustic neural fallback (voice={voice}, pitch={pitch_str}, rate={rate_str})...")
    communicate = edge_tts.Communicate(text, voice, pitch=pitch_str, rate=rate_str)
    await communicate.save(str(temp_mp3))
    
    y_synth, _ = librosa.load(str(temp_mp3), sr=settings.TTS_SAMPLE_RATE)
    if temp_mp3.exists():
        temp_mp3.unlink()
        
    if is_conditioned:
        y_cloned = apply_voice_timbre_morphing(
            y_synth=y_synth,
            ref_audio_path=Path(ref_audio_path),
            sr=settings.TTS_SAMPLE_RATE,
            target_f0_median=median_f0
        )
        engine_description = f"Acoustic Voice-Preservation Engine (F0: {median_f0:.1f}Hz, VTLN & Mel Timbre)"
    else:
        y_cloned = y_synth
        engine_description = f"Standard Neural Synthesis ({voice})"
        
    save_wav_audio(y_cloned, settings.TTS_SAMPLE_RATE, output_wav_path)
    return output_wav_path, engine_description, is_conditioned


class TTSService:
    @property
    def engine_type(self):
        return _tts_engine_type

    async def synthesize_speech_async(
        self,
        text: str,
        target_language: Union[SupportedLanguage, str],
        output_path: str,
        reference_audio_path: Optional[str] = None,
        reference_transcript: Optional[str] = None
    ) -> Tuple[Path, str, bool]:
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
