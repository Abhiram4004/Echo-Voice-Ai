import os
import io
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np
import soundfile as sf
import librosa
import torch
import torchaudio

# Patch torchaudio.load to use soundfile backend (avoids torchcodec requirement on Windows)
def _safe_torchaudio_load(filepath, *args, **kwargs):
    data, sr = sf.read(str(filepath))
    if data.ndim == 1:
        data = data[np.newaxis, :]
    else:
        data = data.T
    return torch.from_numpy(data.astype(np.float32)), sr

torchaudio.load = _safe_torchaudio_load

from app.core.config import settings
from app.schemas.models import SupportedLanguage, LANGUAGE_NAMES
from app.services.audio_processing import load_and_normalize_audio, save_wav_audio

_tts_engine_type = "AI4Bharat IndicF5 (Zero-Shot Flow Matching)"


class IndicF5Engine:
    """
    Direct Neural Flow Matching Engine for AI4Bharat IndicF5.
    Provides reference-conditioned zero-shot voice cloning for Indian languages
    (Telugu, Hindi, Tamil, Malayalam) without requiring torch.compile.
    """
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cfm_model = None
        self.vocoder = None
        self.vocab_char_map = None
        self._is_loaded = False
        self._lock = asyncio.Lock()

    def _find_checkpoint_files(self) -> Tuple[Optional[str], Optional[str]]:
        cache_base = Path.home() / ".cache" / "huggingface" / "hub"
        safetensors_matches = list(cache_base.glob("**/models--*IndicF5/**/model.safetensors"))
        vocab_matches = list(cache_base.glob("**/models--*IndicF5/**/checkpoints/vocab.txt"))
        
        ckpt_p = str(safetensors_matches[0]) if safetensors_matches else None
        vocab_p = str(vocab_matches[0]) if vocab_matches else None
        
        if not ckpt_p or not vocab_p:
            try:
                from huggingface_hub import hf_hub_download
                repo_id = "6Morpheus6/IndicF5"
                ckpt_p = hf_hub_download(repo_id, filename="model.safetensors")
                vocab_p = hf_hub_download(repo_id, filename="checkpoints/vocab.txt")
            except Exception as e:
                print(f"[IndicF5] Hub download failed: {e}")
                return None, None
                
        return ckpt_p, vocab_p

    def load(self) -> bool:
        if self._is_loaded and self.cfm_model is not None:
            return True

        try:
            print(f"[IndicF5] Initializing Neural Voice Cloning Engine on {self.device}...")
            from f5_tts.infer.utils_infer import load_vocoder, get_tokenizer
            from f5_tts.model import DiT
            from f5_tts.model.cfm import CFM
            from safetensors.torch import load_file

            ckpt_path, vocab_path = self._find_checkpoint_files()
            if not ckpt_path or not vocab_path:
                print("[IndicF5] Checkpoint or vocab file not found.")
                return False

            print("[IndicF5] Loading Vocoder (vocos)...")
            self.vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=self.device)

            print("[IndicF5] Initializing DiT architecture...")
            self.vocab_char_map, vocab_size = get_tokenizer(vocab_path, "custom")
            model_cfg = dict(
                dim=1024,
                depth=22,
                heads=16,
                ff_mult=2,
                text_dim=512,
                conv_layers=4,
                text_num_embeds=vocab_size
            )
            dit_model = DiT(**model_cfg)

            self.cfm_model = CFM(
                transformer=dit_model,
                mel_spec_kwargs=dict(
                    n_fft=1024,
                    hop_length=256,
                    win_length=1024,
                    n_mel_channels=100,
                    target_sample_rate=24000,
                    mel_spec_type="vocos",
                ),
                vocab_char_map=self.vocab_char_map,
            )

            print(f"[IndicF5] Loading model weights from {ckpt_path}...")
            raw_state = load_file(ckpt_path, device=str(self.device))
            cleaned_state = {
                k.replace("_orig_mod.", "").replace("ema_model.", ""): v
                for k, v in raw_state.items()
                if not k.startswith("vocoder")
            }
            self.cfm_model.load_state_dict(cleaned_state, strict=False)
            self.cfm_model.eval()
            self._is_loaded = True
            print("[IndicF5] AI4Bharat IndicF5 loaded and ready for zero-shot voice cloning!")
            return True
        except Exception as e:
            print(f"[IndicF5] Model load error: {e}")
            import traceback
            traceback.print_exc()
            return False

    def synthesize(
        self,
        text: str,
        ref_audio_path: Path,
        ref_transcript: str,
        output_wav_path: Path,
        nfe_step: int = 16,
        speed: float = 1.0
    ) -> bool:
        if not self.load():
            return False

        try:
            from f5_tts.infer.utils_infer import preprocess_ref_audio_text, infer_process
            from pydub import AudioSegment, silence

            print(f"[IndicF5] Preprocessing reference audio: {ref_audio_path}")
            ref_audio, clean_ref_text = preprocess_ref_audio_text(str(ref_audio_path), ref_transcript or "")

            print(f"[IndicF5] Running Neural Flow inference (target text: '{text}', nfe={nfe_step})...")
            audio, final_sample_rate, _ = infer_process(
                ref_audio,
                clean_ref_text,
                text,
                self.cfm_model,
                self.vocoder,
                mel_spec_type="vocos",
                speed=speed,
                nfe_step=nfe_step,
                device=self.device,
            )

            # Loudness normalization via pydub
            buffer = io.BytesIO()
            sf.write(buffer, audio, samplerate=final_sample_rate, format="WAV")
            buffer.seek(0)
            audio_segment = AudioSegment.from_file(buffer, format="wav")

            # Remove trailing long silence
            non_silent_segs = silence.split_on_silence(
                audio_segment,
                min_silence_len=800,
                silence_thresh=-45,
                keep_silence=300,
                seek_step=10,
            )
            if non_silent_segs:
                audio_segment = sum(non_silent_segs, AudioSegment.silent(duration=0))

            target_dBFS = -18.0
            gain = target_dBFS - audio_segment.dBFS
            audio_segment = audio_segment.apply_gain(gain)

            audio_segment.export(str(output_wav_path), format="wav")
            print(f"[IndicF5] Speech synthesis successfully written to {output_wav_path}!")
            return True
        except Exception as e:
            print(f"[IndicF5] Synthesis error: {e}")
            import traceback
            traceback.print_exc()
            return False


indicf5_engine = IndicF5Engine()


def try_load_indicf5():
    """
    Returns the IndicF5 engine if loaded or available.
    """
    return indicf5_engine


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
    
    # 1. Primary Engine: AI4Bharat IndicF5 (Zero-Shot Flow-Matching Voice Clone)
    if ref_audio_path and Path(ref_audio_path).exists():
        try:
            print(f"[TTS] Synthesizing with AI4Bharat IndicF5 for {language.value} conditioned on user reference voice...")
            loop = asyncio.get_running_loop()
            success = await loop.run_in_executor(
                None,
                indicf5_engine.synthesize,
                text,
                Path(ref_audio_path),
                ref_transcript,
                output_wav_path,
                16,
                1.0
            )
            if success and output_wav_path.exists() and output_wav_path.stat().st_size > 1000:
                engine_description = "AI4Bharat IndicF5 (Zero-Shot Flow-Matching Voice Clone)"
                return output_wav_path, engine_description
            else:
                print("[TTS] IndicF5 did not produce valid output. Falling back to Acoustic-Conditioned Engine.")
        except Exception as e:
            print(f"[TTS] IndicF5 inference exception: {e}. Falling back to Acoustic-Conditioned Engine.")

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

