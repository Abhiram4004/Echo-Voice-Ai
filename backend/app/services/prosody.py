from pathlib import Path
from typing import Dict, Any, Union
import numpy as np
import librosa
from app.schemas.models import ProsodyMetrics


def extract_prosody_metrics(audio_path: Union[str, Path]) -> ProsodyMetrics:
    """
    Extracts fundamental frequency (F0) contours, RMS energy,
    speaking rate, and pause duration ratio from audio using Librosa.
    """
    y, sr = librosa.load(str(audio_path), sr=16000)
    duration = float(len(y) / sr)
    
    # 1. Pitch / Fundamental Frequency (F0) via pyin
    fmin = librosa.note_to_hz('C2')  # ~65 Hz
    fmax = librosa.note_to_hz('C7')  # ~2093 Hz
    
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
    voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
    
    if len(voiced_f0) > 0:
        f0_mean = float(np.mean(voiced_f0))
        f0_std = float(np.std(voiced_f0))
        f0_min = float(np.min(voiced_f0))
        f0_max = float(np.max(voiced_f0))
    else:
        f0_mean, f0_std, f0_min, f0_max = 150.0, 20.0, 100.0, 200.0

    # 2. RMS Energy
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))

    # 3. Pause duration ratio (silence detection below 30 dB relative to peak)
    non_silent_intervals = librosa.effects.split(y, top_db=30)
    non_silent_samples = sum([end - start for start, end in non_silent_intervals])
    non_silent_duration = non_silent_samples / sr
    pause_duration = max(0.0, duration - non_silent_duration)
    pause_ratio = float(pause_duration / max(0.001, duration))

    # 4. Speaking rate estimation (syllable nuclei estimation via energy peaks in voiced regions)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
    syllables = len(onsets)
    speech_rate = float(syllables / max(0.1, non_silent_duration))

    return ProsodyMetrics(
        f0_mean=round(f0_mean, 2),
        f0_std=round(f0_std, 2),
        f0_min=round(f0_min, 2),
        f0_max=round(f0_max, 2),
        rms_energy_mean=round(rms_mean, 4),
        speech_rate_syllables_per_sec=round(speech_rate, 2),
        pause_duration_ratio=round(pause_ratio, 3),
        total_duration_sec=round(duration, 2)
    )


class ProsodyService:
    def analyze_prosody(self, audio_path: Union[str, Path]) -> ProsodyMetrics:
        return extract_prosody_metrics(audio_path)


prosody_service = ProsodyService()
