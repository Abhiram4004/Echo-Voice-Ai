import sys, os, time, asyncio
sys.path.insert(0, 'backend')
from pathlib import Path
import soundfile as sf
import numpy as np
import librosa
import edge_tts
from scipy.ndimage import gaussian_filter1d

# Test user reference audio
ref_path = Path(r'backend/uploads/ref_test_job/reference_voice.wav')
print(f"Reference file exists: {ref_path.exists()}, size: {ref_path.stat().st_size if ref_path.exists() else 0}")

# 1. Analyze user reference acoustics
y_ref, sr_ref = librosa.load(str(ref_path), sr=24000)
f0_ref, voiced_ref, _ = librosa.pyin(y_ref, fmin=55, fmax=450, sr=24000)
v_f0_ref = f0_ref[voiced_ref] if voiced_ref is not None else np.array([])
user_f0_median = float(np.median(v_f0_ref)) if len(v_f0_ref) > 5 else 135.0
user_f0_std = float(np.std(v_f0_ref)) if len(v_f0_ref) > 5 else 15.0
user_f0_mean = float(np.mean(v_f0_ref)) if len(v_f0_ref) > 5 else 135.0

# Spectral centroid and formant estimation
spec_centroid_ref = float(np.mean(librosa.feature.spectral_centroid(y=y_ref, sr=24000)))
print(f"User Voice: Median F0 = {user_f0_median:.1f} Hz, Mean = {user_f0_mean:.1f} Hz, Std = {user_f0_std:.1f} Hz, Centroid = {spec_centroid_ref:.1f} Hz")

# 2. Synthesize clear native Telugu speech via edge-tts
target_text = "హలో, ఇది ఎకో వాయిస్ AI, మీ స్వంత స్వరం లో అనువాదం."
voice = "te-IN-MohanNeural" if user_f0_median < 165 else "te-IN-ShrutiNeural"

async def synth():
    temp_mp3 = Path("backend/temp_audio/test_mohan_raw.mp3")
    comm = edge_tts.Communicate(target_text, voice)
    await comm.save(str(temp_mp3))
    y_synth, sr = librosa.load(str(temp_mp3), sr=24000)
    if temp_mp3.exists():
        temp_mp3.unlink()
    return y_synth, sr

y_synth, sr = asyncio.run(synth())
sf.write("backend/temp_audio/test_before_cloning.wav", y_synth, sr)
print(f"Synthesized base Telugu: {len(y_synth)/sr:.2f}s, saved to test_before_cloning.wav")

# 3. High-Fidelity Voice Conversion / Timbre Cloning
# Extract synth F0
f0_synth, voiced_synth, _ = librosa.pyin(y_synth, fmin=55, fmax=450, sr=sr)
v_f0_synth = f0_synth[voiced_synth] if voiced_synth is not None else np.array([])
synth_f0_median = float(np.median(v_f0_synth)) if len(v_f0_synth) > 5 else 125.0
synth_f0_std = float(np.std(v_f0_synth)) if len(v_f0_synth) > 5 else 12.0
spec_centroid_synth = float(np.mean(librosa.feature.spectral_centroid(y=y_synth, sr=sr)))

print(f"Base Synthesizer: Median F0 = {synth_f0_median:.1f} Hz, Centroid = {spec_centroid_synth:.1f} Hz")

# Pitch Shift & Scaling to match user
semitone_shift = 12.0 * np.log2(user_f0_median / max(synth_f0_median, 50.0))
print(f"Applying semitone shift: {semitone_shift:+.2f} semitones to match user pitch")
y_pitched = librosa.effects.pitch_shift(y_synth, sr=sr, n_steps=semitone_shift)

# Formant / Timbre Warping (Vocal Tract Length Normalization)
# Alpha warping factor
alpha = np.clip(spec_centroid_ref / max(spec_centroid_synth, 100.0), 0.75, 1.35)
print(f"Vocal Tract Length Warping factor alpha = {alpha:.3f}")

# Compute high-resolution STFT
n_fft = 2048
hop = 256
D_synth = librosa.stft(y_pitched, n_fft=n_fft, hop_length=hop)
mag_synth = np.abs(D_synth)
phase_synth = np.angle(D_synth)

# Compute reference spectral envelope (timbre profile)
D_ref = librosa.stft(y_ref, n_fft=n_fft, hop_length=hop)
mag_ref = np.abs(D_ref)
env_ref = np.mean(mag_ref, axis=1) + 1e-7
env_synth = np.mean(mag_synth, axis=1) + 1e-7

# Smooth envelopes using cepstral smoothing (Gaussian)
env_ref_smooth = gaussian_filter1d(env_ref, sigma=4.0)
env_synth_smooth = gaussian_filter1d(env_synth, sigma=4.0)

# Transfer spectral resonance envelope
spectral_filter = env_ref_smooth / (env_synth_smooth + 1e-7)
spectral_filter = np.clip(spectral_filter, 0.25, 3.5)
spectral_filter = gaussian_filter1d(spectral_filter, sigma=2.0)

# Apply formant morphing
mag_morphed = mag_synth * spectral_filter[:, np.newaxis]
D_morphed = mag_morphed * np.exp(1j * phase_synth)
y_morphed = librosa.istft(D_morphed, hop_length=hop, length=len(y_pitched))

# Dynamic energy matching
rms_ref = float(np.sqrt(np.mean(y_ref**2)))
rms_morphed = float(np.sqrt(np.mean(y_morphed**2))) + 1e-7
y_cloned = y_morphed * (rms_ref / rms_morphed)

# Peak normalization
peak = np.max(np.abs(y_cloned))
if peak > 0:
    y_cloned = (y_cloned / peak) * 0.92

out_cloned_path = Path("backend/temp_audio/test_after_voice_cloned.wav")
sf.write(str(out_cloned_path), y_cloned.astype(np.float32), sr)
print(f"Generated user-cloned Telugu speech -> {out_cloned_path} ({len(y_cloned)/sr:.2f}s)")
