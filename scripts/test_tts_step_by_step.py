import sys, os, time, torch
sys.path.insert(0, 'backend')
torch.set_num_threads(1)

from pathlib import Path
from app.services.tts import _indicf5_engine

print("Step 1: Finding reference wav...", flush=True)
ref_wav = None
for p in Path('backend/uploads').glob('**/reference_voice.wav'):
    if p.exists() and p.stat().st_size > 1000:
        ref_wav = p
        break

print(f"Using ref_wav: {ref_wav}", flush=True)

print("Step 2: Calling load on _indicf5_engine...", flush=True)
t0 = time.time()
loaded = _indicf5_engine.load()
print(f"Loaded: {loaded} in {time.time() - t0:.2f}s", flush=True)

print("Step 3: Generating short Telugu phrase...", flush=True)
out_wav = Path('backend/temp_audio/debug_step_telugu.wav')
t1 = time.time()
success = _indicf5_engine.generate(
    text="హలో ఇది ఎకో వాయిస్",
    ref_audio_path=ref_wav,
    ref_text="Hello this is EchoVoice",
    output_wav_path=out_wav,
    steps=4  # Fast test with 4 steps
)
print(f"Generation result: {success} in {time.time() - t1:.2f}s", flush=True)
if out_wav.exists():
    import soundfile as sf
    data, sr = sf.read(str(out_wav))
    print(f"Output wav: {len(data)} samples, {len(data)/sr:.2f}s, SR={sr}", flush=True)
