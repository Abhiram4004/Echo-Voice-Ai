import os
import sys
import asyncio
import time
from pathlib import Path

# Add backend to sys.path
backend_dir = Path(__file__).resolve().parent / "backend"
sys.path.append(str(backend_dir))

from app.core.config import settings
from app.schemas.models import SupportedLanguage, JobStatus
from app.services.jobs import job_manager
from app.services.audio_processing import save_wav_audio
import edge_tts
import librosa
import soundfile as sf


async def generate_source_english_audio(output_path: str):
    """Generates a clean spoken English test utterance."""
    text = "Hello and welcome to EchoVoice AI. We are testing multilingual speech translation."
    temp_mp3 = output_path + ".temp.mp3"
    communicate = edge_tts.Communicate(text, "en-US-GuyNeural")
    await communicate.save(temp_mp3)
    y, sr = librosa.load(temp_mp3, sr=16000)
    save_wav_audio(y, 16000, Path(output_path))
    if os.path.exists(temp_mp3):
        os.unlink(temp_mp3)
    print(f"Generated clean English source audio: {output_path} (Duration: {len(y)/sr:.2f}s)")


async def run_e2e_test():
    print("=" * 70)
    print("ECHOVOICE AI — END-TO-END SYSTEM INTEGRATION TEST")
    print("=" * 70)

    test_audio_path = str(settings.TEMP_DIR / "e2e_test_english.wav")
    await generate_source_english_audio(test_audio_path)

    # 1. Create Job
    job = job_manager.create_job(voice_consent=True)
    job_id = job.job_id
    print(f"\n[1] Created Job ID: {job_id}")

    # 2. Process Job
    target_langs = [
        SupportedLanguage.TELUGU.value,
        SupportedLanguage.HINDI.value,
        SupportedLanguage.TAMIL.value,
        SupportedLanguage.MALAYALAM.value
    ]
    print(f"[2] Target Languages: {target_langs}")
    print("[3] Initiating full pipeline processing...")

    t0 = time.time()
    await job_manager.process_job_async(
        job_id=job_id,
        input_audio_path=test_audio_path,
        target_languages=target_langs,
        speaker_id="research_eval_speaker"
    )
    elapsed = time.time() - t0

    # 3. Verify Job Result
    job_res = job_manager.get_job(job_id)
    assert job_res is not None, "Job not found!"
    print(f"\n[4] Pipeline finished in {elapsed:.2f}s with status: {job_res.status.value}")

    if job_res.status == JobStatus.FAILED:
        print("PIPELINE FAILED with errors:", job_res.errors)
        sys.exit(1)

    print("\n--- STAGES COMPLETED ---")
    for s in job_res.stages_completed:
        print(f"  ✓ {s}")

    print("\n--- SOURCE SPEECH RECOGNITION (Whisper) ---")
    print(f"  Transcript: \"{job_res.source_transcript}\"")
    if job_res.source_analytics:
        p = job_res.source_analytics.prosody
        e = job_res.source_analytics.emotion
        print(f"  Ground Truth Prosody: Mean F0={p.f0_mean}Hz, RMS={p.rms_energy_mean}, Rate={p.speech_rate_syllables_per_sec} syl/s")
        if e:
            print(f"  Source Emotion: {e.predicted_emotion} ({e.confidence*100:.1f}%)")

    print("\n--- SYNTHESIZED INDIC OUTPUTS ---")
    assert len(job_res.outputs) == len(target_langs), f"Expected {len(target_langs)} outputs, got {len(job_res.outputs)}"

    for lang_code, output in job_res.outputs.items():
        print(f"\n[{output.language_name} ({lang_code})]")
        print(f"  Translated Text: {output.translated_text}")
        print(f"  Audio URL: {output.audio_url}")
        print(f"  Audio Duration: {output.duration_sec:.2f}s @ {output.sample_rate}Hz")

        # Verify physical WAV file
        wav_file = settings.OUTPUT_DIR / f"{job_id}_{lang_code}.wav"
        assert wav_file.exists(), f"Output audio file {wav_file} does not exist!"
        info = sf.info(str(wav_file))
        assert info.frames > 0, f"Output audio file {wav_file} is empty!"
        print(f"  Verified WAV on Disk: {wav_file.name} ({info.samplerate}Hz, {info.duration:.2f}s)")

        # Verify analytics
        p = output.analytics.prosody
        s = output.analytics.speaker_similarity
        e = output.analytics.emotion
        print(f"  Synthesized Prosody: Mean F0={p.f0_mean}Hz, Std F0={p.f0_std}Hz")
        if s:
            print(f"  Speaker Similarity: {s.cosine_similarity:.4f}")
        if e:
            print(f"  Emotion: {e.predicted_emotion} ({e.confidence*100:.1f}%)")

    # 4. Verify ZIP packaging
    zip_file = settings.OUTPUT_DIR / f"{job_id}_all_languages.zip"
    assert zip_file.exists(), f"ZIP archive {zip_file} does not exist!"
    zip_size_kb = zip_file.stat().st_size / 1024
    print(f"\n[5] Verified All-Languages ZIP Package: {zip_file.name} ({zip_size_kb:.1f} KB)")

    print("\n" + "=" * 70)
    print("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_e2e_test())
