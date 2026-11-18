# EchoVoice AI — Testing Guide

This guide details the test suites, automated verification scripts, and regression protocols for **EchoVoice AI**.

---

## 1. Test Architecture

The test suite covers three distinct levels:
1. **Unit Tests (`backend/tests/test_audio.py`)**: Validates audio decoding, sample rate normalization to 16kHz, silence detection, clipping prevention, and corrupt file rejection.
2. **API Endpoint Tests (`backend/tests/test_api.py`)**: Tests `/health`, `/models/status`, and `/languages` endpoints without mocking.
3. **Acoustic & Similarity Tests (`backend/tests/test_prosody_similarity.py`)**: Validates fundamental frequency extraction ($F_0$), RMS energy calculation, SpeechBrain ECAPA-TDNN embedding generation, and cross-lingual interpretation notes.
4. **End-to-End Pipeline Integration (`test_e2e_pipeline.py`)**: Tests the full asynchronous execution chain:
   $$\text{Ingestion} \rightarrow \text{VAD} \rightarrow \text{Whisper} \rightarrow \text{Translation} \rightarrow \text{Conditioned TTS} \rightarrow \text{Analytics} \rightarrow \text{ZIP}$$

---

## 2. Running Automated Tests

### 2.1 Backend Unit & API Tests
Run all backend pytest suites:
```bash
cd backend
..\.venv\Scripts\pytest -v
```

Expected Output:
```
tests/test_api.py::test_health_endpoint PASSED
tests/test_api.py::test_models_status_endpoint PASSED
tests/test_api.py::test_languages_endpoint PASSED
tests/test_audio.py::test_audio_normalization_and_vad PASSED
tests/test_audio.py::test_invalid_audio_rejection PASSED
tests/test_prosody_similarity.py::test_prosody_analysis PASSED
tests/test_prosody_similarity.py::test_speaker_similarity_comparison PASSED
======= 7 passed in 50s =======
```

### 2.2 End-to-End Pipeline Test
Run full multi-lingual synthesis and evaluation:
```bash
.venv\Scripts\python test_e2e_pipeline.py
```

Expected Output:
- Verification of Whisper transcription on real speech.
- NLLB / IndicTrans2 translation to Telugu, Hindi, Tamil, Malayalam.
- Voice-conditioned synthesis generating 24kHz WAVs on disk.
- Extraction of prosody, speaker similarity, and CNN-BiLSTM emotion recognition for all outputs.
- Verification of ZIP bundle creation.
- `ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!`

### 2.3 Frontend Build Verification
Verify that the React production bundle compiles cleanly with Vite:
```bash
cd frontend
pnpm build
```
Expected Output:
```
✓ built in ~4s
```
