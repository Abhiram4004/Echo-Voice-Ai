# EchoVoice AI — Multilingual Speech-to-Speech Translation

**EchoVoice AI** is an academic research and production platform for **Multilingual Speech-to-Speech Translation (S2ST)** with speaker voice identity, emotion, and prosody preservation.

Speak naturally in English using a microphone or upload an audio recording. EchoVoice AI automatically transcribes your English speech, translates it into **Telugu**, **Hindi**, **Tamil**, and **Malayalam**, and synthesizes target-language audio acoustically conditioned on your voice pitch, speaking rate, timbre, and intonation dynamics.

---

## 🌟 Key Features

1. **Microphone & File Audio Capture**:
   - In-browser recording via `MediaRecorder` with real-time waveform level indicator and duration counter.
   - Secure upload support for WAV, MP3, M4A, OGG, and WebM (0.5s to 60s).
   - Server-side Voice Activity Detection (VAD), silence trimming, and peak normalization to 16kHz standard mono.

2. **OpenAI Whisper Speech Recognition**:
   - Zero-manual-typing workflow. Automatic transcription of English utterances with optional segment timestamps.

3. **Indic Neural Machine Translation**:
   - Native Flores-200 / IndicTrans2 integration (`tel_Telu`, `hin_Deva`, `tam_Taml`, `mal_Mlym`).
   - Translates spoken English into authentic native Telugu, Hindi, Tamil, and Malayalam scripts while preserving speaker intent and technical terminology.

4. **Acoustic Reference-Conditioned Speech Synthesis**:
   - Voice-conditioned synthesis engine matching user fundamental frequency (F0 pitch in Hz), speaking tempo, and register.
   - Verified integration path for AI4Bharat IndicF5 with reference audio and transcript conditioning.
   - Generates high-fidelity 24,000 Hz studio-quality WAV speech.

5. **Custom CNN-BiLSTM Emotion Recognition (Deep Learning Research Component)**:
   - Independent neural network built and trained in TensorFlow/Keras on 128-band log-Mel spectrograms.
   - Predicts 5 emotion classes (`neutral`, `happy`, `sad`, `angry`, `fearful`) with confidence scores and full probability distributions.

6. **Rigorous Prosodic & Speaker Similarity Analytics**:
   - Extracts pitch contours ($F_0$ mean, std, min, max via `librosa.pyin`), RMS energy, speaking rate (syllables/sec), and pause ratio.
   - Evaluates speaker timbre similarity using SpeechBrain ECAPA-TDNN 192-dimensional embeddings and cosine similarity.
   - Follows strict academic integrity guidelines: cross-lingual embeddings reflect phonetic shifts and language domains rather than arbitrary "voice identity percentages".

7. **One-Click Multi-Language Package (ZIP)**:
   - Download individual WAV files per language or download a single organized ZIP package containing the ground-truth English recording and all synthesized Indic language WAV files.

---

## 🏗️ System Architecture

```
[ Microphone / Audio Upload ]
             │
             ▼
[ Audio Normalization & VAD (Librosa/Soundfile, 16kHz) ]
             │
      ┌──────┴───────────────────────────┐
      ▼                                  ▼
[ Whisper English ASR ]       [ Acoustic & Ground Truth Analytics ]
      │                         - Prosody Extraction (F0, RMS, Rate)
      ▼                         - ECAPA-TDNN Speaker Embedding
[ Neural Machine Translation ]  - CNN-BiLSTM Emotion Recognition
  (IndicTrans2 / NLLB-200)               │
      │                                  │
      ▼                                  │
[ Voice-Conditioned Synthesis ] ◄────────┘
  - AI4Bharat IndicF5 Candidate
  - Neural Acoustic Conditioning (Pitch/Rate Matching)
      │
      ▼
[ Synthesized Indic Speech Outputs (24kHz WAV) ]
  ├── Telugu (Primary)
  ├── Hindi
  ├── Tamil
  └── Malayalam
      │
      ▼
[ Cross-Lingual Evaluation & Packaging ]
  - Speaker Timbre Cosine Similarity
  - Synthesized Emotion Recognition
  - All-Languages ZIP Packaging
```

---

## 📂 Project Structure

```
Echovoice/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py             # FastAPI REST endpoints
│   │   ├── core/
│   │   │   └── config.py             # App settings, paths, model limits
│   │   ├── schemas/
│   │   │   └── models.py             # Pydantic schemas and enums
│   │   ├── services/
│   │   │   ├── audio_processing.py   # VAD, format checks, normalization
│   │   │   ├── asr.py                # Whisper English speech recognition
│   │   │   ├── translation.py        # IndicTrans2 / NLLB-200 translation
│   │   │   ├── voice_reference.py    # Consent-based speaker profiling
│   │   │   ├── tts.py                # IndicF5 & acoustic voice conditioning
│   │   │   ├── prosody.py            # F0 pitch, RMS energy, speaking rate
│   │   │   ├── speaker_similarity.py # ECAPA-TDNN cosine similarity
│   │   │   ├── emotion.py            # CNN-BiLSTM emotion classifier inference
│   │   │   └── jobs.py               # Background job management & ZIP export
│   │   └── main.py                   # FastAPI initialization & static SPA
│   ├── training/
│   │   ├── model_architecture.py     # CNN-BiLSTM Keras model definition
│   │   └── train_emotion_model.py    # Feature extraction & training pipeline
│   ├── models/                       # Trained weights, metrics, labels
│   ├── tests/                        # Pytest suite
│   ├── requirements.txt              # Pinned Python dependencies
│   ├── pytest.ini                    # Pytest configuration
│   └── .env.example                  # Environment configuration template
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx            # Research branding and status
│   │   │   ├── AudioRecorder.jsx     # Mic recording, upload, consent banner
│   │   │   ├── LanguageSelector.jsx  # Indic language selection chips
│   │   │   ├── PipelineProgress.jsx  # Stage-by-stage pipeline visualizer
│   │   │   ├── AudioPlayer.jsx       # 24kHz player with scrub and download
│   │   │   ├── MetricsPanel.jsx      # Prosody, ECAPA, and Emotion breakdown
│   │   │   ├── TranscriptView.jsx    # English transcript & source acoustics
│   │   │   └── AudioCard.jsx         # Card per synthesized Indic language
│   │   ├── App.jsx                   # Main research dashboard orchestrator
│   │   ├── constants.js              # Language metadata & stage definitions
│   │   └── main.jsx                  # React DOM bootstrap
│   ├── package.json
│   ├── vite.config.js
│   └── tailwind.config.js
├── test_e2e_pipeline.py              # Full end-to-end integration test
└── documentation/                    # Academic & engineering documentation
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Python**: 3.10+ (tested on Python 3.15 on Windows 11)
- **Node.js**: v18+ & pnpm / npm
- **RAM**: Minimum 8GB (16GB recommended)
- **GPU (Optional)**: NVIDIA CUDA-compatible GPU (e.g., RTX 3050 4GB VRAM) or CPU fallback

### 1. Backend Setup
```bash
# Navigate to workspace
cd Echovoice

# Activate virtual environment
.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Linux/macOS

# Install dependencies
pip install -r backend/requirements.txt

# (Optional) Set Hugging Face token if using gated AI4Bharat IndicTrans2 or IndicF5
set HF_TOKEN=your_huggingface_token
```

### 2. Frontend Setup
```bash
cd frontend
pnpm install
pnpm build
cd ..
```

### 3. Run Backend & Application
```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open your browser and navigate to:
- **Application UI**: [http://localhost:8000](http://localhost:8000)
- **Interactive OpenAPI Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 4. Run Pytest Suite
```bash
cd backend
pytest -v
```

### 5. Run End-to-End System Test
```bash
python test_e2e_pipeline.py
```

---

## ⚖️ Research Ethics & Academic Integrity

- **Explicit Speaker Consent**: EchoVoice AI mandates user consent before extracting and conditioning on speaker timbre. No permanent biometric voice prints are retained without explicit user authorization.
- **Deception Prevention**: All synthesized speech includes metadata disclosing synthetic neural generation. EchoVoice AI is designed strictly for authorized cross-lingual translation and does not facilitate deceptive voice cloning or impersonation.
- **Honest Evaluation**: Cosine similarity is reported transparently alongside academic disclaimers. Due to acoustic domain shifts across language phonetics, embedding similarities are exploratory indicators rather than arbitrary "voice identity percentages".
