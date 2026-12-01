# EchoVoice AI — Multilingual Speech-to-Speech Translation with Voice Preservation

> **Many-to-many voice-conditioned Speech-to-Speech Translation (S2ST) across English, Telugu, Hindi, Tamil, and Malayalam with zero-typing audio workflows, consent-based voice profile enrollment, prosodic conditioning, ECAPA-TDNN speaker similarity analytics, and CNN-BiLSTM emotion recognition.**

**EchoVoice AI** is an end-to-end research and full-stack application for **Multilingual Speech-to-Speech Translation (S2ST)**. Users can record or upload speech in **English, Telugu, Hindi, Tamil, or Malayalam** (with automatic language identification via Whisper or manual source selection), translate simultaneously into multiple target languages without mandatory English pivoting, and synthesize natural 24 kHz WAV speech conditioned on the speaker's own vocal pitch ($F_0$), speaking tempo, register, and vocal resonance.

---

## 🌟 Key Capabilities

1. **Multilingual Speech Input & Auto Language Detection (`asr.py`)**:
   - Supports **Auto Detect** and manual source selection across **English (`eng_Latn`)**, **Telugu (`tel_Telu`)**, **Hindi (`hin_Deva`)**, **Tamil (`tam_Taml`)**, and **Malayalam (`mal_Mlym`)**.
   - Runs constrained Multilingual OpenAI Whisper (`task="transcribe"`) in the speaker's native script with confidence scoring—never forcing `en`-only transcription.
   - Server-side audio normalization, Voice Activity Detection (VAD) silence trimming, and 16 kHz mono conversion (`audio_processing.py`) plus in-browser PCM WAV encoding (`audioEncoder.js`).

2. **Consent-Based Voice Profile Enrollment (`voice_reference.py`, `VoiceProfilePanel.jsx`)**:
   - Enroll, preview, verify transcripts, select, and delete reusable local voice profiles (`/api/v1/voice-profiles/*`).
   - Enforces explicit user consent before biometric voice extraction and automatically rejects silent, overly short (< 1.0s), or heavily clipped audio.

3. **Many-to-Many Neural Machine Translation (`translation.py`)**:
   - Direct FLORES-200 many-to-many routing via Meta AI **NLLB-200** (`facebook/nllb-200-distilled-600M`), with optional gated **AI4Bharat IndicTrans2** (`ai4bharat/indictrans2-en-indic-dist-200M`) support when `HF_TOKEN` is configured.
   - Supports English $\leftrightarrow$ Indic, Indic $\leftrightarrow$ Indic (e.g., Telugu $\rightarrow$ Hindi + Tamil), and same-language voice-preserving re-synthesis in a single batch job.

4. **Voice-Conditioned Neural Speech Synthesis (`tts.py`)**:
   - Extracts speaker fundamental frequency ($F_0$ median/mean/std via `librosa.pyin`), vocal register (`male` / `female`), speaking tempo (BPM), spectral centroid, and RMS energy.
   - Aligns target-language neural voices (`edge-tts` native Indian neural models) with exact Hz pitch offsets ($\Delta F_0$), speaking-rate scaling, chest-resonance filtering (< 350 Hz while preserving the 600–3200 Hz speech intelligibility band), and dynamic RMS normalization at 24 kHz.

5. **Deep Learning Emotion Recognition & Acoustic Evaluation (`emotion.py`, `speaker_similarity.py`, `prosody.py`)**:
   - Custom **CNN-BiLSTM** classifier (`backend/training/`) trained on 128-band log-Mel spectrograms to predict 5 emotion classes (`neutral`, `happy`, `sad`, `angry`, `fearful`).
   - **SpeechBrain ECAPA-TDNN** 192-dimensional speaker embedding cosine similarity (with MFCC spectral fallback) and honest cross-lingual disclaimers.
   - Per-utterance prosody metrics ($F_0$ mean/std/min/max, RMS energy, speaking rate in syllables/sec, pause ratio).

6. **Interactive Research Dashboard & Multi-Language Export (`frontend/`, `jobs.py`)**:
   - Live 6-stage pipeline tracker, side-by-side audio players with copyable native scripts, interactive acoustic charts, and one-click ZIP archive download containing normalized source audio plus all target WAVs.
   - Includes a 6-page IEEE-formatted research report ([ECHOVOICE_RESEARCH_REPORT.md](ECHOVOICE_RESEARCH_REPORT.md), `.docx`) and analytical figures ([figures/](figures/)).

---

## 🏗️ System Architecture

```text
[ Microphone Recording / Audio Upload ]
                 │
                 ▼
[ Audio Validation, VAD Trimming & 16kHz Normalization ]
                 │
        ┌────────┴─────────────────────────┐
        ▼                                  ▼
[ Multilingual Whisper ASR ]    [ Speaker & Emotion Analytics ]
  - Auto ID / Manual Source       - F0 Pitch, Tempo, Centroid (Librosa pYIN)
  - Native Script Transcript      - ECAPA-TDNN 192-dim Embedding
        │                         - Custom CNN-BiLSTM Emotion Classifier
        ▼                                  │
[ Many-to-Many NMT Router ]                │
  (NLLB-200 / IndicTrans2)                 │
        │                                  │
        ▼                                  ▼
[ Voice-Conditioned Neural Synthesis (24kHz WAV) ] ◄── [ Consented Voice Profile ]
  - F0 Offset & Rate Alignment
  - Chest-Resonance & Energy Conditioning
        │
        ▼
[ Multi-Target Outputs & ZIP Packaging ]
  ├── Telugu (tel_Telu)     ├── Hindi (hin_Deva)
  ├── Tamil (tam_Taml)      ├── Malayalam (mal_Mlym)
  └── English (eng_Latn)
```

---

## 📂 Repository Structure

```text
Echovoice/
├── backend/
│   ├── app/
│   │   ├── api/routes.py                  # FastAPI REST endpoints (/translate, /voice-profiles, /jobs)
│   │   ├── core/config.py                 # Paths, model identifiers, sample rate limits
│   │   ├── schemas/models.py              # Pydantic contracts & FLORES/ISO language resolvers
│   │   ├── services/
│   │   │   ├── audio_processing.py        # PyAV/Librosa decoding, VAD trimming, peak normalization
│   │   │   ├── asr.py                     # Constrained Multilingual Whisper ASR & language ID
│   │   │   ├── translation.py             # NLLB-200 / IndicTrans2 many-to-many translator
│   │   │   ├── voice_reference.py         # Consent verification & persistent voice profiles
│   │   │   ├── tts.py                     # Acoustic profiling & voice-conditioned speech synthesis
│   │   │   ├── prosody.py                 # F0 contour, energy, pause ratio, syllable rate
│   │   │   ├── speaker_similarity.py      # SpeechBrain ECAPA-TDNN & MFCC cosine similarity
│   │   │   ├── emotion.py                 # CNN-BiLSTM emotion classifier inference
│   │   │   └── jobs.py                    # Async background job orchestrator & ZIP export
│   │   └── main.py                        # FastAPI server, thread safety & static frontend SPA
│   ├── training/
│   │   ├── model_architecture.py          # Custom CNN-BiLSTM Keras model definition
│   │   └── train_emotion_model.py         # Feature extraction & training pipeline
│   ├── tests/                             # Unit & integration test suite (pytest)
│   ├── requirements.txt                   # Python dependencies
│   └── .env.example                       # Environment template
├── frontend/
│   ├── src/
│   │   ├── components/                    # Navbar, VoiceProfilePanel, AudioRecorder, LanguageSelector,
│   │   │                                  # PipelineProgress, TranscriptView, AudioCard, AudioPlayer, MetricsPanel
│   │   ├── utils/audioEncoder.js          # In-browser PCM WAV recorder encoder
│   │   ├── App.jsx                        # Main React dashboard
│   │   └── constants.js                   # Supported languages & pipeline stage definitions
│   ├── package.json
│   └── vite.config.js
├── figures/                               # Architecture & evaluation research figures
├── scripts/                               # Research report generation & audio verification utilities
├── start_echovoice.bat                    # Windows one-click launcher
├── test_e2e_pipeline.py                   # End-to-end speech pipeline verification script
└── ECHOVOICE_RESEARCH_REPORT.md           # Full IEEE-style research paper draft
```

---

## 🚀 Quick Start

### Prerequisites
- **Python**: 3.10+
- **Node.js**: 18+ with `pnpm` (or `npm`)
- **RAM**: 8 GB minimum (16 GB recommended)
- **GPU (Optional)**: NVIDIA CUDA GPU for faster Whisper & NLLB inference (CPU execution is thread-safe out of the box)

### 1. Backend Setup
```bash
git clone https://github.com/Abhiram4004/Echo-Voice-Ai.git
cd Echo-Voice-Ai

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Frontend Build
```bash
cd frontend
pnpm install
pnpm build
cd ..
```

### 3. Run the Application
On **Windows**, launch directly with:
```cmd
start_echovoice.bat
```
Or start the FastAPI server manually (serves both API and built React UI):
```bash
python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```
Then open:
- **Web App**: `http://localhost:8000`
- **API Docs (Swagger UI)**: `http://localhost:8000/docs`

*(For live frontend HMR development, run `pnpm dev` inside `frontend/` alongside the backend.)*

### 4. Run Tests
```bash
cd backend
pytest -v
```

---

## 📚 Additional Documentation
- [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) — Pipeline architecture and hardware concurrency design
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — REST endpoints and JSON schemas
- [MODEL_DESIGN.md](MODEL_DESIGN.md) — CNN-BiLSTM mathematics and layer specification
- [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) — Speaker similarity, prosody, and emotion evaluation protocol
- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) — Cross-lingual synthesis bounds, model gating, and disclaimers
- [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) — Production & environment setup
- [TRAINING_GUIDE.md](TRAINING_GUIDE.md) & [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md) — Custom model training details
- [TESTING_GUIDE.md](TESTING_GUIDE.md) & [MODEL_LICENSES.md](MODEL_LICENSES.md) — Test methodology and upstream licenses

---

## ⚖️ Research Ethics & Academic Integrity
- **Explicit Speaker Consent**: Reference voice profiling strictly requires explicit user authorization (`consent=true`) and supports full local profile deletion.
- **Transparent Evaluation**: Cross-lingual ECAPA-TDNN cosine similarities are reported as exploratory timbre metrics alongside phonetic domain disclaimers—never fabricated as calibrated voice-identity percentages.
