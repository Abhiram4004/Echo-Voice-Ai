# EchoVoice AI — Project Architecture & Engineering Design

This document details the architectural design, component interactions, data lifecycles, and engineering tradeoffs of **EchoVoice AI**.

---

## 1. Architectural Philosophy

EchoVoice AI implements an end-to-end **Multilingual Cascaded Speech-to-Speech Translation (S2ST)** system with **Acoustic and Timbral Conditioning**. Rather than relying on monolithic black-box systems, the architecture is partitioned into modular, independently evaluable services:

1. **Acoustic Ingestion & Preprocessing**
2. **Automatic Speech Recognition (ASR)**
3. **Neural Machine Translation (NMT)**
4. **Speaker Profile Preparation & Consent Verification**
5. **Reference-Conditioned Speech Synthesis (TTS)**
6. **Prosodic, Speaker, and Emotional Analytics**

---

## 2. End-to-End Pipeline Stages

```mermaid
flowchart TD
    A["User Audio Input (Mic/Upload)"] --> B["Audio Normalization & VAD (16kHz)"]
    B --> C["Acoustic Feature Extraction"]
    C --> C1["F0 Pitch & Energy Contours (pyin)"]
    C --> C2["ECAPA-TDNN Speaker Embedding"]
    C --> C3["CNN-BiLSTM Emotion Classification"]
    
    B --> D["Whisper English ASR"]
    D --> E["English Spoken Transcript"]
    
    E --> F["Neural Machine Translation (IndicTrans2 / NLLB-200)"]
    F --> G1["Telugu (tel_Telu)"]
    F --> G2["Hindi (hin_Deva)"]
    F --> G3["Tamil (tam_Taml)"]
    F --> G4["Malayalam (mal_Mlym)"]
    
    C1 --> H["Acoustic Voice Conditioning Engine"]
    G1 --> H
    G2 --> H
    G3 --> H
    G4 --> H
    
    H --> I["Synthesized Speech (24kHz WAV)"]
    I --> J["Evaluation & Cross-Lingual Metrics"]
    J --> K["Download All Package (ZIP)"]
```

---

## 3. Component Deep Dive

### 3.1 Audio Ingestion & Normalization (`audio_processing.py`)
- **Sample Rate**: All input signals are normalized to 16,000 Hz, 16-bit mono PCM.
- **Voice Activity Detection (VAD)**: Leading and trailing silence are trimmed using energy gating (`top_db=25`).
- **Dynamic Range Normalization**: Signal amplitude is scaled to -0.5 dBFS to prevent digital clipping while preserving natural micro-dynamics.
- **Format Agnostic**: Accepts standard WAV, MP3, M4A, OGG, and WebM containers via Soundfile and Librosa without invoking external binary subprocesses.

### 3.2 Speech Recognition (`asr.py`)
- **Model**: OpenAI Whisper (`tiny` / `base` / `small` selectable via configuration).
- **Execution**: Direct float32 tensor inference in PyTorch.
- **Output**: Full normalized English text and segment-level timestamps.

### 3.3 Neural Machine Translation (`translation.py`)
- **Primary Engine**: AI4Bharat IndicTrans2 (`ai4bharat/indictrans2-en-indic-dist-200M`). Automatically utilized when `HF_TOKEN` is configured.
- **Ungated Local Engine**: Meta AI NLLB-200 (`facebook/nllb-200-distilled-600M`). Provides offline inference matching FLORES-200 language codes:
  - Telugu: `tel_Telu`
  - Hindi: `hin_Deva`
  - Tamil: `tam_Taml`
  - Malayalam: `mal_Mlym`
- **Beam Search**: 4-beam decoding with length penalty for fluent Indic script generation.

### 3.4 Acoustic Reference Conditioning (`tts.py`)
- **IndicF5 Candidate**: Official AI4Bharat IndicF5 architecture (`ai4bharat/IndicF5`) using reference audio and transcript conditioning.
- **Neural Acoustic Conditioning**:
  - Fundamental pitch offset ($\Delta F_0$) calculated relative to baseline register ($\pm 40\text{ Hz}$).
  - Speaking rate adjustment ($\Delta \text{Rate}$) derived from user tempo ($\pm 20\%$).
  - Studio-grade output at 24,000 Hz WAV.

### 3.5 Custom Deep Learning Component (`backend/training/`)
- Independent CNN-BiLSTM trained on 128-band log-Mel spectrograms.
- Formally decoupled from pretrained components for academic syllabus compliance.
- Analyzes emotional distribution across both ground-truth English and synthesized Indic audio.

---

## 4. Hardware & Concurrency Management

- **Background Tasks**: Long-running audio generation jobs execute asynchronously via FastAPI `BackgroundTasks`.
- **State Machine**: Jobs transition through `queued` $\rightarrow$ `processing` $\rightarrow$ `completed` / `failed`.
- **Resource Cleanup**: Intermediate audio buffers and temporary stems are automatically reclaimed upon job completion or cancellation.
- **Graceful CPU/GPU Placement**: Dynamic detection routes tensor computation to CUDA when VRAM is sufficient, falling back to multi-threaded CPU execution.
