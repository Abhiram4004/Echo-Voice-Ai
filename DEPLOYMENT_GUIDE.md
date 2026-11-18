# EchoVoice AI — Deployment & Operations Guide

This document outlines deployment configurations, containerization, environment variables, and operational best practices for deploying **EchoVoice AI** in academic, laboratory, and production environments.

---

## 1. System Requirements

| Resource | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11, Ubuntu 22.04 LTS, macOS 13+ | Ubuntu 22.04 LTS / Windows 11 |
| **Python** | 3.10+ | 3.11 / 3.12 |
| **Node.js** | v18.0+ | v20 LTS / v24 |
| **RAM** | 8 GB | 16 GB |
| **GPU / VRAM** | CPU-only supported | NVIDIA GPU with 4GB+ VRAM (CUDA 12.x) |
| **Disk Storage** | 10 GB free space (model weights & cache) | 25 GB SSD |

---

## 2. Environment Variables Configuration

Create a `.env` file in `backend/` based on `.env.example`:

```bash
# Server Port & Binding
PORT=8000
HOST=0.0.0.0
DEBUG=False

# Whisper ASR Model Size ('tiny', 'base', 'small', 'medium')
WHISPER_MODEL_SIZE=tiny

# Hugging Face Access Token (Optional: Required for gated AI4Bharat IndicTrans2 or IndicF5 models)
HF_TOKEN=

# Model Identifiers
NLLB_MODEL_NAME=facebook/nllb-200-distilled-600M
INDICTRANS2_MODEL_NAME=ai4bharat/indictrans2-en-indic-dist-200M
INDICF5_MODEL_NAME=ai4bharat/IndicF5

# Processing Limits
MAX_AUDIO_SIZE_BYTES=26214400      # 25 MB
MAX_AUDIO_DURATION_SEC=60.0        # 60 Seconds
SAMPLE_RATE=16000                  # Internal normalized rate
TTS_SAMPLE_RATE=24000              # Generated audio rate
```

---

## 3. Production Deployment

### Option A: Unified FastAPI Single-Process Deployment
The FastAPI application automatically mounts the production React build from `frontend/dist`.
```bash
# Step 1: Build Frontend
cd frontend
pnpm install
pnpm build
cd ..

# Step 2: Launch Production Uvicorn Server
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2
```
Access the application directly at `http://<SERVER_IP>:8000`.

### Option B: Two-Tier Development Server
For active frontend development:
1. Start FastAPI backend on port 8000:
   ```bash
   cd backend
   python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. Start Vite development server on port 5173:
   ```bash
   cd frontend
   pnpm dev
   ```
Vite will proxy API requests (`/api`, `/static`) to `localhost:8000`.

---

## 4. File Retention and Cleanup Policy

- **Uploads & Audio Buffers**: Ingested audio files and normalized intermediate stems are automatically purged upon job completion or cancellation.
- **Enrolled Voice References**: User reference profiles are strictly session-bound and can be purged immediately via the `DELETE /api/v1/jobs/{job_id}` endpoint.
- **Output Artifacts**: Synthesized WAV files and all-language ZIP archives are stored in `backend/output/` and can be configured with an automated cron or lifespan rotation.
