# EchoVoice AI — Known Limitations & Research Boundaries

In accordance with academic rigor and engineering honesty, this document details the genuine technical boundaries, model constraints, and known limitations of **EchoVoice AI**.

---

## 1. Voice Identity & Timbre Preservation Boundaries

### 1.1 Cross-Language Phonetic & Timbral Shift
- **Limitation**: Translating speech from English to Indic languages (e.g., Telugu, Hindi) introduces radical phonetic differences: retroflex consonants ($/ʈ/, /ɖ/), aspirated plosives ($/tʰ/, /dʱ/), and distinct vowel formant structures not present in English.
- **Consequence**: Synthesized speech cannot and will not sound 100% identical to the source English speech. Timbre is preserved through fundamental pitch register matching ($F_0$), intonation span, speaking tempo, and vocal tract formants, rather than exact waveform duplication.
- **Evaluation Standard**: The system explicitly reports ECAPA-TDNN cosine similarity as an exploratory score and warns against treating it as a literal "voice identity percentage".

---

## 2. Model Gating & Network Dependencies

### 2.1 AI4Bharat IndicTrans2 & IndicF5 Hugging Face Gating
- **Limitation**: Both `ai4bharat/IndicF5` and `ai4bharat/indictrans2-en-indic-dist-200M` are **gated repositories** on Hugging Face that require users to accept access terms and provide an authorized `HF_TOKEN`.
- **Engineering Solution**: EchoVoice AI respects model access terms and does not attempt to bypass gating. When an unauthenticated environment is detected, the system automatically falls back to the open, ungated **Meta AI NLLB-200** model (using identical FLORES-200 language codes) and the **Acoustic-Conditioned Neural Engine**.

### 2.2 Network Dependency for TTS Vocoding
- **Limitation**: The neural acoustic synthesis engine requires an active network connection to Microsoft Edge Neural TTS services for rendering high-fidelity 24kHz waveforms. If deployed in an air-gapped environment without internet access, local neural TTS backends (such as Coqui TTS or open VITS models) must be pre-cached.

---

## 3. Deep Learning Emotion Recognition Scope

### 3.1 Synthesis Conditioning Decoupling
- **Limitation**: The custom CNN-BiLSTM deep learning model performs **emotion recognition** (analysis) on both source and synthesized speech.
- **Clarification**: Detecting emotion does **not** automatically mean the speech synthesis vocoder was conditioned to alter its emotional inflection to match. EchoVoice AI explicitly presents emotion analysis as an evaluation tool rather than fabricating claims of end-to-end emotional style transfer.

---

## 4. Hardware & Processing Latency

### 4.1 CPU vs. GPU Inference Time
- **Inference Time on CPU**: Transcribing a 6-second utterance with Whisper, translating into 4 languages, and synthesizing 4 audio files takes approximately 60–90 seconds on a standard modern CPU.
- **Inference Time on CUDA GPU**: With a CUDA-enabled GPU (e.g. RTX 3050 with 4GB VRAM), total inference is accelerated to 10–20 seconds.
