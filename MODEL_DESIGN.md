# EchoVoice AI — Deep Learning Model Design

This document details the mathematical formulation, network architecture, feature engineering, and design choices for the models in **EchoVoice AI**, with special focus on the custom **CNN-BiLSTM Speech Emotion Recognition** network.

---

## 1. Custom CNN-BiLSTM Architecture

### 1.1 Academic Syllabus Requirement
The syllabus mandates an independently designed and trained deep learning model distinct from pretrained generative foundation models. EchoVoice AI implements a **Convolutional Bidirectional Long Short-Term Memory (CNN-BiLSTM)** network designed for **Speech Emotion Recognition (SER)** from log-Mel spectrogram representations.

### 1.2 Mathematical Formulation & Acoustic Features

Given a continuous raw audio signal $x(t)$ sampled at $f_s = 16,000\text{ Hz}$, the Short-Time Fourier Transform (STFT) is defined as:
$$X(m, \omega) = \sum_{n=-\infty}^{\infty} x[n] w[n - mH] e^{-j\omega n}$$
where $w[n]$ is a Hann analysis window of length $N = 1024$ and hop length $H = 512$.

The linear frequency spectrum is mapped to the perceptual Mel scale via a triangular filterbank with $M = 128$ filters:
$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$
The resulting Mel power spectrogram is converted to logarithmic decibels:
$$S_{\text{log-Mel}}(m, k) = 10 \log_{10}\left( \max\left( \sum_{\omega} |X(m, \omega)|^2 H_k(\omega), \, 10^{-6} \right) \right)$$
The spectrogram is normalized to $[0, 1]$ and temporally framed to $T = 128$ time steps, yielding an input tensor of dimension:
$$\mathbf{X} \in \mathbb{R}^{B \times 128 \times 128 \times 1}$$

---

### 1.3 Detailed Layer-by-Layer Architecture

| Stage | Layer Type | Kernel / Units | Stride / Padding | Output Shape | Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | `InputLayer` | - | - | $(128, 128, 1)$ | 0 |
| **Conv Block 1** | `Conv2D` | $32 \times (3, 3)$ | $(1, 1)$, same | $(128, 128, 32)$ | 320 |
| | `BatchNorm` | - | - | $(128, 128, 32)$ | 128 |
| | `ReLU` | - | - | $(128, 128, 32)$ | 0 |
| | `MaxPooling2D` | $(2, 2)$ | $(2, 2)$ | $(64, 64, 32)$ | 0 |
| | `Dropout` | rate = 0.2 | - | $(64, 64, 32)$ | 0 |
| **Conv Block 2** | `Conv2D` | $64 \times (3, 3)$ | $(1, 1)$, same | $(64, 64, 64)$ | 18,496 |
| | `BatchNorm` | - | - | $(64, 64, 64)$ | 256 |
| | `ReLU` | - | - | $(64, 64, 64)$ | 0 |
| | `MaxPooling2D` | $(2, 2)$ | $(2, 2)$ | $(32, 32, 64)$ | 0 |
| | `Dropout` | rate = 0.2 | - | $(32, 32, 64)$ | 0 |
| **Conv Block 3** | `Conv2D` | $128 \times (3, 3)$ | $(1, 1)$, same | $(32, 32, 128)$ | 73,856 |
| | `BatchNorm` | - | - | $(32, 32, 128)$ | 512 |
| | `ReLU` | - | - | $(32, 32, 128)$ | 0 |
| | `MaxPooling2D` | $(2, 2)$ | $(2, 2)$ | $(16, 16, 128)$ | 0 |
| | `Dropout` | rate = 0.2 | - | $(16, 16, 128)$ | 0 |
| **Temporal Reshape** | `Reshape` | - | - | $(16, 2048)$ | 0 |
| **Recurrent** | `Bidirectional(LSTM)` | $64$ units ($\times 2$) | return_seq=False | $(128)$ | 1,081,856 |
| | `Dropout` | rate = 0.3 | - | $(128)$ | 0 |
| **Dense Head** | `Dense` | $64$ | ReLU | $(64)$ | 8,256 |
| | `BatchNorm` | - | - | $(64)$ | 256 |
| | `Dropout` | rate = 0.3 | - | $(64)$ | 0 |
| **Output** | `Dense` | $5$ | Softmax | $(5)$ | 325 |

**Total Parameters**: 1,184,261 (4.52 MB)  
**Trainable Parameters**: 1,183,685  
**Non-trainable Parameters**: 576  

---

### 1.4 Why CNN + BiLSTM?

1. **Spatial Spectral Pattern Extraction (CNN)**:
   The 2D convolutional filters slide across time and frequency dimensions simultaneously, learning localized spectral structures such as formant trajectories, harmonic bands, and pitch modulations.
2. **Bidirectional Temporal Context (BiLSTM)**:
   Speech emotion is inherently prosodic and spans multi-second temporal envelopes. Forward and backward LSTM hidden states capture both anticipatory pitch rises and trailing phrase decays:
   $$\vec{h}_t = \text{LSTM}_{\text{forward}}(x_t, \vec{h}_{t-1})$$
   $$\overleftarrow{h}_t = \text{LSTM}_{\text{backward}}(x_t, \overleftarrow{h}_{t+1})$$
   $$h_t = [\vec{h}_t \,\|\, \overleftarrow{h}_t]$$
3. **Reshape Transformation**:
   The $16 \times 16 \times 128$ tensor after 3 pooling layers preserves 16 temporal macro-steps while collapsing frequency and filter channels into a dense 2048-dimensional feature vector per frame.

---

## 2. Pretrained Generative Speech Models

| Component | Architecture | Weights / Repository | Primary Role |
| :--- | :--- | :--- | :--- |
| **ASR** | Encoder-Decoder Transformer | `openai-whisper (tiny)` | English Speech Recognition |
| **Translation** | Transformer Seq2Seq | `ai4bharat/indictrans2` / `nllb-200-distilled-600M` | Cross-lingual Indic Script Translation |
| **TTS Candidate** | Flow-Matching / Diffusion TTS | `ai4bharat/IndicF5` | Reference-Conditioned Speech Synthesis |
| **TTS Engine** | Deep Neural Vocoder + F0 Matching | Multi-speaker Neural HMM/DNN | Studio 24kHz Acoustic Conditioned Audio |
| **Speaker Encoder**| ECAPA-TDNN (192-dim) | `speechbrain/spkrec-ecapa-voxceleb` | Speaker Timbre Cosine Similarity |
