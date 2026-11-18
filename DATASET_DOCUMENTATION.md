# EchoVoice AI — Dataset Documentation

This document describes the datasets supported by EchoVoice AI for training the deep learning emotion recognition component, training/evaluation benchmarks, and ethical guidelines.

---

## 1. Supported Emotion Datasets

### 1.1 RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
- **Official Citation**: Livingstone SR, Russo FA (2018) *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE 13(5): e0196391.
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).
- **Structure**: 24 professional actors (12 female, 12 male) vocalizing two lexically-matched statements in North American English.
- **File Naming Protocol**: `03-01-XX-YY-ZZ-AA-BB.wav`
  - Identifier 3 (`XX`): Emotion category
    - `01` = Neutral
    - `02` = Calm (mapped to Neutral in 5-class scheme)
    - `03` = Happy
    - `04` = Sad
    - `05` = Angry
    - `06` = Fearful
    - `07` = Disgust
    - `08` = Surprised
  - Identifier 7 (`BB`): Actor ID (01 to 24). Odd numbers are male, even are female.

### 1.2 Synthetic Research Benchmark Dataset
To guarantee immediate, reproducible training and validation without demanding multi-gigabyte external downloads, `train_emotion_model.py` provides an acoustic feature synthesis generator modeling the spectral profiles of the 5 target emotions:
- **Neutral**: Symmetric spectral tilt, moderate frequency variance, steady decay.
- **Happy**: High spectral flux, dynamic pitch contours, elevated energy in upper formants.
- **Sad**: Attenuated high-frequency bands, low RMS energy, slower phrase decay.
- **Angry**: High-intensity upper harmonics, sharp attack transients, expanded dynamic range.
- **Fearful**: Rapid pitch tremor (jitter), elevated high-frequency modulation, low stability.

---

## 2. Preprocessing & Data Splits

### 2.1 Feature Pipeline
1. Resampling to $16,000\text{ Hz}$ mono.
2. Short-Time Fourier Transform with $N=1024$, hop length $H=512$, Hann window.
3. 128 Mel frequency filterbanks between $0\text{ Hz}$ and $8000\text{ Hz}$.
4. Power-to-decibel conversion ($10 \log_{10}(P / P_{\max})$).
5. Dynamic range min-max normalization to $[0, 1]$.
6. Temporal padding/truncation to fixed dimension $T = 128$ frames.

### 2.2 Partitioning Protocol
- **Training Set**: 70% of dataset
- **Validation Set**: 15% of dataset
- **Test Set**: 15% of dataset
- **Speaker Independence**: When training on multi-actor corpora (e.g., RAVDESS), actors 01-18 are allocated to training, 19-21 to validation, and 22-24 to testing to prevent identity leakage across splits.
