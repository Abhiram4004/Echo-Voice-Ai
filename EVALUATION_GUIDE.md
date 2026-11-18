# EchoVoice AI — Evaluation Guide & Academic Metrics

This document defines the quantitative metrics, human listening protocols, and cross-lingual interpretation caveats employed by **EchoVoice AI**.

---

## 1. Automated Research Metrics

### 1.1 Speaker Similarity Evaluation
- **Model**: SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) trained on VoxCeleb1 and VoxCeleb2.
- **Embedding Space**: 192-dimensional bottleneck vector $\mathbf{e} \in \mathbb{R}^{192}$.
- **Metric**: Cosine Similarity between reference embedding $\mathbf{e}_{\text{ref}}$ and synthesized embedding $\mathbf{e}_{\text{synth}}$:
  $$\text{Cosine Similarity} = \frac{\mathbf{e}_{\text{ref}} \cdot \mathbf{e}_{\text{synth}}}{\|\mathbf{e}_{\text{ref}}\|_2 \|\mathbf{e}_{\text{synth}}\|_2}$$

> [!IMPORTANT]
> **Academic Integrity & Cross-Language Domain Caveat**:
> Cross-lingual speaker embeddings reflect phonetic distribution shifts between source English and target Indic languages (vowel inventories, retroflex consonants, dental stops) in addition to speaker vocal tract acoustics. Therefore, similarity values are exploratory indicators and must **never** be fabricated or claimed as literal "voice percentage matches".

---

### 1.2 Prosodic Analysis Metrics
Extracted using `librosa.pyin` and energy contour tracking:
1. **Fundamental Pitch ($F_0$) Mean & Standard Deviation**: Measured in Hertz (Hz). Quantifies register matching and intonation variability.
2. **Dynamic Pitch Range ($F_{0, \min}$ to $F_{0, \max}$)**: Detects pitch register compression or exaggeration.
3. **RMS Energy**: Root Mean Square energy tracking dynamic envelope.
4. **Speaking Rate**: Estimated syllables per second based on spectral flux and onset peaks.
5. **Pause Duration Ratio**: Ratio of unvoiced silence intervals ($>300\text{ ms}$) to total utterance duration.

---

### 1.3 Machine Translation Quality Metrics
- **chrF / chrF++**: Character n-gram F-score evaluating morphology preservation in Indic scripts.
- **BLEU / spBLEU**: SacreBLEU on tokenized Indic corpora.

---

## 2. Human Evaluation Protocol (MOS Listening Tests)

In speech translation research, subjective listening evaluations provide ground truth. We recommend 5-point Mean Opinion Score (MOS) protocols across 4 axes:

| Score | Intelligibility | Voice Similarity | Naturalness | Emotion Retention |
| :---: | :--- | :--- | :--- | :--- |
| **5** | Perfectly clear and natural | Indistinguishable from original speaker | Native fluency, no synthetic artifacts | Identical emotional intent conveyed |
| **4** | Clear, fully understandable | Very similar to original speaker | Highly natural, minor synthetic artifacts | Same emotional category, minor nuance difference |
| **3** | Understandable with attention | Moderately similar | Noticeable synthetic character | Recognizable emotion, slightly subdued |
| **2** | Difficult to understand | Poor resemblance | Robotic, grating, or distorted | Misaligned emotional tone |
| **1** | Incomprehensible | Unrelated synthetic narrator | Unintelligible or heavily distorted | Completely incongruent or absent emotion |
