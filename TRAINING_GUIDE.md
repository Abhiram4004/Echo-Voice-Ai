# EchoVoice AI — Training Guide: CNN-BiLSTM Emotion Recognition

This guide details instructions for training, fine-tuning, and evaluating the custom CNN-BiLSTM deep learning model.

---

## 1. Quick Training Execution

### Standard Training (Acoustic Benchmark)
```bash
# Navigate to workspace root
cd Echovoice

# Run training with default parameters (15 epochs, batch size 16)
.venv\Scripts\python backend/training/train_emotion_model.py --epochs 15 --batch-size 16
```

### Training with RAVDESS Dataset
If you have downloaded the RAVDESS audio dataset:
```bash
# Place unzipped RAVDESS actor folders into data/ravdess/
.venv\Scripts\python backend/training/train_emotion_model.py \
    --data-dir data/ravdess \
    --output-dir backend/models \
    --epochs 25 \
    --batch-size 16
```

---

## 2. Training Hyperparameters

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| **Backend** | PyTorch (`KERAS_BACKEND=torch`) | Multi-backend Keras 3 engine |
| **Input Shape** | $(128, 128, 1)$ | 128 Mel bands $\times$ 128 temporal frames $\times$ 1 channel |
| **Optimizer** | Adam | Adaptive moment estimation |
| **Initial Learning Rate**| $1 \times 10^{-3}$ | Standard Adam baseline |
| **Loss Function** | `sparse_categorical_crossentropy` | Multiclass cross-entropy |
| **Batch Size** | 16 | Suitable for 4GB VRAM and CPU |
| **Early Stopping** | `patience=5` | Monitors validation loss to prevent overfitting |
| **LR Scheduler** | `ReduceLROnPlateau` | Factor 0.5, patience 3, min LR $10^{-5}$ |

---

## 3. Generated Artifacts

Upon completion of training, the following artifacts are produced in `backend/models/`:

1. `emotion_cnn_bilstm_weights.npz`: Complete trained weight arrays for all 32 layers.
2. `emotion_labels.json`: Ordered list of the 5 emotion class names (`neutral`, `happy`, `sad`, `angry`, `fearful`).
3. `training_metrics.json`: Test set evaluation summary containing:
   - Overall Accuracy
   - Macro-averaged F1 Score
   - Per-class Precision, Recall, F1, and Support
   - $5 \times 5$ Confusion Matrix
4. `training_history.json`: Epoch-by-epoch loss, accuracy, validation loss, validation accuracy, and learning rate.
