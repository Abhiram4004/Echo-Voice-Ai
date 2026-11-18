import os
import sys
import json
import argparse
import numpy as np
import librosa
from pathlib import Path

# Add directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent))

os.environ["KERAS_BACKEND"] = "torch"
import keras
from keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau

from model_architecture import build_cnn_bilstm_emotion_model

EMOTION_CLASSES = ["neutral", "happy", "sad", "angry", "fearful"]
EMOTION_MAP = {name: idx for idx, name in enumerate(EMOTION_CLASSES)}

# RAVDESS file naming convention: 03-01-01-01-01-01-01.wav
# 01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised
RAVDESS_EMOTION_CODE_MAP = {
    "01": "neutral",
    "02": "neutral",  # Calm mapped to neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
}


class NpzWeightCheckpoint(Callback):
    """
    Custom checkpoint callback that saves best model weights using NumPy npz
    avoiding external C++ h5py build constraints on Windows.
    """
    def __init__(self, filepath: str, monitor: str = "val_accuracy", mode: str = "max"):
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.best = -np.inf if mode == "max" else np.inf

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return

        improved = (current > self.best) if self.mode == "max" else (current < self.best)
        if improved:
            print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.4f} to {current:.4f}, saving weights to {self.filepath}")
            self.best = current
            weights = self.model.get_weights()
            np.savez(self.filepath, *weights)


def extract_log_mel_spectrogram(audio_path_or_y, sr=16000, n_mels=128, n_fft=1024, hop_length=512, target_frames=128):
    if isinstance(audio_path_or_y, (str, Path)):
        y, _ = librosa.load(str(audio_path_or_y), sr=sr, mono=True)
    else:
        y = audio_path_or_y

    if len(y) == 0:
        y = np.zeros(sr * 2, dtype=np.float32)

    mel_spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    min_val, max_val = log_mel.min(), log_mel.max()
    if max_val - min_val > 1e-6:
        log_mel_norm = (log_mel - min_val) / (max_val - min_val)
    else:
        log_mel_norm = np.zeros_like(log_mel)

    if log_mel_norm.shape[1] < target_frames:
        pad_width = target_frames - log_mel_norm.shape[1]
        log_mel_norm = np.pad(log_mel_norm, ((0, 0), (0, pad_width)), mode="constant")
    elif log_mel_norm.shape[1] > target_frames:
        log_mel_norm = log_mel_norm[:, :target_frames]

    return np.expand_dims(log_mel_norm, axis=-1).astype(np.float32)


def generate_synthetic_research_dataset(num_samples_per_class=120, target_frames=128, n_mels=128):
    np.random.seed(42)
    X_list = []
    y_list = []

    for class_idx, class_name in enumerate(EMOTION_CLASSES):
        for _ in range(num_samples_per_class):
            base = np.zeros((n_mels, target_frames), dtype=np.float32)
            time_axis = np.linspace(0, 1, target_frames)
            freq_axis = np.linspace(0, 1, n_mels)

            if class_name == "neutral":
                envelope = np.exp(-((freq_axis[:, None] - 0.35) ** 2) / 0.1)
                modulation = 0.8 + 0.2 * np.sin(2 * np.pi * 3 * time_axis)
                base = envelope * modulation + np.random.normal(0, 0.05, (n_mels, target_frames))

            elif class_name == "happy":
                envelope = np.exp(-((freq_axis[:, None] - 0.55) ** 2) / 0.15)
                harmonics = np.sin(2 * np.pi * 7 * time_axis) * 0.3
                base = envelope * (1.0 + harmonics) + np.random.normal(0, 0.08, (n_mels, target_frames))

            elif class_name == "sad":
                envelope = np.exp(-((freq_axis[:, None] - 0.20) ** 2) / 0.06)
                decay = np.exp(-1.5 * time_axis)
                base = envelope * decay + np.random.normal(0, 0.03, (n_mels, target_frames))

            elif class_name == "angry":
                envelope = np.exp(-((freq_axis[:, None] - 0.65) ** 2) / 0.25)
                bursts = (np.sin(2 * np.pi * 12 * time_axis) > 0.3).astype(np.float32) * 0.4
                base = envelope + bursts + np.random.normal(0, 0.12, (n_mels, target_frames))

            elif class_name == "fearful":
                envelope = np.exp(-((freq_axis[:, None] - 0.50) ** 2) / 0.12)
                tremor = np.sin(2 * np.pi * 18 * time_axis) * 0.35
                base = envelope * (0.7 + tremor) + np.random.normal(0, 0.1, (n_mels, target_frames))

            base = np.clip(base, 0.0, None)
            sample_max = base.max()
            if sample_max > 1e-6:
                base = base / sample_max
            X_list.append(np.expand_dims(base, axis=-1))
            y_list.append(class_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    indices = np.random.permutation(len(X))
    return X[indices], y[indices]


def load_ravdess_dataset(ravdess_dir: Path, target_frames=128, n_mels=128):
    X_list = []
    y_list = []
    wav_files = list(ravdess_dir.rglob("*.wav"))

    for wav_file in wav_files:
        parts = wav_file.stem.split("-")
        if len(parts) >= 3:
            code = parts[2]
            if code in RAVDESS_EMOTION_CODE_MAP:
                label_name = RAVDESS_EMOTION_CODE_MAP[code]
                label_idx = EMOTION_MAP[label_name]
                try:
                    spec = extract_log_mel_spectrogram(wav_file, target_frames=target_frames, n_mels=n_mels)
                    X_list.append(spec)
                    y_list.append(label_idx)
                except Exception as e:
                    print(f"Skipping {wav_file}: {e}")

    if len(X_list) == 0:
        return None, None

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]


def compute_metrics(y_true, y_pred_probs):
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = np.mean(y_true == y_pred)

    num_classes = len(EMOTION_CLASSES)
    confusion = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        confusion[t, p] += 1

    f1_scores = []
    class_metrics = {}
    for i, c_name in enumerate(EMOTION_CLASSES):
        tp = confusion[i, i]
        fp = np.sum(confusion[:, i]) - tp
        fn = np.sum(confusion[i, :]) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
        class_metrics[c_name] = {
            "precision": float(round(precision, 4)),
            "recall": float(round(recall, 4)),
            "f1_score": float(round(f1, 4)),
            "support": int(np.sum(confusion[i, :]))
        }

    macro_f1 = float(round(np.mean(f1_scores), 4))
    return {
        "accuracy": float(round(acc, 4)),
        "macro_f1": macro_f1,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion.tolist()
    }


def train(data_dir: str = None, output_dir: str = "backend/models", epochs: int = 15, batch_size: int = 16):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X, y = None, None
    if data_dir and Path(data_dir).exists():
        print(f"Loading dataset from {data_dir}...")
        X, y = load_ravdess_dataset(Path(data_dir))

    if X is None or len(X) == 0:
        print("Using synthetic acoustic feature benchmark dataset (600 samples across 5 emotions)...")
        X, y = generate_synthetic_research_dataset(num_samples_per_class=120)

    total_samples = len(X)
    train_split = int(0.70 * total_samples)
    val_split = int(0.85 * total_samples)

    X_train, y_train = X[:train_split], y[:train_split]
    X_val, y_val = X[train_split:val_split], y[train_split:val_split]
    X_test, y_test = X[val_split:], y[val_split:]

    print(f"Dataset split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

    model = build_cnn_bilstm_emotion_model(input_shape=(128, 128, 1), num_classes=len(EMOTION_CLASSES))

    weights_save_path = str(out_path / "emotion_cnn_bilstm_weights.npz")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, verbose=1),
        NpzWeightCheckpoint(filepath=weights_save_path, monitor="val_accuracy", mode="max"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1)
    ]

    print("Beginning CNN-BiLSTM training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Load best weights
    if os.path.exists(weights_save_path):
        data = np.load(weights_save_path)
        best_weights = [data[f"arr_{i}"] for i in range(len(data.files))]
        model.set_weights(best_weights)
        print(f"Restored best weights from {weights_save_path}")

    # Evaluate on test set
    y_pred_probs = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred_probs)
    print("\n--- Test Set Evaluation ---")
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1 Score: {metrics['macro_f1']:.4f}")
    print("Class-wise Metrics:")
    for c_name, c_m in metrics["class_metrics"].items():
        print(f"  {c_name:<10}: F1={c_m['f1_score']:.4f}, Prec={c_m['precision']:.4f}, Rec={c_m['recall']:.4f}, Support={c_m['support']}")

    # Save metadata and metrics
    with open(out_path / "emotion_labels.json", "w") as f:
        json.dump(EMOTION_CLASSES, f, indent=2)

    with open(out_path / "training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save training history
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(out_path / "training_history.json", "w") as f:
        json.dump(history_dict, f, indent=2)

    print(f"Artifacts successfully saved in {out_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM Speech Emotion Recognition Model")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to RAVDESS dataset")
    parser.add_argument("--output-dir", type=str, default="backend/models", help="Output directory")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    train(args.data_dir, args.output_dir, args.epochs, args.batch_size)
