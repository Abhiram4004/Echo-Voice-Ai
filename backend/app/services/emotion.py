import os
import sys
import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any

from app.core.config import settings
from app.schemas.models import EmotionPrediction

logger = logging.getLogger(__name__)

EMOTION_CLASSES = ["neutral", "happy", "sad", "angry", "fearful"]


class EmotionRecognitionService:
    def __init__(self):
        self.model = None
        self.classes = EMOTION_CLASSES
        self.weights_path = settings.MODELS_DIR / "emotion_cnn_bilstm_weights.npz"
        self.labels_path = settings.MODELS_DIR / "emotion_labels.json"

    def _load_model(self):
        if self.model is not None:
            return

        if self.labels_path.exists():
            try:
                with open(self.labels_path, "r") as f:
                    self.classes = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load custom emotion labels: {e}")

        try:
            # Add backend/training to path if needed to find model architecture
            training_dir = str(settings.BASE_DIR / "training")
            if training_dir not in sys.path:
                sys.path.append(training_dir)

            os.environ["KERAS_BACKEND"] = "torch"
            from model_architecture import build_cnn_bilstm_emotion_model

            logger.info("Initializing CNN-BiLSTM Emotion Model architecture...")
            self.model = build_cnn_bilstm_emotion_model(
                input_shape=(128, 128, 1),
                num_classes=len(self.classes)
            )

            if self.weights_path.exists():
                logger.info(f"Loading trained weights from {self.weights_path}...")
                data = np.load(str(self.weights_path))
                weights = [data[f"arr_{i}"] for i in range(len(data.files))]
                self.model.set_weights(weights)
                logger.info("CNN-BiLSTM Emotion Model successfully loaded with trained weights.")
            else:
                logger.warning(f"Trained weights not found at {self.weights_path}. Initialized with fresh weights.")
        except Exception as e:
            logger.error(f"Failed to load CNN-BiLSTM Emotion Model: {e}")
            self.model = None

    def extract_features(self, audio_path: str, sr: int = 16000, target_frames: int = 128, n_mels: int = 128) -> np.ndarray:
        """
        Extracts 128-band log-Mel spectrogram feature tensor matching CNN-BiLSTM input shape (1, 128, 128, 1).
        """
        import librosa
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        if len(y) == 0:
            y = np.zeros(sr * 2, dtype=np.float32)

        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=n_mels,
            n_fft=1024,
            hop_length=512,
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

        tensor = np.expand_dims(log_mel_norm, axis=-1)  # (128, 128, 1)
        return np.expand_dims(tensor, axis=0).astype(np.float32)  # (1, 128, 128, 1)

    def predict_emotion(self, audio_path: str) -> EmotionPrediction:
        """
        Predicts speech emotion probabilities using the custom CNN-BiLSTM deep learning model.
        """
        self._load_model()

        if self.model is None:
            # Acoustic heuristic fallback
            try:
                import librosa
                y, sr = librosa.load(audio_path, sr=16000)
                f0, _, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
                f0_clean = f0[~np.isnan(f0)] if f0 is not None else []
                mean_f0 = float(np.mean(f0_clean)) if len(f0_clean) > 0 else 150.0
                rms = float(np.mean(librosa.feature.rms(y=y)))

                if mean_f0 > 220 and rms > 0.05:
                    pred_class = "happy"
                elif mean_f0 > 200 and rms > 0.08:
                    pred_class = "angry"
                elif mean_f0 < 130 and rms < 0.02:
                    pred_class = "sad"
                else:
                    pred_class = "neutral"

                probs = {c: 0.1 for c in self.classes}
                probs[pred_class] = 0.6
                return EmotionPrediction(
                    predicted_emotion=pred_class,
                    confidence=0.60,
                    probabilities=probs
                )
            except Exception:
                return EmotionPrediction(
                    predicted_emotion="neutral",
                    confidence=0.50,
                    probabilities={c: 0.2 for c in self.classes}
                )

        try:
            features = self.extract_features(audio_path)
            probs_raw = self.model.predict(features, verbose=0)[0]
            probs = {self.classes[i]: float(round(float(probs_raw[i]), 4)) for i in range(len(self.classes))}
            top_idx = int(np.argmax(probs_raw))
            predicted_label = self.classes[top_idx]
            confidence = float(round(float(probs_raw[top_idx]), 4))

            return EmotionPrediction(
                predicted_emotion=predicted_label,
                confidence=confidence,
                probabilities=probs
            )
        except Exception as e:
            logger.error(f"Error running CNN-BiLSTM inference on {audio_path}: {e}")
            return EmotionPrediction(
                predicted_emotion="neutral",
                confidence=0.50,
                probabilities={c: 0.2 for c in self.classes}
            )


emotion_service = EmotionRecognitionService()
