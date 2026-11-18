import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
from keras import layers


def build_cnn_bilstm_emotion_model(input_shape=(128, 128, 1), num_classes=5) -> keras.Model:
    """
    Builds an academic research-grade CNN-BiLSTM Deep Learning architecture
    for speech emotion recognition from log-Mel spectrograms.
    
    Architecture:
    1. Input: (n_mels, time_frames, 1) e.g., (128, 128, 1)
    2. 2D Convolutional Blocks: Extract spectral-spatial acoustic patterns
       - Conv2D + BatchNorm + ReLU + MaxPooling2D + Dropout
    3. Temporal Reshape: Collapses frequency and channel axes into a time sequence
       preserving temporal order across frames.
    4. Bidirectional LSTM: Captures forward and backward temporal prosodic dependencies
       across emotional utterance transitions.
    5. Dense Classification Head: Fully connected layers with dropout and softmax.
    """
    inputs = layers.Input(shape=input_shape, name="log_mel_input")
    
    # --- Convolutional Block 1 ---
    x = layers.Conv2D(32, (3, 3), padding="same", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)  # (64, 64, 32)
    x = layers.Dropout(0.2, name="drop1")(x)
    
    # --- Convolutional Block 2 ---
    x = layers.Conv2D(64, (3, 3), padding="same", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)  # (32, 32, 64)
    x = layers.Dropout(0.2, name="drop2")(x)
    
    # --- Convolutional Block 3 ---
    x = layers.Conv2D(128, (3, 3), padding="same", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)  # (16, 16, 128)
    x = layers.Dropout(0.2, name="drop3")(x)
    
    # --- Temporal Reshape ---
    # Shape is (batch, 16, 16, 128): 16 time frames, 16 frequency bands, 128 channels
    # Reshape into sequence of length 16 with 16*128 = 2048 feature dimension
    x = layers.Reshape((16, 16 * 128), name="temporal_sequence_reshape")(x)
    
    # --- Bidirectional LSTM ---
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False),
        name="bilstm_temporal"
    )(x)
    x = layers.Dropout(0.3, name="drop_lstm")(x)
    
    # --- Dense Classification Head ---
    x = layers.Dense(64, activation="relu", name="dense_fc1")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Dropout(0.3, name="drop_fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion_softmax")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_BiLSTM_Speech_Emotion")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
