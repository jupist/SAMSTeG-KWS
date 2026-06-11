"""
CRNN-S baseline for keyword spotting.
Architecture: 1 Conv2D stem (VALID) → reshape → 2× GRU → FC(84) → Dense.
model_size_info: [48, 10, 4, 2, 2, 2, 60, 84]
Input features: MFCC (49 frames × 10 coefficients × 1 channel).
Reference: Zhang et al., "Hello Edge: Keyword Spotting on Microcontrollers"
           https://arxiv.org/abs/1703.05390
"""
import os
import glob
import math
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import models as km

from preprocessing import get_datasets as _get_datasets

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE     = 16000
WINDOW_MS       = 40
STRIDE_MS       = 20
FFT_LEN         = 512
N_MEL           = 40
N_DCT           = 10
N_FRAMES        = 49

FRAME_LEN       = int(SAMPLE_RATE * WINDOW_MS / 1000)   # 640
FRAME_STEP      = int(SAMPLE_RATE * STRIDE_MS / 1000)   # 320
NUM_SPEC_BINS   = FFT_LEN // 2 + 1                       # 257

FEAT_SHAPE      = (N_FRAMES, N_DCT)     # (49, 10) — what feature_fn returns / model Input
INPUT_SHAPE     = (N_FRAMES, N_DCT, 1)  # (49, 10, 1) — internal shape after Reshape
NUM_CLASSES     = 12

SPLIT_ROOT      = "./data_split_v2"
BG_NOISE_DIR    = "./archive_v2/_background_noise_"

BATCH_SIZE      = 100
EPOCHS          = 120
# LR schedule matches ARM reference: 10k steps at 0.0005, 10k at 0.0001, 10k at 0.00002
# With ~300 steps/epoch → ~33 epochs per phase → ~100 epochs total
LR_PHASE_STEPS  = 10000
LR_VALUES       = [0.0005, 0.0001, 0.00002]

MODEL_SIZE_INFO = [48, 10, 4, 2, 2, 2, 60, 84]

LABEL_MAP = {
    "down": 0, "go": 1, "left": 2, "no": 3, "off": 4,
    "on": 5, "right": 6, "stop": 7, "up": 8, "yes": 9,
    "_unknown_": 10, "_silence_": 11,
}

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def extract_mfcc(audio):
    """Raw waveform (16000,) → MFCC (49, 10)."""
    stft = tf.signal.stft(audio, frame_length=FRAME_LEN,
                          frame_step=FRAME_STEP, fft_length=FFT_LEN)
    mel_w = tf.signal.linear_to_mel_weight_matrix(
        N_MEL, NUM_SPEC_BINS, SAMPLE_RATE, 20.0, 4000.0)
    log_mel = tf.math.log(tf.matmul(tf.abs(stft), mel_w) + 1e-6)
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :N_DCT]
    return mfccs[:N_FRAMES, :]


def preprocess_for_eval(filepath, noise_type=None, snr_db=None, bg_injector=None):
    """Load → Pad → Noise → MFCC. Returns (1, 49, 10) float32."""
    audio, _ = tf.audio.decode_wav(tf.io.read_file(filepath), desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    audio = tf.pad(audio, [[0, tf.maximum(0, SAMPLE_RATE - tf.shape(audio)[0])]])[:SAMPLE_RATE]
    return extract_for_eval(audio, noise_type, snr_db, bg_injector)


def extract_for_eval(audio, noise_type=None, snr_db=None, bg_injector=None):
    """Noise → MFCC from a pre-loaded audio tensor. Returns (1, 49, 10) float32."""
    if noise_type is not None and snr_db is not None:
        from noise_utils import add_noise_at_snr
        audio = add_noise_at_snr(audio, noise_type, snr_db, bg_injector)
    return tf.ensure_shape(
        tf.expand_dims(extract_mfcc(audio), 0), (1,) + FEAT_SHAPE
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def get_datasets(ram=False, seed=None):
    return _get_datasets(
        feature_fn=extract_mfcc,
        input_shape=FEAT_SHAPE,
        num_classes=NUM_CLASSES,
        batch_size=BATCH_SIZE,
        noise_dir=BG_NOISE_DIR,
        split_root=SPLIT_ROOT,
        ram=ram,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(input_shape=FEAT_SHAPE, num_classes=NUM_CLASSES,
                model_size_info=None):
    """CRNN-S: Conv2D (VALID) → reshape → 2× GRU → FC(84) → Dropout → Dense."""
    if model_size_info is None:
        model_size_info = MODEL_SIZE_INFO

    filters   = model_size_info[0]
    fh, fw    = model_size_info[1], model_size_info[2]
    sy, sx    = model_size_info[3], model_size_info[4]
    n_rnn     = model_size_info[5]
    rnn_units = model_size_info[6]
    fc_units  = model_size_info[7]

    t_out = math.floor((input_shape[0] - fh + sy) / sy)
    f_out = math.floor((input_shape[1] - fw + sx) / sx)

    inp = tf.keras.Input(shape=input_shape, name="input")
    x = tf.keras.layers.Reshape(INPUT_SHAPE)(inp)  # (49, 10) → (49, 10, 1)

    x = tf.keras.layers.Conv2D(
        filters, (fh, fw), strides=(sy, sx), padding="valid",
        use_bias=True, activation="relu",
    )(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Reshape((t_out, f_out * filters))(x)

    for i in range(n_rnn):
        cell = tf.keras.layers.GRUCell(rnn_units)
        x = tf.keras.layers.RNN(cell, return_sequences=(i < n_rnn - 1), unroll=True)(x)

    x = tf.keras.layers.Dense(fc_units, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inp, out, name="CRNN_S")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(keras_path="checkpoints/crnn_s_final.keras", seed=None, ram=False):
    """Train CRNN-S on GSC-V2. Returns (model, test_accuracy)."""
    if seed is not None:
        import random as _random
        _random.seed(seed)
        np.random.seed(seed)
        tf.random.set_seed(seed)

    os.makedirs(os.path.dirname(keras_path) or ".", exist_ok=True)

    train_ds, val_ds, test_ds = get_datasets(ram=ram, seed=seed)

    model = build_model()
    model.summary()

    train_steps = sum(1 for _ in train_ds)
    # Match ARM reference: 3 phases of 10k steps each at decreasing LRs
    b1 = LR_PHASE_STEPS
    b2 = LR_PHASE_STEPS * 2
    lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
        boundaries=[b1, b2], values=LR_VALUES,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            keras_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20, restore_best_weights=True, verbose=1),
    ]

    print("\n[CRNN-S] Starting training...")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    loss, acc = model.evaluate(test_ds)
    print(f"\n[CRNN-S] Test accuracy: {acc * 100:.2f}%")

    best = km.load_model(keras_path)
    loss, acc = best.evaluate(test_ds)
    print(f"[CRNN-S] Best checkpoint test accuracy: {acc * 100:.2f}%")
    return best, acc



if __name__ == "__main__":
    train()
