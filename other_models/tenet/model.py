"""
TENet-6-Narrow baseline for keyword spotting.
Multi-kernel training (MTConv) fused into a single 9-tap depthwise kernel at inference.
Input features: MFCC (98 frames × 40 coefficients).
Dataset: Google Speech Commands V2.
Reference: Li et al., "TENet: Temporal Squeeze-and-Excitation Network for KWS"
"""
import os
import glob
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from preprocessing import get_datasets as _get_datasets

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed=55):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()
    print(f"[TENet] Seed set to {seed}")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE   = 16000
FRAME_LEN     = 480
FRAME_STEP    = 160
FFT_LEN       = 512
N_MFCC        = 40
N_FRAMES      = 98
NUM_SPEC_BINS = FFT_LEN // 2 + 1

INPUT_SHAPE = (N_FRAMES, N_MFCC)
NUM_CLASSES = 12
BATCH_SIZE  = 100

SPLIT_ROOT   = "./data_split_v2"
BG_NOISE_DIR = "./archive_v2/_background_noise_"
DATA_ROOT    = "./archive_v2"

LABEL_MAP = {
    "down": 0, "go": 1, "left": 2, "no": 3, "off": 4,
    "on": 5, "right": 6, "stop": 7, "up": 8, "yes": 9,
    "_unknown_": 10, "_silence_": 11,
}

EPOCHS          = 142
LR_INIT         = 0.01
WEIGHT_DECAY    = 4e-5
LABEL_SMOOTHING = 0.1

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def extract_features(audio):
    """Raw waveform (16000,) → MFCC feature map (98, 40)."""
    stft = tf.signal.stft(audio, frame_length=FRAME_LEN,
                          frame_step=FRAME_STEP, fft_length=FFT_LEN)
    mel_w = tf.signal.linear_to_mel_weight_matrix(
        N_MFCC, NUM_SPEC_BINS, SAMPLE_RATE, 20.0, 7600.0)
    log_mel = tf.math.log(tf.tensordot(tf.abs(stft), mel_w, 1) + 1e-6)
    return tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[:N_FRAMES, :]


def preprocess_for_eval(filepath, noise_type=None, snr_db=None, bg_injector=None):
    """Load → Pad → Noise → MFCC. Returns (1, 98, 40) float32."""
    audio, _ = tf.audio.decode_wav(tf.io.read_file(filepath), desired_channels=1)
    audio = tf.squeeze(audio, axis=-1)
    audio = tf.pad(audio, [[0, tf.maximum(0, SAMPLE_RATE - tf.shape(audio)[0])]])[:SAMPLE_RATE]
    return extract_for_eval(audio, noise_type, snr_db, bg_injector)


def extract_for_eval(audio, noise_type=None, snr_db=None, bg_injector=None):
    """Noise → MFCC from a pre-loaded audio tensor. Returns (1, 98, 40) float32."""
    if noise_type is not None and snr_db is not None:
        from noise_utils import add_noise_at_snr
        audio = add_noise_at_snr(audio, noise_type, snr_db, bg_injector)
    return tf.ensure_shape(tf.expand_dims(extract_features(audio), 0), (1,) + INPUT_SHAPE)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def get_datasets(ram=False, seed=None):
    return _get_datasets(
        feature_fn=extract_features,
        input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES,
        batch_size=BATCH_SIZE,
        noise_dir=BG_NOISE_DIR,
        split_root=SPLIT_ROOT,
        ram=ram,
        seed=seed,
    )

# ---------------------------------------------------------------------------
# Architecture: MTConv blocks (training) → single DW kernel (inference)
# ---------------------------------------------------------------------------
def _mt_conv_1d(x, block_id, stride=1):
    """Multi-kernel depthwise conv: parallel 3/5/7/9-tap branches, summed."""
    branches = []
    for k in [3, 5, 7, 9]:
        b = layers.DepthwiseConv1D(
            k, strides=stride, padding="same", use_bias=False,
            name=f"b{block_id}_dw_{k}"
        )(x)
        b = layers.BatchNormalization(name=f"b{block_id}_bn_{k}")(b)
        branches.append(b)
    return layers.Add(name=f"b{block_id}_mtconv")(branches)


def _ibb_block(x, expansion, out_ch, stride, block_id, is_training):
    """Inverted Bottleneck Block. Uses MTConv during training, single DW at inference."""
    in_ch = x.shape[-1]
    expanded = in_ch * expansion
    shortcut = x

    x = layers.Conv1D(expanded, 1, padding="same", use_bias=False,
                       name=f"b{block_id}_expand")(x)
    x = layers.BatchNormalization(name=f"b{block_id}_expand_bn")(x)
    x = layers.Activation("relu")(x)

    if is_training:
        x = _mt_conv_1d(x, block_id, stride=stride)
    else:
        x = layers.DepthwiseConv1D(9, strides=stride, padding="same", use_bias=False,
                                    name=f"b{block_id}_dw")(x)
        x = layers.BatchNormalization(name=f"b{block_id}_bn_dw")(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv1D(out_ch, 1, padding="same", use_bias=False,
                       name=f"b{block_id}_project")(x)
    x = layers.BatchNormalization(name=f"b{block_id}_project_bn")(x)

    if stride == 1 and in_ch == out_ch:
        return layers.Add(name=f"b{block_id}_add")([shortcut, x])
    else:
        shortcut = layers.Conv1D(out_ch, 1, strides=stride, padding="same",
                                  use_bias=False, name=f"b{block_id}_shortcut")(shortcut)
        shortcut = layers.BatchNormalization(name=f"b{block_id}_shortcut_bn")(shortcut)
        return layers.Add(name=f"b{block_id}_add")([shortcut, x])


def build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, is_training=True):
    """
    is_training=True  → MTConv (parallel multi-kernel branches).
    is_training=False → Single 9-tap DW conv (fused, for inference/quantization).
    """
    inp = layers.Input(shape=input_shape, name="input")
    x = layers.Conv1D(16, 3, padding="same", use_bias=False, name="entry_conv")(inp)
    x = layers.BatchNormalization(name="entry_bn")(x)
    x = layers.Activation("relu")(x)

    for i, stride in enumerate([2, 1, 2, 1, 2, 1], start=1):
        x = _ibb_block(x, expansion=3, out_ch=16, stride=stride,
                        block_id=i, is_training=is_training)

    x = layers.GlobalAveragePooling1D()(x)
    out = layers.Dense(num_classes, activation="softmax", name="output")(x)
    return models.Model(inp, out, name="TENet6_Narrow")

# ---------------------------------------------------------------------------
# Weight fusion: MTConv (training) → single 9-tap DW (inference)
# ---------------------------------------------------------------------------
def fuse_weights(train_model, inf_model):
    for name in ["entry_conv", "entry_bn", "output"]:
        inf_model.get_layer(name).set_weights(train_model.get_layer(name).get_weights())

    for i in range(1, 7):
        expanded_ch = train_model.get_layer(f"b{i}_dw_3").get_weights()[0].shape[1]
        fused_w = np.zeros((9, expanded_ch, 1), dtype=np.float32)
        fused_b = np.zeros(expanded_ch, dtype=np.float32)

        for k in [3, 5, 7, 9]:
            w = train_model.get_layer(f"b{i}_dw_{k}").get_weights()[0]
            gamma, beta, mean, var = train_model.get_layer(f"b{i}_bn_{k}").get_weights()
            scale = gamma / np.sqrt(var + 1e-3)
            fused_w[(9 - k) // 2:(9 - k) // 2 + k, :, :] += w * scale.reshape(1, -1, 1)
            fused_b += beta - mean * scale

        inf_model.get_layer(f"b{i}_dw").set_weights([fused_w])
        inf_model.get_layer(f"b{i}_bn_dw").set_weights([
            np.ones(expanded_ch, dtype=np.float32), fused_b,
            np.zeros(expanded_ch, dtype=np.float32), np.ones(expanded_ch, dtype=np.float32),
        ])
        for suffix in ["expand", "expand_bn", "project", "project_bn"]:
            inf_model.get_layer(f"b{i}_{suffix}").set_weights(
                train_model.get_layer(f"b{i}_{suffix}").get_weights())
        if i in [1, 3, 5]:
            for suffix in ["shortcut", "shortcut_bn"]:
                inf_model.get_layer(f"b{i}_{suffix}").set_weights(
                    train_model.get_layer(f"b{i}_{suffix}").get_weights())

    return inf_model

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(keras_path="checkpoints/tenet_fused.keras", seed=None, ram=False):
    """Train TENet-6-Narrow (MTConv), fuse weights, save fused model. Returns (model, acc)."""
    if seed is not None:
        set_seed(seed)
    os.makedirs(os.path.dirname(keras_path) or ".", exist_ok=True)

    if not os.path.isdir(SPLIT_ROOT):
        from data.prepare_dataset import prepare
        prepare(source_dir=DATA_ROOT, target_dir=SPLIT_ROOT)

    train_ds, val_ds, test_ds = get_datasets(ram=ram, seed=seed)
    train_model = build_model(is_training=True)
    train_model.summary()

    train_steps = sum(1 for _ in train_ds)
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_INIT,
        decay_steps=train_steps * EPOCHS,
        alpha=0.0,
    )
    train_model.compile(
        optimizer=tf.keras.optimizers.AdamW(lr_schedule, weight_decay=WEIGHT_DECAY),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )

    train_ckpt = keras_path.replace(".keras", "_train_ckpt.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            train_ckpt, monitor="val_accuracy", save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1),
    ]

    print("\n[TENet] Starting training (MTConv mode)...")
    train_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

    print("\n[TENet] Fusing MTConv weights into inference model...")
    inf_model = build_model(is_training=False)
    inf_model = fuse_weights(train_model, inf_model)
    inf_model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    loss, acc = inf_model.evaluate(test_ds)
    print(f"\n[TENet] Fused model test accuracy: {acc * 100:.2f}%")
    inf_model.save(keras_path)
    print(f"[TENet] Saved → {keras_path}")
    return inf_model, acc



if __name__ == "__main__":
    train()
