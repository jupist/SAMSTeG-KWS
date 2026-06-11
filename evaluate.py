"""
Noise robustness evaluation for float32 Keras models.
Tests clean accuracy and SNR-sweep across Gaussian / Pink / Blue / Background noise.

Usage:
    python evaluate.py --model dscnn --keras checkpoints/dscnn_run1.keras
    python evaluate.py --model tenet --keras checkpoints/tenet_run1_fused.keras
"""
import os
import glob
import sys
import argparse
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from noise_utils import BackgroundNoiseInjector

TEST_DIR     = "./data_split_v2/test"
BG_NOISE_DIR = "./archive_v2/_background_noise_"

LABEL_MAP = {
    "down": 0, "go": 1, "left": 2, "no": 3, "off": 4,
    "on": 5, "right": 6, "stop": 7, "up": 8, "yes": 9,
    "_unknown_": 10, "_silence_": 11,
}

SNR_LEVELS = [20.0, 10.0, 5.0, 0.0]

NOISE_SCENARIOS = [
    ("Clean",      None),
    ("Gaussian",   "gaussian"),
    ("Pink",       "pink"),
    ("Blue",       "blue"),
    ("Background", "background"),
]

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def get_test_paths(test_dir=None):
    """Returns (paths, integer_labels) from data_split/test/."""
    test_dir = test_dir or TEST_DIR
    paths, labels = [], []
    for name, idx in LABEL_MAP.items():
        cls_dir = os.path.join(test_dir, name)
        if not os.path.isdir(cls_dir):
            continue
        files = glob.glob(os.path.join(cls_dir, "*.wav"))
        paths.extend(files)
        labels.extend([idx] * len(files))
    import random
    paired = list(zip(paths, labels))
    random.shuffle(paired)
    if not paired:
        return [], []
    p, l = zip(*paired)
    return list(p), list(l)


def preload_audio(paths):
    """
    Load all test WAVs into RAM once.
    Returns a (N, 16000) float32 numpy array.
    Eliminates repeated disk I/O across noise conditions.
    """
    print(f"[Evaluate] Pre-loading {len(paths)} audio files into RAM...")
    audios = []
    for p in tqdm(paths, desc="Loading audio", leave=False):
        audio, _ = tf.audio.decode_wav(tf.io.read_file(p), desired_channels=1)
        audio = tf.squeeze(audio, axis=-1)
        pad = 16000 - tf.shape(audio)[0]
        audio = tf.pad(audio, [[0, tf.maximum(0, pad)]])[:16000]
        audios.append(audio.numpy())
    return np.stack(audios, axis=0)

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _get_preprocess_fn(model_type):
    if model_type == "dscnn":
        from other_models.dscnn.model import preprocess_for_eval
        return preprocess_for_eval
    elif model_type in ("crnn", "crnn_s"):
        from other_models.crnn_s.model import preprocess_for_eval
        return preprocess_for_eval
    elif model_type == "tenet":
        from other_models.tenet.model import preprocess_for_eval
        return preprocess_for_eval
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# ---------------------------------------------------------------------------
# Vectorised batch preprocessing + Keras inference
# ---------------------------------------------------------------------------
KERAS_BATCH = 512

# DS-CNN-S / CRNN-S feature params
_DSCNN_FRAME_LEN  = 640
_DSCNN_FRAME_STEP = 320
_DSCNN_FFT_LEN    = 512
_DSCNN_N_MEL      = 40
_DSCNN_N_DCT      = 10
_DSCNN_N_FRAMES   = 49

# TENet-6-Narrow feature params
_TENET_FRAME_LEN  = 480
_TENET_FRAME_STEP = 160
_TENET_FFT_LEN    = 512
_TENET_N_MFCC     = 40
_TENET_N_FRAMES   = 98

_SR = 16000


def _batch_features_dscnn(audio_batch):
    """(N, 16000) → (N, 49, 10)"""
    stft    = tf.signal.stft(audio_batch, _DSCNN_FRAME_LEN, _DSCNN_FRAME_STEP, _DSCNN_FFT_LEN)
    mel_w   = tf.signal.linear_to_mel_weight_matrix(
                  _DSCNN_N_MEL, _DSCNN_FFT_LEN // 2 + 1, _SR, 20.0, 4000.0)
    log_mel = tf.math.log(tf.matmul(tf.abs(stft), mel_w) + 1e-6)
    mfccs   = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)[..., :_DSCNN_N_DCT]
    return mfccs[:, :_DSCNN_N_FRAMES, :]


def _batch_features_crnn(audio_batch):
    """(N, 16000) → (N, 49, 10)  — identical MFCC pipeline to DS-CNN."""
    return _batch_features_dscnn(audio_batch)


def _batch_features_tenet(audio_batch):
    """(N, 16000) → (N, 98, 40)"""
    stft    = tf.signal.stft(audio_batch, _TENET_FRAME_LEN, _TENET_FRAME_STEP, _TENET_FFT_LEN)
    mel_w   = tf.signal.linear_to_mel_weight_matrix(
                  _TENET_N_MFCC, _TENET_FFT_LEN // 2 + 1, _SR, 20.0, 7600.0)
    log_mel = tf.math.log(tf.matmul(tf.abs(stft), mel_w) + 1e-6)
    mfccs   = tf.signal.mfccs_from_log_mel_spectrograms(log_mel)
    return mfccs[:, :_TENET_N_FRAMES, :]


def _get_batch_feature_fn(model_type):
    if model_type == "dscnn":             return _batch_features_dscnn
    if model_type in ("crnn", "crnn_s"): return _batch_features_crnn
    if model_type == "tenet":             return _batch_features_tenet
    raise ValueError(f"Unknown model type: {model_type}")


_COMPILED_PIPELINES = {}

def _get_compiled_pipeline(keras_model, model_type, noise_type, bg_injector):
    key = (id(keras_model), model_type, noise_type)
    if key in _COMPILED_PIPELINES:
        return _COMPILED_PIPELINES[key]

    feat_fn = _get_batch_feature_fn(model_type)

    @tf.function
    def pipeline(audio_batch, snr_db_tensor, noise_batch):
        signal_power = tf.reduce_mean(tf.square(audio_batch), axis=-1, keepdims=True)
        noise_power  = tf.maximum(tf.reduce_mean(tf.square(noise_batch),
                                                  axis=-1, keepdims=True), 1e-10)
        target_power = signal_power / (10.0 ** (snr_db_tensor / 10.0))
        noisy = tf.clip_by_value(
            audio_batch + noise_batch * tf.sqrt(target_power / noise_power), -1.0, 1.0
        )
        return keras_model(feat_fn(noisy), training=False)

    @tf.function
    def pipeline_clean(audio_batch):
        return keras_model(feat_fn(audio_batch), training=False)

    _COMPILED_PIPELINES[key] = (pipeline, pipeline_clean)
    return pipeline, pipeline_clean


def evaluate_keras(keras_model, model_type, noise_type, snr_db, bg_injector,
                   paths, labels, audio_cache=None):
    """GPU-accelerated Keras evaluation across one noise condition."""
    if audio_cache is None:
        preprocess = _get_preprocess_fn(model_type)
        feats = tf.concat([preprocess(p, noise_type, snr_db, bg_injector)
                           for p in paths], axis=0)
        preds = keras_model(feats, training=False).numpy()
        return sum(np.argmax(p) == l for p, l in zip(preds, labels)) / len(labels)

    N = len(audio_cache)
    audio_gpu = tf.constant(audio_cache)
    pipeline, pipeline_clean = _get_compiled_pipeline(
        keras_model, model_type, noise_type, bg_injector
    )

    all_preds = []
    for i in range(0, N, KERAS_BATCH):
        batch = audio_gpu[i:i + KERAS_BATCH]
        B     = batch.shape[0]

        if snr_db is None or snr_db > 100:
            preds = pipeline_clean(batch)
        else:
            if noise_type == "gaussian":
                noise = tf.random.normal([B, _SR])
            elif noise_type in ("pink", "blue"):
                white = tf.random.normal([B, _SR])
                fft   = tf.signal.rfft(white)
                freqs = tf.maximum(tf.cast(tf.range(tf.shape(fft)[-1]), tf.float32), 1.0)
                scale = (1.0 / tf.sqrt(freqs)) if noise_type == "pink" else tf.sqrt(freqs)
                noise = tf.signal.irfft(fft * tf.cast(scale, tf.complex64), fft_length=[_SR])
            elif noise_type == "background" and bg_injector is not None:
                buf_len = tf.shape(bg_injector.noise_buffer)[0]
                starts  = tf.random.uniform([B], 0, buf_len - _SR, dtype=tf.int32)
                indices = tf.expand_dims(starts, 1) + tf.expand_dims(tf.range(_SR), 0)
                noise   = tf.gather(bg_injector.noise_buffer, indices)
            else:
                noise = tf.zeros([B, _SR])

            preds = pipeline(batch, tf.constant(float(snr_db)), noise)

        all_preds.append(preds.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    return sum(np.argmax(p) == l for p, l in zip(all_preds, labels)) / N


# ---------------------------------------------------------------------------
# Temp file helper
# ---------------------------------------------------------------------------
def _tmp_write(tmp_file, line):
    if tmp_file is None:
        return
    with open(tmp_file, "a") as f:
        f.write(line + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Programmatic benchmark (used by train.py)
# ---------------------------------------------------------------------------
def benchmark_keras(keras_path, model_type, bg_injector=None, tmp_file=None, test_dir=None):
    """Full noise sweep on float32 Keras model. Writes each result to tmp_file as it arrives."""
    from tensorflow.keras import models as km
    paths, labels = get_test_paths(test_dir=test_dir)
    if not paths:
        raise RuntimeError(f"No test files found in {test_dir or TEST_DIR}")
    if bg_injector is None:
        bg_injector = BackgroundNoiseInjector(BG_NOISE_DIR)

    print(f"[Evaluate] Loading Keras model: {keras_path}")
    model = km.load_model(keras_path)

    _tmp_write(tmp_file, f"\n[Keras f32 — {model_type}]  {keras_path}")
    audio_cache = preload_audio(paths)
    results = {}
    for noise_label, noise_code in NOISE_SCENARIOS:
        if noise_code == "background" and not bg_injector.noise_files:
            continue
        results[noise_label] = {}
        for snr in ([None] if noise_code is None else SNR_LEVELS):
            acc = evaluate_keras(model, model_type, noise_code, snr,
                                 bg_injector, paths, labels, audio_cache)
            key = "Clean" if snr is None else f"{snr}dB"
            results[noise_label][key] = acc
            _tmp_write(tmp_file, f"  {noise_label:<20} {key:<10} {acc * 100:.2f}%")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Noise robustness evaluation")
    parser.add_argument("--model",  required=True, choices=["dscnn", "crnn", "tenet"])
    parser.add_argument("--keras",  required=True, help="Path to float32 Keras model")
    args = parser.parse_args()

    if not os.path.exists(args.keras):
        print(f"Error: {args.keras} not found.")
        sys.exit(1)

    print("[Evaluate] Loading test paths...")
    paths, labels = get_test_paths()
    if not paths:
        print("Error: No test files found in data_split_v2/test/")
        sys.exit(1)
    print(f"[Evaluate] {len(paths)} test samples")

    from tensorflow.keras import models as km
    print(f"[Evaluate] Loading Keras model: {args.keras}")
    keras_model = km.load_model(args.keras)

    bg          = BackgroundNoiseInjector(BG_NOISE_DIR)
    audio_cache = preload_audio(paths)

    for noise_label, noise_code in NOISE_SCENARIOS:
        if noise_code == "background" and not bg.noise_files:
            print(f"\n[Skip] {noise_label} — no background noise files")
            continue

        print(f"\n[Benchmark] {noise_label}")
        print("-" * 60)
        print(f"  {'SNR':<10} | {'Keras (f32)':>12}")
        print("  " + "-" * 25)

        for snr in ([None] if noise_code is None else SNR_LEVELS):
            key = "Clean" if snr is None else f"{snr} dB"
            acc = evaluate_keras(keras_model, args.model, noise_code, snr,
                                 bg, paths, labels, audio_cache)
            print(f"  {key:<10} | {acc * 100:>11.2f}%")

    print(f"\n[Done]")


if __name__ == "__main__":
    main()
