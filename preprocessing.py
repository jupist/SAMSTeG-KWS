"""
Common dataset preprocessing for TF-based KWS models (SAMSTeG, TENet).

Shuffles all (path, label) pairs at Python level before building the TF
dataset, then applies an additional shuffle(5000) buffer per epoch.

Usage:
    from preprocessing import get_datasets
    train_ds, val_ds, test_ds = get_datasets(
        feature_fn=my_extract_fn,
        input_shape=(98, 40),
        num_classes=12,
        batch_size=100,
    )
"""
import os
import glob
import numpy as np
import tensorflow as tf

SAMPLE_RATE  = 16000
SPLIT_ROOT   = "./data_split_v2"
BG_NOISE_DIR = "./archive_v2/_background_noise_"

LABEL_MAP = {
    "down": 0, "go": 1, "left": 2, "no": 3, "off": 4,
    "on": 5, "right": 6, "stop": 7, "up": 8, "yes": 9,
    "_unknown_": 10, "_silence_": 11,
}


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------
def _load_noise_buffer(noise_dir):
    files = sorted(glob.glob(os.path.join(noise_dir, "*.wav")))
    if not files:
        return tf.constant([], dtype=tf.float32)
    return tf.concat(
        [tf.squeeze(tf.audio.decode_wav(tf.io.read_file(f))[0], -1) for f in files], axis=0
    )


def _load_and_pad(path):
    audio, _ = tf.audio.decode_wav(tf.io.read_file(path))
    audio = tf.squeeze(audio, axis=-1)
    return tf.pad(audio, [[0, tf.maximum(0, SAMPLE_RATE - tf.shape(audio)[0])]])[:SAMPLE_RATE]


def _augment(audio, noise_buf):
    audio = tf.roll(audio, tf.random.uniform([], -1600, 1600, dtype=tf.int32), axis=0)
    buf_len = tf.shape(noise_buf)[0]
    if buf_len > 0 and tf.random.uniform([]) < 0.8:
        start = tf.random.uniform([], 0, buf_len - SAMPLE_RATE, dtype=tf.int32)
        vol = tf.random.uniform([], 0.0, 0.1)
        audio = tf.clip_by_value(audio + vol * noise_buf[start:start + SAMPLE_RATE], -1.0, 1.0)
    return audio


def _spec_augment(feat):
    """SpecAugment: single frequency mask, max width 1 bin. Matches reference implementation."""
    f = tf.shape(feat)[1]
    fw = tf.random.uniform([], 0, 2, dtype=tf.int32)  # 0 or 1 (maxval exclusive)
    f0 = tf.random.uniform([], 0, tf.maximum(1, f - fw), dtype=tf.int32)
    fmask = tf.cast(tf.logical_or(tf.range(f) < f0, tf.range(f) >= f0 + fw), tf.float32)
    return feat * tf.expand_dims(fmask, 0)


def _build_map_fn(is_train, noise_buf, feature_fn, input_shape, num_classes):
    def fn(path, label):
        audio = _load_and_pad(path)
        if is_train:
            audio = _augment(audio, noise_buf)
        feat = feature_fn(audio)
        if is_train:
            feat = _spec_augment(feat)
        return tf.ensure_shape(feat, input_shape), tf.one_hot(label, num_classes)

    return fn


def _make_augment_fn(noise_buf, feature_fn, input_shape, num_classes):
    def fn(audio, label):
        audio = _augment(audio, noise_buf)
        feat = _spec_augment(feature_fn(audio))
        return tf.ensure_shape(feat, input_shape), tf.one_hot(label, num_classes)

    return fn


def _make_extract_fn(feature_fn, input_shape, num_classes):
    def fn(audio, label):
        return tf.ensure_shape(feature_fn(audio), input_shape), tf.one_hot(label, num_classes)
    return fn


def _load_audio(path, label):
    return _load_and_pad(path), label


# ---------------------------------------------------------------------------
# Dataset builder — RANDOM SHUFFLE ordering
# ---------------------------------------------------------------------------
def get_datasets(feature_fn, input_shape, num_classes, batch_size,
                 noise_dir=BG_NOISE_DIR, split_root=SPLIT_ROOT,
                 ram=False, seed=None):
    """
    Returns (train_ds, val_ds, test_ds).
    Full Python-level shuffle before TF dataset construction gives uniform
    class distribution throughout the stream.
    Pipeline: map (load + augment + extract) → shuffle(5000) → batch
    """
    if not os.path.isdir(split_root):
        from data.prepare_dataset import prepare
        prepare()

    noise_buf = _load_noise_buffer(noise_dir)

    datasets = []
    for split in ["train", "valid", "test"]:
        paths, labels = [], []
        for name, idx in LABEL_MAP.items():
            cls_dir = os.path.join(split_root, split, name)
            if not os.path.isdir(cls_dir):
                continue
            files = sorted(glob.glob(os.path.join(cls_dir, "*.wav")))
            paths.extend(files)
            labels.extend([idx] * len(files))

        rng = np.random.RandomState(seed)
        order = rng.permutation(len(paths))
        paths  = [paths[i]  for i in order]
        labels = [labels[i] for i in order]

        if not paths:
            raise RuntimeError(f"No samples found for split '{split}' in {split_root}/{split}.")
        print(f"[Preprocessing] {split}: {len(paths)} samples")
        is_train = (split == "train")

        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if ram:
            ds = ds.map(_load_audio, num_parallel_calls=tf.data.AUTOTUNE).cache()
            if is_train:
                ds = ds.shuffle(len(paths), seed=seed).map(
                    _make_augment_fn(noise_buf, feature_fn, input_shape, num_classes),
                    num_parallel_calls=tf.data.AUTOTUNE)
            else:
                ds = ds.map(_make_extract_fn(feature_fn, input_shape, num_classes),
                            num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(_build_map_fn(is_train, noise_buf, feature_fn, input_shape, num_classes),
                        num_parallel_calls=tf.data.AUTOTUNE)
            if is_train:
                ds = ds.shuffle(5000, seed=seed)
        datasets.append(ds.batch(batch_size).prefetch(tf.data.AUTOTUNE))

    return tuple(datasets)
