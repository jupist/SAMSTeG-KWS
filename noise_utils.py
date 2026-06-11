"""
Shared noise injection utilities: Background, Gaussian, Pink, Blue.
All noise functions are TF-graph compatible and SNR-calibrated.
"""
import os
import glob
import tensorflow as tf


class BackgroundNoiseInjector:
    def __init__(self, noise_dir):
        self.noise_files = []
        self.noise_buffer = tf.constant([], dtype=tf.float32)
        if not os.path.exists(noise_dir):
            print(f"[NoiseUtils] Noise directory not found: {noise_dir}")
            return
        self.noise_files = sorted(glob.glob(os.path.join(noise_dir, "*.wav")))
        if not self.noise_files:
            print(f"[NoiseUtils] No .wav files in {noise_dir}")
            return
        clips = []
        for f in self.noise_files:
            audio, _ = tf.audio.decode_wav(tf.io.read_file(f))
            clips.append(tf.squeeze(audio, axis=-1))
        self.noise_buffer = tf.concat(clips, axis=0)
        print(f"[NoiseUtils] Loaded {len(self.noise_files)} background noise files")

    def get_random_clip(self, length=16000):
        buf_len = tf.shape(self.noise_buffer)[0]
        if buf_len <= length:
            return tf.zeros([length], dtype=tf.float32)
        start = tf.random.uniform([], 0, buf_len - length, dtype=tf.int32)
        return self.noise_buffer[start:start + length]


def generate_colored_noise(length, color):
    """Pink (1/f) or Blue (f) noise via FFT shaping of white noise."""
    white = tf.random.normal([length])
    fft = tf.signal.rfft(white)
    freqs = tf.maximum(tf.cast(tf.range(tf.shape(fft)[0]), tf.float32), 1.0)
    if color == "pink":
        scale = 1.0 / tf.sqrt(freqs)
    elif color == "blue":
        scale = tf.sqrt(freqs)
    else:
        scale = tf.ones_like(freqs)
    filtered = fft * tf.cast(scale, tf.complex64)
    return tf.signal.irfft(filtered, fft_length=[length])


def add_noise_at_snr(audio, noise_type, snr_db, bg_injector=None):
    """
    Mix noise into audio at a target SNR (dB).
    snr_db=None returns clean audio unchanged.
    noise_type: 'gaussian' | 'pink' | 'blue' | 'background'
    """
    if snr_db is None or snr_db > 100:
        return audio
    length = tf.shape(audio)[0]
    signal_power = tf.reduce_mean(tf.square(audio))

    if noise_type == "gaussian":
        noise = tf.random.normal([length])
    elif noise_type == "pink":
        noise = generate_colored_noise(length, "pink")
    elif noise_type == "blue":
        noise = generate_colored_noise(length, "blue")
    elif noise_type == "background" and bg_injector is not None:
        noise = bg_injector.get_random_clip(length=length)
    else:
        return audio

    noise_power = tf.maximum(tf.reduce_mean(tf.square(noise)), 1e-10)
    target_power = signal_power / (10.0 ** (snr_db / 10.0))
    return tf.clip_by_value(audio + noise * tf.sqrt(target_power / noise_power), -1.0, 1.0)
