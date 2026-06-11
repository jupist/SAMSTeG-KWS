"""
One-time setup: split Google Speech Commands v2 into train/valid/test.

Uses the official testing_list.txt and validation_list.txt shipped with the
dataset (same approach used by BC-ResNet, DS-CNN, and most GSCv2 papers) rather
than the hash-based split used for v1.  Everything else is training.

Keywords (12-class task, same as v1):
  10 target: down go left no off on right stop up yes
  + _unknown_ (25 non-target words, sub-sampled to ~10% for balance)
  + _silence_  (synthetic zero audio; noise is added at train time)

Reference: Warden, "Speech Commands: A Dataset for Limited-Vocabulary
Speech Recognition", 2018.  BC-ResNet (Bae et al., INTERSPEECH 2021)
confirms the same 10-keyword setup on GSCv2.

Run: python data/prepare_dataset.py
"""
import os
import glob
import hashlib
import numpy as np
import soundfile as sf
from tqdm import tqdm

DATA_ROOT   = "./archive_v2"
NOISE_DIR   = os.path.join(DATA_ROOT, "_background_noise_")
SPLIT_ROOT  = "./data_split_v2"
SAMPLE_RATE = 16000
SEED        = 42

CORE_CLASSES = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes"]
ALL_CLASSES  = CORE_CLASSES + ["_unknown_", "_silence_"]

SILENCE_COUNTS = {"train": 2000, "valid": 300, "test": 300}


def prepare(source_dir=DATA_ROOT, target_dir=SPLIT_ROOT):
    if os.path.exists(target_dir):
        print(f"[Data] {target_dir} already exists — skipping split.")
        return

    # Load official split lists (paths like "bed/abc_nohash_0.wav")
    testing_path    = os.path.join(source_dir, "testing_list.txt")
    validation_path = os.path.join(source_dir, "validation_list.txt")

    if not os.path.exists(testing_path):
        raise FileNotFoundError(
            f"testing_list.txt not found in {source_dir}. "
            "Make sure the GSCv2 archive is fully extracted."
        )
    if not os.path.exists(validation_path):
        raise FileNotFoundError(f"validation_list.txt not found in {source_dir}.")

    with open(testing_path) as f:
        test_set = {line.strip() for line in f if line.strip()}
    with open(validation_path) as f:
        valid_set = {line.strip() for line in f if line.strip()}

    print(f"[Data] {len(test_set)} test / {len(valid_set)} validation files from official lists")
    print("[Data] Splitting dataset using official GSCv2 lists...")

    for split in ["train", "valid", "test"]:
        for cls in ALL_CLASSES:
            os.makedirs(os.path.join(target_dir, split, cls), exist_ok=True)

    files = glob.glob(os.path.join(source_dir, "**", "*.wav"), recursive=True)
    files.sort()

    for filepath in tqdm(files, desc="Linking files"):
        filename = os.path.basename(filepath)
        dirname  = os.path.basename(os.path.dirname(filepath))

        if dirname == "_background_noise_":
            continue

        rel_path = f"{dirname}/{filename}"

        if rel_path in test_set:
            split_group = "test"
        elif rel_path in valid_set:
            split_group = "valid"
        else:
            split_group = "train"

        target_label = dirname if dirname in CORE_CLASSES else "_unknown_"

        # Sub-sample _unknown_ to ~5.6% (1-in-18) to keep it balanced with
        # keyword classes (~3600 samples each in GSCv2 training split).
        # 10% was calibrated for GSCv1 (20 non-target words); GSCv2 has 25,
        # each with more recordings, so 10% produces ~1.8x more unknowns than
        # any keyword class which biases training and inflates test difficulty.
        if target_label == "_unknown_":
            if hashlib.md5(filename.encode()).digest()[0] % 18 != 0:
                continue

        # Prefix unknown files with word name to avoid collisions across the
        # 25 non-target words that share the same speaker-hash filename space.
        dst_name = f"{dirname}_{filename}" if target_label == "_unknown_" else filename
        dst = os.path.join(target_dir, split_group, target_label, dst_name)
        os.link(filepath, dst)  # hard link — no extra disk space used

    # Silence class: absolute zeros — noise augmentation adds content at train time.
    print("[Data] Generating silence class...")
    silence_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    for split, count in SILENCE_COUNTS.items():
        silence_out = os.path.join(target_dir, split, "_silence_")
        for i in range(count):
            sf.write(os.path.join(silence_out, f"silence_{i}.wav"), silence_audio, SAMPLE_RATE)

    print(f"[Data] Done — split written to {target_dir}")


if __name__ == "__main__":
    prepare()
