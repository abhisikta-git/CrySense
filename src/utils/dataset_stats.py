# src/utils/dataset_stats.py
"""
Dataset statistics and sanity checks.

This script inspects raw or preprocessed audio datasets and reports:
- class distribution
- file counts
- duration statistics
- optional sample-rate distribution

This file MUST NOT be used during training.
"""

from pathlib import Path
from collections import defaultdict
import librosa
import numpy as np

from config import (
    RAW_AUDIO_DIR,
    CLEAN_AUDIO_DIR,
    COMBINED_CLEAN_DIR  # if defined
)


# ============================================================
# Core helpers
# ============================================================

def get_class_folders(base_path: Path):
    """Return all class subfolders inside a dataset."""
    return [d for d in base_path.iterdir() if d.is_dir()]


def get_audio_files(class_folder: Path):
    """Return all .wav files inside a class folder."""
    return list(class_folder.glob("*.wav"))


# ============================================================
# Stats computation
# ============================================================

def compute_dataset_stats(base_path: Path, inspect_sr=False):
    """
    Compute statistics for a dataset folder.

    Args:
        base_path: Path containing class subfolders
        inspect_sr: If True, also report sample-rate distribution

    Returns:
        dict with dataset statistics
    """
    stats = {
        "total_files": 0,
        "class_counts": {},
        "durations": [],
        "sample_rates": defaultdict(int),
    }

    print(f"\nDataset: {base_path}")
    print("-" * 60)

    for class_folder in get_class_folders(base_path):
        audio_files = get_audio_files(class_folder)
        stats["class_counts"][class_folder.name] = len(audio_files)
        stats["total_files"] += len(audio_files)

        for wav in audio_files:
            try:
                y, sr = librosa.load(wav, sr=None)
                duration = librosa.get_duration(y=y, sr=sr)
                stats["durations"].append(duration)

                if inspect_sr:
                    stats["sample_rates"][sr] += 1

            except Exception as e:
                print(f"Failed to read {wav.name}: {e}")

    return stats


# ============================================================
# Reporting
# ============================================================

def print_stats(stats: dict):
    """Pretty-print dataset statistics."""
    print("\nClass distribution:")
    for cls, count in sorted(stats["class_counts"].items()):
        print(f"  {cls:20s}: {count:4d}")

    print(f"\nTotal files: {stats['total_files']}")

    if stats["durations"]:
        d = np.array(stats["durations"])
        print("\nDuration (seconds):")
        print(f"  Mean : {d.mean():.2f}")
        print(f"  Min  : {d.min():.2f}")
        print(f"  Max  : {d.max():.2f}")

    if stats["sample_rates"]:
        print("\nSample-rate distribution:")
        for sr, count in sorted(stats["sample_rates"].items()):
            print(f"  {sr:6d} Hz : {count} files")


# ============================================================
# Entry point
# ============================================================

def main():
    """
    Change the dataset path(s) here depending on what you want to inspect.
    """

    datasets_to_check = [
        RAW_AUDIO_DIR / "dataset1_donateacry",
        RAW_AUDIO_DIR / "dataset2_baby_crying",
        CLEAN_AUDIO_DIR / "dataset1_donateacry",
        CLEAN_AUDIO_DIR / "dataset2_baby_crying",
        # COMBINED_CLEAN_DIR,  # uncomment after combining
    ]

    for dataset_path in datasets_to_check:
        if not dataset_path.exists():
            continue

        stats = compute_dataset_stats(
            dataset_path,
            inspect_sr=True  # set False if already preprocessed
        )
        print_stats(stats)


if __name__ == "__main__":
    main()
