import os
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
# from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch, Gain
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch, Shift, Gain
from pathlib import Path

from config import (
    SAMPLE_RATE, CHANNELS,
    RAW_AUDIO_DIR, CLEAN_AUDIO_DIR, AUGMENTED_AUDIO_DIR,
    AUGMENT_TARGET_STRATEGY, AUGMENT_MIN_SAMPLES, AUGMENT_MAX_SAMPLES,
    TARGET_DURATION_SEC, FIX_LENGTH_STRATEGY,

)

# === CONFIG ===
# TARGET_DURATION = 3  # seconds
TARGET_SAMPLES = SAMPLE_RATE * TARGET_DURATION_SEC

# === MUCH MILDER augmentation for baby cries ===
# augment_light = Compose([
#     PitchShift(min_semitones=-1, max_semitones=1, p=0.3),      # Reduced from ±2
#     TimeStretch(min_rate=0.95, max_rate=1.05, p=0.3),          # Reduced from 0.85-1.15
#     AddGaussianNoise(min_amplitude=0.0001, max_amplitude=0.005, p=0.2),  # Reduced
# ])

augment_light = Compose([
    PitchShift(min_semitones=-1, max_semitones=1, p=0.3),      # Reduced from ±2
    TimeStretch(min_rate=0.95, max_rate=1.05, p=0.3),          # Reduced from 0.85-1.15
    Shift(min_shift=-0.3, max_shift=0.3, p=0.5),               # Time shift ±30%
    AddGaussianNoise(min_amplitude=0.0001, max_amplitude=0.005, p=0.2),
    Gain(min_gain_db=-3, max_gain_db=3, p=0.3),                # Volume variation
])

def resolve_target_count(class_counts):
    """
    Resolve target sample count per class based on config policy.

    Args:
        class_counts: dict[str, int]

    Returns:
        int: target sample count
    """
    counts = np.array(list(class_counts.values()))

    if counts.size == 0:
        return 0

    strategy = AUGMENT_TARGET_STRATEGY.lower()

    if strategy == "mean":
        target = int(np.mean(counts))
    elif strategy == "median":
        target = int(np.median(counts))
    elif strategy == "max":
        target = int(np.max(counts))
    elif strategy.startswith("percentile_"):
        p = int(strategy.split("_")[1])
        target = int(np.percentile(counts, p))

    else:
        raise ValueError(
            f"Invalid AUGMENT_TARGET_STRATEGY: {AUGMENT_TARGET_STRATEGY}"
        )

    # Apply minimum bound
    target = max(target, AUGMENT_MIN_SAMPLES)

    # Apply optional maximum bound
    if AUGMENT_MAX_SAMPLES is not None:
        target = min(target, AUGMENT_MAX_SAMPLES)

    return target


def fix_length(audio):
    """
    Fix audio length according to FIX_LENGTH_STRATEGY.
    """

    if len(audio) > TARGET_SAMPLES:
        if FIX_LENGTH_STRATEGY == "random_crop":
            start = np.random.randint(0, len(audio) - TARGET_SAMPLES + 1)
            return audio[start:start + TARGET_SAMPLES]

        elif FIX_LENGTH_STRATEGY == "center_crop":
            start = (len(audio) - TARGET_SAMPLES) // 2
            return audio[start:start + TARGET_SAMPLES]

        else:
            raise ValueError(f"Unknown FIX_LENGTH_STRATEGY: {FIX_LENGTH_STRATEGY}")

    elif len(audio) < TARGET_SAMPLES:
        repeats = int(np.ceil(TARGET_SAMPLES / len(audio)))
        audio = np.tile(audio, repeats)
        return audio[:TARGET_SAMPLES]

    return audio


def process_dataset(dataset_name):
    """Augment a specific dataset folder"""
    input_dir = CLEAN_AUDIO_DIR / dataset_name
    output_dir = AUGMENTED_AUDIO_DIR / dataset_name
    
    if not input_dir.exists():
        print(f"Skipping {dataset_name} (not found)")
        return

    print(f"\n" + "="*50)
    print(f"PROCESSING DATASET: {dataset_name}")
    print("="*50)

    # 1. Scan classes and counts
    class_counts = {}
    file_paths = {}
    
    classes = [d.name for d in input_dir.iterdir() if d.is_dir()]
    
    for cls in classes:
        class_folder = input_dir / cls
        files = list(class_folder.glob("*.wav"))
        file_paths[cls] = files
        class_counts[cls] = len(files)
        
    print("\nOriginal Counts:")
    for c, n in class_counts.items():
        print(f"  {c}: {n}")

    if not class_counts:
        print("  No classes found.")
        return

    # Determine target count (median of this dataset)
    # median_count = int(np.median(list(class_counts.values())))
    # target_count = max(median_count, 50) # Ensure at least 50 samples
    target_count = resolve_target_count(class_counts)

    print(
        f"  > Target count ({AUGMENT_TARGET_STRATEGY}): {target_count}"
    )
    
    # print(f"  > Target count (median): {target_count}")

    # 2. Process each class
    for cls, files in file_paths.items():
        current_out_dir = output_dir / cls
        current_out_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy/Process original files first
        print(f"\n  Class: {cls} ({len(files)} files)")
        
        for idx, path in enumerate(tqdm(files, desc="    Originals", leave=False)):
            try:
                audio, sr = librosa.load(path, sr=SAMPLE_RATE)
                audio = fix_length(audio)
                sf.write(current_out_dir / f"{cls}_{idx:04d}.wav", audio, SAMPLE_RATE)
            except Exception as e:
                print(f"    Error reading {path.name}: {e}")

        # Augment if needed
        current_count = len(files)
        if current_count < target_count:
            needed = target_count - current_count
            print(f"    -> Augmenting {needed} samples...")
            
            for i in tqdm(range(needed), desc="    Augmenting", leave=False):
                # Pick random original
                source_file = np.random.choice(files)
                try:
                    audio, _ = librosa.load(source_file, sr=SAMPLE_RATE)
                    audio = fix_length(audio)
                    # Apply augmentation
                    aug_audio = augment_light(samples=audio, sample_rate=SAMPLE_RATE)
                    sf.write(current_out_dir / f"{cls}_aug_{i:04d}.wav", aug_audio, SAMPLE_RATE)
                except Exception as e:
                    print(f"    Augmentation error ({source_file.name}): {e}")

        else:
             print(f"    -> Sufficient samples, skipping augmentation.")


def main():
    # Iterate over all datasets in CLEAN_AUDIO_DIR
    datasets = [d.name for d in CLEAN_AUDIO_DIR.iterdir() if d.is_dir()]
    
    if not datasets:
        print(f"No datasets found in {CLEAN_AUDIO_DIR}")
        return

    print(f"Found datasets: {datasets}")
    
    for dataset in datasets:
        process_dataset(dataset)

    print("\n" + "="*50)
    print("ALL AUGMENTATION DONE")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()