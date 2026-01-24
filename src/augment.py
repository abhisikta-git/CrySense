import os
import sys
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch, Shift, Gain
from pathlib import Path

from config import (
    SAMPLE_RATE, CHANNELS,
    RAW_AUDIO_DIR, CLEAN_AUDIO_DIR, AUGMENTED_AUDIO_DIR,
    AUGMENT_TARGET_STRATEGY, AUGMENT_MIN_SAMPLES, AUGMENT_MAX_SAMPLES,
    TARGET_DURATION_SEC, FIX_LENGTH_STRATEGY, MIN_DURATION_SEC,
)

# ============================================================================
# Configuration
# ============================================================================
TARGET_SAMPLES = SAMPLE_RATE * TARGET_DURATION_SEC

# Mild augmentation optimized for baby cries
augment_light = Compose([
    PitchShift(min_semitones=-1, max_semitones=1, p=0.3),      # Slight pitch variation
    # TimeStretch(min_rate=0.95, max_rate=1.05, p=0.3),          # Slight speed variation
    TimeStretch(min_rate=0.97, max_rate=1.03, p=0.3),

    Shift(min_shift=-0.3, max_shift=0.3, p=0.5),               # Time shift ±30%
    AddGaussianNoise(min_amplitude=0.0001, max_amplitude=0.005, p=0.2),
    Gain(min_gain_db=-3, max_gain_db=3, p=0.3),                # Volume variation
])


# ============================================================================
# Validation/Test Set Protection
# ============================================================================
def is_validation_or_test_class(class_name):
    """
    Check if class name indicates validation/test data.
    Prevents data leakage by not augmenting validation/test sets.
    """
    class_lower = class_name.lower()
    markers = ['val', 'test', 'validation', 'eval']
    return any(marker in class_lower for marker in markers)


# ============================================================================
# Target Count Resolution
# ============================================================================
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


# ============================================================================
# Audio Length Fixing
# ============================================================================
def fix_length(audio, is_augmentation=False):
    """
    Fix audio length to TARGET_SAMPLES.
    
    Args:
        audio: numpy array of audio samples
        is_augmentation: if True, prefer start_crop to preserve cry onset
        
    Strategy:
    - If TOO LONG: crop according to FIX_LENGTH_STRATEGY
    - If TOO SHORT: pad with silence (more natural than tiling)
    """
    current_length = len(audio)
    
    # Case 1: Audio is too long - crop it
    if current_length > TARGET_SAMPLES:
        if FIX_LENGTH_STRATEGY == "random_crop":
            # For augmentation, use start_crop to preserve cry onset
            if is_augmentation:
                return audio[:TARGET_SAMPLES]
            else:
                start = np.random.randint(0, current_length - TARGET_SAMPLES + 1)
                return audio[start:start + TARGET_SAMPLES]

        elif FIX_LENGTH_STRATEGY == "center_crop":
            start = (current_length - TARGET_SAMPLES) // 2
            return audio[start:start + TARGET_SAMPLES]
        
        elif FIX_LENGTH_STRATEGY == "start_crop":
            return audio[:TARGET_SAMPLES]

        else:
            raise ValueError(f"Unknown FIX_LENGTH_STRATEGY: {FIX_LENGTH_STRATEGY}")

    # Case 2: Audio is too short - pad with silence
    elif current_length < TARGET_SAMPLES:
        pad_amount = TARGET_SAMPLES - current_length
        # Pad at the end with zeros (silence)
        audio = np.pad(audio, (0, pad_amount), mode='constant', constant_values=0)
        return audio

    # Case 3: Audio is exactly right length
    return audio


# ============================================================================
# Dataset Processing
# ============================================================================
def process_dataset(dataset_name):
    """Augment a specific dataset folder with proper validation protection."""
    input_dir = CLEAN_AUDIO_DIR / dataset_name
    output_dir = AUGMENTED_AUDIO_DIR / dataset_name
    
    if not input_dir.exists():
        print(f"\nSkipping {dataset_name} (directory not found)")
        return

    print(f"\n{'='*70}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'='*70}")

    # 1. Scan classes and counts
    class_counts = {}
    file_paths = {}
    
    classes = [d.name for d in input_dir.iterdir() if d.is_dir()]
    
    for cls in classes:
        class_folder = input_dir / cls
        files = list(class_folder.glob("*.wav"))
        file_paths[cls] = files
        class_counts[cls] = len(files)
        
    print("\nOriginal Class Distribution:")
    for c, n in class_counts.items():
        print(f"   {c:30s} : {n:4d} samples")

    if not class_counts:
        print("   No classes found.")
        return

    # Determine target count
    target_count = resolve_target_count(class_counts)
    print(f"\nTarget count ({AUGMENT_TARGET_STRATEGY}): {target_count} samples per class")
    print(f"{'─'*70}")

    # 2. Process each class
    total_processed = 0
    total_augmented = 0
    total_skipped = 0
    
    for cls, files in file_paths.items():
        # PROTECTION: Skip validation/test classes
        if is_validation_or_test_class(cls):
            print(f"\nClass: {cls}")
            print(f"   SKIPPED - Validation/Test set (no augmentation)")
            total_skipped += len(files)
            continue
        
        current_out_dir = output_dir / cls
        current_out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nClass: {cls} ({len(files)} original files)")
        
        # Process original files
        processed_count = 0
        skipped_short = 0
        
        for idx, path in enumerate(tqdm(files, desc="   Processing originals", leave=False, ncols=100)):
            try:
                audio, sr = librosa.load(path, sr=SAMPLE_RATE)
                
                # Skip if too short
                if len(audio) < SAMPLE_RATE * MIN_DURATION_SEC:
                    skipped_short += 1
                    continue
                
                audio = fix_length(audio, is_augmentation=False)
                sf.write(current_out_dir / f"{cls}_{idx:04d}.wav", audio, SAMPLE_RATE)
                processed_count += 1
                
            except Exception as e:
                print(f"   Error reading {path.name}: {e}")

        print(f"   ✓ Processed: {processed_count} files", end="")
        if skipped_short > 0:
            print(f" (skipped {skipped_short} files < {MIN_DURATION_SEC}s)")
        else:
            print()
        
        total_processed += processed_count

        # Augment if needed
        current_count = processed_count
        if current_count < target_count:
            needed = target_count - current_count
            print(f"   Augmenting {needed} additional samples...")
            
            augmented_count = 0
            for i in tqdm(range(needed), desc="   Creating augmentations", leave=False, ncols=100):
                # Pick random original
                source_file = np.random.choice(files)
                try:
                    audio, _ = librosa.load(source_file, sr=SAMPLE_RATE)
                    
                    # Skip if source is too short
                    if len(audio) < SAMPLE_RATE * MIN_DURATION_SEC:
                        continue
                    
                    audio = fix_length(audio, is_augmentation=True)
                    # Apply augmentation
                    aug_audio = augment_light(samples=audio, sample_rate=SAMPLE_RATE)
                    sf.write(current_out_dir / f"{cls}_aug_{i:04d}.wav", aug_audio, SAMPLE_RATE)
                    augmented_count += 1
                    
                except Exception as e:
                    print(f"   Augmentation error ({source_file.name}): {e}")

            print(f"   ✓ Augmented: {augmented_count} files")
            total_augmented += augmented_count
        else:
            print(f"   ✓ Sufficient samples - no augmentation needed")

    # Final summary for this dataset
    print(f"\n{'─'*70}")
    print(f"Dataset Summary:")
    print(f"   Original processed : {total_processed}")
    print(f"   Augmented created  : {total_augmented}")
    print(f"   Validation skipped : {total_skipped}")
    print(f"   TOTAL OUTPUT       : {total_processed + total_augmented}")
    print(f"{'='*70}")

"""
# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    print(f"\n{'='*70}")
    print(f"  BABY CRY AUDIO AUGMENTATION PIPELINE")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"   Sample rate        : {SAMPLE_RATE} Hz")
    print(f"   Target duration    : {TARGET_DURATION_SEC} sec ({TARGET_SAMPLES} samples)")
    print(f"   Min file duration  : {MIN_DURATION_SEC} sec")
    print(f"   Length strategy    : {FIX_LENGTH_STRATEGY}")
    print(f"   Balance strategy   : {AUGMENT_TARGET_STRATEGY}")
    print(f"   Input directory    : {CLEAN_AUDIO_DIR}")
    print(f"   Output directory   : {AUGMENTED_AUDIO_DIR}")
    
    # Find all datasets
    datasets = [d.name for d in CLEAN_AUDIO_DIR.iterdir() if d.is_dir()]
    
    if not datasets:
        print(f"\nNo datasets found in {CLEAN_AUDIO_DIR}")
        return

    print(f"\nFound {len(datasets)} dataset(s): {datasets}")
    
    # Process each dataset
    for dataset in datasets:
        process_dataset(dataset)

    print(f"\n{'='*70}")
    print(f"ALL AUGMENTATION COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
"""
# ============================================================================
# Main Entry Point
# ============================================================================
def main():
    import sys

    print(f"\n{'='*70}")
    print(f"  BABY CRY AUDIO AUGMENTATION PIPELINE")
    print(f"{'='*70}")
    print(f"\nConfiguration:")
    print(f"   Sample rate        : {SAMPLE_RATE} Hz")
    print(f"   Target duration    : {TARGET_DURATION_SEC} sec ({TARGET_SAMPLES} samples)")
    print(f"   Min file duration  : {MIN_DURATION_SEC} sec")
    print(f"   Length strategy    : {FIX_LENGTH_STRATEGY}")
    print(f"   Balance strategy   : {AUGMENT_TARGET_STRATEGY}")
    print(f"   Input directory    : {CLEAN_AUDIO_DIR}")
    print(f"   Output directory   : {AUGMENTED_AUDIO_DIR}")

    # ------------------------------------------------
    # Find all datasets (original behavior)
    # ------------------------------------------------
    datasets = [d.name for d in CLEAN_AUDIO_DIR.iterdir() if d.is_dir()]

    if not datasets:
        print(f"\nNo datasets found in {CLEAN_AUDIO_DIR}")
        return

    # ------------------------------------------------
    # Optional dataset argument (non-breaking)
    # ------------------------------------------------
    if len(sys.argv) == 2:
        selected_dataset = sys.argv[1]
        if selected_dataset not in datasets:
            print(f"\nERROR: Dataset '{selected_dataset}' not found.")
            print(f"Available datasets: {datasets}")
            return
        datasets = [selected_dataset]

    elif len(sys.argv) > 2:
        print("\nUsage:")
        print("  python augment_audio.py            # process ALL datasets")
        print("  python augment_audio.py <dataset>  # process ONE dataset\n")
        return

    print(f"\nFound {len(datasets)} dataset(s): {datasets}")

    # ------------------------------------------------
    # Process datasets (unchanged logic)
    # ------------------------------------------------
    for dataset in datasets:
        process_dataset(dataset)

    print(f"\n{'='*70}")
    print(f"ALL AUGMENTATION COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
