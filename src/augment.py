import os
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
from audiomentations import Compose, AddGaussianNoise, PitchShift, TimeStretch, Gain


from config import (
    SAMPLE_RATE, CHANNELS,
    RAW_AUDIO_DIR, CLEAN_AUDIO_DIR, AUGMENTED_AUDIO_DIR
)

# === CONFIG ===
TARGET_DURATION = 3  # seconds
TARGET_SAMPLES = SAMPLE_RATE * TARGET_DURATION

input_root = CLEAN_AUDIO_DIR        # your dataset folder
output_root = AUGMENTED_AUDIO_DIR     # new processed folder

# Augmentation pipeline (mild for baby cries)
# augment = Compose([
#     PitchShift(min_semitones=-2, max_semitones=2, p=0.5),
#     TimeStretch(min_rate=0.85, max_rate=1.15, p=0.5),
#     AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.5),
#     Gain(min_gain_db=-6, max_gain_db=6, p=0.5)
# ])

# === MUCH MILDER augmentation for baby cries ===
augment_light = Compose([
    PitchShift(min_semitones=-1, max_semitones=1, p=0.3),      # Reduced from ±2
    TimeStretch(min_rate=0.95, max_rate=1.05, p=0.3),          # Reduced from 0.85-1.15
    AddGaussianNoise(min_amplitude=0.0001, max_amplitude=0.005, p=0.2),  # Reduced
])

# --- 1. Load all files + find class counts ---
class_counts = {}
file_paths = {}

for cls in os.listdir(input_root):
    class_folder = os.path.join(input_root, cls)
    if not os.path.isdir(class_folder):
        continue
    files = [os.path.join(class_folder, f) for f in os.listdir(class_folder) if f.endswith(".wav")]
    file_paths[cls] = files
    class_counts[cls] = len(files)

print("\n=== Original Class Counts ===")
for c, n in class_counts.items():
    print(f" {c}: \t{n}")

max_count = max(class_counts.values())
median_count = int(np.median(list(class_counts.values())))

# Use median instead of max to avoid over-augmenting
target_count = median_count

print(f"\nBalancing to median count: {target_count}")

# --- 2. Function to trim/pad to 3 sec ---
def fix_length(audio):
    if len(audio) > TARGET_SAMPLES:
        # Random crop instead of always taking first 3 seconds
        start = np.random.randint(0, len(audio) - TARGET_SAMPLES + 1)
        return audio[start:start + TARGET_SAMPLES]
    elif len(audio) < TARGET_SAMPLES:
        # Repeat audio if too short, then crop
        repeats = int(np.ceil(TARGET_SAMPLES / len(audio)))
        audio = np.tile(audio, repeats)
        return audio[:TARGET_SAMPLES]
    return audio


# --- 3. Process + augment to balance ---
for cls, files in file_paths.items():
    out_folder = os.path.join(output_root, cls)
    os.makedirs(out_folder, exist_ok=True)

    print(f"\nProcessing class: {cls}")
    idx = 0

    # Save original files (trimmed/padded)
    for path in tqdm(files):
        audio, sr = librosa.load(path, sr=SAMPLE_RATE)
        audio = fix_length(audio)
        sf.write(os.path.join(out_folder, f"{cls}_{idx:04d}.wav"), audio, SAMPLE_RATE)
        idx += 1

    # # Add augmented samples until balanced
    # needed = max_count - len(files)
    # print(f"Augmenting {needed} extra samples for {cls}...")

    # for i in range(needed):
    #     audio, _ = librosa.load(np.random.choice(files), sr=SAMPLE_RATE)
    #     audio = fix_length(audio)
    #     aug_audio = augment(samples=audio, sample_rate=SAMPLE_RATE)
    #     sf.write(os.path.join(out_folder, f"{cls}_aug_{i}.wav"), aug_audio, SAMPLE_RATE)

    #  Only augment if below target count
    current_count = len(files)
    if current_count < target_count:
        needed = target_count - current_count
        print(f"Augmenting {needed} samples for {cls}...")

        for i in tqdm(range(needed), desc=f"Augmenting {cls}"):
            # Pick random original file
            source_file = np.random.choice(files)
            audio, _ = librosa.load(source_file, sr=SAMPLE_RATE)
            audio = fix_length(audio)
            
            # Apply augmentation
            aug_audio = augment_light(samples=audio, sample_rate=SAMPLE_RATE)
            
            sf.write(os.path.join(out_folder, f"{cls}_aug_{i:04d}.wav"), 
                    aug_audio, SAMPLE_RATE)
    else:
        print(f"Class {cls} already has enough samples, skipping augmentation")

print("\nAugmentation complete!\n")