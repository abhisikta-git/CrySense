from pathlib import Path

# ==================== Augmentation Target Policy ====================

# How to choose target sample count per class
# Options: "mean", "median", "max", "percentile_?" (eg: percentile_75)
AUGMENT_TARGET_STRATEGY = "mean"

# Safety bounds
AUGMENT_MIN_SAMPLES = 50      # never go below this
AUGMENT_MAX_SAMPLES = None    # or e.g. 500 to cap explosion

# Audio Length Policy

TARGET_DURATION_SEC = 3          # seconds
# options: "random_crop", "center_crop", "tile"
# FIX_LENGTH_STRATEGY = "random_crop"  
FIX_LENGTH_STRATEGY = "center_crop"


MIN_DURATION_SEC = 0.5  # Skip files shorter than this

# ==================== Training Parameters ====================
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 100
KFOLD_SPLITS = 5

# ==================== Audio Processing ====================
SAMPLE_RATE = 8000  # Dataset 1 already sampled at this rate
CHANNELS = 1        # Mono audio
N_MFCC = 40         # Number of MFCC coefficients
N_MELS = 40         # Number of Mel bands

# Feature extraction type: 'mfcc', 'mel', 'mfcc_mel', 'hybrid'
FEATURE_TYPES = ['mfcc', 'mel', 'mfcc_mel', 'hybrid']
FEATURE_TYPE = 'mfcc'  # Change this to switch feature types

# ==================== Audio Filters (Preprocessing) ====================
# SILENCE_THRESHOLD = "-35dB"
# SILENCE_DURATION = 0.3
# HIGHPASS_FREQ = 100
# LOWPASS_FREQ = 7500

# Audio filter thresholds - tuned for baby cry ML preprocessing
SILENCE_THRESHOLD_DB = "-40dB"  # Lower threshold to preserve quiet sounds
# SILENCE_DURATION_SEC = 2.0      # Only trim long silences (2+ seconds)
SILENCE_DURATION_SEC = 1.0      # Only trim long silences (2+ seconds)
HIGHPASS_FREQ_HZ = 200          # Remove rumble while keeping cry fundamentals
LOWPASS_FREQ_HZ = 8000          # Preserve upper harmonics of baby cries


# ==================== Directories ====================
BASE_DATA_DIR = Path("data")

# Training data pipeline
RAW_AUDIO_DIR = BASE_DATA_DIR / "01_raw_original"       # Original dataset (never modified)
CLEAN_AUDIO_DIR = BASE_DATA_DIR / "02_clean"            # After preprocessing
AUGMENTED_AUDIO_DIR = BASE_DATA_DIR / "03_augmented"    # After augmentation

# Testing data pipeline
TEST_RAW_DIR = BASE_DATA_DIR / "04_test_raw"            # New test recordings (unprocessed)
TEST_CLEAN_DIR = BASE_DATA_DIR / "05_test_clean"        # Test recordings after cleaning

# ==================== DATASETS ====================

# Raw datasets
DATASET1_RAW_DIR = RAW_AUDIO_DIR / "dataset1_donateacry"
DATASET2_RAW_DIR = RAW_AUDIO_DIR / "dataset2_baby_crying"

# Preprocessed datasets
CLEAN_DATASET1_DIR = CLEAN_AUDIO_DIR / "dataset1_donateacry"
CLEAN_DATASET2_DIR = CLEAN_AUDIO_DIR / "dataset2_baby_crying"

# Active grouping strategy ('fine', 'medium', 'coarse', 'binary')
# ACTIVE_STRATEGY = 'fine'

# Active combined directory based on strategy
# CLEAN_COMBINED_DIR = CLEAN_AUDIO_DIR / f"combined_{ACTIVE_STRATEGY}"

# ==================== Model Files ====================
MODEL_DIR = Path("models")
MODEL_SAVE_PATH = MODEL_DIR / "model.keras"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
SCALER_PATH = MODEL_DIR / "feature_scaler.pkl"

# ==================== Output Files ====================
OUTPUT_DIR = Path("outputs")

# ==================== Benchmark Output ====================
BENCHMARKS_DIR = OUTPUT_DIR / "benchmarks"
BENCHMARKS_DIR = OUTPUT_DIR / "benchmarks"
CONFUSION_MATRIX_DIRNAME = "confusion_matrices"  # Under visualization folder

# ==================== Visualization Directories ====================
VIS_DIR = OUTPUT_DIR / "visualizations"
TRAINING_CURVES_DIR = VIS_DIR / "training_curves"

# ==================== Logging ====================
LOG_DIR = OUTPUT_DIR / "logs"
PREPROCESS_LOG = LOG_DIR / "preprocess_log.txt"
TRAINING_LOG = LOG_DIR / "training_log.txt"

# ==================== Active Training Dataset ====================

ACTIVE_TRAINING_DIR = AUGMENTED_AUDIO_DIR / "dataset1_donateacry"

MODEL_TRAINING_DIRS = [
    # Clean datasets (Baseline)
    # CLEAN_AUDIO_DIR / "combined_fine",
    # CLEAN_AUDIO_DIR / "combined_medium",
    # CLEAN_AUDIO_DIR / "combined_coarse",
    # CLEAN_AUDIO_DIR / "combined_binary",
    CLEAN_AUDIO_DIR / "dataset1_donateacry",
    # CLEAN_AUDIO_DIR / "dataset2_baby_crying",
    # CLEAN_DATASET1_DIR,
    # CLEAN_DATASET2_DIR,
    
    # Augmented datasets (Experiment)
    # AUGMENTED_AUDIO_DIR / "combined_fine",
    # AUGMENTED_AUDIO_DIR / "combined_medium",
    # AUGMENTED_AUDIO_DIR / "combined_coarse",
    # AUGMENTED_AUDIO_DIR / "combined_binary",
    AUGMENTED_AUDIO_DIR / "dataset1_donateacry",
    # AUGMENTED_AUDIO_DIR / "dataset2_baby_crying"
]

# ==================== Benchmark Output Layout ====================

PER_DATASET_METRICS_DIRNAME = "per_dataset_metrics"

