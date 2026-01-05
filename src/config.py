from pathlib import Path

# ==================== Training Parameters ====================
TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 10

# ==================== Audio Processing ====================
SAMPLE_RATE = 8000  # Dataset 1 already sampled at this rate
CHANNELS = 1        # Mono audio
N_MFCC = 40         # Number of MFCC coefficients
N_MELS = 40         # Number of Mel bands

# Feature extraction type: 'mfcc', 'mel', 'mfcc_mel', 'hybrid'
FEATURE_TYPES = ['mfcc', 'mel', 'mfcc_mel', 'hybrid']
FEATURE_TYPE = 'hybrid'  # Change this to switch feature types

# ==================== Audio Filters (Preprocessing) ====================
# SILENCE_THRESHOLD = "-35dB"
# SILENCE_DURATION = 0.3
# HIGHPASS_FREQ = 100
# LOWPASS_FREQ = 7500

# Audio filter thresholds - tuned for baby cry ML preprocessing
SILENCE_THRESHOLD_DB = "-50dB"  # Lower threshold to preserve quiet sounds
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
MODEL_SAVE_PATH = MODEL_DIR / "baby_cry_model.keras"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
SCALER_PATH = MODEL_DIR / "feature_scaler.pkl"

# ==================== Output Files ====================
OUTPUT_DIR = Path("outputs")

VIS_DIR = OUTPUT_DIR / "visualizations"

# ==================== Logging ====================
LOG_DIR = OUTPUT_DIR / "logs"
PREPROCESS_LOG = LOG_DIR / "preprocess_log.txt"
TRAINING_LOG = LOG_DIR / "training_log.txt"

# Ensure directories exist
for directory in [BASE_DATA_DIR, RAW_AUDIO_DIR, CLEAN_AUDIO_DIR, AUGMENTED_AUDIO_DIR,
                  TEST_RAW_DIR, TEST_CLEAN_DIR,
                  OUTPUT_DIR, VIS_DIR, LOG_DIR,
                  MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)



# MODEL_TRAINING_DIRS = [AUGMENTED_AUDIO_DIR, # priority 1
#                        CLEAN_AUDIO_DIR,     # priority 2
#                        RAW_AUDIO_DIR        # priority 3
# ]

MODEL_TRAINING_DIRS = [
    # Clean datasets (Baseline)
    # CLEAN_AUDIO_DIR / "combined_fine",
    # CLEAN_AUDIO_DIR / "combined_medium",
    # CLEAN_AUDIO_DIR / "combined_coarse",
    CLEAN_AUDIO_DIR / "combined_binary",
    # CLEAN_DATASET1_DIR,
    # CLEAN_DATASET2_DIR,
    
    # Augmented datasets (Experiment)
    # AUGMENTED_AUDIO_DIR / "combined_fine",
    # AUGMENTED_AUDIO_DIR / "combined_medium",
    # AUGMENTED_AUDIO_DIR / "combined_coarse",
    # AUGMENTED_AUDIO_DIR / "combined_binary",
    # AUGMENTED_AUDIO_DIR / "dataset1_donateacry",
    # AUGMENTED_AUDIO_DIR / "dataset2_baby_crying"
]
