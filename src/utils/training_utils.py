# src/utils/training_utils.py

from config import MODEL_TRAINING_DIRS

def get_training_folder():
    for d in MODEL_TRAINING_DIRS:
        if d.exists() and any(d.iterdir()):
            print(f"Using training folder: {d}")
            return d

    raise FileNotFoundError("No non-empty training folder found.")
