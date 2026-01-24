# src/predict.py
import disable_warning_tensorflow

import numpy as np
import pickle
from pathlib import Path
from tensorflow import keras

from utils import extract_features
from config import (
    MODEL_SAVE_PATH, LABEL_ENCODER_PATH, SCALER_PATH,
    AUGMENTED_AUDIO_DIR, CLEAN_AUDIO_DIR, ACTIVE_TRAINING_DIR,
    FEATURE_TYPE
)
from utils.artifact_name_resolver import (
    resolve_model_path,
    resolve_label_encoder_path,
    resolve_scaler_path,
)

def resolve_artifacts(feature_type=None, training_mode="regular", dataset_dir=None):
    if feature_type is None:
        feature_type = FEATURE_TYPE
    
    if dataset_dir is None:
        dataset_dir = ACTIVE_TRAINING_DIR
    
    model_path = resolve_model_path(feature_type, training_mode, dataset_dir)
    encoder_path = resolve_label_encoder_path(feature_type, training_mode, dataset_dir)
    scaler_path = resolve_scaler_path(feature_type, training_mode, dataset_dir)

    return model_path, encoder_path, scaler_path
"""
def resolve_artifacts(feature_type=None, training_mode="regular"):
    if feature_type is None:
        feature_type = FEATURE_TYPE

    model_path = resolve_model_path(feature_type, training_mode)
    encoder_path = resolve_label_encoder_path(feature_type, training_mode)
    scaler_path = resolve_scaler_path(feature_type, training_mode)

    return model_path, encoder_path, scaler_path
"""

def predict_baby_cry(audio_file_path, dataset_dir=None, feature_type=None):
    """
    Predict baby cry class from audio file.
    
    Args:
        audio_file_path: Path to audio file to predict
        dataset_dir: Dataset directory or stage name ("clean"/"augmented")
                    Default: uses ACTIVE_TRAINING_DIR from config
        feature_type: Feature type ('mfcc', 'mel', 'mfcc_mel', 'hybrid')
                     Default: uses FEATURE_TYPE from config
    
    Returns:
        tuple: (predicted_class, confidence, all_probabilities)
    """
    # Handle shorthand stage names
    if dataset_dir is not None:
        dataset_dir = Path(dataset_dir)
        if dataset_dir.name in ["clean", "02_clean"]:
            dataset_dir = CLEAN_AUDIO_DIR / ACTIVE_TRAINING_DIR.name
        elif dataset_dir.name in ["augmented", "03_augmented"]:
            dataset_dir = AUGMENTED_AUDIO_DIR / ACTIVE_TRAINING_DIR.name
    
    # Resolve artifact paths
    # model_path, label_encoder_path, scaler_path = resolve_artifacts(
    #     dataset_dir=dataset_dir,
    #     feature_type=feature_type
    # )

    # Resolve artifact paths
    # model_path, label_encoder_path, scaler_path = resolve_artifacts(
    #     feature_type=feature_type
    # )
    model_path, label_encoder_path, scaler_path = resolve_artifacts(
        feature_type=feature_type,
        dataset_dir=dataset_dir
    )

    
    # Use default feature type if not specified
    if feature_type is None:
        feature_type = FEATURE_TYPE
    
    # Validate model exists
    if not model_path.exists():
        print(f"ERROR: Model not found")
        print(f"  Expected path: {model_path}")
        print(f"\nAvailable models in {model_path.parent}:")
        if model_path.parent.exists():
            for f in sorted(model_path.parent.glob("model__*.keras")):
                print(f"    {f.name}")
        return None, None, None

    # Load model
    print(f"Loading model: {model_path.name}")
    model = keras.models.load_model(model_path)

    # Load label encoder
    if not label_encoder_path.exists():
        print(f"ERROR: Label encoder not found at {label_encoder_path}")
        return None, None, None
    
    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    # Load scaler if exists
    scaler = None
    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(f"Scaler loaded: {scaler_path.name}")
    else:
        print("No scaler found (not required)")
    
    # Extract features
    print(f"Extracting features ({feature_type}) from {Path(audio_file_path).name}...")
    features = extract_features(audio_file_path, feature_type=feature_type)
    
    if features is None:
        print("ERROR: Failed to extract features")
        return None, None, None

    # Reshape to (1, num_features)
    features = features.reshape(1, -1)

    # Validate feature size matches model
    expected_features = model.input_shape[-1]
    if features.shape[1] != expected_features:
        print(f"ERROR: Feature size mismatch!")
        print(f"  Model expects: {expected_features} features")
        print(f"  Extracted    : {features.shape[1]} features")
        print(f"\nThis means the feature_type '{feature_type}' doesn't match the trained model.")
        return None, None, None

    # Apply scaler if available
    if scaler is not None:
        features = scaler.transform(features)
    
    # Make prediction
    predictions = model.predict(features, verbose=0)
    predicted_class_index = np.argmax(predictions)
    predicted_class = label_encoder.inverse_transform([predicted_class_index])[0]
    confidence = predictions[0][predicted_class_index]
    
    # Display results
    print(f"\n{'='*60}")
    print(f"PREDICTION RESULTS")
    print(f"{'='*60}")
    print(f"Audio file      : {Path(audio_file_path).name}")
    print(f"Model           : {model_path.name}")
    print(f"Feature type    : {feature_type}")
    print(f"-" * 60)
    print(f"Predicted Class : {predicted_class}")
    print(f"Confidence      : {confidence:.2%}")
    
    if confidence < 0.4:
        print(f"                  (LOW CONFIDENCE WARNING)")
    
    print(f"\nAll class probabilities (sorted):")
    
    # Create and sort class probabilities
    class_probs = [
        (label_encoder.inverse_transform([i])[0], prob)
        for i, prob in enumerate(predictions[0])
    ]
    class_probs.sort(key=lambda x: x[1], reverse=True)
    
    # Display sorted probabilities
    for class_name, prob in class_probs:
        bar_length = int(prob * 40)
        bar = '█' * bar_length
        print(f"  {class_name:20s} {prob:6.2%} {bar}")
    
    print(f"{'='*60}\n")
    
    return predicted_class, confidence, predictions[0]


def print_usage():
    """Print command-line usage instructions."""
    print("\nUSAGE:")
    print("  python predict.py <audio_file> [dataset_dir] [feature_type]")
    print("\nARGUMENTS:")
    print("  audio_file    : Path to audio file to predict (required)")
    print("  dataset_dir   : Dataset directory or stage name (optional)")
    print("                  Options: 'clean', 'augmented', or full path")
    print("                  Default: uses ACTIVE_TRAINING_DIR from config")
    print("  feature_type  : Feature extraction type (optional)")
    print("                  Options: 'mfcc', 'mel', 'mfcc_mel', 'hybrid'")
    print("                  Default: uses FEATURE_TYPE from config")
    print("\nEXAMPLES:")
    print("  # Use defaults from config")
    print("  python predict.py cry.wav")
    print()
    print("  # Use clean dataset with default feature type")
    print("  python predict.py cry.wav clean")
    print()
    print("  # Use augmented dataset with mel features")
    print("  python predict.py cry.wav augmented mel")
    print()
    print("  # Use specific dataset with mfcc features")
    print("  python predict.py cry.wav data/03_augmented/dataset1_donateacry mfcc")
    print()


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("ERROR: No audio file specified")
        print_usage()
        sys.exit(1)

    audio_path = sys.argv[1]
    dataset_dir = sys.argv[2] if len(sys.argv) > 2 else None
    feature_type = sys.argv[3] if len(sys.argv) > 3 else None

    # Show configuration being used
    print(f"\n{'='*60}")
    print(f"CONFIGURATION")
    print(f"{'='*60}")
    print(f"Audio file      : {audio_path}")
    print(f"Dataset dir     : {dataset_dir if dataset_dir else f'{ACTIVE_TRAINING_DIR} (from config)'}")
    print(f"Feature type    : {feature_type if feature_type else f'{FEATURE_TYPE} (from config)'}")
    print(f"{'='*60}")

    predict_baby_cry(
        audio_path,
        dataset_dir=dataset_dir,
        feature_type=feature_type
    )