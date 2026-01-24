# src/predict.py
import disable_warning_tensorflow

import numpy as np
import pickle
from pathlib import Path
from tensorflow import keras

from utils import extract_features
from config import (
    MODEL_SAVE_PATH, LABEL_ENCODER_PATH, SCALER_PATH,
    AUGMENTED_AUDIO_DIR, ACTIVE_TRAINING_DIR,
    FEATURE_TYPE
)

def resolve_artifacts(feature_type):
    dataset_stage = AUGMENTED_AUDIO_DIR.name
    dataset_name = ACTIVE_TRAINING_DIR.name
    model_dir = MODEL_SAVE_PATH.parent

    artifact_id = f"{dataset_stage}__{dataset_name}__{feature_type}"

    model_path = model_dir / f"{MODEL_SAVE_PATH.stem}__{artifact_id}__regular.keras"
    encoder_path = model_dir / f"{LABEL_ENCODER_PATH.stem}__{artifact_id}.pkl"
    scaler_path = model_dir / f"{SCALER_PATH.stem}__{artifact_id}.pkl"

    return model_path, encoder_path, scaler_path

# def predict_baby_cry(audio_file_path, feature_type=FEATURE_TYPE, model_tag=None):
#     model_path, label_encoder_path, scaler_path = resolve_artifacts(
#         feature_type=feature_type,
#         model_tag=model_tag
#     )
def predict_baby_cry(audio_file_path, feature_type=FEATURE_TYPE):
    model_path, label_encoder_path, scaler_path = resolve_artifacts(
        feature_type=feature_type
    )

    if not model_path.exists():
        print(f"Error: Model not found for feature type '{feature_type}'")
        print(f"Expected at: {model_path}")
        return None, None, None

    # Load model and label encoder
    print("Loading model...")
    model = keras.models.load_model(model_path)

    if not label_encoder_path.exists():
        print(f"Error: Label encoder not found at {label_encoder_path}")
        return None, None, None

    with open(label_encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    
    # Load scaler if exists
    scaler = None
    if Path(scaler_path).exists():
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    
    # --------------------------------------------------
    # Extract features
    # --------------------------------------------------

    print(f"Extracting features ({feature_type}) from {audio_file_path}...")
    features = extract_features(audio_file_path, feature_type=feature_type)
    
    if features is None:
        print("Failed to extract features")
        return None, None, None

    # --------------------------------------------------
    # Reshape to (1, num_features)
    # --------------------------------------------------
    features = features.reshape(1, -1)

    # --------------------------------------------------
    # HARD SAFETY CHECK: feature size vs model input
    # --------------------------------------------------
    expected_features = model.input_shape[-1]

    if features.shape[1] != expected_features:
        print(
            f"ERROR: Feature size mismatch!\n"
            f"  Model expects : {expected_features}\n"
            f"  Got features  : {features.shape[1]}"
        )
        print("This usually means FEATURE_TYPE does not match the trained model.")
        return None, None, None

    # --------------------------------------------------
    # Apply scaler (ONLY AFTER shape is verified)
    # --------------------------------------------------
    if scaler is not None:
        features = scaler.transform(features)
    # --------------------------------------------------
    # Predict
    # --------------------------------------------------
    predictions = model.predict(features, verbose=0)
    predicted_class_index = np.argmax(predictions)
    predicted_class = label_encoder.inverse_transform([predicted_class_index])[0]
    confidence = predictions[0][predicted_class_index]
    
    if confidence < 0.4:
        print("WARNING: Low confidence prediction")

    
    # Display results
    print(f"\n{'='*50}")
    print(f"Prediction Results for: {Path(audio_file_path).name}")
    print(f"{'='*50}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}\n")
    print("All class probabilities:")

    # Create a list of (class_name, probability) tuples
    class_probs = []
    for i, prob in enumerate(predictions[0]):
        class_name = label_encoder.inverse_transform([i])[0]
        class_probs.append((class_name, prob))

    # Sort by probability in descending order
    class_probs.sort(key=lambda x: x[1], reverse=True)

    # Display sorted probabilities
    for class_name, prob in class_probs:
        print(f"  {class_name}: {prob:.2%}")

    print(f"{'='*50}\n")
    
    return predicted_class, confidence, predictions[0]

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict.py <audio_file> [model_tag] [feature_type]")
        print("Example:")
        print("  python predict.py cry.wav 03_augmented__dataset1_donateacry mfcc")
        sys.exit(1)

    audio_path = sys.argv[1]
    model_tag = sys.argv[2] if len(sys.argv) > 2 else None
    feature_type = sys.argv[3] if len(sys.argv) > 3 else FEATURE_TYPE

    predict_baby_cry(
        audio_path,
        feature_type=feature_type,
        model_tag=model_tag
    )
