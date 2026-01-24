# train.py
"""
Baby Cry Classifier - Training Script

Main entry point for training models with different configurations.
"""
import disable_warning_tensorflow
import time
import pickle
from pathlib import Path

# Import training functions
from training import (
    prepare_data,
    train_regular_split,
    train_kfold,
)
from training.training_curves import save_training_curves

# Import configuration
from config import (
    FEATURE_TYPE, ACTIVE_TRAINING_DIR, TRAINING_CURVES_DIR
)
from utils.artifact_name_resolver import (
    resolve_model_path,
    resolve_label_encoder_path,
    resolve_scaler_path,
)

BASE_PATH = ACTIVE_TRAINING_DIR


def train_model(base_path, use_kfold=False, feature_type=FEATURE_TYPE, save_curves=False, curves_dir=None):

    """
    Main training function
    
    Args:
        base_path: Path to training data
        use_kfold: If True, use K-Fold cross validation, else regular split
        feature_type: Type of features to extract ('mfcc', 'mel', 'mfcc_mel', 'hybrid')
    
    Returns:
        model: Trained model
        label_encoder: Fitted label encoder
        metrics: Dictionary of training metrics
    """

    start_time = time.time()
    
    # Step 1: Load and prepare data
    X_scaled, y_onehot, y_encoded, label_encoder, scaler = prepare_data(base_path, feature_type)
    
    if X_scaled is None:
        return None, None, None
    
    num_features = X_scaled.shape[1]
    num_classes = y_onehot.shape[1]
    
    training_mode = "kfold" if use_kfold else "regular"
    model_path = resolve_model_path(feature_type, training_mode, base_path)
    # model_path = resolve_model_path(feature_type, training_mode)

    print(f"\nModel Configuration:")
    print(f"  Features: {num_features}")
    print(f"  Classes: {num_classes}")
    print(f"  Training method: {'K-Fold CV' if use_kfold else 'Train-Test Split'}")
    
    # Step 2: Train using selected method
    if use_kfold:
        model, metrics, history = train_kfold(
            X_scaled, y_onehot, y_encoded, 
            num_features, num_classes, label_encoder,
            model_path=model_path
        )
    else:
        model, metrics, history = train_regular_split(
            X_scaled, y_onehot, y_encoded,
            num_features, num_classes, label_encoder,
            model_path=model_path
        )
    
    # Step 3: Add training time to metrics
    metrics['training_time'] = time.time() - start_time
    
    # Step 4: Save scaler and label encoder
    # label_encoder_path = resolve_label_encoder_path(feature_type)
    # scaler_path = resolve_scaler_path(feature_type)
    label_encoder_path = resolve_label_encoder_path(feature_type, training_mode, base_path)
    scaler_path = resolve_scaler_path(feature_type, training_mode, base_path)
    
    with open(label_encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n>> Label encoder saved to {label_encoder_path}")
    print(f">> Feature scaler saved to {scaler_path}")
    print(f"\nTotal training time: {metrics['training_time']:.2f} seconds")

    if save_curves and history is not None:
        save_training_curves(
            history,
            curves_dir,
            run_id=model_path.stem
        )

    return model, label_encoder, metrics, history


# ==================== Command Line Interface ====================
if __name__ == "__main__":
    import sys
    
    # Help message
    if '--help' in sys.argv or '-h' in sys.argv:
        print("""
Usage: python train.py [OPTIONS]

Options:
  --kfold              Use K-Fold cross validation (5 folds)
  
  --feature TYPE       Feature extraction type:
  --f TYPE               - mfcc      : MFCC only (40 features)
  -f TYPE                - mel       : Mel Spectrogram (40 features)  
  -feature TYPE          - mfcc_mel  : MFCC + Mel (80 features)
                         - hybrid    : All features (96 features) [default]
  
  --help, -h           Show this help message

Examples:
  python train.py                    # Regular split, hybrid features
  python train.py -f mfcc            # Regular split, MFCC only
  python train.py --kfold            # K-Fold, hybrid features
  python train.py --kfold -f mfcc    # K-Fold, MFCC only
        """)
        sys.exit(0)
    
    def get_arg_value(flags, default=None):
        """Get value for any of the given flags"""
        for flag in flags:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
        return default
    
    # Parse command line arguments
    use_kfold = '--kfold' in sys.argv
    feature_type = get_arg_value(['--feature', '--f', '-f', '-feature'], default=FEATURE_TYPE)
    
    # Print configuration
    print("\n" + "="*70)
    print("BABY CRY CLASSIFIER - TRAINING")
    print("="*70)
    print(f"Configuration:")
    print(f"  Feature type: {feature_type}")
    print(f"  Training method: {'K-Fold Cross Validation' if use_kfold else 'Train-Test Split'}")
    print(f"  Data path: {BASE_PATH}")
    print("="*70 + "\n")
    
    model, label_encoder, metrics, _ = train_model(
        BASE_PATH,
        use_kfold=use_kfold,
        feature_type=feature_type,
        save_curves=True,
        curves_dir=TRAINING_CURVES_DIR
    )
    
    # Print final status
    if model is not None:
        print(">> TRAINING COMPLETE")
    else:
        print(">> TRAINING FAILED")