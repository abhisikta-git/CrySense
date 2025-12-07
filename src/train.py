import disable_warning_tensorflow

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from utils import features_extractor, log
from config import (
    MODEL_SAVE_PATH, LABEL_ENCODER_PATH, SCALER_PATH,
    TEST_SIZE, RANDOM_STATE, BATCH_SIZE, EPOCHS, TRAINING_LOG,
    FEATURE_TYPE, CLEAN_AUDIO_DIR
)

BASE_PATH = CLEAN_AUDIO_DIR


# ==================== Data Loading ====================
def load_data_from_folders(base_path, feature_type=FEATURE_TYPE):
    """Load audio files from subfolders and extract features"""
    extracted_features = []
    
    if not base_path.exists():
        print(f"ERROR: Base path does not exist: {base_path}")
        return extracted_features
    
    categories = [d for d in base_path.iterdir() if d.is_dir()]
    print(f"Found {len(categories)} categories: {[c.name for c in categories]}")
    print(f"Using feature type: {feature_type}")
    
    for category_folder in categories:
        category_name = category_folder.name
        audio_files = list(category_folder.glob('*.wav'))
        
        print(f"\nProcessing category: {category_name} ({len(audio_files)} files)")
        
        success_count = 0
        for audio_file in tqdm(audio_files, desc=category_name):
            features = features_extractor(audio_file, feature_type=feature_type)
            if features is not None:
                extracted_features.append([features, category_name])
                success_count += 1
        
        print(f"  Successfully extracted: {success_count}/{len(audio_files)} files")
    
    return extracted_features


def prepare_data(base_path, feature_type=FEATURE_TYPE):
    """
    Load and prepare data for training
    Returns: X_scaled, y_onehot, y_encoded, label_encoder, scaler
    """
    print("Loading and extracting features...")
    extracted_features = load_data_from_folders(base_path, feature_type=feature_type)
    
    if len(extracted_features) == 0:
        print("No features extracted. Check your data path.")
        return None, None, None, None, None
    
    # Create DataFrame
    extracted_features_df = pd.DataFrame(extracted_features, columns=['feature', 'class'])
    print(f"\nTotal samples: {len(extracted_features_df)}")
    print(f"Class distribution:\n{extracted_features_df['class'].value_counts()}")
    
    # Prepare data
    X = np.array(extracted_features_df['feature'].tolist())
    y = np.array(extracted_features_df['class'].tolist())
    
    # Normalize features
    print("\nNormalizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"Feature shape after scaling: {X_scaled.shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_onehot = pd.get_dummies(y_encoded).values
    
    return X_scaled, y_onehot, y_encoded, label_encoder, scaler


# ==================== Model Building ====================
def build_model(num_features, num_classes, learning_rate=0.001):
    """Build the neural network model"""
    model = keras.Sequential([
        layers.Input(shape=(num_features,)),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks(model_path):
    """Get all training callbacks"""
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=25,
        restore_best_weights=True,
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        model_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.00001,
        verbose=1
    )
    
    return [early_stop, checkpoint, reduce_lr]


# ==================== Training Methods ====================
def train_regular_split(X_scaled, y_onehot, y_encoded, num_features, num_classes, save_suffix=""):
    """Train with regular train-test split"""
    
    print("\n" + "="*70)
    print("TRAINING WITH REGULAR TRAIN-TEST SPLIT")
    print("="*70)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_onehot, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE, 
        stratify=y_encoded
    )
    
    print(f"\nTraining set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # Build model
    model = build_model(num_features, num_classes)
    
    # Model path
    # model_path = MODEL_SAVE_PATH.replace('.keras', f'{save_suffix}.keras')
    model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}.keras"
    
    # Get callbacks
    callbacks = get_callbacks(model_path)
    
    # Train
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    train_accuracy = history.history['accuracy'][-1]
    train_loss = history.history['loss'][-1]
    
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"{'='*70}")
    
    # Load best model
    model = keras.models.load_model(model_path)
    
    # Collect metrics
    metrics = {
        'test_accuracy': test_accuracy,
        'test_loss': test_loss,
        'train_accuracy': train_accuracy,
        'train_loss': train_loss,
        'num_features': num_features,
        'epochs_trained': len(history.history['loss'])
    }
    
    return model, metrics


def train_kfold(X_scaled, y_onehot, y_encoded, num_features, num_classes, save_suffix="", n_splits=5):
    """Train with K-Fold cross validation"""
    
    print("\n" + "="*70)
    print(f"TRAINING WITH {n_splits}-FOLD CROSS VALIDATION")
    print("="*70)
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    fold_losses = []
    best_model = None
    best_accuracy = 0
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y_encoded)):
        print(f"\n{'='*70}")
        print(f"FOLD {fold + 1}/{n_splits}")
        print(f"{'='*70}")
        
        # Split data
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y_onehot[train_idx], y_onehot[val_idx]
        
        print(f"Train: {X_train.shape}, Validation: {X_val.shape}")
        
        # Build fresh model for each fold
        model = build_model(num_features, num_classes)
        
        # Model path for this fold
        fold_model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}_fold{fold+1}.keras"
        
        # Callbacks
        callbacks = get_callbacks(fold_model_path)
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Load best model from this fold
        model = keras.models.load_model(fold_model_path)
        
        # Evaluate
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        fold_scores.append(val_acc)
        fold_losses.append(val_loss)
        
        print(f"\nFold {fold + 1} Results:")
        print(f"  Validation Accuracy: {val_acc:.4f}")
        print(f"  Validation Loss: {val_loss:.4f}")
        
        # Keep best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_model = model
            best_fold = fold + 1
            print(f"  ✓ New best model!")
    
    # Summary
    mean_acc = np.mean(fold_scores)
    std_acc = np.std(fold_scores)
    mean_loss = np.mean(fold_losses)
    
    print(f"\n{'='*70}")
    print(f"K-FOLD CROSS VALIDATION RESULTS")
    print(f"{'='*70}")
    print(f"Fold Accuracies: {[f'{s:.4f}' for s in fold_scores]}")
    print(f"Mean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Mean Loss: {mean_loss:.4f}")
    print(f"Best Fold: {best_fold} (Accuracy: {best_accuracy:.4f})")
    print(f"{'='*70}")
    
    # Save best model with final name
    final_model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}.keras"

    best_model.save(final_model_path)
    print(f"\n✓ Best model saved to {final_model_path}")
    
    # Collect metrics
    metrics = {
        'test_accuracy': mean_acc,
        'test_loss': mean_loss,
        'train_accuracy': None,
        'train_loss': None,
        'num_features': num_features,
        'kfold_mean': mean_acc,
        'kfold_std': std_acc,
        'kfold_scores': fold_scores,
        'best_fold': best_fold,
        'best_accuracy': best_accuracy
    }
    
    return best_model, metrics


# ==================== Main Training Function ====================
def train_model(base_path, use_kfold=False, feature_type=FEATURE_TYPE, save_suffix=""):
    """
    Main training function
    
    Args:
        base_path: Path to training data
        use_kfold: If True, use K-Fold cross validation, else regular split
        feature_type: Type of features to extract ('mfcc', 'mel', 'mfcc_mel', 'hybrid')
        save_suffix: Suffix to add to saved model files
    
    Returns:
        model: Trained model
        label_encoder: Fitted label encoder
        metrics: Dictionary of training metrics
    """
    start_time = time.time()
    
    # Prepare data
    X_scaled, y_onehot, y_encoded, label_encoder, scaler = prepare_data(base_path, feature_type)
    
    if X_scaled is None:
        return None, None, None
    
    num_features = X_scaled.shape[1]
    num_classes = y_onehot.shape[1]
    
    print(f"\nModel Configuration:")
    print(f"  Features: {num_features}")
    print(f"  Classes: {num_classes}")
    print(f"  Training method: {'K-Fold CV' if use_kfold else 'Train-Test Split'}")
    
    # Train using selected method
    if use_kfold:
        model, metrics = train_kfold(X_scaled, y_onehot, y_encoded, 
                                      num_features, num_classes, save_suffix)
    else:
        model, metrics = train_regular_split(X_scaled, y_onehot, y_encoded,
                                              num_features, num_classes, save_suffix)
    
    # Add training time to metrics
    metrics['training_time'] = time.time() - start_time
    
    # Save scaler and label encoder
    # label_encoder_path = LABEL_ENCODER_PATH.replace('.pkl', f'{save_suffix}.pkl')
    # scaler_path = SCALER_PATH.replace('.pkl', f'{save_suffix}.pkl')
    label_encoder_path = LABEL_ENCODER_PATH.parent / f"{LABEL_ENCODER_PATH.stem}{save_suffix}.pkl"
    scaler_path = SCALER_PATH.parent / f"{SCALER_PATH.stem}{save_suffix}.pkl"

    
    with open(label_encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✓ Label encoder saved to {label_encoder_path}")
    print(f"✓ Feature scaler saved to {scaler_path}")
    print(f"\nTotal training time: {metrics['training_time']:.2f} seconds")
    
    return model, label_encoder, metrics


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
    
    # Parse arguments
    use_kfold = '--kfold' in sys.argv
    feature_type = get_arg_value(['--feature', '--f', '-f', '-feature'], default=FEATURE_TYPE)
    
    print("\n" + "="*70)
    print("BABY CRY CLASSIFIER - TRAINING")
    print("="*70)
    print(f"Configuration:")
    print(f"  Feature type: {feature_type}")
    print(f"  Training method: {'K-Fold Cross Validation' if use_kfold else 'Train-Test Split'}")
    print(f"  Data path: {BASE_PATH}")
    print("="*70 + "\n")
    
    # Train
    model, label_encoder, metrics = train_model(
        BASE_PATH, 
        use_kfold=use_kfold, 
        feature_type=feature_type
    )
    
    if model is not None:
        # print("\n" + "="*70)
        print("✓ TRAINING COMPLETE")
        # print("="*70)
    else:
        # print("\n" + "="*70)
        print("✗ TRAINING FAILED")
        # print("="*70)