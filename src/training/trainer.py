# training/trainer.py
"""Training methods: regular split and k-fold cross validation"""

import numpy as np
import time
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .model_builder import build_model, get_callbacks
from .evaluator import evaluate_classwise_metrics
from config import (
    MODEL_SAVE_PATH, TEST_SIZE, RANDOM_STATE, BATCH_SIZE, EPOCHS
)


def train_regular_split(X_scaled, y_onehot, y_encoded, num_features, num_classes, 
                        label_encoder, save_suffix=""):
    """
    Train model with regular train-test split
    
    Args:
        X_scaled: Normalized feature matrix
        y_onehot: One-hot encoded labels
        y_encoded: Integer encoded labels (for stratification)
        num_features: Number of input features
        num_classes: Number of output classes
        label_encoder: Fitted label encoder (for class names)
        save_suffix: Suffix to add to saved model filename
    
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    
    print("\n" + "="*70)
    print("TRAINING WITH REGULAR TRAIN-TEST SPLIT")
    print("="*70)
    
    # Split data into train and test sets (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_onehot, 
        test_size=TEST_SIZE,      # 20% for testing
        random_state=RANDOM_STATE,
        stratify=y_encoded        # Keep class proportions
    )
    
    print(f"\nTraining set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # Build fresh model
    model = build_model(num_features, num_classes)
    
    # Determine model save path
    model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}.keras"
    
    # Get callbacks (early stopping, checkpointing, learning rate reduction)
    callbacks = get_callbacks(model_path)
    
    # Calculate class weights
    # Cleaner way:
    y_integers = np.argmax(y_train, axis=1)
    unique_classes = np.unique(y_integers)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_integers
    )
    class_weights = dict(zip(unique_classes, weights))
    
    # print(f"Class weights: {class_weights}")

    # Train the model
    print("\nTraining model...")
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    training_time = time.time() - start_time
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    train_accuracy = history.history['accuracy'][-1]
    train_loss = history.history['loss'][-1]
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"{'='*70}")
    
    # Load best model (saved by checkpoint callback)
    model = keras.models.load_model(model_path)
    
    # Evaluate class-wise performance
    evaluate_classwise_metrics(model, X_test, y_test, label_encoder)
    
    # Collect metrics for reporting
    metrics = {
        'test_accuracy': test_accuracy,
        'test_loss': test_loss,
        'train_accuracy': train_accuracy,
        'train_loss': train_loss,
        'num_features': num_features,
        'train_loss': train_loss,
        'num_features': num_features,
        'epochs_trained': len(history.history['loss']),
        'training_time': training_time,
        'model_path': str(model_path)
    }
    
    return model, metrics


def train_kfold(X_scaled, y_onehot, y_encoded, num_features, num_classes, 
                label_encoder, save_suffix="", n_splits=5):
    """
    Train model with K-Fold cross validation
    
    Args:
        X_scaled: Normalized feature matrix
        y_onehot: One-hot encoded labels
        y_encoded: Integer encoded labels (for stratification)
        num_features: Number of input features
        num_classes: Number of output classes
        label_encoder: Fitted label encoder (for class names)
        save_suffix: Suffix to add to saved model filename
        n_splits: Number of folds (default: 5)
    
    Returns:
        Tuple of (best_model, metrics_dict)
    """
    
    print("\n" + "="*70)
    print(f"TRAINING WITH {n_splits}-FOLD CROSS VALIDATION")
    print("="*70)
    
    # Initialize k-fold splitter
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    # Track results across folds
    fold_scores = []
    fold_losses = []
    best_model = None
    best_accuracy = 0
    best_fold = 0
    
    # Train on each fold
    start_time = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y_encoded)):
        print(f"\n{'='*70}")
        print(f"FOLD {fold + 1}/{n_splits}")
        print(f"{'='*70}")
        
        # Split data for this fold
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y_onehot[train_idx], y_onehot[val_idx]
        
        print(f"Train: {X_train.shape}, Validation: {X_val.shape}")
        
        # Build fresh model for each fold
        model = build_model(num_features, num_classes)
        
        # Model path for this fold
        fold_model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}_fold{fold+1}.keras"
        
        # Get callbacks
        callbacks = get_callbacks(fold_model_path)
        
        # Calculate class weights for this fold
        y_train_int = np.argmax(y_train, axis=1)
        unique_classes = np.unique(y_train_int)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=unique_classes,
            y=y_train_int
        )
        class_weights = dict(zip(unique_classes, weights))

        # Train
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        # Load best model from this fold
        model = keras.models.load_model(fold_model_path)
        
        # Evaluate on validation set
        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        fold_scores.append(val_acc)
        fold_losses.append(val_loss)
        
        print(f"\nFold {fold + 1} Results:")
        print(f"  Validation Accuracy: {val_acc:.4f}")
        print(f"  Validation Loss: {val_loss:.4f}")
        
        # Keep track of best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_model = model
            best_fold = fold + 1
            print(f"  >> New best model!")
    
    # Calculate statistics across all folds
    mean_acc = np.mean(fold_scores)
    std_acc = np.std(fold_scores)
    mean_loss = np.mean(fold_losses)
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"K-FOLD CROSS VALIDATION RESULTS")
    print(f"{'='*70}")
    print(f"Fold Accuracies: {[f'{s:.4f}' for s in fold_scores]}")
    print(f"Mean Accuracy: {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"Mean Loss: {mean_loss:.4f}")
    print(f"Best Fold: {best_fold} (Accuracy: {best_accuracy:.4f})")
    print(f"{'='*70}")
    
    # Save best model with final name
    # Save best model with final name
    final_model_path = MODEL_SAVE_PATH.parent / f"{MODEL_SAVE_PATH.stem}{save_suffix}.keras"
    best_model.save(final_model_path)
    print(f"\n>> Best model saved to {final_model_path}")

    training_time = time.time() - start_time
    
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
        'best_fold': best_fold,
        'best_accuracy': best_accuracy,
        'training_time': training_time,
        'model_path': str(final_model_path)
    }
    
    return best_model, metrics