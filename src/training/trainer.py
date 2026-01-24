# src/training/trainer.py
"""Training methods: regular split and k-fold cross validation"""

import numpy as np
import time
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from .model_builder import build_model, get_callbacks
from .model_evaluator import evaluate_classwise_metrics
from config import (
    LEARNING_RATE, TEST_SIZE, RANDOM_STATE, BATCH_SIZE, EPOCHS, KFOLD_SPLITS
)


# -------------------------------------------------
# Helper functions (common logic only)
# -------------------------------------------------

def _compute_class_weights(y_onehot):
    """
    Compute balanced class weights from one-hot encoded labels.
    """
    y_int = np.argmax(y_onehot, axis=1)
    unique_classes = np.unique(y_int)
    weights = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=y_int
    )
    return dict(zip(unique_classes, weights))


def _build_train_and_load_model(
    X_train,
    y_train,
    X_val,
    y_val,
    num_features,
    num_classes,
    model_path
):
    """
    Common model lifecycle:
    build -> callbacks -> class weights -> train -> load best model
    """
    # Build fresh model
    model = build_model(num_features, num_classes)

    # Get callbacks (early stopping, checkpointing, learning rate reduction)
    callbacks = get_callbacks(model_path)

    # Calculate class weights
    class_weights = _compute_class_weights(y_train)

    # Train the model
    start_time = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    training_time = time.time() - start_time

    # Load best model (saved by checkpoint callback)
    model = keras.models.load_model(model_path)

    return model, history, training_time


# -------------------------------------------------
# Training strategies
# -------------------------------------------------

def train_regular_split(X_scaled, y_onehot, y_encoded, num_features, num_classes, label_encoder, model_path):
    """
    Train model with regular train-test split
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
    
    # Determine model save path

    # Build, train and load model
    model, history, training_time = _build_train_and_load_model(
        X_train,
        y_train,
        X_test,
        y_test,
        num_features,
        num_classes,
        model_path
    )
    
    # Evaluate on test set
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    train_accuracy = history.history['accuracy'][-1]
    train_loss = history.history['loss'][-1]

    # --------------------------------------------------
    # Generate predictions for confusion matrix & logs
    # --------------------------------------------------
    y_pred_probs = model.predict(X_test, verbose=0)

    # Convert probabilities to class indices
    y_pred_encoded = y_pred_probs.argmax(axis=1)
    y_true_encoded = y_test.argmax(axis=1)

    # Decode to original class labels
    y_pred = label_encoder.inverse_transform(y_pred_encoded)
    y_true = label_encoder.inverse_transform(y_true_encoded)

    
    # Print summary
    print(f"\n{'='*70}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*70}")
    print(f"Train Accuracy: {train_accuracy:.4f}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"{'='*70}")
    
    # Evaluate class-wise performance
    report_dict, cm = evaluate_classwise_metrics(
        model, X_test, y_test, label_encoder
    )
    
    # Collect metrics for reporting
    metrics = {
        'test_accuracy': test_accuracy,
        'test_loss': test_loss,
        'train_accuracy': train_accuracy,
        'train_loss': train_loss,
        'num_features': num_features,
        'epochs_trained': len(history.history['loss']),
        'training_time': training_time,
        'model_path': str(model_path),
        'training_strategy': 'regular',
        'classification_report': report_dict,

        # predictions
        'y_true': y_true.tolist(),
        'y_pred': y_pred.tolist(),
        'labels': label_encoder.classes_.tolist(),

        # hyperparameters
        'hyperparameters': {
            'learning_rate': LEARNING_RATE,
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'test_size': TEST_SIZE,
            'random_state': RANDOM_STATE
        }
    }
    return model, metrics, history


def train_kfold(X_scaled, y_onehot, y_encoded, num_features, num_classes, label_encoder, model_path, n_splits=KFOLD_SPLITS):
    """
    Train model with K-Fold cross validation
    """
    
    print("\n" + "="*70)
    print(f"TRAINING WITH {n_splits}-FOLD CROSS VALIDATION")
    print("="*70)
    
    # Initialize k-fold splitter
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    # Track results across folds
    fold_scores = []
    fold_losses = []
    best_model = None
    best_accuracy = 0
    best_fold = 0

    # --------------------------------------------------
    # Temporary checkpoint path (overwritten every fold)
    # --------------------------------------------------
    # temp_model_path = (
    #     MODEL_SAVE_PATH.parent
    #     / f"{MODEL_SAVE_PATH.stem}{save_suffix}__kfold_tmp.keras"
    # )
    temp_model_path = model_path.with_name(
        model_path.stem + "__kfold_tmp.keras"
    )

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


        # Build, train and load model
        model, _, _ = _build_train_and_load_model(
            X_train,
            y_train,
            X_val,
            y_val,
            num_features,
            num_classes,
            temp_model_path
        )
        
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
    final_model_path = model_path

    best_model.save(final_model_path)
    print(f"\n>> Best model saved to {final_model_path}")

    training_time = time.time() - start_time
    
    # Clean up temporary k-fold checkpoint
    if temp_model_path.exists():
        temp_model_path.unlink()

    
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
        'best_accuracy': best_accuracy,
        'training_time': training_time,
        'model_path': str(final_model_path),
        'training_strategy': 'kfold',
        
        # predictions
        'y_true': None,
        'y_pred': None,
        'labels': label_encoder.classes_.tolist(),

        # hyperparameters
        'hyperparameters': {
            'learning_rate': LEARNING_RATE,
            'batch_size': BATCH_SIZE,
            'epochs': EPOCHS,
            'kfold_splits': KFOLD_SPLITS,
            'random_state': RANDOM_STATE
        }
    }
    return best_model, metrics, None
