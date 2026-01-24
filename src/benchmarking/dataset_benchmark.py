# src/benchmarking/dataset_benchmark.py
"""
Dataset-level benchmark logic.

Runs training + evaluation across all configured feature types
for ONE dataset directory.
"""

import gc
from pathlib import Path

from tensorflow import keras
import pickle

from config import FEATURE_TYPES
from training import (
    train_regular_split,
    train_kfold,
    load_raw_data_cache,
    prepare_data_from_cache,
)
from utils.artifact_name_resolver import (
    resolve_model_path,
    resolve_label_encoder_path,
    resolve_scaler_path,
)


def benchmark_dataset(dataset_dir, use_kfold: bool = False, save_artifacts: bool = False):
    """
    Benchmark a single dataset directory across feature types.

    Args:
        dataset_dir: Path to dataset directory
        use_kfold: Whether to use k-fold validation

    Returns:
        List of result dictionaries
    """
    results = []

    # Load raw audio cache ONCE
    print("  Caching dataset audio in memory...")
    raw_cache = load_raw_data_cache(dataset_dir)
    
    if not raw_cache:
        print("  [FAIL] Failed to load dataset audio")
        return results

    for feature_type in FEATURE_TYPES:
        print(f"\n  > Feature Type: {feature_type.upper()}")
        print(f"  {'-' * 40}")

        try:
            # Prepare data from cache
            data = prepare_data_from_cache(raw_cache, feature_type=feature_type)
            X_scaled, y_onehot, y_encoded, label_encoder, scaler = data

            if X_scaled is None:
                print(f"    [SKIP] Data preparation failed for: {feature_type}")
                continue

            num_features = X_scaled.shape[1]
            num_classes = y_onehot.shape[1]

            # Resolve artifact path ONCE
            training_mode = "kfold" if use_kfold else "regular"
            model_path = resolve_model_path(
                feature_type=feature_type,
                training_mode=training_mode,
                dataset_dir=dataset_dir
            )

            print(f"    Model path: {model_path}")

            if use_kfold:
                _, metrics, _ = train_kfold(
                    X_scaled, y_onehot, y_encoded,
                    num_features, num_classes, label_encoder,
                    model_path=model_path,
                )
            else:
                _, metrics, _ = train_regular_split(
                    X_scaled, y_onehot, y_encoded,
                    num_features, num_classes, label_encoder,
                    model_path=model_path,
                )

            if metrics is None:
                print(f"    [FAIL] Training returned no metrics for: {feature_type}")
                continue

            # ------------------------------------------------------------
            # Optional: save label encoder and feature scaler
            # ------------------------------------------------------------
            if save_artifacts:
                artifacts_dir = model_path.parent
                artifacts_dir.mkdir(parents=True, exist_ok=True)

                encoder_path = resolve_label_encoder_path(
                    feature_type=feature_type,
                    training_mode=training_mode,
                    dataset_dir=dataset_dir
                )

                scaler_path = resolve_scaler_path(
                    feature_type=feature_type,
                    training_mode=training_mode,
                    dataset_dir=dataset_dir
                )
                
                with open(encoder_path, "wb") as f:
                    pickle.dump(label_encoder, f)

                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)

                print(f"    Saved label encoder -> {encoder_path.name}")
                print(f"    Saved feature scaler -> {scaler_path.name}")

            results.append({
                "dataset": dataset_dir.name,
                "data_source": dataset_dir.parent.name,
                "feature_type": feature_type,
                "test_accuracy": metrics["test_accuracy"],
                "test_loss": metrics["test_loss"],
                "train_accuracy": metrics.get("train_accuracy"),
                "train_loss": metrics.get("train_loss"),
                "num_features": metrics["num_features"],
                "training_time": metrics.get("training_time"),
                "epochs_trained": metrics.get("epochs_trained"),
                "model_path": metrics.get("model_path"),
                "kfold_mean": metrics.get("kfold_mean"),
                "kfold_std": metrics.get("kfold_std"),
                "classification_report": metrics.get("classification_report"),
                
                "y_true": metrics.get("y_true"),
                "y_pred": metrics.get("y_pred"),
                "labels": metrics.get("labels"),
            })

            print(f"    Accuracy: {metrics['test_accuracy']:.4f}")

            # Clear session to prevent TF retracing warnings and memory leaks
            keras.backend.clear_session()
            gc.collect()

        except Exception as e:
            print(f"    [ERROR] {feature_type}: {e}")
            continue

    return results
