# src/benchmarking/dataset_benchmark.py
"""
Dataset-level benchmark logic.

Runs training + evaluation across all configured feature types
for ONE dataset directory.
"""

from training import (
    train_regular_split,
    train_kfold,
    load_raw_data_cache,
    prepare_data_from_cache
)

import gc
from config import FEATURE_TYPES
from tensorflow import keras


def benchmark_dataset(dataset_dir, use_kfold: bool = False):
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
        print("    Failed to load dataset audio.")
        return results

    for feature_type in FEATURE_TYPES:
        print(f"\n  > Feature Type: {feature_type.upper()}")
        print(f"  {'-' * 40}")

        try:
            # Prepare data from cache
            data = prepare_data_from_cache(raw_cache, feature_type=feature_type)
            X_scaled, y_onehot, y_encoded, label_encoder, scaler = data

            if X_scaled is None:
                print(f"    Failed to prepare data for: {feature_type}")
                continue

            num_features = X_scaled.shape[1]
            num_classes = y_onehot.shape[1]
            save_suffix = f"_benchmark_{feature_type}"

            if use_kfold:
                _, metrics = train_kfold(
                    X_scaled, y_onehot, y_encoded,
                    num_features, num_classes, label_encoder,
                    save_suffix=save_suffix
                )
            else:
                _, metrics = train_regular_split(
                    X_scaled, y_onehot, y_encoded,
                    num_features, num_classes, label_encoder,
                    save_suffix=save_suffix
                )

            if metrics is None:
                print(f"    Failed training: {feature_type}")
                continue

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
            })

            print(f"    Accuracy: {metrics['test_accuracy']:.4f}")

            # Clear session to prevent TF retracing warnings and memory leaks
            keras.backend.clear_session()
            gc.collect()

        except Exception as e:
            print(f"    Error with {feature_type}: {e}")
            continue

    return results
