# src/benchmarking/reports.py
"""
Reporting utilities for benchmarking.
Handles CSV, JSON, and TXT outputs.
"""

import json
import pandas as pd
from datetime import datetime
from pathlib import Path

from config import OUTPUT_DIR, SAMPLE_RATE


def generate_dataset_report(results, dataset_name, run_dir, use_kfold):
    """
    Generate CSV, JSON, and TXT reports for ONE dataset.
    """
    # Per-dataset summary reports are intentionally disabled.
    # Class-wise metrics are saved via class_stats.py
    return

    
    # df = pd.DataFrame(results).sort_values("test_accuracy", ascending=False)
    df = pd.DataFrame(results).drop(columns=["classification_report"], errors="ignore") \
                          .sort_values("test_accuracy", ascending=False)

    timestamp = run_dir.name
    
    # CSV
    df.to_csv(out_dir / f"benchmark_{timestamp}.csv", index=False)

    # JSON
    with open(out_dir / f"benchmark_{timestamp}.json", "w") as f:
        json.dump(results, f, indent=2)

    # TXT
    best = df.iloc[0]
    with open(out_dir / f"benchmark_{timestamp}.txt", "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f"BENCHMARK RESULTS - {dataset_name.upper()}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Date: {datetime.now()}\n")
        f.write(f"Sample Rate: {SAMPLE_RATE} Hz\n")
        f.write(f"K-Fold: {use_kfold}\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\nBEST MODEL\n")
        f.write("-" * 70 + "\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Source: {best.get('data_source', 'N/A')}\n")
        f.write(f"Feature: {best['feature_type']}\n")
        f.write(f"Accuracy: {best['test_accuracy']:.4f}\n")
        f.write(f"Loss: {best['test_loss']:.4f}\n")

    print(f"  Reports saved to: {out_dir}")


def generate_combined_report(all_results, run_dir, use_kfold):
    """
    Generate combined CSV, JSON, and TXT report across datasets.
    """
    # Strip y_true, y_pred, labels from results before saving
    # (They're only needed for confusion matrices, already generated)
    clean_results = []
    for result in all_results:
        clean_result = {k: v for k, v in result.items() 
                       if k not in ['y_true', 'y_pred', 'labels']}
        clean_results.append(clean_result)
    
    # df = pd.DataFrame(all_results).drop(columns=["classification_report"], errors="ignore")
    df = pd.DataFrame(clean_results).drop(columns=["classification_report"], errors="ignore")

    timestamp = run_dir.name
    out_dir = run_dir / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    df.to_csv(out_dir / f"benchmark_combined_{timestamp}.csv", index=False)

    # JSON
    # JSON - use clean_results instead of all_results
    with open(out_dir / f"benchmark_combined_{timestamp}.json", "w") as f:
        json.dump(clean_results, f, indent=2)  # Changed from all_results
    # with open(out_dir / f"benchmark_combined_{timestamp}.json", "w") as f:
    #     json.dump(all_results, f, indent=2)

    # TXT
    with open(out_dir / f"benchmark_combined_{timestamp}.txt", "w") as f:
        f.write("=" * 100 + "\n")
        f.write("COMBINED BENCHMARK RESULTS\n")
        f.write("=" * 100 + "\n\n")
        f.write(df.to_string(index=False))
        
        # --- INSIGHTS ---
        f.write("\n\n" + "=" * 100 + "\n")
        f.write(" SUMMARY & INSIGHTS\n")
        f.write("=" * 100 + "\n")

        # 1. Best Feature per Dataset
        f.write("\n>> BEST FEATURE PER DATASET\n")
        f.write("-" * 80 + "\n")
        best_per_dataset = df.loc[df.groupby("dataset")["test_accuracy"].idxmax()]
        f.write(best_per_dataset[["dataset", "data_source", "feature_type", "test_accuracy", "training_time"]].to_string(index=False))
        f.write("\n")

        # 2. Best Dataset per Feature Type
        f.write("\n>> BEST DATASET PER FEATURE TYPE\n")
        f.write("-" * 80 + "\n")
        best_per_feature = df.loc[df.groupby("feature_type")["test_accuracy"].idxmax()]
        f.write(best_per_feature[["feature_type", "dataset", "data_source", "test_accuracy", "training_time"]].to_string(index=False))
        f.write("\n")

        # 3. Overall Best Model
        best = df.sort_values("test_accuracy", ascending=False).iloc[0]
        f.write("\n\n" + "*" * 50 + "\n")
        f.write(" OVERALL BEST MODEL\n")
        f.write("*" * 50 + "\n")
        f.write(f"Dataset      : {best['dataset']}\n")
        f.write(f"Source       : {best.get('data_source', 'N/A')}\n")
        f.write(f"Feature      : {best['feature_type']}\n")
        f.write(f"Accuracy     : {best['test_accuracy']:.4f}\n")
        f.write(f"Training Time: {best.get('training_time', 0):.2f}s\n")
        f.write(f"Model Path   : {best.get('model_path', 'N/A')}\n")

    print(f"  Combined reports saved to: {out_dir}")
