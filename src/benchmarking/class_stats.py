# src/benchmarking/class_stats.py
"""
Class-wise metrics reporting.

This file does NOT calculate metrics.
It ONLY:
- receives already-computed class-wise metrics
- groups them per dataset
- saves them as TXT / CSV / JSON

Output location (reused from benchmark.py):
outputs/benchmarks/<timestamp>/per_dataset_metrics/<dataset_name>/
"""

from pathlib import Path
from collections import defaultdict
import json
import pandas as pd
from config import PER_DATASET_METRICS_DIRNAME


def save_classwise_reports(results, run_dir: Path):
    """
    Save class-wise metrics as TXT, CSV, and JSON.

    Args:
        results : list of dict
            Output from dataset_benchmark.py.
            Each dict is expected to contain:
              - dataset
              - feature_type
              - classification_report (dict form, NOT string)

        run_dir : Path
            The RUN_DIR created ONCE in benchmark.py
            Example:
              outputs/benchmarks/2026-01-05_16-42-10
    """

    # ============================================================
    # NEW: Create base directory for class-wise metrics
    # ============================================================
    # We DO NOT create timestamps here.
    # We reuse the run_dir passed from benchmark.py
    
    base_dir = run_dir / PER_DATASET_METRICS_DIRNAME

    base_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # Group results by dataset
    # ============================================================
    grouped_by_dataset = defaultdict(list)

    for r in results:
        # Skip if class-wise metrics are missing
        if "classification_report" not in r:
            continue

        group_key = f"{r.get('data_source', 'unknown')}__{r['dataset']}"
        grouped_by_dataset[group_key].append(r)


    if not grouped_by_dataset:
        print("  No class-wise metrics available.")
        return

    # ============================================================
    # Process EACH dataset separately
    # ============================================================
    for group_name, dataset_results in grouped_by_dataset.items():
    # for dataset_name, dataset_results in grouped_by_dataset.items():

        dataset_label = dataset_results[0]["dataset"]      # "combined_fine"
        data_source = dataset_results[0].get("data_source", "unknown")

        # --------------------------------------------------------
        # Create dataset-specific folder
        # outputs/benchmarks/<timestamp>/per_dataset_metrics/<dataset_name>/
        # --------------------------------------------------------
        dataset_dir = base_dir / group_name

        dataset_dir.mkdir(exist_ok=True)

        rows = []          # for CSV / TXT
        json_output = {}   # for JSON (lossless)

        # --------------------------------------------------------
        # Collect metrics
        # --------------------------------------------------------
        for r in dataset_results:
            feature_type = r["feature_type"]
            report = r["classification_report"]

            # Skip invalid or missing reports entirely
            if not isinstance(report, dict):
                continue

            # Store full report per feature in JSON
            json_output[feature_type] = report

            # Flatten for CSV / TXT
            for class_name, stats in report.items():
                if class_name in ("accuracy", "macro avg", "weighted avg"):
                    continue

                rows.append({
                    "dataset": r["dataset"],
                    # "dataset": dataset_name,
                    "feature_type": feature_type,
                    "class": class_name,
                    "precision": stats["precision"],
                    "recall": stats["recall"],
                    "f1_score": stats["f1-score"],
                    "support": stats["support"],
                })

        # ========================================================
        # CSV OUTPUT
        # ========================================================
        df = pd.DataFrame(rows)
        
        if df.empty:
            # print(f"  No valid class-wise rows for dataset: {dataset_name}")
            print(f"  No valid class-wise rows for dataset: {group_name}")
            continue

        csv_path = dataset_dir / "classwise.csv"
        df.to_csv(csv_path, index=False)

        # ========================================================
        # JSON OUTPUT (exact metrics, no formatting loss)
        # ========================================================
        json_path = dataset_dir / "classwise.json"
        with open(json_path, "w") as f:
            json.dump(json_output, f, indent=2)

        # ========================================================
        # TXT OUTPUT (human-readable, console-style)
        # ========================================================
        txt_path = dataset_dir / "classwise.txt"
        with open(txt_path, "w") as f:
            f.write("=" * 70 + "\n")
            # f.write(f"CLASS-WISE METRICS | DATASET: {dataset_name}\n")
            f.write(f"CLASS-WISE METRICS | DATASET: {dataset_label}\n")
            f.write(f"DATA SOURCE: {data_source}\n")

            f.write("=" * 70 + "\n\n")

            for feature in df["feature_type"].unique():
                f.write(f"\nFEATURE TYPE: {feature}\n")
                f.write("-" * 70 + "\n")

                feature_df = df[df["feature_type"] == feature]
                f.write(
                    feature_df[
                        ["class", "precision", "recall", "f1_score", "support"]
                    ].to_string(index=False)
                )
                f.write("\n")

        # print(f"  Class-wise metrics saved for dataset: {dataset_name}")
        print(f"  Class-wise metrics saved for dataset: {group_name}")
