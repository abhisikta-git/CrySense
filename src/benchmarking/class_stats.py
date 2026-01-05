# src/benchmarking/class_stats.py
"""
Class-wise statistics extraction and reporting.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime

from config import OUTPUT_DIR


def extract_classwise_stats(results):
    """
    Extract class-wise metrics from benchmark results.

    Expects each result to contain:
        result["classification_report"]
    """
    rows = []

    for r in results:
        report = r.get("classification_report")
        if not report:
            continue

        dataset = r["dataset"]
        feature_type = r["feature_type"]

        for class_name, stats in report.items():
            if class_name in ("accuracy", "macro avg", "weighted avg"):
                continue

            rows.append({
                "dataset": dataset,
                "feature_type": feature_type,
                "class": class_name,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1-score"],
                "support": stats["support"],
            })

    return pd.DataFrame(rows)


def save_classwise_reports(results, run_dir: Path):
    """
    Save class-wise stats as CSV and TXT.
    """
    df = extract_classwise_stats(results)

    if df.empty:
        print("  No class-wise stats available")
        return

    out_dir = run_dir / "classwise"
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_dir / "classwise.csv"
    df.to_csv(csv_path, index=False)

    # TXT (pretty grouped)
    txt_path = out_dir / "classwise.txt"
    with open(txt_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("CLASS-WISE PERFORMANCE REPORT\n")
        f.write("=" * 70 + "\n\n")

        for dataset in df["dataset"].unique():
            f.write(f"\nDATASET: {dataset}\n")
            f.write("-" * 70 + "\n")

            ds_df = df[df["dataset"] == dataset]
            for feature in ds_df["feature_type"].unique():
                f.write(f"\nFeature: {feature}\n")
                f.write(ds_df[ds_df["feature_type"] == feature]
                        .to_string(index=False))
                f.write("\n")

    print(f"  Class-wise reports saved to: {out_dir}")
