# src/benchmarking/plots.py
"""
Matplotlib visualizations for benchmarking.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import VIS_DIR


def generate_dataset_plots(results, dataset_name, timestamp):
    """
    Generate plots for a single dataset.
    """
    df = pd.DataFrame(results)

    out_dir = VIS_DIR / "benchmarks" / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.bar(df["feature_type"], df["test_accuracy"])
    plt.title(f"Test Accuracy - {dataset_name}")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_dir / f"accuracy_{timestamp}.png")
    plt.close()


def generate_combined_plots(all_results, timestamp):
    """
    Generate combined comparison plots.
    """
    df = pd.DataFrame(all_results)
    out_dir = VIS_DIR / "benchmarks" / "combined"
    out_dir.mkdir(parents=True, exist_ok=True)

    df.groupby("feature_type")["test_accuracy"].mean().plot(kind="bar")
    plt.title("Average Accuracy Across Datasets")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_dir / f"combined_accuracy_{timestamp}.png")
    plt.close()
