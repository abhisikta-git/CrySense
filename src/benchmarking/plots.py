# src/benchmarking/plots.py

"""
Matplotlib visualizations for benchmarking baby-cry models.

This module focuses on report- and exam-critical plots:
1. Test accuracy vs feature type (clean vs augmented)
2. Train vs test accuracy (overfitting check)
3. Per-class F1-score comparison
4. Macro F1 vs weighted F1
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import BENCHMARKS_DIR
import plot_style


# ------------------------------------------------------------------
# Helper utilities
# ------------------------------------------------------------------
def get_vis_dir(run_dir: Path) -> Path:
    """
    Return visualization directory for a benchmark run.
    """
    vis_dir = run_dir / "visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    return vis_dir

def _safe_get_f1(report, key):
    """
    Safely extract f1-score from classification_report.
    """
    if report is None:
        return 0.0
    return report.get(key, {}).get("f1-score", 0.0)


def _annotate_bars(ax, fmt="{:.3f}", y_offset=0.01):
    """
    Write numeric values on top of bars in a bar plot.
    """
    for bar in ax.patches:
        height = bar.get_height()
        if height is None:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=10,
        )

# ------------------------------------------------------------------
# 1. Test accuracy vs feature type (clean vs augmented)
# ------------------------------------------------------------------

def plot_test_accuracy_by_feature(results, out_dir, suffix):
    """
    Grouped bar chart:
    X-axis   : feature_type
    Y-axis   : test_accuracy
    Groups   : data_source (clean vs augmented)
    """

    df = pd.DataFrame(results)

    pivot = df.pivot_table(
        index="feature_type",
        columns="data_source",
        values="test_accuracy"
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax)

    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Test Accuracy vs Feature Type")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    _annotate_bars(ax)

    ax.legend(
        title="Data Source",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    plt.tight_layout()
    plt.savefig(out_dir / f"test_accuracy_by_feature__{suffix}.png")
    plt.close()


# ------------------------------------------------------------------
# 2. Train vs test accuracy (overfitting / underfitting)
# ------------------------------------------------------------------

def plot_train_vs_test_accuracy(results, out_dir, suffix):
    """
    Grouped bar chart comparing train and test accuracy
    for each model configuration.
    """

    df = pd.DataFrame(results)

    labels = [
        f"{r['feature_type']}_{r['data_source']}"
        for _, r in df.iterrows()
    ]

    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x, df["train_accuracy"], width=0.4, label="Train Accuracy")
    ax.bar(
        [i + 0.4 for i in x],
        df["test_accuracy"],
        width=0.4,
        label="Test Accuracy"
    )

    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_xticks([i + 0.2 for i in x])
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Train vs Test Accuracy")

    _annotate_bars(ax)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    plt.tight_layout()
    plt.savefig(out_dir / f"train_vs_test_accuracy__{suffix}.png")
    plt.close()


# ------------------------------------------------------------------
# 3. Per-class F1-score comparison
# ------------------------------------------------------------------

def plot_per_class_f1(results, out_dir, suffix):
    """
    Bar chart of per-class F1-scores for each feature type.
    Uses test classification_report.
    """

    records = []

    for r in results:
        report = r.get("classification_report", {})
        for cls in ["belly_pain", "burping", "discomfort", "hungry", "tired"]:
            records.append({
                "feature_type": f"{r['feature_type']}_{r['data_source']}",
                "class": cls,
                "f1": _safe_get_f1(report, cls)
            })

    df = pd.DataFrame(records)

    pivot = df.pivot_table(
        index="class",
        columns="feature_type",
        values="f1"
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax)

    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.set_title("Per-Class F1-Score Comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    ax.legend(
        title="Feature",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    plt.tight_layout()
    plt.savefig(out_dir / f"per_class_f1__{suffix}.png")
    plt.close()


# ------------------------------------------------------------------
# 4. Macro F1 vs weighted F1
# ------------------------------------------------------------------

def plot_macro_vs_weighted_f1(results, out_dir, suffix):
    """
    Grouped bar chart comparing macro F1 and weighted F1.
    """

    rows = []

    for r in results:
        report = r.get("classification_report", {})
        rows.append({
            "model": f"{r['feature_type']}_{r['data_source']}",
            "macro_f1": _safe_get_f1(report, "macro avg"),
            "weighted_f1": _safe_get_f1(report, "weighted avg")
        })

    df = pd.DataFrame(rows)

    x = range(len(df))

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x, df["macro_f1"], width=0.4, label="Macro F1")
    ax.bar(
        [i + 0.4 for i in x],
        df["weighted_f1"],
        width=0.4,
        label="Weighted F1"
    )

    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.set_xticks([i + 0.2 for i in x])
    ax.set_xticklabels(df["model"], rotation=30, ha="right")
    ax.set_title("Macro F1 vs Weighted F1")

    _annotate_bars(ax)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    plt.tight_layout()
    plt.savefig(out_dir / f"macro_vs_weighted_f1__{suffix}.png")
    plt.close()


# ------------------------------------------------------------------
# Master entry point (what benchmark.py should call)
# ------------------------------------------------------------------

# def generate_all_plots(results, dataset_name, timestamp):
#     """
#     Generate all key benchmarking plots for a dataset.
#     """
#     out_dir = _ensure_out_dir(timestamp, dataset_name)

#     # All results here belong to the same source (clean or augmented)
#     data_source = results[0]["data_source"]

#     plot_test_accuracy_by_feature(results, out_dir, data_source)
#     plot_train_vs_test_accuracy(results, out_dir, data_source)
#     plot_per_class_f1(results, out_dir, data_source)
#     plot_macro_vs_weighted_f1(results, out_dir, data_source)

# def generate_all_plots(results, dataset_name, timestamp):
#     """
#     Generate all key benchmarking plots for a dataset.
#     """
#     # out_dir = _get_vis_dir(timestamp)
#     out_dir = get_vis_dir(run_dir)

#     data_source = results[0]["data_source"]
#     dataset_name = results[0]["dataset"]

#     suffix = f"{data_source}__{dataset_name}"

#     plot_test_accuracy_by_feature(results, out_dir, suffix)
#     plot_train_vs_test_accuracy(results, out_dir, suffix)
#     plot_per_class_f1(results, out_dir, suffix)
#     plot_macro_vs_weighted_f1(results, out_dir, suffix)

def generate_all_plots(results, run_dir: Path):
    """
    Generate all key benchmarking plots for a dataset.
    """
    out_dir = get_vis_dir(run_dir)

    data_source = results[0]["data_source"]
    dataset_name = results[0]["dataset"]

    suffix = f"{data_source}__{dataset_name}"

    plot_test_accuracy_by_feature(results, out_dir, suffix)
    plot_train_vs_test_accuracy(results, out_dir, suffix)
    plot_per_class_f1(results, out_dir, suffix)
    plot_macro_vs_weighted_f1(results, out_dir, suffix)
