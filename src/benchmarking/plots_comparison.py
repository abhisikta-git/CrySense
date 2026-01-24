# src/benchmarking/plots_comparison.py

"""
Run-level comparison plots for benchmarking.

Generates clean vs augmented comparison plots.
One plot per concept, print-friendly (A4).
"""

import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

import plot_style  # global matplotlib style (import for side effects)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def _get_vis_dir(run_dir: Path) -> Path:
	"""
	Return visualization directory for the run.
	"""
	vis_dir = run_dir / "visualization"
	vis_dir.mkdir(parents=True, exist_ok=True)
	return vis_dir


def _has_both_sources(df: pd.DataFrame) -> bool:
	sources = set(df["comparison_source"])
	return "clean" in sources and "augmented" in sources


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
# Plot 1: Test accuracy comparison
# ------------------------------------------------------------------
def _plot_test_accuracy(df, dataset_name, out_dir):
	pivot = df.pivot_table(
		index="feature_type",
		columns="comparison_source",
		values="test_accuracy"
	)

	fig, ax = plt.subplots(figsize=(11, 6))
	pivot.plot(kind="bar", ax=ax)

	ax.set_ylabel("Test Accuracy")
	ax.set_ylim(0, 1)
	ax.set_title("Test Accuracy: Clean vs Augmented")
	ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

	_annotate_bars(ax, fmt="{:.3f}", y_offset=0.01)

	# Legend moved outside (right)
	ax.legend(
		title="Data Source",
		loc="upper left",
		bbox_to_anchor=(1.02, 1),
	)

	plt.tight_layout()
	plt.savefig(out_dir / f"comparison__{dataset_name}__test_accuracy.png")
	plt.close()


# ------------------------------------------------------------------
# Plot 2: Test loss comparison
# ------------------------------------------------------------------
def _plot_test_loss(df, dataset_name, out_dir):
	pivot = df.pivot_table(
		index="feature_type",
		columns="comparison_source",
		values="test_loss"
	)

	fig, ax = plt.subplots(figsize=(11, 6))
	pivot.plot(kind="bar", ax=ax)

	ax.set_ylabel("Test Loss")
	ax.set_title("Test Loss: Clean vs Augmented")
	ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

	_annotate_bars(ax, fmt="{:.3f}", y_offset=0.01)

	# Legend moved outside (right)
	ax.legend(
		title="Data Source",
		loc="upper left",
		bbox_to_anchor=(1.02, 1),
	)

	plt.tight_layout()
	plt.savefig(out_dir / f"comparison__{dataset_name}__test_loss.png")
	plt.close()


# ------------------------------------------------------------------
# Plot 3: Best feature comparison
# ------------------------------------------------------------------
def _plot_best_feature(df, dataset_name, out_dir):
	best = (
		df.sort_values("test_accuracy", ascending=False)
		  .groupby("comparison_source")
		  .first()
		  .reset_index()
	)

	fig, ax = plt.subplots(figsize=(8, 6))
	ax.bar(best["comparison_source"], best["test_accuracy"])

	for i, row in best.iterrows():
		ax.text(
			i,
			row["test_accuracy"] + 0.01,
			f"{row['feature_type']}\n{row['test_accuracy']:.3f}",
			ha="center",
			va="bottom",
			fontsize=10,
		)

	ax.set_ylabel("Test Accuracy")
	ax.set_ylim(0, 1)
	ax.set_title("Best Feature per Data Source")

	plt.tight_layout()
	plt.savefig(
		out_dir / f"comparison__{dataset_name}__best_feature.png"
	)
	plt.close()


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------
def generate_comparison_plots(all_results, run_dir: Path):
	"""
	Generate clean vs augmented comparison plots
	for each dataset present in the run.
	"""
	if not all_results:
		print("No results available for comparison plots.")
		return

	df = pd.DataFrame(all_results)
	out_dir = _get_vis_dir(run_dir)

	for dataset_name, group in df.groupby("dataset"):
		if not _has_both_sources(group):
			print(
				f"\nSkipping comparison for '{dataset_name}' "
				"(missing clean or augmented)"
			)
			continue

		print(f"Generating comparison plots for dataset: {dataset_name}")

		_plot_test_accuracy(group, dataset_name, out_dir)
		_plot_test_loss(group, dataset_name, out_dir)
		_plot_best_feature(group, dataset_name, out_dir)
