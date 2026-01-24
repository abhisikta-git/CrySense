# src/benchmarking/confusion_matrix.py
"""
Confusion matrix generation for benchmark results.

Generates confusion matrices for ALL models trained during benchmarking,
using consistent naming from artifact_name_resolver pattern.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix

import plot_style  # Apply global matplotlib style
from config import CONFUSION_MATRIX_DIRNAME


def generate_confusion_matrix(
	y_true,
	y_pred,
	labels,
	dataset_name: str,
	data_source: str,
	feature_type: str,
	output_dir: Path
):
	"""
	Generate and save a single confusion matrix.
	
	Args:
		y_true: True labels
		y_pred: Predicted labels
		labels: List of class labels
		dataset_name: Name of dataset (e.g., 'dataset1_donateacry')
		data_source: Data source stage (e.g., '02_clean', '03_augmented')
		feature_type: Feature type (e.g., 'mfcc', 'mel', 'hybrid')
		output_dir: Base output directory (run_dir / "visualization")
	
	Returns:
		Path to saved confusion matrix image
	"""
	# Create confusion matrix directory
	cm_dir = output_dir / CONFUSION_MATRIX_DIRNAME
	cm_dir.mkdir(parents=True, exist_ok=True)
	
	# Calculate normalized confusion matrix (row-wise normalization)
	cm = confusion_matrix(
		y_true,
		y_pred,
		labels=labels,
		normalize="true"
	)
	
	# Build artifact-style filename
	# Pattern: cm__<data_source>__<dataset>__<feature_type>.png
	filename = f"cm__{data_source}__{dataset_name}__{feature_type}.png"
	out_path = cm_dir / filename
	
	# Create plot
	fig, ax = plt.subplots(figsize=(10, 8))
	im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
	
	# Title with full context
	title = f"Confusion Matrix\n{data_source} / {dataset_name} / {feature_type}"
	ax.set_title(title, fontsize=16, pad=20)
	
	# Axis labels
	ax.set_xlabel("Predicted Label", fontsize=14)
	ax.set_ylabel("True Label", fontsize=14)
	
	# Set tick labels
	ax.set_xticks(range(len(labels)))
	ax.set_yticks(range(len(labels)))
	ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=12)
	ax.set_yticklabels(labels, fontsize=12)
	
	# Annotate cells with percentages
	for i in range(cm.shape[0]):
		for j in range(cm.shape[1]):
			value = cm[i, j]
			text_color = "white" if value > 0.5 else "black"
			ax.text(
				j, i,
				f"{value:.2f}",
				ha="center",
				va="center",
				color=text_color,
				fontsize=11,
				weight="bold"
			)
	
	# Add colorbar
	cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
	cbar.set_label("Normalized Frequency", fontsize=12)
	
	plt.tight_layout()
	plt.savefig(out_path, dpi=plot_style.PRINT_DPI, bbox_inches='tight')
	plt.close()
	
	return out_path


def generate_all_confusion_matrices(all_results, run_dir: Path):
	"""
	Generate confusion matrices for ALL models in benchmark results.
	
	Args:
		all_results: List of result dictionaries from benchmarking
		run_dir: Benchmark run directory (with timestamp)
	
	Returns:
		List of paths to generated confusion matrix images
	"""
	if not all_results:
		print("No results available for confusion matrices")
		return []
	
	visualization_dir = run_dir / "visualization"
	visualization_dir.mkdir(parents=True, exist_ok=True)
	
	generated_paths = []
	skipped_count = 0
	
	print(f"\n{'='*70}")
	print(f"GENERATING CONFUSION MATRICES")
	print(f"{'='*70}")
	for result in all_results:
		# Extract required data
		dataset_name = result.get("dataset")
		data_source = result.get("data_source")
		feature_type = result.get("feature_type")
		y_true = result.get("y_true")
		y_pred = result.get("y_pred")
		labels = result.get("labels")
		
		# DEBUG: Print what we got
		print(f"\n  Checking: {data_source} / {dataset_name} / {feature_type}")
		print(f"    y_true exists: {y_true is not None} (length: {len(y_true) if y_true else 0})")
		print(f"    y_pred exists: {y_pred is not None} (length: {len(y_pred) if y_pred else 0})")
		print(f"    labels exists: {labels is not None} (count: {len(labels) if labels else 0})")
		
		# no confusion matrix for kfold
		training_strategy = result.get("training_strategy")

		if training_strategy == "kfold":
			print("    SKIPPED: K-fold run (no single test set)")
			skipped_count += 1
			continue

		# Validate data exists
		if not all([dataset_name, data_source, feature_type, y_true, y_pred, labels]):
			print(f"    SKIPPED: Missing required data")
			skipped_count += 1
			continue
		
		# Skip if no predictions (shouldn't happen but safety check)
		if len(y_true) == 0 or len(y_pred) == 0:
			skipped_count += 1
			continue
		
		print(f"  Generating: {data_source} / {dataset_name} / {feature_type}")
		
		try:
			out_path = generate_confusion_matrix(
				y_true=y_true,
				y_pred=y_pred,
				labels=labels,
				dataset_name=dataset_name,
				data_source=data_source,
				feature_type=feature_type,
				output_dir=visualization_dir
			)
			generated_paths.append(out_path)
			print(f"    Saved: {out_path.name}")
			
		except Exception as e:
			print(f"    ERROR: Failed to generate confusion matrix: {e}")
			skipped_count += 1
	
	print(f"\n{'='*70}")
	print(f"CONFUSION MATRIX SUMMARY")
	print(f"{'='*70}")
	print(f"  Generated : {len(generated_paths)}")
	print(f"  Skipped   : {skipped_count}")
	print(f"  Output dir: {visualization_dir / CONFUSION_MATRIX_DIRNAME}")
	print(f"{'='*70}\n")
	
	return generated_paths