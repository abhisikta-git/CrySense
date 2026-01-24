# src/benchmark.py
"""
Benchmark entry point.
Runs dataset-level benchmarks using configured feature types
and generates per-dataset and combined reports + plots.
"""

import disable_warning_tensorflow

from datetime import datetime
from pathlib import Path

from benchmarking.dataset_benchmark import benchmark_dataset
from benchmarking.reports import (
    generate_dataset_report,
    generate_combined_report
)
from benchmarking.plots import generate_all_plots
from benchmarking.plots_comparison import generate_comparison_plots
from benchmarking.confusion_matrix import generate_all_confusion_matrices 

from benchmarking.class_stats import save_classwise_reports

from config import MODEL_TRAINING_DIRS, OUTPUT_DIR

def create_benchmark_run_dir():
    """
    Create benchmark run directory and return (run_dir, run_id)
    """
    run_id = datetime.now().strftime(RUN_ID_TIME_FORMAT)
    run_dir = OUTPUT_DIR / BENCHMARKS_DIRNAME / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, run_id


def main(use_kfold: bool = False):
    all_results = []
    
    # ============================================================
    # Create ONE run directory (prevents overwrite)
    # ============================================================
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    RUN_DIR = OUTPUT_DIR / "benchmarks" / timestamp
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("STARTING DATASET BENCHMARK")
    print("=" * 70)

    # ============================================================
    # Per-dataset benchmarks
    # ============================================================
    for dataset_dir in MODEL_TRAINING_DIRS:
        if not dataset_dir.exists():
            continue

        print("\n" + "=" * 60)
        print(f" BENCHMARKING DATASET: {dataset_dir.name}")
        print(f" SOURCE: {dataset_dir.parent.name}")
        print("=" * 60)

        # Run dataset-level benchmark
        results = benchmark_dataset(
            dataset_dir=dataset_dir,
            use_kfold=use_kfold,
            save_artifacts="--save-artifacts" in sys.argv
        )

        if not results:
            print("  No valid results, skipping.")
            continue

        # ------------------------------------------------------------
        # Generate plots for this dataset
        # ------------------------------------------------------------
        # generate_all_plots(
        #     results=results,
        #     dataset_name=dataset_dir.name,
        #     timestamp=timestamp
        # )
        generate_all_plots(
            results=results,
            run_dir=RUN_DIR
        )


        all_results.extend(results)
    
    # ------------------------------------------------------------
    # Derive comparison_source (DO NOT overwrite data_source)
    # ------------------------------------------------------------
    for r in all_results:
        parent = r["data_source"].lower()

        if "aug" in parent:
            r["comparison_source"] = "augmented"
        elif "clean" in parent:
            r["comparison_source"] = "clean"
        else:
            r["comparison_source"] = "unknown"

    # ============================================================
    # Combined report + class-wise stats
    # ============================================================
    if all_results:
        # Generate confusion matrices for all models
        generate_all_confusion_matrices(all_results, RUN_DIR)

        # Then generate reports (this will now haSve clean data without y_true/y_pred)
        generate_combined_report(
            all_results=all_results,
            run_dir=RUN_DIR,
            use_kfold=use_kfold
        )        
        save_classwise_reports(all_results, RUN_DIR)
    
    generate_comparison_plots(all_results, RUN_DIR)


    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPLETE | Total runs: {len(all_results)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import sys
    main(use_kfold="--kfold" in sys.argv)
