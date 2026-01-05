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
from benchmarking.plots import (
    generate_dataset_plots,
    generate_combined_plots
)
from benchmarking.class_stats import save_classwise_reports

from config import MODEL_TRAINING_DIRS, OUTPUT_DIR


def main(use_kfold: bool = False):
    all_results = []
    
    # ============================================================
    # Create ONE run directory (prevents overwrite)
    # ============================================================
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    RUN_DIR = OUTPUT_DIR / "benchmarks" / timestamp
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    PER_DATASET_DIR = RUN_DIR / "per_dataset"
    PER_DATASET_DIR.mkdir(exist_ok=True)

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
            use_kfold=use_kfold
        )

        if not results:
            print("  No valid results, skipping.")
            continue

        # Reports + plots per dataset
        # SKIPPED: User requested single consolidated file only
        # generate_dataset_report(
        #     results=results,
        #     dataset_name=dataset_dir.name,
        #     run_dir=RUN_DIR,
        #     use_kfold=use_kfold
        # )

        # generate_dataset_plots(
        #     results=results,
        #     dataset_name=dataset_dir.name,
        #     timestamp=timestamp
        # )

        all_results.extend(results)

    # ============================================================
    # Combined report + class-wise stats
    # ============================================================
    if all_results:
        generate_combined_report(
            all_results=all_results,
            run_dir=RUN_DIR,
            use_kfold=use_kfold
        )        
        save_classwise_reports(all_results, RUN_DIR)

        # generate_combined_plots(
        #     all_results=all_results,
        #     timestamp=timestamp
        # )

    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPLETE | Total runs: {len(all_results)}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    import sys
    main(use_kfold="--kfold" in sys.argv)
