# src/combine_datasets.py

from pathlib import Path
import shutil
from typing import Dict, Optional
from config import (
    CLEAN_DATASET1_DIR,
    CLEAN_DATASET2_DIR,
    CLEAN_AUDIO_DIR
)

# ============================================================
# Grouping Strategies
# ============================================================

GROUPING_STRATEGIES = {
    # Strategy 1: Fine-grained (7 classes)
    "fine": {
        "dataset1": {
            "belly_pain": "belly_pain",
            "burping": "burping",
            "discomfort": "uncomfortable",
            "hungry": "hungry",
            "tired": "sleepy",
        },
        "dataset2": {
            "hungry": "hungry",
            "sleepy": "sleepy",
            "uncomfortable": "uncomfortable",
            "diaper": "diaper",
            "hug": "comfort_seeking",
        }
    },
    
    # Strategy 2: Medium grouping (4 classes)
    "medium": {
        "dataset1": {
            "belly_pain": "discomfort",
            "burping": "discomfort",
            "discomfort": "discomfort",
            "hungry": "hungry",
            "tired": "tired",
        },
        "dataset2": {
            "hungry": "hungry",
            "sleepy": "tired",
            "uncomfortable": "discomfort",
            "diaper": "discomfort",
            "hug": "attention",
        }
    },
    
    # Strategy 3: Coarse grouping (3 classes)
    "coarse": {
        "dataset1": {
            "belly_pain": "needs_attention",
            "burping": "needs_attention",
            "discomfort": "needs_attention",
            "hungry": "hungry",
            "tired": "tired",
        },
        "dataset2": {
            "hungry": "hungry",
            "sleepy": "tired",
            "uncomfortable": "needs_attention",
            "diaper": "needs_attention",
            "hug": "needs_attention",
        }
    },
    
    # Strategy 4: Binary (2 classes)
    "binary": {
        "dataset1": {
            "belly_pain": "urgent",
            "burping": "non_urgent",
            "discomfort": "urgent",
            "hungry": "urgent",
            "tired": "non_urgent",
        },
        "dataset2": {
            "hungry": "urgent",
            "sleepy": "non_urgent",
            "uncomfortable": "urgent",
            "diaper": "urgent",
            "hug": "non_urgent",
        }
    }
}


# ============================================================
# Core combine logic
# ============================================================

def combine_one_dataset(
    source_dir: Path,
    label_map: Dict[str, str],
    prefix: str,
    target_dir: Path
) -> Dict[str, int]:
    """
    Copy cleaned audio files from source_dir into target_dir
    using label_map to map class names.
    
    Returns:
        Dictionary with counts per target label
    """
    counts = {}
    
    for src_label, tgt_label in label_map.items():
        if tgt_label is None:
            continue

        src_class_dir = source_dir / src_label
        if not src_class_dir.exists():
            print(f"  Warning: {src_label} directory not found, skipping")
            continue

        tgt_class_dir = target_dir / tgt_label
        tgt_class_dir.mkdir(parents=True, exist_ok=True)

        files = list(src_class_dir.glob("*.wav"))
        if not files:
            print(f"  Warning: No .wav files in {src_label}")
            continue

        print(f"  {src_label:15s} -> {tgt_label:20s} : {len(files):4d} files")

        for wav in files:
            target_file = tgt_class_dir / f"{prefix}_{wav.name}"
            shutil.copy2(wav, target_file)
        
        counts[tgt_label] = counts.get(tgt_label, 0) + len(files)
    
    return counts


def combine_datasets(strategy: str = "fine") -> Path:
    """
    Combine cleaned datasets using the specified grouping strategy.
    
    Args:
        strategy: One of 'fine', 'medium', 'coarse', 'binary'
    
    Returns:
        Path to the combined dataset directory
    """
    if strategy not in GROUPING_STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Available: {list(GROUPING_STRATEGIES.keys())}"
        )
    
    # Target directory for this strategy
    target_dir = CLEAN_AUDIO_DIR / f"combined_{strategy}"
    
    print("\n" + "=" * 60)
    print(f" Combining datasets with '{strategy}' grouping strategy")
    print("=" * 60)
    
    # Clean old combined data
    if target_dir.exists():
        print(f"\nRemoving existing directory: {target_dir}")
        shutil.rmtree(target_dir)
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # Get strategy mappings
    strategy_config = GROUPING_STRATEGIES[strategy]
    
    # Process Dataset 1
    print(f"\nProcessing Dataset 1: {CLEAN_DATASET1_DIR.name}")
    counts_d1 = combine_one_dataset(
        CLEAN_DATASET1_DIR,
        strategy_config["dataset1"],
        "d1",
        target_dir
    )
    
    # Process Dataset 2
    print(f"\nProcessing Dataset 2: {CLEAN_DATASET2_DIR.name}")
    counts_d2 = combine_one_dataset(
        CLEAN_DATASET2_DIR,
        strategy_config["dataset2"],
        "d2",
        target_dir
    )
    
    # Merge counts
    total_counts = {}
    for label, count in counts_d1.items():
        total_counts[label] = total_counts.get(label, 0) + count
    for label, count in counts_d2.items():
        total_counts[label] = total_counts.get(label, 0) + count
    
    # Print summary
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"\nCombined classes:")
    for label in sorted(total_counts.keys()):
        print(f"  {label:20s} : {total_counts[label]:5d} files")
    
    total_files = sum(total_counts.values())
    print(f"\n  {'TOTAL':20s} : {total_files:5d} files")
    print(f"\nLocation: {target_dir}")
    print("=" * 60 + "\n")
    
    return target_dir


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Combine cleaned baby cry datasets with different grouping strategies"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="fine",
        choices=list(GROUPING_STRATEGIES.keys()),
        help="Grouping strategy to use (default: fine)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Create combined datasets for all strategies"
    )
    
    args = parser.parse_args()
    
    if args.all:
        for strategy in GROUPING_STRATEGIES.keys():
            combine_datasets(strategy)
    else:
        combine_datasets(args.strategy)


if __name__ == "__main__":
    main()