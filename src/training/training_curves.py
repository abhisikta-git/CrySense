# src/training/training_curves.py
"""
Utilities for saving training curves from a single training run.
"""

import matplotlib.pyplot as plt
from pathlib import Path


def save_training_curves(history, out_dir, run_id):
    """
    Save all important training curves for a single model.

    Args:
        history : keras.callbacks.History
        out_dir : Path
        run-id  : filename prefix, experiment identifier
                e.g. "03_augmented__dataset1_donateacry__mel__regular"
    """
    if history is None:
        return

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    # --------------------------------------------------
    # 1. Loss curves
    # --------------------------------------------------
    plt.figure()
    plt.plot(epochs, h["loss"], label="Train Loss")
    if "val_loss" in h:
        plt.plot(epochs, h["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss vs Epochs")
    plt.legend()
    plt.tight_layout()
    # plt.savefig(out_dir / f"{prefix}loss.png")
    plt.savefig(out_dir / f"{run_id}__loss.png")

    plt.close()

    # --------------------------------------------------
    # 2. Accuracy curves
    # --------------------------------------------------
    plt.figure()
    plt.plot(epochs, h["accuracy"], label="Train Accuracy")
    if "val_accuracy" in h:
        plt.plot(epochs, h["val_accuracy"], label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Epochs")
    plt.legend()
    plt.tight_layout()
    # plt.savefig(out_dir / f"{prefix}accuracy.png")
    plt.savefig(out_dir / f"{run_id}__accuracy.png")

    plt.close()

    # --------------------------------------------------
    # 3. Generalization gap (val_loss - train_loss)
    # --------------------------------------------------
    if "val_loss" in h:
        gap = [v - t for v, t in zip(h["val_loss"], h["loss"])]

        plt.figure()
        plt.plot(epochs, gap, label="Generalization Gap")
        plt.xlabel("Epoch")
        plt.ylabel("Val Loss - Train Loss")
        plt.title("Generalization Gap")
        plt.legend()
        plt.tight_layout()
        # plt.savefig(out_dir / f"{prefix}generalization_gap.png")
        plt.savefig(out_dir / f"{run_id}__generalization_gap.png")
        plt.close()

    # --------------------------------------------------
    # 4. Accuracy gap
    # --------------------------------------------------
    if "val_accuracy" in h:
        acc_gap = [t - v for t, v in zip(h["accuracy"], h["val_accuracy"])]

        plt.figure()
        plt.plot(epochs, acc_gap, label="Accuracy Gap")
        plt.xlabel("Epoch")
        plt.ylabel("Train Acc - Val Acc")
        plt.title("Accuracy Gap")
        plt.legend()
        plt.tight_layout()
        # plt.savefig(out_dir / f"{prefix}accuracy_gap.png")
        plt.savefig(out_dir / f"{run_id}__accuracy_gap.png")
        plt.close()
    
    # --------------------------------------------------
    # 5. Learning rate vs epochs
    # --------------------------------------------------
    if "lr" in h:
        plt.figure()
        plt.plot(epochs, h["lr"], label="Learning Rate")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Schedule")
        plt.tight_layout()
        # plt.savefig(out_dir / f"{prefix}learning_rate.png")
        plt.savefig(out_dir / f"{run_id}__learning_rate.png")
        plt.close()
