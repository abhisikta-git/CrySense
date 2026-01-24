# src/training/model_evaluator.py
"""
Model evaluation and metrics utilities.

This file:
- runs model predictions
- computes class-wise metrics ONCE
- returns metrics in STRUCTURED (dict) form
- optionally prints human-readable output
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_classwise_metrics(model, X_test, y_test, label_encoder, verbose=True):
    """
    Compute class-wise performance metrics.

    Args:
        model : trained Keras model
        X_test : test features
        y_test : one-hot encoded test labels
        label_encoder : fitted label encoder
        verbose : whether to print metrics to console

    Returns:
        report_dict : dict
            Dictionary version of sklearn classification_report
        confusion_matrix_array : np.ndarray
            Confusion matrix (optional downstream use)
    """

    # ============================================================
    # Get predictions
    # ============================================================
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)

    # ============================================================
    # NEW: Get DICT version of classification report
    # ============================================================
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0,
        output_dict=True          # <<< IMPORTANT CHANGE
    )

    # ============================================================
    # Optional: pretty console output (same as before)
    # ============================================================
    if verbose:
        print("\n" + "=" * 70)
        print("CLASS-WISE PERFORMANCE METRICS")
        print("=" * 70)

        report_str = classification_report(
            y_true,
            y_pred,
            target_names=label_encoder.classes_,
            digits=4,
            zero_division=0
        )
        print(report_str)

        print("=" * 70)

    # ============================================================
    # Confusion matrix (kept for warnings / analysis)
    # ============================================================
    cm = confusion_matrix(y_true, y_pred)

    if verbose:
        print("\nPotential Issues:")
        for i, class_name in enumerate(label_encoder.classes_):
            precision = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0
            recall = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0

            if precision < 0.70:
                print(
                    f"  Warning: {class_name} has low precision "
                    f"({precision:.2f}) - many false positives"
                )
            if recall < 0.70:
                print(
                    f"  Warning: {class_name} has low recall "
                    f"({recall:.2f}) - missing many true cases"
                )

        print("=" * 70)

    # ============================================================
    # RETURN STRUCTURED DATA (this is what reporting uses)
    # ============================================================
    return report_dict, cm
