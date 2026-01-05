# training/evaluator.py
"""Model evaluation and metrics"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_classwise_metrics(model, X_test, y_test, label_encoder):
    """
    Generate detailed per-class performance metrics
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test labels (one-hot encoded)
        label_encoder: Fitted label encoder for class names
    
    Returns:
        Classification report string
    """
    
    # Get predictions
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    # Generate classification report
    print("\n" + "="*70)
    print("CLASS-WISE PERFORMANCE METRICS")
    print("="*70)
    
    report = classification_report(
        y_true, 
        y_pred,
        target_names=label_encoder.classes_,
        digits=4,
        zero_division=0
    )
    print(report)
    
    print("="*70)
    
    # Optional: Print confusion matrix info
    cm = confusion_matrix(y_true, y_pred)
    
    print("\nPotential Issues:")
    for i, class_name in enumerate(label_encoder.classes_):
        precision = cm[i, i] / cm[:, i].sum() if cm[:, i].sum() > 0 else 0
        recall = cm[i, i] / cm[i, :].sum() if cm[i, :].sum() > 0 else 0
        
        if precision < 0.70:
            print(f"  Warning: {class_name} has low precision ({precision:.2f}) - many false positives")
        if recall < 0.70:
            print(f"  Warning: {class_name} has low recall ({recall:.2f}) - missing many true cases")
    
    print("="*70)
    
    return report