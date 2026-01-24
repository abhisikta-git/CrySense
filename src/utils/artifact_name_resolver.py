# src/utils/artifact_name_resolver.py

from pathlib import Path
from config import (
    MODEL_SAVE_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    ACTIVE_TRAINING_DIR,
)


def resolve_artifact_id(feature_type: str, dataset_dir: Path = None) -> str:
    """
    Build the shared artifact identifier:
    <dataset_stage>__<dataset_name>__<feature_type>
    
    Args:
        feature_type: Feature extraction type ('mfcc', 'mel', etc.)
        dataset_dir: Path to dataset directory (e.g., CLEAN_AUDIO_DIR / "dataset1_donateacry")
                    If None, uses ACTIVE_TRAINING_DIR from config
    
    Returns:
        Artifact ID string like "03_augmented__dataset1_donateacry__mfcc"
    """
    # Use ACTIVE_TRAINING_DIR if no dataset_dir specified
    if dataset_dir is None:
        dataset_dir = ACTIVE_TRAINING_DIR
    
    # Convert to Path object if string
    dataset_dir = Path(dataset_dir)
    
    # Extract stage and dataset names
    dataset_stage = dataset_dir.parent.name  # e.g., "02_clean" or "03_augmented"
    dataset_name = dataset_dir.name          # e.g., "dataset1_donateacry"
    
    return f"{dataset_stage}__{dataset_name}__{feature_type}"


def resolve_model_path(feature_type: str, training_mode: str, dataset_dir: Path = None) -> Path:
    """
    Resolve model path:
    model__<stage>__<dataset>__<feature>__<training_mode>.keras
    
    Args:
        feature_type: Feature extraction type
        training_mode: 'regular' or 'kfold'
        dataset_dir: Path to dataset directory (optional, defaults to ACTIVE_TRAINING_DIR)
    
    Returns:
        Full path to model file
    
    Example:
        resolve_model_path('mfcc', 'regular', Path('data/02_clean/dataset1_donateacry'))
        -> models/model__02_clean__dataset1_donateacry__mfcc__regular.keras
    """
    return (
        MODEL_SAVE_PATH.parent /
        f"{MODEL_SAVE_PATH.stem}__"
        f"{resolve_artifact_id(feature_type, dataset_dir)}__"
        f"{training_mode}.keras"
    )


def resolve_label_encoder_path(feature_type: str, training_mode: str, dataset_dir: Path = None) -> Path:
    """
    Resolve label encoder path:
    label_encoder__<stage>__<dataset>__<feature>__<training_mode>.pkl
    
    Args:
        feature_type: Feature extraction type
        training_mode: 'regular' or 'kfold'
        dataset_dir: Path to dataset directory (optional, defaults to ACTIVE_TRAINING_DIR)
    
    Returns:
        Full path to label encoder file
    """
    return (
        LABEL_ENCODER_PATH.parent /
        f"{LABEL_ENCODER_PATH.stem}__"
        f"{resolve_artifact_id(feature_type, dataset_dir)}__"
        f"{training_mode}.pkl"
    )


def resolve_scaler_path(feature_type: str, training_mode: str, dataset_dir: Path = None) -> Path:
    """
    Resolve feature scaler path:
    feature_scaler__<stage>__<dataset>__<feature>__<training_mode>.pkl
    
    Args:
        feature_type: Feature extraction type
        training_mode: 'regular' or 'kfold'
        dataset_dir: Path to dataset directory (optional, defaults to ACTIVE_TRAINING_DIR)
    
    Returns:
        Full path to feature scaler file
    """
    return (
        SCALER_PATH.parent /
        f"{SCALER_PATH.stem}__"
        f"{resolve_artifact_id(feature_type, dataset_dir)}__"
        f"{training_mode}.pkl"
    )