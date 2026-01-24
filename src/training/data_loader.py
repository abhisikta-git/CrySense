# src/training/data_loader.py
"""Data loading and preprocessing functions"""

import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder, StandardScaler

# from utils.features_extractor import extract_features
from utils.features_extractor import extract_features, extract_features_from_cache

from config import FEATURE_TYPE, SAMPLE_RATE
import librosa


def load_data_from_folders(base_path, feature_type=FEATURE_TYPE):
    """
    Load audio files from subfolders and extract features
    
    Args:
        base_path: Path to folder containing category subfolders
        feature_type: Type of features to extract ('mfcc', 'mel', 'mfcc_mel', 'hybrid')
    
    Returns:
        List of [features, category_name] pairs
    """
    extracted_features = []
    
    if not base_path.exists():
        print(f"ERROR: Base path does not exist: {base_path}")
        return extracted_features
    
    # Get all category folders
    categories = [d for d in base_path.iterdir() if d.is_dir()]
    print(f"Found {len(categories)} categories: {[c.name for c in categories]}")
    print(f"Using feature type: {feature_type}")
    
    # Process each category
    for category_folder in categories:
        category_name = category_folder.name
        audio_files = list(category_folder.glob('*.wav'))
        
        print(f"\nProcessing category: {category_name} ({len(audio_files)} files)")
        
        success_count = 0
        for audio_file in tqdm(audio_files, desc=category_name):
            features = extract_features(audio_file, feature_type=feature_type)
            if features is not None:
                extracted_features.append([features, category_name])
                success_count += 1
        
        print(f"  Successfully extracted: {success_count}/{len(audio_files)} files")
    
    return extracted_features


def load_raw_data_cache(base_path):
    """
    Load raw audio into memory
    
    Returns:
        List of (audio, sample_rate, category_name) tuples
    """
    raw_cache = []
    
    if not base_path.exists():
        print(f"ERROR: Base path does not exist: {base_path}")
        return raw_cache
        
    categories = [d for d in base_path.iterdir() if d.is_dir()]
    print(f"\nCaching raw audio for {len(categories)} categories...")
    
    for category_folder in categories:
        category_name = category_folder.name
        audio_files = list(category_folder.glob('*.wav'))
        
        print(f"  Loading: {category_name} ({len(audio_files)} files)")
        
        for audio_file in tqdm(audio_files, desc=f"Loading {category_name}", leave=False):
            try:
                audio, sr = librosa.load(audio_file, sr=None)
                if sr != SAMPLE_RATE:
                    print(f"Warning: {audio_file.name} has SR {sr}, expected {SAMPLE_RATE}")
                    continue
                raw_cache.append((audio, sr, category_name))
            except Exception as e:
                print(f"Error loading {audio_file}: {e}")
                
    return raw_cache


def prepare_data_from_cache(raw_cache, feature_type=FEATURE_TYPE):
    """
    Extract features from in-memory cache
    """
    print(f"Extracting {feature_type} features from cache...")
    extracted_features = []
    
    for audio, sr, category_name in tqdm(raw_cache, desc="Extracting"):
        features = extract_features_from_cache(
            audio,
            sr,
            feature_type=feature_type
        )
        # features = extract_features((audio, sr), feature_type)
        # features = _extract_features_from_audio(audio, sr, feature_type)
        # features = extract_features_from_audio(audio, sr, feature_type=feature_type)
        if features is not None:
            # Reformat to match original structure: [features, class]
            extracted_features.append([features, category_name])
            
    return _process_features_to_arrays(extracted_features)


def _process_features_to_arrays(extracted_features):
    """Helper to convert feature list to model inputs"""
    if len(extracted_features) == 0:
        print("No features extracted.")
        return None, None, None, None, None
    
    # Create DataFrame for easier manipulation
    extracted_features_df = pd.DataFrame(extracted_features, columns=['feature', 'class'])
    
    # Convert to numpy arrays
    X = np.array(extracted_features_df['feature'].tolist())
    y = np.array(extracted_features_df['class'].tolist())
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # One-hot encode
    y_onehot = pd.get_dummies(y_encoded).values
    
    return X_scaled, y_onehot, y_encoded, label_encoder, scaler


def prepare_data(base_path, feature_type=FEATURE_TYPE):
    """
    Load and prepare data for training
    
    Args:
        base_path: Path to training data folder
        feature_type: Type of features to extract
    
    Returns:
        Tuple of (X_scaled, y_onehot, y_encoded, label_encoder, scaler)
        Returns (None, None, None, None, None) if no features extracted
    """
    print("Loading and extracting features...")
    extracted_features = load_data_from_folders(base_path, feature_type=feature_type)
    
    if len(extracted_features) == 0:
        print("No features extracted. Check your data path.")
        return None, None, None, None, None
    
    # Create DataFrame for easier manipulation
    extracted_features_df = pd.DataFrame(extracted_features, columns=['feature', 'class'])
    print(f"\nTotal samples: {len(extracted_features_df)}")
    print(f"Class distribution:\n{extracted_features_df['class'].value_counts()}")
    
    # Use helper to process
    return _process_features_to_arrays(extracted_features)