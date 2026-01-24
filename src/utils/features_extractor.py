# src/utils/features_extractor.py

import librosa
import numpy as np
from config import SAMPLE_RATE, FEATURE_TYPE, TARGET_DURATION_SEC, FIX_LENGTH_STRATEGY
from utils.audio_resample import resample_audio
from utils.audio_features import (
    extract_mfcc,
    extract_mel_spectrogram,
    extract_mfcc_mel,
    extract_hybrid_features
)

# Calculate target samples from config
TARGET_SAMPLES = SAMPLE_RATE * TARGET_DURATION_SEC


def fix_audio_length(audio, target_samples=TARGET_SAMPLES, strategy=FIX_LENGTH_STRATEGY):
    """
    Fix audio length to match training data preprocessing.
    This MUST match the length fixing used during training/augmentation.
    
    Args:
        audio: Audio array
        target_samples: Target number of samples
        strategy: Length fixing strategy ('random_crop', 'center_crop', 'start_crop')
    
    Returns:
        Fixed-length audio array
    """
    current_length = len(audio)
    
    # Case 1: Audio is too long - crop it
    if current_length > target_samples:
        if strategy == "random_crop":
            # For prediction, use center crop for consistency
            start = (current_length - target_samples) // 2
            return audio[start:start + target_samples]
            
        elif strategy == "center_crop":
            start = (current_length - target_samples) // 2
            return audio[start:start + target_samples]
        
        elif strategy == "start_crop":
            return audio[:target_samples]
        
        else:
            # Default to center crop
            start = (current_length - target_samples) // 2
            return audio[start:start + target_samples]
    
    # Case 2: Audio is too short - pad with silence
    elif current_length < target_samples:
        pad_amount = target_samples - current_length
        # Pad at the end with zeros (silence)
        audio = np.pad(audio, (0, pad_amount), mode='constant', constant_values=0)
        return audio
    
    # Case 3: Audio is exactly right length
    return audio


def _extract_features_from_audio(audio, sample_rate, feature_type=FEATURE_TYPE):
    """
    Extract features from pre-loaded audio data
    """
    # Extract features based on type
    if feature_type == 'mfcc':
        return extract_mfcc(audio, sample_rate)
    
    elif feature_type == 'mel':
        return extract_mel_spectrogram(audio, sample_rate)
    
    elif feature_type == 'mfcc_mel':
        return extract_mfcc_mel(audio, sample_rate)
    
    elif feature_type == 'hybrid':
        return extract_hybrid_features(audio, sample_rate)
    
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}. "
                           f"Choose from: 'mfcc', 'mel', 'mfcc_mel', 'hybrid'")


def extract_features(file_path, feature_type='hybrid'):
    """
    Extract features from audio file with proper preprocessing.
    
    IMPORTANT: This function applies the SAME preprocessing as training data:
    1. Load audio at target sample rate
    2. Fix length to TARGET_DURATION_SEC (3 seconds)
    3. Extract features
    
    Args:
        file_path: Path to audio file
        feature_type: Type of features to extract
            - 'mfcc': MFCC only (40 features)
            - 'mel': Mel Spectrogram only (40 features)
            - 'mfcc_mel': MFCC + Mel (80 features)
            - 'hybrid': All features (96 features) [DEFAULT]
    
    Returns:
        Feature array or None if error
    """
    try:
        # Load audio at target sample rate
        audio, sample_rate = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # CRITICAL: Fix audio length to match training data
        # Training data was processed to exactly TARGET_DURATION_SEC
        audio = fix_audio_length(audio, TARGET_SAMPLES, FIX_LENGTH_STRATEGY)
        
        # Extract features from fixed-length audio
        return _extract_features_from_audio(audio, sample_rate, feature_type)
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def extract_features_from_cache(audio, sample_rate, feature_type=FEATURE_TYPE):
    """
    Extract features from cached (in-memory) audio.

    Args:
        audio: 1D numpy array (audio signal)
        sample_rate: sample rate of the audio
        feature_type: feature type to extract

    Returns:
        Feature array or None if error
    """
    try:
        # Resample if needed
        if sample_rate != SAMPLE_RATE:
            audio = resample_audio(audio, sample_rate, SAMPLE_RATE)
            sample_rate = SAMPLE_RATE
        
        # CRITICAL: Fix audio length to match training data
        audio = fix_audio_length(audio, TARGET_SAMPLES, FIX_LENGTH_STRATEGY)

        return _extract_features_from_audio(audio, sample_rate, feature_type)

    except Exception as e:
        print(f"Error processing cached audio: {e}")
        return None