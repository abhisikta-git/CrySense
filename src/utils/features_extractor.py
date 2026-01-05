# features_extractor.py

import librosa
from config import SAMPLE_RATE
from utils.audio_resample import resample_audio
from utils.audio_features import (
    extract_mfcc,
    extract_mel_spectrogram,
    extract_mfcc_mel,
    extract_hybrid_features
)

def extract_features_from_audio(audio, sample_rate, feature_type='hybrid'):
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


def features_extractor(file_path, feature_type='hybrid'):
    """
    Extract features from audio file
    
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
        # Load audio with original sample rate
        audio, sample_rate = librosa.load(file_path, sr=None)
        
        # Check sample rate
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate {sample_rate} in {file_path}")
        
        return extract_features_from_audio(audio, sample_rate, feature_type)
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None
