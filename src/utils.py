import librosa
import numpy as np
import scipy.signal as sps
from config import (
    SAMPLE_RATE, N_MFCC, N_MELS,
    MODEL_TRAINING_DIRS
)


def resample_audio(audio, original_sr, target_sr=SAMPLE_RATE):
    """
    Resample audio to target sample rate if needed
    
    Args:
        audio: Audio data array
        original_sr: Original sample rate
        target_sr: Target sample rate (default from config)
    
    Returns:
        Resampled audio data and target sample rate
    """
    if original_sr != target_sr:
        number_of_samples = round(len(audio) * float(target_sr) / original_sr)
        audio = sps.resample(audio, number_of_samples)
        return audio, target_sr
    # else
    return audio, original_sr


def extract_mfcc(audio, sample_rate, n_mfcc=N_MFCC):
    """
    Extract MFCC features only
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
        n_mfcc: Number of MFCC coefficients
    
    Returns:
        MFCC features (1D array of size n_mfcc)
    """
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled


def extract_mel_spectrogram(audio, sample_rate, n_mels=N_MELS):
    """
    Extract Mel Spectrogram features
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
        n_mels: Number of mel bands
    
    Returns:
        Mel spectrogram features (1D array of size n_mels)
    """
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_scaled = np.mean(mel_spec_db.T, axis=0)
    return mel_scaled


def extract_spectral_features(audio, sample_rate):
    """
    Extract spectral features (centroid, rolloff, bandwidth, zero crossing rate)
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
    
    Returns:
        Array of 4 spectral features
    """
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate))
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sample_rate))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate))
    zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio))
    
    return np.array([spectral_centroid, spectral_rolloff, spectral_bandwidth, zero_crossing_rate])


def extract_chroma(audio, sample_rate):
    """
    Extract chroma (pitch class) features
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
    
    Returns:
        Chroma features (1D array of size 12)
    """
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
    chroma_scaled = np.mean(chroma.T, axis=0)
    return chroma_scaled


def extract_hybrid_features(audio, sample_rate):
    """
    Extract hybrid features: MFCC + Mel Spectrogram + Chroma + Spectral
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
    
    Returns:
        Combined features (1D array of size 96: 40+40+12+4)
    """
    mfcc_features = extract_mfcc(audio, sample_rate)
    mel_features = extract_mel_spectrogram(audio, sample_rate)
    chroma_features = extract_chroma(audio, sample_rate)
    spectral_features = extract_spectral_features(audio, sample_rate)
    
    combined_features = np.concatenate([
        mfcc_features,      # 40 features
        mel_features,       # 40 features
        chroma_features,    # 12 features
        spectral_features   # 4 features
    ])
    
    return combined_features


def extract_mfcc_mel(audio, sample_rate):
    """
    Extract MFCC + Mel Spectrogram features
    
    Args:
        audio: Audio data array
        sample_rate: Sample rate
    
    Returns:
        Combined features (1D array of size 80: 40+40)
    """
    mfcc_features = extract_mfcc(audio, sample_rate)
    mel_features = extract_mel_spectrogram(audio, sample_rate)
    
    return np.concatenate([mfcc_features, mel_features])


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
        
        # Resample if needed
        audio, sample_rate = resample_audio(audio, sample_rate)
        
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
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def log(log_file, message):
    """Write message to log file with timestamp"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] {message}\n"
    
    with open(log_file, 'a') as f:
        f.write(log_message)
    
    print(message)

def get_training_folder():
    for d in MODEL_TRAINING_DIRS:
        if d.exists() and any(d.iterdir()):
            print(f"Using training folder: {d}")
            return d

    raise FileNotFoundError("No non-empty training folder found.")
