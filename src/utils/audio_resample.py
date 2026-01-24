# src/utils/audio_resample.py

"""
Do you still need resample_audio?

No - not if your preprocessing pipeline is correct.

All training audio goes through FFmpeg preprocessing

Everything is written to 02_preprocessed

Sample rate is forced to 8000 Hz
"""

import scipy.signal as sps
from config import SAMPLE_RATE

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
