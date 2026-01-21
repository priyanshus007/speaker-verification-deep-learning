import librosa
import numpy as np
import scipy.signal as signal

def bandpass_filter(audio, sr, low=300, high=3400):
    nyquist = 0.5 * sr
    low = low / nyquist
    high = high / nyquist
    b, a = signal.butter(5, [low, high], btype='band')
    return signal.lfilter(b, a, audio)

def preprocess_audio(path, sr=16000):
    audio, sr = librosa.load(path, sr=sr)

    # Normalize
    audio = (audio - np.mean(audio)) / (np.std(audio) + 1e-8)

    # Band-pass filter
    audio = bandpass_filter(audio, sr)

    # Voice Activity Detection (remove silence)
    audio, _ = librosa.effects.trim(audio, top_db=20)

    return audio, sr
