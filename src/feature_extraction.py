import librosa
import numpy as np

def extract_mel_spectrogram(audio, sr, n_mels=128):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db
