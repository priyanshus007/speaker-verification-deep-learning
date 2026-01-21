# src/prepare_dataset.py
import os
import numpy as np
from preprocess import preprocess_audio
from feature_extraction import extract_mel_spectrogram

DATA_DIR = "data/train"
SAVE_DIR = "data/processed"
MAX_FRAMES = 200

os.makedirs(SAVE_DIR, exist_ok=True)

X, y = [], []

speakers = sorted(os.listdir(DATA_DIR))
speaker_to_id = {spk: idx for idx, spk in enumerate(speakers)}

for speaker in speakers:
    speaker_path = os.path.join(DATA_DIR, speaker)
    label = speaker_to_id[speaker]

    if not os.path.isdir(speaker_path):
        continue

    for file in os.listdir(speaker_path):
        if file.endswith(".wav"):
            path = os.path.join(speaker_path, file)
            audio, sr = preprocess_audio(path)
            mel = extract_mel_spectrogram(audio, sr)

            # Pad / truncate
            if mel.shape[1] < MAX_FRAMES:
                mel = np.pad(mel, ((0, 0), (0, MAX_FRAMES - mel.shape[1])), mode="constant")
            else:
                mel = mel[:, :MAX_FRAMES]

            X.append(mel)
            y.append(label)

X = np.array(X)
y = np.array(y)

np.save(f"{SAVE_DIR}/X.npy", X)
np.save(f"{SAVE_DIR}/y.npy", y)

print("Dataset prepared")
print("X shape:", X.shape)
print("Number of speakers:", len(speaker_to_id))
