# src/register.py
import torch
import os
from cnn_model import CNN_Speaker
from preprocess import preprocess_audio
from feature_extraction import extract_mel_spectrogram
import numpy as np

# -----------------------------
# Paths (CHANGE ONLY THESE IF NEEDED)
# -----------------------------
ENROLL_WAV = "data/test/id10002/0.wav"

MODEL_PATH = "outputs/models/cnn_model.pth"
SAVE_PATH = "outputs/models/enroll_embedding.pt"

os.makedirs("outputs/models", exist_ok=True)

# -----------------------------
# Load model
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN_Speaker().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -----------------------------
# Preprocess + Feature extraction
# -----------------------------
audio, sr = preprocess_audio(ENROLL_WAV)
mel = extract_mel_spectrogram(audio, sr)

# Pad / truncate (MUST match training)
MAX_FRAMES = 400
if mel.shape[1] < MAX_FRAMES:
    mel = np.pad(mel, ((0, 0), (0, MAX_FRAMES - mel.shape[1])), mode="constant")
else:
    mel = mel[:, :MAX_FRAMES]

mel = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float().to(device)

# -----------------------------
# Extract embedding
# -----------------------------
with torch.no_grad():
    enroll_embedding = model(mel)

torch.save(enroll_embedding.cpu(), SAVE_PATH)

print("✅ Speaker registered successfully")
print("Embedding shape:", enroll_embedding.shape)
