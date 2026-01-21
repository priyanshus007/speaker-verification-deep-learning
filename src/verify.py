import torch
import numpy as np
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from preprocess import preprocess_audio
from feature_extraction import extract_mel_spectrogram

# -----------------------------
# SELECT MODEL TYPE
# -----------------------------
MODEL_TYPE = "cnn"   # "cnn" | "lstm" | "sincnet"

# -----------------------------
# Load model
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

if MODEL_TYPE == "cnn":
    from cnn_model import CNN_Speaker
    model = CNN_Speaker()
    model.load_state_dict(torch.load("outputs/models/cnn_model.pth", map_location=device))

elif MODEL_TYPE == "lstm":
    from lstm_model import LSTM_Speaker
    model = LSTM_Speaker()
    model.load_state_dict(torch.load("outputs/models/lstm_model.pth", map_location=device))

elif MODEL_TYPE == "sincnet":
    from sincnet_model import SincNet
    model = SincNet()
    model.load_state_dict(torch.load("outputs/models/sincnet_model.pth", map_location=device))

model = model.to(device)
model.eval()

# -----------------------------
# Enrollment speaker
# -----------------------------
ENROLL_SPK = "id10002"
ENROLL_FILES = [
    "data/test/id10002/0.wav",
    "data/test/id10002/1.wav",
    "data/test/id10002/2.wav"
]

MAX_FRAMES = 400
THRESHOLD = 0.02

def get_embedding(wav):
    if MODEL_TYPE == "sincnet":
        audio, _ = librosa.load(wav, sr=16000)
        audio = audio[:16000]
        audio = torch.tensor(audio).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            emb = model(audio).cpu().numpy()
    else:
        audio, sr = preprocess_audio(wav)
        mel = extract_mel_spectrogram(audio, sr)
        if mel.shape[1] < MAX_FRAMES:
            mel = np.pad(mel, ((0,0),(0,MAX_FRAMES-mel.shape[1])))
        else:
            mel = mel[:, :MAX_FRAMES]
        mel = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            emb = model(mel).cpu().numpy()

    return emb

# -----------------------------
# Enrollment embedding
# -----------------------------
enroll_embs = [get_embedding(w) for w in ENROLL_FILES]
enroll_emb = normalize(np.mean(enroll_embs, axis=0))

# -----------------------------
# Verify all test files
# -----------------------------
print(f"\n=== Verification using {MODEL_TYPE.upper()} ===\n")

for spk in os.listdir("data/test"):
    for f in os.listdir(f"data/test/{spk}"):
        if not f.endswith(".wav"):
            continue

        emb = normalize(get_embedding(f"data/test/{spk}/{f}"))
        score = cosine_similarity(enroll_emb, emb)[0][0]
        decision = "ACCEPT" if score >= THRESHOLD else "REJECT"
        true = "GENUINE" if spk == ENROLL_SPK else "IMPOSTOR"

        print(f"{spk}/{f} | {true} | Score: {score:.4f} | {decision}")
