# src/verify_all_models.py

import os
import torch
import numpy as np
import librosa
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from preprocess import preprocess_audio
from feature_extraction import extract_mel_spectrogram

from cnn_model import CNN_Speaker
from lstm_model import LSTM_Speaker
from sincnet_model import SincNet

# -----------------------------
# CONFIG
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEST_DIR = "data/test"
ENROLL_SPK = "id10002"
ENROLL_FILES = [
    "data/test/id10002/0.wav",
    "data/test/id10002/1.wav",
    "data/test/id10002/2.wav",
]

MAX_FRAMES = 200
SAMPLE_RATE = 16000

MODELS = {
    "CNN": (CNN_Speaker, "outputs/models/cnn_model.pth"),
    "LSTM": (LSTM_Speaker, "outputs/models/lstm_model.pth"),
    "SincNet": (SincNet, "outputs/models/sincnet_model.pth"),
}

# -----------------------------
# EMBEDDING EXTRACTION
# -----------------------------
def extract_embedding(model, model_name, wav_path):
    if model_name == "SincNet":
        audio, _ = librosa.load(wav_path, sr=SAMPLE_RATE)
        audio = audio[:8000]
        audio = torch.tensor(audio).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            emb = model(audio).cpu().numpy()
    else:
        audio, sr = preprocess_audio(wav_path)
        mel = extract_mel_spectrogram(audio, sr)
        if mel.shape[1] < MAX_FRAMES:
            mel = np.pad(mel, ((0, 0), (0, MAX_FRAMES - mel.shape[1])))
        else:
            mel = mel[:, :MAX_FRAMES]
        mel = torch.tensor(mel).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            emb = model(mel).cpu().numpy()

    return normalize(emb)

# -----------------------------
# EER + FAR + FRR COMPUTATION
# -----------------------------
def compute_eer_far_frr(genuine, impostor):
    scores = np.concatenate([genuine, impostor])
    thresholds = np.sort(scores)

    fars, frrs = [], []

    for t in thresholds:
        far = np.mean(impostor >= t)
        frr = np.mean(genuine < t)
        fars.append(far)
        frrs.append(frr)

    fars = np.array(fars)
    frrs = np.array(frrs)

    idx = np.argmin(np.abs(fars - frrs))

    eer = (fars[idx] + frrs[idx]) / 2.0
    eer_far = fars[idx]
    eer_frr = frrs[idx]

    return eer, eer_far, eer_frr

# -----------------------------
# MODEL EVALUATION
# -----------------------------
def evaluate_model(model_name, model_class, model_path):
    model = model_class().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # Enrollment
    enroll_embs = [extract_embedding(model, model_name, w) for w in ENROLL_FILES]
    enroll_emb = normalize(np.mean(enroll_embs, axis=0))

    genuine_scores = []
    impostor_scores = []

    for spk in os.listdir(TEST_DIR):
        spk_path = os.path.join(TEST_DIR, spk)
        if not os.path.isdir(spk_path):
            continue

        for f in os.listdir(spk_path):
            if not f.endswith(".wav"):
                continue

            emb = extract_embedding(model, model_name, os.path.join(spk_path, f))
            score = cosine_similarity(enroll_emb, emb)[0][0]

            if spk == ENROLL_SPK:
                genuine_scores.append(score)
            else:
                impostor_scores.append(score)

    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)

    eer, far, frr = compute_eer_far_frr(genuine_scores, impostor_scores)

    return {
        "avg_genuine": np.mean(genuine_scores),
        "avg_impostor": np.mean(impostor_scores),
        "eer": eer,
        "far": far,
        "frr": frr
    }

# -----------------------------
# MAIN
# -----------------------------
print("\n=== SPEAKER VERIFICATION COMPARISON (EER, FAR, FRR) ===\n")

results = {}

for name, (cls, path) in MODELS.items():
    print(f"Evaluating {name}...")
    results[name] = evaluate_model(name, cls, path)

print("\n=== FINAL COMPARISON SUMMARY ===\n")
print(f"{'Model':<10} {'Genuine':<10} {'Impostor':<10} {'EER':<8} {'FAR':<8} {'FRR':<8}")
print("-" * 60)

for model, r in results.items():
    print(
        f"{model:<10} "
        f"{r['avg_genuine']:<10.4f} "
        f"{r['avg_impostor']:<10.4f} "
        f"{r['eer']:<8.4f} "
        f"{r['far']:<8.4f} "
        f"{r['frr']:<8.4f}"
    )
