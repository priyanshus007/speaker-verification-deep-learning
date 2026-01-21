# src/train_sincnet.py

import os
import torch
import numpy as np
import random
import librosa
from torch.utils.data import Dataset, DataLoader
from sincnet_model import SincNet

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "data/train"
SAMPLE_RATE = 16000
MAX_LEN = 8000          # 0.5 second (FAST)
BATCH_SIZE = 2          # CPU safe
EPOCHS = 8              # Enough for comparison
LR = 0.001

# -----------------------------
# Contrastive Loss
# -----------------------------
class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        dist = torch.norm(e1 - e2, dim=1)
        loss = label * dist**2 + (1 - label) * torch.clamp(self.margin - dist, min=0)**2
        return loss.mean()

# -----------------------------
# Audio Pair Dataset (PRELOADED)
# -----------------------------
class AudioPairDataset(Dataset):
    def __init__(self, data_dir):
        self.audio = []
        self.labels = []

        speakers = sorted(os.listdir(data_dir))
        speaker_to_id = {spk: i for i, spk in enumerate(speakers)}

        print("Loading audio into memory (one-time)...")

        for spk in speakers:
            spk_path = os.path.join(data_dir, spk)
            if not os.path.isdir(spk_path):
                continue

            for file in os.listdir(spk_path):
                if file.endswith(".wav"):
                    path = os.path.join(spk_path, file)
                    audio, _ = librosa.load(path, sr=SAMPLE_RATE)

                    if len(audio) < MAX_LEN:
                        audio = np.pad(audio, (0, MAX_LEN - len(audio)))
                    else:
                        audio = audio[:MAX_LEN]

                    self.audio.append(audio)
                    self.labels.append(speaker_to_id[spk])

        self.audio = np.array(self.audio)
        self.labels = np.array(self.labels)
        self.unique_labels = np.unique(self.labels)

        print(f"Loaded {len(self.audio)} audio files")

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, idx):
        x1 = self.audio[idx]
        y1 = self.labels[idx]

        if random.random() < 0.5:
            # Positive pair
            idx2 = random.choice(np.where(self.labels == y1)[0])
            label = 1
        else:
            # Negative pair
            neg_label = random.choice(self.unique_labels[self.unique_labels != y1])
            idx2 = random.choice(np.where(self.labels == neg_label)[0])
            label = 0

        x2 = self.audio[idx2]

        x1 = torch.tensor(x1).unsqueeze(0).float()
        x2 = torch.tensor(x2).unsqueeze(0).float()

        return x1, x2, torch.tensor(label).float()

# -----------------------------
# TRAINING
# -----------------------------
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = AudioPairDataset(DATA_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = SincNet().to(device)
    criterion = ContrastiveLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("\nStarting SincNet training...\n")

    for epoch in range(EPOCHS):
        epoch_loss = 0.0

        for x1, x2, label in loader:
            x1 = x1.to(device)
            x2 = x2.to(device)
            label = label.to(device)

            optimizer.zero_grad()

            e1 = model(x1)
            e2 = model(x2)

            loss = criterion(e1, e2, label)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {epoch_loss:.4f}")

    os.makedirs("outputs/models", exist_ok=True)
    torch.save(model.state_dict(), "outputs/models/sincnet_model.pth")

    print("\n✅ SincNet training completed")
    print("Model saved to outputs/models/sincnet_model.pth")

# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    train()
