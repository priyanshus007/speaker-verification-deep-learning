# src/train.py
import torch
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
from cnn_model import CNN_Speaker

# -------------------------
# Contrastive Loss
# -------------------------
class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=2.0):   # ↑ increased margin
        super().__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        dist = torch.norm(e1 - e2, dim=1)
        loss = label * dist**2 + (1 - label) * torch.clamp(self.margin - dist, min=0)**2
        return loss.mean()

# -------------------------
# Pair Dataset
# -------------------------
class PairDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.labels = np.unique(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x1 = self.X[idx]
        y1 = self.y[idx]

        if random.random() < 0.5:
            # Positive pair (same speaker)
            idx2 = random.choice(np.where(self.y == y1)[0])
            label = 1
        else:
            # Negative pair (different speaker)
            neg_label = random.choice(self.labels[self.labels != y1])
            idx2 = random.choice(np.where(self.y == neg_label)[0])
            label = 0

        x2 = self.X[idx2]
        return x1, x2, label

# -------------------------
# Load Data
# -------------------------
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

X = torch.tensor(X).unsqueeze(1).float()
y = np.array(y)

dataset = PairDataset(X, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -------------------------
# Train Model
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN_Speaker().to(device)

criterion = ContrastiveLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 15   # ↑ increased epochs

for epoch in range(EPOCHS):
    epoch_loss = 0
    for x1, x2, label in loader:
        x1, x2 = x1.to(device), x2.to(device)
        label = label.float().to(device)

        optimizer.zero_grad()
        e1 = model(x1)
        e2 = model(x2)

        loss = criterion(e1, e2, label)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {epoch_loss:.4f}")

torch.save(model.state_dict(), "outputs/models/cnn_model.pth")
print("Model training completed.")
