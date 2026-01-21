# src/sincnet_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class SincNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        # Simplified SincNet-style conv layers
        self.conv1 = nn.Conv1d(1, 40, kernel_size=251, stride=1)
        self.conv2 = nn.Conv1d(40, 60, kernel_size=5, stride=1)

        self.pool = nn.MaxPool1d(3)
        self.relu = nn.ReLU()

        # 🔑 KEY FIX: adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Linear(60, embedding_dim)

    def forward(self, x):
        # x: (B, 1, T)
        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        # (B, C, T) → (B, C, 1)
        x = self.adaptive_pool(x)

        # (B, C)
        x = x.squeeze(-1)

        emb = F.normalize(self.fc(x), p=2, dim=1)
        return emb
