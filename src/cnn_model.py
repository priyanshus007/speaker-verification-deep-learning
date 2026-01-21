import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_Speaker(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # 🔹 This fixes variable input size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((8, 8))

        self.fc = nn.Linear(64 * 8 * 8, 128)

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        embedding = F.normalize(self.fc(x), p=2, dim=1)
        return embedding
