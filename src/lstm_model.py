import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM_Speaker(nn.Module):
    def __init__(self, input_size=128, hidden_size=128):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size * 2, 128)

    def forward(self, x):
        x = x.squeeze(1)        # (B, Mel, T)
        x = x.permute(0, 2, 1)  # (B, T, Mel)

        _, (hn, _) = self.lstm(x)
        h = torch.cat((hn[-2], hn[-1]), dim=1)

        emb = F.normalize(self.fc(h), p=2, dim=1)
        return emb
