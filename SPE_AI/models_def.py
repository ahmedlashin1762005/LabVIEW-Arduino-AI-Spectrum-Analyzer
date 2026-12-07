import torch
import torch.nn as nn
import numpy as np

CLASSES = ["Sine", "Square", "Triangle", "Sawtooth"]

class SpectrumCNN(nn.Module):
    def __init__(self, num_bins=64, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(4),
            nn.Flatten(),
            nn.Linear(32 * 4, num_classes),
        )

    def forward(self, x):
        return self.net(x.unsqueeze(1))


class SpectrumRNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=32, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        out, _ = self.gru(x.unsqueeze(-1))
        return self.fc(out.max(dim=1).values)


def build_spectral_adjacency(num_bins=64):
    A = np.eye(num_bins, dtype=np.float32)
    for i in range(num_bins):
        if i + 1 < num_bins:
            A[i, i + 1] = A[i + 1, i] = 0.5
        for h in (2, 3):
            if i > 0 and i * h < num_bins:
                A[i, i * h] = A[i * h, i] = 1.0
    D_inv_sqrt = np.diag(1.0 / np.sqrt(A.sum(axis=1)))
    return torch.tensor(D_inv_sqrt @ A @ D_inv_sqrt, dtype=torch.float32)


class SpectrumGNN(nn.Module):
    def __init__(self, num_bins=64, num_classes=4):
        super().__init__()
        self.register_buffer("A_hat", build_spectral_adjacency(num_bins))
        self.w1 = nn.Linear(1, 16)
        self.w2 = nn.Linear(16, 32)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        h = torch.relu(torch.matmul(self.A_hat, self.w1(x.unsqueeze(-1))))
        h = torch.relu(torch.matmul(self.A_hat, self.w2(h)))
        return self.fc(h.max(dim=1).values)