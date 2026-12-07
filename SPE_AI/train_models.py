import numpy as np
import torch
import torch.nn as nn
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models_def import SpectrumCNN, SpectrumRNN, SpectrumGNN

NUM_SAMPLES = 512
DT = 0.005
NUM_BINS = 64  # Covers 0 to ~25 Hz


def make_dataset(n_per_class=400):
    X, y = [], []
    t = np.arange(NUM_SAMPLES) * DT
    for label in range(4):
        for _ in range(n_per_class):
            freq = np.random.uniform(1.0, 6.0)
            amp = np.random.uniform(0.5, 2.2)
            phase = np.random.uniform(0, 1)
            p = (freq * t + phase) % 1.0

            if label == 0:
                sig = amp * np.sin(2 * np.pi * p)
            elif label == 1:
                sig = amp * np.where(p < 0.5, 1.0, -1.0)
            elif label == 2:
                sig = amp * np.where(p < 0.5, 4 * p - 1, 3 - 4 * p)
            else:
                sig = amp * (2 * p - 1)

            sig += np.random.normal(0, 0.05, size=NUM_SAMPLES)  # ADC noise
            sig -= np.mean(sig)
            fft_mag = np.abs(np.fft.rfft(sig))[:NUM_BINS]
            fft_mag = fft_mag / (np.max(fft_mag) + 1e-8)
            fft_mag = np.log1p(fft_mag * 20.0) / np.log1p(20.0)
            X.append(fft_mag)
            y.append(label)

    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(y, dtype=torch.long)


X_train, y_train = make_dataset(400)
models = {"cnn": SpectrumCNN(NUM_BINS), "rnn": SpectrumRNN(), "gnn": SpectrumGNN(NUM_BINS)}
criterion = nn.CrossEntropyLoss()

for name, model in models.items():
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(120):
        opt.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        opt.step()
    preds = model(X_train).argmax(dim=1)
    acc = (preds == y_train).float().mean().item() * 100
    print(f"{name.upper()} Training Accuracy: {acc:.1f}%")

torch.save({k: v.state_dict() for k, v in models.items()}, "spectrum_models.pth")
print("Saved spectrum_models.pth successfully!")