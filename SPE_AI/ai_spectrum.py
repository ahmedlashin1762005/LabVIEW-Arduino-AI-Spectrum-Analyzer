import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from models_def import SpectrumCNN, SpectrumRNN, SpectrumGNN, CLASSES

_CACHE = {}


def _load_models():
    if not _CACHE:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ckpt = torch.load(os.path.join(base_dir, "spectrum_models.pth"), map_location="cpu")
        for key, cls in [("cnn", SpectrumCNN), ("rnn", SpectrumRNN), ("gnn", SpectrumGNN)]:
            m = cls()
            m.load_state_dict(ckpt[key])
            m.eval()
            _CACHE[key] = m


def predict_spectrum(samples, model_idx):
    """
    samples: 1D DBL array from LabVIEW (512 points, DC removed)
    model_idx: 0=CNN, 1=RNN, 2=GNN
    """
    arr = np.array(samples, dtype=np.float32)
    if len(arr) < 64:
        return "Collecting samples..."

    _load_models()
    arr = arr - np.mean(arr)
    fft_mag = np.abs(np.fft.rfft(arr))[:64]
    fft_mag = fft_mag / (np.max(fft_mag) + 1e-8)
    fft_mag = np.log1p(fft_mag * 20.0) / np.log1p(20.0)

    model_key = ["cnn", "rnn", "gnn"][int(model_idx) % 3]
    with torch.no_grad():
        logits = _CACHE[model_key](torch.tensor(fft_mag, dtype=torch.float32).unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item()) * 100.0

    return f"[{model_key.upper()}] {CLASSES[idx]} ({conf:.1f}%)"