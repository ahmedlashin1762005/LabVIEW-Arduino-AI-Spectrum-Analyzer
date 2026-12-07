# Signal Generation & AI-Powered Spectrum Analysis Suite

**Author:** Ahmed Diaa Lashin  
**Academic Level:** 3rd Year — Electronics and Communications Engineering (ECE)  
**University:** Al-Azhar University  

---

## Overview

This repository brings together five progressive engineering projects built around **LabVIEW**, **NI-VISA**, **Python**, **Arduino Uno** (both **Proteus ISIS** simulation and physical hardware), and **Deep Learning (PyTorch)**. Starting from pure software signal generation and spectral analysis in LabVIEW, the suite evolves into a hardware-in-the-loop Function Generator and real-time Spectrum Analyzer enhanced with **CNN**, **RNN**, and **GNN** waveform classifiers.

---

## Repository Structure

```text
├── 01_Function_Generator_LabVIEW/        # Pure LabVIEW Function Generator
├── 02_Function_Generator_Arduino_VISA/   # LabVIEW + NI-VISA + Python + Arduino/Proteus
├── 03_Spectrum_Analyzer_LabVIEW/         # Pure LabVIEW FFT Spectrum Analyzer
├── 04_Spectrum_Analyzer_Arduino_VISA/    # Real-time Spectrum Analyzer with Arduino/Proteus
├── 05_Spectrum_Analyzer_AI/              # AI Spectrum Analyzer (CNN, RNN, GNN via PyTorch)
└── README.md
```

*(Note: Folder names may vary slightly depending on your local directory layout.)*

---

## Tech Stack & Prerequisites

| Component | Purpose |
| :--- | :--- |
| **NI LabVIEW** | Front Panel UI, signal visualization (`Waveform Chart` & `Waveform Graph`), FFT processing |
| **NI-VISA** | Serial communication (`VISA Configure Serial Port`, `VISA Write`, `VISA Read`, `VISA Flush`, `VISA Close`) |
| **Python 3.x** | Parameter validation, SCPI-style command formatting, and Deep Learning inference (`Python Node`) |
| **PyTorch & NumPy** | Training and real-time inference for `1D-CNN`, `GRU-RNN`, and `GCN-GNN` |
| **Arduino Uno / IDE** | `Timer1` Fast PWM (`62.5 kHz`) waveform synthesis and `ADC` sampling (`200 Hz`, `dt = 0.005 s`) |
| **Proteus ISIS & Virtual COM** | Circuit simulation (`COMPIM`, `1 kΩ + 1 µF` RC Low-Pass Filter, Oscilloscope) via `com0com` / `VSPD` |

> **Important Setup Note:** Ensure **LabVIEW**, **NI-VISA**, and **Python** share the exact same bitness (`32-bit` or `64-bit`) on Windows so the LabVIEW `Python Node` loads without compatibility errors.

---

## Projects Breakdown

### 1. Function Generator (LabVIEW Only)
A standalone software Function Generator built entirely inside LabVIEW.
- **Waveforms:** Sine, Square, Triangle, Sawtooth.
- **Controls:** Frequency (`Hz`), Amplitude (`V`), and DC Offset (`V`).
- **Output:** Real-time time-domain plotting on a `Waveform Chart`.

### 2. Function Generator (LabVIEW + NI-VISA + Python + Arduino / Proteus)
A hardware-in-the-loop Function Generator combining LabVIEW, Python, NI-VISA, and Arduino Uno.
- **Python Node (`wave_gen.py`):** Validates user inputs, clamps voltage to Arduino's safe `0–5 V` range, and formats serial commands (`<type>,<freq>,<amp>,<offset>\n`).
- **NI-VISA Communication:** Uses a `Shift Register` + `Case Structure` to transmit commands via `VISA Write` only when parameters change, preventing serial buffer flooding (`38400 baud`).
- **Arduino & Hardware / Proteus:**
  - Generates `62.5 kHz` 8-bit Fast PWM on **Pin 9** (`Timer1`).
  - **With Proteus / RC Filter:** Passes PWM through a Low-Pass RC Filter (`R = 1 kΩ`, `C = 1 µF`, cutoff `fc ≈ 159 Hz`), then samples the analog output on **`A0`** (averaged over 8 readings) and streams voltage back to LabVIEW and the Proteus Oscilloscope.
  - **Direct Arduino Kit (No RC Filter):** Streams the synthesized `vOut` value directly over USB Serial to LabVIEW.

### 3. Spectrum Analyzer (LabVIEW Only)
A pure LabVIEW frequency-domain analyzer that applies **Fast Fourier Transform (FFT)** to software-generated waveforms.
- **Signal Processing:** Uses `Build Waveform` and `Spectral Measurements` (`Magnitude (Peak)`, `Hanning` window) to display the fundamental frequency and harmonic components on a `Waveform Graph`.

### 4. Spectrum Analyzer (LabVIEW + NI-VISA + Python + Arduino / Proteus)
Extends Project 2 into a live hardware Spectrum Analyzer.
- **Rolling Sample Buffer:** Collects a sliding window of **`512` samples** inside LabVIEW (`Build Array` + `Array Size` + `Delete From Array`) at `dt = 0.005 s` (`fs = 200 Hz`).
- **DC Removal:** Subtracts the signal mean (`Mean` + `Subtract`) to eliminate the `0 Hz` DC spike caused by the `2.5 V` offset.
- **Live Spectrum:** Plots clean fundamental and odd/even harmonic peaks (`0–25 Hz`) in real time on `Spectrum (Hz)`.

### 5. AI-Powered Spectrum Analyzer (CNN, RNN, GNN)
An intelligent Spectrum Analyzer (`SPE_AI.vi`) integrating three PyTorch Deep Learning models directly inside LabVIEW via a second `Python Node`.
- **Feature Extraction:** Computes the `64`-bin FFT magnitude of the DC-removed `512`-sample window with log-compression (`log1p`) to highlight weaker harmonics (such as the `1/9` 3rd harmonic of Triangle waves).
- **Models (`models_def.py` & `train_models.py`):**
  - **1D-CNN (`SpectrumCNN`):** Captures local spectral peak shapes and harmonic spacing using `Conv1d` + `AdaptiveMaxPool1d`.
  - **RNN (`SpectrumRNN`):** Uses a Bidirectional `GRU` over frequency bins with global max pooling to model sequential spectral dependencies.
  - **GNN (`SpectrumGNN`):** A 2-layer Graph Convolutional Network (`GCN`) modeling frequency bins as graph nodes connected by adjacent (`i ↔ i+1`) and harmonic (`f ↔ 2f, 3f`) edges via a normalized adjacency matrix `Â`.
- **Live Inference (`ai_spectrum.py`):** Caches the trained weights (`spectrum_models.pth`) in memory and outputs the predicted waveform class and confidence percentage (e.g., `[GNN] Square (99.1%)`) based on the model selected from the LabVIEW Front Panel.

---

## How to Run (Projects 2, 4, and 5)

1. **Install Python dependencies** (for Project 5):
   ```bash
   pip install torch numpy
   ```
2. **Train the AI models** (for Project 5):
   ```bash
   cd 05_Spectrum_Analyzer_AI
   python train_models.py
   ```
   This generates `spectrum_models.pth` alongside `models_def.py` and `ai_spectrum.py`.
3. **Upload / Load Arduino Firmware:**
   - **Proteus Mode:** Export compiled binary (`.hex`) from Arduino IDE, load it into `ARDUINO UNO R3` in Proteus, configure `COMPIM` (`COM10`, `38400 baud`), and press **Play**.
   - **Hardware Mode:** Upload the direct-serial `.ino` sketch to Arduino Uno and close the Arduino Serial Monitor.
4. **Run LabVIEW:**
   - Open the `.vi` file, set `COMPort` (`COM11` for Proteus Virtual COM pair, or the Uno's `COM` port for hardware), and click **Run** (single arrow).
