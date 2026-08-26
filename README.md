# bay-of-bengal-seismic-ml
Automated 3D U-Net structural interpretation and fault-tracking pipeline for deep water turbidite systems in the Bengal Fan basin

# Bay of Bengal Subsurface ML (`bay-of-bengal-seismic-ml`)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![SDG Alignment](https://img.shields.io/badge/SDG-Aligned-green.svg)](https://sdgs.un.org/goals)

An end-to-end, production-ready machine learning pipeline for automated structural interpretation, fault tracking, and direct hydrocarbon indicator (DHI) classification in complex deepwater turbidite systems. 

Optimized for the geological realities of the **Bengal Fan Basin**, this repository provides high-performance data engineering pipelines to process massive `SEG-Y` seismic profiles and `LAS` well logs, significantly accelerating asset evaluation for the **Bangladesh Offshore Bidding Round**.

---

## 🎯 Strategic & SDG Value Proposition

This framework solves the high-risk "cold start" problem in frontier basins by deploying transfer learning from open global datasets onto localized structural systems. 

### 🟢 SDG 7: Affordable and Clean Energy
Optimizes drilling success rates using deep learning (3D U-Nets) to map deepwater traps. Reducing "dry holes" lowers exploration capital expenditure and lifetime carbon footprints, accelerating a stable transition from coal to domestic natural gas.

### 🟡 SDG 13: Climate Action & Carbon Storage (CCS)
Dual-purpose architecture. The structural mapping models invert seamlessly to identify deep saline aquifers and depleted reservoirs suitable for long-term **Carbon Capture and Storage (CCS)** asset conversion.

### 🔵 SDG 14: Life Below Water
Integrates passive geomechanical boundary tracking to minimize high-intensity physical seismic re-surveys, preserving hyper-sensitive marine ecosystems and migration corridors in the Bay of Bengal.

---

## 🛠️ Architecture & Pipeline Overview

```
[Raw SEG-Y Data] ──► [Segyio Parser] ──► [STFT & Denoising] ──► [Patch Extraction]│┌──────────────────────────────────────────────────────────────────────┘▼[3D U-Net Model] ──► [Probability Vol.] ──► [Canny Edge / Skeletonization] ──► [Fault Maps]
```
1. **Ingestion & Parsing:** Efficient memory-mapped streaming of multi-gigabyte `SEG-Y` binary files via `segyio`.
2. **Signal Preprocessing:** Low-pass filtering, AGC (Automatic Gain Control), and Short-Time Fourier Transforms (STFT) to eliminate structural noise in shallow gas zones.
3. **Segmentation & Tracking:** A deep convolutional 3D U-Net engine trained on open-source repositories to automatically extract horizons and discontinuous fault zones.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.10 or 3.11
* NVIDIA GPU with CUDA 11.8+ (Highly recommended for 3D volume inference)

### Installation
```bash
# Clone the repository
git clone https://github.com
cd bay-of-bengal-seismic-ml

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

# Install production and geocomputation dependencies
pip install -r requirements.txt
```

### Data Pipeline Configuration
To train or test the models, download open-source training data 
```
├── data/│   ├── raw/            # Place raw SEG-Y and LAS files here│   ├── processed/      # Normalized numpy arrays and patches│   └── models/         # Serialized .pt or .onnx model weight.
```
---

## 💻 Usage Examples

### 1. Parsing SEG-Y Traces to Memory-Mapped Arrays
```python
from src.data.seismic_loader import SeismicVolume

# Initialize volume with memory mapping to prevent OOM errors
volume = SeismicVolume(filepath="data/raw/sample_line.segy")
inline_slice = volume.get_inline(idx=450)

print(f"Loaded Inline Shape: {inline_slice.shape}")
```

### 2. Running Automated Fault Detection Inference
```python
from src.models.unet3d import FaultPredictor

# Load pre-trained weights tuned on deepwater turbidite structures
predictor = FaultPredictor(model_path="data/models/unet3d_bengal_fan.pt")
fault_probability_matrix = predictor.predict_volume(volume)
```

---

## 📊 Core Dependencies

This project relies on specialized open-source geocomputation and deep learning libraries:
* `segyio` - High-performance seismic SEG-Y file interface.
* `lasio` - Log ASCII Standard (LAS) well log file parsing.
* `torch` / `torchvision` - Deep learning framework for volumetric segmentation.
* `scikit-image` - Structural skeletonization and edge-detection filters.
* `numpy` / `scipy` - Multi-dimensional signal processing and tensor operations.

---

## 🤝 Contributing

Contributions to improve denoising filters, add transformer-based horizons tracking architectures, or expand CCS storage evaluation scripts are welcome. Please read `CONTRIBUTING.md` for our code-style guide and PR submission process.

## 📄 License

This project is licensed under the Apache 2.0
```
