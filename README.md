<![CDATA[<div align="center">

# 🎨 DDPM Art Generator

### Denoising Diffusion Probabilistic Model — From Scratch

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ddpm-from-scratch.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="https://img.shields.io/badge/Model-U--Net-blueviolet?style=for-the-badge" alt="Model"/>
<img src="https://img.shields.io/badge/Dataset-WikiArt-orange?style=for-the-badge" alt="Dataset"/>
<img src="https://img.shields.io/badge/Resolution-128×128-green?style=for-the-badge" alt="Resolution"/>

---

*A complete implementation of the DDPM (Denoising Diffusion Probabilistic Model) paper, trained on WikiArt paintings to generate art-style images from pure Gaussian noise.*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Streamlit Deployment](#-streamlit-deployment)
- [Training Details](#-training-details)
- [Results](#-results)
- [How DDPM Works](#-how-ddpm-works)
- [Tech Stack](#-tech-stack)

---

## 🔍 Overview

This project implements a **Denoising Diffusion Probabilistic Model (DDPM)** from scratch using PyTorch. The model learns to reverse a gradual noising process — starting from pure Gaussian noise and iteratively denoising over **200 timesteps** to produce art-style images inspired by the **WikiArt** dataset.

The project includes:
- ✅ Full training pipeline (Kaggle notebook)
- ✅ Interactive Streamlit web app for generation & reconstruction
- ✅ Quantitative evaluation with PSNR & SSIM metrics

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🖼️ **Generate from Noise** | Create novel art-style images from pure Gaussian noise |
| 🔄 **Image Reconstruction** | Upload an image → add noise → reconstruct & measure quality |
| 📊 **PSNR & SSIM Metrics** | Quantitative evaluation of reconstruction quality |
| 🔬 **Step Visualization** | See the full reverse diffusion process step-by-step |
| 💾 **Download Results** | Save generated/reconstructed images as PNG |
| 🎛️ **Adjustable Controls** | Tune noise levels and number of generated images |

---

## 🏗️ Architecture

### U-Net with Time Embedding

```
Input (3, 128, 128)
  │
  ├── Encoder
  │   ├── ResBlock(3 → 64)    + TimeEmb ──────────────── Skip ──┐
  │   ├── Downsample(64)                                        │
  │   ├── ResBlock(64 → 128)  + TimeEmb ──────────── Skip ──┐  │
  │   ├── Downsample(128)                                    │  │
  │   ├── ResBlock(128 → 256) + TimeEmb ────── Skip ──┐     │  │
  │   └── Downsample(256)                              │     │  │
  │                                                    │     │  │
  ├── Bottleneck                                       │     │  │
  │   └── ResBlock(256 → 256) + TimeEmb                │     │  │
  │                                                    │     │  │
  ├── Decoder                                          │     │  │
  │   ├── Upsample(256)                                │     │  │
  │   ├── ResBlock(512 → 128) + TimeEmb ◄──────────────┘     │  │
  │   ├── Upsample(128)                                      │  │
  │   ├── ResBlock(256 → 64)  + TimeEmb ◄────────────────────┘  │
  │   ├── Upsample(64)                                          │
  │   └── ResBlock(128 → 64)  + TimeEmb ◄───────────────────────┘
  │
  └── Output Conv(64 → 3)
  
Output (3, 128, 128)  ← predicted noise ε_θ
```

**Parameters:** ~5.4M

---

## 📂 Project Structure

```
ddpm-from-scratch/
│
├── app.py                  # 🚀 Streamlit web application
├── ddpm_model.pth          # 🧠 Pretrained model weights (~20 MB)
├── genai-ass-4.ipynb       # 📓 Training notebook (Kaggle)
├── requirements.txt        # 📦 Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # 📖 You are here
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Clone the Repository

```bash
git clone https://github.com/<your-username>/ddpm-from-scratch.git
cd ddpm-from-scratch
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Locally

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## ☁️ Streamlit Deployment

### Step 1 — Push to GitHub

```bash
git add .
git commit -m "DDPM Art Generator - Streamlit app"
git push origin main
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **"New app"**
3. Select your repository: `<your-username>/ddpm-from-scratch`
4. Set **Main file path** to: `app.py`
5. Click **Deploy**

> ⚠️ **Note:** The model runs on **CPU** on Streamlit Cloud. Image generation takes ~30–60 seconds per image depending on server load.

---

## 🏋️ Training Details

| Hyperparameter | Value |
|---------------|-------|
| **Dataset** | WikiArt (5,000 images) |
| **Image Size** | 128 × 128 × 3 |
| **Timesteps (T)** | 200 |
| **β Schedule** | Linear: 1e-4 → 0.02 |
| **Optimizer** | AdamW (lr=2e-4, weight_decay=1e-4) |
| **Loss** | MSE (noise prediction) |
| **Epochs** | 20 |
| **Batch Size** | 16 |
| **Mixed Precision** | FP16 (GradScaler) |
| **Gradient Clipping** | Max norm = 1.0 |
| **Hardware** | Kaggle T4 GPU |

---

## 📊 Results

### Generated Samples (from pure noise)

The model generates 128×128 art-style images through 200 reverse diffusion steps starting from pure Gaussian noise.

### Reconstruction Metrics

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **PSNR** | > 20 dB | Acceptable reconstruction |
| **PSNR** | > 30 dB | Good reconstruction |
| **SSIM** | > 0.7 | Structurally similar |
| **SSIM** | > 0.9 | Excellent similarity |

---

## 🧪 How DDPM Works

### Forward Process (Adding Noise)

The forward process gradually adds Gaussian noise to a clean image over `T` timesteps:

```
q(x_t | x_{t-1}) = N(x_t; √(1-β_t) · x_{t-1}, β_t · I)
```

Using the reparameterization trick, we can jump directly to any timestep:

```
x_t = √(ᾱ_t) · x_0 + √(1 - ᾱ_t) · ε,    ε ~ N(0, I)
```

### Reverse Process (Denoising)

The model learns to predict the noise `ε_θ(x_t, t)` added at each step. During sampling:

```
x_{t-1} = (1/√α_t) · (x_t - β_t/√(1-ᾱ_t) · ε_θ(x_t, t)) + σ_t · z
```

where `z ~ N(0, I)` for `t > 0`, and `z = 0` for the final step.

### Training Objective

Simple MSE loss between predicted and actual noise:

```
L = E[‖ε - ε_θ(x_t, t)‖²]
```

---

## 🛠️ Tech Stack

<div align="center">

| Technology | Purpose |
|-----------|---------|
| ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white) | Deep learning framework |
| ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white) | Web application |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white) | Numerical computing |
| ![scikit-image](https://img.shields.io/badge/scikit--image-F7931E?style=flat&logo=scikit-learn&logoColor=white) | Image quality metrics |
| ![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat&logo=kaggle&logoColor=white) | Training environment |

</div>

---

## 📜 References

- **[Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)** — Ho et al., 2020
- **[WikiArt Dataset](https://www.kaggle.com/datasets/sairam3/wikiart)** — Art paintings collection

---

<div align="center">

Made with ❤️ using PyTorch & Streamlit

⭐ Star this repo if you found it helpful!

</div>
]]>
