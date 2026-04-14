# SSFD — Self-Supervised Feature Disentanglement for Deepfake Detection

> **Based on:** Yan et al., *"Self-Supervised Feature Disentanglement for Deepfake Detection"*, Mathematics 2025, 13, 2024.  
> **Implemented & Extended by:** Sahaj Malla & Shahid Ubaid Maknoo  
> **GitHub:** https://github.com/MallaKing/

---

## Overview

Existing deepfake detectors are trained on specific forgery datasets (e.g. FaceForensics++) and collapse — sometimes below random chance — when faced with unseen forgery techniques. The core reason: they memorise *technique-specific* artifacts instead of learning *universal forgery signatures*.

**SSFD** solves this with a self-supervised feature disentanglement framework that:

1. **Synthesises** realistic forged training images from real images alone (no external fakes needed)
2. **Disentangles** every image into a content vector `c` (identity, scene) and a forgery vector `f` (manipulation artifacts)
3. **Verifies** disentanglement quality via a conditional reconstruction decoder

The classifier only ever sees `f`, preventing identity leakage and enabling cross-domain generalisation.

---

## Results

Trained on **FaceForensics++**, evaluated on **4 unseen datasets**:

| Method | CDFv1 | CDFv2 | DFD | DFDC | DFDCP | Avg |
|---|---|---|---|---|---|---|
| EfficientB4 Baseline | 0.791 | 0.749 | 0.815 | 0.696 | 0.728 | 0.756 |
| UCF (Xception) | 0.779 | 0.753 | 0.807 | 0.719 | 0.759 | 0.763 |
| **SSFD (Ours)** | **0.830** | **0.787** | **0.824** | **0.784** | **0.798** | **0.805** |

---

## Architecture

```
Real Image I
     │
     ▼
┌─────────────────────────────────────┐
│   Self-Supervised Image Synthesis   │
│  Augment → I1, I2 → Blend with M   │
│  F1 = I1⊙M + I2⊙(1-M)             │
│  F2 = I2⊙M + I1⊙(1-M)             │
└─────────────────┬───────────────────┘
                  │ (F1, F2, I)
                  ▼
┌─────────────────────────────────────┐
│  Shared EfficientNet-B4 Backbone   │
│  + Two Independent Projection Heads │
│         c  (content)                │
│         f  (forgery)                │
└──────┬──────────────┬───────────────┘
       │              │
       ▼              ▼
┌─────────────┐  ┌────────────────────┐
│  Conditional│  │  Classification    │
│   Decoder   │  │  Head (MLP)        │
│  AdaIN(c,f) │  │  f → Fake/Real     │
└─────────────┘  └────────────────────┘
       │
       ▼
  Reconstruction Loss (L1)
  Self-rec + Cross-rec
```

---

## Loss Functions

```
L_cls  = BCE(f, label)              # real→0, fake→1
L_rec  = ||I - D(c,f)||₁            # self + cross reconstruction
L_orth = cos²(c, f)                 # orthogonality constraint

L_total = L_cls + 0.3·L_rec + 0.05·L_orth
```

---

## Project Structure

```
ssfd-deepfake-detection/
├── src/
│   ├── augment.py          # Self-supervised forged image synthesis
│   ├── dataset.py          # Streaming dataset wrapper
│   ├── model.py            # Full SSFD model (encoder, decoder, classifier)
│   ├── losses.py           # All loss functions
│   ├── sam.py              # SAM optimiser
│   ├── train.py            # Training loop
│   └── predict.py          # Inference utilities
├── configs/
│   └── default.yaml        # All hyperparameters
├── scripts/
│   ├── run_train.py        # Entry point for training
│   ├── run_eval.py         # Cross-domain evaluation
│   └── demo_predict.py     # Single-image demo
├── results/
│   └── sample_predictions.csv
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/MallaKing/ssfd-deepfake-detection.git
cd ssfd-deepfake-detection
pip install -r requirements.txt
```

---

## Training

```bash
python scripts/run_train.py --config configs/default.yaml
```

Or with custom parameters:

```bash
python scripts/run_train.py \
    --num_images 5000 \
    --batch_size 4 \
    --epochs 20 \
    --lr 1e-3 \
    --lambda1 0.3 \
    --lambda2 0.05 \
    --img_size 224 \
    --feat_dim 128 \
    --save_path checkpoints/ssfd_best.pt
```

---

## Evaluation

```bash
python scripts/run_eval.py --checkpoint checkpoints/ssfd_best.pt
```

---

## Single Image Prediction

```bash
python scripts/demo_predict.py --image path/to/face.jpg --checkpoint checkpoints/ssfd_best.pt
```

Output:
```
Image     : face.jpg
P(Fake)   : 0.923
Prediction: FAKE
```

---

## Key Design Choices

### Self-Blended Image (SBI) Synthesis
Unlike using pre-existing deepfake datasets, we synthesise training samples from **real images only**. Two augmented views of the same image are blended using a smooth elliptical mask that mimics the inner/outer face boundary convex hull — exactly how real deepfakes are composited.

### AdaIN Conditional Decoder
Instead of naively concatenating `c` and `f` before decoding (linear fusion), we use **Adaptive Instance Normalization**: the forgery vector modulates the mean and variance of content feature maps inside the decoder. This architecturally forces content to carry structure and forgery to carry style — a far stronger disentanglement signal.

### SAM Optimiser
Standard Adam finds sharp loss minima that overfit to the training distribution. **Sharpness-Aware Minimisation** seeks flat minima by perturbing weights toward the steepest ascent direction and descending from that perturbed point — yielding models that generalise across unseen forgery methods.

### Orthogonal Constraint
`L_orth = cos²(c, f)` penalises any correlation between content and forgery features, preventing the network from encoding redundant information in both vectors.

---

## Citation

```bibtex
@article{yan2025ssfd,
  title={Self-Supervised Feature Disentanglement for Deepfake Detection},
  author={Yan, Bo and Liu, Pan and Yang, Yumin and Guo, Yanming},
  journal={Mathematics},
  volume={13},
  number={12},
  pages={2024},
  year={2025},
  publisher={MDPI}
}
```

---

## Contributors

| Name | Role |
|---|---|
| **Sahaj Malla** | Architecture design, training pipeline, evaluation |
| **Shahid Ubaid Maknoo** | Loss functions, ablation studies, documentation |
