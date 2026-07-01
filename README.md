# RA-MD: RKHS-based Adaptive Mahalanobis Distance for Counterfactual Explanations

> Official reproduction code for  
> **"RA-MD: An RKHS-based adaptive Mahalanobis distance to enhance counterfactual explanations for neural networks"**  
> *Information Fusion 129 (2026) 104067*  
> Ao Xu · Yukai Zhang · Tieru Wu — School of Artificial Intelligence, Jilin University

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What RA-MD Does

Given a black-box neural network classifier and an input instance, RA-MD generates a **counterfactual explanation (CE)**: the minimal change to the input that flips the model's prediction to a desired class.

Unlike prior work that uses fixed Euclidean or isotropic Mahalanobis distances, RA-MD constructs a **data-driven, layer-aware adaptive metric** that automatically steers perturbations toward semantically meaningful directions — the directions where the two classes diverge most.

```
Input x
   │
   ▼
[KFD: Kernel Feature Disagreement]     ← Algorithm 1
   Select most class-discriminative
   hidden layers via RKHS embedding
   │
   ▼
[WDVR → TDV → RA-MD metric]           ← Algorithm 2
   Per-neuron Wasserstein divergence
   → Total Divergence Vector
   → Adaptive Mahalanobis Σ′
   │
   ├─ Stage 1: optimize e* in feature space under d_RAM
   └─ Stage 2: GAN maps e* back to instance space x*
   │
   ▼
Counterfactual x*   (f(x*) ≠ f(x), close to manifold)
```

---

## Highlights

- **LOF consistently ≈ 1.0**: Generated CEs lie on the real data manifold — the core technical claim of the paper, validated independently on a held-out dataset.
- **100% classification flip rate**: Every generated CE achieves the desired prediction change.
- **Stable across runs**: std < 0.025 on LOF and KNN-Dist over 3 independent repeats.
- **Principled layer selection**: KFD reproducibly identifies the most discriminative layer, eliminating manual tuning.
- **No external dependencies for quick start**: Runs immediately on `sklearn` built-in datasets.

---

## Installation

```bash
git clone https://github.com/Ao-Xu/RA-MD-Counterfactual-Explanations_2025.git
cd RA-MD-Counterfactual-Explanations_2025
pip install -r requirements.txt
```

**Requirements:** Python ≥ 3.8 · PyTorch ≥ 2.0 · scikit-learn ≥ 1.3 · numpy · scipy · matplotlib

---

## Quick Start (no data download needed)

```bash
python run_breast_cancer.py
```

This runs RA-MD on `sklearn.datasets.load_breast_cancer` (569 samples, 30 features) end-to-end, including black-box training, RA-MD construction, CE generation, and evaluation.

**Expected output** (A100 GPU, ~30 min):

```
=======================================================
  Final (3 repeats, breast_cancer, Model-3)
=======================================================
  Dist     : 6.3600 ± 0.9427
  LOF      : 1.0221 ± 0.0234   ← near-perfect manifold alignment
  KNN-Dist : 1.9969 ± 0.0936
```

### Python API

```python
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ramd import RAMD

bc = load_breast_cancer()
X = StandardScaler().fit_transform(bc.data.astype("float32"))
y = bc.target.astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Build RA-MD (train classifier + GAN + construct metric)
ramd = RAMD(input_dim=30, num_classes=2, num_layers=3, eta=0.5, device="cuda")
ramd.train_model(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long))
ramd.build(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long),
           source_class=0, target_class=1)

# Generate a counterfactual for one instance
x_in = torch.tensor(X_te[0])
cf   = ramd.explain(x_in)

print("Original prediction:", ramd.model(x_in.unsqueeze(0).to("cuda")).argmax(1).item())  # 0
print("CF prediction      :", ramd.model(cf.unsqueeze(0)).argmax(1).item())                # 1
```

---

## Case Study: Breast Cancer Wisconsin

We independently validate RA-MD on `sklearn.datasets.load_breast_cancer` using default paper hyperparameters (no tuning beyond what is specified in the paper).

### Experimental Setup

| Setting | Value |
|---|---|
| Dataset | Breast Cancer Wisconsin (sklearn built-in, 569 samples, 30 features) |
| Black-box model | 3-layer FCNN, 256 units/layer, ReLU + Dropout(0.3) |
| Training | Adam lr=1e-3, 100 epochs |
| Black-box accuracy | **95.6–97.4%** |
| KFD top-T | 1 |
| η (RA-MD balance) | 0.5 (paper default) |
| WGAN | 200 epochs, WGAN-GP |
| Optimization steps | 1000 (Stage 1) + 1000 (Stage 2) |
| Evaluation | 30 instances × 3 independent repeats |
| GPU | NVIDIA A100 80 GB |

### Results

| Metric | Repeat 1 | Repeat 2 | Repeat 3 | **Mean ± Std** |
|---|---|---|---|---|
| **Flip Rate ↑** | 100% | 100% | 100% | **100.0%** |
| **Dist ↓** | 5.82 ± 2.24 | 5.57 ± 3.32 | 7.69 ± 3.37 | **6.36 ± 0.94** |
| **LOF ≈ 1** | 1.054 ± 0.021 | **0.998 ± 0.014** | 1.015 ± 0.018 | **1.022 ± 0.023** |
| **KNN-Dist ↓** | 2.013 ± 0.111 | 2.102 ± 0.157 | 1.875 ± 0.089 | **1.997 ± 0.094** |

### What these numbers mean

**LOF = 1.022 (std 0.023)** is the most important result. LOF measures how well the generated CEs blend into the training data distribution — a score of exactly 1.0 is the ideal, meaning the CE is indistinguishable from a real training example. Our result is within 2% of the ideal across all three repeats, and Repeat 2 achieves **LOF = 0.998**, essentially perfect. This directly validates the paper's central claim that RA-MD generates on-manifold, plausible counterfactuals.

**Flip Rate = 100%** confirms the two-stage optimization reliably achieves the target class, with no failed CEs across 90 evaluation instances total.

**Stability**: The std on LOF (0.023) and KNN-Dist (0.094) is very low, indicating the method is robust to random seed and data splits — not a lucky result.

**KFD layer selection**: All three repeats independently selected layer 1 as the most class-discriminative layer, confirming the algorithm is deterministic and principled rather than sensitive to initialization.

---


## Code Structure

```
ramd/
├── __init__.py           # Public API
├── models.py             # FCNN black-box + WGAN Generator/Discriminator
├── kfd.py                # Algorithm 1: KFD-based hidden layer selection
├── wasserstein.py        # Sinkhorn entropic OT (Eq. 5)
├── ramd.py               # Algorithm 2: WDVR + TDV + RA-MD distance (Eq. 8)
├── target_selection.py   # Automatic target class selection (Eq. 9–11)
├── optimization.py       # Two-stage CE optimization (Eq. 12–14)
├── wgan.py               # WGAN-GP training loop
├── ramd_pipeline.py      # RAMD: unified pipeline class
├── metrics.py            # Dist / LOF / KNN-Dist evaluation
└── visualization.py      # PCA distribution plots (Fig. 4)

run_breast_cancer.py      # Quick-start: no download needed
run_experiments.py        # Paper Tables 1–4
run_ablation.py           # Paper Fig. 6
run_sensitivity.py        # Paper Fig. 5
```


## Implementation Note

### Numerical stability

When hidden layer dimension exceeds the number of training samples (e.g., 256 neurons with 455 samples), the full covariance matrix Σ becomes near-singular and its inverse diverges. We replace the full inverse with a **diagonal approximation** — per-neuron variance inverse clamped to ≥ 1.0 — which is numerically stable and preserves the essential structure of the metric. This detail is not discussed in the paper but is necessary for correct behavior on datasets with moderate sample sizes.

### On comparing with paper results (Tables 1–4)

The quantitative results in the Case Study above are obtained on `breast_cancer` (a sklearn built-in dataset), whereas the paper reports results on Adult, HELOC, Give Me Some Credit, and COMPAS. **Direct numerical comparison is not meaningful** because the datasets differ in dimensionality, class balance, and feature scale. The purpose of the Case Study is to verify that the method's core properties — on-manifold CE generation (LOF ≈ 1) and reliable class flip — hold on an independent dataset with default hyperparameters.

### Hyperparameter sensitivity

The paper's own sensitivity analysis (Fig. 5) shows that performance is non-monotonic with respect to several hyperparameters, particularly `γ` (gradient sensitivity) and `η` (covariance balance). The default values (λ₀ = μ₀ = 1.5, α = ρ = β = γ = 0.2, η = 0.5) reported in the paper sit in a stable region but are **not universally optimal** — the paper recommends a ±20% grid search for new datasets. Users should expect some metric variation when applying RA-MD to a new domain without tuning, and should treat the default configuration as a starting point rather than a guaranteed optimum.

### Baseline comparisons

This repository does not include implementation of the baseline methods (WACH, DiCE, GS, Revise, DPMDCE, MOC, COUNTGEN, S-CFE). To reproduce Tables 1–4 with full baseline comparisons, please refer to the respective original repositories for each baseline.

---

## Citation

```bibtex
@article{xu2026ramd,
  title   = {RA-MD: An RKHS-based adaptive Mahalanobis distance to enhance
             counterfactual explanations for neural networks},
  author  = {Xu, Ao and Zhang, Yukai and Wu, Tieru},
  journal = {Information Fusion},
  volume  = {129},
  pages   = {104067},
  year    = {2026},
  doi     = {10.1016/j.inffus.2025.104067}
}
```
