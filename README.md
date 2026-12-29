# NM-PINN

**Neural Mass Physics-Informed Neural Network for Motor Imagery EEG Decoding**

Official PyTorch implementation and notebooks for **NM-PINN**, a compact CNN (**1,596 trainable parameters**) that incorporates **Wilson–Cowan** neural mass dynamics into motor imagery (MI) EEG classification.

---

## Overview

NM-PINN pairs a lightweight EEGNet-style spatiotemporal convolutional backbone (`F1 = 8`, `D = 2`) with a Wilson–Cowan physics branch:

- The 16 spatial feature maps are split into 8 excitatory (`E`) and 8 inhibitory (`I`) maps and regularized via a Wilson–Cowan ODE residual loss (`L_WC`) and a spatial orthogonality loss (`L_ortho`).
- Global-average-pooled CNN features (`16`) are concatenated with temporally averaged `E` and `I` population states (`8 + 8`) and passed through `Dropout(0.5)` and a linear classifier (`32 -> 4`).

---

## Experimental Results

Evaluated on **BCI Competition IV Dataset 2a** (4 MI classes, mean over 5 runs per subject):

| Model | Parameters | Mean Acc. (%) | Mean $\kappa$ |
| :--- | ---: | :---: | :---: |
| EEG-TCNet | 6,960 | 52.96 | 0.37 |
| EEGNet<sub>8,2</sub> | 2,164 | 58.97 | 0.45 |
| EEG-Conformer | 441,412 | 61.69 | 0.49 |
| **NM-PINN (Ours)** | **1,596** | **67.04** | **0.56** |

Removing the physics and orthogonality losses (`L_WC = L_ortho = 0`) drops mean accuracy from **67.04%** to **56.52%**.

---

## Dataset & Setup

We use **BCI Competition IV Dataset 2a** (9 subjects, 22 EEG + 3 EOG channels at 250 Hz):
- Raw `.gdf` recordings: [abdelrahmanyousryyu/bci-comp2a](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-comp2a)
- Evaluation true labels (`.mat`): [abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels)

### Installation

```bash
git clone https://github.com/mohab-004/NM-PINN-c.git
cd NM-PINN-c
pip install -r requirements.txt
```

See [`Notebooks/README.md`](Notebooks/README.md) for running the Kaggle notebooks, or update the dataset paths in `src/train/NM_loop.py` and run `python main.py` from `src/`.

---

## Repository Structure

```text
NM-PINN-c/
├── Notebooks/          # Kaggle training & evaluation notebooks
├── src/
│   ├── main.py         # Entry point for NM-PINN
│   ├── models/         # NM_PINN + Braindecode wrappers
│   ├── preprocessing/  # Causal EOG regression, filtering, windowing
│   └── train/          # Training and evaluation loops
├── requirements.txt    # Pinned Python dependencies
└── README.md
```

---

## Authors & Funding

**Authors:** Abdelrahman Y. Kamal, Mohab M. Hassan, Amr T. Z. Abdelrahman, Omar A. H. Elsehly, Ahmed M. EL-Sherbeny, and Ahmed Fares (E-JUST / Benha University).

**Funding:** STDF Egypt (Project ID 51399) and ASRT Egypt (Grant 25761).
