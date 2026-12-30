# NM-PINN

**Neural Mass Physics-Informed Neural Network for Motor Imagery EEG Decoding**

Official PyTorch implementation and Kaggle notebooks for **NM-PINN** — a lightweight CNN (**1,596 trainable parameters**) that constrains motor imagery (MI) EEG decoding with macroscopic **Wilson–Cowan** neural mass dynamics.

**The task:** Predict which of **4 imagined movements** (*left hand, right hand, both feet, or tongue*) a subject is thinking of from 2-second scalp EEG recordings.

On **BCI Competition IV Dataset 2a** (9 subjects, trained on Day-1 Training session and evaluated on Day-2 Evaluation session, averaged over 5 runs per subject), NM-PINN reaches **67.04% mean accuracy** ($\kappa = 0.56$), outperforming EEGNet (**58.97%**) and EEG-Conformer (**61.69%**, 441k parameters).

---

## Table of Contents

- [Architecture & Physics Regularization](#architecture--physics-regularization)
- [Experimental Results](#experimental-results)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Quick Start](#quick-start)
- [Repository Structure](#repository-structure)
- [Authors & Funding](#authors--funding)

---

## Architecture & Physics Regularization

![NM-PINN Architecture and Training Objectives](assets/nm_pinn_architecture.png)

### The Core Idea (Plain English)

Scalp EEG measures the combined electrical activity of millions of cortical neurons, not individual neurons. Standard EEG CNNs ignore these population dynamics and learn purely from limited, noisy training trials.

NM-PINN embeds a population-level **Wilson–Cowan** prior directly into a compact CNN:

1. **Spatiotemporal CNN Backbone:** A temporal convolution (`1×125`, 0.5 s at 250 Hz) followed by a depthwise spatial convolution (`22×1`, depth multiplier `D = 2`) produces `16` feature maps without intermediate pooling.
2. **Excitatory / Inhibitory (E/I) Split:** The `16` feature maps are split into `8` **Excitatory** (`E`) and `8` **Inhibitory** (`I`) channels, downsampled (`stride = 16`, physical timestep $\Delta t = 0.064\text{ s}$), and bounded to $[0, 1]$ with a sigmoid.
3. **Physics & Orthogonality Losses (Training Only):**
   - **Wilson–Cowan Residual Loss ($\mathcal{L}_{\text{WC}}$):** Learns 8 neural-mass parameters per filter (64 total) and penalizes trajectories that violate the coupled Wilson–Cowan differential equations. Weighted at `0` for the first 10 epochs, then linearly ramped to `0.001`.
   - **Spatial Orthogonality Loss ($\mathcal{L}_{\text{ortho}}$):** Penalizes squared cosine similarity between paired `E` and `I` spatial filters (`weight = 0.01`) so the two populations capture distinct scalp patterns.
4. **Dual-Branch Fusion:** Global-average-pooled CNN features (`16`) are concatenated with the time-averaged `E` and `I` states (`8 + 8`), passed through `Dropout(0.5)`, and classified via a single linear layer (`32 → 4`). At inference time, the auxiliary losses are dropped and only the 1,596-parameter forward pass runs.

---

## Experimental Results

Evaluated on **BCI Competition IV Dataset 2a** using the official cross-day holdout split (trained on each subject's Training session `T`, tested on their Evaluation session `E`). To account for random initialization variance in EEG, every model is trained **5 times per subject** and averaged.

- **Cohen's $\kappa$** measures chance-adjusted agreement for 4 balanced classes: $\kappa = (P_o - 0.25) / 0.75$ (`0.0` = random guessing at 25%, `1.0` = perfect accuracy).
- **EEGNet<sub>8,2</sub>** uses 8 temporal filters and depth multiplier 2 (matching NM-PINN's filter count for a fair comparison).

### Benchmark Comparison

| Model | Parameters | Mean Acc. (%) | Mean $\kappa$ |
| :--- | ---: | :---: | :---: |
| EEG-TCNet | 6,960 | 52.96 | 0.37 |
| EEGNet<sub>8,2</sub> | 2,164 | 58.97 | 0.45 |
| EEG-Conformer | 441,412 | 61.69 | 0.49 |
| **NM-PINN (Ours)** | **1,596** | **67.04** | **0.56** |

### Physics Ablation Study

Disabling both auxiliary losses ($\mathcal{L}_{\text{WC}} = \mathcal{L}_{\text{ortho}} = 0$) drops accuracy by **10.52%**, confirming that the gain comes from the neural-mass regularization rather than architecture alone:

| Variant | Mean Acc. (%) | Mean $\kappa$ |
| :--- | :---: | :---: |
| **NM-PINN (full)** | **67.04** | **0.56** |
| NM-PINN without physics ($\mathcal{L}_{\text{WC}} = \mathcal{L}_{\text{ortho}} = 0$) | 56.52 | 0.42 |

<details>
<summary><strong>Per-subject accuracy breakdown (Subjects 1–9)</strong></summary>

| Subject | EEGNet<sub>8,2</sub> | EEG-TCNet | EEG-Conformer | **NM-PINN** | NM w/o Physics |
| :--- | :---: | :---: | :---: | :---: | :---: |
| S1 | 71.88 | 61.39 | 69.86 | **82.57** | 66.46 |
| S2 | 45.56 | 41.88 | **47.78** | 47.15 | 44.93 |
| S3 | 79.24 | 71.35 | 78.40 | **87.85** | 83.61 |
| S4 | 46.94 | 40.69 | 53.68 | **55.28** | 40.69 |
| S5 | 42.85 | 34.79 | 50.35 | **55.56** | 50.90 |
| S6 | 37.29 | 33.06 | 41.25 | **48.68** | 34.72 |
| S7 | 55.76 | 49.86 | 69.65 | **71.53** | 55.07 |
| S8 | 78.47 | 76.11 | **79.58** | 77.08 | 72.92 |
| S9 | 72.71 | 63.54 | 64.65 | **77.64** | 59.38 |
| **Mean** | **58.97** | **52.96** | **61.69** | **67.04** | **56.52** |

</details>

---

## Dataset & Preprocessing

### BCI Competition IV Dataset 2a

- **Subjects & Classes:** 9 subjects, 4 motor imagery classes (left hand, right hand, both feet, tongue).
- **Channels & Sampling Rate:** 22 EEG scalp electrodes + 3 EOG (eye-movement) channels at 250 Hz.
- **Train / Test Sessions:** Each subject recorded two sessions on different days (288 trials each, 72 per class):
  - **Training session (`T`):** `A01T.gdf` – `A09T.gdf` (used for fitting preprocessing and model training).
  - **Evaluation session (`E`):** `A01E.gdf` – `A09E.gdf` with ground-truth labels `A01E.mat` – `A09E.mat` (held-out test set).

Both filesets are publicly available on Kaggle:

- **Raw `.gdf` recordings:** [abdelrahmanyousryyu/bci-comp2a](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-comp2a)
- **Session `E` true labels (`.mat`):** [abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels)

### Causal Preprocessing (`src/preprocessing/preprocessing.py`)

Preprocessing is strictly **causal** (no future look-ahead) and **leak-free** (all statistics are fitted on Training session `T` only):

1. **Eye-artifact removal:** Linear regression using the 3 EOG channels, fitted on session `T` and applied to both `T` and `E`.
2. **Band-pass filtering:** Causal 4th-order Butterworth IIR filter (`8–30 Hz`, isolating the mu and beta motor-rhythm bands).
3. **Sliding windows:** 2.0 s windows (`22 × 500` samples) extracted from `0.5 s` to `3.5 s` post-cue with a `0.2 s` stride (`5` overlapping windows per trial).
4. **Normalization & trial scoring:** Windows are z-scored using Training session `T` mean and standard deviation. At evaluation time, logits from all 5 windows of a trial are averaged to produce one prediction per trial.

---

## Quick Start

### Option 1: Run on Kaggle (Recommended)

All paper experiments were run on Kaggle using the self-contained notebooks in [`Notebooks/`](Notebooks/README.md). See [`Notebooks/README.md`](Notebooks/README.md) for the exact GPU settings and dataset setup.

### Option 2: Run Locally

Tested with **Python 3.13.15** (see [`requirements.txt`](requirements.txt) for exact pinned package versions).

```bash
git clone https://github.com/mohab-004/NM-PINN-c.git
cd NM-PINN-c
pip install -r requirements.txt
```

1. Download the `.gdf` recordings and `.mat` labels from the Kaggle links above.
2. Update the dataset paths (`train_file`, `eval_file`, `mat_path`) in `src/train/NM_loop.py` (and `src/train/loop.py` if running baselines) from `/kaggle/input/datasets/...` to your local folder.
3. Run NM-PINN across all 9 subjects (5 runs per subject; prints per-run test accuracy, confusion matrices, and model summary):

   ```bash
   cd src
   python main.py
   ```

> **Notes:**
>
> - `src/main.py` defaults to `epochs = 300` for faster runs. Set `epochs = 800` in `src/main.py` to match the paper's full 800-epoch training setup.
> - Baseline models (`EEG_Net`, `TCNet`, `EEG_Conformer`) and their 5-run helper (`_run_`) are available in `src/models/` and `src/train/`, or ready to run directly in [`Notebooks/`](Notebooks/README.md).

---

## Repository Structure

```text
NM-PINN-c/
├── assets/
│   └── nm_pinn_architecture.png # Architecture & Wilson–Cowan training objective diagram
├── Notebooks/                   # Self-contained Kaggle notebooks for all 4 models
│   ├── README.md                # Kaggle GPU settings & dataset instructions
│   ├── jac-ecc-nm.ipynb         # NM-PINN
│   ├── jac-ecc-eegnet.ipynb     # EEGNet (8, 2)
│   ├── jac-ecc-tcnet.ipynb      # EEG-TCNet
│   └── jac-ecc-conformer.ipynb  # EEG-Conformer
├── src/
│   ├── main.py                  # Entry point for NM-PINN across subjects 1–9
│   ├── models/                  # NM_PINN + Braindecode wrappers (EEGNet, TCNet, Conformer)
│   ├── preprocessing/           # Causal EOG regression, 8–30 Hz filter, sliding windows
│   └── train/                   # Training loops and 5-run cross-session evaluators
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Authors & Funding

**Authors:** Abdelrahman Y. Kamal¹, Mohab M. Hassan¹, Amr T. Z. Abdelrahman¹, Omar A. H. Elsehly¹, Ahmed M. EL-Sherbeny¹, and Ahmed Fares¹²

- ¹ Department of Computer Science Engineering, Egypt-Japan University of Science and Technology (E-JUST), Alexandria 21934, Egypt
- ² Department of Electrical Engineering, Faculty of Engineering at Shoubra, Benha University, Cairo 11629, Egypt

**Funding:** Supported by the Science and Technology Development Fund (STDF), Egypt — Project ID **51399** (*"VERAS: Virtual Exercise Recognition and Assessment System"*) — and the Academy of Scientific Research and Technology (ASRT), Egypt (**Grant 25761**).

*Paper is currently unpublished; BibTeX citation will be added here upon publication.*
