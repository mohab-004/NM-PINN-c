# Notebooks

Self-contained Kaggle notebooks for training and evaluating **NM-PINN** and the three baselines (**EEGNet**, **EEG-TCNet**, and **EEG-Conformer**) on BCI Competition IV Dataset 2a.

---

## Included Notebooks

Each notebook installs its dependencies, runs causal preprocessing, and trains **5 independent runs per subject** across all 9 subjects (trained on each subject's Training session `T` and evaluated on their separate-day Evaluation session `E`).

| Notebook | Model | Epochs | Batch Size | Optimizer | Runtime (T4 GPU) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| `jac-ecc-nm.ipynb` | **NM-PINN** | 300 | 64 | AdamW (`8e-4` base / `1e-5` physics, weight decay `1e-3`) | ~58 min |
| `jac-ecc-eegnet.ipynb` | **EEGNet<sub>8,2</sub>** | 800 | 64 | AdamW (`5e-5`, weight decay `1e-2`) | ~105 min |
| `jac-ecc-tcnet.ipynb` | **EEG-TCNet** | 750 | 64 | AdamW (`5e-5`, weight decay `1e-2`) | ~151 min |
| `jac-ecc-conformer.ipynb` | **EEG-Conformer** | 800 | 64 | AdamW (`5e-5`, weight decay `1e-2`) | ~586 min |

---

## Kaggle Settings

Set the following in Kaggle's right-hand **Session options** panel before running:

- **Accelerator:** GPU **T4** (`NvidiaTeslaT4`, TPU off)
- **Internet:** **On** *(needed for the first cell: `!uv pip install braindecode ...`)*
- **Runtime:** Python `3.13.15` (default Kaggle GPU image)

---

## Required Datasets

Both datasets are **Public** on Kaggle. Attach both via **Add Input** in the Kaggle sidebar:

1. **Raw EEG/EOG recordings (`.gdf`):** [abdelrahmanyousryyu/bci-comp2a](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-comp2a)
   - Expected path: `/kaggle/input/datasets/abdelrahmanyousryyu/bci-comp2a/A0{subject}T.gdf` (Training session) and `A0{subject}E.gdf` (Evaluation session)
2. **Official Evaluation session true labels (`.mat`):** [abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels](https://www.kaggle.com/datasets/abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels)
   - Expected path: `/kaggle/input/datasets/abdelrahmanyousryyu/bci-competition-iv-data-sets-2a-true-labels/A0{subject}E.mat`

> If Kaggle mounts inputs under `/kaggle/input/<dataset-slug>/` instead of `/kaggle/input/datasets/abdelrahmanyousryyu/<dataset-slug>/`, update `train_file`, `eval_file`, and `mat_path` in the training cell.

---

## How to Run

1. Open Kaggle and import one of the `.ipynb` files (**File → Import Notebook**).
2. Click **Add Input** and attach both public datasets above.
3. Turn on **GPU T4** and **Internet** in **Session options**.
4. Run all cells (or use **Save Version → Save & Run All** to run in the background).

---

## Saved Kaggle Runs

| Model | Kaggle Notebook |
| :--- | :--- |
| **NM-PINN** | [aimohab/jac-ecc-nm](https://www.kaggle.com/code/aimohab/jac-ecc-nm) |
| **EEGNet<sub>8,2</sub>** | [aimohab/jac-ecc-eegnet](https://www.kaggle.com/code/aimohab/jac-ecc-eegnet) |
| **EEG-Conformer** | [aimohab/jac-ecc-conformer](https://www.kaggle.com/code/aimohab/jac-ecc-conformer) |
| **EEG-TCNet** | [aimohab/jac-ecc-tcnet](https://www.kaggle.com/code/aimohab/jac-ecc-tcnet) |
