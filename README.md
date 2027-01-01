# FieldShift-AD

**Physics-Informed k-Space Simulation Improves the Robustness of Alzheimer's Disease Classification on Portable Low-Field MRI**

Cathryn Chang, Glen A. Wilson High School
Research mentor: Dr. Mohammad Husain, California State Polytechnic University, Pomona

## Overview

Portable low-field MRI scanners (0.064 T) can bring brain imaging to places without hospital scanners, but their images have lower resolution and lower signal-to-noise ratio (SNR). This project asks how that loss of image quality affects deep-learning classification of Alzheimer's disease stages, and whether training on physically simulated low-field images can prevent the drop in performance.

**FieldShift-AD** simulates a low-field scan from an existing MRI slice. It converts the slice to k-space, keeps only the central fraction of frequencies (lower resolution), and adds complex Gaussian noise, which produces the Rician noise found in real MRI magnitude images.

![FieldShift-AD degradation grid](paper/figures/fig1_simulator_grid.png)

## Data

The project uses the [OASIS-1 Kaggle release](https://www.kaggle.com/datasets/ninadaithal/imagesoasis) (86,437 slices from 347 patients). The data are not included in this repository; the notebook downloads them with `kagglehub`.

- Classes: Non-Demented, Very Mild, and Mild+ (Mild and Moderate merged, because only 2 patients are Moderate)
- Patient-level split, so no patient appears in more than one set: 221 train, 40 validation, 86 test patients
- One acquisition per patient and the 16 central slices per acquisition, each stacked with its two neighbors (2.5D input)

## Main results

Patient-level balanced accuracy on the 86-patient test set (chance level 33.3%):

| Model | Clean scans | Worst simulated scans (25% of k-space, SNR about 3) | Mean over all 16 conditions |
|---|---|---|---|
| Baseline (trained on clean images) | 56.9% | 43.1% | 50.6% |
| Robust (trained with FieldShift-AD) | 67.7% | 70.3% | 71.8% |

The robust model outperformed the baseline in all 16 combinations of resolution and noise. These results come from a single training run with one random seed.

![Per-class sensitivity versus noise](paper/figures/fig2_sensitivity_vs_noise_v2.png)

## Repository contents

| Path | Contents |
|---|---|
| `notebooks/FieldShift_AD_v2.ipynb` | Main experiment: data loading, patient-level split, FieldShift-AD simulator, baseline and robust ResNet-18 training, degradation grid, spectral ablation |
| `notebooks/FieldShift_AD_pilot.ipynb` | Earlier pilot version (128 x 128 single slices, 5 epochs) |
| `notebooks/colab_cells_for_paper.py` | Extra Colab cells: dataset statistics and class-distribution figure (Cell A), and extra metrics with confusion matrices (Cell B) |
| `paper/` | IEEE-format paper (LaTeX source, references, figures, and PDF) |

## How to reproduce

1. Open `notebooks/FieldShift_AD_v2.ipynb` in [Google Colab](https://colab.research.google.com).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**. The full run takes about 30 to 60 minutes. The notebook downloads the dataset from Kaggle, which may ask for a Kaggle account and API token.
4. Figures and result tables are saved in Colab's file panel.

To reproduce the dataset statistics in the paper, run notebook cells 1 to 5 and then Cell A from `notebooks/colab_cells_for_paper.py`. This step needs no training.

## Paper

- PDF: [`paper/FieldShift_AD_paper.pdf`](paper/FieldShift_AD_paper.pdf)
- LaTeX source: [`paper/`](paper/)
