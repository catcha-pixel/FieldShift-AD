# FieldShift-AD

Code and paper for my research project on Alzheimer's disease classification with simulated portable low-field MRI.

**Cathryn Chang**, Glen A. Wilson High School
Mentor: Dr. Mohammad Husain, Cal Poly Pomona

[Open the notebook in Colab](https://colab.research.google.com/github/catcha-pixel/FieldShift-AD/blob/main/notebooks/FieldShift_AD_v2.ipynb) · [Paper (PDF)](paper/FieldShift_AD_paper.pdf) · [Poster (PDF)](poster/FieldShift_AD_Poster.pdf)

## Accomplishments

- Presented this research as a poster at SCCUR 2026 (Southern California Conference for Undergraduate Research), San Diego State University, November 21, 2026
- Wrote a 5-page IEEE-format paper on the project
- Completed the research through the CalCyAIVR program with my mentor, Dr. Mohammad Husain (Cal Poly Pomona)

## What this project is about

Portable MRI scanners like the 0.064 T Hyperfine Swoop are much cheaper than hospital scanners and could bring brain imaging to more places. The tradeoff is that their images are blurrier and noisier. Most deep learning models for Alzheimer's are trained on high-quality hospital scans, so I wanted to know two things:

1. How much worse does an Alzheimer's classifier get on low-field quality images?
2. Does it help to train the model on simulated low-field images?

I didn't have any real low-field Alzheimer's scans to work with, so I wrote a simulator called FieldShift. It takes a normal MRI slice, converts it to k-space (the frequency data a scanner measures), keeps only the center part to lower the resolution, and adds noise. Taking the magnitude at the end gives Rician noise, which is the kind of noise real MRI images have.

![Simulated low-field images at different resolution and noise levels](paper/figures/fig1_simulator_grid.png)

## Data

I used the [OASIS-1 images on Kaggle](https://www.kaggle.com/datasets/ninadaithal/imagesoasis) (86,437 slices from 347 patients). The data isn't in this repo. The notebook downloads it with `kagglehub`.

- 3 classes: Non-Demented, Very Mild, and Mild+. Only 2 patients were Moderate, so I merged Mild and Moderate.
- Split by patient, so the same person is never in both training and testing: 221 train, 40 validation, 86 test patients.
- One scan per patient and the 16 middle slices of each scan. Each slice is stacked with the slices above and below it.

## Results

Balanced accuracy per patient on the 86 test patients (random guessing would be 33.3%):

| Model | Clean scans | Worst simulated scans (25% of k-space, SNR about 3) | Average over all 16 conditions |
|---|---|---|---|
| Baseline (trained on clean images) | 56.9% | 43.1% | 50.6% |
| Robust (trained with FieldShift) | 67.7% | 70.3% | 71.8% |

The robust model did better than the baseline in all 16 combinations of resolution and noise. These numbers are from one training run, so they would need more runs to confirm.

![Sensitivity for each class as noise increases](paper/figures/fig2_sensitivity_vs_noise_v2.png)

## Files

- `notebooks/FieldShift_AD_v2.ipynb`: the main experiment (data loading, patient split, simulator, training both ResNet-18 models, testing on the degradation grid, and the k-space ring test)
- `notebooks/FieldShift_AD_pilot.ipynb`: my first, smaller version (128x128 single slices, 5 epochs)
- `notebooks/colab_cells_for_paper.py`: extra cells for the dataset statistics and confusion matrices in the paper
- `paper/`: the IEEE paper (PDF, LaTeX source, references and figures)
- `poster/`: the poster I presented at SCCUR (PDF)

## Running it

1. Open `notebooks/FieldShift_AD_v2.ipynb` in [Google Colab](https://colab.research.google.com).
2. Go to Runtime > Change runtime type and pick a T4 GPU.
3. Go to Runtime > Run all. It takes about 30 to 60 minutes, and Kaggle might ask you to log in.
4. The figures and result tables show up in Colab's Files panel.

## Paper and poster

- [Paper (PDF)](paper/FieldShift_AD_paper.pdf)
- [Poster (PDF)](poster/FieldShift_AD_Poster.pdf)
