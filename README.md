# Brain sMRI Classification: GAN Augmentation & Autoencoder Enhancement Ablation Study

This repository contains the complete implementation and ablation study of deep learning models for Autism Spectrum Disorder (ASD) classification from structural MRI (sMRI) brain slices using the ABIDE dataset.

## Ablation Study Overview

The study systematically evaluates the individual and combined impact of GAN-based data augmentation and Autoencoder feature enhancement:

| Experiment | Image Enhancement | Data Augmentation | Classifier | Status |
| :---: | :---: | :---: | :---: | :---: |
| **E0** | None | None | Simple CNN | ✅ Completed |
| **E1** | None | GAN | Simple CNN | ✅ Completed |
| **E2** | Autoencoder | None | Simple CNN | ✅ Completed |
| **E3** | Autoencoder | GAN | Simple CNN | ✅ Completed |

---

## Evaluation Protocol (v2)

All four experiments share exactly the same protocol; they differ only in AE/GAN processing.

- **5-fold subject-wise stratified cross-validation** (`cv_folds.pkl`; one mid-sagittal slice per subject).
- In each fold, **15% of the training subjects form a validation set**. It is used for early stopping and for the Youden decision threshold. The test fold is used only once, for the final metrics.
- **AE and GAN are trained per fold on that fold's training subjects only.** The models are cached in `results/cache/` and keyed by subject list and settings, so E3 reuses the same AE as E2 and the same GAN as E1, and stale models are never reused.
- Metrics are reported as **mean ± std over folds** (`python compare_results.py` → `results/ablation_table.md`).

### Changes from v1
| Area | v1 | v2 |
|---|---|---|
| Model selection / threshold | Tuned on the test set | Tuned on a validation split |
| Evaluation | Single 80/20 split | 5-fold CV, mean ± std |
| Intensity normalization | Per-slice min-max | Robust 0.5–99.5 percentile scaling |
| Augmentation | Included horizontal flip (front/back swap on sagittal slices) | No flip |
| Autoencoder | Plain bottleneck AE, MSE, 6 epochs | U-Net denoising AE (Rician noise), L1 + SSIM, 80 epochs |
| GAN | DCGAN, BCE, 6 epochs | Spectral-norm projection D, hinge loss, DiffAugment, EMA generator, 150 epochs, realism-filtered samples |

### v1 results (single split, test-set-tuned — superseded)
| Metric | E0 | E1 | E2 | E3 |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 62.92% | 59.55% | 62.92% | 61.12% |
| AUC-ROC | 0.6522 | 0.6223 | 0.6665 | 0.6129 |

---

## Project Structure

```text
├── ablation_study_all_in_one.ipynb # All-in-one GPU-accelerated notebook for Kaggle/Colab
├── build_notebook.py           # Generator script for ablation_study_all_in_one.ipynb
├── cnn_model.py                # 2D SimpleCNN architecture definition
├── gan_model.py                # Conditional Generator & Discriminator for sMRI synthesis
├── ae_model.py                 # U-Net denoising autoencoder for image enhancement
├── config.py                   # Global configuration & hyperparameters
├── training.py                 # Shared CNN training + cross-validation protocol (E0–E3)
├── compare_results.py          # Builds the final E0–E3 ablation table
├── data_loader.py              # ABIDE loader, robust normalization & subject-wise CV folds
├── metrics.py                  # Evaluation metrics computation
├── train_e0_baseline.py        # E0: Baseline CNN training pipeline
├── train_e1_gan.py             # E1: GAN training & augmented CNN training
├── train_e2_ae.py              # E2: Autoencoder training & enhanced CNN training
├── train_e3_combined.py        # E3: Combined AE enhancement + GAN augmentation
├── utils.py                    # Plotting and utility helper functions
├── visualize_predictions.py    # Visual prediction generator on test MRI slices
├── cv_folds.pkl                # Exact subject-wise 5-fold split (shared by E0–E3)
├── requirements.txt            # Project dependencies
└── results/                    # All checkpoints, JSON metrics, and visual comparison plots
```

---

## Usage Instructions

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. All-in-One GPU Execution (Kaggle / Colab)
Upload `ablation_study_all_in_one.ipynb` to Kaggle (GPU) with the `abushayid/abide-dataset` dataset attached and run all cells. The notebook embeds this repository's modules, so regenerate it after any code change:
```bash
python build_notebook.py
```
A full run (5 folds × E0–E3, including per-fold GAN and AE training) takes several hours on a T4 GPU. Training on CPU is not practical.

### 3. Run Standalone Experiments
```bash
python train_e0_baseline.py
python train_e1_gan.py            # --gan_epochs 150 --synth_ratio 0.5
python train_e2_ae.py             # --ae_epochs 80
python train_e3_combined.py       # reuses the per-fold AE and GAN
python compare_results.py         # final table: results/ablation_table.md
```
Add `--folds 1` to any script for a quick single-fold check. Report final results with all folds.

### 4. Generate Visual Predictions
```bash
python visualize_predictions.py
```
