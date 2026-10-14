"""
Generates ablation_study_all_in_one.ipynb for Kaggle / Colab.

The notebook embeds the repository's own modules with %%writefile cells, so the
notebook and the scripts can never drift apart. Re-run this after editing any module.
"""
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULES = [
    "config.py", "utils.py", "metrics.py", "data_loader.py", "cnn_model.py",
    "ae_model.py", "gan_model.py", "training.py",
    "train_e0_baseline.py", "train_e1_gan.py", "train_e2_ae.py", "train_e3_combined.py",
    "compare_results.py", "visualize_predictions.py",
]


def create_notebook():
    cells = []

    def lines(text):
        parts = text.split("\n")
        return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])

    def add_md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": lines(text.strip())})

    def add_code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": lines(text.strip())})

    add_md("""# ABIDE ASD Classification — Ablation Study (E0–E3)

| Experiment | Enhancement | Augmentation | Classifier |
|---|---|---|---|
| E0 | None | None | Simple CNN |
| E1 | None | GAN | Simple CNN |
| E2 | Autoencoder | None | Simple CNN |
| E3 | Autoencoder | GAN | Simple CNN |

**Protocol (identical for E0–E3):** 5-fold subject-wise stratified cross-validation (`cv_folds.pkl`).
In each fold, 15% of the training subjects form a validation set used for early stopping and for the
Youden decision threshold; the test fold is used once for the final metrics. The AE and GAN are
trained per fold on that fold's training subjects only. Results are mean ± std over folds.

Attach the dataset `abushayid/abide-dataset` and enable a GPU before running.""")

    add_code("!pip install -q nibabel scikit-learn matplotlib torchvision")

    add_md("## Project modules\nThese cells write the repository's modules into the working directory.")
    for name in MODULES:
        with open(os.path.join(BASE_DIR, name), encoding="utf-8") as f:
            add_code(f"%%writefile {name}\n" + f.read())

    add_md("## Optional: reuse the repository's fold split\n"
           "Upload `cv_folds.pkl` from the repository to `/kaggle/working` to use exactly the same subjects as "
           "local runs. Without it, an identical split is regenerated from the same seed.")
    add_code("""import torch
from data_loader import get_cv_folds
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU will be very slow)")
folds = get_cv_folds()
for k, f in enumerate(folds):
    print(f"Fold {k}: train={len(f['train_files'])}, val={len(f['val_files'])}, test={len(f['test_files'])}")""")

    add_md("## E0 — Baseline CNN")
    add_code("!python train_e0_baseline.py")
    add_md("## E1 — GAN augmentation\nTrains one GAN per fold (cached in `results/cache`, reused by E3).")
    add_code("!python train_e1_gan.py")
    add_md("## E2 — Autoencoder enhancement\nTrains one denoising AE per fold (cached, reused by E3).")
    add_code("!python train_e2_ae.py")
    add_md("## E3 — AE enhancement + GAN augmentation")
    add_code("!python train_e3_combined.py")

    add_md("## Final ablation table")
    add_code("""!python compare_results.py
from IPython.display import Markdown, display
display(Markdown(open("results/ablation_table.md", encoding="utf-8").read()))""")

    add_md("## Plots")
    add_code("""import matplotlib.pyplot as plt, matplotlib.image as mpimg, os
for exp in ["E0", "E1", "E2", "E3"]:
    paths = [f"results/{exp}_{p}.png" for p in ("training_curves", "roc_curve", "confusion_matrix")]
    paths = [p for p in paths if os.path.exists(p)]
    fig, axes = plt.subplots(1, len(paths), figsize=(6 * len(paths), 5))
    for ax, p in zip(axes if len(paths) > 1 else [axes], paths):
        ax.imshow(mpimg.imread(p)); ax.axis("off"); ax.set_title(f"{exp}: {os.path.basename(p)}")
    plt.show()
for p in ["results/E1_gan_generated_samples.png", "results/E2_ae_reconstructions.png"]:
    if os.path.exists(p):
        plt.figure(figsize=(12, 8)); plt.imshow(mpimg.imread(p)); plt.axis("off"); plt.title(p); plt.show()""")

    add_code("!cd /kaggle/working && zip -qr results.zip results cv_folds.pkl && ls -lh results.zip")

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    output_path = os.path.join(BASE_DIR, "ablation_study_all_in_one.ipynb")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"[OK] Generated notebook at: {output_path}")


if __name__ == "__main__":
    create_notebook()
