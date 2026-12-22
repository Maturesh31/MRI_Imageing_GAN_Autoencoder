"""
Preprocess the ABIDE 2D sMRI dataset and save normalized arrays, subject manifest,
and a before/after visualization preview.

Reuses the exact robust 0.5-99.5 percentile normalization from data_loader.load_slice
and matches every slice to its ABIDE1/ABIDE2 demographic metadata and CV test fold.
"""
import os
import argparse
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt

from config import Config
from data_loader import locate_dataset_dirs, load_slice, get_cv_folds


def load_metadata(csv1_path=Config.CSV1_PATH, csv2_path=Config.CSV2_PATH):
    """Load and merge ABIDE1 and ABIDE2 metadata indexed by string SUB_ID."""
    frames = []
    for cohort, path in [("ABIDE1", csv1_path), ("ABIDE2", csv2_path)]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df.columns = df.columns.str.strip()
            df["cohort"] = cohort
            frames.append(df)
    if not frames:
        return {}
    meta = pd.concat(frames, ignore_index=True)
    meta["SUB_ID"] = meta["SUB_ID"].astype(str).str.strip()
    meta = meta.drop_duplicates(subset=["SUB_ID"], keep="first")
    return meta.set_index("SUB_ID").to_dict(orient="index")


def save_preview(sample_paths, out_path):
    """Save a before/after comparison of raw vs. percentile-normalized slices."""
    n = len(sample_paths)
    fig, axes = plt.subplots(2, n, figsize=(3.5 * n, 7))
    for i, (label_name, path) in enumerate(sample_paths):
        raw = nib.load(path).get_fdata(dtype=np.float32)
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw.squeeze(-1)
        norm = load_slice(path).squeeze(0).numpy()

        axes[0, i].imshow(raw.T, cmap="bone", origin="lower")
        axes[0, i].set_title(f"{label_name} (Raw)\n[{raw.min():.0f}, {raw.max():.0f}]", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(norm.T, cmap="bone", origin="lower")
        axes[1, i].set_title(f"{label_name} (Norm 0.5-99.5%)\n[{norm.min():.2f}, {norm.max():.2f}]", fontsize=9)
        axes[1, i].axis("off")

    plt.suptitle("ABIDE sMRI Preprocessing: Raw vs. Robust Percentile Normalized", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def preprocess_abide(out_dir):
    """Validate, normalize, and export all ABIDE sMRI slices and metadata."""
    os.makedirs(out_dir, exist_ok=True)
    _, _, autistic_files, control_files = locate_dataset_dirs()
    if not autistic_files or not control_files:
        raise FileNotFoundError("Could not locate ABIDE Autistic / Typical_Control directories.")

    folds = get_cv_folds()
    test_fold_by_name = {}
    for fold_idx, fold in enumerate(folds):
        for p in fold["test_files"]:
            test_fold_by_name[os.path.basename(p)] = fold_idx

    meta_by_id = load_metadata()
    records = [(p, 1, "Autistic") for p in autistic_files] + [(p, 0, "Typical_Control") for p in control_files]

    images = np.empty((len(records), 1, Config.IMAGE_SIZE[0], Config.IMAGE_SIZE[1]), dtype=np.float32)
    labels = np.empty((len(records),), dtype=np.int64)
    filenames = []
    manifest_rows = []

    for idx, (path, label, class_name) in enumerate(records):
        fname = os.path.basename(path)
        sub_id = fname.split(".")[0]
        raw = nib.load(path).get_fdata(dtype=np.float32)
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw.squeeze(-1)
        if raw.shape != Config.IMAGE_SIZE:
            raise ValueError(f"Unexpected shape {raw.shape} in {path}")
        if np.isnan(raw).any() or np.isinf(raw).any():
            raise ValueError(f"NaN/Inf values detected in {path}")

        norm_tensor = load_slice(path)
        images[idx] = norm_tensor.numpy()
        labels[idx] = label
        filenames.append(fname)

        info = meta_by_id.get(sub_id, {})
        manifest_rows.append({
            "subject_id": sub_id,
            "filename": fname,
            "label": label,
            "class_name": class_name,
            "cohort": info.get("cohort", ""),
            "age_at_scan": info.get("AGE_AT_SCAN", np.nan),
            "sex": info.get("SEX", np.nan),
            "cv_test_fold": test_fold_by_name.get(fname, -1),
            "raw_min": float(raw.min()),
            "raw_max": float(raw.max()),
            "norm_mean": float(images[idx].mean()),
            "norm_std": float(images[idx].std()),
        })

    npz_path = os.path.join(out_dir, "abide_preprocessed.npz")
    np.savez_compressed(npz_path, images=images, labels=labels, filenames=np.array(filenames))

    manifest_path = os.path.join(out_dir, "abide_preprocessed_manifest.csv")
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)

    preview_path = os.path.join(Config.RESULTS_DIR, "preprocessing_preview.png")
    sample_paths = [
        ("Autistic", autistic_files[0]),
        ("Autistic", autistic_files[len(autistic_files) // 2]),
        ("Control", control_files[0]),
        ("Control", control_files[len(control_files) // 2]),
    ]
    save_preview(sample_paths, preview_path)

    print(f"[SUCCESS] Preprocessed {len(records)} slices -> {npz_path}")
    print(f"          Shape: {images.shape}, dtype: {images.dtype}, range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"[SUCCESS] Manifest saved -> {manifest_path}")
    print(f"[SUCCESS] Preview saved  -> {preview_path}")
    return manifest_df


if __name__ == "__main__":
    default_out = os.path.join(Config.BASE_DIR, "database", "ABIDE", "Preprocessed")
    parser = argparse.ArgumentParser(description="Preprocess ABIDE 2D sMRI dataset")
    parser.add_argument("--out_dir", type=str, default=default_out, help="Output directory for preprocessed files")
    args = parser.parse_args()
    preprocess_abide(args.out_dir)
