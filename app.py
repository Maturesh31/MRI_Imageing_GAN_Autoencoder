"""
Streamlit UI for the ABIDE Brain sMRI Classification Ablation Study (E0-E3).

Run locally:
    streamlit run app.py
"""
import os
import json
import glob
import tempfile
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import streamlit as st

from config import Config
from cnn_model import SimpleCNN
from ae_model import DenoisingAutoencoder
from data_loader import load_slice, get_cv_folds, locate_dataset_dirs
from utils import cache_key


st.set_page_config(
    page_title="ABIDE sMRI ASD Classification UI",
    page_icon="🧠",
    layout="wide",
)


class LegacyV1CNN(nn.Module):
    """Fallback loader for the v1 single-split checkpoints in results/e*_best_model.pth."""

    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )

        self.block1 = blk(1, 32)
        self.block2 = blk(32, 64)
        self.block3 = blk(64, 128)
        self.block4 = blk(128, 256)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.classifier(self.adaptive_pool(x)).squeeze(-1)


EXPERIMENTS = [
    ("E0", "E0 – CNN Baseline"),
    ("E1", "E1 – GAN + CNN"),
    ("E2", "E2 – AE + CNN"),
    ("E3", "E3 – GAN + AE + CNN"),
]


@st.cache_data
def load_all_metrics():
    metrics = {}
    for exp_id, label in EXPERIMENTS:
        path = os.path.join(Config.RESULTS_DIR, f"{exp_id}_metrics.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                metrics[exp_id] = (label, json.load(f))
    return metrics


@st.cache_data
def load_subject_index():
    manifest_path = os.path.join(Config.BASE_DIR, "database", "ABIDE", "Preprocessed", "abide_preprocessed_manifest.csv")
    _, _, autistic_files, control_files = locate_dataset_dirs()
    path_by_name = {os.path.basename(p): p for p in autistic_files + control_files}

    if os.path.exists(manifest_path):
        df = pd.read_csv(manifest_path)
        df["path"] = df["filename"].map(path_by_name)
        return df, True

    rows = []
    for p in autistic_files:
        fn = os.path.basename(p)
        rows.append({"subject_id": fn.split(".")[0], "filename": fn, "label": 1, "class_name": "Autistic", "path": p})
    for p in control_files:
        fn = os.path.basename(p)
        rows.append({"subject_id": fn.split(".")[0], "filename": fn, "label": 0, "class_name": "Typical_Control", "path": p})
    return pd.DataFrame(rows), False


@st.cache_resource
def load_classifier(exp_id, fold_idx):
    v2_path = os.path.join(Config.RESULTS_DIR, exp_id, f"fold{fold_idx}_best_model.pth")
    if os.path.exists(v2_path):
        model = SimpleCNN()
        model.load_state_dict(torch.load(v2_path, map_location="cpu"))
        model.eval()
        return model, "v2", v2_path

    v1_path = os.path.join(Config.RESULTS_DIR, f"{exp_id.lower()}_best_model.pth")
    if os.path.exists(v1_path):
        model = LegacyV1CNN()
        model.load_state_dict(torch.load(v1_path, map_location="cpu"))
        model.eval()
        return model, "v1", v1_path

    return None, None, None


@st.cache_resource
def load_v2_autoencoder(fold_idx):
    try:
        folds = get_cv_folds()
    except FileNotFoundError:
        return None
    if fold_idx >= len(folds):
        return None
    fold = folds[fold_idx]
    key = cache_key("ae", fold["train_files"], Config.AE_EPOCHS, Config.AE_NOISE_RANGE, Config.IMAGE_SIZE)
    ckpt = os.path.join(Config.CACHE_DIR, f"{key}.pth")
    if os.path.exists(ckpt):
        ae = DenoisingAutoencoder()
        ae.load_state_dict(torch.load(ckpt, map_location="cpu"))
        ae.eval()
        return ae
    return None


def normalize_array(data):
    if data.ndim == 3 and data.shape[-1] == 1:
        data = data.squeeze(-1)
    elif data.ndim != 2:
        data = data[:, :, data.shape[-1] // 2]
    lo, hi = np.percentile(data, [Config.NORM_LOW_PCT, Config.NORM_HIGH_PCT])
    if hi > lo:
        norm = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(data, dtype=np.float32)
    return data, torch.from_numpy(norm.astype(np.float32)).unsqueeze(0)


def fig_mri_pair(raw, norm_np, title_left="Raw Slice", title_right="Normalized (0.5–99.5%)"):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(raw.T, cmap="bone", origin="lower")
    axes[0].set_title(f"{title_left}\n[{raw.min():.1f}, {raw.max():.1f}]")
    axes[0].axis("off")
    axes[1].imshow(norm_np.T, cmap="bone", origin="lower")
    axes[1].set_title(f"{title_right}\n[{norm_np.min():.2f}, {norm_np.max():.2f}]")
    axes[1].axis("off")
    plt.tight_layout()
    return fig


st.title("🧠 ABIDE Brain sMRI Classification — Ablation Study UI")
st.caption(
    "Autism Spectrum Disorder (ASD) vs. Typical Control classification on 224×224 mid-sagittal sMRI slices "
    "(SimpleCNN, U-Net Denoising Autoencoder, Conditional GAN)."
)

tab_results, tab_data, tab_infer, tab_guide = st.tabs([
    "📊 Ablation Results (E0–E3)",
    "🗂️ Dataset & Preprocessing",
    "🔬 Live ASD Prediction",
    "⚙️ Scripts & Run Guide",
])

# ---------------------------------------------------------------------------
# TAB 1: Ablation Results
# ---------------------------------------------------------------------------
with tab_results:
    metrics_map = load_all_metrics()
    if not metrics_map:
        st.warning("No `results/E*_metrics.json` files found yet.")
    else:
        is_v2 = any("folds" in m for _, m in metrics_map.values())
        if is_v2:
            st.success("Showing **v2** 5-fold cross-validation results (mean ± std).")
        else:
            st.info(
                "Showing existing **v1** single-split results from `results/E*_metrics.json`. "
                "Run the v2 pipeline on a GPU via `ablation_study_all_in_one.ipynb` to populate 5-fold CV `mean ± std`."
            )

        rows = []
        chart_rows = []
        for exp_id, label in EXPERIMENTS:
            if exp_id not in metrics_map:
                continue
            _, m = metrics_map[exp_id]
            std = m.get("std", {})

            def fmt(key, scale=1.0, digits=4):
                val = f"{m[key] * scale:.{digits}f}"
                if key in std:
                    val += f" ± {std[key] * scale:.{digits}f}"
                return val

            rows.append({
                "Experiment": label,
                "Accuracy (%)": fmt("accuracy", 100.0, 2),
                "Precision": fmt("precision", 1.0, 4),
                "Recall / Sensitivity": fmt("recall_sensitivity", 1.0, 4),
                "Specificity": fmt("specificity", 1.0, 4),
                "F1-score": fmt("f1_score", 1.0, 4),
                "AUC-ROC": fmt("auc_roc", 1.0, 4),
            })
            chart_rows.append({
                "Experiment": exp_id,
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall_sensitivity"],
                "Specificity": m["specificity"],
                "F1-score": m["f1_score"],
                "AUC-ROC": m["auc_roc"],
            })

        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.subheader("Metric Comparison Across Baselines")
        chart_df = pd.DataFrame(chart_rows).set_index("Experiment")
        st.bar_chart(chart_df)

        st.subheader("Saved Diagnostic Plots")
        sel_exp = st.selectbox("Select experiment plots", [e[0] for e in EXPERIMENTS])
        plot_candidates = [
            (f"{sel_exp} Training Curves", os.path.join(Config.RESULTS_DIR, f"{sel_exp}_training_curves.png")),
            (f"{sel_exp} ROC Curve", os.path.join(Config.RESULTS_DIR, f"{sel_exp}_roc_curve.png")),
            (f"{sel_exp} Confusion Matrix", os.path.join(Config.RESULTS_DIR, f"{sel_exp}_confusion_matrix.png")),
        ]
        cols = st.columns(3)
        for col, (caption, p) in zip(cols, plot_candidates):
            if os.path.exists(p):
                col.image(p, caption=caption, width="stretch")
            else:
                col.caption(f"Missing: `{os.path.basename(p)}`")

        extra_plots = [
            ("Preprocessing Preview (Raw vs. Percentile Norm)", os.path.join(Config.RESULTS_DIR, "preprocessing_preview.png")),
            ("E1 GAN Generated Samples", os.path.join(Config.RESULTS_DIR, "E1_gan_generated_samples.png")),
            ("E2 Autoencoder Reconstructions", os.path.join(Config.RESULTS_DIR, "E2_ae_reconstructions.png")),
        ]
        existing_extras = [(cap, p) for cap, p in extra_plots if os.path.exists(p)]
        if existing_extras:
            ecols = st.columns(len(existing_extras))
            for col, (cap, p) in zip(ecols, existing_extras):
                col.image(p, caption=cap, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: Dataset & Preprocessing Explorer
# ---------------------------------------------------------------------------
with tab_data:
    df_subj, has_manifest = load_subject_index()
    if df_subj.empty:
        st.info(
            "Local ABIDE NIfTI files (`database/ABIDE/Combined Data`) are excluded from the Git repository "
            "due to dataset size (~1.1 GB). Showing saved dataset summary figures below; upload a `.nii` / `.nii.gz` "
            "slice in the **Live ASD Prediction** tab to run inference."
        )
        preview_p = os.path.join(Config.RESULTS_DIR, "preprocessing_preview.png")
        dist_p = os.path.join(Config.BASE_DIR, "report_assets", "fig_5_5_dataset_dist.png")
        dcols = st.columns(2)
        if os.path.exists(preview_p):
            dcols[0].image(preview_p, caption="Raw vs. 0.5–99.5% Percentile Normalized Slices", width="stretch")
        if os.path.exists(dist_p):
            dcols[1].image(dist_p, caption="ABIDE Class & Cohort Distribution (N = 2,221)", width="stretch")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Slices", len(df_subj))
        c2.metric("Autistic (ASD)", int((df_subj["label"] == 1).sum()))
        c3.metric("Typical Control", int((df_subj["label"] == 0).sum()))
        c4.metric("Manifest Status", "Preprocessed" if has_manifest else "Raw Only")

        f1, f2, f3 = st.columns(3)
        cls_filter = f1.selectbox("Class", ["All", "Autistic", "Typical_Control"])
        filtered = df_subj if cls_filter == "All" else df_subj[df_subj["class_name"] == cls_filter]

        if "cohort" in filtered.columns:
            cohorts = ["All"] + sorted([c for c in filtered["cohort"].dropna().unique() if c])
            coh_filter = f2.selectbox("Cohort", cohorts)
            if coh_filter != "All":
                filtered = filtered[filtered["cohort"] == coh_filter]

        if "cv_test_fold" in filtered.columns:
            fold_filter = f3.selectbox("CV Test Fold", ["All", 0, 1, 2, 3, 4])
            if fold_filter != "All":
                filtered = filtered[filtered["cv_test_fold"] == fold_filter]

        st.dataframe(
            filtered.drop(columns=["path"], errors="ignore").head(200),
            width="stretch",
            hide_index=True,
        )

        valid_rows = filtered[filtered["path"].notna()]
        if not valid_rows.empty:
            selected_fn = st.selectbox("Inspect subject slice", valid_rows["filename"].tolist())
            row = valid_rows[valid_rows["filename"] == selected_fn].iloc[0]
            raw_img = nib.load(row["path"]).get_fdata(dtype=np.float32)
            if raw_img.ndim == 3 and raw_img.shape[-1] == 1:
                raw_img = raw_img.squeeze(-1)
            norm_img = load_slice(row["path"]).squeeze(0).numpy()

            col_img, col_hist = st.columns([1.4, 1.0])
            with col_img:
                st.pyplot(fig_mri_pair(raw_img, norm_img, f"{selected_fn} Raw", f"{selected_fn} Normalized"))
            with col_hist:
                fig_h, ax = plt.subplots(figsize=(5, 4))
                nz = norm_img[norm_img > 0]
                ax.hist(nz.ravel(), bins=40, color="#2b6cb0", alpha=0.85)
                ax.set_title("Normalized Non-Zero Intensity Distribution")
                ax.set_xlabel("Intensity [0, 1]")
                ax.set_ylabel("Pixel count")
                plt.tight_layout()
                st.pyplot(fig_h)

# ---------------------------------------------------------------------------
# TAB 3: Live ASD Slice Prediction
# ---------------------------------------------------------------------------
with tab_infer:
    st.markdown("Run real-time CPU inference on an ABIDE test subject or an uploaded `.nii` / `.nii.gz` slice.")
    df_subj, _ = load_subject_index()
    has_local_data = not df_subj.empty
    ic1, ic2, ic3 = st.columns(3)
    inf_exp = ic1.selectbox("Experiment Model", ["E0", "E1", "E2", "E3"])
    inf_fold = ic2.selectbox("CV Fold Checkpoint (for v2)", [0, 1, 2, 3, 4])
    source_options = ["Pick from Dataset", "Upload .nii / .nii.gz"] if has_local_data else ["Upload .nii / .nii.gz"]
    source_mode = ic3.radio("Input Source", source_options, horizontal=True)

    model, ckpt_ver, ckpt_path = load_classifier(inf_exp, inf_fold)
    if model is None:
        st.error(f"No checkpoint found for {inf_exp} (fold {inf_fold}). Train the model first.")
    else:
        badge = "v2 5-fold checkpoint" if ckpt_ver == "v2" else "v1 single-split checkpoint"
        st.caption(f"Loaded `{os.path.relpath(ckpt_path, Config.BASE_DIR)}` ({badge}).")
        if ckpt_ver == "v1" and inf_exp in ("E2", "E3"):
            st.warning(
                "Note: v1 `E2`/`E3` checkpoints were trained with the superseded v1 bottleneck AE; "
                "for direct slice inference without retraining, `E0` and `E1` are most representative."
            )

        raw_slice, norm_tensor, true_label_str = None, None, None

        if source_mode == "Pick from Dataset" and has_local_data:
            if not df_subj.empty:
                if "cv_test_fold" in df_subj.columns:
                    pool = df_subj[df_subj["cv_test_fold"] == inf_fold]
                    if pool.empty:
                        pool = df_subj
                else:
                    pool = df_subj
                chosen = st.selectbox("Select test-fold slice", pool["filename"].tolist(), key="infer_file")
                row = pool[pool["filename"] == chosen].iloc[0]
                if pd.notna(row["path"]):
                    raw_slice = nib.load(row["path"]).get_fdata(dtype=np.float32)
                    raw_slice, norm_tensor = normalize_array(raw_slice)
                    true_label_str = row["class_name"]
        else:
            up = st.file_uploader("Upload a 2D/3D NIfTI MRI slice", type=["nii", "gz"])
            if up is not None:
                suffix = ".nii.gz" if up.name.endswith(".gz") else ".nii"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(up.read())
                    tmp_path = tmp.name
                try:
                    raw_slice = nib.load(tmp_path).get_fdata(dtype=np.float32)
                    raw_slice, norm_tensor = normalize_array(raw_slice)
                finally:
                    os.remove(tmp_path)

        if norm_tensor is not None:
            input_tensor = norm_tensor.unsqueeze(0)
            ae_used = False
            if ckpt_ver == "v2" and inf_exp in ("E2", "E3"):
                ae = load_v2_autoencoder(inf_fold)
                if ae is not None:
                    input_tensor = ae.enhance(input_tensor)
                    ae_used = True

            with torch.no_grad():
                logit = model(input_tensor)
                prob_asd = float(torch.sigmoid(logit).item())

            pred_label = "Autistic (ASD)" if prob_asd >= 0.5 else "Typical Control"
            conf = prob_asd if prob_asd >= 0.5 else (1.0 - prob_asd)

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", pred_label)
            m2.metric("ASD Probability", f"{prob_asd * 100:.2f}%")
            m3.metric("Confidence" + (" (AE-enhanced)" if ae_used else ""), f"{conf * 100:.2f}%")
            if true_label_str is not None:
                st.write(f"**Ground Truth Label:** `{true_label_str}`")

            st.pyplot(fig_mri_pair(raw_slice, input_tensor.squeeze().numpy(), "Raw Input", "Model Input"))

# ---------------------------------------------------------------------------
# TAB 4: Scripts & Run Guide
# ---------------------------------------------------------------------------
with tab_guide:
    st.subheader("What Each Script Does & What Can Run Locally")
    scripts = [
        ("preprocess_dataset.py", "CPU (< 1 min)", "Validates all 2,221 ABIDE slices, applies 0.5–99.5% normalization, saves `abide_preprocessed.npz`, manifest CSV, and preview plot."),
        ("data_loader.py", "CPU (< 5 sec)", "Verifies dataset discovery and 5-fold subject-wise split in `cv_folds.pkl`."),
        ("cnn_model.py", "CPU (< 2 sec)", "Prints `SimpleCNN` tensor shapes and trainable parameter count."),
        ("compare_results.py", "CPU (< 1 sec)", "Builds `results/ablation_table.md` and `results/ablation_table.csv` from `results/E*_metrics.json`."),
        ("build_notebook.py", "CPU (< 2 sec)", "Regenerates `ablation_study_all_in_one.ipynb` from the Python modules."),
        ("train_e0_baseline.py", "GPU (or `--folds 1` CPU check)", "Trains E0 Baseline `SimpleCNN` across 5 folds."),
        ("train_e1_gan.py", "GPU required", "Trains per-fold Conditional GAN (150 epochs) + E1 CNN."),
        ("train_e2_ae.py", "GPU required", "Trains per-fold U-Net Denoising AE (80 epochs) + E2 CNN."),
        ("train_e3_combined.py", "GPU required", "Combines per-fold AE enhancement + GAN augmentation + E3 CNN."),
        ("visualize_predictions.py", "CPU (after v2 training)", "Plots 12 sample test predictions using `results/E1/fold0_best_model.pth`."),
        ("app.py", "CPU (interactive)", "This Streamlit dashboard for results, preprocessing inspection, and live MRI slice prediction."),
    ]
    st.dataframe(
        pd.DataFrame(scripts, columns=["Script", "Hardware", "What it does"]),
        width="stretch",
        hide_index=True,
    )
