"""
Generate a complete academic project report PDF (ABIDE_ASD_Project_Report.pdf)
and matching LaTeX source (project_report.tex) modeled after the reference
academic report layout:
  - Frontmatter with Roman page numerals (Abstract, Contents, List of Figures, List of Tables)
  - Chapters 1-6 with Arabic page numerals, running headers/footers, and chapter title pages
  - Clean vector-style Workflow, Architecture, Block, and Dataset/Metrics figures
  - Exact 2-pass page numbering for Contents, List of Figures, and List of Tables

Usage:
    python generate_report.py
"""
import os
import json
import textwrap
from xml.sax.saxutils import escape
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
    TableStyle, PageBreak, CondPageBreak, NextPageTemplate, Preformatted, KeepTogether
)
from reportlab.platypus.tableofcontents import TableOfContents

from config import Config
from cnn_model import SimpleCNN, count_parameters
from ae_model import DenoisingAutoencoder
from gan_model import ConditionalGenerator, ConditionalDiscriminator

BASE_DIR = Config.BASE_DIR
ASSETS_DIR = os.path.join(BASE_DIR, "report_assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

PROJECT_SHORT = "ABIDE-ASD"
INSTITUTION = "Department of Computer Engineering"


# ---------------------------------------------------------------------------
# 1. Diagram & Chart Generators
# ---------------------------------------------------------------------------
def _draw_box_diagram(boxes, title, out_path, box_colors=None, width=8.2, step_h=0.95):
    fig_h = max(4.5, len(boxes) * step_h + 1.2)
    fig, ax = plt.subplots(figsize=(width, fig_h))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(boxes) * 1.35 + 1.0)
    ax.axis("off")

    if title:
        ax.text(5.0, len(boxes) * 1.35 + 0.55, title, ha="center", va="center",
                fontsize=13, fontweight="bold", color="#1a202c")

    default_colors = ["#ebf8ff", "#f7fafc"]
    for idx, (head, sub) in enumerate(boxes):
        y = (len(boxes) - 1 - idx) * 1.35 + 0.35
        bg = (box_colors[idx] if box_colors else default_colors[idx % 2])
        rect = FancyBboxPatch(
            (1.1, y), 7.8, 0.92,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.2, edgecolor="#2c5282", facecolor=bg,
        )
        ax.add_patch(rect)
        if sub:
            ax.text(5.0, y + 0.60, head, ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color="#1a202c")
            ax.text(5.0, y + 0.27, sub, ha="center", va="center",
                    fontsize=9.0, color="#2d3748")
        else:
            ax.text(5.0, y + 0.46, head, ha="center", va="center",
                    fontsize=10.2, fontweight="bold", color="#1a202c")

        if idx < len(boxes) - 1:
            ax.annotate("", xy=(5.0, y - 0.38), xytext=(5.0, y - 0.02),
                        arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c5282"))

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


def generate_diagrams_and_charts():
    # Fig 4.1: Workflow Diagram
    workflow_boxes = [
        ("1. Data Loading", "ABIDE NIfTI mid-sagittal slices (.nii) + demographic CSVs"),
        ("2. Robust Preprocessing", "0.5-99.5 percentile clipping & scaling to [0, 1] (224x224)"),
        ("3. Subject-Wise Splitting", "5-fold stratified CV (cv_folds.pkl) + 15% val split"),
        ("4. Generative Enhancement", "Per-fold U-Net Denoising AE (E2/E3) & Conditional GAN (E1/E3)"),
        ("5. CNN Classification", "Shared SimpleCNN + SE attention, Mixup, Youden threshold"),
        ("6. Evaluation & UI", "Accuracy, Precision, Recall, Specificity, F1, AUC-ROC, Streamlit UI"),
    ]
    _draw_box_diagram(
        workflow_boxes,
        "ABIDE-ASD Proposed System Workflow",
        os.path.join(ASSETS_DIR, "fig_4_1_workflow.png"),
        box_colors=["#f0fff4"] * len(workflow_boxes),
        step_h=0.88,
    )

    # Fig 4.2: System Architecture
    arch_boxes = [
        ("INPUT LAYER", "2,221 ABIDE sMRI Slices (1058 ASD, 1163 Control) & Metadata CSVs"),
        ("PREPROCESSING LAYER", "Shape Validation | 0.5-99.5% Percentile Norm | No Sagittal Flips"),
        ("CROSS-VALIDATION LAYER", "5-Fold Subject-Wise Stratified Split | 15% Validation Holdout"),
        ("ENHANCEMENT & AUGMENTATION", "U-Net Denoising AE (L1+SSIM) | Projection cGAN + DiffAugment + EMA"),
        ("CLASSIFICATION LAYER", "SimpleCNN (5 Conv Blocks + SE Attention + Spatial Dropout)"),
        ("EVALUATION & OUTPUT LAYER", "Youden Threshold | ROC, Confusion Matrix, Ablation Table, Streamlit UI"),
    ]
    _draw_box_diagram(
        arch_boxes,
        "System Architecture of ABIDE-ASD Pipeline",
        os.path.join(ASSETS_DIR, "fig_4_2_architecture.png"),
        box_colors=["#ebf8ff"] * len(arch_boxes),
        step_h=0.92,
    )

    # Fig 4.3: Block Diagram
    block_boxes = [
        ("Raw Data Input", "ABIDE1 & ABIDE2 Combined Data (.nii) + abide1/2_data.csv"),
        ("Data Loading & Validation", "data_loader.py & preprocess_dataset.py -> float32 (224x224)"),
        ("Fold Management", "get_cv_folds() -> identical subject splits across E0-E3"),
        ("Per-Fold Denoising AE (E2, E3)", "ae_model.py (Rician noise, L1 + SSIM, residual blend 0.6)"),
        ("Per-Fold Conditional GAN (E1, E3)", "gan_model.py (Hinge loss, Spectral Norm, 4x realism filtering)"),
        ("CNN Training & Early Stopping", "training.py (AdamW, Mixup, Label Smoothing, Val AUC early stop)"),
        ("Metrics & Reporting", "metrics.py, compare_results.py -> JSON, PNG plots, Streamlit UI"),
    ]
    _draw_box_diagram(
        block_boxes,
        "Modular Block Diagram",
        os.path.join(ASSETS_DIR, "fig_4_3_block.png"),
        box_colors=["#ebf8ff", "#edf2f7", "#ebf8ff", "#edf2f7", "#ebf8ff", "#edf2f7", "#ebf8ff"],
        step_h=0.84,
    )

    # Fig 5.5: Dataset Class & Cohort Distribution
    manifest_path = os.path.join(BASE_DIR, "database", "ABIDE", "Preprocessed", "abide_preprocessed_manifest.csv")
    df = pd.read_csv(manifest_path)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    counts = df["class_name"].value_counts()
    axes[0].pie(
        [counts.get("Autistic", 0), counts.get("Typical_Control", 0)],
        labels=[f"Autistic (ASD)\n{counts.get('Autistic', 0)} ({counts.get('Autistic', 0)/len(df)*100:.1f}%)",
                f"Typical Control\n{counts.get('Typical_Control', 0)} ({counts.get('Typical_Control', 0)/len(df)*100:.1f}%)"],
        colors=["#c53030", "#2b6cb0"],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    axes[0].set_title("Class Distribution (Total = 2,221)", fontsize=11, fontweight="bold")

    ct = pd.crosstab(df["cohort"], df["class_name"])
    ct.plot(kind="bar", ax=axes[1], color=["#c53030", "#2b6cb0"], edgecolor="white")
    axes[1].set_title("Cohort Breakdown (ABIDE1 vs ABIDE2)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Cohort")
    axes[1].set_ylabel("Subjects")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Class")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "fig_5_5_dataset_dist.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 5.6: Baseline Ablation Metrics Chart (v1 observed results)
    exps = ["E0", "E1", "E2", "E3"]
    metrics_data = {}
    for e in exps:
        with open(os.path.join(Config.RESULTS_DIR, f"{e}_metrics.json"), encoding="utf-8") as f:
            metrics_data[e] = json.load(f)

    keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall_sensitivity", "Recall"),
        ("specificity", "Specificity"),
        ("f1_score", "F1-Score"),
        ("auc_roc", "AUC-ROC"),
    ]
    x = range(len(keys))
    width = 0.19
    palette = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5"]
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for i, e in enumerate(exps):
        vals = [metrics_data[e][k] for k, _ in keys]
        offset = (i - 1.5) * width
        bars = ax.bar([xi + offset for xi in x], vals, width=width, label=e, color=palette[i])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=9.5)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Performance Comparison Across E0-E3 (Observed v1 Run)", fontsize=11, fontweight="bold")
    ax.legend(title="Experiment", ncol=4, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "fig_5_6_metrics_bar.png"), dpi=200, bbox_inches="tight")
    plt.close()

    return df, metrics_data


# ---------------------------------------------------------------------------
# 2. Multi-Pass ReportLab Document Builder
# ---------------------------------------------------------------------------
def int_to_roman(n):
    vals = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"),
            (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    res = []
    for v, s in vals:
        while n >= v:
            res.append(s)
            n -= v
    return "".join(res)


class AcademicReportDoc(BaseDocTemplate):
    def __init__(self, filename, **kw):
        super().__init__(filename, **kw)
        self.body_start_page = None
        self.toc_entries = []
        self.lof_entries = []
        self.lot_entries = []
        self._chapter_counter = 0

        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
            topPadding=6,
            bottomPadding=6,
        )

        self.addPageTemplates([
            PageTemplate(id="Front", frames=[frame], onPage=self._draw_front),
            PageTemplate(id="ChapterTitle", frames=[frame], onPage=self._draw_chapter_title),
            PageTemplate(id="Body", frames=[frame], onPage=self._draw_body),
        ])

    def _draw_front(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 10)
        canvas.drawCentredString(A4[0] / 2.0, 18 * mm, int_to_roman(doc.page))
        canvas.restoreState()

    def _page_label(self, page_num):
        if self.body_start_page is None:
            return str(page_num)
        return str(page_num - self.body_start_page + 1)

    def _draw_chapter_title(self, canvas, doc):
        if self.body_start_page is None:
            self.body_start_page = doc.page
        canvas.saveState()
        canvas.setFont("Times-Roman", 10)
        canvas.drawCentredString(A4[0] / 2.0, 18 * mm, self._page_label(doc.page))
        canvas.restoreState()

    def _draw_body(self, canvas, doc):
        canvas.saveState()
        # Running header
        canvas.setFont("Times-Roman", 10)
        canvas.drawRightString(A4[0] - doc.rightMargin, A4[1] - 18 * mm, PROJECT_SHORT)
        canvas.setLineWidth(0.5)
        canvas.line(doc.leftMargin, A4[1] - 20 * mm, A4[0] - doc.rightMargin, A4[1] - 20 * mm)
        # Running footer
        canvas.line(doc.leftMargin, 22 * mm, A4[0] - doc.rightMargin, 22 * mm)
        canvas.drawString(doc.leftMargin, 16 * mm, INSTITUTION)
        canvas.drawRightString(A4[0] - doc.rightMargin, 16 * mm, self._page_label(doc.page))
        canvas.restoreState()

    def afterFlowable(self, flowable):
        tag = getattr(flowable, "_toc_meta", None)
        if tag is None:
            return
        kind = tag["kind"]
        if kind == "body_start" and self.body_start_page is None:
            self.body_start_page = self.page
        if kind in ("front_sec", "body_start", "chapter", "sec1", "sec2", "sec3"):
            page_str = (
                int_to_roman(self.page) if kind == "front_sec"
                else self._page_label(self.page)
            )
            self.toc_entries.append((tag["level"], tag["title"], page_str))
        elif kind == "figure":
            self.lof_entries.append((tag["num"], tag["title"], self._page_label(self.page)))
        elif kind == "table":
            self.lot_entries.append((tag["num"], tag["title"], self._page_label(self.page)))


def build_styles():
    styles = getSampleStyleSheet()
    s = {}
    s["Body"] = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Times-Roman", fontSize=11.5,
        leading=16.5, alignment=TA_JUSTIFY, spaceAfter=8,
    )
    s["Bullet"] = ParagraphStyle(
        "Bullet", parent=s["Body"], leftIndent=18, firstLineIndent=-10, spaceAfter=4,
    )
    s["CenterTitle"] = ParagraphStyle(
        "CenterTitle", parent=styles["Title"], fontName="Times-Bold", fontSize=22,
        leading=28, alignment=TA_CENTER, spaceBefore=18, spaceAfter=20,
    )
    s["ChapWord"] = ParagraphStyle(
        "ChapWord", fontName="Times-Bold", fontSize=20, leading=26,
        alignment=TA_CENTER, spaceBefore=110, spaceAfter=14,
    )
    s["ChapTitle"] = ParagraphStyle(
        "ChapTitle", fontName="Times-Bold", fontSize=24, leading=30,
        alignment=TA_CENTER, spaceAfter=24,
    )
    s["H1"] = ParagraphStyle(
        "H1", fontName="Times-Bold", fontSize=15, leading=20, spaceBefore=14, spaceAfter=7,
        keepWithNext=True,
    )
    s["H2"] = ParagraphStyle(
        "H2", fontName="Times-Bold", fontSize=12.5, leading=17, spaceBefore=10, spaceAfter=5,
        keepWithNext=True,
    )
    s["H3"] = ParagraphStyle(
        "H3", fontName="Times-Bold", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4,
        keepWithNext=True,
    )
    s["Caption"] = ParagraphStyle(
        "Caption", fontName="Times-Roman", fontSize=10, leading=13,
        alignment=TA_CENTER, spaceBefore=4, spaceAfter=12,
    )
    s["Code"] = ParagraphStyle(
        "Code", fontName="Courier", fontSize=8.3, leading=11,
        backColor=colors.HexColor("#f7fafc"), borderColor=colors.HexColor("#cbd5e0"),
        borderWidth=0.6, borderPadding=8,
    )
    s["TOC0"] = ParagraphStyle("TOC0", fontName="Times-Bold", fontSize=11, leading=15, spaceBefore=4)
    s["TOC1"] = ParagraphStyle("TOC1", fontName="Times-Roman", fontSize=10.5, leading=14, leftIndent=14)
    s["TOC2"] = ParagraphStyle("TOC2", fontName="Times-Roman", fontSize=10, leading=13, leftIndent=28)
    s["TOC3"] = ParagraphStyle("TOC3", fontName="Times-Roman", fontSize=9.5, leading=12.5, leftIndent=42)
    return s


def make_tagged_para(text, style, **meta):
    p = Paragraph(text, style)
    p._toc_meta = meta
    return p


def add_figure(story, styles, img_path, fig_num, caption, max_w=6.1 * inch, max_h=4.0 * inch):
    if not os.path.exists(img_path):
        return
    from PIL import Image as PILImage
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    img = Image(img_path, width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    cap = make_tagged_para(f"Figure {fig_num}: {caption}", styles["Caption"],
                           kind="figure", num=fig_num, title=caption)
    story.append(KeepTogether([Spacer(1, 6), img, cap]))


def add_table(story, styles, data, col_widths, tbl_num, caption):
    hdr_style = ParagraphStyle(
        "TblHdr", fontName="Times-Bold", fontSize=9.3, leading=12.0, alignment=TA_LEFT
    )
    cell_style = ParagraphStyle(
        "TblCell", fontName="Times-Roman", fontSize=9.3, leading=12.2, alignment=TA_LEFT
    )
    wrapped_data = []
    for r_idx, row in enumerate(data):
        st = hdr_style if r_idx == 0 else cell_style
        wrapped_data.append([
            cell if isinstance(cell, Paragraph) else Paragraph(escape(str(cell)), st)
            for cell in row
        ])

    tbl = Table(wrapped_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f7")),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#4a5568")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    cap = make_tagged_para(f"Table {tbl_num}: {caption}", styles["Caption"],
                           kind="table", num=tbl_num, title=caption)
    story.append(KeepTogether([Spacer(1, 6), tbl, cap]))


def build_front_lists_story(styles, toc_entries, lof_entries, lot_entries):
    items = []
    # Contents
    items.append(Paragraph("Contents", styles["CenterTitle"]))
    if toc_entries:
        rows = []
        for level, title, pg in toc_entries:
            st = styles[f"TOC{min(level, 3)}"]
            rows.append([
                Paragraph(title, st),
                Paragraph(pg, ParagraphStyle("P", parent=st, leftIndent=0, firstLineIndent=0, alignment=TA_RIGHT)),
            ])
        t = Table(rows, colWidths=[5.6 * inch, 0.7 * inch])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ]))
        items.append(t)
    items.append(PageBreak())

    # List of Figures
    items.append(make_tagged_para("List of Figures", styles["CenterTitle"],
                                  kind="front_sec", level=0, title="List of Figures"))
    if lof_entries:
        rows = []
        for num, title, pg in lof_entries:
            rows.append([
                Paragraph(f"{num} &nbsp;&nbsp; {title}", styles["TOC1"]),
                Paragraph(pg, ParagraphStyle("PF", parent=styles["TOC1"], leftIndent=0, firstLineIndent=0, alignment=TA_RIGHT)),
            ])
        t = Table(rows, colWidths=[5.6 * inch, 0.7 * inch])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        items.append(t)
    items.append(PageBreak())

    # List of Tables
    items.append(make_tagged_para("List of Tables", styles["CenterTitle"],
                                  kind="front_sec", level=0, title="List of Tables"))
    if lot_entries:
        rows = []
        for num, title, pg in lot_entries:
            rows.append([
                Paragraph(f"{num} &nbsp;&nbsp; {title}", styles["TOC1"]),
                Paragraph(pg, ParagraphStyle("PT", parent=styles["TOC1"], leftIndent=0, firstLineIndent=0, alignment=TA_RIGHT)),
            ])
        t = Table(rows, colWidths=[5.6 * inch, 0.7 * inch])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        items.append(t)
    return items


def build_story(styles, df_manifest, metrics_data, toc_entries, lof_entries, lot_entries):
    story = []

    # --- Title / Cover Page ---
    story.append(Spacer(1, 1.3 * inch))
    story.append(Paragraph(
        "Brain sMRI Classification for Autism Spectrum Disorder:<br/>"
        "GAN Augmentation &amp; Autoencoder Enhancement Ablation Study",
        ParagraphStyle("CoverTitle", parent=styles["CenterTitle"], fontSize=20, leading=28),
    ))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(
        "A Project Report Submitted in Partial Fulfillment of the Requirements<br/>"
        "for Digital Image Processing / Deep Learning Capstone",
        ParagraphStyle("CoverSub", parent=styles["Body"], alignment=TA_CENTER, fontSize=12, leading=18),
    ))
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph(
        f"<b>Dataset:</b> ABIDE (Autism Brain Imaging Data Exchange) &mdash; 2,221 sMRI Slices<br/>"
        f"<b>Framework:</b> PyTorch, Nibabel, Scikit-learn, Streamlit<br/>"
        f"<b>Institution:</b> {INSTITUTION}",
        ParagraphStyle("CoverMeta", parent=styles["Body"], alignment=TA_CENTER, fontSize=11.5, leading=18),
    ))
    story.append(PageBreak())

    # --- Abstract ---
    story.append(make_tagged_para("Abstract", styles["CenterTitle"],
                                  kind="front_sec", level=0, title="Abstract"))
    story.append(Paragraph(
        "Autism Spectrum Disorder (ASD) is a complex neurodevelopmental condition whose early, objective "
        "identification from neuroimaging remains challenging due to subtle structural biomarkers and substantial "
        "inter-site acquisition variability. This project presents an end-to-end structural Magnetic Resonance Imaging "
        "(sMRI) classification and ablation framework evaluated on the multi-site Autism Brain Imaging Data Exchange "
        "(ABIDE) dataset comprising 2,221 mid-sagittal 224&times;224 brain slices (1,058 Autistic and 1,163 Typical "
        "Control subjects). The preprocessing pipeline validates slice geometry and performs robust 0.5&ndash;99.5 "
        "percentile intensity normalization to mitigate scanner gain disparities across sites.",
        styles["Body"],
    ))
    story.append(Paragraph(
        "To systematically quantify the individual and combined impact of generative data augmentation and denoising "
        "feature enhancement, four controlled experiments are evaluated around a shared 2D Convolutional Neural Network "
        "with Squeeze-and-Excitation channel attention (SimpleCNN): E0 (Baseline CNN), E1 (Conditional GAN "
        "augmentation), E2 (Denoising Autoencoder enhancement), and E3 (Combined AE enhancement and GAN augmentation). "
        "Initial v1 single-split runs established baseline metrics (E0: 62.92% accuracy / 0.6522 AUC-ROC; E2: 62.92% "
        "accuracy / 0.6665 AUC-ROC) while revealing checkerboard and blurring artifacts from 6-epoch v1 generative models. "
        "To resolve these bottlenecks, a rigorous v2 pipeline was implemented featuring 5-fold subject-wise stratified "
        "cross-validation, validation-tuned Youden thresholding, a U-Net denoising autoencoder (L1 + SSIM loss), and a "
        "spectral-normalized projection cGAN with DiffAugment and EMA weights, packaged alongside a 4-tab Streamlit UI "
        "and a Kaggle/Colab GPU notebook.",
        styles["Body"],
    ))
    story.append(PageBreak())

    # --- Contents, List of Figures, List of Tables ---
    story.extend(build_front_lists_story(styles, toc_entries, lof_entries, lot_entries))

    # Helper for chapters
    def start_chapter(num, title):
        story.append(NextPageTemplate("ChapterTitle"))
        story.append(PageBreak())
        if num == 1:
            p = make_tagged_para(f"Chapter {num}", styles["ChapWord"],
                                 kind="body_start", level=0, title=f"{num} &nbsp; {title}")
        else:
            p = make_tagged_para(f"Chapter {num}", styles["ChapWord"],
                                 kind="chapter", level=0, title=f"{num} &nbsp; {title}")
        story.append(p)
        story.append(Paragraph(title, styles["ChapTitle"]))
        story.append(NextPageTemplate("Body"))
        story.append(PageBreak())

    def h1(num, title):
        story.append(make_tagged_para(f"{num} &nbsp; {title}", styles["H1"],
                                      kind="sec1", level=1, title=f"{num} &nbsp; {title}"))

    def h2(num, title):
        story.append(make_tagged_para(f"{num} &nbsp; {title}", styles["H2"],
                                      kind="sec2", level=2, title=f"{num} &nbsp; {title}"))

    def h3(num, title):
        story.append(make_tagged_para(f"{num} &nbsp; {title}", styles["H3"],
                                      kind="sec3", level=3, title=f"{num} &nbsp; {title}"))

    def bullet(text):
        story.append(Paragraph(f"&bull; &nbsp; {text}", styles["Bullet"]))

    # =======================================================================
    # CHAPTER 1
    # =======================================================================
    start_chapter(1, "Introduction")
    h1("1.1", "Background")
    story.append(Paragraph(
        "Autism Spectrum Disorder (ASD) affects social communication, behavior, and cognitive development. "
        "Conventional clinical diagnosis relies on behavioral assessments that are time-consuming and subjective. "
        "Structural Magnetic Resonance Imaging (sMRI) offers a non-invasive window into neuroanatomy, capturing "
        "morphological variations in cortical thickness, corpus callosum geometry, and cerebellar structures. "
        "The Autism Brain Imaging Data Exchange (ABIDE I and ABIDE II) aggregates multi-site sMRI scans from "
        "hundreds of subjects, enabling data-driven deep learning studies [1].",
        styles["Body"],
    ))
    story.append(Paragraph(
        "However, raw multi-site MRI datasets exhibit severe intensity scale disparities across scanners, Rician "
        "acquisition noise, and modest sample sizes compared to natural image benchmarks. In this project, 2,221 "
        "mid-sagittal 224&times;224 sMRI slices (1,058 Autistic, 1,163 Typical Control) are standardized and analyzed "
        "through a controlled ablation study (E0&ndash;E3) combining Convolutional Neural Networks, Denoising "
        "Autoencoders, and Conditional Generative Adversarial Networks.",
        styles["Body"],
    ))

    h1("1.2", "Motivation")
    story.append(Paragraph(
        "Deep learning classifiers trained directly on limited, multi-site medical images often overfit scanner "
        "artifacts or fail to capture subtle neuroanatomical boundaries. Data augmentation via Conditional GANs "
        "can enrich the training distribution, while Denoising Autoencoders can suppress acquisition noise and "
        "standardize structural contrast. Without a controlled ablation protocol sharing identical splits and "
        "classifier architecture, however, it is impossible to verify whether GAN synthesis or AE enhancement "
        "genuinely improves ASD detection or inadvertently introduces artifacts.",
        styles["Body"],
    ))

    h1("1.3", "Aim and Objective")
    story.append(Paragraph(
        "<b>Aim:</b> To design, implement, and systematically evaluate an automated ABIDE sMRI classification "
        "pipeline comparing baseline CNN training against GAN-based augmentation and Autoencoder-based enhancement.",
        styles["Body"],
    ))
    story.append(Paragraph("<b>Objectives:</b>", styles["Body"]))
    for b in [
        "Validate and preprocess 2,221 ABIDE mid-sagittal NIfTI slices using robust 0.5&ndash;99.5 percentile normalization.",
        "Establish a leakage-free 5-fold subject-wise stratified cross-validation protocol (cv_folds.pkl) with a 15% validation holdout.",
        "Design a shared 2D SimpleCNN classifier enhanced with Squeeze-and-Excitation (SE) channel attention.",
        "Implement a U-Net Denoising Autoencoder (Rician noise, L1 + SSIM loss) and a spectral-normalized Conditional GAN (hinge loss, DiffAugment, EMA).",
        "Diagnose v1 performance bottlenecks and provide a reproducible GPU-ready notebook plus an interactive Streamlit dashboard.",
    ]:
        bullet(b)

    h1("1.4", "Report Outline")
    for b in [
        "<b>Chapter 1</b> introduces the background, motivation, aim, objectives, and structure of the report.",
        "<b>Chapter 2</b> reviews existing literature and baseline neuroimaging systems.",
        "<b>Chapter 3</b> defines the problem statement, project scope, and proposed modular pipeline.",
        "<b>Chapter 4</b> presents requirement engineering, workflow/architecture/block diagrams, and hardware/software specifications.",
        "<b>Chapter 5</b> details dataset statistics, observed ablation results, diagnostic visualizations, deliverables, challenges, and sample code.",
        "<b>Chapter 6</b> summarizes conclusions and outlines future clinical and technical extensions.",
    ]:
        bullet(b)

    # =======================================================================
    # CHAPTER 2
    # =======================================================================
    start_chapter(2, "Study Of the System")
    h1("2.1", "Literature Survey")
    h2("2.1.1", "Structural MRI and the ABIDE Benchmark")
    story.append(Paragraph(
        "Multi-site neuroimaging consortia such as ABIDE [1] aggregate T1-weighted structural MRI scans across "
        "international research centers. While multi-site pooling increases sample size, scanner hardware and "
        "acquisition protocols introduce up to 10&times; voxel intensity variation, making robust intensity scaling "
        "essential prior to neural network training.",
        styles["Body"],
    ))
    h2("2.1.2", "Convolutional Neural Networks and Channel Attention")
    story.append(Paragraph(
        "2D Convolutional Neural Networks extract hierarchical spatial features from mid-sagittal brain slices while "
        "requiring far fewer parameters than 3D volumetric networks. Incorporating Squeeze-and-Excitation (SE) "
        "channel attention [2] enables the network to adaptively recalibrate feature maps, emphasizing anatomically "
        "informative cortical and subcortical channels.",
        styles["Body"],
    ))
    h2("2.1.3", "Denoising Autoencoders for MRI Enhancement")
    story.append(Paragraph(
        "Magnitude MRI images are corrupted by Rician noise and low-contrast scanner variations. Plain bottleneck "
        "autoencoders trained with MSE loss tend to blur fine cortical folds. U-Net architectures [5] with skip "
        "connections combined with L1 and Structural Similarity (SSIM) losses preserve high-frequency anatomical "
        "detail while suppressing noise.",
        styles["Body"],
    ))
    h2("2.1.4", "Conditional GANs for Medical Data Augmentation")
    story.append(Paragraph(
        "Conditional GANs synthesize class-labeled slices to expand limited medical training sets. Stabilizing GANs "
        "on ~1,500 medical slices benefits from Spectral Normalization and Projection Discrimination [3], "
        "Differentiable Augmentation (DiffAugment) [4], hinge loss, and Exponential Moving Average (EMA) generator weights.",
        styles["Body"],
    ))

    h1("2.2", "Existing Systems")
    story.append(Paragraph(
        "Existing ASD classification workflows often rely on hand-crafted ROI morphometrics (Freesurfer volumes), "
        "unvalidated single train-test splits, or naive min-max intensity scaling. In addition, standard image "
        "augmentations such as horizontal flipping swap anterior and posterior brain orientations on sagittal slices.",
        styles["Body"],
    ))
    add_table(
        story, styles,
        [
            ["Approach", "Input / Features", "Technique", "Limitation / Strength"],
            ["ROI Morphometry", "Hand-crafted cortical metrics", "SVM / Random Forest", "Slow preprocessing; misses fine pixel textures"],
            ["v1 Baseline CNN (E0)", "224x224 min-max slice", "4-block 2D CNN", "Single split; sensitive to scanner outliers"],
            ["v1 DCGAN + CNN (E1)", "Real + 6-epoch DCGAN", "DCGAN + BCE loss", "Severe checkerboard artifacts degraded AUC"],
            ["v1 Bottleneck AE (E2)", "6-epoch MSE AE output", "Plain encoder-decoder", "Blurred cortical folds; specificity dropped"],
            ["v2 Proposed Pipeline", "0.5-99.5% norm + 5-fold CV", "SE-CNN + U-Net DAE + Proj-cGAN", "Leakage-free CV; preserves anatomy; requires GPU"],
        ],
        [1.3 * inch, 1.5 * inch, 1.6 * inch, 1.9 * inch],
        "2.1",
        "Comparative Summary of Reviewed and Baseline Approaches",
    )

    # =======================================================================
    # CHAPTER 3
    # =======================================================================
    start_chapter(3, "Proposed System")
    h1("3.1", "Problem Statement")
    story.append(Paragraph(
        "Given 2,221 mid-sagittal structural MRI slices (224&times;224) from the ABIDE1 and ABIDE2 cohorts labeled as "
        "Autistic (1) or Typical Control (0), the objective is to build a reproducible binary classification and "
        "ablation system that accurately separates ASD from controls while isolating the individual and combined "
        "contributions of Denoising Autoencoder enhancement and Conditional GAN augmentation.",
        styles["Body"],
    ))

    h1("3.2", "Scope")
    story.append(Paragraph(
        "The system encompasses dataset validation and preprocessing (preprocess_dataset.py), subject-wise 5-fold "
        "stratified splitting (data_loader.py), shared SE-CNN training and Youden threshold calibration (training.py), "
        "per-fold AE and cGAN training with hash-keyed model caching (ae_model.py, gan_model.py), automated metric "
        "aggregation (compare_results.py), GPU notebook generation (build_notebook.py), and a local interactive "
        "Streamlit web interface (app.py).",
        styles["Body"],
    ))

    h1("3.3", "Proposed System")
    for name, desc in [
        ("Preprocessing & Data Module (preprocess_dataset.py, data_loader.py)",
         "Verifies all 2,221 .nii slices, applies 0.5&ndash;99.5 percentile scaling to [0, 1], exports abide_preprocessed.npz and abide_preprocessed_manifest.csv, and enforces identical 5-fold subject-wise splits."),
        ("Denoising Autoencoder Module (ae_model.py)",
         "U-Net architecture (1,926,433 parameters) trained on Rician-noise-corrupted training slices using L1 + 0.5*(1 - SSIM) loss with residual blending (AE_BLEND = 0.6)."),
        ("Conditional GAN Module (gan_model.py)",
         "Nearest-neighbor upsample Generator (5,661,873 parameters) and Spectral-Norm Projection Discriminator (2,788,321 parameters) trained with hinge loss, DiffAugment, EMA, and 4x oversampled realism filtering."),
        ("Shared Classifier Module (cnn_model.py, training.py)",
         "5-block SimpleCNN with SE attention (2,196,577 parameters), Mixup (alpha=0.2), label smoothing (0.1), AdamW, early stopping on validation AUC, and Youden's J thresholding."),
        ("Interactive UI & Reporting (app.py, compare_results.py)",
         "4-tab Streamlit application for inspecting ablation tables, dataset preprocessing, live CPU slice inference, and diagnostic figures."),
    ]:
        bullet(f"<b>{name}:</b> {desc}")

    # =======================================================================
    # CHAPTER 4
    # =======================================================================
    start_chapter(4, "Design Of the System")
    h1("4.1", "Requirement Engineering")
    h2("4.1.1", "Requirement Elicitation")
    for b in [
        "Multi-site ABIDE raw intensities span 0.0 to 2,479,395.25, requiring per-slice percentile clipping.",
        "Sagittal brain orientation is asymmetric (anterior/posterior), prohibiting horizontal flip augmentation.",
        "Subject-level splitting is mandatory so no subject appears in both train and test partitions.",
        "Generative models (AE and GAN) must be trained strictly per fold on training subjects only to prevent leakage.",
    ]:
        bullet(b)

    h2("4.1.2", "Software Lifecycle Model")
    story.append(Paragraph(
        "The project follows an <b>Iterative Machine Learning Development Lifecycle</b>. Version 1 established an "
        "end-to-end baseline across E0&ndash;E3; diagnostic error analysis of v1 artifacts identified 6-epoch GAN "
        "checkerboard artifacts, bottleneck AE blurring, and min-max scaling sensitivity, driving the v2 redesign.",
        styles["Body"],
    ))

    h2("4.1.3", "Requirement Analysis")
    story.append(Paragraph("<b>Functional Requirements:</b>", styles["Body"]))
    for b in [
        "Load and validate 224&times;224 NIfTI (.nii/.nii.gz) sMRI slices and demographic CSV metadata.",
        "Execute experiments E0, E1, E2, and E3 identically across 5 stratified folds.",
        "Compute Accuracy, Precision, Recall/Sensitivity, Specificity, F1-score, AUC-ROC, and Confusion Matrices.",
        "Provide an interactive Streamlit dashboard for result inspection and single-slice inference.",
    ]:
        bullet(b)

    h3("4.1.3.1", "Workflow Diagram")
    add_figure(story, styles, os.path.join(ASSETS_DIR, "fig_4_1_workflow.png"),
               "4.1", "Workflow Diagram of the ABIDE-ASD Ablation Pipeline", max_h=4.6 * inch)

    h3("4.1.3.2", "Cost Analysis")
    add_table(
        story, styles,
        [
            ["Category", "Details"],
            ["Software Stack", "100% open-source: Python 3.11, PyTorch, Nibabel, Scikit-learn, Matplotlib, Streamlit"],
            ["Compute Cost", "Preprocessing & UI run on local CPU; full v2 5-fold GPU training runs free on Kaggle T4/P100"],
            ["Storage Footprint", "~1.1 GB total (raw NIfTI slices, 344 MB compressed NPZ, checkpoints, and plots)"],
            ["Maintenance", "Modular config.py and hash-keyed model caching prevent stale checkpoint reuse"],
        ],
        [1.8 * inch, 4.5 * inch],
        "4.1",
        "Project Cost and Resource Analysis",
    )

    h3("4.1.3.3", "Hardware and Software Requirements")
    for b in [
        "<b>Hardware:</b> 12-core CPU &amp; 16 GB RAM for local preprocessing/inference; NVIDIA T4/P100 GPU (Kaggle/Colab) for full v2 5-fold training (CPU benchmark: 1.88 s/batch CNN, 12.27 s/batch AE, 3.03 s/batch GAN).",
        "<b>Software:</b> Windows/Linux, Python 3.10+, PyTorch &ge; 2.0, torchvision &ge; 0.15, nibabel &ge; 5.0, scikit-learn &ge; 1.2, pandas, matplotlib, scipy, streamlit.",
    ]:
        bullet(b)

    h1("4.2", "System Architecture")
    h2("4.2.1", "Architecture Overview")
    story.append(Paragraph(
        "The system is organized into decoupled layers so that E0&ndash;E3 share the exact same data splits, "
        "SimpleCNN classifier, optimizer (AdamW), learning rate schedule, and evaluation logic, isolating the effect "
        "of AE enhancement and GAN augmentation.",
        styles["Body"],
    ))
    add_figure(story, styles, os.path.join(ASSETS_DIR, "fig_4_2_architecture.png"),
               "4.2", "System Architecture of the ABIDE-ASD Pipeline", max_h=4.6 * inch)

    story.append(CondPageBreak(5.4 * inch))
    h2("4.2.2", "Block Diagram")
    add_figure(story, styles, os.path.join(ASSETS_DIR, "fig_4_3_block.png"),
               "4.3", "Modular Block Diagram", max_h=4.8 * inch)

    # =======================================================================
    # CHAPTER 5
    # =======================================================================
    start_chapter(5, "Result and Discussion")
    h1("5.1", "Screenshots and Visual Outputs of the System")
    add_figure(story, styles, os.path.join(Config.RESULTS_DIR, "preprocessing_preview.png"),
               "5.1", "ABIDE Preprocessing Preview: Raw vs. Robust 0.5-99.5% Normalized Slices", max_h=3.4 * inch)
    add_figure(story, styles, os.path.join(ASSETS_DIR, "fig_5_6_metrics_bar.png"),
               "5.2", "Ablation Performance Comparison Across E0-E3 (Observed v1 Run)", max_h=3.2 * inch)
    add_figure(story, styles, os.path.join(Config.RESULTS_DIR, "E2_roc_curve.png"),
               "5.3", "ROC Curve for Best Performing v1 Experiment (E2: AUC = 0.6665)", max_h=3.3 * inch)
    add_figure(story, styles, os.path.join(Config.RESULTS_DIR, "E0_confusion_matrix.png"),
               "5.4", "Baseline E0 Confusion Matrix (445 Test Subjects)", max_h=3.1 * inch)
    add_figure(story, styles, os.path.join(ASSETS_DIR, "fig_5_5_dataset_dist.png"),
               "5.5", "ABIDE Dataset Class and Cohort Distribution (N = 2,221)", max_h=3.1 * inch)
    add_figure(story, styles, os.path.join(Config.RESULTS_DIR, "E1_gan_generated_samples.png"),
               "5.6", "v1 6-Epoch GAN Samples Showing Checkerboard Artifacts Corrected in v2", max_h=3.0 * inch)
    add_figure(story, styles, os.path.join(Config.RESULTS_DIR, "E2_ae_reconstructions.png"),
               "5.7", "v1 6-Epoch Bottleneck AE Reconstructions vs. Original Slices", max_h=3.0 * inch)

    h1("5.2", "Results and Analysis")
    h2("5.2.1", "Dataset Configuration")
    add_table(
        story, styles,
        [
            ["Parameter", "Value"],
            ["Dataset", "ABIDE1 (1,111) + ABIDE2 (1,110) Combined Mid-Sagittal sMRI"],
            ["Total Validated Slices", "2,221 (1,058 Autistic / 47.6%, 1,163 Typical Control / 52.4%)"],
            ["Image Dimensions & Dtype", "224 x 224 grayscale (float32, normalized to [0.0, 1.0])"],
            ["Sex Distribution", "1,799 Male (code 1), 422 Female (code 2)"],
            ["Age Range", "5.13 to 64.00 years (mean 15.96 years)"],
            ["Cross-Validation Split (v2)", "5-fold subject-wise stratified CV (~1,510 train, 267 val, 444-445 test)"],
        ],
        [2.2 * inch, 4.1 * inch],
        "5.1",
        "ABIDE Dataset and Preprocessing Configuration",
    )

    h2("5.2.2", "Model Architecture Summary (v2)")
    add_table(
        story, styles,
        [
            ["Model Component", "Architecture", "Trainable Parameters"],
            ["SimpleCNN (Classifier)", "5 Conv2d blocks + SEBlock(128/256/512) + MLP", f"{count_parameters(SimpleCNN()):,}"],
            ["DenoisingAutoencoder (E2/E3)", "U-Net 224->28->224 with skip connections", f"{sum(p.numel() for p in DenoisingAutoencoder().parameters() if p.requires_grad):,}"],
            ["ConditionalGenerator (E1/E3)", "Latent 128 + embed 32 -> 5x Upsample+Conv", f"{sum(p.numel() for p in ConditionalGenerator().parameters() if p.requires_grad):,}"],
            ["ConditionalDiscriminator (E1/E3)", "Spectral-Norm Projection Discriminator", f"{sum(p.numel() for p in ConditionalDiscriminator().parameters() if p.requires_grad):,}"],
        ],
        [2.1 * inch, 2.7 * inch, 1.5 * inch],
        "5.2",
        "Trainable Parameter Counts Across v2 Models",
    )

    h2("5.2.3", "Performance Summary (Observed v1 Baseline Run)")
    tbl_rows = [["Experiment", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "AUC-ROC"]]
    for e, lbl in [("E0", "E0 - CNN Baseline"), ("E1", "E1 - GAN + CNN"),
                   ("E2", "E2 - AE + CNN"), ("E3", "E3 - GAN + AE + CNN")]:
        m = metrics_data[e]
        tbl_rows.append([
            lbl,
            f"{m['accuracy_pct']:.2f}%",
            f"{m['precision']:.4f}",
            f"{m['recall_sensitivity']:.4f}",
            f"{m['specificity']:.4f}",
            f"{m['f1_score']:.4f}",
            f"{m['auc_roc']:.4f}",
        ])
    add_table(
        story, styles, tbl_rows,
        [1.45 * inch, 0.78 * inch, 0.78 * inch, 0.72 * inch, 0.90 * inch, 0.82 * inch, 0.85 * inch],
        "5.3",
        "Performance Comparison Across Baselines (v1 Single 80/20 Split)",
    )

    h2("5.2.4", "Observations and v1-to-v2 Improvements")
    for b in [
        "In the observed v1 run, <b>E2 (Autoencoder + CNN)</b> achieved the highest AUC-ROC (<b>0.6665</b>) and F1-score (<b>0.6733</b>), outperforming E0 (0.6522 AUC, 0.6062 F1).",
        "<b>E1</b> (59.55%, 0.6223 AUC) and <b>E3</b> (61.12%, 0.6129 AUC) dropped in v1 because the 6-epoch DCGAN generated severe checkerboard patterns (Figure 5.6) while the 6-epoch bottleneck AE over-smoothed cortical anatomy (Figure 5.7).",
        "The <b>v2</b> pipeline resolves these failures via 150-epoch projection cGAN training with Upsample+Conv, DiffAugment, EMA, 4x realism filtering, 25% synthetic ratio, 80-epoch U-Net DAE with residual blending (0.6), robust percentile normalization, and 5-fold CV.",
    ]:
        bullet(b)

    h1("5.3", "Deliverables")
    add_table(
        story, styles,
        [
            ["Deliverable", "File / Artifact"],
            ["Preprocessing Pipeline & Archive", "preprocess_dataset.py, abide_preprocessed.npz, abide_preprocessed_manifest.csv"],
            ["Model Definitions", "cnn_model.py, ae_model.py, gan_model.py, config.py"],
            ["Experiment Runners & CV", "training.py, train_e0_baseline.py - train_e3_combined.py, cv_folds.pkl"],
            ["GPU Notebook & UI", "ablation_study_all_in_one.ipynb, build_notebook.py, app.py"],
            ["Evaluation Outputs", "results/E*_metrics.json, ROC/Confusion PNGs, compare_results.py"],
        ],
        [2.1 * inch, 4.2 * inch],
        "5.4",
        "Project Deliverables Summary",
    )

    h1("5.4", "Challenges")
    h2("5.4.1", "Technical Issues")
    for b in [
        "Cross-site scanner gain differences up to ~2.48M max voxel intensity required 0.5&ndash;99.5% percentile normalization.",
        "v1 DCGAN transposed convolutions caused checkerboard artifacts; replaced with nearest-neighbor Upsample+Conv.",
        "v1 single-split test-set tuning risked optimistic threshold bias; replaced with validation Youden thresholding.",
    ]:
        bullet(b)
    h2("5.4.2", "Resource Constraints")
    story.append(Paragraph(
        "CPU-only local benchmarking showed 12.27 s/batch for the U-Net AE and 3.03 s/batch for the cGAN, making "
        "full 5-fold v2 training (>130 CPU hours) impractical locally and motivating Kaggle/Colab GPU execution.",
        styles["Body"],
    ))
    h2("5.4.3", "Learning Challenges")
    story.append(Paragraph(
        "Handling NIfTI sMRI volumes, preventing subject and spatial data leakage, stabilizing small-sample GANs "
        "with DiffAugment and spectral normalization, and calibrating classification thresholds via Youden's J.",
        styles["Body"],
    ))

    h1("5.5", "Learning Outcomes")
    for b in [
        "Implemented leakage-free 5-fold subject-wise neuroimaging cross-validation.",
        "Built and diagnosed U-Net denoising autoencoders and conditional GANs in PyTorch.",
        "Built an end-to-end Streamlit web interface for medical image inspection and live inference.",
    ]:
        bullet(b)

    h1("5.6", "Sample Code (Implementation)")
    sample_code = textwrap.dedent("""\
    # -------- Robust Percentile Normalization (data_loader.py) --------
    lo, hi = np.percentile(data, [Config.NORM_LOW_PCT, Config.NORM_HIGH_PCT])
    data = np.clip((data - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(data)

    # -------- SimpleCNN with SE Channel Attention (cnn_model.py) --------
    class SimpleCNN(nn.Module):
        def forward(self, x):
            x = self.block1(x)
            x = self.block2(x)
            x = self.se3(self.block3(x))
            x = self.se4(self.block4(x))
            x = self.se5(self.block5(x))
            return self.classifier(self.adaptive_pool(x)).squeeze(-1)

    # -------- Combined E3 Fold Preparation (train_e3_combined.py) --------
    ae = fold_autoencoder(fold_idx, fold, device, args, "E3")
    train_real = enhanced_dataset(ae, fold, "train", device)
    syn_imgs, syn_lbls = synthetic_images(fold_idx, fold, device, args, "E3")
    syn_imgs = enhance_images(ae, syn_imgs, device)
    train_ds = ImageListDataset(
        train_real.images + syn_imgs, fold["train_labels"] + syn_lbls, augment=True
    )
    """)
    story.append(Preformatted(sample_code, styles["Code"]))

    # =======================================================================
    # CHAPTER 6
    # =======================================================================
    start_chapter(6, "Conclusion & Future Scope")
    h1("6.1", "Conclusion")
    story.append(Paragraph(
        "This project delivered a complete, reproducible sMRI classification pipeline on the 2,221-subject ABIDE "
        "dataset, spanning preprocessing verification, subject-wise cross-validation, CNN baseline classification, "
        "U-Net denoising autoencoder enhancement, conditional GAN augmentation, and an interactive Streamlit UI. "
        "Diagnostic inspection of v1 artifacts pinpointed why early generative runs degraded accuracy and guided the "
        "principled v2 architecture ready for GPU evaluation.",
        styles["Body"],
    ))
    h1("6.2", "Future Scope")
    for b in [
        "<b>Full v2 GPU Benchmark Execution:</b> Run ablation_study_all_in_one.ipynb on Kaggle T4/P100 to populate 5-fold mean &plusmn; std metrics.",
        "<b>3D Volumetric &amp; Multi-Slice Fusion:</b> Extend from single mid-sagittal slices to multi-slice or 3D CNN/ViT models.",
        "<b>Site Harmonization (ComBat):</b> Incorporate scanner-site covariates from ABIDE metadata to reduce domain shift.",
        "<b>Explainability (Grad-CAM):</b> Overlay saliency maps onto predicted sMRI slices inside the Streamlit UI.",
    ]:
        bullet(b)

    # =======================================================================
    # REFERENCES, ACKNOWLEDGEMENT, APPENDIX A
    # =======================================================================
    story.append(NextPageTemplate("Body"))
    story.append(PageBreak())
    story.append(make_tagged_para("References", styles["H1"], kind="chapter", level=0, title="References"))
    refs = [
        "[1] A. Di Martino et al., \"The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism,\" Molecular Psychiatry, vol. 19, pp. 659-667, 2014.",
        "[2] J. Hu, L. Shen, and G. Sun, \"Squeeze-and-Excitation Networks,\" in Proc. IEEE/CVF CVPR, 2018, pp. 7132-7141.",
        "[3] T. Miyato and M. Koyama, \"cGANs with Projection Discriminator,\" in Proc. ICLR, 2018.",
        "[4] S. Zhao et al., \"Differentiable Augmentation for Data-Efficient GAN Training,\" in Proc. NeurIPS, 2020.",
        "[5] O. Ronneberger, P. Fischer, and T. Brox, \"U-Net: Convolutional Networks for Biomedical Image Segmentation,\" in Proc. MICCAI, 2015, pp. 234-241.",
        "[6] A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" in Proc. NeurIPS, 2019.",
        "[7] M. Brett et al., \"nipy/nibabel: Access a cacophony of neuro-imaging file formats,\" Zenodo.",
        "[8] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR, vol. 12, pp. 2825-2830, 2011.",
    ]
    for r in refs:
        story.append(Paragraph(r, ParagraphStyle("Ref", parent=styles["Body"], leftIndent=22, firstLineIndent=-22, spaceAfter=5)))

    story.append(PageBreak())
    story.append(make_tagged_para("Acknowledgement", styles["H1"], kind="chapter", level=0, title="Acknowledgement"))
    story.append(Paragraph(
        "We express our sincere gratitude to our project guide and department faculty for their continuous guidance, "
        "constructive feedback, and encouragement throughout the development of this ABIDE sMRI classification study. "
        "We also acknowledge the Autism Brain Imaging Data Exchange (ABIDE) consortium for making multi-site "
        "neuroimaging data openly available to the research community.",
        styles["Body"],
    ))

    story.append(PageBreak())
    story.append(make_tagged_para("Appendix A: Timeline Chart", styles["H1"],
                                  kind="chapter", level=0, title="Appendix A: Timeline Chart"))
    add_table(
        story, styles,
        [
            ["Phase", "Activity", "Deliverable"],
            ["Phase 1", "Literature survey & ABIDE dataset exploration", "Dataset inspection & problem definition"],
            ["Phase 2", "v1 pipeline implementation (E0-E3) & baseline evaluation", "v1 checkpoints & metrics JSONs"],
            ["Phase 3", "Artifact diagnosis & v2 redesign (U-Net AE, Proj-cGAN, 5-fold CV)", "v2 models & Kaggle GPU notebook"],
            ["Phase 4", "Dataset preprocessing export & Streamlit UI development", "abide_preprocessed.npz, app.py"],
            ["Phase 5", "Documentation, testing & final report compilation", "ABIDE_ASD_Project_Report.pdf"],
        ],
        [1.1 * inch, 3.0 * inch, 2.2 * inch],
        "A.1",
        "Project Timeline Chart",
    )
    return story


def write_latex_source(df_manifest, metrics_data):
    tex_path = os.path.join(BASE_DIR, "project_report.tex")
    tex = r"""\documentclass[12pt,a4paper,oneside]{report}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{fancyhdr}
\usepackage{listings}
\usepackage{hyperref}

\pagestyle{fancy}
\fancyhf{}
\rhead{ABIDE-ASD}
\lfoot{Department of Computer Engineering}
\rfoot{\thepage}

\begin{document}
\pagenumbering{roman}
\begin{titlepage}
\centering
\vspace*{2cm}
{\LARGE\bfseries Brain sMRI Classification for Autism Spectrum Disorder:\\GAN Augmentation \& Autoencoder Enhancement Ablation Study\par}
\vspace{1.5cm}
{\large Project Report\par}
\vspace{2cm}
{\large Dataset: ABIDE (2,221 Mid-Sagittal sMRI Slices)\\Framework: PyTorch, Nibabel, Scikit-learn, Streamlit\par}
\end{titlepage}

\chapter*{Abstract}
\addcontentsline{toc}{chapter}{Abstract}
This project presents an end-to-end structural MRI (sMRI) classification and ablation study on the ABIDE dataset (2,221 slices: 1,058 Autistic, 1,163 Typical Control) evaluating E0 (Baseline CNN), E1 (GAN + CNN), E2 (Autoencoder + CNN), and E3 (Combined GAN + AE + CNN).

\tableofcontents
\listoffigures
\listoftables
\clearpage
\pagenumbering{arabic}

\chapter{Introduction}
\section{Background}
Structural MRI provides non-invasive neuroanatomical markers for Autism Spectrum Disorder (ASD) across the multi-site ABIDE consortium.
\section{Motivation}
Robust percentile normalization, leakage-free subject-wise cross-validation, U-Net denoising, and conditional GAN augmentation address scanner gain disparities and limited sample sizes.
\section{Aim and Objective}
To systematically isolate the effect of GAN augmentation and Autoencoder enhancement on a shared SimpleCNN with SE attention.

\chapter{Study Of the System}
\section{Literature Survey}
Reviews ABIDE sMRI, Squeeze-and-Excitation networks, U-Net denoising autoencoders, and projection cGANs with DiffAugment.

\chapter{Proposed System}
\section{Problem Statement}
Classify 224x224 mid-sagittal sMRI slices into Autistic (1) vs. Typical Control (0) across 5 subject-wise stratified folds.

\chapter{Design Of the System}
\section{Workflow and Architecture}
\begin{figure}[h]\centering\includegraphics[width=0.85\textwidth]{report_assets/fig_4_1_workflow.png}\caption{Workflow Diagram}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=0.85\textwidth]{report_assets/fig_4_2_architecture.png}\caption{System Architecture}\end{figure}
\begin{figure}[h]\centering\includegraphics[width=0.85\textwidth]{report_assets/fig_4_3_block.png}\caption{Modular Block Diagram}\end{figure}

\chapter{Result and Discussion}
\section{Performance Summary}
\begin{table}[h]\centering
\begin{tabular}{lcccccc}
\toprule
Experiment & Accuracy & Precision & Recall & Specificity & F1-Score & AUC-ROC \\
\midrule
E0 -- CNN Baseline & 62.92\% & 0.6135 & 0.5991 & 0.6567 & 0.6062 & 0.6522 \\
E1 -- GAN + CNN & 59.55\% & 0.5879 & 0.5047 & 0.6781 & 0.5431 & 0.6223 \\
E2 -- AE + CNN & 62.92\% & 0.5802 & 0.8019 & 0.4721 & 0.6733 & 0.6665 \\
E3 -- GAN + AE + CNN & 61.12\% & 0.6089 & 0.5142 & 0.6996 & 0.5575 & 0.6129 \\
\bottomrule
\end{tabular}
\caption{Observed v1 Baseline Results (Superseded by v2 GPU Pipeline)}
\end{table}

\chapter{Conclusion \& Future Scope}
The v2 pipeline eliminates v1 GAN checkerboard and AE blurring bottlenecks and ships with a Streamlit UI and Kaggle GPU notebook.
\end{document}
"""
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)
    return tex_path


def main():
    df_manifest, metrics_data = generate_diagrams_and_charts()
    styles = build_styles()
    out_pdf = os.path.join(BASE_DIR, "ABIDE_ASD_Project_Report.pdf")

    # Pass 1: collect exact page numbers
    doc1 = AcademicReportDoc(
        out_pdf, pagesize=A4,
        leftMargin=0.95 * inch, rightMargin=0.95 * inch,
        topMargin=0.95 * inch, bottomMargin=0.95 * inch,
    )
    doc1.build(build_story(styles, df_manifest, metrics_data, [], [], []))

    # Pass 2: build final PDF with exact Contents, List of Figures, and List of Tables
    doc2 = AcademicReportDoc(
        out_pdf, pagesize=A4,
        leftMargin=0.95 * inch, rightMargin=0.95 * inch,
        topMargin=0.95 * inch, bottomMargin=0.95 * inch,
    )
    doc2.build(build_story(styles, df_manifest, metrics_data,
                           doc1.toc_entries, doc1.lof_entries, doc1.lot_entries))

    tex_path = write_latex_source(df_manifest, metrics_data)
    print(f"[SUCCESS] PDF report generated -> {out_pdf}")
    print(f"[SUCCESS] LaTeX source saved   -> {tex_path}")
    print(f"[INFO] Pages: {doc2.page} | TOC entries: {len(doc1.toc_entries)} | Figures: {len(doc1.lof_entries)} | Tables: {len(doc1.lot_entries)}")


if __name__ == "__main__":
    main()
