"""Builds the final E0-E3 ablation table (format from the assignment) from results/E*_metrics.json."""
import os
import sys
import json
from config import Config

EXPERIMENTS = [
    ("E0", "E0 – CNN baseline"),
    ("E1", "E1 – GAN + CNN"),
    ("E2", "E2 – AE + CNN"),
    ("E3", "E3 – GAN + AE + CNN"),
]
COLUMNS = [
    ("accuracy", "Accuracy (%) ↑", 100, 1),
    ("precision", "Precision ↑", 1, 2),
    ("recall_sensitivity", "Recall/Sensitivity ↑", 1, 2),
    ("specificity", "Specificity ↑", 1, 2),
    ("f1_score", "F1-score ↑", 1, 2),
    ("auc_roc", "AUC-ROC ↑", 1, 2),
]


def build_table(results_dir=Config.RESULTS_DIR, with_std=True):
    rows = []
    for exp_id, label in EXPERIMENTS:
        path = os.path.join(results_dir, f"{exp_id}_metrics.json")
        if not os.path.exists(path):
            rows.append([label] + ["—"] * len(COLUMNS))
            continue
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        cells = [label]
        for key, _, scale, digits in COLUMNS:
            cell = f"{m[key] * scale:.{digits}f}"
            if with_std and "std" in m:
                cell += f" ± {m['std'][key] * scale:.{digits}f}"
            cells.append(cell)
        rows.append(cells)

    header = ["Experiment"] + [c[1] for c in COLUMNS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines), header, rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # arrows / ± on the Windows console
    md, header, rows = build_table()
    print(md)
    with open(os.path.join(Config.RESULTS_DIR, "ablation_table.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n\nValues are mean ± std over subject-wise cross-validation folds.\n")
    with open(os.path.join(Config.RESULTS_DIR, "ablation_table.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        f.write("\n".join(",".join(f'"{c}"' for c in r) for r in rows) + "\n")
    print(f"\n[INFO] Saved results/ablation_table.md and results/ablation_table.csv")
