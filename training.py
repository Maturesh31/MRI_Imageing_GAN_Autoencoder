"""
Shared CNN training and cross-validation protocol for E0-E3.

Every experiment uses the same folds, the same SimpleCNN, the same optimizer and
schedule; experiments differ only in how each fold's train/val/test datasets are
built (raw, GAN-augmented, AE-enhanced, or both).

Per fold:
  1. Train on the fold's training subjects (+ synthetic slices for E1/E3).
  2. Early-stop and pick the best checkpoint on the validation subjects (val AUC).
  3. Choose the decision threshold on the validation subjects (Youden's J).
  4. Evaluate once on the held-out test subjects with that threshold.
Results are reported as mean +/- std over folds, plus pooled out-of-fold plots.
"""
import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score

from config import Config
from cnn_model import SimpleCNN
from data_loader import get_cv_folds, make_loader
from metrics import compute_all_metrics, youden_threshold, aggregate_metrics, print_metrics_table, print_cv_summary, METRIC_KEYS
from utils import set_seed, save_metrics, plot_training_curves, plot_confusion_matrix, plot_roc_curve


def add_common_args(parser):
    parser.add_argument("--epochs", type=int, default=Config.CNN_EPOCHS, help="Max CNN training epochs")
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=Config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--wd", type=float, default=Config.WEIGHT_DECAY, help="Weight decay")
    parser.add_argument("--patience", type=int, default=Config.PATIENCE, help="Early-stopping patience (epochs)")
    parser.add_argument("--folds", type=int, default=Config.N_FOLDS,
                        help="Run only the first N folds (for quick checks); final results should use all folds")
    return parser


def train_epoch(model, dataloader, criterion, optimizer, device,
                label_smooth=Config.LABEL_SMOOTHING, mixup_prob=Config.MIXUP_PROB, mixup_alpha=Config.MIXUP_ALPHA):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pos_smooth = 1.0 - label_smooth / 2.0
    neg_smooth = label_smooth / 2.0

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        labels_smooth = labels * pos_smooth + (1.0 - labels) * neg_smooth

        optimizer.zero_grad()
        if np.random.rand() < mixup_prob:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            idx = torch.randperm(inputs.size(0), device=device)
            logits = model(lam * inputs + (1.0 - lam) * inputs[idx])
            loss = lam * criterion(logits, labels_smooth) + (1.0 - lam) * criterion(logits, labels_smooth[idx])
        else:
            logits = model(inputs)
            loss = criterion(logits, labels_smooth)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += ((torch.sigmoid(logits) >= 0.5).float() == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            running_loss += criterion(logits, labels).item() * inputs.size(0)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    eval_acc = float(np.mean((all_probs >= 0.5).astype(int) == all_labels))
    try:
        eval_auc = float(roc_auc_score(all_labels, all_probs))
    except ValueError:
        eval_auc = 0.5
    return running_loss / len(all_labels), eval_acc, eval_auc, all_labels, all_probs


def train_cnn(train_ds, val_ds, args, checkpoint_path, device):
    """Train SimpleCNN with early stopping on validation AUC; returns best model and history."""
    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(val_ds, batch_size=args.batch_size)

    model = SimpleCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-6)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_auc, patience_counter, best_epoch = -1.0, 0, 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_auc > best_auc:
            best_auc, best_epoch, patience_counter = val_auc, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
            marker = " [BEST]"
        else:
            patience_counter += 1
            marker = ""

        print(f"  Epoch [{epoch:02d}/{args.epochs:02d}] ({time.time() - t0:.1f}s) - "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.1f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:.1f}%, AUC: {val_auc:.4f}{marker}")

        if patience_counter >= args.patience:
            print(f"  [INFO] Early stopping: no val AUC gain for {args.patience} epochs.")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    history.update({"best_epoch": best_epoch, "best_val_auc": best_auc, "epochs_run": epoch})
    return model, history


def run_cross_validation(exp_id, exp_name, prepare_fold, args):
    """
    exp_id: short id used for file names ("E0").
    prepare_fold(fold_idx, fold, device) -> (train_ds, val_ds, test_ds, info_dict)
    """
    set_seed(Config.SEED)
    device = Config.DEVICE
    folds = get_cv_folds()
    n_run = min(args.folds, len(folds))
    out_dir = os.path.join(Config.RESULTS_DIR, exp_id)
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"  {exp_id}: {exp_name} | {n_run}/{len(folds)} folds | device: {device}")
    print("=" * 70)

    fold_results, pooled_true, pooled_prob, pooled_pred = [], [], [], []
    criterion = nn.BCEWithLogitsLoss()
    start = time.time()

    for k in range(n_run):
        print(f"\n---------- {exp_id} | Fold {k + 1}/{n_run} ----------")
        set_seed(Config.SEED + k)
        train_ds, val_ds, test_ds, info = prepare_fold(k, folds[k], device)
        print(f"[INFO] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

        model, history = train_cnn(train_ds, val_ds, args, os.path.join(out_dir, f"fold{k}_best_model.pth"), device)

        _, _, _, val_true, val_prob = evaluate(model, make_loader(val_ds, args.batch_size), criterion, device)
        threshold = youden_threshold(val_true, val_prob)
        _, _, _, y_true, y_prob = evaluate(model, make_loader(test_ds, args.batch_size), criterion, device)
        metrics = compute_all_metrics(y_true, y_prob, threshold=threshold)
        metrics.update({"fold": k, "best_epoch": history["best_epoch"], "epochs_run": history["epochs_run"],
                        "best_val_auc": round(history["best_val_auc"], 4), **info})
        print_metrics_table(f"{exp_id} fold {k}", metrics)
        fold_results.append(metrics)

        pooled_true.append(y_true)
        pooled_prob.append(y_prob)
        pooled_pred.append((y_prob >= threshold).astype(int))
        if k == 0:
            plot_training_curves(history["train_loss"], history["val_loss"], history["train_acc"],
                                 history["val_acc"], os.path.join(Config.RESULTS_DIR, f"{exp_id}_training_curves.png"))

    summary = aggregate_metrics(fold_results)
    print_cv_summary(f"{exp_id} - {exp_name}", summary, n_run)

    y_true = np.concatenate(pooled_true)
    y_prob = np.concatenate(pooled_prob)
    y_pred = np.concatenate(pooled_pred)
    try:
        pooled_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        pooled_auc = 0.5
    plot_confusion_matrix(y_true, y_pred, os.path.join(Config.RESULTS_DIR, f"{exp_id}_confusion_matrix.png"))
    plot_roc_curve(y_true, y_prob, pooled_auc, os.path.join(Config.RESULTS_DIR, f"{exp_id}_roc_curve.png"))

    result = {
        "experiment": exp_name,
        "protocol": f"{len(folds)}-fold subject-wise stratified CV; early stopping and threshold on a "
                    f"{int(Config.VAL_RATIO * 100)}% validation split of each training fold",
        "folds_run": n_run,
        **{k: summary["mean"][k] for k in METRIC_KEYS},
        "accuracy_pct": round(summary["mean"]["accuracy"] * 100, 2),
        "std": summary["std"],
        "pooled_out_of_fold_auc": round(pooled_auc, 4),
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                            "weight_decay": args.wd, "patience": args.patience},
        "training_time_seconds": round(time.time() - start, 2),
        "folds": fold_results,
    }
    save_metrics(result, os.path.join(Config.RESULTS_DIR, f"{exp_id}_metrics.json"))
    print(f"\n[SUCCESS] {exp_id} completed.")
    return result


def base_parser(description):
    return add_common_args(argparse.ArgumentParser(description=description))
