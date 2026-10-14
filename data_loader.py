import os
import glob
import pickle
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
import torchvision.transforms as T
from config import Config

# Training augmentation for mid-sagittal slices.
# No horizontal flip: on a sagittal slice it swaps anterior/posterior, producing
# anatomically impossible images.
train_transforms = T.Compose([
    T.RandomRotation(degrees=8),
    T.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
])

_SLICE_CACHE = {}  # basename -> normalized (1, H, W) tensor, shared by all folds


def load_slice(path):
    """
    Load one 2D sMRI slice and apply robust percentile normalization to [0, 1].
    Scanner gain differs ~10x between ABIDE sites, and a few bright voxels
    (fat, vessels) otherwise dominate min-max scaling.
    """
    key = os.path.basename(path)
    if key in _SLICE_CACHE:
        return _SLICE_CACHE[key]

    data = nib.load(path).get_fdata(dtype=np.float32)
    if data.ndim == 3 and data.shape[-1] == 1:
        data = data.squeeze(-1)
    elif data.ndim != 2:
        data = data[:, :, data.shape[-1] // 2]

    lo, hi = np.percentile(data, [Config.NORM_LOW_PCT, Config.NORM_HIGH_PCT])
    if hi > lo:
        data = np.clip((data - lo) / (hi - lo), 0.0, 1.0)
    else:
        data = np.zeros_like(data, dtype=np.float32)

    tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)
    _SLICE_CACHE[key] = tensor
    return tensor


class ImageListDataset(Dataset):
    """In-memory list of (1, H, W) image tensors with labels and optional augmentation."""
    def __init__(self, images, labels, augment=False):
        self.images = list(images)
        self.labels = [torch.tensor(float(l), dtype=torch.float32) for l in labels]
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.augment:
            img = train_transforms(img)
        return img, self.labels[idx]


def real_dataset(fold, part, augment=False):
    """Dataset of real slices for one part ('train' / 'val' / 'test') of a CV fold."""
    images = [load_slice(p) for p in fold[f"{part}_files"]]
    return ImageListDataset(images, fold[f"{part}_labels"], augment=augment)


def make_loader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False):
    # Training loaders drop the last partial batch: a batch of one breaks BatchNorm.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
                      num_workers=Config.NUM_WORKERS, pin_memory=False)


def locate_dataset_dirs(base_data_dir=None):
    """
    Locates Autistic and Typical_Control directories containing .nii/.nii.gz files.
    Searches base_data_dir, /kaggle/input, database/, and parent paths.
    """
    candidates = []
    if base_data_dir:
        candidates.append(base_data_dir)
    candidates.extend([
        Config.DATA_DIR,
        "/kaggle/input",
        "./database/ABIDE",
        "./database/ABIDE/Combined Data",
        "../database/ABIDE",
        "."
    ])

    for root in candidates:
        if not os.path.exists(root):
            continue
        a_dir = os.path.join(root, "Autistic")
        c_dir = os.path.join(root, "Typical_Control")
        if os.path.isdir(a_dir) and os.path.isdir(c_dir):
            a_files = sorted(glob.glob(os.path.join(a_dir, "*.nii*")))
            c_files = sorted(glob.glob(os.path.join(c_dir, "*.nii*")))
            if len(a_files) > 0 and len(c_files) > 0:
                return a_dir, c_dir, a_files, c_files

        for dirpath, dirnames, _ in os.walk(root):
            if "Autistic" in dirnames and "Typical_Control" in dirnames:
                a_dir = os.path.join(dirpath, "Autistic")
                c_dir = os.path.join(dirpath, "Typical_Control")
                a_files = sorted(glob.glob(os.path.join(a_dir, "*.nii*")))
                c_files = sorted(glob.glob(os.path.join(c_dir, "*.nii*")))
                if len(a_files) > 0 and len(c_files) > 0:
                    return a_dir, c_dir, a_files, c_files

    return None, None, [], []


def get_cv_folds(data_dir=Config.DATA_DIR, folds_file=Config.FOLDS_FILE,
                 n_folds=Config.N_FOLDS, val_ratio=Config.VAL_RATIO, seed=Config.SEED):
    """
    Subject-wise stratified K-fold split (one slice per subject, so file == subject).
    Each fold holds out its test subjects; a stratified validation subset of the
    remaining subjects is used for early stopping and threshold selection, so the
    test fold is only touched once for final metrics.

    Folds are stored by filename in cv_folds.pkl and re-mapped to local paths,
    so E0-E3 use exactly the same subjects on every machine.
    """
    autistic_dir, control_dir, autistic_files, control_files = locate_dataset_dirs(data_dir)
    if not autistic_files or not control_files:
        raise FileNotFoundError(
            f"Could not locate dataset slices (*.nii or *.nii.gz).\n"
            f"Searched: '{data_dir}', '/kaggle/input', and repository directories.\n"
            f"Please make sure your dataset is attached to your Kaggle session!"
        )

    print(f"[INFO] Found dataset at: {os.path.dirname(autistic_dir)}")
    print(f"[INFO] Autistic: {len(autistic_files)} | Typical_Control: {len(control_files)} | "
          f"Total: {len(autistic_files) + len(control_files)}")

    path_by_name = {os.path.basename(p): p for p in autistic_files + control_files}
    label_by_name = {os.path.basename(p): 1 for p in autistic_files}
    label_by_name.update({os.path.basename(p): 0 for p in control_files})

    folds_by_name = None
    if os.path.exists(folds_file):
        with open(folds_file, "rb") as f:
            stored = pickle.load(f)
        names = {n for fold in stored["folds"] for part in ("train", "val", "test") for n in fold[part]}
        if stored.get("n_folds") == n_folds and names == set(path_by_name):
            print(f"[INFO] Loaded {n_folds}-fold subject-wise split from {folds_file}")
            folds_by_name = stored["folds"]
        else:
            print(f"[WARN] {folds_file} does not match the discovered files or N_FOLDS. Creating fresh folds.")

    if folds_by_name is None:
        names = np.array(sorted(path_by_name))
        labels = np.array([label_by_name[n] for n in names])
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        folds_by_name = []
        for train_idx, test_idx in skf.split(names, labels):
            tr_names, val_names = train_test_split(
                names[train_idx], test_size=val_ratio, stratify=labels[train_idx], random_state=seed
            )
            folds_by_name.append({
                "train": sorted(tr_names.tolist()),
                "val": sorted(val_names.tolist()),
                "test": sorted(names[test_idx].tolist()),
            })
        with open(folds_file, "wb") as f:
            pickle.dump({"n_folds": n_folds, "val_ratio": val_ratio, "seed": seed, "folds": folds_by_name}, f)
        print(f"[INFO] Saved {n_folds}-fold subject-wise split to {folds_file}")

    folds = []
    for fold in folds_by_name:
        resolved = {}
        for part in ("train", "val", "test"):
            resolved[f"{part}_files"] = [path_by_name[n] for n in fold[part]]
            resolved[f"{part}_labels"] = [label_by_name[n] for n in fold[part]]
        folds.append(resolved)
    return folds


if __name__ == "__main__":
    folds = get_cv_folds()
    for k, fold in enumerate(folds):
        counts = {part: (len(fold[f"{part}_labels"]), sum(fold[f"{part}_labels"])) for part in ("train", "val", "test")}
        print(f"Fold {k}: " + ", ".join(f"{p}={n} (ASD {a})" for p, (n, a) in counts.items()))
    ds = real_dataset(folds[0], "test")
    x, y = ds[0]
    print(f"Sample shape: {tuple(x.shape)}, range [{x.min():.3f}, {x.max():.3f}], label {y.item()}")
