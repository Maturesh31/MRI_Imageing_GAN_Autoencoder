"""E0: Baseline - SimpleCNN on the original preprocessed slices."""
from data_loader import real_dataset
from training import base_parser, run_cross_validation


def prepare_fold(fold_idx, fold, device):
    return (real_dataset(fold, "train", augment=True),
            real_dataset(fold, "val"),
            real_dataset(fold, "test"),
            {})


def run_e0(args):
    return run_cross_validation("E0", "E0_Baseline_CNN", prepare_fold, args)


if __name__ == "__main__":
    run_e0(base_parser("Run E0 Baseline Experiment").parse_args())
