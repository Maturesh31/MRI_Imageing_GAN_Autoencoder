"""E2: AE enhancement - every slice (train/val/test) passed through the fold's denoising AE."""
import os
from config import Config
from data_loader import real_dataset, make_loader, ImageListDataset
from ae_model import get_autoencoder, enhance_images, save_reconstruction_figure
from training import base_parser, run_cross_validation


def add_ae_args(parser):
    parser.add_argument("--ae_epochs", type=int, default=Config.AE_EPOCHS, help="Autoencoder training epochs per fold")
    return parser


def fold_autoencoder(fold_idx, fold, device, args, exp_id):
    """Train (or reuse) the fold's AE on its real training slices only."""
    ae_loader = make_loader(real_dataset(fold, "train", augment=True), batch_size=args.batch_size, shuffle=True)
    ae = get_autoencoder(fold_idx, fold, ae_loader, device, epochs=args.ae_epochs)
    if fold_idx == 0:
        save_reconstruction_figure(ae, real_dataset(fold, "val").images, device,
                                   os.path.join(Config.RESULTS_DIR, f"{exp_id}_ae_reconstructions.png"))
    return ae


def enhanced_dataset(ae, fold, part, device, augment=False):
    images = enhance_images(ae, real_dataset(fold, part).images, device)
    return ImageListDataset(images, fold[f"{part}_labels"], augment=augment)


def run_e2(args):
    def prepare_fold(fold_idx, fold, device):
        ae = fold_autoencoder(fold_idx, fold, device, args, "E2")
        return (enhanced_dataset(ae, fold, "train", device, augment=True),
                enhanced_dataset(ae, fold, "val", device),
                enhanced_dataset(ae, fold, "test", device),
                {"ae_epochs": args.ae_epochs, "ae_blend": Config.AE_BLEND})

    return run_cross_validation("E2", "E2_Autoencoder_Enhancement", prepare_fold, args)


if __name__ == "__main__":
    run_e2(add_ae_args(base_parser("Run E2 Autoencoder Enhancement Experiment")).parse_args())
