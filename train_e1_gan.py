"""E1: GAN augmentation - real training slices + filtered cGAN synthetic slices."""
import os
from config import Config
from data_loader import real_dataset, make_loader, ImageListDataset
from gan_model import get_gan, generate_filtered, save_samples_figure
from training import base_parser, run_cross_validation


def add_gan_args(parser):
    parser.add_argument("--gan_epochs", type=int, default=Config.GAN_EPOCHS, help="GAN training epochs per fold")
    parser.add_argument("--synth_ratio", type=float, default=Config.GAN_SYNTH_RATIO,
                        help="Synthetic slices added as a fraction of real training slices")
    return parser


def synthetic_images(fold_idx, fold, device, args, exp_id):
    """Train (or reuse) the fold's GAN on real training slices and return filtered synthetic slices."""
    # DiffAugment already regularizes the discriminator; avoid pre-rotating borders into GAN targets.
    gan_loader = make_loader(real_dataset(fold, "train", augment=False), batch_size=Config.GAN_BATCH_SIZE, shuffle=True)
    G, D = get_gan(fold_idx, fold, gan_loader, device, epochs=args.gan_epochs)
    n_per_class = int(round(len(fold["train_files"]) * args.synth_ratio / 2))
    images, labels = generate_filtered(G, D, n_per_class, device)
    if fold_idx == 0:
        save_samples_figure(images, labels, os.path.join(Config.RESULTS_DIR, f"{exp_id}_gan_generated_samples.png"))
    return images, labels


def run_e1(args):
    def prepare_fold(fold_idx, fold, device):
        train_real = real_dataset(fold, "train", augment=True)
        syn_imgs, syn_lbls = synthetic_images(fold_idx, fold, device, args, "E1")
        train_ds = ImageListDataset(train_real.images + syn_imgs, fold["train_labels"] + syn_lbls, augment=True)
        info = {"synthetic_samples_added": len(syn_imgs), "gan_epochs": args.gan_epochs}
        return train_ds, real_dataset(fold, "val"), real_dataset(fold, "test"), info

    return run_cross_validation("E1", "E1_GAN_Augmentation", prepare_fold, args)


if __name__ == "__main__":
    run_e1(add_gan_args(base_parser("Run E1 GAN Augmentation Experiment")).parse_args())
