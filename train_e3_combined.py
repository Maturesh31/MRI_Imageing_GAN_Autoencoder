"""
E3: AE enhancement + GAN augmentation. Uses the same per-fold AE as E2 and the
same per-fold GAN as E1 (cached and keyed by fold subjects), so E3 isolates the
effect of combining them. Synthetic slices are enhanced by the AE like real ones.
"""
from config import Config
from data_loader import ImageListDataset
from ae_model import enhance_images
from train_e1_gan import add_gan_args, synthetic_images
from train_e2_ae import add_ae_args, fold_autoencoder, enhanced_dataset
from training import base_parser, run_cross_validation


def run_e3(args):
    def prepare_fold(fold_idx, fold, device):
        ae = fold_autoencoder(fold_idx, fold, device, args, "E3")
        train_real = enhanced_dataset(ae, fold, "train", device)
        syn_imgs, syn_lbls = synthetic_images(fold_idx, fold, device, args, "E3")
        syn_imgs = enhance_images(ae, syn_imgs, device)
        train_ds = ImageListDataset(train_real.images + syn_imgs, fold["train_labels"] + syn_lbls, augment=True)
        info = {"synthetic_samples_added": len(syn_imgs), "gan_epochs": args.gan_epochs,
                "ae_epochs": args.ae_epochs, "ae_blend": Config.AE_BLEND}
        return train_ds, enhanced_dataset(ae, fold, "val", device), enhanced_dataset(ae, fold, "test", device), info

    return run_cross_validation("E3", "E3_Combined_AE_GAN", prepare_fold, args)


if __name__ == "__main__":
    run_e3(add_ae_args(add_gan_args(base_parser("Run E3 Combined AE + GAN Experiment"))).parse_args())
