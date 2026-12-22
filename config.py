import os
import torch

class Config:
    # Random seed for reproducibility
    SEED = 42

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "database", "ABIDE", "Combined Data")
    CSV1_PATH = os.path.join(BASE_DIR, "database", "ABIDE", "abide1_data.csv")
    CSV2_PATH = os.path.join(BASE_DIR, "database", "ABIDE", "abide2_data.csv")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    CACHE_DIR = os.path.join(RESULTS_DIR, "cache")  # Per-fold AE / GAN checkpoints
    FOLDS_FILE = os.path.join(BASE_DIR, "cv_folds.pkl")

    # Data specifications
    IMAGE_SIZE = (224, 224)
    CHANNELS = 1  # 2D grayscale mid-sagittal sMRI slice (one per subject)
    # Robust intensity normalization: scale by these percentiles instead of min/max,
    # so bright outliers (fat, vessels) and scanner gain differences do not dominate.
    NORM_LOW_PCT = 0.5
    NORM_HIGH_PCT = 99.5

    # Subject-wise stratified cross-validation (identical folds for E0-E3)
    N_FOLDS = 5
    VAL_RATIO = 0.15  # Fraction of each fold's training subjects held out for validation

    # CNN training hyperparameters (identical across E0-E3)
    BATCH_SIZE = 32
    CNN_EPOCHS = 60
    PATIENCE = 15
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 5e-3
    LABEL_SMOOTHING = 0.1
    MIXUP_PROB = 0.5
    MIXUP_ALPHA = 0.2
    NUM_WORKERS = 0  # 0 is recommended for PyTorch multiprocessing on Windows

    # Denoising autoencoder (E2, E3)
    AE_EPOCHS = 80
    AE_LR = 5e-4
    AE_NOISE_RANGE = (0.02, 0.08)  # Rician noise sigma range used during AE training
    AE_BLEND = 0.6  # enhanced = x + AE_BLEND * (AE(x) - x); preserves 40% original cortical detail

    # Conditional GAN (E1, E3)
    GAN_EPOCHS = 150
    GAN_BATCH_SIZE = 32
    GAN_LATENT_DIM = 128
    GAN_LR_G = 1e-4
    GAN_LR_D = 4e-4
    GAN_EMA_DECAY = 0.999
    GAN_SYNTH_RATIO = 0.25  # Synthetic slices added = ratio * real training slices
    GAN_OVERSAMPLE = 4  # Generate N x candidates, keep the most realistic per class

    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(Config.RESULTS_DIR, exist_ok=True)
os.makedirs(Config.CACHE_DIR, exist_ok=True)
