import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

from config import Config
from utils import cache_key, load_cached_model, save_cached_model


def _double_conv(inc, outc):
    return nn.Sequential(
        nn.Conv2d(inc, outc, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(outc),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(outc, outc, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(outc),
        nn.LeakyReLU(0.2, inplace=True),
    )


class DenoisingAutoencoder(nn.Module):
    """
    U-Net style denoising autoencoder for 2D sMRI slice enhancement.
    Trained to map noise-corrupted slices back to the clean slice; skip connections
    keep fine cortical detail that a plain bottleneck autoencoder blurs away.
    Encoder: 224 -> 112 -> 56 -> 28 (bottleneck), decoder mirrors it.
    """
    def __init__(self, in_channels=1, base=32):
        super(DenoisingAutoencoder, self).__init__()
        self.enc1 = _double_conv(in_channels, base)        # 224
        self.enc2 = _double_conv(base, base * 2)           # 112
        self.enc3 = _double_conv(base * 2, base * 4)       # 56
        self.bottleneck = _double_conv(base * 4, base * 8)  # 28
        self.pool = nn.MaxPool2d(2)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = _double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = _double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = _double_conv(base * 2, base)
        self.out = nn.Conv2d(base, in_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))

    def enhance(self, x, blend=Config.AE_BLEND):
        """Enhanced image = x + blend * (AE(x) - x); blend=1.0 returns the AE output."""
        self.eval()
        with torch.no_grad():
            return (x + blend * (self.forward(x) - x)).clamp(0.0, 1.0)


def add_rician_noise(x, sigma_range=Config.AE_NOISE_RANGE):
    """Rician noise (the MRI magnitude noise model) with a random sigma per image."""
    sigma = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(*sigma_range)
    n1 = torch.randn_like(x) * sigma
    n2 = torch.randn_like(x) * sigma
    return torch.sqrt((x + n1) ** 2 + n2 ** 2).clamp(0.0, 1.0)


def _gaussian_window(size=11, sigma=1.5, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


def ssim(x, y, window=None, c1=0.01 ** 2, c2=0.03 ** 2):
    if window is None:
        window = _gaussian_window(device=x.device)
    pad = window.size(-1) // 2
    mu_x = F.conv2d(x, window, padding=pad)
    mu_y = F.conv2d(y, window, padding=pad)
    sxx = F.conv2d(x * x, window, padding=pad) - mu_x ** 2
    syy = F.conv2d(y * y, window, padding=pad) - mu_y ** 2
    sxy = F.conv2d(x * y, window, padding=pad) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2)
    return (num / den).mean()


def train_autoencoder(train_loader, device, epochs=Config.AE_EPOCHS, lr=Config.AE_LR):
    """Train the denoising AE with L1 + (1 - SSIM) loss on noisy -> clean pairs."""
    ae = DenoisingAutoencoder().to(device)
    optimizer = optim.Adam(ae.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    window = _gaussian_window(device=device)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        ae.train()
        running, n = 0.0, 0
        for clean, _ in train_loader:
            clean = clean.to(device)
            noisy = add_rician_noise(clean)
            optimizer.zero_grad()
            recon = ae(noisy)
            loss = F.l1_loss(recon, clean) + 0.5 * (1.0 - ssim(recon, clean, window))
            loss.backward()
            optimizer.step()
            running += loss.item() * clean.size(0)
            n += clean.size(0)
        scheduler.step()
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(f"  AE Epoch [{epoch:03d}/{epochs:03d}] ({time.time() - t0:.1f}s) - L1+SSIM loss: {running / n:.5f}")
    return ae


def get_autoencoder(fold_idx, fold, train_loader, device, epochs=Config.AE_EPOCHS):
    """Per-fold AE trained only on that fold's training subjects; shared by E2 and E3."""
    key = cache_key(fold["train_files"], model="unet_dae_v2", epochs=epochs, lr=Config.AE_LR,
                    noise=Config.AE_NOISE_RANGE, norm=(Config.NORM_LOW_PCT, Config.NORM_HIGH_PCT))
    path = os.path.join(Config.CACHE_DIR, f"fold{fold_idx}_autoencoder.pth")
    ae = DenoisingAutoencoder().to(device)
    if not load_cached_model(ae, path, key, device):
        print(f"\n[INFO] Training denoising autoencoder for fold {fold_idx} ({epochs} epochs)...")
        ae = train_autoencoder(train_loader, device, epochs=epochs)
        save_cached_model(ae, path, key)
    ae.eval()
    return ae


def enhance_images(autoencoder, images, device, batch_size=64):
    """Run a list of (1, H, W) tensors through the AE; returns a list of CPU tensors."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack(images[i:i + batch_size]).to(device)
        out.extend(autoencoder.enhance(batch).cpu())
    return out


def save_reconstruction_figure(autoencoder, images, device, save_path):
    batch = torch.stack(images[:4]).to(device)
    noisy = add_rician_noise(batch)
    enhanced = autoencoder.enhance(batch).cpu()
    denoised = autoencoder.enhance(noisy).cpu()
    rows = [("Original", batch.cpu()), ("Enhanced", enhanced), ("Noisy input", noisy.cpu()), ("Denoised", denoised)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 12))
    for r, (name, imgs) in enumerate(rows):
        for i in range(4):
            axes[r, i].imshow(imgs[i, 0].T, cmap="gray", origin="lower")
            axes[r, i].set_title(f"{name} {i + 1}")
            axes[r, i].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    ae = DenoisingAutoencoder()
    dummy = torch.rand(4, 1, 224, 224)
    out = ae(dummy)
    print("Denoising Autoencoder Test:")
    print("  Input shape:", dummy.shape)
    print("  Output shape:", out.shape)
    print(f"  Trainable parameters: {sum(p.numel() for p in ae.parameters()):,}")
