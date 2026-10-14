import os
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import spectral_norm
import matplotlib.pyplot as plt

from config import Config
from utils import cache_key, load_cached_model, save_cached_model


class ConditionalGenerator(nn.Module):
    """
    Conditional generator for 2D sMRI slices (1, 224, 224).
    z + class embedding -> 7x7 feature map -> 5 x (nearest upsample + conv) -> 224x224.
    Upsample+conv avoids the checkerboard artifacts of transposed convolutions.
    """
    def __init__(self, latent_dim=Config.GAN_LATENT_DIM, num_classes=2, embed_dim=32):
        super(ConditionalGenerator, self).__init__()
        self.latent_dim = latent_dim
        self.label_embed = nn.Embedding(num_classes, embed_dim)
        self.init_dense = nn.Sequential(
            nn.Linear(latent_dim + embed_dim, 512 * 7 * 7),
            nn.BatchNorm1d(512 * 7 * 7),
            nn.ReLU(inplace=True),
        )

        def up_block(inc, outc):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(inc, outc, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(outc),
                nn.ReLU(inplace=True),
            )

        self.blocks = nn.Sequential(
            up_block(512, 256),  # 14
            up_block(256, 128),  # 28
            up_block(128, 64),   # 56
            up_block(64, 32),    # 112
            up_block(32, 16),    # 224
        )
        self.to_img = nn.Sequential(nn.Conv2d(16, 1, kernel_size=3, padding=1), nn.Sigmoid())

    def forward(self, z, labels):
        x = torch.cat([z, self.label_embed(labels)], dim=1)
        x = self.init_dense(x).view(-1, 512, 7, 7)
        return self.to_img(self.blocks(x))


class ConditionalDiscriminator(nn.Module):
    """
    Projection discriminator with spectral normalization (Miyato & Koyama, 2018).
    Score = linear(h) + <embed(y), h>, where h is the pooled image feature.
    """
    def __init__(self, num_classes=2):
        super(ConditionalDiscriminator, self).__init__()

        def down(inc, outc):
            return nn.Sequential(
                spectral_norm(nn.Conv2d(inc, outc, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.features = nn.Sequential(
            down(1, 32),     # 112
            down(32, 64),    # 56
            down(64, 128),   # 28
            down(128, 256),  # 14
            down(256, 512),  # 7
        )
        self.linear = spectral_norm(nn.Linear(512, 1))
        self.embed = spectral_norm(nn.Embedding(num_classes, 512))

    def forward(self, img, labels):
        h = self.features(img).sum(dim=(2, 3))
        return self.linear(h).squeeze(-1) + (self.embed(labels) * h).sum(dim=1)


def diff_augment(x):
    """
    Differentiable augmentation applied to both real and fake images before D
    (Zhao et al., 2020). Prevents D from memorizing the small training set.
    """
    b = x.size(0)
    # Brightness / contrast jitter
    x = x + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * (torch.rand(b, 1, 1, 1, device=x.device) * 0.4 + 0.8) + mean
    # Random translation up to 1/8 of the image
    shift = (torch.rand(b, 2, device=x.device) - 0.5) * 0.25 * 2
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    # Cutout of a quarter-size square
    size = x.size(-1) // 4
    cy = torch.randint(0, x.size(-2) - size, (b,), device=x.device)
    cx = torch.randint(0, x.size(-1) - size, (b,), device=x.device)
    ys = torch.arange(x.size(-2), device=x.device).view(1, -1, 1)
    xs = torch.arange(x.size(-1), device=x.device).view(1, 1, -1)
    mask = ((ys >= cy.view(-1, 1, 1)) & (ys < (cy + size).view(-1, 1, 1)) &
            (xs >= cx.view(-1, 1, 1)) & (xs < (cx + size).view(-1, 1, 1)))
    return x * (~mask).unsqueeze(1).float()


def train_cgan(train_loader, device, epochs=Config.GAN_EPOCHS, latent_dim=Config.GAN_LATENT_DIM):
    """Hinge-loss cGAN with TTUR learning rates, DiffAugment and an EMA copy of G."""
    G = ConditionalGenerator(latent_dim=latent_dim).to(device)
    D = ConditionalDiscriminator().to(device)
    G_ema = copy.deepcopy(G).eval()
    opt_G = optim.Adam(G.parameters(), lr=Config.GAN_LR_G, betas=(0.0, 0.9))
    opt_D = optim.Adam(D.parameters(), lr=Config.GAN_LR_D, betas=(0.0, 0.9))

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        G.train()
        D.train()
        d_tot, g_tot, nb = 0.0, 0.0, 0
        for real, labels in train_loader:
            real = real.to(device)
            labels = labels.long().to(device)
            b = real.size(0)

            # Discriminator (hinge loss)
            z = torch.randn(b, latent_dim, device=device)
            with torch.no_grad():
                fake = G(z, labels)
            opt_D.zero_grad()
            d_loss = (F.relu(1.0 - D(diff_augment(real), labels)).mean() +
                      F.relu(1.0 + D(diff_augment(fake), labels)).mean())
            d_loss.backward()
            opt_D.step()

            # Generator
            opt_G.zero_grad()
            z = torch.randn(b, latent_dim, device=device)
            g_loss = -D(diff_augment(G(z, labels)), labels).mean()
            g_loss.backward()
            opt_G.step()

            with torch.no_grad():
                for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                    p_ema.lerp_(p, 1.0 - Config.GAN_EMA_DECAY)
                for b_ema, b_ in zip(G_ema.buffers(), G.buffers()):
                    b_ema.copy_(b_)

            d_tot += d_loss.item()
            g_tot += g_loss.item()
            nb += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(f"  GAN Epoch [{epoch:03d}/{epochs:03d}] ({time.time() - t0:.1f}s) - "
                  f"D Loss: {d_tot / nb:.4f}, G Loss: {g_tot / nb:.4f}")

    return G_ema, D


def get_gan(fold_idx, fold, train_loader, device, epochs=Config.GAN_EPOCHS):
    """
    Per-fold (EMA generator, discriminator) trained only on that fold's real
    training subjects; shared by E1 and E3.
    """
    key = cache_key(fold["train_files"], model="sn_proj_hinge_v2", epochs=epochs,
                    lr=(Config.GAN_LR_G, Config.GAN_LR_D), latent=Config.GAN_LATENT_DIM,
                    batch=Config.GAN_BATCH_SIZE, norm=(Config.NORM_LOW_PCT, Config.NORM_HIGH_PCT))
    g_path = os.path.join(Config.CACHE_DIR, f"fold{fold_idx}_gan_generator.pth")
    d_path = os.path.join(Config.CACHE_DIR, f"fold{fold_idx}_gan_discriminator.pth")
    G = ConditionalGenerator().to(device)
    D = ConditionalDiscriminator().to(device)
    if not (load_cached_model(G, g_path, key, device) and load_cached_model(D, d_path, key, device)):
        print(f"\n[INFO] Training conditional GAN for fold {fold_idx} ({epochs} epochs)...")
        G, D = train_cgan(train_loader, device, epochs=epochs)
        save_cached_model(G, g_path, key)
        save_cached_model(D, d_path, key)
    G.eval()
    D.eval()
    return G, D


def generate_filtered(G, D, n_per_class, device, oversample=Config.GAN_OVERSAMPLE, batch_size=64):
    """
    Generate oversample * n_per_class candidates per class and keep the n_per_class
    the projection discriminator scores as most realistic for that class.
    Returns (list of CPU image tensors, list of labels).
    """
    images, labels = [], []
    with torch.no_grad():
        for c in (0, 1):
            cand, scores = [], []
            total = n_per_class * oversample
            for i in range(0, total, batch_size):
                cur = min(batch_size, total - i)
                z = torch.randn(cur, G.latent_dim, device=device)
                y = torch.full((cur,), c, dtype=torch.long, device=device)
                fake = G(z, y)
                cand.append(fake.cpu())
                scores.append(D(fake, y).cpu())
            cand = torch.cat(cand)
            keep = torch.cat(scores).argsort(descending=True)[:n_per_class]
            images.extend(cand[keep])
            labels.extend([c] * len(keep))
    return images, labels


def save_samples_figure(images, labels, save_path, n=8):
    idx = [i for i, l in enumerate(labels) if l == 0][:n // 2] + [i for i, l in enumerate(labels) if l == 1][:n // 2]
    fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(images[i][0].T, cmap="gray", origin="lower")
        ax.set_title(f"Synthetic {'Autistic' if labels[i] == 1 else 'Control'}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    G = ConditionalGenerator()
    D = ConditionalDiscriminator()
    z = torch.randn(4, Config.GAN_LATENT_DIM)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    fake_imgs = G(z, labels)
    validity = D(diff_augment(fake_imgs), labels)
    print("Conditional GAN Test:")
    print("  Generated images shape:", fake_imgs.shape)
    print("  Discriminator output shape:", validity.shape)
    print(f"  Generator params: {sum(p.numel() for p in G.parameters()):,} | "
          f"Discriminator params: {sum(p.numel() for p in D.parameters()):,}")
