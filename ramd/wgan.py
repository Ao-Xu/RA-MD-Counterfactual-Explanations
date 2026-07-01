from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
WGAN training for the generator G used in Stage 2.

Trains a Wasserstein GAN (Arjovsky et al., 2017) conditioned on class label,
so that G(z) lies on the data manifold near the target class.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


def gradient_penalty(discriminator, real: torch.Tensor, fake: torch.Tensor,
                     device: str) -> torch.Tensor:
    """WGAN-GP gradient penalty (Gulrajani et al., 2017)."""
    batch = min(real.shape[0], fake.shape[0])
    real, fake = real[:batch], fake[:batch]
    alpha = torch.rand(batch, 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_inter = discriminator(interpolated)
    grad = torch.autograd.grad(
        outputs=d_inter, inputs=interpolated,
        grad_outputs=torch.ones_like(d_inter),
        create_graph=True, retain_graph=True
    )[0]
    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
    return gp


def train_wgan(
    generator,
    discriminator,
    X_train: torch.Tensor,
    num_epochs: int = 200,
    batch_size: int = 256,
    lr_g: float = 1e-4,
    lr_d: float = 1e-4,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    device: str = "cpu",
) -> None:
    """Train WGAN-GP in-place.

    Args:
        generator: Generator module
        discriminator: Discriminator module
        X_train: (N, D) real data tensor
        num_epochs: training epochs
        batch_size: mini-batch size
        lr_g / lr_d: learning rates
        n_critic: discriminator steps per generator step
        lambda_gp: gradient penalty coefficient
    """
    generator.to(device)
    discriminator.to(device)
    X_train = X_train.to(device)

    opt_g = optim.Adam(generator.parameters(), lr=lr_g, betas=(0.0, 0.9))
    opt_d = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.0, 0.9))

    dataset = TensorDataset(X_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)

    # Infer noise dimension from generator
    noise_dim = None
    for m in generator.modules():
        if isinstance(m, nn.Linear):
            noise_dim = m.in_features
            break

    for epoch in range(num_epochs):
        for (real_batch,) in loader:
            # --- Discriminator update ---
            for _ in range(n_critic):
                z = torch.randn(real_batch.shape[0], noise_dim, device=device)
                fake = generator(z).detach()
                d_real = discriminator(real_batch).mean()
                d_fake = discriminator(fake).mean()
                gp = gradient_penalty(discriminator, real_batch, fake, device)
                loss_d = d_fake - d_real + lambda_gp * gp
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            # --- Generator update ---
            z = torch.randn(real_batch.shape[0], noise_dim, device=device)
            fake = generator(z)
            loss_g = -discriminator(fake).mean()
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

        if (epoch + 1) % 50 == 0:
            print(f"  [WGAN] Epoch {epoch+1}/{num_epochs}  "
                  f"D: {loss_d.item():.4f}  G: {loss_g.item():.4f}")
