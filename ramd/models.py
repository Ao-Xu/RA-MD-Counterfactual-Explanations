from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Black-box FCNN models and GAN generator used in RA-MD.
"""
import torch
import torch.nn as nn


class FCNN(nn.Module):
    """Fully Connected Neural Network black-box classifier.

    Supports 3, 5, or 8 hidden layers with 256 units each,
    ReLU activations, and dropout(0.3) as described in Section 5.1.2.
    """

    def __init__(self, input_dim: int, num_classes: int, num_layers: int = 3):
        super().__init__()
        assert num_layers in (3, 5, 8), "num_layers must be 3, 5, or 8"
        layers = [nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3)]
        for _ in range(num_layers - 2):
            layers += [nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.3)]
        layers.append(nn.Linear(256, num_classes))
        self.net = nn.Sequential(*layers)
        self._num_hidden = num_layers  # number of hidden layers (not counting input/output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_hidden_outputs(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return list of post-activation outputs for every hidden layer."""
        outputs = []
        h = x
        # iterate through triplets: Linear -> ReLU -> Dropout
        for i in range(0, len(self.net) - 1, 3):
            h = self.net[i](h)      # Linear
            h = self.net[i + 1](h)  # ReLU
            h = self.net[i + 2](h)  # Dropout (eval mode: identity)
            outputs.append(h)
        return outputs  # length == num_layers


class Generator(nn.Module):
    """Wasserstein GAN generator G: z -> instance space.

    Maps a noise vector z (same dim as input) to a realistic instance.
    Architecture mirrors the decoder of a simple MLP autoencoder.
    """

    def __init__(self, noise_dim: int, output_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    """WGAN discriminator (critic), no sigmoid at the end."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
