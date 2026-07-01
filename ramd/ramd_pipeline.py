from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
RA-MD full pipeline (main entry point).

Ties together:
  1. Black-box FCNN training
  2. KFD-based hidden layer selection (Algorithm 1)
  3. RA-MD construction (Algorithm 2)
  4. Target class selection
  5. Two-stage counterfactual optimization
  6. Evaluation
"""
import torch
import numpy as np

from .models import FCNN, Generator, Discriminator
from .kfd import select_informative_layers
from .ramd import build_ramd
from .target_selection import select_target_strategy1
from .optimization import stage1_optimize, stage2_optimize
from .wgan import train_wgan
from .metrics import evaluate_batch


class RAMD:
    """RA-MD counterfactual explanation framework.

    Args:
        input_dim: feature dimensionality
        num_classes: number of classes (2 for binary)
        num_layers: FCNN depth (3, 5, or 8)
        top_T: number of top KFD layers to select
        eta: RA-MD balance parameter (Section 4.4)
        device: "cpu" or "cuda"
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        num_layers: int = 3,
        top_T: int = 1,
        eta: float = 0.5,
        device: str = "cpu",
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.top_T = top_T
        self.eta = eta
        self.device = device

        self.model = FCNN(input_dim, num_classes, num_layers).to(device)
        self.generator = Generator(noise_dim=input_dim, output_dim=input_dim).to(device)
        self.discriminator = Discriminator(input_dim=input_dim).to(device)

        self.Sigma_prime: torch.Tensor | None = None
        self.Lambda: torch.Tensor | None = None
        self.selected_layers: List[int] = []
        self._dataset_by_class: dict = {}

    # ------------------------------------------------------------------
    # Step 1: train black-box model
    # ------------------------------------------------------------------

    def train_model(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        num_epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 256,
    ) -> None:
        """Train the FCNN classifier."""
        from torch.utils.data import DataLoader, TensorDataset
        import torch.nn.functional as F

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        dataset = TensorDataset(X_train.to(self.device), y_train.to(self.device))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        for epoch in range(num_epochs):
            total_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = F.cross_entropy(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 20 == 0:
                print(f"  [FCNN] Epoch {epoch+1}/{num_epochs}  loss: {total_loss/len(loader):.4f}")

        self.model.eval()

    # ------------------------------------------------------------------
    # Step 2: build RA-MD (layer selection + metric construction)
    # ------------------------------------------------------------------

    def build(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        source_class: int = 0,
        target_class: int = 1,
        sigma_kfd: float = 1.0,
    ) -> None:
        """Run Algorithm 1 + Algorithm 2 to build RA-MD.

        Also trains the GAN on all training data.
        """
        # Partition dataset by class
        self._dataset_by_class = {}
        for c in range(self.num_classes):
            mask = y_train == c
            self._dataset_by_class[c] = X_train[mask]

        # Algorithm 1: KFD layer selection
        print("[RA-MD] Selecting informative layers via KFD...")
        self.selected_layers = select_informative_layers(
            self.model, self._dataset_by_class,
            top_T=self.top_T, sigma=sigma_kfd, device=self.device
        )
        print(f"  Selected layers: {self.selected_layers}")

        # Algorithm 2: build Sigma' and Lambda
        print("[RA-MD] Building RA-MD metric...")
        self.Sigma_prime, self.Lambda = build_ramd(
            self.model, self._dataset_by_class,
            self.selected_layers, source_class, target_class,
            eta=self.eta, device=self.device
        )
        print(f"  Lambda range: [{self.Lambda.min():.4f}, {self.Lambda.max():.4f}]")

        # Train GAN
        print("[RA-MD] Training WGAN generator...")
        train_wgan(self.generator, self.discriminator,
                   X_train.to(self.device), device=self.device)
        print("[RA-MD] Build complete.")

    # ------------------------------------------------------------------
    # Step 3: generate counterfactuals
    # ------------------------------------------------------------------

    def explain(
        self,
        x_in: torch.Tensor,
        source_class: Optional[int] = None,
        target_class: Optional[int] = None,
        stage1_steps: int = 1000,
        stage2_steps: int = 1000,
    ) -> torch.Tensor:
        """Generate a counterfactual for input instance x_in.

        Args:
            x_in: (D,) input instance
            source_class: predicted class of x_in (auto-detected if None)
            target_class: desired CE class (auto-selected if None)

        Returns:
            cf: (D,) counterfactual instance
        """
        assert self.Sigma_prime is not None, "Call build() first."

        x_in = x_in.to(self.device)
        self.model.eval()

        if source_class is None:
            with torch.no_grad():
                source_class = self.model(x_in.unsqueeze(0)).argmax(1).item()

        if target_class is None:
            target_class = select_target_strategy1(
                self.model, x_in, self._dataset_by_class,
                source_class=source_class, device=self.device
            )

        # Stage 1: feature space optimisation
        e_star = stage1_optimize(
            self.model, x_in, target_class, self.Sigma_prime,
            num_steps=stage1_steps, device=self.device
        )

        # Stage 2: GAN-based instance generation
        cf = stage2_optimize(
            self.model, self.generator, x_in, e_star, target_class,
            self.Sigma_prime, T_max=stage2_steps, device=self.device
        )

        return cf

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        x_ins: np.ndarray,
        cfs: np.ndarray,
        train_data: np.ndarray,
    ) -> dict:
        """Compute Dist / LOF / KNN-Dist metrics over a batch."""
        return evaluate_batch(x_ins, cfs, train_data)
