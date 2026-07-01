from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Two-stage counterfactual optimization (Section 4.7 / Fig. 3).

Stage 1 — Feature-space optimization (Eq. 12):
    e* = argmin_{e in E}  L_{dist}(f_{Ft}(x_in), e | d_RAM)
         s.t.  f_{Cl}(e) = q*

Stage 2 — Instance-space optimization via GAN (Eq. 13 / Eq. 14 unconstrained):
    z* = argmin_z  L_total(z) = L_pred(G(z)) + lambda_t * L_dist(G(z), x_in | d)
                              + mu_t * L_dist(f_{Ft}(G(z)), e* | d_RAM)
         s.t. f(G(z)) = q*

Adaptive weighting of lambda_t and mu_t follows Eq. (14).
"""
import math
import torch
import torch.nn.functional as F
from .ramd import ramd_distance


# ---------------------------------------------------------------------------
# Stage 1: feature-space optimisation
# ---------------------------------------------------------------------------

def stage1_optimize(
    model,
    x_in: torch.Tensor,
    target_class: int,
    Sigma_prime: torch.Tensor,
    num_steps: int = 1000,
    lr: float = 1e-2,
    device: str = "cpu",
) -> torch.Tensor:
    """Find e* in the feature space of the last hidden layer (Eq. 12).

    Minimises d_{RAM}(f_{Ft}(x_in), e) subject to f_{Cl}(e) = target_class,
    implemented as a soft-constrained loss:
        L = d_{RAM}(e_in, e) + C * CE(f_{Cl}(e), target)

    Returns e*: (E,) feature vector.
    """
    model.eval()
    model.to(device)
    x_in = x_in.to(device)

    with torch.no_grad():
        e_in = model.get_hidden_outputs(x_in.unsqueeze(0))[-1].squeeze(0)  # (E,)

    # Initialise e at e_in and optimise
    e = e_in.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([e], lr=lr)
    target_t = torch.tensor([target_class], device=device)

    # Classification head = last Linear of model.net
    clf_head = [m for m in model.net if isinstance(m, torch.nn.Linear)][-1]

    for _ in range(num_steps):
        optimizer.zero_grad()

        dist_loss = ramd_distance(e, e_in, Sigma_prime)
        logits = clf_head(e.unsqueeze(0))
        pred_loss = F.cross_entropy(logits, target_t)

        loss = dist_loss + 10.0 * pred_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([e], max_norm=1.0)
        optimizer.step()

    return e.detach()


# ---------------------------------------------------------------------------
# Stage 2: instance-space GAN optimisation
# ---------------------------------------------------------------------------

def _adaptive_weights(
    t: int,
    T_max: int,
    T1: float,
    lambda0: float,
    mu0: float,
    alpha: float,
    rho: float,
    beta: float,
    gamma: float,
    L_dist: float,
    L_pred: float,
    L_dist_RAM: float,
    grad_total_norm: float,
    grad_dist_norm: float,
    grad_pred_norm: float,
    eps: float = 1e-6,
) -> Tuple[float, float]:
    """Compute adaptive lambda_t and mu_t following Eq. (14) in the paper.

    During warm-up (t < T1*T_max) we return (lambda_warm, mu_warm) linearly ramped.
    After warm-up the full adaptive formula is applied.
    """
    T1_abs = T1 * T_max

    if t < T1_abs:
        # Warm-up: lambda escalates linearly from 0 to lambda0
        frac = t / max(T1_abs, 1)
        lambda_t = frac * lambda0
        mu_t = mu0
        return lambda_t, mu_t

    # Subsequent Refinement Phase
    ratio = t / T_max
    grad_ratio_dist = (grad_dist_norm + eps) / (grad_total_norm + eps)
    grad_ratio_pred = (grad_pred_norm + eps) / (grad_total_norm + eps)

    balance_dist = (1 + rho * ratio) * (L_dist / (L_dist + L_dist_RAM + eps)) * (1 + gamma * grad_ratio_dist)
    balance_pred = (1 - alpha * ratio) * (L_pred / (L_pred + L_dist_RAM + eps)) * (1 + beta * grad_ratio_pred)

    lambda_t = lambda0 * balance_dist
    mu_t = mu0 * balance_pred
    return lambda_t, mu_t


def stage2_optimize(
    model,
    generator,
    x_in: torch.Tensor,
    e_star: torch.Tensor,
    target_class: int,
    Sigma_prime: torch.Tensor,
    T_max: int = 1000,
    T1: float = 0.4,
    lambda0: float = 1.5,
    mu0: float = 1.5,
    alpha: float = 0.2,
    rho: float = 0.2,
    beta: float = 0.2,
    gamma: float = 0.2,
    lr: float = 1e-3,
    device: str = "cpu",
) -> torch.Tensor:
    """Find z* that generates the counterfactual instance I* = G(z*) (Eq. 13).

    Returns the generated counterfactual: (input_dim,).
    """
    model.eval()
    generator.eval()
    model.to(device)
    generator.to(device)
    x_in = x_in.to(device)
    e_star = e_star.to(device)
    Sigma_prime = Sigma_prime.to(device)

    noise_dim = next(generator.parameters()).shape[-1] if hasattr(generator, 'net') else x_in.shape[0]
    # Infer noise_dim from generator input layer
    for m in generator.modules():
        if isinstance(m, torch.nn.Linear):
            noise_dim = m.in_features
            break

    z = torch.randn(noise_dim, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=lr)
    target_t = torch.tensor([target_class], device=device)

    # Classification head = last Linear layer
    clf_head = [m for m in model.net if isinstance(m, torch.nn.Linear)][-1]

    for t in range(T_max):
        optimizer.zero_grad()
        x_gen = generator(z.unsqueeze(0)).squeeze(0)  # (D,)

        # Single forward pass: get hidden outputs, then apply clf head
        hidden_outs = model.get_hidden_outputs(x_gen.unsqueeze(0))
        e_gen = hidden_outs[-1].squeeze(0)            # last hidden layer
        logits = clf_head(hidden_outs[-1])            # classification logits

        L_pred = F.cross_entropy(logits, target_t)
        L_dist = (x_gen - x_in).norm()
        L_dist_RAM = ramd_distance(e_gen, e_star, Sigma_prime)

        lambda_t, mu_t = _adaptive_weights(
            t=t, T_max=T_max, T1=T1,
            lambda0=lambda0, mu0=mu0,
            alpha=alpha, rho=rho, beta=beta, gamma=gamma,
            L_dist=L_dist.item(), L_pred=L_pred.item(), L_dist_RAM=L_dist_RAM.item(),
            grad_total_norm=1.0, grad_dist_norm=1.0, grad_pred_norm=1.0,
        )

        loss = L_pred + lambda_t * L_dist + mu_t * L_dist_RAM
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z], max_norm=1.0)
        optimizer.step()

    with torch.no_grad():
        cf = generator(z.unsqueeze(0)).squeeze(0)
    return cf.detach()
