from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Wasserstein Distance utilities using the Sinkhorn algorithm.

Implements Eq. (5): entropic-regularized empirical Wasserstein distance W_p^eps.
We use p=1 throughout (Section 3.2 / Section 4.4).
"""
import torch


def cost_matrix(X: torch.Tensor, Y: torch.Tensor, p: int = 1) -> torch.Tensor:
    """Compute pairwise L_p^p cost matrix d(x_i, y_j)^p.

    X: (n, d), Y: (m, d) -> (n, m)
    For p=1: L2 distance (Euclidean) raised to power 1.
    """
    diff = X.unsqueeze(1) - Y.unsqueeze(0)  # (n, m, d)
    dist = diff.norm(dim=-1, p=2)           # (n, m)  Euclidean
    return dist ** p


def sinkhorn(
    a: torch.Tensor,
    b: torch.Tensor,
    C: torch.Tensor,
    eps: float = 0.1,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> torch.Tensor:
    """Sinkhorn algorithm for entropic regularized OT.

    Args:
        a: (n,) source marginals
        b: (m,) target marginals
        C: (n, m) cost matrix
        eps: regularization strength
        max_iter: max Sinkhorn iterations
        tol: convergence tolerance on u

    Returns:
        scalar Wasserstein distance estimate W_eps
    """
    n = a.shape[0]
    m = b.shape[0]

    # Log-domain Sinkhorn for numerical stability
    log_a = a.log()
    log_b = b.log()
    f = torch.zeros(n, device=C.device, dtype=C.dtype)
    g = torch.zeros(m, device=C.device, dtype=C.dtype)

    for _ in range(max_iter):
        f_prev = f.clone()
        # f_i = -eps * logsumexp_j( (g_j - C_ij) / eps + log b_j )
        f = -eps * torch.logsumexp((g.unsqueeze(0) - C) / eps + log_b.unsqueeze(0), dim=1)
        g = -eps * torch.logsumexp((f.unsqueeze(1) - C) / eps + log_a.unsqueeze(1), dim=0)
        if (f - f_prev).abs().max() < tol:
            break

    # Transport plan in log domain
    log_T = (f.unsqueeze(1) + g.unsqueeze(0) - C) / eps
    T = (log_T + log_a.unsqueeze(1) + log_b.unsqueeze(0)).exp()

    return (T * C).sum()


def empirical_wasserstein(
    samples_p: torch.Tensor,
    samples_q: torch.Tensor,
    p: int = 1,
    eps: float = 0.1,
    max_iter: int = 200,
) -> torch.Tensor:
    """Compute empirical Wasserstein-p distance between two sample sets.

    Args:
        samples_p: (n, d) samples from distribution P
        samples_q: (m, d) samples from distribution Q
        p: Wasserstein order (paper uses p=1)
        eps: Sinkhorn regularization

    Returns:
        scalar W_p estimate
    """
    n = samples_p.shape[0]
    m = samples_q.shape[0]
    a = torch.ones(n, device=samples_p.device, dtype=samples_p.dtype) / n
    b = torch.ones(m, device=samples_q.device, dtype=samples_q.dtype) / m
    C = cost_matrix(samples_p, samples_q, p=p)
    return sinkhorn(a, b, C, eps=eps, max_iter=max_iter)
