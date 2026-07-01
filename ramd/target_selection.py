from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Target class selection strategies (Section 4.6).

Strategy 1: Distributional Similarity Minimization  (Eq. 9)
Strategy 2: Prototypical Proximity                  (Eq. 10, 11)
"""
import torch
from .wasserstein import empirical_wasserstein


def select_target_strategy1(
    model,
    x0: torch.Tensor,
    dataset_by_class: Dict[int, torch.Tensor],
    source_class: int,
    p: int = 1,
    eps: float = 0.1,
    device: str = "cpu",
) -> int:
    """Strategy 1: pick target class with smallest total W_p distance to source class.

    For each candidate target class C_q (q != source_class), compute:
        sum_{D} sum_{N_i} W_p(P^{C_1}_{i,j}, P^{C_q}_{i,j})
    across all neurons in the final representation layer (Eq. 9).

    Returns the integer target class label.
    """
    model.eval()
    model.to(device)

    # Get final-layer activations for source class
    with torch.no_grad():
        src_acts = model.get_hidden_outputs(dataset_by_class[source_class].to(device))[-1]  # (N_src, E)

    best_cls = None
    best_dist = float("inf")

    for cls_label, X in dataset_by_class.items():
        if cls_label == source_class:
            continue
        with torch.no_grad():
            tgt_acts = model.get_hidden_outputs(X.to(device))[-1]  # (N_tgt, E)

        # Sum per-neuron Wasserstein distances
        total = 0.0
        E = src_acts.shape[1]
        for j in range(E):
            pu = src_acts[:, j].unsqueeze(1)
            pv = tgt_acts[:, j].unsqueeze(1)
            total += empirical_wasserstein(pu, pv, p=p, eps=eps).item()

        if total < best_dist:
            best_dist = total
            best_cls = cls_label

    return best_cls


def select_target_strategy2(
    model,
    x0: torch.Tensor,
    dataset_by_class: Dict[int, torch.Tensor],
    source_class: int,
    Sigma_prime: torch.Tensor,
    S: int = 10,
    device: str = "cpu",
) -> int:
    """Strategy 2: Prototypical Proximity (Eq. 10-11).

    For each candidate class C_q, find the S nearest instances in feature space,
    compute their centroid (proto_q), then select the class whose prototype is
    closest to x0 in RA-MD distance.

    Returns the integer target class label.
    """
    model.eval()
    model.to(device)

    x0 = x0.to(device)
    with torch.no_grad():
        e0 = model.get_hidden_outputs(x0.unsqueeze(0) if x0.dim() == 1 else x0)[-1]  # (1, E)

    best_cls = None
    best_dist = float("inf")

    from .ramd import ramd_distance

    for cls_label, X in dataset_by_class.items():
        if cls_label == source_class:
            continue
        X = X.to(device)
        with torch.no_grad():
            acts = model.get_hidden_outputs(X)[-1]  # (N, E)

        # L2 distance in feature space to find S nearest
        dists = (acts - e0).norm(dim=1)  # (N,)
        top_s_idx = dists.topk(min(S, len(dists)), largest=False).indices
        proto = model.get_hidden_outputs(X[top_s_idx])[-1].mean(0)  # (E,)

        d = ramd_distance(e0.squeeze(0), proto, Sigma_prime).item()
        if d < best_dist:
            best_dist = d
            best_cls = cls_label

    return best_cls
