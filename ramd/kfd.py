from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Kernel Mean Embedding and Kernel Feature Disagreement (KFD).

Implements Algorithm 1: Empirical KFD-Based Hidden Layer Selection.
"""
import torch
import torch.nn.functional as F


def gaussian_kernel_matrix(X: torch.Tensor, Y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Compute the Gaussian kernel matrix k(x_i, y_j) for all pairs.

    k(x, y) = exp(-||x - y||^2 / (2 * sigma^2))
    """
    # X: (n, d), Y: (m, d) -> (n, m)
    diff = X.unsqueeze(1) - Y.unsqueeze(0)  # (n, m, d)
    sq_dist = (diff ** 2).sum(-1)            # (n, m)
    return torch.exp(-sq_dist / (2 * sigma ** 2))


def empirical_gram_matrix(activations_p: torch.Tensor, activations_q: torch.Tensor,
                           sigma: float = 1.0) -> torch.Tensor:
    """Compute the empirical Gram matrix G_hat_{pq} = (1/|Dp||Dq|) sum k(a, b).

    activations_p: (|Dp|, d) neuron outputs for class p
    activations_q: (|Dq|, d) neuron outputs for class q
    """
    K = gaussian_kernel_matrix(activations_p, activations_q, sigma)
    return K.mean()  # scalar: average kernel value


def empirical_kfd(layer_activations: Dict[int, torch.Tensor], sigma: float = 1.0) -> float:
    """Compute the empirical Kernel Feature Disagreement K_hat(phi(v_i)) for one layer.

    Args:
        layer_activations: dict mapping class label -> activation tensor (N_l, d)
        sigma: Gaussian kernel bandwidth

    Returns:
        scalar KFD value (higher = more class-discriminative layer)

    The empirical KFD is defined as:
        K_hat(phi(v_i)) = (1/K) * tr(G_hat) - (1/K^2) * sum_{p,q} G_hat_{pq}

    which equals the distributional variance of phi(v_i^l) across classes.
    """
    classes = sorted(layer_activations.keys())
    K = len(classes)
    if K < 2:
        return 0.0

    # Build full G_hat matrix (K x K)
    G = torch.zeros(K, K, device=next(iter(layer_activations.values())).device)
    for pi, p in enumerate(classes):
        for qi, q in enumerate(classes):
            G[pi, qi] = empirical_gram_matrix(layer_activations[p], layer_activations[q], sigma)

    trace_term = G.trace() / K
    mean_term = G.sum() / (K ** 2)
    return (trace_term - mean_term).item()


def select_informative_layers(
    model,
    dataset_by_class: Dict[int, torch.Tensor],
    top_T: int = 1,
    sigma: float = 1.0,
    device: str = "cpu",
) -> List[int]:
    """Algorithm 1: Empirical KFD-Based Hidden Layer Selection.

    Args:
        model: FCNN with .get_hidden_outputs() method
        dataset_by_class: dict class_label -> input tensor (N_l, input_dim)
        top_T: number of top layers to select
        sigma: kernel bandwidth
        device: torch device

    Returns:
        list of selected layer indices (0-indexed), sorted descending by KFD
    """
    model.eval()
    model.to(device)

    # Gather activations per class per layer
    # layer_acts[layer_idx][class_label] = tensor (N, hidden_dim)
    num_layers = None
    layer_acts: Dict[int, dict[int, torch.Tensor]] = {}

    with torch.no_grad():
        for cls_label, X in dataset_by_class.items():
            X = X.to(device)
            hidden_outs = model.get_hidden_outputs(X)  # list of (N, d_i)
            if num_layers is None:
                num_layers = len(hidden_outs)
                for i in range(num_layers):
                    layer_acts[i] = {}
            for layer_idx, act in enumerate(hidden_outs):
                layer_acts[layer_idx][cls_label] = act

    # Compute KFD for each layer
    kfd_values = []
    for layer_idx in range(num_layers):
        kfd = empirical_kfd(layer_acts[layer_idx], sigma=sigma)
        kfd_values.append((layer_idx, kfd))

    # Sort descending, pick top-T
    kfd_values.sort(key=lambda x: x[1], reverse=True)
    selected = [idx for idx, _ in kfd_values[:top_T]]
    return selected
