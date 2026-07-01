from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
RA-MD: RKHS-based Adaptive Mahalanobis Distance.

Implements Algorithm 2: Construction of RA-MD via multi-layer divergence fusion.
Key quantities:
  - WDVR (Wasserstein-based Divergence Vector Representation): rho_j = W_p(P^u_{i,j}, P^v_{i,j})
  - TDV  (Total Divergence Vector): Lambda = forward-propagate WDVR to last hidden layer
  - RA-MD: d_{RAM}(e, e_bar) = sqrt( (e - e_bar)^T Sigma' (e - e_bar) )
           where Sigma' = Sigma^{-1} + eta * diag(lambda_1, ..., lambda_E)
"""
import torch
import numpy as np
from .wasserstein import empirical_wasserstein


def compute_wdvr(
    model,
    selected_layer_indices: List[int],
    dataset_by_class: Dict[int, torch.Tensor],
    source_class: int,
    target_class: int,
    p: int = 1,
    eps: float = 0.1,
    device: str = "cpu",
) -> Dict[int, torch.Tensor]:
    """Compute per-neuron Wasserstein divergence for selected layers.

    For each selected layer W_i and each neuron j in that layer, computes:
        rho_{i,j} = W_p(P^u_{i,j}, P^v_{i,j})
    where P^u / P^v are the activation distributions (as 1-D empirical samples)
    of neuron (i, j) for the source class u and target class v respectively.

    Returns:
        dict: layer_idx -> WDVR tensor of shape (N_i,)  where N_i = neurons in layer i
    """
    model.eval()
    model.to(device)

    # Collect activations for source and target classes
    acts = {source_class: None, target_class: None}
    with torch.no_grad():
        for cls_label in [source_class, target_class]:
            X = dataset_by_class[cls_label].to(device)
            hidden = model.get_hidden_outputs(X)  # list of (N, d_i)
            acts[cls_label] = hidden

    wdvr = {}
    for layer_idx in selected_layer_indices:
        act_u = acts[source_class][layer_idx]   # (N_u, d)
        act_v = acts[target_class][layer_idx]   # (N_v, d)
        d = act_u.shape[1]
        rho = torch.zeros(d, device=device)
        for j in range(d):
            # 1-D activation distributions for neuron j
            pu = act_u[:, j].unsqueeze(1)  # (N_u, 1)
            pv = act_v[:, j].unsqueeze(1)  # (N_v, 1)
            rho[j] = empirical_wasserstein(pu, pv, p=p, eps=eps)
        wdvr[layer_idx] = rho

    return wdvr


def forward_propagate_wdvr(
    model,
    wdvr: Dict[int, torch.Tensor],
    selected_layer_indices: List[int],
    device: str = "cpu",
) -> torch.Tensor:
    """Forward-propagate WDVR through the network to the last hidden layer (TDV).

    Following the paper (Section 4.4), we propagate each selected layer's WDVR
    to the final representation layer W_D by passing it through subsequent linear
    weight matrices (absolute values to treat as importance magnitudes), then
    aggregate via element-wise max across selected layers.

    Returns:
        Lambda: (E,) Total Divergence Vector at the final hidden layer
    """
    model.eval()
    model.to(device)

    # Gather weight matrices of the network (Linear layers only)
    linear_layers = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    # linear_layers[i] corresponds to hidden layer i (0-indexed)
    # The last linear layer is the classification head; the second-to-last is W_D

    num_hidden = len(linear_layers) - 1  # hidden layers (exclude output head)
    final_dim = linear_layers[-2].out_features if num_hidden > 1 else linear_layers[0].out_features

    lambda_agg = torch.zeros(final_dim, device=device)

    for layer_idx in selected_layer_indices:
        rho = wdvr[layer_idx].to(device)  # (d_i,)

        # Propagate rho from layer_idx to the final hidden layer
        # through weight matrices W_{layer_idx+1}, ..., W_{num_hidden-1}
        signal = rho
        for k in range(layer_idx, num_hidden - 1):
            W = linear_layers[k + 1].weight.data.abs()  # (d_{k+1}, d_k)
            signal = W @ signal  # (d_{k+1},)

        # Aggregate
        lambda_agg = torch.maximum(lambda_agg, signal)

    return lambda_agg  # (E,)


def build_ramd(
    model,
    dataset_by_class: Dict[int, torch.Tensor],
    selected_layer_indices: List[int],
    source_class: int,
    target_class: int,
    eta: float = 0.5,
    p: int = 1,
    eps_sinkhorn: float = 0.1,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build RA-MD metric components (Algorithm 2).

    Returns:
        Sigma_prime: (E, E) modified precision matrix  Sigma' = Sigma^{-1} + eta * diag(Lambda)
        Lambda: (E,) Total Divergence Vector (for reference / logging)
    """
    # 1. Collect final hidden layer activations for all classes (for covariance)
    model.eval()
    model.to(device)

    all_final_acts = []
    with torch.no_grad():
        for cls_label, X in dataset_by_class.items():
            X = X.to(device)
            hidden = model.get_hidden_outputs(X)
            all_final_acts.append(hidden[-1])  # last hidden layer: (N_l, E)

    final_acts = torch.cat(all_final_acts, dim=0)  # (N_total, E)

    # 2. Per-feature variance (diagonal covariance approximation).
    # Full 256x256 covariance inversion is ill-conditioned when N < E;
    # using diagonal Sigma keeps the metric numerically stable.
    E = final_acts.shape[1]
    var = final_acts.var(dim=0).clamp(min=1.0)  # clamp to 1.0 so Sigma_inv_diag <= 1
    Sigma_inv_diag = 1.0 / var

    # 3. Compute WDVR for selected layers
    wdvr = compute_wdvr(
        model, selected_layer_indices, dataset_by_class,
        source_class, target_class, p=p, eps=eps_sinkhorn, device=device
    )

    # 4. Forward-propagate to get TDV Lambda
    Lambda = forward_propagate_wdvr(model, wdvr, selected_layer_indices, device=device)

    # 5. Build Sigma' = diag(Sigma^{-1}) + eta * diag(Lambda)  (diagonal form)
    lambda_max = Lambda.max()
    if lambda_max > 0:
        Lambda = Lambda / lambda_max
    sigma_prime_diag = Sigma_inv_diag + eta * Lambda   # (E,)
    Sigma_prime = torch.diag(sigma_prime_diag)

    return Sigma_prime, Lambda


def ramd_distance(e: torch.Tensor, e_bar: torch.Tensor, Sigma_prime: torch.Tensor) -> torch.Tensor:
    """Compute RA-MD distance: d_{RAM}(e, e_bar) = sqrt( (e-e_bar)^T Sigma' (e-e_bar) ).

    e, e_bar: (..., E) feature vectors
    Sigma_prime: (E, E) matrix

    Returns scalar or batched distances.
    """
    diff = e - e_bar  # (..., E)
    if diff.dim() == 1:
        return torch.sqrt((diff @ Sigma_prime @ diff).clamp(min=1e-8))
    # batched: (..., E)
    return torch.sqrt(torch.einsum('...i,ij,...j->...', diff, Sigma_prime, diff).clamp(min=0))
