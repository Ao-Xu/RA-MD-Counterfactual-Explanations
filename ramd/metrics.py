from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
Evaluation metrics for generated counterfactuals (Section 5.1.3).

- Distance (Dist): L2 distance between x_in and counterfactual I*
- LOF: Local Outlier Factor (k=10) to assess plausibility
- KNN-Dist: average distance to K nearest neighbors in training data
"""
import numpy as np
import torch
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors


def compute_dist(x_in: np.ndarray, cf: np.ndarray) -> float:
    """L2 distance between original instance and counterfactual."""
    return float(np.linalg.norm(x_in - cf))


def compute_lof(cf: np.ndarray, train_data: np.ndarray, k: int = 10) -> float:
    """k-LOF score of the counterfactual w.r.t. training data distribution.

    A score close to 1 indicates the CF lies in a high-density region.
    """
    # Fit LOF on training data, then score the counterfactual
    n_neighbors = min(k, len(train_data) - 1)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)
    lof.fit(train_data)
    # LOF returns negative outlier scores; we return the raw score (higher = more outlier)
    score = -lof.score_samples(cf.reshape(1, -1))[0]
    return float(score)


def compute_knn_dist(cf: np.ndarray, train_data: np.ndarray, K: int = 10) -> float:
    """Average L2 distance from counterfactual to its K nearest training neighbors."""
    K_actual = min(K, len(train_data))
    nbrs = NearestNeighbors(n_neighbors=K_actual, metric="euclidean").fit(train_data)
    distances, _ = nbrs.kneighbors(cf.reshape(1, -1))
    return float(distances.mean())


def evaluate_counterfactual(
    x_in: np.ndarray,
    cf: np.ndarray,
    train_data: np.ndarray,
    k_lof: int = 10,
    k_knn: int = 10,
) -> dict:
    """Compute all three metrics for a single counterfactual."""
    return {
        "Dist": compute_dist(x_in, cf),
        "LOF": compute_lof(cf, train_data, k=k_lof),
        "KNN-Dist": compute_knn_dist(cf, train_data, K=k_knn),
    }


def evaluate_batch(
    x_ins: np.ndarray,
    cfs: np.ndarray,
    train_data: np.ndarray,
    k_lof: int = 10,
    k_knn: int = 10,
) -> dict:
    """Compute mean and std of metrics over a batch of counterfactuals."""
    results = [evaluate_counterfactual(x_ins[i], cfs[i], train_data, k_lof, k_knn)
               for i in range(len(x_ins))]
    metrics = {
        "Dist":     (np.mean([r["Dist"] for r in results]),     np.std([r["Dist"] for r in results])),
        "LOF":      (np.mean([r["LOF"] for r in results]),      np.std([r["LOF"] for r in results])),
        "KNN-Dist": (np.mean([r["KNN-Dist"] for r in results]), np.std([r["KNN-Dist"] for r in results])),
    }
    return metrics
