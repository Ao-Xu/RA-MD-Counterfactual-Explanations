from __future__ import annotations
from typing import List, Dict, Tuple, Optional
"""
PCA visualization of real vs generated CEs (Section 5.2.1 / Fig. 4).

Reproduces the scatter plots comparing real training data distribution
with generated counterfactuals projected onto 2 principal components.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
import torch


def pca_ce_visualization(
    X_real: np.ndarray,
    X_ce: np.ndarray,
    dataset_name: str,
    save_path: Optional[str] = None,
    n_contour_points: int = 500,
) -> None:
    """Plot PCA projection of real data vs generated CEs with KDE contour.

    Args:
        X_real: (N, D) real training data
        X_ce:   (M, D) generated counterfactuals
        dataset_name: displayed in title
        save_path: if given, save figure; otherwise plt.show()
    """
    pca = PCA(n_components=2)
    pca.fit(X_real)

    real_2d = pca.transform(X_real)
    ce_2d = pca.transform(X_ce)

    # Kernel density estimate for contour
    kde = KernelDensity(kernel="gaussian", bandwidth=0.5)
    kde.fit(ce_2d)

    x_min, x_max = real_2d[:, 0].min() - 1, real_2d[:, 0].max() + 1
    y_min, y_max = real_2d[:, 1].min() - 1, real_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, n_contour_points),
        np.linspace(y_min, y_max, n_contour_points),
    )
    Z = np.exp(kde.score_samples(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(real_2d[:, 0], real_2d[:, 1], c="blue", s=5, alpha=0.4,
               label="Real data", marker="o")
    ax.scatter(ce_2d[:, 0], ce_2d[:, 1], c="red", s=15, alpha=0.8,
               label="Generated CE data", marker="^")
    ax.contour(xx, yy, Z, levels=5, colors="red", linewidths=0.8, alpha=0.7)

    var1 = pca.explained_variance_ratio_[0] * 100
    var2 = pca.explained_variance_ratio_[1] * 100
    ax.set_xlabel(f"Principal Component 1 ({var1:.1f}%)")
    ax.set_ylabel(f"Principal Component 2 ({var2:.1f}%)")
    ax.set_title(f"({dataset_name})\nPCA Distribution of Real vs Generated CE Data")
    ax.legend(fontsize=8)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_all_datasets(results: dict, out_dir: str = "figures") -> None:
    """Plot PCA figures for all four datasets in a 2x2 grid (Fig. 4).

    Args:
        results: dict dataset_name -> {"X_real": ..., "X_ce": ...}
        out_dir: output directory
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    dataset_names = ["Adult", "HELOC", "COMPAS", "Give Me Some Credit"]
    keys = ["adult", "heloc", "compas", "gmsc"]

    for ax, name, key in zip(axes.flat, dataset_names, keys):
        if key not in results:
            ax.set_visible(False)
            continue
        X_real = results[key]["X_real"]
        X_ce = results[key]["X_ce"]

        pca = PCA(n_components=2)
        pca.fit(X_real)
        real_2d = pca.transform(X_real)
        ce_2d = pca.transform(X_ce)

        kde = KernelDensity(kernel="gaussian", bandwidth=0.5)
        kde.fit(ce_2d)
        x_min, x_max = real_2d[:, 0].min() - 1, real_2d[:, 0].max() + 1
        y_min, y_max = real_2d[:, 1].min() - 1, real_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                              np.linspace(y_min, y_max, 300))
        Z = np.exp(kde.score_samples(np.c_[xx.ravel(), yy.ravel()])).reshape(xx.shape)

        ax.scatter(real_2d[:, 0], real_2d[:, 1], c="blue", s=3, alpha=0.3, marker="o", label="Real data")
        ax.scatter(ce_2d[:, 0], ce_2d[:, 1], c="red", s=10, alpha=0.7, marker="^", label="Generated CE data")
        ax.contour(xx, yy, Z, levels=5, colors="red", linewidths=0.8, alpha=0.6)

        var1 = pca.explained_variance_ratio_[0] * 100
        var2 = pca.explained_variance_ratio_[1] * 100
        ax.set_xlabel(f"Principal Component 1 ({var1:.1f}%)")
        ax.set_ylabel(f"Principal Component 2 ({var2:.1f}%)")
        ax.set_title(f"({name})\nPCA Distribution of Real vs Generated CE Data")
        ax.legend(fontsize=7)

    plt.tight_layout()
    path = os.path.join(out_dir, "fig4_pca_distribution.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()
