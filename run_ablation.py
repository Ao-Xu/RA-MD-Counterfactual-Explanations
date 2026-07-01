"""
Ablation study (Section 5.3.2 / Fig. 6).

Evaluates three variants:
  - Full (Ours): complete RA-MD with KFD + RA-MD metric
  - w/o KFD: replace KFD layer selection with random layer selection
  - w/o RA-MD: replace RA-MD distance with Euclidean distance

Usage:
    python run_ablation.py --dataset adult --model_layers 3
"""
import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import DATASET_LOADERS, set_seed, SEED, N_EVAL_SAMPLES, N_REPEAT
from ramd import RAMD
from ramd.metrics import evaluate_batch
from ramd.optimization import stage1_optimize, stage2_optimize
from ramd.ramd import build_ramd
from ramd.ramd_pipeline import RAMD


def euclidean_sigma_prime(E: int, device: str) -> torch.Tensor:
    """Return identity matrix to replicate Euclidean distance in RA-MD formula."""
    return torch.eye(E, device=device)


def run_ablation_variant(
    ramd_obj: RAMD,
    X_te: np.ndarray,
    y_te: np.ndarray,
    X_tr: np.ndarray,
    variant: str,  # "full" | "no_kfd" | "no_ramd"
    n_eval: int = N_EVAL_SAMPLES,
) -> dict:
    """Run one ablation variant for a pre-built RAMD object."""
    ramd_obj.model.eval()
    device = ramd_obj.device

    # Override Sigma_prime for no_ramd
    Sigma_prime = ramd_obj.Sigma_prime
    if variant == "no_ramd":
        E = Sigma_prime.shape[0]
        Sigma_prime = euclidean_sigma_prime(E, device)

    # For no_kfd: rebuild RA-MD with randomly selected layers
    if variant == "no_kfd":
        num_hidden = len([m for m in ramd_obj.model.net
                          if isinstance(m, torch.nn.Linear)]) - 1
        rand_layers = [random.randint(0, num_hidden - 1)]
        from ramd.ramd import build_ramd
        Sigma_prime, _ = build_ramd(
            ramd_obj.model, ramd_obj._dataset_by_class,
            rand_layers, source_class=0, target_class=1,
            eta=ramd_obj.eta, device=device
        )

    # Evaluate
    with torch.no_grad():
        preds = ramd_obj.model(torch.tensor(X_te).to(device)).argmax(1).cpu().numpy()
    eval_mask = (preds == 0) & (y_te == 0)
    eval_idx = np.where(eval_mask)[0][:n_eval]
    if len(eval_idx) == 0:
        return {"Dist": (0.0, 0.0), "LOF": (0.0, 0.0), "KNN-Dist": (0.0, 0.0)}

    x_ins = X_te[eval_idx]
    cfs = []
    for x in x_ins:
        e_star = stage1_optimize(
            ramd_obj.model, torch.tensor(x).to(device),
            target_class=1, Sigma_prime=Sigma_prime,
            num_steps=300, device=device
        )
        cf = stage2_optimize(
            ramd_obj.model, ramd_obj.generator,
            torch.tensor(x).to(device), e_star, target_class=1,
            Sigma_prime=Sigma_prime, T_max=300, device=device
        ).cpu().numpy()
        cfs.append(cf)
    cfs = np.stack(cfs)
    return evaluate_batch(x_ins, cfs, X_tr)


def run_ablation(dataset_name: str, num_layers: int,
                 data_dir: str = "data", device: str = "cpu",
                 n_eval: int = N_EVAL_SAMPLES) -> pd.DataFrame:
    loader = DATASET_LOADERS[dataset_name]
    X, y = loader(data_dir)
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    set_seed(SEED)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=SEED, stratify=y)
    X_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    ramd_obj = RAMD(input_dim=X_tr.shape[1],
                    num_classes=int(y.max()) + 1,
                    num_layers=num_layers, top_T=1, eta=0.5, device=device)
    ramd_obj.train_model(X_tr_t, y_tr_t)
    ramd_obj.build(X_tr_t, y_tr_t, source_class=0, target_class=1)

    rows = []
    for variant in ["full", "no_kfd", "no_ramd"]:
        label = {"full": "Full (Ours)", "no_kfd": "w/o KFD (Random)", "no_ramd": "w/o RA-MD (Euclidean)"}[variant]
        metrics = run_ablation_variant(ramd_obj, X_te, y_te, X_tr, variant, n_eval)
        row = {"Variant": label}
        for k, (mean, std) in metrics.items():
            row[k] = mean
            row[f"{k}_std"] = std
        rows.append(row)
        print(f"  {label}: Dist={row['Dist']:.3f}  LOF={row['LOF']:.3f}  KNN={row['KNN-Dist']:.3f}")

    return pd.DataFrame(rows)


def plot_ablation(all_results: dict, out_dir: str = "figures") -> None:
    """Reproduce Fig. 6 bar charts."""
    os.makedirs(out_dir, exist_ok=True)
    metrics = ["Dist", "LOF", "KNN-Dist"]
    dataset_names = list(all_results.keys())
    variants = ["Full (Ours)", "w/o KFD (Random)", "w/o RA-MD (Euclidean)"]
    colors = ["#4472C4", "#ED7D31", "#70AD47"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    labels_map = {"Dist": "Distance (↓)", "LOF": "Local Outlier Factor (≈ 1)",
                  "KNN-Dist": "KNN-Distance (↓)"}

    for ax, metric in zip(axes, metrics):
        x = np.arange(len(dataset_names))
        width = 0.25
        for vi, (variant, color) in enumerate(zip(variants, colors)):
            vals = []
            for ds in dataset_names:
                df = all_results[ds]
                row = df[df["Variant"] == variant]
                vals.append(row[metric].values[0] if len(row) else 0.0)
            ax.bar(x + vi * width, vals, width, label=variant, color=color)
            for xi, v in zip(x + vi * width, vals):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

        ax.set_xticks(x + width)
        ax.set_xticklabels([d.capitalize() for d in dataset_names], fontsize=9)
        ax.set_title(labels_map[metric])
        ax.legend(fontsize=7)

    plt.tight_layout()
    path = os.path.join(out_dir, "fig6_ablation.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="adult",
                        choices=list(DATASET_LOADERS.keys()) + ["all"])
    parser.add_argument("--model_layers", type=int, default=3, choices=[3, 5, 8])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_eval", type=int, default=50)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    datasets = list(DATASET_LOADERS.keys()) if args.dataset == "all" else [args.dataset]
    all_results = {}
    for ds in datasets:
        print(f"\nAblation: {ds.upper()} | Model-{args.model_layers}")
        try:
            df = run_ablation(ds, args.model_layers, args.data_dir, args.device, args.n_eval)
            all_results[ds] = df
            df.to_csv(f"results/ablation_{ds}_{args.model_layers}.csv", index=False)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")

    if all_results:
        plot_ablation(all_results, out_dir="figures")
