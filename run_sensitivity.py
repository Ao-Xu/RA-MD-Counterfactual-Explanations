"""
Hyperparameter sensitivity analysis (Section 5.3.1 / Fig. 5).

Sweeps each hyperparameter one at a time while keeping others at default,
then plots Dist / LOF / KNN-Dist vs parameter value.

Default values (from paper):
  lambda0=1.5, mu0=1.5, alpha=rho=beta=gamma=0.2, eta=0.5

Usage:
    python run_sensitivity.py --dataset heloc --model_layers 3
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_experiments import DATASET_LOADERS, set_seed, SEED
from ramd import RAMD
from ramd.optimization import stage1_optimize, stage2_optimize
from ramd.metrics import evaluate_batch


# Default hyperparameter values
DEFAULTS = dict(lambda0=1.5, mu0=1.5, alpha=0.2, rho=0.2, beta=0.2, gamma=0.2, eta=0.5)

# Sweep ranges
SWEEP = {
    "lambda0": np.arange(1.0, 2.1, 0.2),
    "mu0":     np.arange(1.0, 2.1, 0.2),
    "alpha":   np.arange(0.10, 0.51, 0.05),
    "rho":     np.arange(0.10, 0.51, 0.05),
    "beta":    np.arange(0.10, 0.51, 0.05),
    "gamma":   np.arange(0.10, 0.51, 0.05),
    "eta":     np.arange(0.0, 1.01, 0.1),
}


def evaluate_with_params(ramd_obj, X_te, y_te, X_tr, params, n_eval=50):
    """Generate and evaluate CEs with given hyperparameters."""
    device = ramd_obj.device
    ramd_obj.model.eval()

    with torch.no_grad():
        preds = ramd_obj.model(torch.tensor(X_te).to(device)).argmax(1).cpu().numpy()
    eval_mask = (preds == 0) & (y_te == 0)
    eval_idx = np.where(eval_mask)[0][:n_eval]
    if len(eval_idx) == 0:
        return {"Dist": (1.0, 0.0), "LOF": (1.0, 0.0), "KNN-Dist": (1.0, 0.0)}

    x_ins = X_te[eval_idx]

    # Rebuild Sigma_prime with new eta if changed
    Sigma_prime = ramd_obj.Sigma_prime
    if "eta" in params and params["eta"] != ramd_obj.eta:
        from ramd.ramd import build_ramd
        Sigma_prime, _ = build_ramd(
            ramd_obj.model, ramd_obj._dataset_by_class,
            ramd_obj.selected_layers, source_class=0, target_class=1,
            eta=params["eta"], device=device
        )

    cfs = []
    for x in x_ins:
        e_star = stage1_optimize(
            ramd_obj.model, torch.tensor(x).to(device), target_class=1,
            Sigma_prime=Sigma_prime, num_steps=300, device=device
        )
        cf = stage2_optimize(
            ramd_obj.model, ramd_obj.generator,
            torch.tensor(x).to(device), e_star, target_class=1,
            Sigma_prime=Sigma_prime, T_max=300,
            lambda0=params.get("lambda0", DEFAULTS["lambda0"]),
            mu0=params.get("mu0", DEFAULTS["mu0"]),
            alpha=params.get("alpha", DEFAULTS["alpha"]),
            rho=params.get("rho", DEFAULTS["rho"]),
            beta=params.get("beta", DEFAULTS["beta"]),
            gamma=params.get("gamma", DEFAULTS["gamma"]),
            device=device,
        ).cpu().numpy()
        cfs.append(cf)
    cfs = np.stack(cfs)
    return evaluate_batch(x_ins, cfs, X_tr)


def run_sensitivity(dataset_name, num_layers, data_dir="data", device="cpu", n_eval=50):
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
                    num_layers=num_layers, top_T=1, eta=DEFAULTS["eta"], device=device)
    ramd_obj.train_model(X_tr_t, y_tr_t, num_epochs=80)
    ramd_obj.build(X_tr_t, y_tr_t, source_class=0, target_class=1)

    results = {}  # param_name -> list of (value, dist_mean, lof_mean, knn_mean)

    for param_name, values in SWEEP.items():
        print(f"  Sweeping {param_name} ...")
        rows = []
        for val in values:
            params = dict(DEFAULTS)
            params[param_name] = float(val)
            m = evaluate_with_params(ramd_obj, X_te, y_te, X_tr, params, n_eval)
            rows.append({
                "value": val,
                "Dist": m["Dist"][0], "Dist_std": m["Dist"][1],
                "LOF": m["LOF"][0], "LOF_std": m["LOF"][1],
                "KNN-Dist": m["KNN-Dist"][0], "KNN-Dist_std": m["KNN-Dist"][1],
            })
        results[param_name] = pd.DataFrame(rows)

    return results


def plot_sensitivity(results: dict, out_dir: str = "figures") -> None:
    """Reproduce Fig. 5: 7 parameters x 3 metrics = 21 subplots."""
    os.makedirs(out_dir, exist_ok=True)
    params = list(SWEEP.keys())
    metrics = ["Dist", "LOF", "KNN-Dist"]
    ylabels = {"Dist": "Dist", "LOF": "LOF", "KNN-Dist": "KNN-Dist"}
    fig, axes = plt.subplots(len(params), 3, figsize=(12, 22))

    for row_i, param in enumerate(params):
        df = results[param]
        for col_i, metric in enumerate(metrics):
            ax = axes[row_i, col_i]
            ax.errorbar(df["value"], df[metric], yerr=df[f"{metric}_std"],
                        marker="o", linewidth=1.5, color="#1f77b4", capsize=3)
            ax.set_xlabel(f"{param} Value", fontsize=8)
            ax.set_ylabel(ylabels[metric], fontsize=8)
            ax.set_title(f"{metric} vs {param}", fontsize=9)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, "fig5_sensitivity.pdf")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="heloc")
    parser.add_argument("--model_layers", type=int, default=3, choices=[3, 5, 8])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_eval", type=int, default=30)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    try:
        sens = run_sensitivity(args.dataset, args.model_layers,
                               args.data_dir, args.device, args.n_eval)
        for p, df in sens.items():
            df.to_csv(f"results/sensitivity_{args.dataset}_{p}.csv", index=False)
        plot_sensitivity(sens, out_dir="figures")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
