"""
Full reproduction experiment for RA-MD (Section 5).

Reproduces Tables 1-4 on the four benchmark datasets:
  - Adult (UCI)
  - HELOC (FICO)
  - Give Me Some Credit
  - COMPAS

Usage:
    python run_experiments.py --dataset adult --model_layers 3
    python run_experiments.py --dataset all   # run all datasets x all architectures

Outputs a results CSV to results/.
"""
import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ramd import RAMD

SEED = 42
N_EVAL_SAMPLES = 100
N_REPEAT = 5


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_adult(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray]:
    """UCI Adult Income.  Binary: income >50K (1) vs <=50K (0)."""
    path = os.path.join(data_dir, "adult.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Download from https://archive.ics.uci.edu/ml/datasets/adult and save as data/adult.csv"
        )
    df = pd.read_csv(path)
    # Minimal preprocessing: drop rows with '?', one-hot encode categoricals
    df = df.replace(" ?", np.nan).dropna()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    label_col = cat_cols[-1]  # last column is the label
    cat_cols = cat_cols[:-1]
    df = pd.get_dummies(df, columns=cat_cols)
    y = (df[label_col].str.strip() == ">50K").astype(int).values
    df = df.drop(columns=[label_col])
    X = df.values.astype(np.float32)
    return X, y


def load_heloc(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray]:
    """FICO HELOC dataset.  Binary: RiskPerformance Bad (1) vs Good (0)."""
    path = os.path.join(data_dir, "heloc_dataset_v1.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Download from https://community.fico.com/s/explainable-machine-learning-challenge"
        )
    df = pd.read_csv(path)
    y = (df["RiskPerformance"] == "Bad").astype(int).values
    X = df.drop(columns=["RiskPerformance"]).values.astype(np.float32)
    # Replace special values (-9, -7, -8) with 0
    X = np.where(X < -5, 0.0, X)
    return X, y


def load_gmsc(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray]:
    """Give Me Some Credit (Kaggle).  Binary: SeriousDlqin2yrs."""
    path = os.path.join(data_dir, "cs-training.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Download from https://www.kaggle.com/c/GiveMeSomeCredit"
        )
    df = pd.read_csv(path, index_col=0).dropna()
    y = df["SeriousDlqin2yrs"].astype(int).values
    X = df.drop(columns=["SeriousDlqin2yrs"]).values.astype(np.float32)
    return X, y


def load_compas(data_dir: str = "data") -> tuple[np.ndarray, np.ndarray]:
    """COMPAS (ProPublica).  Binary: two_year_recid."""
    path = os.path.join(data_dir, "compas-scores-two-years.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found.\n"
            "Download from https://github.com/propublica/compas-analysis"
        )
    df = pd.read_csv(path)
    keep_cols = ["age", "c_charge_degree", "race", "sex", "priors_count",
                 "days_b_screening_arrest", "decile_score", "two_year_recid"]
    df = df[keep_cols].dropna()
    cat_cols = ["c_charge_degree", "race", "sex"]
    df = pd.get_dummies(df, columns=cat_cols)
    y = df["two_year_recid"].astype(int).values
    X = df.drop(columns=["two_year_recid"]).values.astype(np.float32)
    return X, y


DATASET_LOADERS = {
    "adult": load_adult,
    "heloc": load_heloc,
    "gmsc": load_gmsc,
    "compas": load_compas,
}


# ---------------------------------------------------------------------------
# Single experiment run
# ---------------------------------------------------------------------------

def run_one(
    dataset_name: str,
    num_layers: int,
    data_dir: str = "data",
    device: str = "cpu",
    n_eval: int = N_EVAL_SAMPLES,
    n_repeat: int = N_REPEAT,
) -> dict:
    """Run RA-MD on one dataset+architecture pair, return averaged metrics."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name.upper()}  |  Model-{num_layers}")
    print(f"{'='*60}")

    loader = DATASET_LOADERS[dataset_name]
    X, y = loader(data_dir)

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    all_metrics = {"Dist": [], "LOF": [], "KNN-Dist": []}

    for rep in range(n_repeat):
        set_seed(SEED + rep)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                   random_state=SEED + rep, stratify=y)
        X_tr_t = torch.tensor(X_tr)
        y_tr_t = torch.tensor(y_tr, dtype=torch.long)

        # Build RA-MD
        ramd = RAMD(
            input_dim=X_tr.shape[1],
            num_classes=int(y.max()) + 1,
            num_layers=num_layers,
            top_T=1,
            eta=0.5,
            device=device,
        )
        ramd.train_model(X_tr_t, y_tr_t, num_epochs=100)
        ramd.build(X_tr_t, y_tr_t, source_class=0, target_class=1)

        # Sample evaluation instances (correctly classified, class 0)
        ramd.model.eval()
        with torch.no_grad():
            preds = ramd.model(torch.tensor(X_te).to(device)).argmax(1).cpu().numpy()
        eval_mask = (preds == 0) & (y_te == 0)
        eval_idx = np.where(eval_mask)[0][:n_eval]
        if len(eval_idx) == 0:
            print("  No valid eval instances found; skipping repeat.")
            continue

        x_ins = X_te[eval_idx]
        cfs = []
        for x in x_ins:
            cf = ramd.explain(
                torch.tensor(x), source_class=0, target_class=1,
                stage1_steps=500, stage2_steps=500
            ).cpu().numpy()
            cfs.append(cf)
        cfs = np.stack(cfs)

        metrics = ramd.evaluate(x_ins, cfs, X_tr)
        print(f"  Rep {rep+1}: Dist={metrics['Dist'][0]:.3f}  "
              f"LOF={metrics['LOF'][0]:.3f}  KNN-Dist={metrics['KNN-Dist'][0]:.3f}")

        for k in all_metrics:
            all_metrics[k].append(metrics[k][0])

    result = {}
    for k, vals in all_metrics.items():
        result[k] = (np.mean(vals), np.std(vals))
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RA-MD reproduction experiments")
    parser.add_argument("--dataset", type=str, default="all",
                        choices=["all", "adult", "heloc", "gmsc", "compas"])
    parser.add_argument("--model_layers", type=int, default=0,
                        help="3, 5, or 8. 0 = all three architectures.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_eval", type=int, default=N_EVAL_SAMPLES)
    parser.add_argument("--n_repeat", type=int, default=N_REPEAT)
    args = parser.parse_args()

    datasets = list(DATASET_LOADERS.keys()) if args.dataset == "all" else [args.dataset]
    layer_configs = [3, 5, 8] if args.model_layers == 0 else [args.model_layers]

    os.makedirs("results", exist_ok=True)
    rows = []

    for ds in datasets:
        for nl in layer_configs:
            try:
                metrics = run_one(ds, nl, data_dir=args.data_dir,
                                  device=args.device,
                                  n_eval=args.n_eval, n_repeat=args.n_repeat)
                row = {"Dataset": ds, "Model": f"Model-{nl}"}
                for k, (mean, std) in metrics.items():
                    row[k] = f"{mean:.2f} ± {std:.2f}"
                rows.append(row)
                print(f"\nResult: {row}")
            except FileNotFoundError as e:
                print(f"[SKIP] {e}")

    if rows:
        df = pd.DataFrame(rows)
        out_path = "results/ramd_results.csv"
        df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
