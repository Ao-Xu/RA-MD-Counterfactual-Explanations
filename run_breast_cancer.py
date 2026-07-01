"""
Quick end-to-end run of RA-MD on sklearn breast_cancer dataset.

No external data download needed.
Usage:
    python run_breast_cancer.py
"""
import os, sys, time
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from ramd import RAMD
from ramd.metrics import evaluate_batch

SEED = 42
N_EVAL = 30          # 评估样本数
N_REPEAT = 3         # 重复次数
DEVICE = "cuda"

def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ── 加载数据 ──────────────────────────────────────────────────────────────────
print("Loading breast_cancer dataset ...")
bc = load_breast_cancer()
X_raw, y_raw = bc.data.astype(np.float32), bc.target.astype(int)
print(f"  Shape: {X_raw.shape}  Classes: {np.bincount(y_raw)} "
      f"({bc.target_names[0]}=0 malignant, {bc.target_names[1]}=1 benign)")

scaler = StandardScaler()
X = scaler.fit_transform(X_raw).astype(np.float32)

all_dist, all_lof, all_knn = [], [], []

for rep in range(N_REPEAT):
    print(f"\n{'─'*55}")
    print(f"  Repeat {rep+1}/{N_REPEAT}  (seed={SEED+rep})")
    print(f"{'─'*55}")
    set_seed(SEED + rep)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_raw, test_size=0.2, random_state=SEED+rep, stratify=y_raw)

    X_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    # ── 构建 RA-MD ──────────────────────────────────────────────────────────
    ramd = RAMD(
        input_dim=X_tr.shape[1],
        num_classes=2,
        num_layers=3,      # Section 5.1.2: Model-3
        top_T=1,
        eta=0.5,
        device=DEVICE,
    )

    print("\n[1/3] Training black-box FCNN ...")
    t0 = time.time()
    ramd.train_model(X_tr_t, y_tr_t, num_epochs=100, lr=1e-3, batch_size=64)
    print(f"      Done in {time.time()-t0:.1f}s")

    # 测试集准确率
    ramd.model.eval()
    with torch.no_grad():
        preds_all = ramd.model(torch.tensor(X_te).to(DEVICE)).argmax(1).cpu().numpy()
    acc = (preds_all == y_te).mean()
    print(f"      Test accuracy: {acc*100:.1f}%")

    print("\n[2/3] Building RA-MD (KFD + WDVR + WGAN) ...")
    t0 = time.time()
    ramd.build(X_tr_t, y_tr_t, source_class=0, target_class=1)
    print(f"      Done in {time.time()-t0:.1f}s")
    print(f"      Selected layers : {ramd.selected_layers}")
    print(f"      Lambda range    : [{ramd.Lambda.min():.4f}, {ramd.Lambda.max():.4f}]")

    # ── 评估样本：取 class-0 且预测正确的样本 ──────────────────────────────
    eval_mask = (preds_all == 0) & (y_te == 0)
    eval_idx  = np.where(eval_mask)[0][:N_EVAL]
    print(f"\n[3/3] Generating {len(eval_idx)} counterfactuals ...")

    cfs = []
    t0 = time.time()
    for i, idx in enumerate(eval_idx):
        cf = ramd.explain(
            torch.tensor(X_te[idx]),
            source_class=0, target_class=1,
            stage1_steps=1000, stage2_steps=1000,
        ).cpu().numpy()
        cfs.append(cf)
        if (i+1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"      {i+1}/{len(eval_idx)}  ({elapsed:.0f}s elapsed)")

    cfs = np.stack(cfs)
    x_ins = X_te[eval_idx]

    # 过滤含 NaN 的反事实
    valid = ~np.isnan(cfs).any(axis=1)
    n_nan = (~valid).sum()
    if n_nan > 0:
        print(f"  [WARN] {n_nan} CFs含NaN，已过滤")
    cfs, x_ins_valid = cfs[valid], x_ins[valid]

    # 验证分类翻转率
    with torch.no_grad():
        cf_preds = ramd.model(torch.tensor(cfs, dtype=torch.float32).to(DEVICE)).argmax(1).cpu().numpy()
    flip_rate = (cf_preds == 1).mean()

    metrics = evaluate_batch(x_ins_valid, cfs, X_tr)
    print(f"\n  ── Results ──────────────────────────────────────")
    print(f"  Flip rate         : {flip_rate*100:.1f}%")
    print(f"  Dist   (↓)        : {metrics['Dist'][0]:.4f} ± {metrics['Dist'][1]:.4f}")
    print(f"  LOF    (≈1)       : {metrics['LOF'][0]:.4f} ± {metrics['LOF'][1]:.4f}")
    print(f"  KNN-Dist (↓)      : {metrics['KNN-Dist'][0]:.4f} ± {metrics['KNN-Dist'][1]:.4f}")

    all_dist.append(metrics['Dist'][0])
    all_lof .append(metrics['LOF'][0])
    all_knn .append(metrics['KNN-Dist'][0])

# ── 汇总 ─────────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  Final ({N_REPEAT} repeats, breast_cancer, Model-3)")
print(f"{'='*55}")
print(f"  Dist     : {np.mean(all_dist):.4f} ± {np.std(all_dist):.4f}")
print(f"  LOF      : {np.mean(all_lof ):.4f} ± {np.std(all_lof ):.4f}")
print(f"  KNN-Dist : {np.mean(all_knn ):.4f} ± {np.std(all_knn ):.4f}")
print()
