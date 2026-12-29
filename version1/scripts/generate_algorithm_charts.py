"""
Generate dedicated 300-DPI Swiss-Editorial 1x3 diagnostic figures for each of
the 10 anomaly detection & imbalanced classification algorithms in
assets/charts/algorithms/<algo_filename>.png using the exact leak-free Step 13
stratified split (seed=42) on data/creditcard.csv.

Each figure contains:
  Panel A: Test Confusion Matrix (N=56,746; 95 frauds) at Val-tuned F1 cutoff
  Panel B: Real Precision-Recall Curve (exact PR-AUC & operating point)
  Panel C: Real ROC Curve (exact ROC-AUC & operating point)
"""

from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler

import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
OUT_DIR = ROOT / "assets" / "charts" / "algorithms"

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Strict 4-Color Swiss Editorial Palette
HEX_CANVAS = "#FAF9F6"
HEX_CHARCOAL = "#1E293B"
HEX_SLATE = "#64748B"
HEX_HAIRLINE = "#CBD5E1"
HEX_SLATE_BLUE = "#1E3A5F"
HEX_CRIMSON = "#C83E37"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": HEX_CANVAS,
    "axes.facecolor": HEX_CANVAS,
    "savefig.facecolor": HEX_CANVAS,
    "axes.edgecolor": HEX_HAIRLINE,
    "axes.linewidth": 0.9,
    "axes.labelcolor": HEX_CHARCOAL,
    "text.color": HEX_CHARCOAL,
    "xtick.color": HEX_SLATE,
    "ytick.color": HEX_SLATE,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HEX_HAIRLINE)
    ax.spines["bottom"].set_color(HEX_HAIRLINE)


def tune_threshold_f1(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_val, val_scores)
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1s))])


def plot_algo_diagnostics(
    filename: str,
    title: str,
    paradigm: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    is_winner: bool = False,
):
    thr = tune_threshold_f1(y_val, val_scores)
    y_pred = (test_scores >= thr).astype(int)

    pr_auc = float(average_precision_score(y_test, test_scores))
    roc_auc = float(roc_auc_score(y_test, test_scores))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    prec_op = float(precision_score(y_test, y_pred, zero_division=0))
    rec_op = float(recall_score(y_test, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr_op = fp / (fp + tn)

    accent = HEX_CRIMSON if is_winner else HEX_SLATE_BLUE

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.85), dpi=300)

    # -------------------------------------------------------------------------
    # Panel A: Confusion Matrix
    # -------------------------------------------------------------------------
    ax1.set_xlim(0, 2)
    ax1.set_ylim(0, 2)
    ax1.set_xticks([0.5, 1.5])
    ax1.set_xticklabels(["Pred: Legit", "Pred: Fraud"], fontsize=8.8, fontweight="bold", color=HEX_CHARCOAL)
    ax1.set_yticks([0.5, 1.5])
    ax1.set_yticklabels(["Actual: Fraud", "Actual: Legit"], fontsize=8.8, fontweight="bold", color=HEX_CHARCOAL)
    ax1.tick_params(length=0)
    for s in ax1.spines.values():
        s.set_visible(False)

    cells = [
        (0, 1, tn, "TN"),
        (1, 1, fp, "FP"),
        (0, 0, fn, "FN"),
        (1, 0, tp, "TP"),
    ]
    for cx, cy, val, tag in cells:
        if tag == "TP":
            fc, tc = accent, "#FFFFFF"
        elif tag == "FN" and fn > tp:
            fc, tc = HEX_CRIMSON, "#FFFFFF"
        elif tag == "FP" and fp >= 50:
            fc, tc = "#F5DDD9", HEX_CRIMSON
        elif tag == "TN":
            fc, tc = "#E8EEF5", HEX_SLATE_BLUE
        else:
            fc, tc = "#F1F5F9", HEX_SLATE
        rect = plt.Rectangle((cx + 0.04, cy + 0.04), 0.92, 0.92, facecolor=fc, edgecolor=HEX_CANVAS, lw=2)
        ax1.add_patch(rect)
        ax1.text(cx + 0.5, cy + 0.58, f"{val:,}", ha="center", va="center", fontsize=13, fontweight="bold", color=tc)
        ax1.text(cx + 0.5, cy + 0.27, tag, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)

    ax1.set_title("A. Test Confusion Matrix", loc="left", pad=10)
    ax1.text(1.0, -0.22, f"F1={f1:.4f} | Prec={prec_op:.3f} | Rec={rec_op:.3f}",
             ha="center", va="top", fontsize=8.4, fontweight="bold", color=accent)

    # -------------------------------------------------------------------------
    # Panel B: Precision-Recall Curve
    # -------------------------------------------------------------------------
    prec_c, rec_c, _ = precision_recall_curve(y_test, test_scores)
    ax2.plot(rec_c, prec_c, color=accent, lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    ax2.fill_between(rec_c, prec_c, 0, color=accent, alpha=0.10)
    ax2.axhline(y_test.mean(), color=HEX_SLATE, ls="--", lw=1.0, label="Random (0.0017)")
    ax2.scatter([rec_op], [prec_op], color=HEX_CRIMSON, s=55, zorder=5,
                edgecolors=HEX_CANVAS, linewidths=1.0, label=f"Val F1 Cutoff (F1={f1:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    despine(ax2)
    ax2.grid(True, linestyle="--", alpha=0.35, color=HEX_HAIRLINE)
    ax2.set_xlabel("Recall", fontweight="bold")
    ax2.set_ylabel("Precision", fontweight="bold")
    ax2.set_title(f"B. Precision-Recall Curve (AP = {pr_auc:.4f})", loc="left", pad=10)
    leg_loc = "lower left" if pr_auc >= 0.50 else "upper right"
    ax2.legend(frameon=False, fontsize=8.0, loc=leg_loc)

    # -------------------------------------------------------------------------
    # Panel C: ROC Curve
    # -------------------------------------------------------------------------
    fpr_c, tpr_c, _ = roc_curve(y_test, test_scores)
    ax3.plot(fpr_c, tpr_c, color=accent, lw=2.2, label=f"ROC-AUC = {roc_auc:.4f}")
    ax3.plot([0, 1], [0, 1], color=HEX_HAIRLINE, ls="--", lw=1.1, label="Random (0.500)")
    ax3.scatter([fpr_op], [rec_op], color=HEX_CRIMSON, s=55, zorder=5,
                edgecolors=HEX_CANVAS, linewidths=1.0, label=f"Cutoff (TPR={rec_op:.2f})")
    ax3.set_xlim(-0.02, 1.02)
    ax3.set_ylim(-0.02, 1.05)
    despine(ax3)
    ax3.grid(True, linestyle="--", alpha=0.35, color=HEX_HAIRLINE)
    ax3.set_xlabel("False Positive Rate", fontweight="bold")
    ax3.set_ylabel("True Positive Rate (Recall)", fontweight="bold")
    ax3.set_title(f"C. ROC Curve (AUC = {roc_auc:.4f})", loc="left", pad=10)
    ax3.legend(frameon=False, fontsize=8.0, loc="lower right")

    fig.suptitle(f"{title}  ({paradigm})  —  Leak-Free Test Evaluation (N = 56,746 | 95 Frauds)",
                 fontsize=11.8, fontweight="bold", color=HEX_CHARCOAL, y=0.99)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93], w_pad=2.0)

    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out_path.name:30s} | PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | F1={f1:.4f} | TP={tp} FP={fp} FN={fn}", flush=True)


class Autoencoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(16, 8), nn.SiLU(),
            nn.Linear(8, 16), nn.SiLU(),
            nn.Linear(16, in_dim),
        )

    def forward(self, x):
        return self.net(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.85, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        return (alpha_t * (1.0 - pt).pow(self.gamma) * bce).mean()


class FraudMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = df[feature_cols].copy()
    y = df["Class"].to_numpy(dtype=int)

    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=SEED)
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(X_temp_raw, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

    # Leak-free Time & Amount scaling
    sup_sc = RobustScaler()
    X_train_sup, X_val_sup, X_test_sup = X_train_raw.copy(), X_val_raw.copy(), X_test_raw.copy()
    X_train_sup[["Time", "Amount"]] = sup_sc.fit_transform(X_train_raw[["Time", "Amount"]])
    X_val_sup[["Time", "Amount"]] = sup_sc.transform(X_val_raw[["Time", "Amount"]])
    X_test_sup[["Time", "Amount"]] = sup_sc.transform(X_test_raw[["Time", "Amount"]])

    normal_mask = y_train == 0
    semi_sc = RobustScaler()
    X_train_norm = X_train_raw.loc[normal_mask].copy()
    X_val_semi, X_test_semi = X_val_raw.copy(), X_test_raw.copy()
    X_train_norm[["Time", "Amount"]] = semi_sc.fit_transform(X_train_raw.loc[normal_mask, ["Time", "Amount"]])
    X_val_semi[["Time", "Amount"]] = semi_sc.transform(X_val_raw[["Time", "Amount"]])
    X_test_semi[["Time", "Amount"]] = semi_sc.transform(X_test_raw[["Time", "Amount"]])

    # 01. Isolation Forest
    iso = IsolationForest(n_estimators=300, max_samples=256, contamination=0.0017, max_features=1.0, n_jobs=-1, random_state=SEED)
    iso.fit(X_train_norm)
    plot_algo_diagnostics("01_IsolationForest.png", "01. Isolation Forest", "Semi-Supervised",
                          y_val, -iso.decision_function(X_val_semi), y_test, -iso.decision_function(X_test_semi))

    # 02. Deep Autoencoder
    ae_sc = RobustScaler()
    X_ae_tr = ae_sc.fit_transform(X_train_norm.to_numpy(dtype=np.float32))
    X_ae_val = ae_sc.transform(X_val_semi.to_numpy(dtype=np.float32))
    X_ae_te = ae_sc.transform(X_test_semi.to_numpy(dtype=np.float32))

    torch.manual_seed(SEED)
    ae = Autoencoder(X_ae_tr.shape[1]).to(DEVICE)
    ae_opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    ae_crit = nn.SmoothL1Loss()
    ae_loader = DataLoader(TensorDataset(torch.tensor(X_ae_tr, dtype=torch.float32)), batch_size=512, shuffle=True)
    for _ in range(25):
        ae.train()
        for (xb,) in ae_loader:
            xb = xb.to(DEVICE)
            loss = ae_crit(ae(xb), xb)
            ae_opt.zero_grad()
            loss.backward()
            ae_opt.step()

    @torch.no_grad()
    def ae_score(arr):
        ae.eval()
        out = []
        for i in range(0, len(arr), 4096):
            xt = torch.tensor(arr[i : i + 4096], dtype=torch.float32, device=DEVICE)
            out.append(torch.mean(torch.abs(xt - ae(xt)), dim=1).cpu().numpy())
        return np.concatenate(out)

    plot_algo_diagnostics("02_DeepAutoencoder.png", "02. Deep Autoencoder", "Semi-Supervised",
                          y_val, ae_score(X_ae_val), y_test, ae_score(X_ae_te))

    # 03. Gaussian Mixture Model
    qt = QuantileTransformer(output_distribution="normal", subsample=50_000, random_state=SEED)
    X_gmm_tr = qt.fit_transform(X_train_norm)
    gmm = GaussianMixture(n_components=5, covariance_type="full", reg_covar=1e-5, max_iter=200, random_state=SEED)
    gmm.fit(X_gmm_tr)
    plot_algo_diagnostics("03_GaussianMixtureModel.png", "03. Gaussian Mixture Model", "Semi-Supervised",
                          y_val, -gmm.score_samples(qt.transform(X_val_semi)), y_test, -gmm.score_samples(qt.transform(X_test_semi)))

    # 04. Local Outlier Factor
    lof_sc = RobustScaler()
    X_lof_tr = lof_sc.fit_transform(X_train_norm)
    rng = np.random.default_rng(SEED)
    ref_idx = rng.choice(len(X_lof_tr), size=min(30_000, len(X_lof_tr)), replace=False)
    lof = LocalOutlierFactor(n_neighbors=35, novelty=True, metric="manhattan", contamination=0.0017, n_jobs=-1)
    lof.fit(X_lof_tr[ref_idx])
    plot_algo_diagnostics("04_LocalOutlierFactor.png", "04. Local Outlier Factor", "Semi-Supervised",
                          y_val, -lof.decision_function(lof_sc.transform(X_val_semi)),
                          y_test, -lof.decision_function(lof_sc.transform(X_test_semi)))

    # 05. SGD One-Class SVM
    ocsvm = make_pipeline(
        RobustScaler(),
        Nystroem(kernel="rbf", gamma=0.03, n_components=400, random_state=SEED),
        SGDOneClassSVM(nu=0.01, max_iter=1000, tol=1e-4, random_state=SEED),
    )
    ocsvm.fit(X_train_norm)
    plot_algo_diagnostics("05_SGDOneClassSVM.png", "05. Scalable One-Class SVM", "Semi-Supervised",
                          y_val, -ocsvm.decision_function(X_val_semi), y_test, -ocsvm.decision_function(X_test_semi))

    # 06. LightGBM (#1 Winner)
    lgbm = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=20.0,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1,
    )
    lgbm.fit(X_train_sup, y_train, eval_set=[(X_val_sup, y_val)], eval_metric="average_precision",
             callbacks=[lgb.early_stopping(50, verbose=False)])
    plot_algo_diagnostics("06_LightGBM.png", "06. LightGBM (#1 Winner)", "Supervised",
                          y_val, lgbm.predict_proba(X_val_sup)[:, 1], y_test, lgbm.predict_proba(X_test_sup)[:, 1],
                          is_winner=True)

    # 07. XGBoost
    xgb = XGBClassifier(
        n_estimators=1500, learning_rate=0.03, max_depth=5, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20.0, max_delta_step=2,
        reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", eval_metric="aucpr",
        early_stopping_rounds=50, n_jobs=-1, random_state=SEED,
    )
    xgb.fit(X_train_sup, y_train, eval_set=[(X_val_sup, y_val)], verbose=False)
    plot_algo_diagnostics("07_XGBoost.png", "07. XGBoost", "Supervised",
                          y_val, xgb.predict_proba(X_val_sup)[:, 1], y_test, xgb.predict_proba(X_test_sup)[:, 1])

    # 08. CatBoost
    cb = CatBoostClassifier(
        iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        class_weights=[1.0, 20.0], eval_metric="PRAUC", early_stopping_rounds=50,
        random_seed=SEED, thread_count=-1, verbose=False,
    )
    cb.fit(X_train_sup, y_train, eval_set=(X_val_sup, y_val), use_best_model=True)
    plot_algo_diagnostics("08_CatBoost.png", "08. CatBoost", "Supervised",
                          y_val, cb.predict_proba(X_val_sup)[:, 1], y_test, cb.predict_proba(X_test_sup)[:, 1])

    # 09. Balanced Random Forest
    brf = BalancedRandomForestClassifier(
        n_estimators=400, max_depth=14, min_samples_leaf=3, max_features="sqrt",
        sampling_strategy=0.1, replacement=True, bootstrap=False, n_jobs=-1, random_state=SEED,
    )
    brf.fit(X_train_sup, y_train)
    plot_algo_diagnostics("09_BalancedRandomForest.png", "09. Balanced Random Forest", "Supervised",
                          y_val, brf.predict_proba(X_val_sup)[:, 1], y_test, brf.predict_proba(X_test_sup)[:, 1])

    # 10. Focal-Loss MLP
    mlp_sc = RobustScaler()
    X_mlp_tr = mlp_sc.fit_transform(X_train_sup.to_numpy(dtype=np.float32))
    X_mlp_val = mlp_sc.transform(X_val_sup.to_numpy(dtype=np.float32))
    X_mlp_te = mlp_sc.transform(X_test_sup.to_numpy(dtype=np.float32))

    torch.manual_seed(SEED)
    mlp = FraudMLP(X_mlp_tr.shape[1]).to(DEVICE)
    mlp_crit = FocalLoss(alpha=0.85, gamma=2.0)
    mlp_opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    mlp_loader = DataLoader(
        TensorDataset(torch.tensor(X_mlp_tr, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=1024, shuffle=True,
    )
    best_ap, best_state = -1.0, None
    X_mlp_val_t = torch.tensor(X_mlp_val, dtype=torch.float32, device=DEVICE)
    for _ in range(25):
        mlp.train()
        for xb, yb in mlp_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = mlp_crit(mlp(xb), yb)
            mlp_opt.zero_grad()
            loss.backward()
            mlp_opt.step()
        mlp.eval()
        with torch.no_grad():
            vp = torch.sigmoid(mlp(X_mlp_val_t)).cpu().numpy()
        ap = average_precision_score(y_val, vp)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        val_sc = torch.sigmoid(mlp(X_mlp_val_t)).cpu().numpy()
        test_sc = torch.sigmoid(mlp(torch.tensor(X_mlp_te, dtype=torch.float32, device=DEVICE))).cpu().numpy()

    plot_algo_diagnostics("10_FocalLossMLP.png", "10. Focal-Loss MLP", "Supervised",
                          y_val, val_sc, y_test, test_sc)

    print(f"All 10 algorithm diagnostic charts generated in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
