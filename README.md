# Credit Card Anomaly Detection (`creditcard.csv`)

An end-to-end, leak-free Exploratory Data Analysis (EDA), 10-algorithm imbalanced anomaly detection benchmark, and executive teaching presentation built on `284,807` European credit card transactions (`492` frauds; `577.88 : 1` imbalance ratio).

---

## Project Structure

```text
.
├── README.md                                        # Project overview, navigation map & benchmark summary
├── .gitignore                                       # Excludes creditcard.csv (>100MB), catboost_info/, __pycache__/
├── data/
│   └── creditcard.csv                               # Local dataset (ignored by Git)
├── reports/
│   ├── 20261222.md                                  # Complete EDA report (31-feature stats, distributions, correlations)
│   ├── 20261222B.md                                 # End-to-end execution log, commands & deliverables inventory
│   ├── benchmark_leaderboard.md                     # Formatted 10-algorithm real benchmark leaderboard
│   └── benchmark_results.csv                        # Machine-readable benchmark results
├── algorithms/
│   ├── 01_IsolationForest.md                        # Isolation Forest (Semi-Supervised)
│   ├── 02_DeepAutoencoder.md                        # Deep Autoencoder (Semi-Supervised, PyTorch)
│   ├── 03_GaussianMixtureModel.md                   # Gaussian Mixture Model (Semi-Supervised)
│   ├── 04_LocalOutlierFactor.md                     # Local Outlier Factor (Semi-Supervised)
│   ├── 05_SGDOneClassSVM.md                         # Scalable One-Class SVM (Semi-Supervised)
│   ├── 06_LightGBM.md                               # LightGBM (Supervised — #1 Overall Winner)
│   ├── 07_XGBoost.md                                # XGBoost (Supervised — Highest Precision)
│   ├── 08_CatBoost.md                               # CatBoost (Supervised — Highest Recall & Fastest GBDT)
│   ├── 09_BalancedRandomForest.md                   # Balanced Random Forest (Supervised)
│   └── 10_FocalLossMLP.md                           # Focal-Loss MLP (Supervised, PyTorch)
├── scripts/
│   ├── run_eda.py                                   # Reproducible EDA summary script
│   ├── benchmark_all_models.py                      # Leak-free 10-algorithm benchmark runner
│   ├── generate_algorithm_charts.py                 # Generates 10 per-algorithm 300-DPI diagnostic panels
│   └── generate_presentation.py                     # Generates 300-DPI editorial charts & executive PPTX
├── presentation/
│   └── CreditCard_Anomaly_Detection.pptx            # 13-slide Swiss-editorial executive teaching presentation
└── assets/charts/
    ├── eda/                                         # EDA visualizations (imbalance, Amount/Time, top features)
    ├── algorithms/                                  # 10 per-algorithm 1x3 diagnostic charts + taxonomy/overviews
    └── benchmark/                                   # Confusion matrix paradox, real ROC/PR curves, leaderboard, frontier
```

---

## Quick Navigation

- **Reports:** [Full EDA Report](reports/20261222.md) · [Benchmark Leaderboard](reports/benchmark_leaderboard.md) · [Benchmark CSV](reports/benchmark_results.csv) · [Execution Log](reports/20261222B.md)
- **Presentation:** [CreditCard_Anomaly_Detection.pptx](presentation/CreditCard_Anomaly_Detection.pptx)
- **Scripts:** [run_eda.py](scripts/run_eda.py) · [benchmark_all_models.py](scripts/benchmark_all_models.py) · [generate_algorithm_charts.py](scripts/generate_algorithm_charts.py) · [generate_presentation.py](scripts/generate_presentation.py)
- **Semi-Supervised Guides:** [01 Isolation Forest](algorithms/01_IsolationForest.md) · [02 Deep Autoencoder](algorithms/02_DeepAutoencoder.md) · [03 GMM](algorithms/03_GaussianMixtureModel.md) · [04 LOF](algorithms/04_LocalOutlierFactor.md) · [05 SGD OC-SVM](algorithms/05_SGDOneClassSVM.md)
- **Supervised Guides:** [06 LightGBM](algorithms/06_LightGBM.md) · [07 XGBoost](algorithms/07_XGBoost.md) · [08 CatBoost](algorithms/08_CatBoost.md) · [09 Balanced RF](algorithms/09_BalancedRandomForest.md) · [10 Focal-Loss MLP](algorithms/10_FocalLossMLP.md)

---

## Final 10-Algorithm Real Benchmark Leaderboard

Evaluated on deduplicated `creditcard.csv` (**`283,726` unique rows**; `598.84 : 1` imbalance) using a leak-free stratified **60 / 20 / 20 Train / Val / Test split** (`seed=42`), `RobustScaler` fit strictly on training data, and F1 operating thresholds tuned exclusively on Validation (`56,745` rows) before scoring the untouched Test split (`56,746` rows, `95` true frauds).

| Rank | Algorithm | Paradigm | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Time (s) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **1** | **[06. LightGBM](algorithms/06_LightGBM.md)** | Supervised | **0.8578** | **0.9848** | **0.8636** | 0.9383 | 0.8000 | `76 / 5 / 19` | `9.75` |
| 2 | **[10. Focal-Loss MLP](algorithms/10_FocalLossMLP.md)** | Supervised | **0.8561** | 0.9586 | 0.8182 | 0.8889 | 0.7579 | `72 / 9 / 23` | `94.00` |
| 3 | **[07. XGBoost](algorithms/07_XGBoost.md)** | Supervised | **0.8514** | 0.9805 | 0.8588 | **0.9733** | 0.7684 | `73 / 2 / 22` | `10.48` |
| 4 | **[08. CatBoost](algorithms/08_CatBoost.md)** | Supervised | **0.8240** | 0.9786 | 0.8387 | 0.8571 | **0.8211** | `78 / 13 / 17` | `9.40` |
| 5 | **[09. Balanced RF](algorithms/09_BalancedRandomForest.md)** | Supervised | **0.8007** | 0.9786 | 0.8132 | 0.8506 | 0.7789 | `74 / 13 / 21` | `12.85` |
| 6 | **[03. GMM](algorithms/03_GaussianMixtureModel.md)** | Semi-Supervised | **0.6943** | 0.9640 | 0.8242 | 0.8621 | 0.7895 | `75 / 12 / 20` | `25.42` |
| 7 | **[04. Local Outlier Factor](algorithms/04_LocalOutlierFactor.md)** | Semi-Supervised | **0.4274** | 0.9509 | 0.5424 | 0.5854 | 0.5053 | `48 / 34 / 47` | `59.88` |
| 8 | **[02. Deep Autoencoder](algorithms/02_DeepAutoencoder.md)** | Semi-Supervised | **0.1313** | 0.9527 | 0.2235 | 0.1521 | 0.4211 | `40 / 223 / 55` | `78.15` |
| 9 | **[01. Isolation Forest](algorithms/01_IsolationForest.md)** | Semi-Supervised | **0.1196** | 0.9523 | 0.2230 | 0.1642 | 0.3474 | `33 / 168 / 62` | `5.98` |
| 10 | **[05. SGD One-Class SVM](algorithms/05_SGDOneClassSVM.md)** | Semi-Supervised | **0.0990** | 0.9453 | 0.1800 | 0.1171 | 0.3895 | `37 / 279 / 58` | `6.69` |

### Benchmark Visualizations

![10-Algorithm PR-AUC Leaderboard](assets/charts/benchmark/s11_leaderboard_prauc.png)

![PR-AUC vs. Execution Time Efficiency Frontier](assets/charts/benchmark/s12_speed_vs_prauc.png)

---

## Reproducing Locally

```powershell
# 1. Place creditcard.csv in data/creditcard.csv
# 2. Install required packages
pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost imbalanced-learn torch matplotlib seaborn python-pptx

# 3. Run EDA, 10-algorithm benchmark, per-algorithm diagnostic charts, and executive presentation
python scripts/run_eda.py
python scripts/benchmark_all_models.py
python scripts/generate_algorithm_charts.py
python scripts/generate_presentation.py
```
