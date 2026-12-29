# Credit Card Anomaly Detection — 10-Algorithm Benchmark Leaderboard

## Experimental Setup (Leak-Free Protocol)
- **Dataset:** `creditcard.csv` deduplicated from `284,807` to **`283,726` unique rows** (`283,253` legitimate, `473` fraud; ratio `598.84 : 1`).
- **Stratified Split (60 / 20 / 20, `seed=42`):**
  - Train: `170,235` rows (`284` fraud)
  - Validation: `56,745` rows (`94` fraud) — used strictly for early stopping and F1 threshold selection
  - Test: `56,746` rows (`95` fraud) — held out for final evaluation only
- **Leak-Free Scaling:** `Time` and `Amount` scaled with `RobustScaler` fit strictly on the training split (and strictly on `Class == 0` training rows for semi-supervised models).
- **Hardware:** PyTorch device = `cuda`.

## Benchmark Leaderboard (Ranked by Test PR-AUC)

| Rank | Algorithm | Paradigm | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP | FP | FN | Execution Time (s) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **06. LightGBM** | Supervised | **0.8578** | 0.9848 | 0.8636 | 0.9383 | 0.8000 | 76 | 5 | 19 | 9.75 |
| 2 | **10. Focal-Loss MLP** | Supervised | **0.8561** | 0.9586 | 0.8182 | 0.8889 | 0.7579 | 72 | 9 | 23 | 94.00 |
| 3 | **07. XGBoost** | Supervised | **0.8514** | 0.9805 | 0.8588 | 0.9733 | 0.7684 | 73 | 2 | 22 | 10.48 |
| 4 | **08. CatBoost** | Supervised | **0.8240** | 0.9786 | 0.8387 | 0.8571 | 0.8211 | 78 | 13 | 17 | 9.40 |
| 5 | **09. Balanced RF** | Supervised | **0.8007** | 0.9786 | 0.8132 | 0.8506 | 0.7789 | 74 | 13 | 21 | 12.85 |
| 6 | **03. GMM** | Semi-Supervised | **0.6943** | 0.9640 | 0.8242 | 0.8621 | 0.7895 | 75 | 12 | 20 | 25.42 |
| 7 | **04. Local Outlier Factor** | Semi-Supervised | **0.4274** | 0.9509 | 0.5424 | 0.5854 | 0.5053 | 48 | 34 | 47 | 59.88 |
| 8 | **02. Deep Autoencoder** | Semi-Supervised | **0.1313** | 0.9527 | 0.2235 | 0.1521 | 0.4211 | 40 | 223 | 55 | 78.15 |
| 9 | **01. Isolation Forest** | Semi-Supervised | **0.1196** | 0.9523 | 0.2230 | 0.1642 | 0.3474 | 33 | 168 | 62 | 5.98 |
| 10 | **05. SGD One-Class SVM** | Semi-Supervised | **0.0990** | 0.9453 | 0.1800 | 0.1171 | 0.3895 | 37 | 279 | 58 | 6.69 |

## Benchmark Visualizations

![10-Algorithm PR-AUC Leaderboard](../assets/charts/benchmark/s11_leaderboard_prauc.png)

![PR-AUC vs. Execution Time Efficiency Frontier](../assets/charts/benchmark/s12_speed_vs_prauc.png)

## Notes
- **PR-AUC (Average Precision)** is the primary ranking metric; random baseline on the test set is `0.0017`.
- **F1-Score, Precision, Recall, TP, FP, FN** are evaluated on the untouched Test split (`95` true frauds) using the threshold that maximized F1 on the Validation split.
- Semi-supervised models (`01`–`05`) were trained exclusively on normal (`Class == 0`) training transactions (`04. Local Outlier Factor` used a `30,000`-row normal reference subsample for tractable runtime).
