# Credit Card Anomaly Detection (`creditcard.csv`) — Version 1 & Version 2

This repository houses two complete, leakage-free machine learning studies on the ULB European Credit Card Fraud dataset (`284,807` transactions → **`283,726` unique deduplicated rows**; `473` unique frauds; **`598.84 : 1`** imbalance ratio).

- **Live Web App (Version 2 — GitHub Pages)**: [https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/](https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/)
- **Interactive Browser Scorer & CSV Scanner**: [https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html](https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html)

---

## Version 1 vs. Version 2 — Key Differences at a Glance

| Dimension | [Version 1 (`version1/`)](version1/README.md) | [Version 2 (`version2/`)](version2/README.md) |
| :--- | :--- | :--- |
| **Core Research Question** | **Unsupervised / Semi-Supervised vs. Supervised** anomaly detection on extreme class skew | **Resampling Regimes (`Original` / `SMOTE` / `ADASYN`) + Dimensionality Reduction (`PCA`, `t-SNE`, `UMAP`) + Production Serving** |
| **Algorithms Evaluated** | **10 models**: 5 Semi-Supervised (`Isolation Forest`, `Deep Autoencoder`, `GMM`, `LOF`, `SGD OC-SVM`) + 5 Supervised (`LightGBM`, `XGBoost`, `CatBoost`, `Balanced RF`, `Focal-Loss MLP`) | **54 total pipelines**: **30 Basic** (`10 supervised algorithms × [Original, SMOTE, ADASYN]`) + **24 Advanced DR** (`PCA-15D/10D/2D`, leakage-free `Parametric t-SNE-2D`, `UMAP-10D/2D` × Top 4 models) |
| **Split & Thresholding** | Stratified `60 / 20 / 20` Train / Val / Test; F1 thresholds tuned strictly on Validation | Stratified `80 / 20` Train / Test; evaluated at both default `0.50` cutoff (exposing Bayes prior shift) and calibrated Optimal F1 + real **USD banking cost simulation** |
| **Top Verified Model** | **LightGBM (Supervised)** — `PR-AUC = 0.8578`, `ROC-AUC = 0.9848`, `F1 = 0.8636` (`9.75s`) | **XGBoost (Original)** — `PR-AUC = 0.8305`, `ROC-AUC = 0.9777`, `Opt-F1 = 0.8538`, cuts holdout loss by **`74.1%`** (`$3,823` vs `$14,766`) |
| **Key Unique Discovery** | Semi-supervised **GMM (`0.6943` PR-AUC, `0.8242` F1)** massively outperforms Isolation Forest (`0.1196`) & Autoencoder (`0.1313`) with zero fraud labels | **SMOTE/ADASYN prior-shift calibration** recovers `+0.40 to +0.71` F1; **UMAP-2D (`0.6377`)** beats linear **PCA-2D (`0.0284`)** by **`22.4×`** on pre-PCA'd `V1–V28` |
| **Web App & API Serving** | Research scripts & static charts only | Handcrafted editorial **Gradio Risk-Desk (`app.py`)**, typed **FastAPI REST API (`api.py`)**, and live **GitHub Pages** static app (`version2/docs/`) |
| **Deliverables & Reports** | 13-slide executive teaching PPTX + Markdown EDA & benchmark reports | **37-slide visual-first editorial PPTX** + **21-page technical Word report (`.docx`)** + 7 algorithm Markdown specs + 26 300-DPI charts + Google Drive archive |

---

## Project 1 Summary — [`version1/`](version1/README.md)

Version 1 establishes a rigorous baseline comparing **5 semi-supervised (normal-only trained) anomaly detectors** against **5 supervised imbalanced classifiers** on `283,726` deduplicated rows:

- **Supervised leaders**: `LightGBM` (`0.8578` PR-AUC, `0.8636` F1), `Focal-Loss MLP` (`0.8561`), `XGBoost` (`0.8514`, highest Precision `0.9733` with only `2` false positives), `CatBoost` (`0.8240`, highest Recall `0.8211`), and `Balanced Random Forest` (`0.8007`).
- **Semi-supervised takeaway**: `Gaussian Mixture Model` (`0.6943` PR-AUC, `0.8242` F1) captures non-trivial fraud density without any fraud labels, whereas `Isolation Forest` (`0.1196`), `Deep Autoencoder` (`0.1313`), and `SGD One-Class SVM` (`0.0990`) suffer severe false-alarm inflation despite >0.94 ROC-AUC.
- **Key artifacts**: [`version1/README.md`](version1/README.md) · [`version1/reports/benchmark_leaderboard.md`](version1/reports/benchmark_leaderboard.md) · [`version1/presentation/CreditCard_Anomaly_Detection.pptx`](version1/presentation/CreditCard_Anomaly_Detection.pptx)

![Version 1 Leaderboard](version1/assets/charts/benchmark/s11_leaderboard_prauc.png)

---

## Project 2 Summary — [`version2/`](version2/README.md)

Version 2 expands the study into a **54-pipeline systematic benchmark** and full **production serving stack**:

- **30 Basic Resampling Variations**: Evaluates `Logistic Regression`, `Gaussian Naive Bayes`, `Decision Tree`, `Random Forest`, `Extra Trees`, `AdaBoost`, `XGBoost`, `LightGBM`, `CatBoost`, and `MLP Neural Net` across `Original`, `SMOTE`, and `ADASYN`.
  - `XGBoost (Original)` leads overall (`0.8305` PR-AUC, `0.8538` Opt-F1, `$3,823` holdout cost vs. `$14,766` no-model loss).
  - `SMOTE` slightly boosts bagging ensembles (`Extra Trees: 0.8085 → 0.8121`; `Random Forest: 0.7941 → 0.8114`) and rescues unregularized leaf-wise `LightGBM` (`0.3317 → 0.7499`, `ADASYN: 0.7556`).
- **24 Advanced Dimensionality Reduction Pipelines**: Evaluates `PCA (15D, 10D, 2D)`, leakage-free `Parametric t-SNE (2D, MLP out-of-sample encoder R² = 0.9688)`, and `UMAP (10D, 2D)` paired with the Top 4 models (`XGBoost`, `CatBoost`, `MLP Neural Net`, `Extra Trees`).
  - Best compressed pipeline: `PCA-10D + CatBoost` (`0.7306` PR-AUC). Best 2D pipeline: `UMAP-2D + Extra Trees` (`0.6377` PR-AUC vs. `0.0284` for `PCA-2D`).
- **Production Stack & Reports**:
  - Live Web App: [https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/](https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/)
  - Local Gradio Risk Desk (`version2/app.py`), FastAPI REST API (`version2/api.py`), 37-slide PPTX (`version2/reports/G140A004_CreditCardAnomalyDetection_Report.pptx`), and 21-page DOCX report (`version2/reports/G140A004_CreditCardAnomalyDetection_Report.docx`).

![Version 2 PR-AUC Matrix](version2/results/charts/04_basic30_prauc_heatmap.png)

![Version 2 2D Manifolds](version2/results/charts/14_dr_2d_manifolds.png)

---

## Quick Navigation & Running Locally

- **Explore Version 1**: See [`version1/README.md`](version1/README.md) for EDA, 10-algorithm semi-supervised vs. supervised scripts, and the 13-slide deck.
- **Explore & Run Version 2**: See [`version2/README.md`](version2/README.md) for full setup, 54-pipeline reproduction, Gradio Risk Desk (`python app.py`), FastAPI (`uvicorn api:app`), and static web hosting instructions.
