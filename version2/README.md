# Credit Card Anomaly Detection — Version 2 (`G140A004_CreditCardAnomalyDetection_122926_AGY`)

A complete, leakage-free machine learning benchmark, documentation suite, interactive Fintech Risk-Desk web application, typed FastAPI REST microservice, and executive reporting package built on `creditcard.csv`.

- **Live Website (GitHub Pages)**: [https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/](https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/)
- **Interactive Browser Scorer & CSV Batch Scanner**: [https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html](https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html)
- **Experimental Scope**: **30 Basic Algorithm Variations** (`10 algorithms × [Original, SMOTE, ADASYN]`) + **24 Advanced Dimensionality Reduction Pipelines** (`PCA`, leakage-free `Parametric t-SNE`, and `UMAP` paired with the Top 4 algorithms) = **54 verified models**.

---

## 1. Executive Summary & Headline Results

To eliminate silent train/test leakage, **`1,081` exact duplicate rows** (including `19` duplicated fraud transactions) were removed from `creditcard.csv` prior to splitting, yielding **`283,726` unique transactions** (`473` frauds = `0.1667%`, imbalance ratio **`598.84 : 1`**). All scalers (`RobustScaler` on `Time` and `Amount`), synthetic oversamplers (`SMOTE`, `ADASYN`), and dimensionality reducers (`PCA`, `Parametric t-SNE`, `UMAP`) were fitted **exclusively on the 80% training split** (`226,980` rows; `378` frauds) and scored on the untouched 20% holdout test set (`56,746` rows; `95` unseen frauds totaling **`$14,766.31`** in direct monetary exposure).

| Metric / Dimension | Verified Result |
| :--- | :--- |
| **Champion 30D Model (PR-AUC)** | **`XGBoost (Original)`** — `PR-AUC = 0.8305`, `ROC-AUC = 0.9777`, `Optimal F1 = 0.8538`, `Precision = 0.9595`, `Recall = 0.7474` |
| **Financial Impact (Holdout Cost Model)** | Cuts holdout economic loss (`Missed Fraud $ + $10 × FP`) from **`$14,766.31`** to **`$3,822.56`** (**`74.1%` savings**) |
| **Top Resampled Models** | `Extra Trees (SMOTE)` (`0.8121`), `Random Forest (SMOTE)` (`0.8114`), `CatBoost (ADASYN)` (`0.7994`) |
| **LightGBM Imbalance Discovery** | Default leaf-wise `LightGBM (Original)` collapsed (`0.3317` PR-AUC); `SMOTE` (`0.7499`) and `ADASYN` (`0.7556`, Opt-F1 `0.8324`) rescued convergence (`+0.424` PR-AUC) |
| **Best Compressed Pipeline (24 DR)** | **`PCA-10D + CatBoost`** — `PR-AUC = 0.7306`, `ROC-AUC = 0.9675`, `Opt-F1 = 0.7595` (`Δ = −0.0941` vs 30D) |
| **Best 2D Manifold Pipeline** | **`UMAP-2D + Extra Trees`** — `PR-AUC = 0.6377`, `Opt-F1 = 0.7296` (**`22.4×`** higher than linear `PCA-2D` at `0.0284`) |
| **Parametric t-SNE Out-of-Sample Fit** | Train-only `8,378`-point anchor + MLP encoder (`R² = 0.9688`); `t-SNE-2D + Extra Trees` reaches `0.4885` PR-AUC |
| **Verified FastAPI Inference Latency** | `4.5 – 5.3 ms` per transaction (`POST /predict`, `XGBoost (Original)`, 6 endpoints passing automated tests) |

---

## 2. Visual Overview of Key Results

### 2.1 Exploratory Data Profile & 30-Model Resampling Matrix
![Class Imbalance & Amount Distribution](results/charts/01_eda_class_imbalance_amount.png)

![30 Basic Variations PR-AUC Matrix](results/charts/04_basic30_prauc_heatmap.png)

### 2.2 Bayes Prior-Shift Calibration & Discrimination Curves
Balancing training data from `0.167%` to `50%` multiplies predicted odds by ~600×, causing default-`0.50` F1 to collapse on linear and boosting models until thresholds are recalibrated along the Precision–Recall curve:

![Default 0.50 F1 vs Calibrated Optimal F1](results/charts/05_basic30_f1_vs_bestf1_heatmap.png)

![ROC and Precision-Recall Curves](results/charts/08_basic30_roc_pr_curves.png)

### 2.3 Banking Financial Cost Simulation & Manifold Geometry (PCA, t-SNE, UMAP)
![Banking Financial Cost Analysis](results/charts/10_basic30_financial_cost.png)

![2D Holdout Manifold Geometry: PCA vs Parametric t-SNE vs UMAP](results/charts/14_dr_2d_manifolds.png)

![Dimensionality Reduction Impact Across Top 4 Classifiers](results/charts/15_dr_performance_comparison.png)

---

## 3. Complete Top-15 Basic & Top-8 Dimensionality Reduction Leaderboards

### Part A — Top 15 of 30 Basic Variations (Full CSV: [`results/basic_30_results.csv`](results/basic_30_results.csv))

| Rank | Model Variation | Regime | PR-AUC | ROC-AUC | F1 (0.50) | Opt-F1 | Precision | Recall | MCC | Opt Cost ($) | Train (s) |
| :-: | :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | **XGBoost (Original)** | Original | **0.8305** | 0.9777 | 0.8402 | **0.8538** | 0.959 | 0.747 | 0.847 | **$3,823** | 6.2 |
| 2 | **CatBoost (Original)** | Original | **0.8248** | 0.9761 | 0.8452 | 0.8452 | 0.973 | 0.747 | 0.852 | $4,072 | 12.0 |
| 3 | **MLP Neural Net (Original)** | Original | **0.8199** | 0.9605 | 0.8000 | 0.8229 | 0.943 | 0.695 | 0.809 | $5,227 | 8.2 |
| 4 | **Extra Trees (SMOTE)** | SMOTE | **0.8121** | 0.9566 | 0.8128 | 0.8471 | 0.826 | 0.800 | 0.813 | $4,082 | 30.1 |
| 5 | **Random Forest (SMOTE)** | SMOTE | **0.8114** | 0.9585 | 0.8108 | 0.8276 | 0.833 | 0.789 | 0.811 | $5,936 | 112.7 |
| 6 | Extra Trees (Original) | Original | 0.8085 | 0.9667 | 0.8434 | 0.8503 | 0.986 | 0.737 | 0.852 | $4,062 | 7.7 |
| 7 | CatBoost (SMOTE) | SMOTE | 0.8079 | 0.9593 | 0.6667 | 0.8372 | 0.566 | 0.811 | 0.677 | $6,699 | 20.9 |
| 8 | XGBoost (SMOTE) | SMOTE | 0.8019 | 0.9705 | 0.6977 | 0.8488 | 0.625 | 0.789 | 0.702 | $5,894 | 10.9 |
| 9 | CatBoost (ADASYN) | ADASYN | 0.7994 | 0.9615 | 0.5532 | 0.8229 | 0.417 | 0.821 | 0.584 | $3,879 | 19.9 |
| 10 | Random Forest (Original) | Original | 0.7941 | 0.9686 | 0.8452 | 0.8452 | 0.973 | 0.747 | 0.852 | $4,072 | 54.7 |
| 11 | XGBoost (ADASYN) | ADASYN | 0.7851 | 0.9689 | 0.6360 | 0.8256 | 0.528 | 0.800 | 0.649 | $6,028 | 9.6 |
| 12 | Extra Trees (ADASYN) | ADASYN | 0.7842 | 0.9607 | 0.5588 | 0.8276 | 0.429 | 0.800 | 0.585 | $4,130 | 20.9 |
| 13 | Random Forest (ADASYN) | ADASYN | 0.7703 | 0.9695 | 0.6463 | 0.7875 | 0.552 | 0.779 | 0.655 | $7,550 | 74.6 |
| 14 | MLP Neural Net (SMOTE) | SMOTE | 0.7586 | 0.9438 | 0.6944 | 0.7976 | 0.620 | 0.789 | 0.699 | $8,566 | 19.9 |
| 15 | LightGBM (ADASYN) | ADASYN | 0.7556 | 0.9563 | 0.6441 | 0.8256 | 0.539 | 0.800 | 0.656 | $4,154 | 7.3 |

### Part B — Top 8 of 24 Advanced DR Pipelines (Full CSV: [`results/advanced_dr_results.csv`](results/advanced_dr_results.csv))

| Rank | DR Pipeline | Dims | PR-AUC | Δ vs 30D | ROC-AUC | F1 (0.50) | Opt-F1 | Train (s) |
| :-: | :--- | :-: | --: | --: | --: | --: | --: | --: |
| 1 | **PCA-10D + CatBoost** | 10D | **0.7306** | −0.0941 | 0.9675 | 0.7436 | 0.7595 | 9.7 |
| 2 | **PCA-15D + XGBoost** | 15D | **0.7267** | −0.1038 | 0.9632 | 0.7152 | 0.7458 | 4.3 |
| 3 | **PCA-15D + CatBoost** | 15D | **0.7262** | −0.0986 | 0.9538 | 0.7152 | 0.7683 | 10.4 |
| 4 | **PCA-10D + Extra Trees** | 10D | **0.7219** | −0.0866 | 0.9590 | 0.6849 | 0.7468 | 7.6 |
| 5 | PCA-15D + MLP Neural Net | 15D | 0.7153 | −0.1046 | 0.9563 | 0.7250 | 0.7283 | 5.8 |
| 6 | **UMAP-2D + Extra Trees** | 2D | **0.6377** | −0.1708 | 0.9147 | 0.7160 | 0.7296 | 3.6 |
| 7 | UMAP-10D + XGBoost | 10D | 0.6307 | −0.1998 | 0.9060 | 0.7037 | 0.7215 | 3.2 |
| 8 | **t-SNE-2D (Parametric) + Extra Trees** | 2D | **0.4885** | −0.3200 | 0.9256 | 0.0000 | 0.5600 | 2.0 |

---

## 4. Directory Structure

```text
version2/
├── algorithms/                        # 7 Markdown specs (math + runnable Python code)
│   ├── README.md
│   ├── 01_resampling_smote_adasyn.md
│   ├── 02_linear_and_probabilistic.md
│   ├── 03_tree_and_bagging_ensembles.md
│   ├── 04_boosting_ensembles.md
│   ├── 05_neural_network_mlp.md
│   └── 06_dimensionality_reduction_advanced.md
├── src/
│   ├── data_utils.py                  # Deduplication, 80/20 split, RobustScaler, metrics & USD cost
│   ├── train_basic_30.py              # 30 basic algorithm variations + model_bundle.joblib export
│   ├── train_advanced_dr.py           # PCA, Parametric t-SNE & UMAP paired with Top 4 models
│   ├── generate_charts.py             # Generates all 26 warm-editorial 300-DPI charts
│   ├── build_static_site.py           # Builds editorial static Risk-Desk site (docs/) + firebase.json
│   ├── generate_pptx.py               # Generates 37-slide visual-first editorial PowerPoint report
│   └── generate_docx.py               # Generates 21-page technical Word report (.docx)
├── scripts/
│   ├── check_env.py                   # Automated 25-package local audit
│   ├── verify_services.py             # End-to-end verification of FastAPI & Gradio
│   └── backup_to_gdrive.py            # Google Drive backup -> CreditCardAnomalyDetection_G140A004
├── app.py                             # Editorial Fintech Risk-Desk Gradio web app (5 tabs + Plotly)
├── api.py                             # Typed FastAPI REST microservice (/predict, /batch, /csv)
├── docs/                              # Static deployment build (GitHub Pages / Cloudflare / Firebase)
├── results/                           # CSV/JSON benchmarks, curves, 2D embeddings, 16 charts
├── reports/                           # 38-slide PPTX & technical DOCX project reports
├── requirements.txt
├── ENVIRONMENT_PACKAGES.md
└── firebase.json
```

---

## 5. Installation & How to Run

### Step 1 — Environment Check & Package Installation
```bash
cd version2
python scripts/check_env.py
pip install -r requirements.txt
```

### Step 2 — Run the Local Gradio Risk-Desk Web App (`app.py`)
```bash
python app.py
# Open http://127.0.0.1:7860
```
*(If `models/model_bundle.joblib` is not present locally because large binaries are git-ignored, place `creditcard.csv` in `version2/` and run `python -m src.train_basic_30` once.)*

### Step 3 — Run the Local FastAPI REST Service (`api.py`)
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
# OpenAPI / Swagger UI: http://127.0.0.1:8000/docs
```
Endpoints: `GET /health`, `GET /models`, `GET /samples`, `POST /predict`, `POST /predict/batch`, `POST /predict/csv`.
Run automated verification:
```bash
python scripts/verify_services.py
```

### Step 4 — Preview the Static Website Locally (`docs/`)
```bash
python -m http.server 8080 --directory docs
# Main Risk Desk:             http://127.0.0.1:8080
# Interactive CSV Scorer:     http://127.0.0.1:8080/gradio-lite.html
```

### Step 5 — Reproduce All 54 Experiments, Charts & Reports
```bash
python -m src.train_basic_30       # 30 basic algorithm variations + model bundle
python -m src.train_advanced_dr    # 24 PCA, Parametric t-SNE & UMAP pipelines
python -m src.generate_charts      # 16 publication-grade 300-DPI charts
python -m src.build_static_site    # Rebuild docs/ static site
python -m src.generate_pptx        # 38-slide Swiss-editorial PPTX report
python -m src.generate_docx        # Technical DOCX monograph report
```

---

## 6. Deliverables & Backup
- **PowerPoint Report**: [`reports/G140A004_CreditCardAnomalyDetection_Report.pptx`](reports/G140A004_CreditCardAnomalyDetection_Report.pptx) (37 visual-first editorial slides, 100% Version 2)
- **Word Report**: [`reports/G140A004_CreditCardAnomalyDetection_Report.docx`](reports/G140A004_CreditCardAnomalyDetection_Report.docx) (21-page detailed technical companion report with 26 embedded figures)
- **GitHub Pages Deployment**: Published from `version2/docs/` to `gh-pages` branch
- **Google Drive Backup (`CreditCardAnomalyDetection_G140A004`)**: Upload `CreditCardAnomalyDetection_G140A004.zip` or run `python scripts/backup_to_gdrive.py` with your OAuth `credentials.json`.
