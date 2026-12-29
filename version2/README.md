# Credit Card Anomaly Detection (`G140A004_CreditCardAnomalyDetection_122926_AGY`)

End-to-end empirical benchmark and production serving platform for credit card fraud detection on `creditcard.csv`, evaluating **30 basic algorithm variations** (`10 algorithms × [Original, SMOTE, ADASYN]`) and **24 advanced dimensionality-reduction pipelines** (`PCA`, leakage-free `Parametric t-SNE`, and `UMAP` paired with the Top 4 performing models), served via a handcrafted Fintech Risk-Desk **Gradio** web app, a typed **FastAPI** REST service, and a static web deployment.

---

## Verified Benchmark Highlights

- **Dataset Integrity**: `284,807` raw rows → **`283,726` deduplicated unique transactions** (`1,081` exact duplicates removed prior to splitting to eliminate silent train/test leakage); **`473` unique frauds (`0.1667%`, ratio `599 : 1`)**.
- **Unseen Holdout Set**: `56,746` transactions (`95` frauds representing `$14,766.31` in direct exposure, never resampled).
- **Best 30D Model**: **`XGBoost (Original)`** — `PR-AUC = 0.8305`, `ROC-AUC = 0.9777`, `Optimal F1 = 0.8538`, `Precision = 0.9595`, `Recall = 0.7474`, Holdout Cost = `$3,853.91`.
- **Top 5 Basic Variations**:
  1. `XGBoost (Original)` — PR-AUC `0.8305` | Opt-F1 `0.8538`
  2. `CatBoost (Original)` — PR-AUC `0.8248` | Opt-F1 `0.8452`
  3. `MLP Neural Net (Original)` — PR-AUC `0.8199` | Opt-F1 `0.8229`
  4. `Extra Trees (SMOTE)` — PR-AUC `0.8121` | Opt-F1 `0.8471`
  5. `Random Forest (SMOTE)` — PR-AUC `0.8114` | Opt-F1 `0.8276`
- **Key Empirical Findings**:
  - **Prior-Shift Calibration**: Balancing training data to 1:1 with SMOTE/ADASYN collapses default-`0.50` Precision on linear and boosting models (e.g., `Logistic Regression (ADASYN)` default F1 = `0.0331`), while probability threshold recalibration recovers Optimal F1 to `0.8090`.
  - **LightGBM Leaf-Wise Instability**: Default leaf-wise `LightGBM (Original)` suffered gradient instability on 599:1 skew (`PR-AUC = 0.3317`) and was dramatically rescued by `SMOTE` (`0.7499`, `Opt-F1 = 0.8324`) and `ADASYN` (`0.7556`, `Opt-F1 = 0.8256`).
  - **Dimensionality Reduction (`PCA`, `Parametric t-SNE`, `UMAP`)**: Because `V1`–`V28` are already pre-orthogonalized PCA components, `PCA-10D` explains only `39.48%` variance yet `PCA-10D + CatBoost` leads compressed pipelines (`PR-AUC = 0.7306`, `Opt-F1 = 0.7595`). At 2 dimensions, `UMAP-2D + Extra Trees` (`PR-AUC = 0.6377`, `Opt-F1 = 0.7296`) achieves a **22.4× gain** over linear `PCA-2D` (`0.0284`) and outperforms leakage-free `Parametric t-SNE-2D` (`0.4885`, encoder $R^2 = 0.9688$).

---

## Project Structure

```text
.
├── algorithms/                       # Mathematical theory & runnable code for all 30 basic + DR pipelines
│   ├── README.md
│   ├── 01_resampling_smote_adasyn.md
│   ├── 02_linear_and_probabilistic.md
│   ├── 03_tree_and_bagging_ensembles.md
│   ├── 04_boosting_ensembles.md
│   ├── 05_neural_network_mlp.md
│   └── 06_dimensionality_reduction_advanced.md
├── src/
│   ├── data_utils.py                 # Deduplication, stratified split, RobustScaler, metrics & cost engine
│   ├── train_basic_30.py             # 30 basic algorithm variations benchmark + model bundle export
│   ├── train_advanced_dr.py          # PCA, Parametric t-SNE, and UMAP paired with Top 4 models
│   ├── generate_charts.py            # 16 publication-grade 300-DPI diagnostic figures
│   ├── build_static_site.py          # Fintech Risk-Desk static site (docs/) + firebase.json
│   ├── generate_pptx.py              # 44-slide editorial PowerPoint report generator
│   └── generate_docx.py              # Technical Word document (.docx) report generator
├── scripts/
│   ├── check_env.py                  # Automated 25-package environment verification
│   ├── verify_services.py            # Automated FastAPI + Gradio smoke test suite
│   └── backup_to_gdrive.py           # Google Drive sync -> CreditCardAnomalyDetection_G140A004
├── app.py                            # Handcrafted Fintech Risk-Desk Gradio web application
├── api.py                            # Typed FastAPI REST microservice (/predict, /batch, /csv)
├── docs/                             # Static deployment build (GitHub Pages / Cloudflare / Firebase)
├── results/                          # CSV/JSON benchmarks, curves, embeddings, and 16 charts
├── reports/                          # 44-slide PPTX presentation & technical DOCX report
├── requirements.txt
├── ENVIRONMENT_PACKAGES.md
└── firebase.json
```

---

## Quickstart

### 1. Environment Check & Installation
```bash
python scripts/check_env.py
pip install -r requirements.txt
```

### 2. Reproduce All 54 Experiments & Artifacts
Place `creditcard.csv` in the repository root, then run:
```bash
python -m src.train_basic_30
python -m src.train_advanced_dr
python -m src.generate_charts
python -m src.build_static_site
python -m src.generate_pptx
python -m src.generate_docx
```

### 3. Launch Gradio Risk-Desk Web App
```bash
python app.py
# Open http://127.0.0.1:7860
```

### 4. Launch FastAPI REST Service
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
# OpenAPI / Swagger UI: http://127.0.0.1:8000/docs
```

### 5. Verify Services
```bash
python scripts/verify_services.py
```

---

## Deliverables & Backup Identifiers
- **Web Deployment Name**: `G140A004_CreditCardAnomalyDetection_122926_AGY`
- **PowerPoint Report**: `reports/G140A004_CreditCardAnomalyDetection_Report.pptx` (44 slides)
- **Word Document Report**: `reports/G140A004_CreditCardAnomalyDetection_Report.docx`
- **Google Drive Backup Folder**: `CreditCardAnomalyDetection_G140A004`
