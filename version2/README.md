# Credit Card Anomaly Detection (`G140A004_CreditCardAnomalyDetection_122926_AGY`)

An end-to-end machine learning benchmark, documentation suite, interactive web application, REST API, and executive reporting package for credit card fraud detection on `creditcard.csv`.

- **Live Website (GitHub Pages)**: `https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/`
- **Interactive Browser Scorer & CSV Scanner**: `https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html`
- **Project Scope**: **30 Basic Algorithm Variations** (`10 algorithms × [Original, SMOTE, ADASYN]`) + **24 Advanced Dimensionality Reduction Pipelines** (`PCA`, leakage-free `Parametric t-SNE`, `UMAP` × Top 4 algorithms) = **54 verified models**.

---

## 1. Key Empirical Findings

| Audit / Benchmark Item | Verified Value |
| :--- | :--- |
| Raw Dataset (`creditcard.csv`) | `284,807` rows, `30` features (`Time`, `V1`–`V28`, `Amount`), `492` frauds (`0.1727%`), `0` nulls |
| Deduplicated Corpus (Leakage-Free) | `283,726` unique rows (`1,081` exact duplicates including `19` fraud rows removed before split) |
| Stratified 80 / 20 Split | Train: `226,980` (`378` frauds) · Unseen Holdout Test: `56,746` (`95` frauds, `$14,766.31` exposure) |
| **#1 Model (30 Basic Variations)** | **`XGBoost (Original)`** — `PR-AUC = 0.8305`, `ROC-AUC = 0.9777`, `Opt-F1 = 0.8538`, Holdout Cost `$3,823` (`74.1%` savings) |
| **#1 Compressed Pipeline (24 DR)** | **`PCA-10D + CatBoost`** — `PR-AUC = 0.7306`, `ROC-AUC = 0.9675`, `Opt-F1 = 0.7595` |
| **#1 2D Manifold Pipeline** | **`UMAP-2D + Extra Trees`** — `PR-AUC = 0.6377` (`22.4×` higher than linear `PCA-2D` at `0.0284`) |

### Top 10 of 30 Basic Algorithm Variations (Holdout Test Set)

| Rank | Model Variation | Sampling | PR-AUC | ROC-AUC | F1 (0.50) | Optimal F1 | Precision | Recall | Holdout Opt Cost |
| :-: | :--- | :--- | --: | --: | --: | --: | --: | --: | --: |
| 1 | **XGBoost (Original)** | Original | **0.8305** | 0.9777 | 0.8402 | **0.8538** | 0.959 | 0.747 | **$3,823** |
| 2 | **CatBoost (Original)** | Original | **0.8248** | 0.9761 | 0.8452 | 0.8452 | 0.973 | 0.747 | $4,072 |
| 3 | **MLP Neural Net (Original)** | Original | **0.8199** | 0.9605 | 0.8000 | 0.8229 | 0.943 | 0.695 | $5,227 |
| 4 | **Extra Trees (SMOTE)** | SMOTE | **0.8121** | 0.9566 | 0.8128 | 0.8471 | 0.826 | 0.800 | $4,082 |
| 5 | **Random Forest (SMOTE)** | SMOTE | **0.8114** | 0.9585 | 0.8108 | 0.8276 | 0.833 | 0.789 | $5,936 |
| 6 | Extra Trees (Original) | Original | 0.8085 | 0.9667 | 0.8434 | 0.8503 | 0.986 | 0.737 | $4,062 |
| 7 | CatBoost (SMOTE) | SMOTE | 0.8079 | 0.9593 | 0.6667 | 0.8372 | 0.566 | 0.811 | $6,699 |
| 8 | XGBoost (SMOTE) | SMOTE | 0.8019 | 0.9705 | 0.6977 | 0.8488 | 0.625 | 0.789 | $5,894 |
| 9 | CatBoost (ADASYN) | ADASYN | 0.7994 | 0.9615 | 0.5532 | 0.8229 | 0.417 | 0.821 | $3,879 |
| 10 | Random Forest (Original) | Original | 0.7941 | 0.9686 | 0.8452 | 0.8452 | 0.973 | 0.747 | $4,072 |

*(Complete 30-row and 24-row tables are saved in `results/basic_30_results.csv` and `results/advanced_dr_results.csv`.)*

---

## 2. Repository Structure

```text
version2/
├── algorithms/                        # Theory, math equations & runnable code for all algorithms
│   ├── README.md
│   ├── 01_resampling_smote_adasyn.md
│   ├── 02_linear_and_probabilistic.md
│   ├── 03_tree_and_bagging_ensembles.md
│   ├── 04_boosting_ensembles.md
│   ├── 05_neural_network_mlp.md
│   └── 06_dimensionality_reduction_advanced.md
├── src/
│   ├── data_utils.py                  # Deduplication, stratified split, RobustScaler, metrics & USD cost
│   ├── train_basic_30.py              # Runs all 30 basic variations + exports models/model_bundle.joblib
│   ├── train_advanced_dr.py           # Runs PCA, Parametric t-SNE & UMAP paired with Top 4 models
│   ├── generate_charts.py             # Generates 16 publication-grade 300-DPI figures
│   ├── build_static_site.py           # Builds static Risk-Desk website (docs/) + firebase.json
│   ├── generate_pptx.py               # Generates 44-slide editorial PowerPoint report
│   └── generate_docx.py               # Generates 14-page technical Word report
├── scripts/
│   ├── check_env.py                   # Verifies all 25 required Python packages
│   ├── verify_services.py             # Automated test suite for FastAPI & Gradio
│   └── backup_to_gdrive.py            # Google Drive OAuth sync -> CreditCardAnomalyDetection_G140A004
├── app.py                             # Editorial Fintech Risk-Desk Gradio web app (5 tabs + Plotly)
├── api.py                             # Typed FastAPI REST microservice (/predict, /batch, /csv)
├── docs/                              # Deployable static website (index.html, gradio-lite.html, site_data.json)
├── results/                           # CSV/JSON benchmarks, curves, 2D embeddings, 16 charts
├── reports/                           # 44-slide PPTX & 14-page DOCX project reports
├── requirements.txt
├── ENVIRONMENT_PACKAGES.md
└── firebase.json
```

---

## 3. Setup & Prerequisites

1. **Python 3.11+** (tested on Python 3.11.0, Windows 64-bit).
2. **Dataset**: Place `creditcard.csv` (Kaggle / ULB Credit Card Fraud Detection dataset) inside `version2/` if you want to re-run model training from scratch. *(Precomputed results, charts, reports, and static web assets are already included.)*
3. **Check & install dependencies**:
   ```bash
   cd version2
   python scripts/check_env.py
   pip install -r requirements.txt
   ```

---

## 4. How to Run Each Component

### A. Run the Gradio Risk-Desk Web App (`app.py`)
Serves all 5 top ensemble models locally with live transaction scoring, cross-model consensus charts, CSV batch screening, 30-model & DR explorers, and algorithm docs:
```bash
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.
*(Requires `models/model_bundle.joblib`; if missing, generate it once by running `python -m src.train_basic_30`.)*

### B. Run the FastAPI REST Service (`api.py`)
Starts the typed REST microservice with automatic OpenAPI/Swagger UI:
```bash
uvicorn api:app --host 127.0.0.1 --port 8000
```
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **Endpoints**: `GET /health`, `GET /models`, `GET /samples`, `POST /predict`, `POST /predict/batch`, `POST /predict/csv`
- **Quick smoke test**:
  ```bash
  curl http://127.0.0.1:8000/health
  curl http://127.0.0.1:8000/models
  python scripts/verify_services.py
  ```

### C. Preview the Static Website Locally (`docs/`)
Because `docs/index.html` loads `site_data.json` via `fetch()`, serve it with Python's built-in HTTP server rather than opening the file directly:
```bash
python -m http.server 8080 --directory docs
```
- Main Risk Desk: **`http://127.0.0.1:8080`**
- Interactive Scorer & CSV Scanner: **`http://127.0.0.1:8080/gradio-lite.html`**

### D. Reproduce All 54 Experiments, Charts & Reports from Scratch
```bash
python -m src.train_basic_30       # 30 basic algorithm variations + model_bundle.joblib
python -m src.train_advanced_dr    # 24 PCA, Parametric t-SNE & UMAP pipelines
python -m src.generate_charts      # 16 300-DPI figures in results/charts/
python -m src.build_static_site    # Rebuild docs/ static website
python -m src.generate_pptx        # 44-slide PPTX in reports/
python -m src.generate_docx        # 14-page DOCX in reports/
```

---

## 5. Deployment & Cloud Backup

- **GitHub Pages (`github.io`)**:
  Publish `version2/docs/` to the `gh-pages` branch from the repository root:
  ```bash
  git subtree split --prefix=version2/docs -b gh-pages
  git push -f origin gh-pages
  git branch -D gh-pages
  ```
  Then in GitHub **Settings → Pages**, select **Deploy from a branch → `gh-pages` / `(root)`**.
- **Firebase Hosting / Cloudflare Pages**:
  - Firebase: `npx firebase-tools deploy --only hosting` (uses `firebase.json` pointing to `docs/`)
  - Cloudflare Pages: `npx wrangler pages deploy docs --project-name g140a004-creditcardanomalydetection-122926-agy`
- **Google Drive Backup (`CreditCardAnomalyDetection_G140A004`)**:
  - Upload `CreditCardAnomalyDetection_G140A004.zip` directly to Google Drive, **or** place Google OAuth `credentials.json` in `version2/` and run:
    ```bash
    python scripts/backup_to_gdrive.py
    ```

---

## 6. Deliverables Index
- **PowerPoint Report (44 slides)**: `reports/G140A004_CreditCardAnomalyDetection_Report.pptx`
- **Technical Word Report (14 pages)**: `reports/G140A004_CreditCardAnomalyDetection_Report.docx`
- **Algorithm Markdown Docs**: `algorithms/01_resampling_smote_adasyn.md` through `algorithms/06_dimensionality_reduction_advanced.md`
- **Environment Audit**: `ENVIRONMENT_PACKAGES.md` & `requirements.txt`
