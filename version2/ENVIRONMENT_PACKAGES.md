# Environment & Package Audit

This document records all Python packages required to run the Credit Card Anomaly Detection project (30 basic algorithm variations, PCA/t-SNE/UMAP advanced pipelines, Gradio web application, FastAPI service, and PPTX/DOCX report generators), along with the local machine audit performed before and after installation.

## System Summary
- **Python**: `3.11.0`
- **Operating System**: Windows 10/11 (64-bit)
- **Hardware**: 8 logical CPU cores, 17.1 GB RAM, NVIDIA GPU (CUDA 11.8, 6 GB VRAM)

## Local Audit & Installation Results

| Package | Initial Status | Final Status | Installed Version | Role in Project |
| :--- | :---: | :---: | :--- | :--- |
| `numpy` | Installed (1.26.4) | Installed | `2.4.6` | Numerical array computation |
| `pandas` | Installed | Installed | `2.3.3` | Tabular loading & preprocessing |
| `scipy` | Installed | Installed | `1.17.0` | Statistical metrics & sparse math |
| `scikit-learn` | Installed | Installed | `1.8.0` | Base classifiers, PCA, t-SNE, metrics |
| `imbalanced-learn` | Installed | Installed | `0.14.2` | SMOTE & ADASYN oversampling |
| `xgboost` | Installed | Installed | `3.1.3` | XGBoost gradient boosting ensemble |
| `lightgbm` | Installed | Installed | `4.7.0` | LightGBM gradient boosting ensemble |
| `catboost` | Installed | Installed | `1.2.10` | CatBoost gradient boosting ensemble |
| `umap-learn` | **Missing** | **Installed** | `0.6.1` | UMAP manifold dimensionality reduction |
| `joblib` | Installed | Installed | `1.5.3` | Model bundle serialization |
| `matplotlib` | Installed | Installed | `3.10.8` | High-DPI publication plots |
| `seaborn` | Installed | Installed | `0.13.2` | Heatmaps & statistical plots |
| `plotly` | Installed | Installed | `6.5.1` | Interactive Gradio charts |
| `pillow` | Installed | Installed | `13.0.0` | Image rendering & verification |
| `python-pptx` | Installed | Installed | `1.0.2` | PowerPoint report generation |
| `python-docx` | Installed | Installed | `1.2.0` | Word report generation |
| `gradio` | **Missing** | **Installed** | `6.34.0` | Interactive Gradio web application |
| `fastapi` | **Missing** | **Installed** | `0.170.1` | REST API service |
| `uvicorn` | **Missing** | **Installed** | `0.58.0` | ASGI server for FastAPI |
| `pydantic` | Installed | Installed | `2.12.5` | Strict API schema validation |
| `python-multipart` | **Missing** | **Installed** | `0.0.37` | Multipart CSV upload support |
| `httpx` | Installed | Installed | `0.28.1` | API verification client |
| `google-api-python-client` | Installed | Installed | `2.204.1` | Google Drive API client |
| `google-auth` | Installed | Installed | `2.63.7` | Google authentication |
| `google-auth-oauthlib` | Installed | Installed | `1.6.0` | Google OAuth2 desktop flow |

### Installation Command Used
```bash
pip install umap-learn gradio fastapi uvicorn python-multipart
```

### Verification Script
Run `python scripts/check_env.py` at any time to verify all 25 required packages.
