"""Check required packages against currently installed Python packages."""
import importlib.metadata as md
import platform
import sys

REQUIRED_PACKAGES = [
    ("numpy", "Core numerical arrays"),
    ("pandas", "Tabular dataset loading & manipulation"),
    ("scipy", "Statistical tests & sparse matrices"),
    ("scikit-learn", "Base ML algorithms, PCA, t-SNE, metrics"),
    ("imbalanced-learn", "SMOTE & ADASYN oversampling"),
    ("xgboost", "XGBoost gradient boosting ensemble"),
    ("lightgbm", "LightGBM gradient boosting ensemble"),
    ("catboost", "CatBoost gradient boosting ensemble"),
    ("umap-learn", "UMAP manifold dimensionality reduction"),
    ("joblib", "Model serialization & parallel workers"),
    ("matplotlib", "High-DPI publication charts"),
    ("seaborn", "Statistical visualizations & heatmaps"),
    ("plotly", "Interactive plots for Gradio web app"),
    ("pillow", "Image processing for reports"),
    ("python-pptx", "PowerPoint report generation"),
    ("python-docx", "Word document report generation"),
    ("gradio", "Interactive web application UI"),
    ("fastapi", "REST API service framework"),
    ("uvicorn", "ASGI server for FastAPI"),
    ("pydantic", "Request/response schema validation"),
    ("python-multipart", "Multipart form/CSV uploads in FastAPI"),
    ("httpx", "HTTP client for API testing"),
    ("google-api-python-client", "Google Drive API client"),
    ("google-auth", "Google authentication core"),
    ("google-auth-oauthlib", "Google OAuth2 flow"),
]


def main():
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform: {platform.platform()}\n")
    installed = {
        d.metadata["Name"].lower(): d.version
        for d in md.distributions()
        if d.metadata.get("Name")
    }
    missing = []
    print(f"{'Package':28s} {'Status':11s} {'Version':14s} Purpose")
    print("-" * 92)
    for pkg, purpose in REQUIRED_PACKAGES:
        ver = installed.get(pkg.lower())
        if ver:
            print(f"{pkg:28s} {'INSTALLED':11s} {ver:14s} {purpose}")
        else:
            missing.append(pkg)
            print(f"{pkg:28s} {'MISSING':11s} {'-':14s} {purpose}")

    print("\nSummary:")
    print(f"  Installed: {len(REQUIRED_PACKAGES) - len(missing)} / {len(REQUIRED_PACKAGES)}")
    print(f"  Missing  : {len(missing)} -> {missing}")


if __name__ == "__main__":
    main()
