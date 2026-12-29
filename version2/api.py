"""FastAPI REST service for Credit Card Anomaly Detection."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

app = FastAPI(
    title="Credit Card Anomaly Detection API",
    description=(
        "Production REST API serving ensemble anomaly detection models trained on creditcard.csv "
        "(30 basic variations across Original/SMOTE/ADASYN + PCA/t-SNE/UMAP experiments)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state loaded lazily / on startup
_STATE: Dict[str, object] = {}


def load_artifacts() -> Dict[str, object]:
    if "bundle" not in _STATE:
        bundle_path = MODELS_DIR / "model_bundle.joblib"
        if not bundle_path.exists():
            raise RuntimeError("Model bundle not found. Run `python -m src.train_basic_30` first.")
        _STATE["bundle"] = joblib.load(bundle_path)
    return _STATE["bundle"]


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.85:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.15:
        return "MODERATE"
    return "LOW"


class TransactionInput(BaseModel):
    Time: float = Field(0.0, description="Seconds elapsed between this transaction and first transaction")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(0.0, ge=0.0, description="Transaction amount")


class PredictRequest(BaseModel):
    transaction: TransactionInput
    model_name: Optional[str] = Field(None, description="Served model name; defaults to best model")
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Decision threshold; defaults to model's optimal F1 threshold")


class BatchPredictRequest(BaseModel):
    transactions: List[TransactionInput]
    model_name: Optional[str] = None
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


def _score_dataframe(
    df_in: pd.DataFrame, model_name: Optional[str], threshold: Optional[float]
):
    bundle = load_artifacts()
    feature_cols: List[str] = bundle["feature_cols"]
    scaler = bundle["scaler"]

    chosen_name = model_name or bundle["best_model_name"]
    if chosen_name not in bundle["models"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_name '{chosen_name}'. Available: {list(bundle['models'].keys())}",
        )
    model = bundle["models"][chosen_name]
    meta = bundle["metadata"][chosen_name]
    thresh = float(threshold) if threshold is not None else float(meta["optimal_threshold"])

    df_proc = df_in[feature_cols].copy()
    df_proc[["Time", "Amount"]] = scaler.transform(df_proc[["Time", "Amount"]])

    t0 = time.perf_counter()
    probs = model.predict_proba(df_proc.values.astype(np.float32))[:, 1]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    preds = (probs >= thresh).astype(int)
    return chosen_name, thresh, probs, preds, latency_ms


@app.get("/")
def root():
    return {
        "service": "Credit Card Anomaly Detection API",
        "project_id": "G140A004_CreditCardAnomalyDetection_122926_AGY",
        "docs": "/docs",
        "endpoints": ["/health", "/models", "/samples", "/predict", "/predict/batch", "/predict/csv"],
    }


@app.get("/health")
def health():
    bundle = load_artifacts()
    return {
        "status": "ok",
        "best_model": bundle["best_model_name"],
        "served_models_count": len(bundle["models"]),
    }


@app.get("/models")
def list_models():
    bundle = load_artifacts()
    basic_path = RESULTS_DIR / "basic_30_results.json"
    adv_path = RESULTS_DIR / "advanced_dr_results.json"
    basic_30 = json.loads(basic_path.read_text(encoding="utf-8")) if basic_path.exists() else []
    advanced_dr = json.loads(adv_path.read_text(encoding="utf-8")) if adv_path.exists() else []
    return {
        "best_model": bundle["best_model_name"],
        "served_models": bundle["metadata"],
        "basic_30_count": len(basic_30),
        "advanced_dr_count": len(advanced_dr),
        "top_10_basic": basic_30[:10],
        "top_10_advanced_dr": advanced_dr[:10],
    }


@app.get("/samples")
def get_samples():
    sample_path = MODELS_DIR / "sample_transactions.json"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample transactions file not found.")
    return json.loads(sample_path.read_text(encoding="utf-8"))


@app.post("/predict")
def predict_single(req: PredictRequest):
    df_in = pd.DataFrame([req.transaction.model_dump()])
    chosen_name, thresh, probs, preds, latency_ms = _score_dataframe(
        df_in, req.model_name, req.threshold
    )
    prob = float(probs[0])
    pred = int(preds[0])
    return {
        "model_used": chosen_name,
        "threshold_used": round(thresh, 5),
        "fraud_probability": round(prob, 6),
        "prediction": pred,
        "label": "FRAUD" if pred == 1 else "LEGITIMATE",
        "risk_tier": classify_risk_tier(prob),
        "latency_ms": round(latency_ms, 3),
    }


@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest):
    if not req.transactions:
        raise HTTPException(status_code=400, detail="transactions list cannot be empty.")
    df_in = pd.DataFrame([t.model_dump() for t in req.transactions])
    chosen_name, thresh, probs, preds, latency_ms = _score_dataframe(
        df_in, req.model_name, req.threshold
    )
    results = [
        {
            "index": i,
            "fraud_probability": round(float(p), 6),
            "prediction": int(y),
            "label": "FRAUD" if y == 1 else "LEGITIMATE",
            "risk_tier": classify_risk_tier(float(p)),
        }
        for i, (p, y) in enumerate(zip(probs, preds))
    ]
    return {
        "model_used": chosen_name,
        "threshold_used": round(thresh, 5),
        "total_transactions": len(results),
        "flagged_fraud_count": int(preds.sum()),
        "fraud_rate_pct": round(float(preds.mean() * 100.0), 4),
        "latency_ms": round(latency_ms, 3),
        "results": results,
    }


@app.post("/predict/csv")
async def predict_csv(
    file: UploadFile = File(...),
    model_name: Optional[str] = Query(None),
    threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    top_k: int = Query(20, ge=1, le=200),
):
    content = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    bundle = load_artifacts()
    missing_cols = [c for c in bundle["feature_cols"] if c not in df_in.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing_cols}")

    chosen_name, thresh, probs, preds, latency_ms = _score_dataframe(df_in, model_name, threshold)
    order = np.argsort(-probs)[:top_k]
    top_flagged = [
        {
            "row_index": int(i),
            "amount": round(float(df_in.iloc[i]["Amount"]), 2),
            "fraud_probability": round(float(probs[i]), 6),
            "prediction": int(preds[i]),
            "risk_tier": classify_risk_tier(float(probs[i])),
        }
        for i in order
    ]
    return {
        "filename": file.filename,
        "model_used": chosen_name,
        "threshold_used": round(thresh, 5),
        "total_rows": int(len(df_in)),
        "flagged_fraud_count": int(preds.sum()),
        "latency_ms": round(latency_ms, 3),
        "top_highest_risk": top_flagged,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
