"""End-to-end automated verification of FastAPI (api.py) and Gradio (app.py) services."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import pandas as pd
from fastapi.testclient import TestClient

from api import app as fastapi_app
from app import build_app

MODELS_DIR = PROJECT_ROOT / "models"


def verify_fastapi():
    print("=" * 60)
    print("VERIFYING FASTAPI SERVICE (api.py)")
    print("=" * 60)
    client = TestClient(fastapi_app)

    r_root = client.get("/")
    assert r_root.status_code == 200, r_root.text
    print("[PASS] GET / ->", r_root.json()["project_id"])

    r_health = client.get("/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"
    print("[PASS] GET /health ->", r_health.json())

    r_models = client.get("/models")
    assert r_models.status_code == 200
    mdata = r_models.json()
    print(f"[PASS] GET /models -> best={mdata['best_model']}, basic_30={mdata['basic_30_count']}, adv_dr={mdata['advanced_dr_count']}")

    r_samples = client.get("/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()
    print(f"[PASS] GET /samples -> {len(samples)} real holdout samples loaded")

    # Single prediction on first fraud sample and first legit sample
    for s in [samples[0], samples[-1]]:
        r_pred = client.post("/predict", json={"transaction": s["features"]})
        assert r_pred.status_code == 200, r_pred.text
        out = r_pred.json()
        print(
            f"[PASS] POST /predict ({s['label']}) -> prob={out['fraud_probability']:.4f}, "
            f"label={out['label']}, tier={out['risk_tier']}, latency={out['latency_ms']:.2f}ms"
        )

    # Batch prediction
    r_batch = client.post("/predict/batch", json={"transactions": [s["features"] for s in samples]})
    assert r_batch.status_code == 200, r_batch.text
    b_out = r_batch.json()
    print(f"[PASS] POST /predict/batch -> total={b_out['total_transactions']}, flagged={b_out['flagged_fraud_count']}")

    # CSV upload prediction
    df_csv = pd.DataFrame([s["features"] for s in samples])
    csv_bytes = df_csv.to_csv(index=False).encode("utf-8")
    r_csv = client.post(
        "/predict/csv",
        files={"file": ("sample_batch.csv", csv_bytes, "text/csv")},
    )
    assert r_csv.status_code == 200, r_csv.text
    c_out = r_csv.json()
    print(f"[PASS] POST /predict/csv -> rows={c_out['total_rows']}, flagged={c_out['flagged_fraud_count']}")


def verify_gradio():
    print("\n" + "=" * 60)
    print("VERIFYING GRADIO RISK-DESK APP (app.py)")
    print("=" * 60)
    demo = build_app()
    assert demo is not None
    print(f"[PASS] Gradio Blocks built cleanly (title='{demo.title}', blocks={len(demo.blocks)})")


if __name__ == "__main__":
    verify_fastapi()
    verify_gradio()
    print("\nALL SERVICE VERIFICATION CHECKS PASSED.")
