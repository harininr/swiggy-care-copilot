"""Tests for Part F API endpoints, invalid payload handling, docs, README, and batch/real-time agreement."""

from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd

from app import app
from src.predict import predict_batch, predict_one


def test_health_and_post_endpoints():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["model_version"] == "v2"

        clean_row = (
            pd.read_csv("data/processed/orders_clean.csv")
            .drop(columns=["refund_requested"])
            .iloc[0]
            .to_dict()
        )
        r_ok = client.post("/predict-risk", json=clean_row)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["order_id"] == clean_row["order_id"]
        assert abs(body["risk_probability"] - predict_one(clean_row)) < 1e-9

        bad_row = dict(clean_row)
        bad_row["items_count"] = 0
        r_bad = client.post("/predict-risk", json=bad_row)
        assert r_bad.status_code == 422

        t_ok = client.post("/triage", json={"ticket_text": "My order is late by 40 minutes"})
        assert t_ok.status_code == 200
        assert t_ok.json()["category"] == "late_delivery"

        t_bad = client.post("/triage", json={"ticket_text": "   "})
        assert t_bad.status_code == 422

        a_ok = client.post(
            "/ask",
            json={"session_id": "test-s1", "message": "How long does a card refund take?"},
        )
        assert a_ok.status_code == 200
        assert "[P02]" in a_ok.json()["answer"]

        a_bad = client.post("/ask", json={"session_id": "", "message": "hi"})
        assert a_bad.status_code == 422

        # Stateful multi-turn /ask session memory check
        m1 = client.post(
            "/ask",
            json={"session_id": "stateful-s2", "message": "My order ORD000266 was very late."},
        )
        assert m1.status_code == 200
        m2 = client.post(
            "/ask",
            json={"session_id": "stateful-s2", "message": "Will I get any compensation for it?"},
        )
        assert m2.status_code == 200
        assert "ORD000266" in m2.json()["answer"]
        assert "100" in m2.json()["answer"]


def test_predict_one_and_batch_agreement_20_orders(tmp_path):
    clean_df = pd.read_csv("data/processed/orders_clean.csv").drop(columns=["refund_requested"])
    in_csv = tmp_path / "orders_20.csv"
    out_csv = tmp_path / "preds_20.csv"
    subset = clean_df.iloc[100:120].copy()
    subset.to_csv(in_csv, index=False)

    batch_df = predict_batch(in_csv, out_csv)
    for idx in range(20):
        p_one = predict_one(subset.iloc[idx].to_dict())
        p_batch = float(batch_df["risk_probability"].iloc[idx])
        assert abs(p_one - p_batch) < 1e-9


def test_api_log_and_readme_sections_exist():
    api_log = Path("docs/api_log.md").read_text(encoding="utf-8")
    assert "/predict-risk" in api_log
    assert "/triage" in api_log
    assert "/ask" in api_log
    assert "422" in api_log

    readme = Path("README.md").read_text(encoding="utf-8")
    required_headings = [
        "## Overview",
        "## Setup",
        "## How to reproduce",
        "## Repository layout",
        "## Versions used",
        "## Results summary",
        "## Model card",
        "## Monitoring and retraining",
        "## Versioning",
        "## Responsible AI checklist",
    ]
    for heading in required_headings:
        assert heading in readme, f"Missing heading: {heading}"
