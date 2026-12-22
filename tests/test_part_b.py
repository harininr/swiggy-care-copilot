"""Tests for Part B acceptance criteria."""

from pathlib import Path

import pandas as pd

from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one


def test_part_b_artifacts_exist():
    assert Path("data/processed/customer_segments.csv").exists()
    assert Path("data/processed/orders_model.csv").exists()
    assert Path("models/segmenter.pkl").exists()
    assert Path("models/model_v1.pkl").exists()
    assert Path("models/model_v2.pkl").exists()
    assert Path("models/model_registry.md").exists()
    assert Path("docs/modelling_report.md").exists()


def test_segments_count_and_join():
    segs = pd.read_csv("data/processed/customer_segments.csv")
    orders_model = pd.read_csv("data/processed/orders_model.csv")
    assert len(segs) == 1048
    assert len(orders_model) == 4000
    assert int(orders_model["segment"].isna().sum()) == 0


def test_load_models_and_threshold():
    m1 = load_model("v1")
    m2 = load_model("v2")
    assert hasattr(m1, "predict_proba")
    assert hasattr(m2, "predict_proba")
    assert RISK_THRESHOLD == 0.2


def test_predict_one_and_batch_agree(tmp_path):
    clean_df = pd.read_csv("data/processed/orders_clean.csv").drop(columns=["refund_requested"])
    sample_csv = tmp_path / "sample_orders.csv"
    out_csv = tmp_path / "sample_preds.csv"
    sample_20 = clean_df.head(20).copy()
    sample_20.to_csv(sample_csv, index=False)

    batch_df = predict_batch(sample_csv, out_csv)
    assert out_csv.exists()
    assert len(batch_df) == 20

    for idx in range(20):
        row_dict = sample_20.iloc[idx].to_dict()
        p_one = predict_one(row_dict)
        p_batch = float(batch_df["risk_probability"].iloc[idx])
        assert abs(p_one - p_batch) < 1e-9
