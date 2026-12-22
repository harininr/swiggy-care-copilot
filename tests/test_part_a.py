"""Tests for Part A acceptance criteria."""

from pathlib import Path

import pandas as pd

from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.features import build_features


def test_raw_files_exist_and_audit():
    assert Path("data/raw/orders.csv").exists()
    assert Path("data/raw/tickets.csv").exists()
    assert Path("data/raw/policies.md").exists()
    raw = read_orders("data/raw/orders.csv")
    tickets = read_tickets("data/raw/tickets.csv")
    audit = audit_orders(raw)
    assert audit["shape"] == (4080, 21)
    assert audit["duplicate_rows"] == 80
    assert tickets.shape == (900, 4)


def test_clean_orders_contract():
    raw = read_orders("data/raw/orders.csv")
    clean = clean_orders(raw)
    assert len(clean) == 4000
    assert int(clean.isna().sum().sum()) == 0
    assert clean["order_id"].nunique() == 4000
    assert pd.api.types.is_datetime64_any_dtype(clean["order_date"])
    assert clean["is_high_value_order"].dtype == bool
    assert int(clean["is_high_value_order"].sum()) > 8


def test_build_features_contract():
    clean = pd.read_csv("data/processed/orders_clean.csv")
    feat = build_features(clean)
    required = {
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
        "customer_id",
        "order_id",
        "refund_requested",
    }
    assert required.issubset(set(feat.columns))
    assert int(feat["distance_band"].isna().sum()) == 0
    assert set(feat["membership_level_code"].unique()) == {0, 1, 2}

    # Verify Basic < Silver < Gold mapping
    merged = clean[["order_id", "membership_level"]].merge(
        feat[["order_id", "membership_level_code"]], on="order_id"
    )
    level_codes = merged.groupby("membership_level")["membership_level_code"].first().to_dict()
    assert level_codes["Basic"] < level_codes["Silver"] < level_codes["Gold"]

    # Verify single-row build_features produces identical columns (without refund_requested)
    one_row = clean.drop(columns=["refund_requested"]).iloc[[0]]
    one_feat = build_features(one_row)
    expected_cols = [c for c in feat.columns if c != "refund_requested"]
    assert list(one_feat.columns) == expected_cols
