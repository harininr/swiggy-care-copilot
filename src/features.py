"""Feature engineering pipeline for Part A."""

from pathlib import Path

import pandas as pd

CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")
FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 3.0, 6.0, 10.0, float("inf")]
DISTANCE_LABELS = ["0-3km", "3-6km", "6-10km", "10+km"]

ONE_HOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def _parse_order_dates(series: pd.Series) -> pd.Series:
    """Parse order_date whether already datetime, ISO YYYY-MM-DD, or DD-MM-YYYY."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    try:
        return pd.to_datetime(series, format="%Y-%m-%d")
    except (ValueError, TypeError):
        return pd.to_datetime(series, format="%d-%m-%Y")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform cleaned orders into model-ready unscaled features."""
    out = df.copy()
    dates = _parse_order_dates(out["order_date"])

    out["order_month"] = dates.dt.month.astype(int)
    out["order_dayofweek"] = dates.dt.day_of_week.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = (out["actual_delivery_min"] - out["promised_eta_min"]).astype(int)
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    if not out["membership_level"].isin(MEMBERSHIP_MAP).all():
        unknown = sorted(set(out["membership_level"]) - set(MEMBERSHIP_MAP))
        raise ValueError(f"Unknown membership_level values: {unknown}")
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP).astype(int)

    out["is_high_value_order"] = out["is_high_value_order"].astype(int)

    for col, categories in ONE_HOT_CATEGORIES.items():
        for cat in categories:
            out[f"{col}_{cat}"] = (out[col] == cat).astype(int)

    drop_cols = [
        "order_date",
        "city",
        "membership_level",
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather",
    ]
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])

    # Keep consistent column order regardless of input order or single-row invocation
    base_cols = [
        "order_id",
        "customer_id",
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
        "is_high_value_order",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
    ]
    ohe_cols = [
        f"{col}_{cat}"
        for col, categories in ONE_HOT_CATEGORIES.items()
        for cat in categories
    ]
    ordered = base_cols + ohe_cols
    if "refund_requested" in out.columns:
        ordered.append("refund_requested")
    return out[ordered]


SEGMENT_CATEGORIES = [
    "Frequent Regulars",
    "High-Value Loyalists",
    "New Occasional",
]


def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert engineered order DataFrame (with segment) into numeric model columns."""
    out = df.copy()
    for label in DISTANCE_LABELS:
        out[f"distance_band_{label}"] = (out["distance_band"] == label).astype(int)
    for seg in SEGMENT_CATEGORIES:
        out[f"segment_{seg}"] = (out["segment"] == seg).astype(int)

    drop_cols = ["order_id", "customer_id", "distance_band", "segment", "refund_requested"]
    feature_cols = [c for c in out.columns if c not in drop_cols]
    return out[feature_cols].astype(float)


def main() -> None:
    """Build features from cleaned orders and save to data/processed/orders_features.csv."""
    clean_df = pd.read_csv(CLEAN_ORDERS_PATH)
    feat_df = build_features(clean_df)
    FEATURES_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(FEATURES_ORDERS_PATH, index=False)
    print(f"Saved order features: {feat_df.shape} -> {FEATURES_ORDERS_PATH}")


if __name__ == "__main__":
    main()
