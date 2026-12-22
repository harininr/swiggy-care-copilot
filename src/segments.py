"""Customer segmentation pipeline for Part B."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")
MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order features into one row per distinct customer_id."""
    return (
        orders_df.groupby("customer_id", as_index=False)[SEG_COLS]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )


def evaluate_k_range(
    cust_df: pd.DataFrame, k_values: range = range(2, 7), random_state: int = 42
) -> pd.DataFrame:
    """Standardize customer features and compute K-Means inertia and silhouette scores."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(cust_df[SEG_COLS])
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(x_scaled)
        rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(x_scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def _assign_business_names(cust_df: pd.DataFrame, labels: pd.Series) -> dict[int, str]:
    """Map numeric cluster IDs to business names based on cluster centroids."""
    summary = cust_df.assign(cluster=labels).groupby("cluster")[SEG_COLS].mean()
    # Identify each cluster deterministically by its strongest distinguishing centroid trait
    high_aov_cid = int(summary["avg_order_value_inr"].idxmax())
    remaining = [c for c in summary.index if c != high_aov_cid]
    freq_cid = int(summary.loc[remaining, "orders_last_90d"].idxmax())
    remaining = [c for c in remaining if c != freq_cid]
    names = {
        high_aov_cid: "High-Value Loyalists",
        freq_cid: "Frequent Regulars",
    }
    for idx, cid in enumerate(remaining):
        names[int(cid)] = "New Occasional" if idx == 0 else f"Segment-{cid}"
    return names


def fit_and_assign_segments(
    orders_df: pd.DataFrame, k: int = 3, random_state: int = 42
) -> dict[str, Any]:
    """Fit customer segmentation, join segments to orders, and compute profiles."""
    cust_df = build_customer_table(orders_df)
    k_metrics = evaluate_k_range(cust_df, random_state=random_state)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(cust_df[SEG_COLS])
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    cluster_ids = pd.Series(kmeans.fit_predict(x_scaled), index=cust_df.index)
    cluster_names = _assign_business_names(cust_df, cluster_ids)

    cust_segments = pd.DataFrame(
        {
            "customer_id": cust_df["customer_id"],
            "segment": cluster_ids.map(cluster_names),
        }
    )

    orders_model = orders_df.merge(cust_segments, on="customer_id", how="left")
    if orders_model["segment"].isna().any():
        raise ValueError("Missing segment assignment after joining on customer_id.")

    cust_profile = (
        cust_df.assign(segment=cust_segments["segment"])
        .groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )
    order_refund = (
        orders_model.groupby("segment", as_index=False)["refund_requested"]
        .agg(orders="count", order_refund_rate="mean")
    )
    profile = cust_profile.merge(order_refund, on="segment").sort_values(
        "mean_orders_last_90d", ascending=False
    )

    return {
        "k_metrics": k_metrics,
        "profile": profile,
        "customer_segments": cust_segments,
        "orders_model": orders_model,
        "bundle": {
            "scaler": scaler,
            "kmeans": kmeans,
            "cluster_names": cluster_names,
            "feature_cols": SEG_COLS,
        },
    }


def main() -> dict[str, Any]:
    """Run segmentation pipeline and persist processed datasets and segmenter."""
    orders_df = pd.read_csv(FEATURES_ORDERS_PATH)
    res = fit_and_assign_segments(orders_df, k=3, random_state=42)

    MODEL_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEGMENTER_PATH.parent.mkdir(parents=True, exist_ok=True)

    res["orders_model"].to_csv(MODEL_ORDERS_PATH, index=False)
    res["customer_segments"].to_csv(CUSTOMER_SEGMENTS_PATH, index=False)
    joblib.dump(res["bundle"], SEGMENTER_PATH)

    print("K-Means Evaluation (K=2..6):")
    print(res["k_metrics"].to_string(index=False))
    print("\nSegment Profiles (K=3):")
    print(res["profile"].to_string(index=False))
    return res


if __name__ == "__main__":
    main()
