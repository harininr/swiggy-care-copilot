"""Model loading, real-time single-order prediction, and batch prediction for Parts B and F."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import build_features, prepare_model_features
from src.segments import SEG_COLS

RISK_THRESHOLD = 0.2

MODELS_DIR = Path("models")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")


@lru_cache(maxsize=4)
def load_model(version: str = "v2") -> Any:
    """Load a serialized refund-risk model ('v1' or 'v2')."""
    norm = version.strip().lower()
    if norm in ("v1", "model_v1"):
        path = MODELS_DIR / "model_v1.pkl"
    elif norm in ("v2", "model_v2"):
        path = MODELS_DIR / "model_v2.pkl"
    else:
        raise ValueError(f"Unsupported model version: {version!r}. Expected 'v1' or 'v2'.")
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_segment_map() -> dict[str, str]:
    """Load customer_id -> segment lookup table from Part B."""
    seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
    return dict(zip(seg_df["customer_id"], seg_df["segment"]))


@lru_cache(maxsize=1)
def _load_segmenter() -> dict[str, Any]:
    """Load K-Means fallback bundle for unseen customer_ids."""
    return joblib.load(SEGMENTER_PATH)


def _attach_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Attach segment column by customer_id lookup, falling back to K-Means for unseen customers."""
    seg_map = _load_segment_map()
    out = df.copy()
    out["segment"] = out["customer_id"].map(seg_map)
    missing_mask = out["segment"].isna()
    if missing_mask.any():
        bundle = _load_segmenter()
        x_seg = bundle["scaler"].transform(out.loc[missing_mask, SEG_COLS])
        cids = bundle["kmeans"].predict(x_seg)
        out.loc[missing_mask, "segment"] = [bundle["cluster_names"][int(c)] for c in cids]
    return out


def _score_orders_df(df: pd.DataFrame, model: Any) -> pd.Series:
    """Run identical feature engineering, segment lookup, and model scoring on a cleaned-order DataFrame."""
    feat_df = build_features(df)
    feat_with_seg = _attach_segments(feat_df)
    x = prepare_model_features(feat_with_seg)
    if hasattr(model, "feature_names_in_"):
        x = x[list(model.feature_names_in_)]
    probs = model.predict_proba(x)[:, 1]
    return pd.Series(probs, index=df.index, dtype="float64")


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund probability for a single cleaned-order dictionary."""
    model = load_model(version)
    df = pd.DataFrame([order_dict])
    probs = _score_orders_df(df, model)
    return float(probs.iloc[0])


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path,
    version: str = "v2",
) -> pd.DataFrame:
    """Score a CSV of cleaned orders, write predictions to output_csv, and return the result DataFrame."""
    model = load_model(version)
    df = pd.read_csv(input_csv)
    probs = _score_orders_df(df, model)

    result = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "customer_id": df["customer_id"],
            "risk_probability": probs,
            "is_high_risk": (probs >= RISK_THRESHOLD).astype(bool),
        }
    )
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result
