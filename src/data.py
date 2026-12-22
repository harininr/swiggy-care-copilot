"""Data loading, auditing, EDA computation, and cleaning utilities for Part A."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_ORDERS_PATH = Path("data/raw/orders.csv")
RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")


def read_orders(path: str | Path = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Read the raw or processed orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Read the raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural audit metrics for an orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df.select_dtypes(include="number").describe(),
    }


def iqr_fences(series: pd.Series) -> tuple[float, float, float, float, float]:
    """Compute Q1, Q3, IQR, lower fence, and upper fence for a numeric series."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return q1, q3, iqr, lower, upper


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate orders, parse order_date, impute missing values, and flag IQR outliers."""
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()

    if not pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")

    # Median imputation is robust to skewness and preserves realistic rating/age values.
    for col in ("restaurant_rating", "customer_age"):
        if out[col].isna().any():
            out[col] = out[col].fillna(float(out[col].median()))

    _, _, _, lower, upper = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (
        (out["order_value_inr"] < lower) | (out["order_value_inr"] > upper)
    ).astype(bool)

    return out


def compute_eda_stats(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA statistics (a)-(d) on the deduplicated raw orders."""
    df = raw_df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    target_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]

    five_num = []
    outlier_rows = []
    for col in target_cols:
        s = df[col].dropna()
        q1, q3, iqr, lower, upper = iqr_fences(s)
        skew = float(s.skew())
        five_num.append(
            {
                "column": col,
                "min": float(s.min()),
                "q1": q1,
                "median": float(s.median()),
                "q3": q3,
                "max": float(s.max()),
                "skewness": skew,
            }
        )
        n_low = int((s < lower).sum())
        n_high = int((s > upper).sum())
        outlier_rows.append(
            {
                "column": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "outliers_below": n_low,
                "outliers_above": n_high,
                "total_outliers": n_low + n_high,
            }
        )

    num_df = df.select_dtypes(include="number")
    corr_series = (
        num_df.corr(numeric_only=True)["refund_requested"]
        .drop("refund_requested")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    refund_by_group = {}
    for grp_col in ("city_tier", "payment_mode", "weather"):
        grp = (
            df.groupby(grp_col, as_index=False)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate="mean")
        )
        grp["refund_rate_pct"] = grp["refund_rate"] * 100.0
        refund_by_group[grp_col] = grp

    return {
        "five_number": pd.DataFrame(five_num),
        "outliers": pd.DataFrame(outlier_rows),
        "correlations": corr_series,
        "refund_by_group": refund_by_group,
        "n_unique_orders": len(df),
        "n_unique_customers": int(df["customer_id"].nunique()),
    }


_INT_DISPLAY_COLS = {
    "k",
    "epoch",
    "tp",
    "fp",
    "fn",
    "tn",
    "total_cost_inr",
    "candidates_evaluated",
    "q_num",
    "keyword_overlap_words",
    "buffer_tokens",
    "older_turns_dropped",
    "turn",
    "scenario",
}


def _df_to_markdown_table(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if isinstance(val, (int, np.integer)):
                cells.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                if col in _INT_DISPLAY_COLS and float(val).is_integer():
                    cells.append(str(int(val)))
                else:
                    cells.append(f"{val:{float_fmt}}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_part_a_reports(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    audit_doc_path: Path = Path("docs/data_audit.md"),
    eda_doc_path: Path = Path("docs/eda_findings.md"),
) -> None:
    """Generate docs/data_audit.md and docs/eda_findings.md from actual computed metrics."""
    audit = audit_orders(raw_df)
    eda = compute_eda_stats(raw_df)

    schema_df = pd.DataFrame(
        {
            "column": list(audit["dtypes"].keys()),
            "dtype": list(audit["dtypes"].values()),
            "missing_count": [audit["missing_counts"][c] for c in audit["dtypes"]],
        }
    )

    desc_df = audit["numeric_describe"].T.reset_index().rename(columns={"index": "column"})
    clean_missing = int(clean_df.isna().sum().sum())
    clean_unique_ids = int(clean_df["order_id"].nunique())
    flagged_outliers = int(clean_df["is_high_value_order"].sum())
    dedup_raw = raw_df.drop_duplicates(keep="first")
    rating_missing_dedup = int(dedup_raw["restaurant_rating"].isna().sum())
    age_missing_dedup = int(dedup_raw["customer_age"].isna().sum())
    rating_med = float(dedup_raw["restaurant_rating"].median())
    age_med = float(dedup_raw["customer_age"].median())

    audit_md = f"""# Data Audit Report (Part A)

## 1. Raw Dataset Overview
- **Raw shape (`data/raw/orders.csv`)**: `{audit['shape'][0]}` rows x `{audit['shape'][1]}` columns
- **Exact duplicate rows**: `{audit['duplicate_rows']}`
- **Deduplicated unique orders**: `{len(clean_df)}`
- **Distinct customers**: `{eda['n_unique_customers']}`
- **Target positive count (`refund_requested == 1`)**: `{int(clean_df['refund_requested'].sum())}` (`{clean_df['refund_requested'].mean() * 100:.3f}%`)

## 2. Schema, Data Types, and Missing Values (Raw Orders)
{_df_to_markdown_table(schema_df, float_fmt=".0f")}

## 3. Numeric Summary Statistics (`df.describe()` on Raw Orders)
{_df_to_markdown_table(desc_df, float_fmt=".2f")}

## 4. Cleaning Decisions (`src/data.py: clean_orders`)
- **Deduplication**: Removed `{audit['duplicate_rows']}` exact duplicate rows using `drop_duplicates(keep="first")`, leaving `{len(clean_df)}` unique orders (`{clean_unique_ids}` unique `order_id` values) and `{clean_missing}` remaining missing values after imputation.
- **Date parsing**: Converted `order_date` from string to `datetime64` with explicit format `"%d-%m-%Y"` so day-first Indian dates are never misparsed as month-first.
- **Missing value imputation**:
  - `restaurant_rating` (`{audit['missing_counts']['restaurant_rating']}` missing raw cells; `{rating_missing_dedup}` after deduplication): Filled with the deduplicated median (`{rating_med:.1f}`). The rating distribution is bounded in `[2.5, 5.0]` and left-skewed, so the median is robust to extreme low ratings and keeps imputed values on the observed rating scale.
  - `customer_age` (`{audit['missing_counts']['customer_age']}` missing raw cells; `{age_missing_dedup}` after deduplication): Filled with the deduplicated median (`{age_med:.1f}`). Using the median avoids fractional distortion and resists skew compared with the mean.
- **Outlier handling (`is_high_value_order`)**: Flagged `{flagged_outliers}` orders (`{flagged_outliers / len(clean_df) * 100:.2f}%`) outside the 1.5 x IQR fences of `order_value_inr` using the boolean column `is_high_value_order` instead of deleting rows. Deleting these rows would be wrong because high-value orders (including legitimate bulk/premium orders and injected extremes) are real operational events that carry refund-risk signal and must still be scored at inference time.

## 5. Feature Engineering Decisions (`src/features.py: build_features`)
- **Distance binning (`distance_band`)**: Manually defined bin edges `[0.0, 3.0, 6.0, 10.0, inf]` with labels `["0-3km", "3-6km", "6-10km", "10+km"]` (`include_lowest=True`), covering the full `[0.4, 14.0]` km range and any larger unseen distances with zero missing bands.
- **Ordinal encoding (`membership_level_code`)**: Mapped explicitly as `Basic: 0`, `Silver: 1`, `Gold: 2` (`Basic < Silver < Gold`). Alphabetical integer encoding (`Basic=0, Gold=1, Silver=2`) would be wrong because it places `Gold` between `Basic` and `Silver`, reversing the true monotonic order of loyalty tier and order frequency.
- **No scaling in `build_features`**: Numeric scaling is deferred to Part B (`src/train.py`), where `StandardScaler` is fitted strictly on the 80% training split and applied to the 20% test split so no test-set mean or variance leaks into training. Known simplification: the Part A imputation medians, IQR outlier bounds, and Part B clustering statistics are computed across all rows by design.
"""
    audit_doc_path.parent.mkdir(parents=True, exist_ok=True)
    audit_doc_path.write_text(audit_md, encoding="utf-8")

    five_df = eda["five_number"]
    most_skewed = five_df.loc[five_df["skewness"].abs().idxmax()]
    out_df = eda["outliers"]
    corr_df = eda["correlations"].reset_index()
    corr_df.columns = ["feature", "pearson_corr_with_refund_requested"]

    eda_md = f"""# Exploratory Data Analysis Findings (Part A)

Computed on the `{eda['n_unique_orders']}` unique deduplicated orders (`{eda['n_unique_customers']}` distinct customers).

## (a) Five-Number Summary & Skewness
{_df_to_markdown_table(five_df, float_fmt=".4f")}

- **Most skewed column**: `{most_skewed['column']}` (skewness = `{most_skewed['skewness']:.4f}`), because a long right tail of extreme high values (including the 8 injected orders between INR 4,500 and 9,000 plus premium-segment orders) stretches the upper range far past the median (`{most_skewed['median']:.1f}`).

## (b) Outliers by the 1.5 x IQR Rule (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`)
{_df_to_markdown_table(out_df, float_fmt=".4f")}

## (c) Correlation of Numeric Features with `refund_requested` (Sorted by `|r|`)
{_df_to_markdown_table(corr_df, float_fmt=".4f")}

## (d) Refund Rate by `city_tier`, `payment_mode`, and `weather`
### By `city_tier`
{_df_to_markdown_table(eda['refund_by_group']['city_tier'], float_fmt=".2f")}

### By `payment_mode`
{_df_to_markdown_table(eda['refund_by_group']['payment_mode'], float_fmt=".2f")}

### By `weather`
{_df_to_markdown_table(eda['refund_by_group']['weather'], float_fmt=".2f")}
"""
    eda_doc_path.parent.mkdir(parents=True, exist_ok=True)
    eda_doc_path.write_text(eda_md, encoding="utf-8")


def main() -> None:
    """Run Part A data audit, EDA report generation, and order cleaning."""
    raw_df = read_orders(RAW_ORDERS_PATH)
    clean_df = clean_orders(raw_df)
    CLEAN_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_ORDERS_PATH, index=False)
    write_part_a_reports(raw_df, clean_df)
    print(f"Saved cleaned orders: {clean_df.shape} -> {CLEAN_ORDERS_PATH}")


if __name__ == "__main__":
    main()
