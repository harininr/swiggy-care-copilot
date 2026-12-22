"""Plain Python tool functions with docstrings for the Part E care agent."""

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


@lru_cache(maxsize=1)
def _load_clean_orders() -> pd.DataFrame:
    """Load cleaned orders indexed by order_id for fast lookup."""
    return pd.read_csv(CLEAN_ORDERS_PATH).set_index("order_id", drop=False)


def is_valid_order_id(order_id: str) -> bool:
    """Return True if order_id matches ORD followed by exactly six digits."""
    return isinstance(order_id, str) and bool(ORDER_ID_RE.fullmatch(order_id.strip()))


def get_order_details(order_id: str) -> dict[str, Any]:
    """Look up an order in orders_clean.csv and return key delivery and billing fields."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id.strip()):
        return {
            "error": (
                f"Malformed order ID {order_id!r}. "
                "Order IDs must match 'ORD' followed by exactly six digits (for example, ORD000266)."
            )
        }
    oid = order_id.strip()
    orders = _load_clean_orders()
    if oid not in orders.index:
        return {"error": f"Order {oid} was not found in the order records."}

    row = orders.loc[oid]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": oid,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply policy P01 to compute late-delivery wallet credit in INR for an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "promised_eta_min": details["promised_eta_min"],
        "actual_delivery_min": details["actual_delivery_min"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Build order features, score with models/model_v2.pkl, and flag against RISK_THRESHOLD."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id.strip()):
        return {
            "error": (
                f"Malformed order ID {order_id!r}. "
                "Order IDs must match 'ORD' followed by exactly six digits."
            )
        }
    oid = order_id.strip()
    orders = _load_clean_orders()
    if oid not in orders.index:
        return {"error": f"Order {oid} was not found in the order records."}

    row_dict = orders.loc[oid].to_dict()
    row_dict.pop("refund_requested", None)
    prob = predict_one(row_dict, version="v2")
    return {
        "order_id": oid,
        "risk_probability": float(prob),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve the top-3 matching care policy sections for a query."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": results,
    }
