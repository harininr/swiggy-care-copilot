"""FastAPI service exposing health, refund-risk prediction, ticket triage, and care agent endpoints."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.rag import load_store
from src.text import classify_ticket, get_embedder

MODEL_VERSION = "v2"
SESSIONS: dict[str, Memory] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload local models and policy store on startup for consistent low latency."""
    load_model(MODEL_VERSION)
    get_embedder()
    load_store()
    yield


app = FastAPI(
    title="Swiggy Care Copilot API",
    version="1.0.0",
    description="Refund-risk scoring, ticket triage, and policy-grounded care agent API.",
    lifespan=lifespan,
)


class OrderRiskRequest(BaseModel):
    """Cleaned-order payload matching predict_one inputs (excluding refund_requested)."""

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                datetime.strptime(value, fmt)
                return value
            except ValueError:
                continue
        raise ValueError("order_date must be in YYYY-MM-DD or DD-MM-YYYY format.")


class OrderRiskResponse(BaseModel):
    """Refund-risk scoring response with probability, threshold, and boolean flag."""

    order_id: str
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    """Incoming care ticket payload for queue classification."""

    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ticket_text must not be blank.")
        return value


class TriageResponse(BaseModel):
    """Predicted ticket routing category and softmax confidence score."""

    category: str
    confidence: float


class AskRequest(BaseModel):
    """Stateful care agent message payload keyed by session_id."""

    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value


class AskResponse(BaseModel):
    """Care agent response with session ID, grounded answer, and execution trace."""

    session_id: str
    answer: str
    trace: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service status and active refund-risk model version."""
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk", response_model=OrderRiskResponse)
def predict_risk(payload: OrderRiskRequest) -> OrderRiskResponse:
    """Score a single cleaned order for refund probability."""
    prob = predict_one(payload.model_dump(), version=MODEL_VERSION)
    return OrderRiskResponse(
        order_id=payload.order_id,
        risk_probability=prob,
        risk_threshold=RISK_THRESHOLD,
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    """Classify an incoming care ticket into a routing category."""
    category, confidence = classify_ticket(payload.ticket_text)
    return TriageResponse(category=category, confidence=confidence)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Run the stateful care agent for a given session_id."""
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session=session)
    return AskResponse(
        session_id=payload.session_id,
        answer=result["answer"],
        trace=result["trace"],
    )
