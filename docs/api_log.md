# API Request Log & Inference Timing Benchmark (Part F)

## Server Start Command
```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

## Health Check (`GET /health`)
- **HTTP Status**: `200` | **Response Time**: `6.29 ms`
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 1. POST `/predict-risk` (Real Local Calls)

### Call 1: Valid high-delay order (`ORD000266`)
- **HTTP Status**: `200` | **Response Time**: `27.93 ms`
- **Request JSON**:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
- **Response JSON**:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.7505395412445068,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

### Call 2: Valid normal order (`ORD000002`)
- **HTTP Status**: `200` | **Response Time**: `7.65 ms`
- **Request JSON**:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
- **Response JSON**:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.07129792124032974,
  "risk_threshold": 0.2,
  "is_high_risk": false
}
```

### Call 3: Invalid payload (`items_count=0`, `city_tier='InvalidTier'`)
- **HTTP Status**: `422` | **Response Time**: `3.38 ms`
- **Request JSON**:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "InvalidTier",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 0,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
- **Response JSON**:
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Input should be 'Metro' or 'Tier-2'",
      "input": "InvalidTier",
      "ctx": {
        "expected": "'Metro' or 'Tier-2'"
      }
    },
    {
      "type": "greater_than_equal",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "input": 0,
      "ctx": {
        "ge": 1
      }
    }
  ]
}
```

## 2. POST `/triage` (Real Local Calls)

### Call 1: Valid late-delivery ticket
- **HTTP Status**: `200` | **Response Time**: `256.26 ms`
- **Request JSON**:
```json
{
  "ticket_text": "My dinner is 45 minutes late and the rider is stuck"
}
```
- **Response JSON**:
```json
{
  "category": "late_delivery",
  "confidence": 0.8574797511100769
}
```

### Call 2: Valid payment-failure ticket
- **HTTP Status**: `200` | **Response Time**: `100.81 ms`
- **Request JSON**:
```json
{
  "ticket_text": "UPI debited 450 rupees but order shows unpaid"
}
```
- **Response JSON**:
```json
{
  "category": "payment_failure",
  "confidence": 0.9997920393943787
}
```

### Call 3: Invalid blank ticket text
- **HTTP Status**: `422` | **Response Time**: `3.33 ms`
- **Request JSON**:
```json
{
  "ticket_text": "   "
}
```
- **Response JSON**:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text must not be blank.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## 3. POST `/ask` (Real Local Calls)

### Call 1: Valid order compensation query (`ORD000266`)
- **HTTP Status**: `200` | **Response Time**: `141.28 ms`
- **Request JSON**:
```json
{
  "session_id": "demo-01",
  "message": "ORD000266 was delivered late, what compensation do I get?"
}
```
- **Response JSON**:
```json
{
  "session_id": "demo-01",
  "answer": "Order ORD000266 (promised 30 min, actual 134 min) had a delay of 104 minutes, so late-delivery compensation under policy P01 is INR 100 (refund risk probability: 0.751, high_risk=True). [P01]",
  "trace": [
    {
      "thought": "Valid order ID ORD000266 (from message); fetch order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found; check P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score refund risk for ORD000266 using model_v2.pkl.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7505395412445068,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

### Call 2: Valid policy question (card refund)
- **HTTP Status**: `200` | **Response Time**: `113.97 ms`
- **Request JSON**:
```json
{
  "session_id": "demo-01",
  "message": "How long does a card refund take?"
}
```
- **Response JSON**:
```json
{
  "session_id": "demo-01",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "Ticket classified as refund_status (0.99) without an order ID; search policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "chunk_id": "P02",
          "score": 0.7222
        },
        {
          "chunk_id": "P01",
          "score": 0.379
        },
        {
          "chunk_id": "P05",
          "score": 0.3724
        }
      ]
    }
  ]
}
```

### Call 3: Invalid blank session_id
- **HTTP Status**: `422` | **Response Time**: `3.18 ms`
- **Request JSON**:
```json
{
  "session_id": "  ",
  "message": "Hello"
}
```
- **Response JSON**:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Value error, Field must not be blank.",
      "input": "  ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```


## 4. Batch vs. Real-Time Prediction Benchmark (`src/predict.py`)
| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one`) | 100 sequential single-order calls | 281.10 | 2.8110 |
| Batch (`predict_batch`) | 1 CSV call over 4,000 orders | 12.51 | 0.0031 |

### When to Use Each Mode
`predict_batch` is dramatically faster per order (`0.0031 ms` vs `2.8110 ms`) because DataFrame feature engineering, segment lookup, scaling, and XGBoost scoring vectorize across all 4,000 rows in one pass; it should be used for scheduled nightly/hourly proactive outreach queues over active or recently delayed orders.
`predict_one` should be used for real-time interactive care workflows—such as inside `/ask` when a customer messages about a specific order, or on the `/predict-risk` endpoint during live order monitoring—where an immediate single-order decision is needed in ~2.8 ms without waiting for a batch job.
