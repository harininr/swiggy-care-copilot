"""Tests for Part E acceptance criteria."""

from pathlib import Path

from src.agent import SCRIPTED_TURNS, run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)


def test_four_tools_contracts():
    assert get_order_details("ORD00026")["error"]
    assert get_order_details("ORD999999")["error"]
    d = get_order_details("ORD000266")
    assert d["promised_eta_min"] == 30
    assert d["actual_delivery_min"] == 134
    assert d["delay_min"] == 104

    assert check_delay_compensation("ORD000266")["compensation_inr"] == 100
    assert check_delay_compensation("ORD000047")["compensation_inr"] == 50
    assert check_delay_compensation("ORD000009")["compensation_inr"] == 50
    assert check_delay_compensation("ORD000001")["compensation_inr"] == 0
    assert check_delay_compensation("ORD000002")["compensation_inr"] == 0

    r = predict_refund_risk("ORD000266")
    assert "risk_probability" in r and "is_high_risk" in r
    p = search_policy("card refund")
    assert len(p["results"]) == 3


def test_invalid_inputs_and_trace_schema():
    for msg in ("", "   ", "Where is ORD00026?"):
        res = run_agent(msg, Memory())
        assert res["tools_called"] == []
        for entry in res["trace"]:
            assert {"thought", "action", "action_input", "observation"}.issubset(entry.keys())

    res_unk = run_agent("ORD999999 never reached me", Memory())
    assert res_unk["tools_called"] == ["get_order_details"]
    assert "not found" in res_unk["answer"].lower() or "could not find" in res_unk["answer"].lower()


def test_scripted_12_turn_session_memory():
    mem = Memory()
    results = []
    for msg in SCRIPTED_TURNS:
        res = run_agent(msg, mem)
        assert res["buffer_tokens"] <= MAX_CONTEXT_TOKENS
        results.append(res)

    # Turn 3 remembered ORD000266 -> 104 min, INR 100
    assert "ORD000266" in results[2]["answer"]
    assert "104" in results[2]["answer"]
    assert "100" in results[2]["answer"]

    # Turn 11 dropped older turns and recalls ORD000266 + Aarav from key_facts
    assert results[10]["dropped_turns"] > 0
    assert "ORD000266" in results[10]["answer"]
    assert "Aarav" in results[10]["answer"]
    assert results[10]["answer"].endswith("[MEMORY]")

    # Turn 12 recalls Turn 6 via vector memory
    assert results[11]["recalled_turns"][0]["turn_number"] == 6
    assert "6" in results[11]["answer"]
    assert "mobile number" in results[11]["answer"].lower()
    assert results[11]["answer"].endswith("[MEMORY]")


def test_eight_scenarios_and_report():
    assert Path("docs/agent_report.md").exists()
    s8 = run_agent("How long does a card refund take?", Memory())
    assert s8["tools_called"] == ["search_policy"]
    assert "[P02]" in s8["answer"]


def test_memory_city_not_overwritten_by_from_phrase():
    mem = Memory()
    run_agent("Hi, I am Aarav from Pune.", mem)
    run_agent("Money was debited from a bank account for my order.", mem)
    assert mem.get_fact("city") == "Pune"
    res = run_agent("Where am I from?", mem)
    assert "Pune" in res["answer"]
    assert res["answer"].endswith("[MEMORY]")
