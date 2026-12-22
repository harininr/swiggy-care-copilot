"""Tests for Part D acceptance criteria."""

from pathlib import Path

from src.llm import MIN_SCORE, REFUSAL_TEXT, answer, build_prompt, mock_llm
from src.rag import (
    EVAL_QUESTIONS,
    chunk_by_section,
    chunk_fixed_size,
    cosine_sim,
    load_policies_text,
    load_store,
    retrieve,
    verify_cosine_implementation,
)
from src.text import encode_texts


def test_chunkers_and_store():
    text = load_policies_text()
    sec = chunk_by_section(text)
    fix = chunk_fixed_size(text, size=200)
    assert len(sec) == 12
    assert [c["chunk_id"] for c in sec] == [f"P{i:02d}" for i in range(1, 13)]
    assert len(fix) > 12
    assert Path("data/processed/policy_store.json").exists()
    store = load_store()
    assert len(store) == 12
    assert all(len(entry["embedding"]) == 384 for entry in store)


def test_cosine_sim_matches_sklearn():
    sec = chunk_by_section(load_policies_text())
    emb = encode_texts([c["text"] for c in sec])
    diff = verify_cosine_implementation(emb)
    assert diff < 1e-6
    assert abs(cosine_sim([1.0, 0.0], [0.0, 1.0])) < 1e-12


def test_retrieve_sorted_descending():
    res = retrieve("How long does a card refund take?", k=3)
    assert len(res) == 3
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)
    assert res[0]["chunk_id"] == "P02"


def test_prompt_and_mock_llm():
    chunks = retrieve("Amount debited from my UPI", k=3)
    prompt = build_prompt("Amount debited from my UPI", chunks, history="user: hi")
    for sec in ("Goal:", "Context:", "Constraint:", "Format:", "Example:"):
        assert sec in prompt
    assert "[P05]" in prompt
    out1 = mock_llm(prompt)
    out2 = mock_llm(prompt)
    assert out1 == out2
    assert out1.endswith("[P05]")
    assert len(out1.split()) <= 80

    # Also support tuple and string chunk formats in build_prompt
    p_tuple = build_prompt("UPI?", [("P05", "Reversal within 48 hours.", 0.9)], "")
    assert mock_llm(p_tuple) == "Reversal within 48 hours. [P05]"
    p_str = build_prompt("UPI?", ["[P05] Reversal within 48 hours."], "")
    assert mock_llm(p_str) == "Reversal within 48 hours. [P05]"


def test_out_of_scope_refusals():
    oos = [
        "What is the capital of Australia?",
        "Recommend a good laptop under 60000 rupees",
        "How do I invest in mutual funds?",
    ]
    for q in oos:
        assert answer(q, min_score=MIN_SCORE) == REFUSAL_TEXT
    assert len(EVAL_QUESTIONS) == 12
