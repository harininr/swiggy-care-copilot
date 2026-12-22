"""Tests for Part C acceptance criteria."""

import math
from pathlib import Path
import re

import pandas as pd

from src.text import classify_ticket, clean_text, preprocess, tfidf_manual


def test_clean_text_all_900_tickets():
    tickets = pd.read_csv("data/raw/tickets.csv")
    assert len(tickets) == 900
    for text in tickets["ticket_text"]:
        cleaned = clean_text(text)
        assert isinstance(cleaned, str)
        assert "http" not in cleaned
        assert "@" not in cleaned
        assert "#" not in cleaned
        assert not re.search(r"\bord\d+\b", cleaned)
        assert not re.search(r"[0-9]", cleaned)
        assert re.fullmatch(r"[a-z ]+", cleaned)


def test_tfidf_manual_exact_formula():
    corpus = ["refund order late", "refund bank", "late delivery"]
    # doc 0: count("refund")=1, len=3 => tf=1/3; N=3, df=2 => idf=log(3/2)
    expected = (1 / 3) * math.log(3 / 2)
    got = tfidf_manual(corpus, 0, "refund")
    assert abs(got - expected) < 1e-12
    assert tfidf_manual(corpus, 0, "missing") == 0.0


def test_part_c_artifacts_and_routing():
    assert Path("models/ticket_tfidf_v1.pkl").exists()
    assert Path("models/ticket_mlp_v1.pt").exists()
    assert Path("docs/text_report.md").exists()

    cat, conf = classify_ticket("my order has not arrived and it is late")
    assert cat == "late_delivery"
    assert 0.0 < conf <= 1.0

    # Also verify preprocess works cleanly
    assert "deliveri" in preprocess("My delivery was delayed!!!")
