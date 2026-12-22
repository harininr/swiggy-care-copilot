"""Dual-tier conversation memory (buffer with token cap, key facts, and vector recall) for Part E."""

import re
from typing import Any

from src.rag import cosine_sim
from src.text import encode_texts

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(r"\b(?:i am|my name is)\s+([a-zA-Z]+)\b", flags=re.IGNORECASE)
_CITY_RE = re.compile(
    r"\bfrom\s+([A-Za-z][A-Za-z-]{1,20}(?:\s+[A-Za-z][A-Za-z-]{1,15})?)"
    r"(?=[.,!?]|$|\s+(?:and|my|with|on|about|who|where|since|for)\b)",
    flags=re.IGNORECASE,
)
_NON_CITY_WORDS = {
    "a", "an", "the", "my", "your", "his", "her", "our", "their", "this", "that",
    "bank", "account", "card", "upi", "wallet", "order", "cancelled", "swiggy",
    "yesterday", "today", "home", "work", "office",
}
_ORDER_ID_RE = re.compile(r"\b(ORD\d{6})\b")


def approx_tokens(text: str) -> int:
    """Approximate token count as the number of whitespace-separated words."""
    return len(text.split())


class Memory:
    """Maintains conversation buffer, extracted key facts, and semantic vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, Any]] = []
        self.key_facts: dict[str, Any] = {}
        self.vector_entries: list[dict[str, Any]] = []
        self.user_turn_count: int = 0

    def update_key_facts(self, user_text: str) -> None:
        """Extract name, city, and valid order_id from user text without overwriting prior values."""
        name_m = _NAME_RE.search(user_text)
        if name_m:
            raw_name = name_m.group(1)
            if raw_name.lower() not in _NON_CITY_WORDS:
                self.key_facts["name"] = raw_name[0].upper() + raw_name[1:]

        city_m = _CITY_RE.search(user_text)
        if city_m:
            tokens = city_m.group(1).split()
            if tokens and tokens[0].lower() not in _NON_CITY_WORDS:
                self.key_facts["city"] = " ".join(tokens).title()

        order_m = _ORDER_ID_RE.search(user_text)
        if order_m:
            self.key_facts["last_order_id"] = order_m.group(1)

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Safely read a key fact using .get() with a default."""
        return self.key_facts.get(key, default)

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, key_facts, and vector memory; return its 1-based turn number."""
        self.user_turn_count += 1
        turn_num = self.user_turn_count
        self.buffer.append({"role": "user", "text": text, "turn_number": turn_num})
        self.update_key_facts(text)
        vec = encode_texts([text])[0]
        self.vector_entries.append(
            {"turn_number": turn_num, "text": text, "embedding": vec}
        )
        return turn_num

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response turn in the conversation buffer."""
        self.buffer.append(
            {"role": "AI", "text": text, "turn_number": self.user_turn_count}
        )

    def history_for_prompt(self) -> list[dict[str, Any]]:
        """Return the most recent buffer turns that fit within MAX_CONTEXT_TOKENS words."""
        kept: list[dict[str, Any]] = []
        used = 0
        for turn in reversed(self.buffer):
            toks = approx_tokens(f"{turn['role']}: {turn['text']}")
            if used + toks <= self.max_context_tokens:
                kept.append(turn)
                used += toks
            else:
                break
        kept.reverse()
        return kept

    def format_history(self) -> str:
        """Render the bounded conversation buffer view as plain text."""
        turns = self.history_for_prompt()
        return "\n".join(f"{t['role']}: {t['text']}" for t in turns)

    def buffer_view_tokens(self) -> int:
        """Return total approximated tokens in the current bounded buffer view."""
        return sum(
            approx_tokens(f"{t['role']}: {t['text']}")
            for t in self.history_for_prompt()
        )

    def dropped_turns_count(self) -> int:
        """Return how many buffer entries were dropped from the bounded prompt view."""
        return len(self.buffer) - len(self.history_for_prompt())

    def recall(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        """Return the top-k most similar past user turns by cosine similarity."""
        if not self.vector_entries:
            return []
        q_vec = encode_texts([query])[0]
        scored = []
        for entry in self.vector_entries:
            score = cosine_sim(q_vec, entry["embedding"])
            scored.append(
                {
                    "turn_number": int(entry["turn_number"]),
                    "text": str(entry["text"]),
                    "score": float(score),
                }
            )
        scored.sort(key=lambda x: (-x["score"], x["turn_number"]))
        return scored[:k]
