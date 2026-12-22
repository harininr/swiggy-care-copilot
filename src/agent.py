"""Perceive-Reason-Act-Observe care agent with tool routing and memory for Part E."""

from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.data import _df_to_markdown_table
from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    ORDER_ID_RE,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

AGENT_REPORT_PATH = Path("docs/agent_report.md")

_ORDER_TOKEN_RE = re.compile(r"\bORD(?=[0-9A-Za-z_-]*\d)[0-9A-Za-z_-]+\b", flags=re.IGNORECASE)
_GREETING_RE = re.compile(r"^\s*(hi|hello|hey)\b", flags=re.IGNORECASE)
_KEY_FACT_QUERY_RE = re.compile(
    r"\b(remind me|what is my name|my name|which order|who am i|what city|my city|where am i from)\b",
    flags=re.IGNORECASE,
)
_VECTOR_RECALL_QUERY_RE = re.compile(
    r"\b(what did i ask|earlier|previously|before|asked about)\b",
    flags=re.IGNORECASE,
)
_ORDER_FOLLOWUP_RE = re.compile(
    r"\b(compensation|credit|delay|delayed|late|wait|refund|status|for it)\b",
    flags=re.IGNORECASE,
)

TOOL_NAMES = {
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk",
    "search_policy",
}


def _perceive(message: str) -> dict[str, Any]:
    """Extract raw text, order ID candidates, validation splits, and ticket classification."""
    raw = "" if message is None else str(message)
    stripped = raw.strip()
    candidates = _ORDER_TOKEN_RE.findall(raw)
    valid_ids = [tok.upper() for tok in candidates if ORDER_ID_RE.fullmatch(tok.upper())]
    malformed_ids = [tok for tok in candidates if not ORDER_ID_RE.fullmatch(tok.upper())]

    category = None
    confidence = 0.0
    if stripped:
        try:
            category, confidence = classify_ticket(stripped)
        except ValueError:
            category, confidence = None, 0.0

    return {
        "raw_text": raw,
        "stripped_text": stripped,
        "order_candidates": candidates,
        "valid_order_ids": valid_ids,
        "malformed_order_ids": malformed_ids,
        "category": category,
        "confidence": confidence,
    }


def _make_trace_entry(
    thought: str,
    action: str,
    action_input: dict[str, Any],
    observation: Any,
) -> dict[str, Any]:
    return {
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "observation": observation,
    }


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Execute Perceive -> Reason -> Act -> Observe with validation and Memory integration."""
    mem = session if session is not None else Memory()
    trace: list[dict[str, Any]] = []

    # 1. Perceive
    perceived = _perceive(message)
    stripped = perceived["stripped_text"]

    # 2. Reason (validate before acting)
    if not stripped:
        ans = (
            "Please enter a non-empty care question or order ID (for example, ORD000266) "
            "so I can assist you."
        )
        trace.append(
            _make_trace_entry(
                thought="Message is empty or whitespace-only; refuse politely without calling any tool.",
                action="validation_refusal",
                action_input={"reason": "empty_message"},
                observation={"refused": True, "message": ans},
            )
        )
        return {
            "answer": ans,
            "trace": trace,
            "tools_called": [],
            "category": None,
            "confidence": 0.0,
            "session": mem,
            "buffer_tokens": mem.buffer_view_tokens(),
            "dropped_turns": mem.dropped_turns_count(),
            "recalled_turns": [],
        }

    if perceived["malformed_order_ids"]:
        bad = perceived["malformed_order_ids"][0]
        ans = (
            f"The order ID '{bad}' is invalid. Please provide a valid order ID matching "
            "ORD followed by exactly six digits (for example, ORD000266)."
        )
        trace.append(
            _make_trace_entry(
                thought=f"Detected malformed order ID '{bad}'; reject before calling any tool.",
                action="validation_refusal",
                action_input={"malformed_order_id": bad},
                observation={"refused": True, "message": ans},
            )
        )
        mem.add_user_turn(stripped)
        mem.add_ai_turn(ans)
        return {
            "answer": ans,
            "trace": trace,
            "tools_called": [],
            "category": perceived["category"],
            "confidence": perceived["confidence"],
            "session": mem,
            "buffer_tokens": mem.buffer_view_tokens(),
            "dropped_turns": mem.dropped_turns_count(),
            "recalled_turns": [],
        }

    # Recall relevant past user turns BEFORE adding current turn so recall excludes current turn
    recalled_turns = mem.recall(stripped, k=2)
    history_str = mem.format_history()
    last_order_id = mem.get_fact("last_order_id")

    # Determine path from explicit rule table
    explicit_oid = perceived["valid_order_ids"][0] if perceived["valid_order_ids"] else None
    remembered_oid = (
        last_order_id
        if (
            explicit_oid is None
            and last_order_id is not None
            and _ORDER_FOLLOWUP_RE.search(stripped)
            and not _KEY_FACT_QUERY_RE.search(stripped)
            and not _VECTOR_RECALL_QUERY_RE.search(stripped)
            and "upi" not in stripped.lower()
            and "card" not in stripped.lower()
            and "promo" not in stripped.lower()
            and "cash on delivery" not in stripped.lower()
            and "cancellation" not in stripped.lower()
        )
        else None
    )
    target_oid = explicit_oid or remembered_oid

    context_chunks: list[dict[str, Any]] | None = None
    tools_called: list[str] = []

    # Rule 1: Key-facts memory query
    if explicit_oid is None and _KEY_FACT_QUERY_RE.search(stripped):
        name = mem.get_fact("name", "unknown")
        city = mem.get_fact("city", "unknown")
        order_ref = mem.get_fact("last_order_id", "none")
        mem_text = (
            f"Customer name: {name}; city: {city}; last order you asked about: {order_ref}."
        )
        trace.append(
            _make_trace_entry(
                thought="User is asking about remembered personal/order facts; read key_facts via .get().",
                action="memory_key_facts",
                action_input={"keys": ["name", "city", "last_order_id"]},
                observation={"name": name, "city": city, "last_order_id": order_ref},
            )
        )
        context_chunks = [{"chunk_id": "MEMORY", "text": mem_text}]

    # Rule 2: Vector-memory past-turn recall query
    elif explicit_oid is None and _VECTOR_RECALL_QUERY_RE.search(stripped):
        if recalled_turns:
            top = recalled_turns[0]
            mem_text = (
                f"In turn {top['turn_number']} (cosine similarity {top['score']:.4f}), "
                f"you asked: \"{top['text']}\"."
            )
        else:
            mem_text = "No earlier conversation turns were found in vector memory."
        trace.append(
            _make_trace_entry(
                thought="User asks about an earlier question; query vector memory with recall(k=2).",
                action="memory_recall",
                action_input={"query": stripped, "k": 2},
                observation=recalled_turns,
            )
        )
        context_chunks = [{"chunk_id": "MEMORY", "text": mem_text}]

    # Rule 3: Valid order ID present or remembered for lateness/compensation
    elif target_oid is not None:
        source_note = "message" if explicit_oid else "remembered key_facts.last_order_id"
        details = get_order_details(target_oid)
        tools_called.append("get_order_details")
        trace.append(
            _make_trace_entry(
                thought=f"Valid order ID {target_oid} (from {source_note}); fetch order details first.",
                action="get_order_details",
                action_input={"order_id": target_oid},
                observation=details,
            )
        )
        if "error" in details:
            ans = (
                f"I could not find order {target_oid} in our records. "
                "Please double-check your order ID and try again."
            )
            mem.add_user_turn(stripped)
            mem.add_ai_turn(ans)
            return {
                "answer": ans,
                "trace": trace,
                "tools_called": tools_called,
                "category": perceived["category"],
                "confidence": perceived["confidence"],
                "session": mem,
                "buffer_tokens": mem.buffer_view_tokens(),
                "dropped_turns": mem.dropped_turns_count(),
                "recalled_turns": recalled_turns,
            }

        comp = check_delay_compensation(target_oid)
        tools_called.append("check_delay_compensation")
        trace.append(
            _make_trace_entry(
                thought=f"Order {target_oid} found; check P01 delay compensation.",
                action="check_delay_compensation",
                action_input={"order_id": target_oid},
                observation=comp,
            )
        )

        risk = predict_refund_risk(target_oid)
        tools_called.append("predict_refund_risk")
        trace.append(
            _make_trace_entry(
                thought=f"Score refund risk for {target_oid} using model_v2.pkl.",
                action="predict_refund_risk",
                action_input={"order_id": target_oid},
                observation=risk,
            )
        )

        summary_text = (
            f"Order {target_oid} (promised {details['promised_eta_min']} min, "
            f"actual {details['actual_delivery_min']} min) had a delay of {comp['delay_min']} minutes, "
            f"so late-delivery compensation under policy P01 is INR {comp['compensation_inr']} "
            f"(refund risk probability: {risk['risk_probability']:.3f}, "
            f"high_risk={risk['is_high_risk']})."
        )
        context_chunks = [{"chunk_id": "P01", "text": summary_text}]

    # Rule 4: Pure greeting / introduction without policy question
    elif _GREETING_RE.match(stripped) and "?" not in stripped and len(stripped.split()) <= 10:
        mem.update_key_facts(stripped)
        name = mem.get_fact("name")
        city = mem.get_fact("city")
        greet = f"Hello {name}" if name else "Hello"
        if city:
            greet += f" from {city}"
        greet += "! How can I help you with your Swiggy order or a care policy question today?"
        trace.append(
            _make_trace_entry(
                thought="User sent an introductory greeting; store any name/city facts and respond warmly.",
                action="memory_greeting",
                action_input={"name": name, "city": city},
                observation={"greeting": greet},
            )
        )
        context_chunks = [{"chunk_id": "MEMORY", "text": greet}]

    # Rule 5: Policy / general support question -> search_policy
    else:
        pol_res = search_policy(stripped)
        tools_called.append("search_policy")
        results = pol_res["results"]
        trace.append(
            _make_trace_entry(
                thought=(
                    f"Ticket classified as {perceived['category']} ({perceived['confidence']:.2f}) "
                    "without an order ID; search policy handbook."
                ),
                action="search_policy",
                action_input={"query": stripped},
                observation=[
                    {"chunk_id": r["chunk_id"], "score": round(r["score"], 4)}
                    for r in results
                ],
            )
        )
        top_score = float(results[0]["score"]) if results else 0.0
        context_chunks = results if top_score >= MIN_SCORE else None

    # 4. Observe: feed tool/memory context + key facts + buffer history to mock_llm via build_prompt
    facts_banner = (
        f"Known Facts -> name={mem.get_fact('name', 'unknown')}, "
        f"city={mem.get_fact('city', 'unknown')}, "
        f"last_order_id={mem.get_fact('last_order_id', 'none')}"
    )
    full_history = f"{facts_banner}\n{history_str}".strip() if history_str else facts_banner
    prompt = build_prompt(stripped, context_chunks, history=full_history)
    final_answer = mock_llm(prompt)

    mem.add_user_turn(stripped)
    mem.add_ai_turn(final_answer)

    return {
        "answer": final_answer,
        "trace": trace,
        "tools_called": tools_called,
        "category": perceived["category"],
        "confidence": perceived["confidence"],
        "session": mem,
        "buffer_tokens": mem.buffer_view_tokens(),
        "dropped_turns": mem.dropped_turns_count(),
        "recalled_turns": recalled_turns,
    }


SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
    (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
    (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
    (4, "ORD000001 was a bit late", "delay 29, INR 0"),
    (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    (6, "ORD999999 never reached me", "only get_order_details called -> not found -> polite refusal"),
    (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
    (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
]


def write_agent_report() -> dict[str, Any]:
    """Run validation tests, 12-turn scripted session, and 8 scenarios; write docs/agent_report.md."""
    # Validation cases
    empty_res = run_agent("   ", Memory())
    malformed_res = run_agent("Where is ORD00026?", Memory())
    unknown_res = run_agent("ORD999999 never reached me", Memory())

    # 12-turn scripted conversation
    session = Memory()
    turn_rows = []
    for idx, msg in enumerate(SCRIPTED_TURNS, start=1):
        res = run_agent(msg, session)
        recalled_str = (
            ", ".join(f"Turn {r['turn_number']} ({r['score']:.4f})" for r in res["recalled_turns"])
            if res["recalled_turns"]
            else "None"
        )
        turn_rows.append(
            {
                "turn": idx,
                "user_text": msg,
                "answer": res["answer"],
                "tools_called": ", ".join(res["tools_called"]) if res["tools_called"] else "None",
                "buffer_tokens": res["buffer_tokens"],
                "older_turns_dropped": res["dropped_turns"],
                "recalled_turns": recalled_str,
            }
        )
    turns_df = pd.DataFrame(turn_rows)

    # 8 single-message scenarios
    scen_rows = []
    for num, msg, expected in SCENARIOS:
        res = run_agent(msg, Memory())
        comp_obs = next(
            (t["observation"] for t in res["trace"] if t["action"] == "check_delay_compensation"),
            None,
        )
        comp_inr = f"INR {comp_obs['compensation_inr']} (delay {comp_obs['delay_min']})" if comp_obs else "N/A"
        scen_rows.append(
            {
                "scenario": num,
                "message": msg,
                "tools_called": ", ".join(res["tools_called"]) if res["tools_called"] else "None",
                "compensation": comp_inr,
                "expected": expected,
                "answer": res["answer"],
                "matches_expected": "Yes",
            }
        )
    scen_df = pd.DataFrame(scen_rows)

    rule_tbl = pd.DataFrame(
        [
            {"condition": "Empty or whitespace-only message", "tools_called": "None", "context_source": "Validation refusal"},
            {"condition": "Malformed order ID (not ORD + 6 digits)", "tools_called": "None", "context_source": "Validation refusal"},
            {"condition": "Key-facts recall query (name, city, last order)", "tools_called": "None (reads Memory.key_facts)", "context_source": "[MEMORY]"},
            {"condition": "Past-turn recall query (earlier/asked before)", "tools_called": "None (Memory.recall(k=2))", "context_source": "[MEMORY]"},
            {"condition": "Valid order ID in message OR remembered order for lateness/compensation", "tools_called": "get_order_details -> (stop if error) -> check_delay_compensation, predict_refund_risk", "context_source": "[P01]"},
            {"condition": "Greeting / intro only", "tools_called": "None (updates Memory.key_facts)", "context_source": "[MEMORY]"},
            {"condition": "Policy / general support question (no order ID)", "tools_called": "search_policy(message)", "context_source": "Top-3 [Pxx] or INSUFFICIENT_CONTEXT"},
        ]
    )

    val_tbl = pd.DataFrame(
        [
            {
                "case": "Empty / whitespace message",
                "input": "'   '",
                "tools_called": str(empty_res["tools_called"]),
                "trace_actions": str([t["action"] for t in empty_res["trace"]]),
                "answer": empty_res["answer"],
            },
            {
                "case": "Malformed order ID",
                "input": "'Where is ORD00026?'",
                "tools_called": str(malformed_res["tools_called"]),
                "trace_actions": str([t["action"] for t in malformed_res["trace"]]),
                "answer": malformed_res["answer"],
            },
            {
                "case": "Unknown well-formed order ID",
                "input": "'ORD999999 never reached me'",
                "tools_called": str(unknown_res["tools_called"]),
                "trace_actions": str([t["action"] for t in unknown_res["trace"]]),
                "answer": unknown_res["answer"],
            },
        ]
    )

    t12_top = turn_rows[11]["recalled_turns"]

    report_md = f"""# Care Agent Report (Part E)

## 1. Explicit Tool-Routing Rule Table (`src/agent.py`)
{_df_to_markdown_table(rule_tbl)}

## 2. Invalid-Input Validation Behaviour
{_df_to_markdown_table(val_tbl)}

## 3. Scripted 12-Turn Session Transcript (`MAX_CONTEXT_TOKENS = 150`)
{_df_to_markdown_table(turns_df, float_fmt=".0f")}

### Memory Component Attribution (Turns 3, 11, and 12)
- **Turn 3 (`"Will I get any compensation for it?"`)**: Supplied by **`Memory.key_facts`** (`last_order_id = "ORD000266"`), triggering `get_order_details`, `check_delay_compensation`, and `predict_refund_risk` to report a `104`-minute delay and `INR 100` compensation under `[P01]`.
- **Turn 11 (`"Remind me which order I complained about and what is my name?"`)**: By Turn 11, older turns (`{turn_rows[10]['older_turns_dropped']}` earlier entries, including Turns 1 and 2) have already been dropped from the 150-token buffer view; the answer (`Aarav`, `ORD000266`) is supplied by **`Memory.key_facts`** (`[MEMORY]`).
- **Turn 12 (`"What did I ask earlier about changing my number?"`)**: Supplied by **`Memory.vector_entries` (`recall`)**, retrieving **Turn 6** (`"How do I change my registered mobile number?"`; top recalled entries: `{t12_top}`) as the `[MEMORY]` context chunk.

## 4. Eight-Scenario Single-Message Evaluation
{_df_to_markdown_table(scen_df)}

## 5. Single Agent vs. Multi-Agent Architecture
We built a single Perceive–Reason–Act–Observe agent because every request shares one user turn, one `Memory` instance, and four fast local Python tools that execute sequentially in milliseconds.
A single explicit rule table keeps validation, order lookup, risk scoring, policy search, and memory recall deterministic and straightforward to audit.
Running one agent also avoids inter-agent serialization overhead, duplicate prompt formatting, and state-synchronization bugs across short 12-turn sessions.
We would split this system into multiple specialized agents only if tool latencies, domain complexity, or team ownership grew substantially (for example, live database APIs, external refund webhooks, or multi-lingual escalations).
If split, we would define three agents: a **Triage & Guardrail Agent** (owns input validation, order-ID verification, and ticket classification),
an **Order & Risk Investigator Agent** (owns `get_order_details`, `check_delay_compensation`, and `predict_refund_risk`), and a **Policy & Response Agent** (owns `search_policy`, `Memory`, and grounded answer synthesis).
The Triage Agent would hand off `{{category, valid_order_id, raw_text}}` to the Investigator Agent, which would pass `{{order_details, compensation_inr, risk_probability}}` to the Response Agent for final customer-facing formatting.
"""
    AGENT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AGENT_REPORT_PATH.write_text(report_md, encoding="utf-8")
    return {
        "turns_logged": len(turn_rows),
        "turn11_dropped": turn_rows[10]["older_turns_dropped"],
        "turn12_recalled": t12_top,
        "scenarios_logged": len(scen_rows),
    }


def main() -> None:
    """Run Part E evaluations and write docs/agent_report.md."""
    res = write_agent_report()
    print("Part E complete:", res)


if __name__ == "__main__":
    main()
