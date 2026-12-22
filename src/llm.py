"""Prompt builder, deterministic mock LLM, and grounded policy answering for Part D."""

from pathlib import Path
import re
from typing import Any, Sequence

from src.rag import retrieve

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")
MIN_SCORE = 0.25
REFUSAL_TEXT = "No policy found for this question."


def _format_chunks(chunks: Sequence[Any] | None) -> str:
    """Format context chunks (dicts, tuples, or tagged strings) with [TAG] prefixes."""
    if not chunks:
        return "INSUFFICIENT_CONTEXT: No relevant policy or memory chunk met the threshold."
    blocks = []
    for ch in chunks:
        if isinstance(ch, dict):
            tag = str(ch.get("chunk_id") or ch.get("tag") or "P00").strip("[]")
            text = str(ch.get("text", "")).strip()
            blocks.append(f"[{tag}] {text}")
        elif isinstance(ch, (tuple, list)) and len(ch) >= 2:
            tag = str(ch[0]).strip("[]")
            text = str(ch[1]).strip()
            blocks.append(f"[{tag}] {text}")
        else:
            raw = str(ch).strip()
            if re.match(r"^\[[A-Za-z0-9_-]+\]", raw):
                blocks.append(raw)
            else:
                blocks.append(f"[P00] {raw}")
    return "\n\n".join(blocks)


def build_prompt(
    query: str,
    chunks: Sequence[dict[str, Any]] | None,
    history: str = "",
) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    static_text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    sections = {}
    current = None
    buf: list[str] = []
    for line in static_text.splitlines():
        if line in ("Goal:", "Constraint:", "Format:", "Example:"):
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = line[:-1]
            buf = []
        else:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()

    context_block = _format_chunks(chunks)
    if history:
        context_block = f"{context_block}\n\nConversation History:\n{history.strip()}"

    return (
        f"Goal:\n{sections['Goal']}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Constraint:\n{sections['Constraint']}\n\n"
        f"Format:\n{sections['Format']}\n\n"
        f"Example:\n{sections['Example']}\n\n"
        f"User Query:\n{query.strip()}\n\n"
        f"Answer:"
    )


def mock_llm(prompt: str) -> str:
    """Deterministically generate a grounded answer from the first Context chunk, or refuse."""
    m = re.search(
        r"Context:\n(.*?)(?:\n\n(?:Constraint|Format|Example|User Query|Answer):|$)",
        prompt,
        flags=re.DOTALL,
    )
    if not m:
        return REFUSAL_TEXT
    context_body = m.group(1).strip()
    if not context_body or "INSUFFICIENT_CONTEXT" in context_body:
        return REFUSAL_TEXT

    # Drop optional Conversation History trailer before parsing first chunk
    context_only = context_body.split("\n\nConversation History:")[0].strip()
    first_chunk = context_only.split("\n\n")[0].strip()

    tag_match = re.match(r"^\[([A-Za-z0-9_-]+)\]\s*(.*)$", first_chunk, flags=re.DOTALL)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1)
    body = tag_match.group(2).strip()
    # Strip markdown heading line like "## P05 - Failed Payments..." while keeping the policy facts
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if lines and lines[0].startswith("## "):
        lines = lines[1:]
    clean_body = " ".join(lines) if lines else body

    words = clean_body.split()
    if len(words) > 75:
        clean_body = " ".join(words[:75]).rstrip(".,;:") + "."

    return f"{clean_body} [{tag}]"


def answer_with_details(
    query: str,
    k: int = 3,
    min_score: float = MIN_SCORE,
    history: str = "",
) -> dict[str, Any]:
    """Retrieve top policy chunks, gate on MIN_SCORE, build prompt, and call mock_llm with metadata."""
    results = retrieve(query, k=k)
    top_score = float(results[0]["score"]) if results else 0.0
    if top_score < min_score:
        prompt = build_prompt(query, chunks=None, history=history)
        response = mock_llm(prompt)
        return {
            "query": query,
            "answer": response,
            "top_score": top_score,
            "top_chunk_id": results[0]["chunk_id"] if results else None,
            "refused": True,
            "results": results,
        }

    prompt = build_prompt(query, chunks=results, history=history)
    response = mock_llm(prompt)
    return {
        "query": query,
        "answer": response,
        "top_score": top_score,
        "top_chunk_id": results[0]["chunk_id"],
        "refused": False,
        "results": results,
    }


def answer(
    query: str,
    k: int = 3,
    min_score: float = MIN_SCORE,
    history: str = "",
) -> str:
    """Retrieve top chunks, enforce MIN_SCORE, build prompt, and return mock_llm string response."""
    return str(answer_with_details(query=query, k=k, min_score=min_score, history=history)["answer"])
