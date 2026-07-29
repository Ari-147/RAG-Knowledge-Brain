import json
import os
import re

from anthropic import Anthropic
from dotenv import load_dotenv

from config import GEN_EFFORT, GEN_MAX_TOKENS, GEN_MODEL

SYSTEM_PROMPT = """You answer questions using only the numbered context chunks provided.

Rules:
- Ground every claim in the context. If the context does not answer the question, say so.
- Never use knowledge outside the context.
- Cite the chunk_id of every chunk you relied on.
- Each quote must be copied verbatim and contiguously from that chunk's text. Do not
  paraphrase, join fragments, or use ellipses inside a quote.

Reply with a single JSON object and nothing else:
{"answer": "<your answer>", "citations": [{"chunk_id": "<id>", "quote": "<verbatim quote>"}]}"""

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_client = None


def get_client() -> Anthropic:
    global _client
    if _client is None:
        load_dotenv()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set (see .env.example)")
        _client = Anthropic()
    return _client


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for chunk in chunks:
        source = chunk["source_file"]
        if chunk.get("page"):
            source = f"{source} p{chunk['page']}"
        blocks.append(f"[chunk_id: {chunk['chunk_id']}] ({source})\n{chunk['text']}")
    return "\n\n".join(blocks)


def build_prompt(query: str, chunks: list[dict]) -> str:
    return f"<context>\n{format_context(chunks)}\n</context>\n\nQuestion: {query}"


def generate_answer(query: str, chunks: list[dict]) -> dict:
    response = get_client().messages.create(
        model=GEN_MODEL,
        max_tokens=GEN_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        output_config={"effort": GEN_EFFORT},
        messages=[{"role": "user", "content": build_prompt(query, chunks)}],
    )
    raw = response_text(response)
    if response.stop_reason == "refusal":
        return {**_failed(raw, "the model refused the request"), "raw_response": raw}
    result = parse_response(raw)
    if result["parse_error"] and response.stop_reason == "max_tokens":
        result["parse_error"] += " (response hit max_tokens)"
    return {**result, "raw_response": raw}


def response_text(response) -> str:
    """Text blocks only; adaptive thinking also emits thinking blocks."""
    return "".join(b.text for b in response.content if b.type == "text")


def parse_response(text: str) -> dict:
    payload = load_json_object(text)
    if payload is None:
        return _failed(text, "response was not valid JSON")
    if not isinstance(payload.get("answer"), str):
        return _failed(text, "JSON had no string 'answer' field")
    return {
        "answer": payload["answer"],
        "citations": _clean_citations(payload.get("citations")),
        "parse_error": None,
    }


def _failed(text: str, reason: str) -> dict:
    return {"answer": text.strip(), "citations": [], "parse_error": reason}


def load_json_object(text: str) -> dict | None:
    """Best-effort JSON object from model output: strip fences, else first {...}."""
    candidates = [FENCE_RE.sub("", text.strip())]
    match = JSON_OBJECT_RE.search(text)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _clean_citations(raw) -> list[dict]:
    if not isinstance(raw, list):
        return []
    return [
        {"chunk_id": item["chunk_id"], "quote": item["quote"]}
        for item in raw
        if isinstance(item, dict)
        and isinstance(item.get("chunk_id"), str)
        and isinstance(item.get("quote"), str)
    ]
