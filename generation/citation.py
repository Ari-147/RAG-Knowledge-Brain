import re

WHITESPACE_RE = re.compile(r"\s+")

OK = "ok"
QUOTE_NOT_FOUND = "quote_not_found"
UNKNOWN_CHUNK = "unknown_chunk"


def normalize(text: str) -> str:
    """Collapse whitespace and case so reflowed quotes still match."""
    return WHITESPACE_RE.sub(" ", text).strip().casefold()


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    normalized = normalize(quote)
    return bool(normalized) and normalized in normalize(chunk_text)


def map_citations(citations: list[dict], chunks: list[dict]) -> list[dict]:
    """Attach source_file/page to each cited chunk and verify the quote."""
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    mapped = []
    for citation in citations:
        chunk = by_id.get(citation["chunk_id"])
        if chunk is None:
            status = UNKNOWN_CHUNK
        elif quote_in_chunk(citation["quote"], chunk["text"]):
            status = OK
        else:
            status = QUOTE_NOT_FOUND
        mapped.append(
            {
                "chunk_id": citation["chunk_id"],
                "quote": citation["quote"],
                "source_file": chunk["source_file"] if chunk else None,
                "page": chunk["page"] if chunk else None,
                "status": status,
            }
        )
    return mapped


def cited_chunk_ids(mapped: list[dict]) -> list[str]:
    return list(dict.fromkeys(citation["chunk_id"] for citation in mapped))


def mismatches(mapped: list[dict]) -> list[dict]:
    return [citation for citation in mapped if citation["status"] != OK]


def format_source(citation: dict) -> str:
    if not citation["source_file"]:
        return "unknown source"
    if citation["page"]:
        return f"{citation['source_file']} p{citation['page']}"
    return citation["source_file"]
