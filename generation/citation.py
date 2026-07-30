import re

WHITESPACE_RE = re.compile(r"\s+")

OK = "ok"
QUOTE_NOT_FOUND = "quote_not_found"
UNKNOWN_CHUNK = "unknown_chunk"


def normalize(text: str) -> str:
    """Collapse whitespace and case so reflowed quotes still match."""
    return WHITESPACE_RE.sub(" ", text).strip().casefold()


def quote_in_chunk(quote: str, chunk_text: str, fuzzy_threshold: float = 0.80) -> bool:
    """
    Verifies if a quote exists in the chunk.
    1. Direct substring match (Exact).
    2. Multi-sentence exact split.
    3. Token containment / fuzzy overlap match for OCR / whitespace bugs.
    """
    norm_quote = normalize(quote)
    norm_chunk = normalize(chunk_text)
    
    if not norm_quote:
        return False
        
    # Tier 1: Direct normalized match
    if norm_quote in norm_chunk:
        return True
        
    # Tier 2: Split by sentence boundaries and check each sentence
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', norm_quote) if s.strip()]
    if len(sentences) > 1:
        if all(sentence in norm_chunk for sentence in sentences):
            return True

    # Tier 3: Token-level containment fallback (Handles OCR typos like "T elescope" vs "Telescope")
    # Clean non-alphanumeric chars to split cleanly into core words
    quote_words = set(re.findall(r'\w+', norm_quote))
    chunk_words = set(re.findall(r'\w+', norm_chunk))
    
    if not quote_words:
        return False

    # Check how many unique words from the generated quote appear in the chunk
    matching_words = quote_words.intersection(chunk_words)
    overlap_ratio = len(matching_words) / len(quote_words)

    return overlap_ratio >= fuzzy_threshold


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