from config import LABEL_MATCH_THRESHOLD, LABEL_SHINGLE_SIZE


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Share of the top-k retrieved chunks that are relevant. 0.0 if nothing retrieved."""
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    relevant = set(relevant_ids)
    return sum(1 for chunk_id in top if chunk_id in relevant) / len(top)


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Share of relevant chunks found in the top k. 0.0 if none are labelled
    relevant — callers should exclude those questions from averages."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved_ids[:k])) / len(relevant)


def _shingles(text: str, size: int) -> set[str]:
    words = text.lower().split()
    if len(words) <= size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def overlap(text: str, other: str, size: int = LABEL_SHINGLE_SIZE) -> float:
    """Share of the shorter text's word shingles that appear in the longer one.
    1.0 when either text is contained in the other."""
    left, right = _shingles(text, size), _shingles(other, size)
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def align_to_labels(
    chunks: list[dict], label_texts: dict[str, str], threshold: float = LABEL_MATCH_THRESHOLD
) -> list[str]:
    """Rewrite each retrieved chunk's id as the labelled chunk id its text
    overlaps, so precision/recall work across chunking strategies. Chunks that
    match no label keep their own id and so stay non-relevant."""
    aligned = []
    for chunk in chunks:
        match = next(
            (
                label_id
                for label_id, text in label_texts.items()
                if overlap(chunk["text"], text) >= threshold
            ),
            None,
        )
        aligned.append(match or chunk["chunk_id"])
    return aligned
