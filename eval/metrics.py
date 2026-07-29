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
