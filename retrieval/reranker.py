from sentence_transformers import CrossEncoder

from config import CONTEXT_K, RERANK_BATCH_SIZE, RERANK_MODEL

_model = None


def get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(RERANK_MODEL)
    return _model


def score(query: str, chunks: list[dict]) -> list[float]:
    if not chunks:
        return []
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = get_model().predict(
        pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False
    )
    return [float(s) for s in scores]


def rank(query: str, chunks: list[dict]) -> list[dict]:
    """All chunks with a rerank_score, best first."""
    scored = [
        {**chunk, "rerank_score": rerank_score}
        for chunk, rerank_score in zip(chunks, score(query, chunks))
    ]
    return sorted(scored, key=lambda c: c["rerank_score"], reverse=True)


def rerank(query: str, chunks: list[dict], top_n: int = CONTEXT_K) -> list[dict]:
    return rank(query, chunks)[:top_n]
