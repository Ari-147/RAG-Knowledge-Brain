from config import CONTEXT_K, QUERY_INSTRUCTION, RETRIEVE_K
from embeddings.embedder import embed
from vectorstore import chroma_store


def embed_query(query: str) -> list[float]:
    return embed([QUERY_INSTRUCTION + query])[0]


def retrieve(query: str, k: int = RETRIEVE_K, suffix: str | None = None) -> list[dict]:
    if chroma_store.count(suffix) == 0:
        return []
    return chroma_store.query(embed_query(query), k, suffix)


def top_by_score(results: list[dict], k: int = CONTEXT_K) -> list[dict]:
    return sorted(results, key=lambda r: r["score"], reverse=True)[:k]
