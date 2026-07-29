import chromadb

from config import (
    CHROMA_ADD_BATCH_SIZE,
    CHROMA_DIR,
    CHROMA_DISTANCE,
    COLLECTION_NAME,
)

METADATA_FIELDS = ("source_file", "page", "chunk_strategy", "position")

_collection = None


def get_collection():
    global _collection
    if _collection is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(
            COLLECTION_NAME, metadata={"hnsw:space": CHROMA_DISTANCE}
        )
    return _collection


def add_chunks(chunks: list[dict], embeddings: list[list[float]]) -> int:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")
    collection = get_collection()
    for start in range(0, len(chunks), CHROMA_ADD_BATCH_SIZE):
        batch = chunks[start : start + CHROMA_ADD_BATCH_SIZE]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[_to_metadata(c) for c in batch],
            embeddings=embeddings[start : start + CHROMA_ADD_BATCH_SIZE],
        )
    return len(chunks)


def query(query_embedding: list[float], k: int) -> list[dict]:
    result = get_collection().query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for chunk_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                **{field: metadata.get(field) for field in METADATA_FIELDS},
                "score": 1.0 - distance,
            }
        )
    return hits


def count() -> int:
    return get_collection().count()


def _to_metadata(chunk: dict) -> dict:
    # Chroma rejects None metadata values.
    return {
        field: chunk[field] for field in METADATA_FIELDS if chunk.get(field) is not None
    }
