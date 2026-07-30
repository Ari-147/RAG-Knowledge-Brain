import chromadb
from chromadb.errors import NotFoundError

from config import (
    CHROMA_ADD_BATCH_SIZE,
    CHROMA_DIR,
    CHROMA_DISTANCE,
    COLLECTION_NAME,
)

METADATA_FIELDS = ("source_file", "page", "chunk_strategy", "position")

_client = None
_collections = {}


def collection_name(suffix: str | None = None) -> str:
    """The default collection, or one collection per chunking strategy."""
    return f"{COLLECTION_NAME}_{suffix}" if suffix else COLLECTION_NAME


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_collection(suffix: str | None = None):
    name = collection_name(suffix)
    if name not in _collections:
        _collections[name] = get_client().get_or_create_collection(
            name, metadata={"hnsw:space": CHROMA_DISTANCE}
        )
    return _collections[name]


def reset_collection(suffix: str | None = None):
    """Drop a collection and recreate it empty, so it can be rebuilt from scratch."""
    name = collection_name(suffix)
    _collections.pop(name, None)
    try:
        get_client().delete_collection(name)
    except NotFoundError:
        pass
    return get_collection(suffix)


def find_texts(chunk_ids: list[str]) -> dict[str, str]:
    """Chunk text for the given ids, looked up across every collection in the
    store. Ids that exist nowhere are left out of the result."""
    wanted = [chunk_id for chunk_id in chunk_ids if chunk_id]
    found = {}
    for collection in get_client().list_collections():
        missing = [chunk_id for chunk_id in wanted if chunk_id not in found]
        if not missing:
            break
        result = collection.get(ids=missing, include=["documents"])
        found.update(zip(result["ids"], result["documents"]))
    return found


def add_chunks(
    chunks: list[dict], embeddings: list[list[float]], suffix: str | None = None
) -> int:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")
    collection = get_collection(suffix)
    for start in range(0, len(chunks), CHROMA_ADD_BATCH_SIZE):
        batch = chunks[start : start + CHROMA_ADD_BATCH_SIZE]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[_to_metadata(c) for c in batch],
            embeddings=embeddings[start : start + CHROMA_ADD_BATCH_SIZE],
        )
    return len(chunks)


def query(query_embedding: list[float], k: int, suffix: str | None = None) -> list[dict]:
    result = get_collection(suffix).query(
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


def count(suffix: str | None = None) -> int:
    return get_collection(suffix).count()


def _to_metadata(chunk: dict) -> dict:
    # Chroma rejects None metadata values.
    return {
        field: chunk[field] for field in METADATA_FIELDS if chunk.get(field) is not None
    }
