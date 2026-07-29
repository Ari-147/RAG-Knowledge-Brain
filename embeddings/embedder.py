from sentence_transformers import SentenceTransformer

from config import EMBED_BATCH_SIZE, EMBED_MODEL, NORMALIZE_EMBEDDINGS

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    vectors = get_model().encode(
        list(texts),
        batch_size=EMBED_BATCH_SIZE,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
        show_progress_bar=False,
    )
    return vectors.tolist()


def encode_tokens(text: str) -> list[int]:
    return get_model().tokenizer.encode(text, add_special_tokens=False)


def decode_tokens(token_ids: list[int]) -> str:
    return get_model().tokenizer.decode(token_ids, skip_special_tokens=True)


def count_tokens(text: str) -> int:
    return len(encode_tokens(text))
