from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
UPLOADS_DIR = DATA_DIR / "uploads"

# Ingestion
SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")
TEXT_ENCODING = "utf-8"
# A file is treated as a transcript when at least this share of its non-empty
# lines look like "Speaker: text".
TRANSCRIPT_SPEAKER_RATIO = 0.5
SPEAKER_PATTERN = r"^\s*([A-Za-z][\w .'\-]{0,39}):\s+(\S.*)$"

# Chunking (sizes in embedding-model tokens)
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
MAX_CHUNK_TOKENS = 512
PARAGRAPH_PATTERN = r"\n\s*\n"
PARAGRAPH_SEPARATOR = "\n\n"
TURN_SEPARATOR = "\n"
DEFAULT_CHUNK_STRATEGY = "auto"

# Embeddings
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_BATCH_SIZE = 32
NORMALIZE_EMBEDDINGS = True

# Vector store
COLLECTION_NAME = "knowledge_brain"
CHROMA_DISTANCE = "cosine"
CHROMA_ADD_BATCH_SIZE = 1000
