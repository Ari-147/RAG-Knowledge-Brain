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

# Reranking
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_BATCH_SIZE = 32

# Vector store
COLLECTION_NAME = "knowledge_brain"
CHROMA_DISTANCE = "cosine"
CHROMA_ADD_BATCH_SIZE = 1000

# Retrieval
RETRIEVE_K = 20
# Chunks sent to the model, i.e. how many survive reranking.
CONTEXT_K = 5
# bge-small-en-v1.5 wants this prefix on queries only, not on stored passages.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Generation
# No temperature/top_p/top_k: claude-sonnet-5 rejects non-default sampling
# parameters. max_tokens covers thinking + answer (adaptive thinking is on by
# default on this model).
GEN_MODEL = "claude-sonnet-5"
GEN_MAX_TOKENS = 4096
GEN_EFFORT = "medium"

# Eval
# claude-haiku-4-5 predates the effort parameter (it errors there) but does
# accept temperature, so judging is pinned to 0 for repeatability.
JUDGE_MODEL = "claude-haiku-4-5-20251001"
JUDGE_MAX_TOKENS = 1024
JUDGE_TEMPERATURE = 0.0
TEST_SET_PATH = BASE_DIR / "eval" / "test_set.json"
EVAL_DB_PATH = DATA_DIR / "eval_logs.db"
# Judge scores below this mark an answer as a failure.
FAILURE_THRESHOLD = 0.7

# Strategy comparison
COMPARE_STRATEGIES = ("fixed", "semantic")
STRATEGY_COMPARISON_PATH = BASE_DIR / "eval" / "strategy_comparison.json"
# Test set labels name chunk ids, and a chunk id is strategy-specific, so a
# retrieved chunk counts as relevant when its text overlaps a labelled chunk's
# text by this share of the shorter one's word shingles.
LABEL_SHINGLE_SIZE = 8
LABEL_MATCH_THRESHOLD = 0.5
