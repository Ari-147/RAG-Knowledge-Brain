# Project: Personal RAG Knowledge Brain with Citations + Failure Analysis

## What this is
A Streamlit app: upload notes/PDFs/transcripts → ask questions → get grounded
answers with source citations. Includes an eval harness that scores retrieval
quality, faithfulness, and relevance, and logs failures. Includes a
"why this answer?" panel showing retrieved chunks, scores, and judge reasoning.

## Rules for the agent
- Build only what's asked in the current phase. No extra features, tests, or
  polish beyond scope unless asked.
- Prefer editing existing files over rewriting from scratch.
- Ask before adding a new dependency not listed below.
- Keep functions small and single-purpose; no premature abstraction.
- Concise code, minimal comments.
- Use config.py for all tunable values (chunk size, k, model names, paths).
  No magic numbers scattered in code.

## Tech stack (fixed — do not substitute)
- Python 3.11+
- Streamlit for UI
- ChromaDB (persistent, local) for vector store
- sentence-transformers embeddings: BAAI/bge-small-en-v1.5 (local, no API cost)
- sentence-transformers CrossEncoder reranker: BAAI/bge-reranker-base
- Anthropic API for generation + eval judge:
  - Generation model: claude-sonnet-5
  - Judge model: claude-haiku-4-5-20251001 (cheaper/faster, many small judge calls)
- SQLite (stdlib sqlite3) for eval logs
- pypdf for PDF parsing
- python-dotenv for API key management

## Folder structure
rag-brain/
├── CLAUDE.md
├── requirements.txt
├── .env.example
├── app.py
├── config.py
├── ingestion/
│   ├── loaders.py
│   └── chunkers.py
├── embeddings/
│   └── embedder.py
├── vectorstore/
│   └── chroma_store.py
├── retrieval/
│   ├── retriever.py
│   └── reranker.py
├── generation/
│   ├── llm.py
│   └── citation.py
├── eval/
│   ├── test_set.json
│   ├── strategy_comparison.json
│   ├── judge.py
│   ├── metrics.py
│   └── db_logger.py
├── data/              # gitignored: chroma db, uploads, eval_logs.db
└── tests/

## Build phases (one phase per session, in order)
1. Ingestion + chunking (fixed / semantic / transcript-aware) + embeddings + Chroma storage
2. Retrieval + Anthropic generation + citation extraction/mapping
3. Reranking (top-20 retrieve → cross-encoder rerank → top-5)
4. Eval harness: hand-labeled test set, precision@k/recall@k, faithfulness +
   relevance LLM-judge, SQLite logging
5. Streamlit UI: chat, "why this answer?" panel, failure dashboard
6. Chunking strategy comparison: ingest the same sources under each chunking
   strategy into its own Chroma collection, run the eval harness against each,
   and report the metrics side by side

## Data contracts (keep stable across phases)
- Chunk record: {chunk_id, text, source_file, page, chunk_strategy, position}
- Retrieval result: {chunk_id, score, rerank_score|None}
- Answer record: {query, answer, cited_chunk_ids[], retrieved_chunks[],
  faithfulness_score, relevance_score, is_failure, timestamp}
- eval/strategy_comparison.json: {strategy: {precision_at_k, recall_at_k,
  avg_faithfulness, avg_relevance}} — one entry per chunking strategy, means
  over the test set. Null means no question produced that metric.

## Env vars (.env)
- ANTHROPIC_API_KEY
