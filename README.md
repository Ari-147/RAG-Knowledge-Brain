# Personal RAG Knowledge Brain

Upload notes, PDFs, and transcripts; ask questions; get answers grounded in your
own documents with verifiable source citations. Includes an eval harness that
scores retrieval quality, faithfulness, and relevance, logs failures to SQLite,
and a "why this answer?" panel exposing the retrieval and judging internals.

Everything except answer generation and judging runs locally — embeddings and
reranking are local models, the vector store is on-disk Chroma, the logs are
SQLite. Only the Anthropic API calls leave your machine.

## Pipeline

```
documents ──► load ──► chunk ──► embed ──────► Chroma (persistent)
                                                  │
question ──► embed query ──► retrieve top-20 ─────┘
                                  │
                                  ▼
                       cross-encoder rerank
                                  │
                            top-5 chunks
                                  │
                                  ▼
                    claude-sonnet-5  ──►  {answer, citations}
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼             ▼
            quote verification  faithfulness  relevance
            (local, exact)      judge         judge
                    │           (haiku)       (haiku)
                    └─────────────┼─────────────┘
                                  ▼
                        SQLite (data/eval_logs.db)
```

## Setup

Requires **Python 3.11+**.

```bash
pip install -r requirements.txt

cp .env.example .env      # then put your key in .env, not .env.example
```

`.env` needs one variable:

```
ANTHROPIC_API_KEY=sk-ant-...
```

The first run downloads two models from Hugging Face and caches them: the
embedder (~130 MB) and the reranker (~1.1 GB). Expect a slow first invocation.

Run every command from the project root — the packages have no `__init__.py` and
resolve as namespace packages relative to the working directory.

## Usage

### Ingest documents

```bash
python ingest.py ./my-notes                      # folder, recursive
python ingest.py ./notes/meeting.txt             # single file
python ingest.py ./my-notes --strategy semantic
```

| `--strategy` | Behaviour |
|---|---|
| `auto` (default) | `transcript` if ≥50% of non-empty lines look like `Speaker: text`, else `semantic` |
| `fixed` | Token windows of `CHUNK_SIZE` with `CHUNK_OVERLAP` overlap |
| `semantic` | Packs paragraphs up to `MAX_CHUNK_TOKENS`, splitting any oversized paragraph |
| `transcript` | Packs speaker turns up to `MAX_CHUNK_TOKENS`, joining wrapped lines into their turn |

Supported extensions: `.pdf`, `.txt`, `.md`. PDFs produce one document per page;
empty pages are skipped.

Re-ingesting the same file **under the same strategy is idempotent** — chunk IDs
are a deterministic hash, so the store upserts rather than duplicating. Ingesting
the same file under a *different* strategy stores a parallel copy on purpose, so
you can compare strategies; delete `data/chroma_db` to start clean.

### Ask from the terminal

```bash
python ask.py "Why does chunk overlap help retrieval?"
python ask.py "Who set up the vector store?" --k 20 --context-k 5
```

Prints the retrieval-vs-rerank table, the answer, each citation with its source,
and any citation that failed quote verification.

### Run the eval harness

```bash
python run_eval.py
python run_eval.py --test-set ./eval/test_set.json --threshold 0.8
```

Runs every entry in the test set through the full pipeline, computes
precision/recall, calls both judges, logs each answer, and prints a summary.

### Launch the UI

```bash
streamlit run app.py
```

Three tabs: **Chat** (upload, pick a strategy, ask, read grounded answers with
expandable sources), **Why this answer?** (pre/post-rerank scores, which chunks
were cited, judge scores and reasoning), and **Failures** (aggregate metrics over
every logged answer, filterable to failures only).

Note each question in the UI costs **three API calls** — one generation plus two
judges — because the panel needs judge scores and the answer is logged for the
dashboard.

## Labelling a test set

`eval/test_set.json` ships with three scaffold entries labelled against sample
documents that are not in the repo, so **replace them with your own**:

```json
[
  { "question": "...", "relevant_chunk_ids": ["73c3bd9629518cf6"] },
  { "question": "A question your corpus cannot answer", "relevant_chunk_ids": [] }
]
```

To find chunk IDs for your documents, ingest them and run `python ask.py "<your
question>"` — the ranking table prints the `chunk_id` beside each source. Keep at
least one entry with `"relevant_chunk_ids": []`: a question the corpus cannot
answer tests whether the system refuses instead of fabricating, which is the
failure mode most worth tracking.

## Interpreting the metrics

- **`precision@k` is capped by how many chunks you labelled.** With one relevant
  chunk and five sent to the model, `precision@5` cannot exceed 0.20. A low value
  is not automatically bad; `recall@k` is the number that says "the right chunk
  survived to the model".
- **Both metrics are measured on the post-rerank order**, over the chunks that
  actually reached the model.
- **Questions with no labelled relevant chunks are excluded from the
  precision/recall averages** and print `-`. Recall has no denominator there, and
  averaging in a forced 0.0 would understate retrieval.
- **A judge score outside 0–1 is treated as a parse failure, not clamped.** A
  judge answering `85` for 85% would otherwise be recorded as a perfect 1.0.
- **A missing judge score always sets `is_failure`.** In SQL, `NULL < 0.7` is
  `NULL` rather than true, so unverifiable rows would slip past a threshold
  query.
- **A citation whose quote is not in its chunk is a failure** even when both
  judges are satisfied — the first hallucination signal.

Citation verification compares whitespace-collapsed, case-folded text: models
reflow line breaks when quoting, and treating that as fabrication produces
constant false alarms. Ellipsis-joined fragments still fail. Each citation ends
up in one of three states:

| Status | Meaning |
|---|---|
| `ok` | Quote found in the cited chunk |
| `quote_not_found` | Chunk exists but does not contain the quote — fabricated quote |
| `unknown_chunk` | Model cited a `chunk_id` that was never in its context — fabricated citation |

## Configuration

Every tunable lives in `config.py`; nothing is hardcoded at a call site.

| Setting | Default | Notes |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 512 / 50 | Real embedding-model tokens, not words |
| `MAX_CHUNK_TOKENS` | 512 | Matches the embedder's context window |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | 384-dim, normalized |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder, sigmoid-scored 0–1 |
| `RETRIEVE_K` | 20 | Candidates fetched from Chroma |
| `CONTEXT_K` | 5 | Chunks surviving rerank; also the metric `k` |
| `GEN_MODEL` | `claude-sonnet-5` | |
| `GEN_MAX_TOKENS` / `GEN_EFFORT` | 4096 / `medium` | `max_tokens` covers thinking *and* answer |
| `JUDGE_MODEL` | `claude-haiku-4-5-20251001` | Cheaper, many small calls |
| `JUDGE_TEMPERATURE` | 0.0 | |
| `FAILURE_THRESHOLD` | 0.7 | Judge score below this flags a failure |
| `COLLECTION_NAME` / `CHROMA_DISTANCE` | `knowledge_brain` / `cosine` | Metric is fixed at collection creation |

Chunk sizes are counted with the embedding model's own tokenizer rather than a
word-count approximation — 512 *words* is roughly 680 tokens, which the embedder
would silently truncate.

## Layout

```
rag-brain/
├── app.py                    Streamlit UI (3 tabs)
├── ask.py                    CLI: one question, full pipeline
├── ingest.py                 CLI: ingest a file or folder
├── run_eval.py               CLI: eval harness over the test set
├── config.py                 All tunable values
├── ingestion/
│   ├── loaders.py            load_file, load_pdf, load_text, is_transcript, find_files
│   └── chunkers.py           fixed_chunk, semantic_chunk, transcript_chunk, parse_turns
├── embeddings/
│   └── embedder.py           embed, count_tokens, encode_tokens, decode_tokens
├── vectorstore/
│   └── chroma_store.py       add_chunks, query, count, get_collection
├── retrieval/
│   ├── retriever.py          retrieve, embed_query, top_by_score
│   └── reranker.py           score, rank, rerank
├── generation/
│   ├── llm.py                generate_answer, parse_response, load_json_object
│   └── citation.py           map_citations, quote_in_chunk, mismatches, format_source
├── eval/
│   ├── test_set.json         Hand-labelled questions
│   ├── metrics.py            precision_at_k, recall_at_k
│   ├── judge.py              judge_faithfulness, judge_relevance, parse_judgement
│   └── db_logger.py          log_answer, get_failures, get_answers
├── data/                     gitignored: chroma_db/, uploads/, eval_logs.db
└── tests/
```

## Data contracts

Stable across the codebase; changing any of these means a re-index or a schema
migration.

```python
# Chunk record
{chunk_id, text, source_file, page, chunk_strategy, position}

# Retrieval result
{chunk_id, score, rerank_score}          # rerank_score is None before reranking

# Answer record (one row in data/eval_logs.db)
{query, answer, cited_chunk_ids[], retrieved_chunks[],
 faithfulness_score, relevance_score, is_failure, timestamp}
```

`chunk_id` is `sha1(source_file | page | strategy | position | text)[:16]`.
`position` is the chunk's index within the text it came from — a single PDF page,
or a whole text file. In the Answer record, `cited_chunk_ids` and
`retrieved_chunks` are stored as JSON text columns and deserialized on read;
`retrieved_chunks` holds *all* reranked candidates with both scores, so failure
analysis can distinguish "never retrieved" from "retrieved but not sent".

## Model-specific constraints

The two models are called differently on purpose — copying one call site to the
other will produce a 400.

- **`claude-sonnet-5` rejects `temperature`, `top_p`, and `top_k`.** There is
  deliberately no temperature knob for generation; steer via the prompt.
- **`claude-sonnet-5` runs adaptive thinking by default.** `response.content[0]`
  may be a thinking block, so answer text is extracted by filtering for
  `type == "text"` blocks. `GEN_MAX_TOKENS` is shared between thinking and the
  answer.
- **`claude-haiku-4-5` errors on the `effort` parameter** but does accept
  `temperature`, so the judge passes no `output_config` and pins temperature to 0
  for repeatability.
- Model JSON output is parsed defensively — markdown fences stripped, first
  `{...}` object extracted as a fallback, malformed citation entries dropped —
  and `stop_reason` of `refusal` or `max_tokens` is surfaced as a parse error
  rather than a silently truncated answer.

## Known constraints

- **Citation markers are appended, not inline.** The model returns `answer` and
  `citations` as separate fields, so there is no reliable way to know which
  sentence a citation supports. Markers are numbered one per cited chunk and
  appended to the answer. Truly inline markers would require the generation
  prompt to emit them in the answer text.
- **Streamlit 1.58 requires `starlette>=0.40.0` and
  `python-multipart>=0.0.10`.** Older versions make `import streamlit` fail
  outright. If `fastapi` is also installed it may pin `starlette` lower — upgrade
  both together and confirm with `pip check`.
- `structured outputs` (`output_config.format`) are supported by both models and
  would guarantee schema-valid JSON, making the defensive parser redundant. Not
  used yet.
- Nothing deletes from the vector store; drop `data/chroma_db` to reset.
