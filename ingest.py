import argparse
from pathlib import Path

from config import DEFAULT_CHUNK_STRATEGY, SUPPORTED_EXTENSIONS
from embeddings.embedder import embed
from ingestion.chunkers import CHUNKERS
from ingestion.loaders import find_files, load_file
from vectorstore import chroma_store

STRATEGIES = ("auto", *CHUNKERS)


def resolve_strategy(strategy: str, document: dict) -> str:
    if strategy != "auto":
        return strategy
    return "transcript" if document["is_transcript"] else "semantic"


def chunk_document(document: dict, strategy: str) -> list[dict]:
    chunker = CHUNKERS[resolve_strategy(strategy, document)]
    return chunker(
        document["text"],
        source_file=document["source_file"],
        page=document["page"],
    )


def ingest_file(path: Path, strategy: str) -> list[dict]:
    chunks = []
    for document in load_file(path):
        chunks.extend(chunk_document(document, strategy))
    return chunks


def store_chunks(chunks: list[dict], suffix: str | None = None) -> int:
    if not chunks:
        return 0
    return chroma_store.add_chunks(chunks, embed([c["text"] for c in chunks]), suffix)


def ingest_path(target: Path, strategy: str, suffix: str | None = None) -> int:
    files = [target] if target.is_file() else find_files(target)
    if not files:
        print(f"No {'/'.join(SUPPORTED_EXTENSIONS)} files found in {target}")
        return 0

    total = 0
    for path in files:
        chunks = ingest_file(path, strategy)
        if not chunks:
            print(f"{path.name}: no text extracted")
            continue
        store_chunks(chunks, suffix)
        strategies = sorted({c["chunk_strategy"] for c in chunks})
        print(f"{path.name}: {len(chunks)} chunks ({', '.join(strategies)})")
        total += len(chunks)
    return total


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("path", type=Path, help="file or folder to ingest")
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default=DEFAULT_CHUNK_STRATEGY,
        help="chunking strategy (auto: transcript if speaker turns detected, else semantic)",
    )
    args = parser.parse_args()

    if not args.path.exists():
        parser.error(f"path does not exist: {args.path}")

    total = ingest_path(args.path, args.strategy)
    print(f"Total: {total} chunks ingested. Collection now holds {chroma_store.count()}.")


if __name__ == "__main__":
    main()
