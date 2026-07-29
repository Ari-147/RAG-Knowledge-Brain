import argparse

from config import CONTEXT_K, RETRIEVE_K
from generation.citation import format_source, map_citations, mismatches
from generation.llm import generate_answer
from retrieval.retriever import retrieve, top_by_score


def answer_query(query: str, k: int = RETRIEVE_K, context_k: int = CONTEXT_K) -> dict:
    retrieved = retrieve(query, k)
    context = top_by_score(retrieved, context_k)
    if not context:
        return {"query": query, "retrieved": [], "context": [], "result": None}
    result = generate_answer(query, context)
    return {
        "query": query,
        "retrieved": retrieved,
        "context": context,
        "result": result,
        "citations": map_citations(result["citations"], context),
    }


def print_report(report: dict) -> None:
    if report["result"] is None:
        print("No chunks retrieved. Ingest documents first: python ingest.py <path>")
        return

    result = report["result"]
    print(f"\nRetrieved {len(report['retrieved'])} chunks, sent top {len(report['context'])}:")
    for chunk in report["context"]:
        source = format_source({"source_file": chunk["source_file"], "page": chunk["page"]})
        print(f"  {chunk['chunk_id']}  {source}  score={chunk['score']:.3f}")

    print("\nAnswer:")
    print(result["answer"])
    if result["parse_error"]:
        print(f"\n[!] Could not parse JSON output: {result['parse_error']}")

    print("\nCitations:")
    if not report["citations"]:
        print("  (none)")
    for citation in report["citations"]:
        print(f"  {citation['chunk_id']}  {format_source(citation)}")
        print(f"    \"{citation['quote']}\"")

    flagged = mismatches(report["citations"])
    if flagged:
        print("\nFlags:")
        for citation in flagged:
            print(f"  [{citation['status']}] {citation['chunk_id']}: \"{citation['quote']}\"")


def main():
    parser = argparse.ArgumentParser(description="Ask a question against the vector store.")
    parser.add_argument("query", help="the question to answer")
    parser.add_argument("--k", type=int, default=RETRIEVE_K, help="chunks to retrieve")
    parser.add_argument(
        "--context-k", type=int, default=CONTEXT_K, help="chunks to send to the model"
    )
    args = parser.parse_args()

    print_report(answer_query(args.query, args.k, args.context_k))


if __name__ == "__main__":
    main()
