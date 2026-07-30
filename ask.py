import argparse

from config import CONTEXT_K, RETRIEVE_K
from generation.citation import format_source, map_citations, mismatches
from generation.llm import generate_answer
from retrieval.reranker import rank
from retrieval.retriever import retrieve, top_by_score


def answer_query(
    query: str, k: int = RETRIEVE_K, context_k: int = CONTEXT_K, suffix: str | None = None
) -> dict:
    retrieved = retrieve(query, k, suffix)
    ranked = rank(query, retrieved)
    context = ranked[:context_k]
    if not context:
        return {"query": query, "retrieved": [], "ranked": [], "context": [], "result": None}
    result = generate_answer(query, context)
    return {
        "query": query,
        "retrieved": retrieved,
        "ranked": ranked,
        "context": context,
        "result": result,
        "citations": map_citations(result["citations"], context),
    }


def print_ranking(report: dict) -> None:
    retrieved = report["retrieved"]
    retrieval_rank = {
        chunk["chunk_id"]: position
        for position, chunk in enumerate(top_by_score(retrieved, len(retrieved)), start=1)
    }
    sent = {chunk["chunk_id"] for chunk in report["context"]}

    print(
        f"\nRetrieval -> rerank ({len(retrieved)} retrieved, "
        f"{len(report['context'])} sent to the model):"
    )
    print(f"  {'':<3}{'retr#':>5}{'retr_score':>12}{'rr#':>6}{'rerank_score':>14}  source")
    for position, chunk in enumerate(report["ranked"], start=1):
        marker = "*" if chunk["chunk_id"] in sent else " "
        source = format_source(chunk)
        print(
            f"  {marker:<3}{retrieval_rank[chunk['chunk_id']]:>5}{chunk['score']:>12.3f}"
            f"{position:>6}{chunk['rerank_score']:>14.6f}  {source} [{chunk['chunk_id']}]"
        )


def print_report(report: dict) -> None:
    if report["result"] is None:
        print("No chunks retrieved. Ingest documents first: python ingest.py <path>")
        return

    result = report["result"]
    print_ranking(report)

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
