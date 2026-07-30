import argparse
import json
from pathlib import Path

from ask import answer_query
from config import (
    COMPARE_STRATEGIES,
    CONTEXT_K,
    EVAL_DB_PATH,
    FAILURE_THRESHOLD,
    RETRIEVE_K,
    STRATEGY_COMPARISON_PATH,
    TEST_SET_PATH,
)
from eval.db_logger import log_answer, now
from eval.judge import judge_faithfulness, judge_relevance
from eval.metrics import align_to_labels, precision_at_k, recall_at_k
from generation.citation import cited_chunk_ids, mismatches
from ingest import ingest_path
from ingestion.chunkers import CHUNKERS
from vectorstore import chroma_store


def load_test_set(path) -> list[dict]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    for entry in entries:
        if "question" not in entry or "relevant_chunk_ids" not in entry:
            raise ValueError(f"entry needs question and relevant_chunk_ids: {entry}")
    return entries


def retrieval_summary(chunks: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": chunk["chunk_id"],
            "score": chunk["score"],
            "rerank_score": chunk.get("rerank_score"),
            "source_file": chunk["source_file"],
            "page": chunk["page"],
        }
        for chunk in chunks
    ]


def failure_reasons(report: dict, faithfulness: dict, relevance: dict, threshold: float) -> list[str]:
    reasons = []
    if report["result"]["parse_error"]:
        reasons.append(f"answer not parsed: {report['result']['parse_error']}")
    for citation in mismatches(report["citations"]):
        reasons.append(f"citation {citation['status']}: {citation['chunk_id']}")
    for name, judgement in (("faithfulness", faithfulness), ("relevance", relevance)):
        if judgement["parse_error"]:
            reasons.append(f"{name} judge failed: {judgement['parse_error']}")
        elif judgement["score"] < threshold:
            reasons.append(f"{name} {judgement['score']:.2f} < {threshold}")
    return reasons


def evaluate_entry(
    entry: dict,
    k: int,
    context_k: int,
    threshold: float,
    suffix: str | None = None,
    label_texts: dict[str, str] | None = None,
) -> dict:
    question = entry["question"]
    relevant = entry["relevant_chunk_ids"]
    report = answer_query(question, k, context_k, suffix)
    ranked_ids = (
        align_to_labels(report["ranked"], label_texts)
        if label_texts is not None
        else [chunk["chunk_id"] for chunk in report["ranked"]]
    )

    row = {
        "question": question,
        "relevant_ids": relevant,
        "precision": precision_at_k(ranked_ids, relevant, context_k),
        "recall": recall_at_k(ranked_ids, relevant, context_k),
        "faithfulness": None,
        "relevance": None,
    }

    if report["result"] is None:
        row.update(answer="", cited_ids=[], retrieved=[], reasons=["no chunks retrieved"])
        return row

    answer = report["result"]["answer"]
    faithfulness = judge_faithfulness(answer, report["context"])
    relevance = judge_relevance(question, report["context"])
    row.update(
        answer=answer,
        cited_ids=cited_chunk_ids(report["citations"]),
        retrieved=retrieval_summary(report["ranked"]),
        faithfulness=faithfulness["score"],
        relevance=relevance["score"],
        faithfulness_reasoning=faithfulness["reasoning"],
        relevance_reasoning=relevance["reasoning"],
        reasons=failure_reasons(report, faithfulness, relevance, threshold),
    )
    return row


def to_record(row: dict) -> dict:
    return {
        "query": row["question"],
        "answer": row["answer"],
        "cited_chunk_ids": row["cited_ids"],
        "retrieved_chunks": row["retrieved"],
        "faithfulness_score": row["faithfulness"],
        "relevance_score": row["relevance"],
        "is_failure": bool(row["reasons"]),
        "timestamp": now(),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cell(value) -> str:
    return f"{value:>6.2f}" if isinstance(value, float) else f"{'-':>6}"


def mean_metrics(rows: list[dict]) -> dict:
    """Means over the test set, keyed as in eval/strategy_comparison.json.
    Precision/recall cover only questions with labelled relevant chunks."""
    labelled = [row for row in rows if row["relevant_ids"]]
    return {
        "precision_at_k": _mean([row["precision"] for row in labelled]),
        "recall_at_k": _mean([row["recall"] for row in labelled]),
        "avg_faithfulness": _mean(
            [row["faithfulness"] for row in rows if row["faithfulness"] is not None]
        ),
        "avg_relevance": _mean(
            [row["relevance"] for row in rows if row["relevance"] is not None]
        ),
    }


def print_summary(rows: list[dict], context_k: int, threshold: float) -> None:
    print(f"\n{'#':<3}{'question':<44}{'p@' + str(context_k):>6}{'r@' + str(context_k):>7}{'faith':>7}{'rel':>7}  fail")
    for position, row in enumerate(rows, start=1):
        labelled = bool(row["relevant_ids"])
        precision = row["precision"] if labelled else None
        recall = row["recall"] if labelled else None
        question = row["question"][:42] + ".." if len(row["question"]) > 44 else row["question"]
        print(
            f"{position:<3}{question:<44}{_cell(precision)}{_cell(recall):>7}"
            f"{_cell(row['faithfulness']):>7}{_cell(row['relevance']):>7}"
            f"  {'x' if row['reasons'] else ''}"
        )

    labelled = [row for row in rows if row["relevant_ids"]]
    means = mean_metrics(rows)
    print(
        f"{'':<3}{'mean':<44}{_cell(means['precision_at_k'])}{_cell(means['recall_at_k']):>7}"
        f"{_cell(means['avg_faithfulness']):>7}{_cell(means['avg_relevance']):>7}"
    )
    print(
        f"\n{len(rows)} questions, {len(labelled)} with labelled relevant chunks "
        f"(precision/recall averaged over those only)."
    )

    failures = [(position, row) for position, row in enumerate(rows, start=1) if row["reasons"]]
    print(f"Failures: {len(failures)} of {len(rows)} (threshold {threshold})")
    for position, row in failures:
        print(f"  {position}. {row['question']}")
        for reason in row["reasons"]:
            print(f"       - {reason}")


def resolve_labels(entries: list[dict]) -> dict[str, str]:
    """Text of every labelled chunk id, looked up across the collections already
    in the store. Chunk ids are strategy-specific, so labels are matched by text
    overlap instead of by id when comparing strategies."""
    wanted = {
        chunk_id for entry in entries for chunk_id in entry["relevant_chunk_ids"] if chunk_id
    }
    texts = chroma_store.find_texts(sorted(wanted))
    for chunk_id in sorted(wanted - set(texts)):
        print(f"[!] labelled chunk {chunk_id} is in no collection; it can never be matched")
    return texts


def run_strategy(
    strategy: str, source: Path, entries: list[dict], args, label_texts: dict
) -> list[dict]:
    print(f"\n{'=' * 70}\n{strategy}\n{'=' * 70}")
    chroma_store.reset_collection(strategy)
    ingest_path(source, strategy, suffix=strategy)
    name = chroma_store.collection_name(strategy)
    print(f"{chroma_store.count(strategy)} chunks in {name}")

    rows = []
    for position, entry in enumerate(entries, start=1):
        print(f"[{position}/{len(entries)}] {entry['question']}")
        rows.append(
            evaluate_entry(
                entry, args.k, args.context_k, args.threshold, strategy, label_texts
            )
        )
    return rows


def print_comparison(results: dict, context_k: int) -> None:
    columns = (
        ("precision_at_k", f"p@{context_k}"),
        ("recall_at_k", f"r@{context_k}"),
        ("avg_faithfulness", "faith"),
        ("avg_relevance", "rel"),
    )
    print(f"\n{'=' * 70}\nStrategy comparison\n{'=' * 70}")
    print(f"{'strategy':<14}" + "".join(f"{label:>10}" for _, label in columns))
    for strategy, metrics in results.items():
        print(f"{strategy:<14}" + "".join(f"{_cell(metrics[key]):>10}" for key, _ in columns))
    print("\nComparison runs are not logged to the eval DB.")


def compare_strategies(strategies: list[str], source: Path, entries: list[dict], args) -> dict:
    label_texts = resolve_labels(entries)
    results = {}
    for strategy in strategies:
        rows = run_strategy(strategy, source, entries, args, label_texts)
        print_summary(rows, args.context_k, args.threshold)
        results[strategy] = mean_metrics(rows)
    return results


def _strategy_list(value: str, parser) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in CHUNKERS]
    if not names:
        parser.error("--compare-strategies needs at least one strategy")
    if unknown:
        parser.error(f"unknown strategies: {', '.join(unknown)} (pick from {', '.join(CHUNKERS)})")
    return names


def main():
    parser = argparse.ArgumentParser(description="Run the eval harness over the test set.")
    parser.add_argument("--test-set", type=Path, default=TEST_SET_PATH)
    parser.add_argument("--k", type=int, default=RETRIEVE_K, help="chunks to retrieve")
    parser.add_argument("--context-k", type=int, default=CONTEXT_K, help="chunks after reranking")
    parser.add_argument("--threshold", type=float, default=FAILURE_THRESHOLD)
    parser.add_argument(
        "--compare-strategies",
        nargs="?",
        const=",".join(COMPARE_STRATEGIES),
        metavar=",".join(COMPARE_STRATEGIES),
        help="comma-separated chunking strategies to evaluate one against another, "
        f"each in its own collection (default: {','.join(COMPARE_STRATEGIES)}). Requires --source.",
    )
    parser.add_argument(
        "--source", type=Path, help="file or folder to ingest per strategy when comparing"
    )
    args = parser.parse_args()

    entries = load_test_set(args.test_set)
    if not entries:
        parser.error(f"test set is empty: {args.test_set}")

    if args.compare_strategies:
        strategies = _strategy_list(args.compare_strategies, parser)
        if args.source is None:
            parser.error("--compare-strategies needs --source to ingest per strategy")
        if not args.source.exists():
            parser.error(f"source path does not exist: {args.source}")
        results = compare_strategies(strategies, args.source, entries, args)
        print_comparison(results, args.context_k)
        STRATEGY_COMPARISON_PATH.write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nWrote {STRATEGY_COMPARISON_PATH}")
        return

    rows = []
    for position, entry in enumerate(entries, start=1):
        print(f"[{position}/{len(entries)}] {entry['question']}")
        row = evaluate_entry(entry, args.k, args.context_k, args.threshold)
        log_answer(to_record(row))
        rows.append(row)

    print_summary(rows, args.context_k, args.threshold)
    print(f"Logged {len(rows)} answers to {EVAL_DB_PATH}")


if __name__ == "__main__":
    main()
