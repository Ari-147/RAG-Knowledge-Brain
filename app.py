from pathlib import Path

import streamlit as st

from ask import answer_query
from config import (
    CONTEXT_K,
    FAILURE_THRESHOLD,
    RETRIEVE_K,
    SUPPORTED_EXTENSIONS,
    UPLOADS_DIR,
)
from eval.db_logger import get_answers, log_answer, now
from eval.judge import judge_faithfulness, judge_relevance
from generation.citation import cited_chunk_ids, format_source, mismatches
from ingest import STRATEGIES, ingest_file, store_chunks
from run_eval import failure_reasons, retrieval_summary
from vectorstore import chroma_store

st.set_page_config(page_title="RAG Knowledge Brain", layout="wide")


def save_upload(uploaded) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOADS_DIR / uploaded.name
    path.write_bytes(uploaded.getbuffer())
    return path


def ingest_uploads(uploaded_files, strategy: str) -> None:
    seen = st.session_state.setdefault("ingested", set())
    for uploaded in uploaded_files:
        key = (uploaded.name, uploaded.size, strategy)
        if key in seen:
            continue
        path = save_upload(uploaded)
        with st.spinner(f"Ingesting {uploaded.name}..."):
            chunks = ingest_file(path, strategy)
            store_chunks(chunks)
        seen.add(key)
        if chunks:
            strategies = sorted({c["chunk_strategy"] for c in chunks})
            st.success(f"{uploaded.name}: {len(chunks)} chunks ({', '.join(strategies)})")
        else:
            st.warning(f"{uploaded.name}: no text extracted")


def run_question(question: str, k: int, context_k: int, threshold: float) -> dict:
    with st.spinner("Retrieving and reranking..."):
        report = answer_query(question, k, context_k)
    if report["result"] is None:
        return report

    with st.spinner("Judging faithfulness and relevance..."):
        faithfulness = judge_faithfulness(report["result"]["answer"], report["context"])
        relevance = judge_relevance(question, report["context"])

    report["faithfulness"] = faithfulness
    report["relevance"] = relevance
    report["reasons"] = failure_reasons(report, faithfulness, relevance, threshold)
    log_answer(
        {
            "query": question,
            "answer": report["result"]["answer"],
            "cited_chunk_ids": cited_chunk_ids(report["citations"]),
            "retrieved_chunks": retrieval_summary(report["ranked"]),
            "faithfulness_score": faithfulness["score"],
            "relevance_score": relevance["score"],
            "is_failure": bool(report["reasons"]),
            "timestamp": now(),
        }
    )
    return report


def citation_numbers(citations: list[dict]) -> dict:
    """One marker number per cited chunk, in the order the model cited them."""
    return {chunk_id: n for n, chunk_id in enumerate(cited_chunk_ids(citations), start=1)}


def render_answer(report: dict) -> None:
    result = report["result"]
    numbers = citation_numbers(report["citations"])
    markers = "".join(f"[{n}]" for n in sorted(numbers.values()))
    st.markdown(f"{result['answer']} {markers}".strip())

    if result["parse_error"]:
        st.warning(f"Answer JSON could not be parsed: {result['parse_error']}")

    if not report["citations"]:
        st.info("The model returned no citations.")
        return

    by_id = {chunk["chunk_id"]: chunk for chunk in report["context"]}
    st.caption("Sources")
    for chunk_id, number in numbers.items():
        quotes = [c for c in report["citations"] if c["chunk_id"] == chunk_id]
        label = f"[{number}] {format_source(quotes[0])}"
        if len(quotes) > 1:
            label += f"  ({len(quotes)} quotes)"
        unverified = [c["status"] for c in quotes if c["status"] != "ok"]
        if unverified:
            label += f"  —  {', '.join(sorted(set(unverified)))}"
        with st.expander(label):
            for citation in quotes:
                st.markdown(f"> {citation['quote']}")
                if citation["status"] != "ok":
                    st.warning(f"Not verified: {citation['status']}")
            if not unverified:
                st.caption("Quotes verified against the chunk text.")
            chunk = by_id.get(chunk_id)
            if chunk:
                st.text(chunk["text"])
            st.caption(f"chunk_id: {chunk_id}")


def render_chat_tab(k: int, context_k: int, threshold: float) -> None:
    st.subheader("Ask")

    uploaded_files = st.file_uploader(
        "Add documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    strategy = st.selectbox("Chunk strategy", STRATEGIES, index=STRATEGIES.index("auto"))
    if uploaded_files:
        ingest_uploads(uploaded_files, strategy)

    st.caption(f"{chroma_store.count()} chunks in the collection.")

    with st.form("ask"):
        question = st.text_input("Question")
        submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        try:
            report = run_question(question.strip(), k, context_k, threshold)
        except RuntimeError as error:
            st.error(str(error))
            return
        st.session_state["last"] = report

    report = st.session_state.get("last")
    if not report:
        return
    if report["result"] is None:
        st.warning("Nothing retrieved. Upload a document first.")
        return

    st.divider()
    st.markdown(f"**{report['query']}**")
    render_answer(report)


def render_why_tab() -> None:
    st.subheader("Why this answer?")
    report = st.session_state.get("last")
    if not report or report["result"] is None:
        st.info("Ask a question on the Chat tab first.")
        return

    st.markdown(f"**{report['query']}**")

    faithfulness = report.get("faithfulness") or {}
    relevance = report.get("relevance") or {}
    left, right = st.columns(2)
    left.metric("Faithfulness", _score_text(faithfulness.get("score")))
    right.metric("Relevance", _score_text(relevance.get("score")))

    for name, judgement in (("Faithfulness", faithfulness), ("Relevance", relevance)):
        with st.expander(f"{name} judge reasoning"):
            if judgement.get("parse_error"):
                st.warning(f"Judge output not parsed: {judgement['parse_error']}")
            st.write(judgement.get("reasoning") or "(none)")

    if report.get("reasons"):
        st.error("Flagged as a failure:\n\n" + "\n".join(f"- {r}" for r in report["reasons"]))

    st.caption("Retrieved chunks, before and after reranking")
    cited = set(cited_chunk_ids(report["citations"]))
    sent = {chunk["chunk_id"] for chunk in report["context"]}
    retrieval_rank = {
        chunk["chunk_id"]: position
        for position, chunk in enumerate(
            sorted(report["retrieved"], key=lambda c: c["score"], reverse=True), start=1
        )
    }
    rows = [
        {
            "retr #": retrieval_rank[chunk["chunk_id"]],
            "retr score": round(chunk["score"], 4),
            "rerank #": position,
            "rerank score": round(chunk["rerank_score"], 6),
            "sent": chunk["chunk_id"] in sent,
            "cited": chunk["chunk_id"] in cited,
            "source": format_source(chunk),
            "chunk_id": chunk["chunk_id"],
        }
        for position, chunk in enumerate(report["ranked"], start=1)
    ]
    st.dataframe(rows, hide_index=True)

    flagged = mismatches(report["citations"])
    if flagged:
        st.warning(
            "Unverified citations: "
            + ", ".join(f"{c['chunk_id']} ({c['status']})" for c in flagged)
        )

    with st.expander("Chunks sent to the model"):
        for chunk in report["context"]:
            st.markdown(f"**{format_source(chunk)}** — `{chunk['chunk_id']}`")
            st.text(chunk["text"])


def render_failures_tab(threshold: float) -> None:
    st.subheader("Failure dashboard")
    records = get_answers()
    if not records:
        st.info("No answers logged yet. Ask a question or run: python run_eval.py")
        return

    faithfulness = [r["faithfulness_score"] for r in records if r["faithfulness_score"] is not None]
    relevance = [r["relevance_score"] for r in records if r["relevance_score"] is not None]
    failures = [r for r in records if r["is_failure"]]

    columns = st.columns(4)
    columns[0].metric("Logged answers", len(records))
    columns[1].metric("Avg faithfulness", _mean_text(faithfulness))
    columns[2].metric("Avg relevance", _mean_text(relevance))
    columns[3].metric("Failure rate", f"{len(failures) / len(records):.0%}")

    failures_only = st.checkbox(f"Failures only ({len(failures)})", value=False)
    shown = failures if failures_only else records
    st.caption(f"Threshold {threshold} — scores below it are flagged when logged.")

    rows = [
        {
            "id": record["id"],
            "failure": record["is_failure"],
            "query": record["query"],
            "faithfulness": record["faithfulness_score"],
            "relevance": record["relevance_score"],
            "cited": len(record["cited_chunk_ids"]),
            "retrieved": len(record["retrieved_chunks"]),
            "timestamp": record["timestamp"],
        }
        for record in shown
    ]
    st.dataframe(rows, hide_index=True)

    for record in shown:
        marker = "FAIL" if record["is_failure"] else "ok"
        with st.expander(f"[{marker}] #{record['id']} {record['query']}"):
            st.write(record["answer"] or "(no answer)")
            st.caption(f"cited chunks: {record['cited_chunk_ids'] or 'none'}")
            st.dataframe(record["retrieved_chunks"], hide_index=True)


def _score_text(score) -> str:
    return f"{score:.2f}" if isinstance(score, float) else "n/a"


def _mean_text(values: list[float]) -> str:
    return f"{sum(values) / len(values):.2f}" if values else "n/a"


st.title("Personal RAG Knowledge Brain")

with st.sidebar:
    st.header("Settings")
    k = st.number_input("Retrieve k", min_value=1, max_value=100, value=RETRIEVE_K)
    context_k = st.number_input("Chunks to model", min_value=1, max_value=50, value=CONTEXT_K)
    threshold = st.slider("Failure threshold", 0.0, 1.0, FAILURE_THRESHOLD, 0.05)

chat_tab, why_tab, failures_tab = st.tabs(["Chat", "Why this answer?", "Failures"])
with chat_tab:
    render_chat_tab(int(k), int(context_k), threshold)
with why_tab:
    render_why_tab()
with failures_tab:
    render_failures_tab(threshold)
