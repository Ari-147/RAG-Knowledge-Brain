import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from config import EVAL_DB_PATH

JSON_COLUMNS = ("cited_chunk_ids", "retrieved_chunks")

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    cited_chunk_ids TEXT NOT NULL,
    retrieved_chunks TEXT NOT NULL,
    faithfulness_score REAL,
    relevance_score REAL,
    is_failure INTEGER NOT NULL,
    timestamp TEXT NOT NULL
)
"""


def connect() -> sqlite3.Connection:
    EVAL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(EVAL_DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_answer(record: dict) -> int:
    """Insert one Answer record; lists are stored as JSON. Returns the row id."""
    with closing(connect()) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO answers (query, answer, cited_chunk_ids, retrieved_chunks,
                                     faithfulness_score, relevance_score, is_failure, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["query"],
                    record["answer"],
                    json.dumps(record.get("cited_chunk_ids", [])),
                    json.dumps(record.get("retrieved_chunks", [])),
                    record.get("faithfulness_score"),
                    record.get("relevance_score"),
                    int(bool(record.get("is_failure"))),
                    record.get("timestamp") or now(),
                ),
            )
        return cursor.lastrowid


def get_failures(threshold: float) -> list[dict]:
    """Rows flagged is_failure, or with a judge score below threshold.
    NULL scores do not compare below the threshold, so callers should set
    is_failure when a judge score is missing."""
    with closing(connect()) as connection:
        rows = connection.execute(
            """
            SELECT * FROM answers
            WHERE is_failure = 1
               OR faithfulness_score < ?
               OR relevance_score < ?
            ORDER BY id DESC
            """,
            (threshold, threshold),
        ).fetchall()
    return [_to_record(row) for row in rows]


def get_answers() -> list[dict]:
    """Every logged answer, newest first."""
    with closing(connect()) as connection:
        rows = connection.execute("SELECT * FROM answers ORDER BY id DESC").fetchall()
    return [_to_record(row) for row in rows]


def _to_record(row: sqlite3.Row) -> dict:
    record = dict(row)
    for column in JSON_COLUMNS:
        record[column] = json.loads(record[column])
    record["is_failure"] = bool(record["is_failure"])
    return record
