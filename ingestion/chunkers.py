import hashlib
import re

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_CHUNK_TOKENS,
    PARAGRAPH_PATTERN,
    PARAGRAPH_SEPARATOR,
    SPEAKER_PATTERN,
    TURN_SEPARATOR,
)
from embeddings.embedder import count_tokens, decode_tokens, encode_tokens

PARAGRAPH_RE = re.compile(PARAGRAPH_PATTERN)
SPEAKER_RE = re.compile(SPEAKER_PATTERN)


def _chunk_id(source_file, page, strategy, position, text) -> str:
    key = f"{source_file}|{page}|{strategy}|{position}|{text}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _record(text, strategy, position, source_file, page) -> dict:
    """Chunk record. `position` is the chunk's index within the text it came
    from (a single PDF page, or a whole text file)."""
    return {
        "chunk_id": _chunk_id(source_file, page, strategy, position, text),
        "text": text,
        "source_file": source_file,
        "page": page,
        "chunk_strategy": strategy,
        "position": position,
    }


def _token_windows(text: str, size: int, overlap: int) -> list[str]:
    token_ids = encode_tokens(text)
    step = max(size - overlap, 1)
    windows = []
    for start in range(0, len(token_ids), step):
        window = decode_tokens(token_ids[start : start + size]).strip()
        if window:
            windows.append(window)
        if start + size >= len(token_ids):
            break
    return windows


def _pack(units, separator, max_tokens, strategy, source_file, page) -> list[dict]:
    """Greedily group units into chunks under max_tokens; split oversized units."""
    separator_tokens = count_tokens(separator)
    chunks, buffer, buffer_tokens = [], [], 0

    def flush():
        nonlocal buffer, buffer_tokens
        if buffer:
            text = separator.join(buffer)
            chunks.append(_record(text, strategy, len(chunks), source_file, page))
            buffer, buffer_tokens = [], 0

    for unit in units:
        unit_tokens = count_tokens(unit)
        if unit_tokens > max_tokens:
            flush()
            for window in _token_windows(unit, max_tokens, CHUNK_OVERLAP):
                chunks.append(_record(window, strategy, len(chunks), source_file, page))
            continue
        cost = unit_tokens + (separator_tokens if buffer else 0)
        if buffer_tokens + cost > max_tokens:
            flush()
            cost = unit_tokens
        buffer.append(unit)
        buffer_tokens += cost
    flush()
    return chunks


def parse_turns(text: str) -> list[str]:
    """Split a transcript into "Speaker: text" turns, joining wrapped lines."""
    turns = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if SPEAKER_RE.match(line) or not turns:
            turns.append(stripped)
        else:
            turns[-1] = f"{turns[-1]} {stripped}"
    return turns


def fixed_chunk(
    text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, source_file=None, page=None
) -> list[dict]:
    windows = _token_windows(text, size, overlap)
    return [
        _record(window, "fixed", position, source_file, page)
        for position, window in enumerate(windows)
    ]


def semantic_chunk(
    text, max_tokens=MAX_CHUNK_TOKENS, source_file=None, page=None
) -> list[dict]:
    paragraphs = [p.strip() for p in PARAGRAPH_RE.split(text) if p.strip()]
    return _pack(
        paragraphs, PARAGRAPH_SEPARATOR, max_tokens, "semantic", source_file, page
    )


def transcript_chunk(
    text, max_tokens=MAX_CHUNK_TOKENS, source_file=None, page=None
) -> list[dict]:
    turns = parse_turns(text)
    return _pack(turns, TURN_SEPARATOR, max_tokens, "transcript", source_file, page)


CHUNKERS = {
    "fixed": fixed_chunk,
    "semantic": semantic_chunk,
    "transcript": transcript_chunk,
}
