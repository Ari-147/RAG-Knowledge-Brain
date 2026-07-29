import re
from pathlib import Path

from pypdf import PdfReader

from config import (
    SPEAKER_PATTERN,
    SUPPORTED_EXTENSIONS,
    TEXT_ENCODING,
    TRANSCRIPT_SPEAKER_RATIO,
)

SPEAKER_RE = re.compile(SPEAKER_PATTERN)


def is_transcript(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    speaker_lines = sum(1 for line in lines if SPEAKER_RE.match(line))
    return speaker_lines / len(lines) >= TRANSCRIPT_SPEAKER_RATIO


def _document(text: str, source_file: str, page: int | None) -> dict:
    return {
        "text": text,
        "source_file": source_file,
        "page": page,
        "is_transcript": is_transcript(text),
    }


def load_pdf(path: Path) -> list[dict]:
    pages = PdfReader(str(path)).pages
    docs = []
    for number, page in enumerate(pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(_document(text, path.name, number))
    return docs


def load_text(path: Path) -> list[dict]:
    text = path.read_text(encoding=TEXT_ENCODING, errors="replace").strip()
    return [_document(text, path.name, None)] if text else []


def load_file(path) -> list[dict]:
    """Return one document per page (PDF) or one per file (text/transcript)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.name}")
    return load_pdf(path) if suffix == ".pdf" else load_text(path)


def find_files(directory) -> list[Path]:
    directory = Path(directory)
    files = [
        p
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files
