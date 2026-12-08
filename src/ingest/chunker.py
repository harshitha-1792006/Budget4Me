"""Phase 2: Single-page, sentence/paragraph-aware chunking for Union Budget pages."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PAGES_PATH = Path("data/processed/pages.jsonl")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")

TARGET_CHARS = 800
MAX_CHARS = 1000
SHORT_PAGE_CHARS = 500

# Common abbreviations and numbered-item prefixes that should not end a sentence.
_ABBREV_RE = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Shri|Smt|No|Rs|etc|e\.g|i\.e|vs|Hon|St)\.|^\d{1,3}\.)$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences without breaking numbers or abbreviations."""
    tokens = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9‘“\"(\[])", text.strip())
    sentences: list[str] = []
    buffer = ""
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if buffer:
            last_word = buffer.split()[-1] if buffer.split() else ""
            if _ABBREV_RE.search(last_word):
                buffer = f"{buffer} {tok}"
                continue
            sentences.append(buffer)
            buffer = tok
        else:
            buffer = tok
    if buffer:
        sentences.append(buffer)
    return sentences


def _split_oversized_unit(unit: str, max_chars: int) -> list[str]:
    """Split an oversized sentence on word boundaries without cutting tokens."""
    if len(unit) <= max_chars:
        return [unit]
    parts: list[str] = []
    remaining = unit.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= 0:
            cut = max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _to_units(page_text: str, max_chars: int) -> list[str]:
    """Convert a page into paragraph/sentence units bounded by `max_chars`."""
    units: list[str] = []
    paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            for sent in split_sentences(para):
                units.extend(_split_oversized_unit(sent, max_chars))
    return units


def chunk_page_text(
    page_text: str,
    target_chars: int = TARGET_CHARS,
    max_chars: int = MAX_CHARS,
    short_page_chars: int = SHORT_PAGE_CHARS,
) -> list[str]:
    """Chunk a single page's text with 1-sentence overlap within the page."""
    cleaned = page_text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= short_page_chars or len(cleaned) <= max_chars:
        return [cleaned]

    units = _to_units(cleaned, max_chars)
    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        sep_len = 1 if current_units else 0
        if current_units and (current_len + sep_len + len(unit) > max_chars or current_len >= target_chars):
            chunks.append(" ".join(current_units).strip())

            # Carry 1 trailing sentence (from the last unit) as overlap on the same page.
            last_unit_sentences = split_sentences(current_units[-1])
            overlap = last_unit_sentences[-1] if last_unit_sentences else ""
            if overlap and len(overlap) + 1 + len(unit) <= max_chars:
                current_units = [overlap, unit]
                current_len = len(overlap) + 1 + len(unit)
            else:
                current_units = [unit]
                current_len = len(unit)
        else:
            current_units.append(unit)
            current_len += sep_len + len(unit)

    if current_units:
        chunks.append(" ".join(current_units).strip())

    return chunks


def chunk_pages(
    pages_path: Path = DEFAULT_PAGES_PATH,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Read cleaned pages from `pages_path` and write chunks to `chunks_path`."""
    if not pages_path.exists():
        raise FileNotFoundError(f"Processed pages file not found: {pages_path}")

    chunks: list[dict[str, Any]] = []
    page_count = 0

    with pages_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            page = json.loads(line)
            page_count += 1
            file_name = page["file_name"]
            page_number = int(page["page_number"])
            budget_year = page["budget_year"]

            page_chunks = chunk_page_text(page["text"])
            for idx, chunk_text in enumerate(page_chunks):
                chunks.append(
                    {
                        "chunk_id": f"{file_name}_p{page_number}_{idx}",
                        "file_name": file_name,
                        "page_number": page_number,
                        "budget_year": budget_year,
                        "char_count": len(chunk_text),
                        "text": chunk_text,
                    }
                )

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_path.open("w", encoding="utf-8") as out:
        for ch in chunks:
            out.write(json.dumps(ch, ensure_ascii=False) + "\n")

    logger.info(
        "Chunked %d pages into %d chunks -> %s",
        page_count,
        len(chunks),
        chunks_path,
    )
    return chunks


if __name__ == "__main__":
    chunk_pages()
