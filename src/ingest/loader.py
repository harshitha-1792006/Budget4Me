"""Phase 1: Load and clean official Union Budget PDFs page by page."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")
DEFAULT_OUTPUT_PATH = Path("data/processed/pages.jsonl")

BUDGET_YEAR_MAP: dict[str, str] = {
    "bs202021.pdf": "2020-21",
    "bs202122.pdf": "2021-22",
    "bs202223.pdf": "2022-23",
    "bs2023_24.pdf": "2023-24",
    "bs2024_25(I).pdf": "2024-25 (Interim)",
    "bs2025_26.pdf": "2025-26",
}

# Repetitive top-of-page header pattern appearing on body pages of Budget Speeches.
_SPEECH_HEADER_RE = re.compile(
    r"^\s*(?:Government\s+of\s+India\s*\n+)?"
    r"(?:Interim\s+)?Budget\s+\d{4}\s*[-–]\s*\d{2,4}\s*\n+"
    r"Speech\s+of\s*\n+"
    r"[A-Za-z.\s]+\n+"
    r"Minister\s+of\s+Finance\s*\n+"
    r"[A-Za-z]+\s+\d{1,2},\s*\d{4}\s*\n*",
    re.IGNORECASE,
)

# Standalone page number lines at top or bottom of a page (e.g., "12", "- 12 -", "Page 12").
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s*\d+|[-–—]?\s*\d{1,3}\s*[-–—]?)\s*$",
    re.IGNORECASE,
)


def infer_budget_year(file_name: str) -> str:
    """Return the fiscal year label for a known Budget PDF filename."""
    if file_name in BUDGET_YEAR_MAP:
        return BUDGET_YEAR_MAP[file_name]
    match = re.search(r"(\d{4})[_]?(\d{2})", file_name)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return "Unknown"


def clean_page_text(raw_text: str, page_number: int) -> str:
    """Clean repetitive headers, standalone page numbers, and broken line wraps.

    Preserves verbatim sentences and figures for exact evidence quoting.
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    # Strip repetitive speech header on body pages (keep cover page intact).
    if page_number > 1:
        text = _SPEECH_HEADER_RE.sub("", text, count=1)

    # Remove standalone page-number lines and normalize trailing spaces per line.
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if _STANDALONE_PAGE_NUM_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)

    # Rejoin hyphenated word breaks across line wraps (e.g., "agri-\nculture").
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)

    # Collapse 3+ newlines to paragraph breaks, then unwrap single soft line breaks
    # inside paragraphs while keeping numbered/lettered list items separated.
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    normalized_paragraphs: list[str] = []
    for para in paragraphs:
        lines = [ln for ln in para.split("\n") if ln]
        joined = " ".join(lines)
        joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
        if joined:
            normalized_paragraphs.append(joined)

    return "\n\n".join(normalized_paragraphs).strip()


def load_and_clean_pdfs(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Extract and clean all PDFs in `data_dir` and save to `output_path` (JSONL)."""
    import pymupdf

    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {data_dir}")

    records: list[dict[str, Any]] = []
    total_pages_scanned = 0
    skipped_empty_pages = 0

    for pdf_path in pdf_files:
        file_name = pdf_path.name
        budget_year = infer_budget_year(file_name)
        try:
            doc = pymupdf.open(pdf_path)
        except Exception as exc:
            logger.error("Failed to open %s: %s", file_name, exc)
            continue

        if doc.needs_pass:
            logger.error("Skipping encrypted PDF: %s", file_name)
            doc.close()
            continue

        file_pages = len(doc)
        file_kept = 0
        for idx in range(file_pages):
            total_pages_scanned += 1
            page_number = idx + 1  # 1-indexed PDF page number
            raw_text = doc[idx].get_text("text") or ""
            cleaned = clean_page_text(raw_text, page_number)

            if not cleaned:
                skipped_empty_pages += 1
                logger.warning("Empty page skipped: %s page %d", file_name, page_number)
                continue

            records.append(
                {
                    "file_name": file_name,
                    "page_number": page_number,
                    "budget_year": budget_year,
                    "char_count": len(cleaned),
                    "text": cleaned,
                }
            )
            file_kept += 1

        doc.close()
        logger.info(
            "Processed %s (%s): %d/%d non-empty pages kept",
            file_name,
            budget_year,
            file_kept,
            file_pages,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(
        "Done. PDFs=%d, PagesScanned=%d, EmptySkipped=%d, SavedRows=%d -> %s",
        len(pdf_files),
        total_pages_scanned,
        skipped_empty_pages,
        len(records),
        output_path,
    )
    return records


if __name__ == "__main__":
    load_and_clean_pdfs()
