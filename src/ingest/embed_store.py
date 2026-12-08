"""Phase 3: Embed chunks with FastEmbed (BAAI/bge-small-en-v1.5) and store in ChromaDB."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
DEFAULT_CHROMA_DIR = Path("data/chroma")
COLLECTION_NAME = "budget_chunks"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Detect short section headings appearing before a numbered paragraph (e.g., "Direct Taxes 120. ...")
# or at the start of a chunk (e.g., "Part B", "Personal Income Tax").
_HEADING_BEFORE_NUM_RE = re.compile(
    r"(?:^|\.\s+)([A-Z][A-Za-z0-9&,\-/' ]{2,55}?)\s+\d{1,3}\.\s+"
)
_PART_HEADING_RE = re.compile(r"\b(PART\s*[-–]?\s*[AB])\b", re.IGNORECASE)


def infer_section_heading(text: str, current_heading: str = "General") -> str:
    """Infer a concise section heading from chunk text, falling back to `current_heading`."""
    part_match = _PART_HEADING_RE.search(text[:120])
    if part_match:
        return part_match.group(1).upper().replace("  ", " ")

    match = _HEADING_BEFORE_NUM_RE.search(text)
    if match:
        candidate = " ".join(match.group(1).split()).strip(" :-–")
        if 1 <= len(candidate.split()) <= 8 and not candidate.endswith("."):
            return candidate

    return current_heading


def build_vector_store(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBED_MODEL_NAME,
    batch_size: int = 64,
) -> int:
    """Embed all chunks from `chunks_path` and upsert them into ChromaDB at `chroma_dir`."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    # Assign section headings sequentially per document.
    active_file = ""
    active_heading = "General"
    for ch in chunks:
        if ch["file_name"] != active_file:
            active_file = ch["file_name"]
            active_heading = "General"
        active_heading = infer_section_heading(ch["text"], active_heading)
        ch["section_heading"] = active_heading

    logger.info("Loading FastEmbed model: %s (ONNX, CPU)", model_name)
    embedder = TextEmbedding(model_name=model_name)

    texts = [ch["text"] for ch in chunks]
    logger.info("Embedding %d chunks in batches of %d...", len(texts), batch_size)
    embeddings = [vec.tolist() for vec in embedder.embed(texts, batch_size=batch_size)]

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [ch["chunk_id"] for ch in chunks]
    metadatas = [
        {
            "file_name": ch["file_name"],
            "page_number": int(ch["page_number"]),
            "budget_year": ch["budget_year"],
            "section_heading": ch["section_heading"],
            "char_count": int(ch["char_count"]),
        }
        for ch in chunks
    ]

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )

    total = collection.count()
    logger.info(
        "Persisted %d chunks to ChromaDB at %s (collection=%s)",
        total,
        chroma_dir,
        collection_name,
    )
    return total


def search_chunks(
    query: str,
    top_k: int = 5,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBED_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Query ChromaDB with `query` and return top-k results with similarity scores."""
    embedder = TextEmbedding(model_name=model_name)
    query_vec = next(embedder.embed([query])).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=collection_name)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict[str, Any]] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        similarity = round(1.0 - float(dist), 4)
        hits.append(
            {
                "chunk_id": chunk_id,
                "file_name": meta.get("file_name", ""),
                "page_number": meta.get("page_number", 0),
                "budget_year": meta.get("budget_year", ""),
                "section_heading": meta.get("section_heading", "General"),
                "similarity": similarity,
                "text": doc,
            }
        )
    return hits


if __name__ == "__main__":
    build_vector_store()
