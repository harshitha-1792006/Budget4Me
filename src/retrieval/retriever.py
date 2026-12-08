"""Phase 4: Zero-LLM metadata-filtered Conventional & Persona-Aware retrieval."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import chromadb
from fastembed import TextEmbedding

from src.ingest.embed_store import COLLECTION_NAME, DEFAULT_CHROMA_DIR, EMBED_MODEL_NAME
from src.retrieval.personas import PersonaProfile, get_persona_profile

RetrievalMode = Literal["persona_aware", "conventional"]

NO_MATCH_MESSAGE = "Sorry I am unable to get the content for this"
DEFAULT_MIN_SIMILARITY = 0.70

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "that", "the",
    "there", "this", "to", "was", "what", "which", "who", "will", "with",
    "union", "budget", "india", "indian", "government", "allocation", "scheme",
    "schemes", "announce", "announced", "tell", "give", "much", "many",
}

# Regex rules to detect explicit fiscal years in user queries without an LLM.
_YEAR_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b2025\s*[-–/]\s*26\b|\b2025\b", re.IGNORECASE), "2025-26"),
    (re.compile(r"\b2024\s*[-–/]\s*25\b|\binterim\b|\b2024\b", re.IGNORECASE), "2024-25 (Interim)"),
    (re.compile(r"\b2023\s*[-–/]\s*24\b|\b2023\b", re.IGNORECASE), "2023-24"),
    (re.compile(r"\b2022\s*[-–/]\s*23\b|\b2022\b", re.IGNORECASE), "2022-23"),
    (re.compile(r"\b2021\s*[-–/]\s*22\b|\b2021\b", re.IGNORECASE), "2021-22"),
    (re.compile(r"\b2020\s*[-–/]\s*21\b|\b2020\b", re.IGNORECASE), "2020-21"),
]


@lru_cache(maxsize=1)
def get_embedder(model_name: str = EMBED_MODEL_NAME) -> TextEmbedding:
    """Return a cached FastEmbed ONNX model instance."""
    return TextEmbedding(model_name=model_name)


@lru_cache(maxsize=4)
def get_collection(
    chroma_dir: str = str(DEFAULT_CHROMA_DIR),
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Return a cached ChromaDB collection handle."""
    client = chromadb.PersistentClient(path=chroma_dir)
    return client.get_collection(name=collection_name)


def detect_budget_year(query: str) -> str | None:
    """Extract an explicit Union Budget fiscal year from `query`, if present."""
    for pattern, year_label in _YEAR_PATTERNS:
        if pattern.search(query):
            return year_label
    return None


def _query_terms_present(query: str, hits: list[dict[str, Any]]) -> bool:
    """Return True if at least one non-generic query content word appears in top hits."""
    tokens = [
        t for t in re.findall(r"[a-z]{3,}", query.lower())
        if t not in _STOPWORDS and not t.isdigit()
    ]
    if not tokens:
        return True
    combined_text = " ".join(h["text"].lower() for h in hits)
    return any(tok in combined_text for tok in tokens)


def _persona_overlap_score(text: str, profile: PersonaProfile) -> float:
    """Compute normalized keyword overlap [0, 1] between chunk text and persona interests."""
    lowered = text.lower()
    hits = sum(1 for kw in profile.keywords if kw in lowered)
    return min(1.0, hits / 4.0)


def retrieve(
    query: str,
    persona: str = "Farmer",
    mode: RetrievalMode = "persona_aware",
    top_k: int = 5,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
) -> dict[str, Any]:
    """Retrieve top-k chunks from ChromaDB using Conventional or Persona-Aware RAG."""
    profile = get_persona_profile(persona)
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "status": "no_match",
            "mode": mode,
            "persona": profile.name,
            "budget_year_filter": None,
            "message": NO_MATCH_MESSAGE,
            "suggested_questions": list(profile.suggested_questions),
            "hits": [],
        }

    year_filter = detect_budget_year(cleaned_query)
    where_clause = {"budget_year": year_filter} if year_filter else None

    if mode == "persona_aware":
        persona_terms = ", ".join(profile.keywords[:6])
        search_query = f"{cleaned_query} (Relevant to {profile.name}: {persona_terms})"
        n_candidates = max(top_k * 2, 10)
    else:
        search_query = cleaned_query
        n_candidates = top_k

    embedder = get_embedder()
    query_vec = next(embedder.embed([search_query])).tolist()

    collection = get_collection(str(chroma_dir), COLLECTION_NAME)
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": n_candidates,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_clause:
        query_kwargs["where"] = where_clause

    raw = collection.query(**query_kwargs)
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    dists = raw.get("distances", [[]])[0]
    ids = raw.get("ids", [[]])[0]

    candidates: list[dict[str, Any]] = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        cosine_sim = 1.0 - float(dist)
        if mode == "persona_aware":
            p_overlap = _persona_overlap_score(doc, profile)
            final_score = round(0.80 * cosine_sim + 0.20 * p_overlap, 4)
        else:
            final_score = round(cosine_sim, 4)

        candidates.append(
            {
                "chunk_id": chunk_id,
                "file_name": meta.get("file_name", ""),
                "page_number": meta.get("page_number", 0),
                "budget_year": meta.get("budget_year", ""),
                "section_heading": meta.get("section_heading", "General"),
                "cosine_similarity": round(cosine_sim, 4),
                "score": final_score,
                "text": doc,
            }
        )

    if mode == "persona_aware":
        candidates.sort(key=lambda item: item["score"], reverse=True)

    top_hits = candidates[:top_k]
    max_cosine = max((h["cosine_similarity"] for h in top_hits), default=0.0)
    has_term_overlap = _query_terms_present(cleaned_query, top_hits)

    if not top_hits or max_cosine < min_similarity or (not has_term_overlap and max_cosine < 0.74):
        return {
            "status": "no_match",
            "mode": mode,
            "persona": profile.name,
            "budget_year_filter": year_filter,
            "max_cosine_similarity": round(max_cosine, 4),
            "message": NO_MATCH_MESSAGE,
            "suggested_questions": list(profile.suggested_questions),
            "hits": top_hits,
        }

    return {
        "status": "matched",
        "mode": mode,
        "persona": profile.name,
        "budget_year_filter": year_filter,
        "max_cosine_similarity": round(max_cosine, 4),
        "message": None,
        "suggested_questions": [],
        "hits": top_hits,
    }
