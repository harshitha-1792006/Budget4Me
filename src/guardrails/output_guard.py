"""Phase 6: Post-LLM output guardrails for citation, quote, number, and coverage checks."""

from __future__ import annotations

import re
from typing import Any

from src.retrieval.personas import get_persona_profile
from src.retrieval.retriever import NO_MATCH_MESSAGE

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_VALID_CONFIDENCE = {"Supported", "Partly supported"}


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_matches_chunk(quote: str, chunk_text: str) -> bool:
    """Return True if `quote` is a verbatim (whitespace-normalized) substring of `chunk_text`."""
    q_norm = _normalize_ws(quote)
    c_norm = _normalize_ws(chunk_text)
    if not q_norm or len(q_norm) < 12:
        return False
    return q_norm in c_norm


def _numbers_grounded(explanation: str, chunk_text: str) -> bool:
    """Verify key numbers in `explanation` appear in `chunk_text`."""
    nums = _NUMBER_RE.findall(explanation)
    if not nums:
        return True
    chunk_norm = chunk_text.replace(",", "")
    return all(n.replace(",", "") in chunk_norm for n in nums)


def verify_output(response: dict[str, Any]) -> dict[str, Any]:
    """Verify LLM citations, verbatim quotes, numbers, and confidence labels against retrieved chunks."""
    persona_name = response.get("persona", "Farmer")
    profile = get_persona_profile(persona_name)
    hits: list[dict[str, Any]] = response.get("retrieved_hits", [])

    if response.get("status") in {"no_match", "not_found", "blocked"}:
        if response.get("status") == "not_found":
            response["summary"] = NO_MATCH_MESSAGE
            response["suggested_questions"] = list(profile.suggested_questions)
        return response

    # Index retrieved chunks by (file_name, page_number) -> list of chunk texts.
    chunk_lookup: dict[tuple[str, int], list[str]] = {}
    for hit in hits:
        key = (str(hit.get("file_name", "")), int(hit.get("page_number", 0)))
        chunk_lookup.setdefault(key, []).append(str(hit.get("text", "")))

    verified_points: list[dict[str, Any]] = []
    for kp in response.get("key_points", [])[:5]:
        doc = str(kp.get("document_name", "")).strip()
        try:
            page = int(kp.get("page_number", 0))
        except (TypeError, ValueError):
            continue

        candidate_texts = chunk_lookup.get((doc, page))
        if not candidate_texts:
            # Drop point if cited (document_name, page_number) was not retrieved.
            continue

        combined_page_text = " ".join(candidate_texts)
        quote = str(kp.get("exact_quote", "")).strip()
        explanation = str(kp.get("explanation", "")).strip()

        quote_ok = _quote_matches_chunk(quote, combined_page_text)
        nums_ok = _numbers_grounded(explanation, combined_page_text)

        if not quote_ok:
            # Replace with the first sentence of the matched chunk and downgrade confidence.
            first_sent = combined_page_text.split(". ")[0].strip()
            quote = f"{first_sent}." if first_sent and not first_sent.endswith(".") else first_sent
            confidence = "Partly supported"
        elif not nums_ok:
            confidence = "Partly supported"
        else:
            raw_conf = str(kp.get("confidence", "Supported")).strip()
            confidence = raw_conf if raw_conf in _VALID_CONFIDENCE else "Supported"

        verified_points.append(
            {
                "explanation": explanation,
                "document_name": doc,
                "page_number": page,
                "exact_quote": quote,
                "translated_quote": str(kp.get("translated_quote") or quote).strip(),
                "confidence": confidence,
            }
        )

    if not verified_points:
        return {
            **response,
            "status": "no_match",
            "summary": NO_MATCH_MESSAGE,
            "key_points": [],
            "what_this_means_for_you": None,
            "suggested_questions": list(profile.suggested_questions),
        }

    final_status = response.get("status", "answered")
    if response.get("missing_part"):
        final_status = "partial"

    return {
        **response,
        "status": final_status,
        "key_points": verified_points[:5],
    }
