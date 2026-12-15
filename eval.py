"""Evaluate Conventional RAG vs. Persona-Aware RAG retrieval on 20 test questions (no LLM calls)."""

from __future__ import annotations

import time
from typing import Any

from src.retrieval.personas import PERSONAS, PersonaProfile
from src.retrieval.retriever import DEFAULT_MIN_SIMILARITY, retrieve

OFF_TOPIC_QUESTIONS: list[tuple[str, str]] = [
    ("Farmer", "Who is the CEO of Google?"),
    ("Farmer", "What is the weather today?"),
]


def build_test_questions() -> list[tuple[str, str]]:
    """Build the 20 test questions: 3 per persona (18) + 2 off-topic (Farmer)."""
    questions: list[tuple[str, str]] = []
    for profile in PERSONAS.values():
        for q in profile.suggested_questions:
            questions.append((profile.name, q))
    questions.extend(OFF_TOPIC_QUESTIONS)
    return questions


def persona_relevance_fraction(hits: list[dict[str, Any]], profile: PersonaProfile) -> float:
    """Fraction of top-k chunks containing at least one keyword of `profile`."""
    if not hits:
        return 0.0
    matched_chunks = sum(
        1 for h in hits if any(kw in h["text"].lower() for kw in profile.keywords)
    )
    return matched_chunks / len(hits)


def evaluate() -> None:
    """Run warm-up, then benchmark Conventional RAG vs. Persona-Aware RAG across 20 questions."""
    questions = build_test_questions()
    persona_by_name = {p.name: p for p in PERSONAS.values()}

    # Warm-up query (not counted) to load FastEmbed ONNX model and ChromaDB collection.
    retrieve("Union Budget agriculture warm-up", persona="Farmer", mode="conventional", top_k=5)

    modes = ("conventional", "persona_aware")
    stats: dict[str, dict[str, Any]] = {
        m: {"matches": 0, "relevances": [], "times_ms": []} for m in modes
    }
    per_question_rows: list[dict[str, Any]] = []

    for idx, (persona_name, query) in enumerate(questions, start=1):
        profile = persona_by_name[persona_name]
        row: dict[str, Any] = {"idx": idx, "persona": persona_name, "query": query}

        for mode in modes:
            t0 = time.perf_counter()
            result = retrieve(query=query, persona=persona_name, mode=mode, top_k=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            hits = result.get("hits", [])
            best_sim = max((h["cosine_similarity"] for h in hits), default=0.0)
            matched = best_sim >= DEFAULT_MIN_SIMILARITY
            rel = persona_relevance_fraction(hits, profile)

            stats[mode]["matches"] += int(matched)
            stats[mode]["relevances"].append(rel)
            stats[mode]["times_ms"].append(elapsed_ms)

            row[f"{mode}_best"] = best_sim
            row[f"{mode}_matched"] = matched

        per_question_rows.append(row)

    # Print summary comparison table
    total_q = len(questions)
    print("\n=== Retrieval Evaluation Summary (20 Questions, No LLM) ===")
    print(f"{'Metric':<38} | {'Conventional RAG':<18} | {'Persona-Aware RAG':<18}")
    print("-" * 80)
    conv_m = stats["conventional"]["matches"]
    pers_m = stats["persona_aware"]["matches"]
    print(f"{'Questions with a match (sim >= 0.70)':<38} | {f'{conv_m}/{total_q}':<18} | {f'{pers_m}/{total_q}':<18}")

    conv_rel = sum(stats["conventional"]["relevances"]) / total_q
    pers_rel = sum(stats["persona_aware"]["relevances"]) / total_q
    print(f"{'Avg persona relevance of top 5':<38} | {f'{conv_rel:.1%}':<18} | {f'{pers_rel:.1%}':<18}")

    conv_ms = sum(stats["conventional"]["times_ms"]) / total_q
    pers_ms = sum(stats["persona_aware"]["times_ms"]) / total_q
    print(f"{'Avg retrieval time (ms)':<38} | {f'{conv_ms:.2f} ms':<18} | {f'{pers_ms:.2f} ms':<18}")

    # Print per-question breakdown
    print("\n=== Per-Question Results ===")
    print(f"{'#':<3} | {'Persona':<18} | {'Conv Best':<10} | {'Conv Match':<10} | {'Pers Best':<10} | {'Pers Match':<10} | Question")
    print("-" * 120)
    for r in per_question_rows:
        print(
            f"{r['idx']:<3} | {r['persona']:<18} | "
            f"{r['conventional_best']:<10.4f} | {str(r['conventional_matched']):<10} | "
            f"{r['persona_aware_best']:<10.4f} | {str(r['persona_aware_matched']):<10} | "
            f"{r['query']}"
        )


if __name__ == "__main__":
    evaluate()
