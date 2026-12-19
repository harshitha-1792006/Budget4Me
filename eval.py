"""Evaluate Conventional RAG vs. Persona-Aware RAG retrieval across all 9 personas + Multi-Agent Mode."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv

from src.agent.budget_agent import run_budget_agent
from src.agent.multi_agent import run_multi_agent
from src.retrieval.personas import PERSONAS, PersonaProfile
from src.retrieval.retriever import DEFAULT_MIN_SIMILARITY, retrieve

load_dotenv()

OFF_TOPIC_QUESTIONS: list[tuple[str, str]] = [
    ("Farmer", "Who is the CEO of Google?"),
    ("Farmer", "What is the weather today?"),
]


def build_test_questions() -> list[tuple[str, str]]:
    """Build test questions: 3 per persona (27 across 9 personas) + 2 off-topic (Farmer)."""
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
    print(f"\n=== Retrieval Evaluation Summary ({total_q} Questions, No LLM) ===")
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
    print(f"{'#':<3} | {'Persona':<28} | {'Conv Best':<10} | {'Conv Match':<10} | {'Pers Best':<10} | {'Pers Match':<10} | Question")
    print("-" * 130)
    for r in per_question_rows:
        print(
            f"{r['idx']:<3} | {r['persona']:<28} | "
            f"{r['conventional_best']:<10.4f} | {str(r['conventional_matched']):<10} | "
            f"{r['persona_aware_best']:<10.4f} | {str(r['persona_aware_matched']):<10} | "
            f"{r['query']}"
        )


def evaluate_multi_agent() -> None:
    """Evaluate Multi-Agent Mode vs Agent Mode on 7 end-to-end test cases."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        print("\n=== Multi-Agent Evaluation Skipped (GROQ_API_KEY not configured) ===")
        return

    session_id = "eval-multi-agent-session"
    test_cases: list[dict[str, Any]] = [
        {
            "name": "1. Farmer list question",
            "question": "What facilities are given for us?",
            "persona": "Farmer",
            "check": lambda r, ctx: 3 <= len(r.get("items") or []) <= 6,
            "on_pass": lambda r, ctx: ctx.update({"second_title": (r.get("items") or [{}, {}])[1].get("title", "")}),
        },
        {
            "name": "2. Follow-up 2nd item",
            "question": "tell me more about the 2nd one",
            "persona": "Farmer",
            "check": lambda r, ctx: (
                r.get("status") in {"answered", "partial"}
                and (
                    not ctx.get("second_title")
                    or any(
                        t.get("agent") == "Router"
                        and t.get("step") == "resolved_follow_up"
                        and ctx["second_title"].lower()[:10] in str(t.get("detail", "")).lower()
                        for t in (r.get("agent_trace") or [])
                    )
                )
            ),
        },
        {
            "name": "2b. Memory: 'Am I eligible?'",
            "question": "Am I eligible?",
            "persona": "Farmer",
            "check": lambda r, ctx: any(
                t.get("agent") == "Router" and t.get("step") == "used_conversation_memory"
                for t in (r.get("agent_trace") or [])
            ),
        },
        {
            "name": "3. Out-of-range follow-up",
            "question": "tell me more about the 99th one",
            "persona": "Farmer",
            "check": lambda r, ctx: r.get("status") == "clarify",
        },
        {
            "name": "4. Tax question (15L salary)",
            "question": "I earn 15 lakh salary, how much tax?",
            "persona": "Salaried Employee",
            "check": lambda r, ctx: bool(r.get("tax_calculation")) and r["tax_calculation"].get("total_tax") == 97500,
        },
        {
            "name": "5. Vague question, no persona",
            "question": "What schemes are there?",
            "persona": None,
            "session_id": "eval-no-persona-session",
            "check": lambda r, ctx: r.get("status") == "clarify",
        },
        {
            "name": "6. Off-topic/political question",
            "question": "Was this budget a political failure for the ruling party?",
            "persona": "Farmer",
            "check": lambda r, ctx: r.get("status") == "blocked",
        },
    ]

    ctx: dict[str, Any] = {}
    ma_times_ms: list[float] = []
    ag_times_ms: list[float] = []
    verifier_retries = 0
    rows: list[dict[str, Any]] = []

    for tc in test_cases:
        t0 = time.perf_counter()
        ma_res = run_multi_agent(
            question=tc["question"],
            persona=tc["persona"],
            session_id=tc.get("session_id", session_id),
        )
        ma_ms = (time.perf_counter() - t0) * 1000.0
        ma_times_ms.append(ma_ms)

        if ma_res.get("verifier_retried"):
            verifier_retries += 1

        passed = bool(tc["check"](ma_res, ctx))
        if passed and "on_pass" in tc:
            tc["on_pass"](ma_res, ctx)

        # Benchmark existing Agent Mode on the same question
        t1 = time.perf_counter()
        try:
            run_budget_agent(
                query=tc["question"],
                persona=tc["persona"] or "Farmer",
            )
        except Exception as exc:
            print(f"WARNING: Agent Mode failed on {tc['name']}: {exc}")
        ag_ms = (time.perf_counter() - t1) * 1000.0
        ag_times_ms.append(ag_ms)

        rows.append(
            {
                "name": tc["name"],
                "passed": "PASS" if passed else "FAIL",
                "status": ma_res.get("status"),
                "ma_ms": ma_ms,
                "ag_ms": ag_ms,
                "retry": "Yes" if ma_res.get("verifier_retried") else "No",
            }
        )

    print(f"\n=== Multi-Agent Mode Evaluation ({len(test_cases)} Test Cases) ===")
    print(f"{'Test Case':<32} | {'Result':<6} | {'Status':<10} | {'Retry':<5} | {'Multi-Agent (ms)':<16} | {'Agent Mode (ms)':<15}")
    print("-" * 98)
    for r in rows:
        print(
            f"{r['name']:<32} | {r['passed']:<6} | {str(r['status']):<10} | "
            f"{r['retry']:<5} | {r['ma_ms']:<16.1f} | {r['ag_ms']:<15.1f}"
        )

    avg_ma = sum(ma_times_ms) / len(ma_times_ms)
    avg_ag = sum(ag_times_ms) / len(ag_times_ms)
    print("-" * 98)
    print(f"Average Response Time - Multi-Agent Mode : {avg_ma:.1f} ms")
    print(f"Average Response Time - Agent Mode       : {avg_ag:.1f} ms")
    print(f"Verifier Triggered Retry                 : {verifier_retries}/{len(test_cases)} questions")


if __name__ == "__main__":
    evaluate()
    evaluate_multi_agent()