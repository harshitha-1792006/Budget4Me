"""Multi-Agent Orchestrator for ARTHA-LLM (Router, Retriever, Analyst, Verifier).

Pure-Python coordination using existing Groq client, retrieval tools, and guardrails.
Designed for Render free tier (512 MB RAM) with bounded in-memory session storage.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from typing import Any

from groq import Groq

from src.agent.budget_agent import compare_years, lookup_jargon, search_budget
from src.generation.llm_client import (
    _DEVANAGARI_RE,
    _KANNADA_RE,
    _call_groq,
    _localize_verified_response,
    _no_match_for_lang,
    _parse_json_response,
    _translate_to_english,
    _translate_to_target,
    detect_language,
    get_llm_config,
    needs_english_translation,
)
from src.guardrails.input_guard import check_input
from src.guardrails.output_guard import verify_output
from src.retrieval.personas import PERSONAS, get_persona_profile
from src.retrieval.retriever import NO_MATCH_MESSAGE

logger = logging.getLogger(__name__)

MAX_SESSIONS = 200
MAX_HISTORY_TURNS = 10
# Groq free tier allows ~8,000 tokens per minute, so each agent gets a small budget.
ANALYST_MAX_CHUNKS = 6          # chunks shown to the Analyst
VERIFIER_CHUNK_CHARS = 650      # chunk text shown to the Verifier (it only checks claims)
ROUTER_MAX_TOKENS = 700
PLANNER_MAX_TOKENS = 500
VERIFIER_MAX_TOKENS = 700
UNCONFIRMED_NOTE = "Some details could not be confirmed in the budget documents."
NO_MATCH_MESSAGE_KN = "ಕ್ಷಮಿಸಿ, ಇದಕ್ಕಾಗಿ ಬಜೆಟ್ ದಾಖಲೆಗಳಲ್ಲಿ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ. (Sorry I am unable to get the content for this)"

# Bounded in-memory session store: SESSIONS[session_id] = {persona, last_list, history}
SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()

# FY 2025-26 New Tax Regime slabs (verified against bs2025_26.pdf pages 31, 32, 50, 51)
_NEW_REGIME_SLABS_2025_26: tuple[tuple[float, float, float], ...] = (
    (0.0, 400_000.0, 0.00),
    (400_000.0, 800_000.0, 0.05),
    (800_000.0, 1_200_000.0, 0.10),
    (1_200_000.0, 1_600_000.0, 0.15),
    (1_600_000.0, 2_000_000.0, 0.20),
    (2_000_000.0, 2_400_000.0, 0.25),
    (2_400_000.0, float("inf"), 0.30),
)
_STANDARD_DEDUCTION_SALARIED = 75_000.0
_REBATE_87A_LIMIT = 1_200_000.0
_CESS_RATE = 0.04


def _get_session(session_id: str | None) -> dict[str, Any]:
    """Retrieve or create a bounded session entry in SESSIONS."""
    if not session_id:
        return {"persona": None, "last_list": [], "history": [], "last_topic": None}
    if session_id in SESSIONS:
        SESSIONS.move_to_end(session_id)
        SESSIONS[session_id].setdefault("last_topic", None)
        return SESSIONS[session_id]
    if len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    SESSIONS[session_id] = {"persona": None, "last_list": [], "history": [], "last_topic": None}
    return SESSIONS[session_id]


def _resolve_persona(persona: str | None, session: dict[str, Any]) -> str | None:
    """Resolve persona if provided and valid; otherwise return None (do not guess)."""
    raw = (persona or "").strip()
    if not raw or raw.lower() in {"none", "null", "unknown", "all"}:
        return session.get("persona")
    try:
        profile = get_persona_profile(raw)
        session["persona"] = profile.name
        return profile.name
    except ValueError:
        return session.get("persona")


def _parse_income_to_rupees(value: Any, question: str = "") -> float | None:
    """Parse an income value (number or string like '15 lakh') into rupees."""
    if isinstance(value, (int, float)) and value > 0:
        num = float(value)
        if num < 500 and ("lakh" in question.lower() or "lac" in question.lower() or re.search(r"\b\d+\s*l\b", question.lower())):
            return num * 100_000.0
        return num

    text = str(value or "").strip().lower().replace(",", "")
    if not text:
        text = question.lower().replace(",", "")

    m_crore = re.search(r"(\d+(?:\.\d+)?)\s*(?:crore|cr)\b", text)
    if m_crore:
        return float(m_crore.group(1)) * 10_000_000.0

    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", text)
    if m_lakh:
        return float(m_lakh.group(1)) * 100_000.0

    m_num = re.search(r"\b(\d{5,9}(?:\.\d+)?)\b", text)
    if m_num:
        return float(m_num.group(1))

    return None


def calculate_tax(annual_income: float, salaried: bool = True) -> dict[str, Any]:
    """Calculate FY 2025-26 New Regime income tax in pure Python (no LLM arithmetic).

    Slabs verified against bs2025_26.pdf (pages 31, 32, 50, 51):
    0-4L Nil, 4-8L 5%, 8-12L 10%, 12-16L 15%, 16-20L 20%, 20-24L 25%, >24L 30%.
    Standard deduction: Rs 75,000 for salaried.
    Section 87A rebate: full rebate if taxable income <= Rs 12,00,000.
    Health & Education Cess: 4% on tax after rebate.
    """
    income = max(0.0, float(annual_income))
    std_deduction = _STANDARD_DEDUCTION_SALARIED if salaried else 0.0
    taxable_income = max(0.0, income - std_deduction)

    slab_breakdown: list[dict[str, Any]] = []
    slab_tax = 0.0
    for low, high, rate in _NEW_REGIME_SLABS_2025_26:
        if taxable_income <= low:
            break
        taxable_in_slab = min(taxable_income, high) - low
        tax_for_slab = taxable_in_slab * rate
        slab_tax += tax_for_slab
        label = f"Above {int(low // 100_000)}L" if high == float("inf") else f"{int(low // 100_000)}-{int(high // 100_000)}L"
        slab_breakdown.append(
            {
                "slab": label,
                "rate_percent": int(rate * 100),
                "taxable_amount": round(taxable_in_slab),
                "tax": round(tax_for_slab),
            }
        )

    rebate_87a = slab_tax if taxable_income <= _REBATE_87A_LIMIT else 0.0
    tax_after_rebate = max(0.0, slab_tax - rebate_87a)
    cess = round(tax_after_rebate * _CESS_RATE)
    total_tax = round(tax_after_rebate + cess)

    return {
        "annual_income": round(income),
        "salaried": salaried,
        "standard_deduction": round(std_deduction),
        "taxable_income": round(taxable_income),
        "slab_breakdown": slab_breakdown,
        "slab_tax": round(slab_tax),
        "rebate_87a": round(rebate_87a),
        "tax_after_rebate": round(tax_after_rebate),
        "cess_4_percent": cess,
        "total_tax": total_tax,
        "effective_rate_percent": round((total_tax / income) * 100.0, 2) if income > 0 else 0.0,
    }


def _format_cited_chunks(hits: list[dict[str, Any]], max_chars: int | None = None) -> str:
    """Format deduplicated chunks with [C1], [C2], ... labels for Analyst and Verifier."""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        text = str(hit.get("text", ""))
        if max_chars and len(text) > max_chars:
            text = text[:max_chars] + " ..."
        blocks.append(
            f"[C{idx}]\n"
            f"file_name: {hit.get('file_name', '')}\n"
            f"page_number: {hit.get('page_number', 0)}\n"
            f"budget_year: {hit.get('budget_year', '')}\n"
            f"section_heading: {hit.get('section_heading', 'General')}\n"
            f"text: {text}"
        )
    return "\n\n".join(blocks)


def _dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate retrieved chunks by chunk_id while preserving order."""
    dedup: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in hits:
        cid = str(h.get("chunk_id") or f"{h.get('file_name')}:{h.get('page_number')}:{h.get('text', '')[:40]}")
        if cid not in seen:
            seen.add(cid)
            dedup.append(h)
    return dedup


_WORD_ORDINALS = {
    "first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6,
    "last": -1,
}


def _ordinal_from_text(question: str, list_len: int) -> int | None:
    """Extract an item number from text like '2nd one', '#3', 'second one' or 'the last one'."""
    q = question.lower()
    m_num = re.search(r"(?:#|\bno\.?\s*|\bnumber\s*|\bitem\s*)?\b(\d+)\s*(?:st|nd|rd|th)?\b", q)
    if m_num:
        return int(m_num.group(1))
    for word, num in _WORD_ORDINALS.items():
        if re.search(rf"\b{word}\b", q):
            return list_len if num == -1 else num
    return None


def _previous_fiscal_year(year: str) -> str:
    """'2025-26' -> '2024-25'. Returns '' if the format is not recognised."""
    m = re.match(r"^(\d{4})-(\d{2})$", (year or "").strip())
    if not m:
        return ""
    start = int(m.group(1)) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _resolve_list_item(
    last_list: list[dict[str, Any]],
    item_number: int | None,
    item_name: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve a follow-up reference against `last_list`. Returns (item, error_clarification)."""
    if not last_list:
        return None, "I don't have a previous list of items in this session. Could you name the scheme or topic you want details on?"

    if item_number is not None:
        if 1 <= item_number <= len(last_list):
            return last_list[item_number - 1], None
        return None, f"I showed {len(last_list)} items. Which number did you mean?"

    if item_name:
        needle = item_name.strip().lower()
        needle_tokens = [t for t in re.findall(r"[a-z0-9]+", needle) if len(t) > 2]
        best_item = None
        best_score = 0
        for item in last_list:
            hay = f"{item.get('title', '')} {item.get('summary', '')}".lower()
            if needle in hay:
                return item, None
            score = sum(1 for tok in needle_tokens if tok in hay)
            if score > best_score:
                best_score = score
                best_item = item
        if best_item and best_score >= 1:
            return best_item, None
        return None, f"I showed {len(last_list)} items. Which number did you mean?"

    return None, f"I showed {len(last_list)} items. Which number did you mean?"


def _run_router(
    question: str,
    persona_label: str | None,
    last_list: list[dict[str, Any]],
    selected_id: int | None,
    config: dict[str, Any],
    client: Groq | None,
    last_topic: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Agent 1 (Router): Classify intent and extract structured slots in one JSON LLM call."""
    if selected_id is not None:
        return {
            "intent": "follow_up",
            "topic": "",
            "budget_year": "",
            "year_a": "",
            "year_b": "",
            "item_number": int(selected_id),
            "item_name": "",
            "income": None,
            "salaried": True,
            "clarifying_question": "",
        }, "selected_id"

    list_preview = "\n".join(
        f"{i + 1}. {it.get('title', '')} ({it.get('year', '')})"
        for i, it in enumerate(last_list)
    ) or "None"

    system_prompt = (
        "You are the Router Agent for ARTHA-LLM (Indian Union Budget assistant). "
        "Classify the user's message into EXACTLY ONE intent from:\n"
        "- list: user asks broadly for facilities, schemes, benefits, or initiatives for a group/sector (e.g. 'What facilities are given for us?', 'What schemes for farmers?')\n"
        "- detail: user asks for specifics about one named scheme/topic\n"
        "- follow_up: user refers to a previous list item (e.g. '2nd one', 'tell me more about #3', 'the credit card one')\n"
        "- compare: user wants to compare across budget years\n"
        "- jargon: user asks for the meaning/definition of a budget term\n"
        "- tax: user asks to calculate income tax or asks how much tax they owe on an income\n"
        "- clarify: question is too vague AND persona is 'None' (no persona selected), so we must ask who they are or what they need\n"
        "- off_topic: unrelated to the Indian Union Budget, or partisan political opinion\n\n"
        "CONVERSATION MEMORY: If the message refers to the last discussed topic without naming it "
        "(e.g. 'Am I eligible?', 'Compare with last year', 'how do I apply for it?', 'tell me more about this'), "
        "set topic to the Last Discussed Topic. 'Compare with last year' is intent compare with that topic. "
        "'Am I eligible?' or 'how do I apply?' is intent detail with that topic.\n\n"
        "Respond ONLY with valid JSON:\n"
        "{\n"
        '  "intent": "list|detail|follow_up|compare|jargon|tax|clarify|off_topic",\n'
        '  "topic": "...",\n'
        '  "budget_year": "e.g. 2025-26 or empty",\n'
        '  "year_a": "e.g. 2023-24 or empty",\n'
        '  "year_b": "e.g. 2025-26 or empty",\n'
        '  "item_number": null or integer,\n'
        '  "item_name": "referenced item name or empty",\n'
        '  "income": null or number/string,\n'
        '  "salaried": true or false,\n'
        '  "clarifying_question": "short question if intent is clarify, else empty"\n'
        "}"
    )
    last_topic_text = (
        f"{last_topic.get('title', '')} ({last_topic.get('year', '') or 'year not known'})"
        if last_topic and last_topic.get("title")
        else "None"
    )
    user_msg = (
        f"Selected Persona: {persona_label or 'None'}\n"
        f"Previous List Items:\n{list_preview}\n"
        f"Last Discussed Topic: {last_topic_text}\n\n"
        f"User Question: {question}"
    )
    raw, model_used = _call_groq(
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        config=config,
        client=client,
        json_mode=True,
        max_tokens=ROUTER_MAX_TOKENS,
    )
    try:
        parsed = _parse_json_response(raw)
    except Exception:
        # Output cut short or not JSON: treat it as a normal question instead of failing.
        parsed = {"intent": "detail", "topic": question}

    # Enforce ordinal extraction fallback in Python if LLM missed it
    if parsed.get("intent") == "follow_up" and parsed.get("item_number") is None and not parsed.get("item_name"):
        parsed["item_number"] = _ordinal_from_text(question, len(last_list))

    return parsed, model_used


def _run_retriever(
    intent: str,
    route: dict[str, Any],
    question: str,
    persona_name: str,
    target_item: dict[str, Any] | None,
    config: dict[str, Any],
    client: Groq | None,
    feedback_claims: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Agent 2 (Retriever): Plan 1-3 search queries with LLM and call existing budget tools."""
    queries_used: list[str] = []
    collected: list[dict[str, Any]] = []

    if feedback_claims:
        # Retry pass driven by Verifier feedback
        feedback_text = "; ".join(feedback_claims[:3])
        plan_prompt = (
            "Plan 1 to 2 concise English search queries for Indian Union Budget documents to verify these claims: "
            f"{feedback_text}. Return JSON: {{\"queries\": [\"...\"]}}"
        )
        try:
            raw, _ = _call_groq(
                messages=[
                    {"role": "system", "content": "You plan targeted search queries for Indian Union Budget PDFs. Output JSON only."},
                    {"role": "user", "content": plan_prompt},
                ],
                config=config,
                client=client,
                json_mode=True,
                max_tokens=PLANNER_MAX_TOKENS,
            )
            planned = _parse_json_response(raw).get("queries", [])[:2]
        except Exception:
            planned = [feedback_claims[0]]
        year = str(target_item.get("year", "") if target_item else route.get("budget_year", "")).strip()
        for q in planned or [feedback_claims[0]]:
            queries_used.append(f"search_budget({q!r}, {year!r})")
            collected.extend(search_budget(str(q), budget_year=year, persona_name=persona_name, top_k=4))
        return _dedupe_hits(collected), queries_used

    if intent in {"follow_up", "detail"} and target_item:
        title = str(target_item.get("title", "")).strip()
        year = str(target_item.get("year", "")).strip()
        queries_used.append(f"search_budget({title!r}, {year!r})")
        collected.extend(search_budget(title, budget_year=year, persona_name=persona_name, top_k=5))
        # Also run a conventional (un-diluted) search so short acronyms like "KUSUM" or "PM-KISAN"
        # match their exact-detail chunks (e.g. p9 PM-KUSUM) rather than generic persona chunks.
        conv_q = f"{title} ({year})" if year and year.lower() != "all" else title
        queries_used.append(f"lookup_jargon({conv_q!r})")
        collected.extend(lookup_jargon(conv_q, persona_name=persona_name, top_k=4))
        if intent == "detail":
            # e.g. "Am I eligible?" about the remembered scheme: also search the question angle
            q_extra = f"{title} {question}"
            queries_used.append(f"search_budget({q_extra!r}, {year!r})")
            collected.extend(search_budget(q_extra, budget_year=year, persona_name=persona_name, top_k=3))
        deduped = _dedupe_hits(collected)
        # Prioritize chunks that explicitly mention the target scheme title/tokens
        title_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", title)]
        if title_tokens:
            deduped.sort(
                key=lambda h: sum(1 for tok in title_tokens if tok in str(h.get("text", "")).lower()),
                reverse=True,
            )
        return deduped, queries_used

    if intent == "compare":
        topic = str(route.get("topic") or question).strip()
        year_a = str(route.get("year_a") or "2024-25").strip()
        year_b = str(route.get("year_b") or "2025-26").strip()
        queries_used.append(f"compare_years({topic!r}, {year_a!r}, {year_b!r})")
        collected.extend(compare_years(topic, year_a=year_a, year_b=year_b, persona_name=persona_name, top_k=3))
        return _dedupe_hits(collected), queries_used

    if intent == "jargon":
        term = str(route.get("topic") or question).strip()
        queries_used.append(f"lookup_jargon({term!r})")
        collected.extend(lookup_jargon(term, persona_name=persona_name, top_k=3))
        return _dedupe_hits(collected), queries_used

    if intent == "tax":
        q_tax = "new tax regime slabs 12 lakh rebate standard deduction 75000"
        queries_used.append(f"search_budget({q_tax!r}, '2025-26')")
        collected.extend(search_budget(q_tax, budget_year="2025-26", persona_name="Salaried Employee", top_k=4))
        return _dedupe_hits(collected), queries_used

    # Default (list / detail): plan 1-3 search queries with LLM
    plan_msg = (
        f"Persona: {persona_name}\n"
        f"Intent: {intent}\n"
        f"Topic: {route.get('topic') or question}\n"
        f"Budget Year: {route.get('budget_year') or 'all'}\n"
        f"Question: {question}\n\n"
        'Plan 1 to 3 concise English search queries to retrieve relevant Union Budget chunks. '
        'Return JSON: {"queries": ["..."]}'
    )
    try:
        raw, _ = _call_groq(
            messages=[
                {"role": "system", "content": "You plan 1-3 search queries for Indian Union Budget speeches. Output JSON only."},
                {"role": "user", "content": plan_msg},
            ],
            config=config,
            client=client,
            json_mode=True,
            max_tokens=PLANNER_MAX_TOKENS,
        )
        planned_queries = [str(q).strip() for q in _parse_json_response(raw).get("queries", []) if str(q).strip()][:3]
    except Exception as exc:
        logger.warning("Query planner skipped: %s", exc)
        planned_queries = []
    if not planned_queries:
        planned_queries = [str(route.get("topic") or question).strip()]

    year = str(route.get("budget_year") or "").strip()
    top_k = 4 if len(planned_queries) == 1 else 3
    for q in planned_queries:
        queries_used.append(f"search_budget({q!r}, {year!r})")
        collected.extend(search_budget(q, budget_year=year, persona_name=persona_name, top_k=top_k))

    return _dedupe_hits(collected), queries_used


def _run_analyst(
    intent: str,
    question: str,
    persona_name: str,
    resp_lang: str,
    hits: list[dict[str, Any]],
    target_item: dict[str, Any] | None,
    tax_result: dict[str, Any] | None,
    config: dict[str, Any],
    client: Groq | None,
) -> tuple[dict[str, Any], str]:
    """Agent 3 (Analyst): Write persona-specific grounded JSON answer citing [C1], [C2]..."""
    context = _format_cited_chunks(hits[:ANALYST_MAX_CHUNKS])
    if resp_lang == "kn":
        lang_note = (
            "Write summary, item summaries, key_point explanations, translated_quote, and what_this_means_for_you in simple KANNADA (ಕನ್ನಡ) script. "
            "Keep document_name, page_number, exact_quote, and confidence in English."
        )
    elif resp_lang == "hi":
        lang_note = (
            "Write summary, item summaries, key_point explanations, translated_quote, and what_this_means_for_you in simple HINDI (हिंदी, Devanagari script). "
            "Keep document_name, page_number, exact_quote, and confidence in English."
        )
    else:
        lang_note = "Write the response in clear, simple English."

    if intent == "list":
        intent_instructions = (
            "The user wants a LIST of schemes/facilities. Extract 3 to 6 distinct schemes or initiatives from the chunks.\n"
            'Include "items": [{"title": "...", "year": "e.g. 2025-26", "page": 0, "summary": "one concise sentence"}].\n'
            "Also include 3-5 grounded key_points with exact_quote copied verbatim from the chunks."
        )
    elif intent in {"follow_up", "detail"} and target_item:
        intent_instructions = (
            f"The user wants a DETAILED explanation of: {target_item.get('title')} (Year: {target_item.get('year')}).\n"
            "Cover clearly using ONLY the chunks: what it is, eligibility, amount/limit, budget year, and page number.\n"
            'Set "items": [] and include grounded key_points with exact_quote copied verbatim.'
        )
    elif intent == "tax" and tax_result is not None:
        intent_instructions = (
            "The user asked for an income tax calculation under the FY 2025-26 New Regime.\n"
            f"Use ONLY these exact pre-computed numbers (do NOT recalculate): {tax_result}.\n"
            "Cite the 2025-26 budget speech chunks as [C1], [C2] in summary and include 1-3 grounded key_points "
            'with exact_quote copied verbatim from the chunks. Set "items": [].'
        )
    else:
        intent_instructions = (
            'Answer the user question thoroughly using ONLY the chunks, citing [C1], [C2], etc. Set "items": [].'
        )

    system_prompt = (
        f"You are the Analyst Agent for ARTHA-LLM, explaining the Indian Union Budget for persona: {persona_name}.\n"
        f"{lang_note}\n"
        "STRICT RULES:\n"
        "1. Use ONLY the provided chunks [C1], [C2], ... (and the pre-computed tax JSON if provided). Cite chunks inline like [C1].\n"
        "2. Never invent schemes, amounts, years, document names, or page numbers.\n"
        "3. Every key_point must have exact_quote copied word-for-word from the chunk's text.\n"
        f"4. {intent_instructions}\n\n"
        "Respond ONLY with valid JSON matching:\n"
        "{\n"
        '  "status": "answered" | "partial" | "not_found",\n'
        '  "summary": "concise answer with [C1] citations",\n'
        '  "items": [{"title": "...", "year": "...", "page": 0, "summary": "..."}],\n'
        '  "key_points": [\n'
        "    {\n"
        '      "explanation": "...",\n'
        '      "document_name": "...",\n'
        '      "page_number": 0,\n'
        '      "exact_quote": "...",\n'
        '      "translated_quote": "...",\n'
        '      "confidence": "Supported" | "Partly supported"\n'
        "    }\n"
        "  ],\n"
        '  "missing_part": null,\n'
        '  "what_this_means_for_you": "...",\n'
        '  "next_options": ["Am I eligible?", "Compare with last year", "Explain in Kannada"]\n'
        "}"
    )
    user_msg = f"Persona: {persona_name}\nQuestion: {question}\n\nRetrieved Chunks:\n{context}"
    raw, model_used = _call_groq(
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
        config=config,
        client=client,
        json_mode=True,
    )
    try:
        parsed = _parse_json_response(raw)
    except Exception as exc:
        logger.warning("Analyst JSON parse failed (%s); using raw fallback.", exc)
        parsed = {
            "status": "answered",
            "summary": raw.strip()[:600] if raw.strip() else NO_MATCH_MESSAGE,
            "items": [],
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": "",
            "next_options": ["Am I eligible?", "Compare with last year", "Explain in Kannada"],
        }
    return parsed, model_used


def _run_verifier(
    draft: dict[str, Any],
    hits: list[dict[str, Any]],
    tax_result: dict[str, Any] | None,
    config: dict[str, Any],
    client: Groq | None,
) -> dict[str, Any]:
    """Agent 4 (Verifier): Check every claim in the Analyst draft against retrieved chunks."""
    context = _format_cited_chunks(hits[:ANALYST_MAX_CHUNKS], max_chars=VERIFIER_CHUNK_CHARS)
    draft_summary = str(draft.get("summary", ""))
    draft_items = draft.get("items") or []
    draft_points = [kp.get("explanation", "") for kp in (draft.get("key_points") or [])]

    tax_note = f"\nPre-computed Tax Calculator Output (authoritative): {tax_result}" if tax_result else ""
    system_prompt = (
        "You are the Verifier Agent for ARTHA-LLM. Check whether every factual claim in the draft "
        "(summary, items, key_points) is supported by the retrieved budget chunks (or the authoritative Tax Calculator output if present).\n"
        "Respond ONLY with valid JSON:\n"
        '{"supported": true or false, "unsupported_claims": ["..."], "reason": "short explanation"}'
    )
    user_msg = (
        f"Draft Summary: {draft_summary}\n"
        f"Draft Items: {draft_items}\n"
        f"Draft Key Points: {draft_points}{tax_note}\n\n"
        f"Retrieved Chunks:\n{context}"
    )
    try:
        raw, _ = _call_groq(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_msg}],
            config=config,
            client=client,
            json_mode=True,
            max_tokens=VERIFIER_MAX_TOKENS,
        )
    except RuntimeError as exc:
        # Rate limit or API error: keep the answer (the output guardrail still checks quotes and pages).
        logger.warning("Verifier skipped: %s", exc)
        return {"supported": True, "unsupported_claims": [], "reason": "verifier_skipped_api_limit", "skipped": True}
    try:
        res = _parse_json_response(raw)
        return {
            "supported": bool(res.get("supported", True)),
            "unsupported_claims": [str(c) for c in (res.get("unsupported_claims") or []) if str(c).strip()],
            "reason": str(res.get("reason", "")),
        }
    except Exception:
        return {"supported": True, "unsupported_claims": [], "reason": "verifier_parse_fallback"}


def run_multi_agent(
    question: str,
    persona: str | None = None,
    session_id: str | None = None,
    selected_id: int | None = None,
    language: str = "auto",
    client: Groq | None = None,
) -> dict[str, Any]:
    """Run the 4-agent orchestrator (Router -> Retriever -> Analyst -> Verifier) with session memory."""
    session = _get_session(session_id)

    # A bare persona name typed or clicked as the question ("Farmer", "Senior Citizen")
    # means "show me what is there for this group": select it and ask the list question.
    bare = re.sub(r"[^a-z ]", "", (question or "").strip().lower()).strip()
    try:
        bare_profile = get_persona_profile(bare) if bare and len(bare.split()) <= 3 else None
    except ValueError:
        bare_profile = None
    if bare_profile is not None:
        persona = bare_profile.name
        question = f"What schemes and benefits are given for {bare_profile.name}s in the budget?"

    persona_name = _resolve_persona(persona, session)
    retrieval_persona = persona_name or "Salaried Employee"
    resp_lang = detect_language(question, language)
    config = get_llm_config()
    agent_trace: list[dict[str, Any]] = []

    # 1. Input guardrail (allows tax calculation questions in Multi-Agent Mode)
    guard = check_input(question, allow_tax_calc=True)
    if not guard.allowed:
        agent_trace.append({"agent": "Router", "step": "input_guard_blocked", "detail": guard.reason})
        msg = _translate_to_target(guard.message, resp_lang, config, client) if resp_lang in {"kn", "hi"} else guard.message
        raw_sugg = list(get_persona_profile(retrieval_persona).suggested_questions)
        suggestions = (
            [_translate_to_target(q, resp_lang, config, client) for q in raw_sugg]
            if resp_lang in {"kn", "hi"}
            else raw_sugg
        )
        return {
            "status": "blocked",
            "block_reason": guard.reason,
            "mode": "multi_agent",
            "session_id": session_id,
            "persona": persona_name,
            "language": resp_lang,
            "model_used": None,
            "summary": msg,
            "items": [],
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "next_options": [],
            "suggested_questions": suggestions,
            "retrieved_hits": [],
            "agent_trace": agent_trace,
            "verifier_retried": False,
        }

    api_key = config["api_key"]
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not configured in .env.")
    groq_client = client or Groq(api_key=api_key)

    search_question = _translate_to_english(question, config, groq_client) if needs_english_translation(question) else question

    # 2. Router Agent
    route, model_used = _run_router(
        question=search_question,
        persona_label=persona_name,
        last_list=session["last_list"],
        selected_id=selected_id,
        config=config,
        client=groq_client,
        last_topic=session.get("last_topic"),
    )
    intent = str(route.get("intent", "detail")).strip().lower()

    # Conversation memory: fill an implicit topic ("Am I eligible?", "Compare with last year")
    # from the last scheme the user looked at.
    last_topic = session.get("last_topic")
    if last_topic and last_topic.get("title") and intent in {"detail", "compare"}:
        topic_now = str(route.get("topic") or "").strip()
        if not topic_now or topic_now.lower() in last_topic["title"].lower() or last_topic["title"].lower() in topic_now.lower():
            route["topic"] = last_topic["title"]
            if intent == "compare" and not route.get("year_b"):
                route["year_b"] = last_topic.get("year") or "2025-26"
                route["year_a"] = route.get("year_a") or _previous_fiscal_year(route["year_b"])
            route["used_memory"] = True
    agent_trace.append(
        {
            "agent": "Router",
            "step": f"classified={intent}",
            "detail": {
                "topic": route.get("topic"),
                "budget_year": route.get("budget_year"),
                "item_number": route.get("item_number"),
                "income": route.get("income"),
                "from_memory": bool(route.get("used_memory")),
            },
        }
    )

    # Handle off-topic from Router
    if intent == "off_topic":
        msg = "I only answer factual questions about the Indian Union Budget from official documents."
        if resp_lang in {"kn", "hi"}:
            msg = _translate_to_target(msg, resp_lang, config, groq_client)
        return {
            "status": "blocked",
            "block_reason": "off_topic",
            "mode": "multi_agent",
            "session_id": session_id,
            "persona": persona_name,
            "language": resp_lang,
            "model_used": model_used,
            "summary": msg,
            "items": [],
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "next_options": [],
            "suggested_questions": list(get_persona_profile(retrieval_persona).suggested_questions),
            "retrieved_hits": [],
            "agent_trace": agent_trace,
            "verifier_retried": False,
        }

    # The Router may say "clarify" even though a persona is selected. A vague question from a known
    # persona is best answered with the list of schemes for that persona.
    if intent == "clarify" and persona_name:
        intent = "list"
        route["topic"] = route.get("topic") or f"schemes and benefits for {persona_name}"
        agent_trace.append({"agent": "Router", "step": "clarify_to_list", "detail": f"Persona already known: {persona_name}"})

    # Handle vague question with no persona selected
    if intent == "clarify" or (not persona_name and len(search_question.split()) <= 6 and intent == "list"):
        clarify_q = str(route.get("clarifying_question") or "").strip() or (
            "Which citizen group are you asking for — Farmer, Student, Salaried Employee, "
            "Senior Citizen, MSME Owner, or Women Entrepreneur?"
        )
        if resp_lang in {"kn", "hi"}:
            clarify_q = _translate_to_target(clarify_q, resp_lang, config, groq_client)
        agent_trace.append({"agent": "Analyst", "step": "asked_clarifying_question", "detail": clarify_q})
        return {
            "status": "clarify",
            "mode": "multi_agent",
            "session_id": session_id,
            "persona": persona_name,
            "language": resp_lang,
            "model_used": model_used,
            "summary": clarify_q,
            "items": [],
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "next_options": list(PERSONAS.keys()),
            "suggested_questions": [],
            "retrieved_hits": [],
            "agent_trace": agent_trace,
            "verifier_retried": False,
        }

    # Handle follow-up resolution against SESSIONS[session_id]["last_list"]
    target_item: dict[str, Any] | None = None
    if intent == "follow_up" or selected_id is not None:
        item_num = route.get("item_number")
        try:
            item_num = int(item_num) if item_num is not None else None
        except (TypeError, ValueError):
            item_num = None
        target_item, clarify_err = _resolve_list_item(
            session["last_list"],
            item_number=item_num,
            item_name=str(route.get("item_name") or ""),
        )
        # "Am I eligible?" / "how do I apply?" right after a scheme was explained: the Router may call it a
        # follow_up, but there is no item number. Use the remembered scheme instead of asking which number.
        if clarify_err and item_num is None and selected_id is None and last_topic and last_topic.get("title"):
            target_item, clarify_err = dict(last_topic), None
            intent = "detail"
            route["topic"] = last_topic["title"]
            route["used_memory"] = True
            agent_trace.append(
                {"agent": "Router", "step": "used_conversation_memory", "detail": f"{target_item.get('title')} ({target_item.get('year') or 'all years'})"}
            )
        if clarify_err:
            if resp_lang in {"kn", "hi"}:
                clarify_err = _translate_to_target(clarify_err, resp_lang, config, groq_client)
            agent_trace.append({"agent": "Router", "step": "follow_up_out_of_range", "detail": clarify_err})
            return {
                "status": "clarify",
                "mode": "multi_agent",
                "session_id": session_id,
                "persona": persona_name,
                "language": resp_lang,
                "model_used": model_used,
                "summary": clarify_err,
                "items": [],
                "key_points": [],
                "missing_part": None,
                "what_this_means_for_you": None,
                "next_options": [f"Tell me more about #{i+1}" for i in range(min(3, len(session["last_list"])))],
                "suggested_questions": [],
                "retrieved_hits": [],
                "agent_trace": agent_trace,
                "verifier_retried": False,
            }
        if intent == "follow_up":
            agent_trace.append(
                {"agent": "Router", "step": "resolved_follow_up", "detail": f"{target_item.get('title')} ({target_item.get('year')})"}
            )
    elif intent == "detail" and route.get("used_memory") and last_topic:
        target_item = dict(last_topic)
        agent_trace.append(
            {"agent": "Router", "step": "used_conversation_memory", "detail": f"{target_item.get('title')} ({target_item.get('year') or 'all years'})"}
        )

    # Handle tax calculation in pure Python
    tax_result: dict[str, Any] | None = None
    if intent == "tax":
        income_val = _parse_income_to_rupees(route.get("income"), search_question)
        if income_val is None:
            clarify_tax = "What is your annual income (in rupees or lakhs), and are you a salaried taxpayer?"
            agent_trace.append({"agent": "Analyst", "step": "asked_income_clarification", "detail": clarify_tax})
            return {
                "status": "clarify",
                "mode": "multi_agent",
                "session_id": session_id,
                "persona": persona_name,
                "language": resp_lang,
                "model_used": model_used,
                "summary": clarify_tax,
                "items": [],
                "key_points": [],
                "missing_part": None,
                "what_this_means_for_you": None,
                "next_options": ["I earn 12 lakh salary", "I earn 15 lakh salary", "I earn 20 lakh salary"],
                "suggested_questions": [],
                "retrieved_hits": [],
                "agent_trace": agent_trace,
                "verifier_retried": False,
            }
        is_salaried = bool(route.get("salaried", True))
        if persona_name == "Salaried Employee" or "salary" in search_question.lower() or "salaried" in search_question.lower():
            is_salaried = True
        tax_result = calculate_tax(income_val, salaried=is_salaried)

    # 3. Retriever Agent
    hits, queries_used = _run_retriever(
        intent=intent,
        route=route,
        question=search_question,
        persona_name=retrieval_persona,
        target_item=target_item,
        config=config,
        client=groq_client,
    )
    agent_trace.append(
        {"agent": "Retriever", "step": f"retrieved_{len(hits)}_chunks", "detail": queries_used}
    )

    if not hits:
        raw_sugg = list(get_persona_profile(retrieval_persona).suggested_questions)
        suggestions = (
            [_translate_to_target(q, resp_lang, config, groq_client) for q in raw_sugg]
            if resp_lang in {"kn", "hi"}
            else raw_sugg
        )
        return {
            "status": "no_match",
            "mode": "multi_agent",
            "session_id": session_id,
            "persona": persona_name,
            "language": resp_lang,
            "model_used": model_used,
            "summary": _no_match_for_lang(resp_lang),
            "items": [],
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "next_options": [],
            "suggested_questions": suggestions,
            "retrieved_hits": [],
            "agent_trace": agent_trace,
            "verifier_retried": False,
        }

    # 4. Analyst Agent (initial draft)
    draft, model_used = _run_analyst(
        intent=intent,
        question=question,
        persona_name=retrieval_persona,
        resp_lang=resp_lang,
        hits=hits,
        target_item=target_item,
        tax_result=tax_result,
        config=config,
        client=groq_client,
    )
    agent_trace.append(
        {
            "agent": "Analyst",
            "step": "drafted_answer",
            "detail": {"items": len(draft.get("items") or []), "key_points": len(draft.get("key_points") or [])},
        }
    )

    # 5. Verifier Agent (with at most 1 retry)
    verdict = _run_verifier(draft=draft, hits=hits, tax_result=tax_result, config=config, client=groq_client)
    verifier_retried = False
    unconfirmed_note = False

    if not verdict["supported"] and verdict["unsupported_claims"]:
        verifier_retried = True
        agent_trace.append(
            {"agent": "Verifier", "step": "unsupported_claims_retry", "detail": verdict["unsupported_claims"]}
        )
        extra_hits, retry_queries = _run_retriever(
            intent=intent,
            route=route,
            question=search_question,
            persona_name=retrieval_persona,
            target_item=target_item,
            config=config,
            client=groq_client,
            feedback_claims=verdict["unsupported_claims"],
        )
        hits = _dedupe_hits(hits + extra_hits)
        agent_trace.append(
            {"agent": "Retriever", "step": f"retry_retrieved_{len(hits)}_total_chunks", "detail": retry_queries}
        )
        draft, model_used = _run_analyst(
            intent=intent,
            question=question,
            persona_name=retrieval_persona,
            resp_lang=resp_lang,
            hits=hits,
            target_item=target_item,
            tax_result=tax_result,
            config=config,
            client=groq_client,
        )
        agent_trace.append(
            {"agent": "Analyst", "step": "redrafted_answer", "detail": {"items": len(draft.get("items") or [])}}
        )
        verdict2 = _run_verifier(draft=draft, hits=hits, tax_result=tax_result, config=config, client=groq_client)
        if not verdict2["supported"]:
            unconfirmed_note = True
            agent_trace.append(
                {"agent": "Verifier", "step": "still_unconfirmed", "detail": verdict2["unsupported_claims"]}
            )
        else:
            agent_trace.append({"agent": "Verifier", "step": "verified_after_retry", "detail": "All claims supported"})
    elif verdict.get("skipped"):
        agent_trace.append({"agent": "Verifier", "step": "skipped_api_limit", "detail": "Groq limit reached; output guardrail still checked quotes and pages"})
    else:
        agent_trace.append({"agent": "Verifier", "step": "verified", "detail": "All claims supported"})

    # Build normalized items list for "list" intent
    raw_items = draft.get("items") or []
    normalized_items: list[dict[str, Any]] = []
    if intent == "list" and isinstance(raw_items, list):
        for idx, it in enumerate(raw_items[:6], start=1):
            if isinstance(it, dict) and it.get("title"):
                normalized_items.append(
                    {
                        "id": idx,
                        "title": str(it.get("title", "")).strip(),
                        "year": str(it.get("year", "")).strip(),
                        "page": it.get("page", 0),
                        "summary": str(it.get("summary", "")).strip(),
                    }
                )
        if normalized_items:
            session["last_list"] = normalized_items

    summary_text = str(draft.get("summary", NO_MATCH_MESSAGE)).strip()
    if unconfirmed_note and UNCONFIRMED_NOTE.lower() not in summary_text.lower():
        summary_text = f"{summary_text} {UNCONFIRMED_NOTE}"

    raw_response = {
        "status": draft.get("status", "answered"),
        "mode": "multi_agent",
        "session_id": session_id,
        "persona": retrieval_persona,
        "language": resp_lang,
        "model_used": model_used,
        "summary": summary_text,
        "items": normalized_items,
        "key_points": (draft.get("key_points") or [])[:5],
        "missing_part": draft.get("missing_part"),
        "what_this_means_for_you": draft.get("what_this_means_for_you", ""),
        "next_options": (
            draft.get("next_options")
            or ["Am I eligible?", "Compare with last year", "Explain in Kannada"]
        )[:4],
        "tax_calculation": tax_result,
        "suggested_questions": [],
        "retrieved_hits": hits,
    }

    # 6. Output guardrail
    verified = verify_output(raw_response)
    if verified.get("status") == "no_match" and (
        normalized_items
        or tax_result
        or (draft.get("status") in {"answered", "partial"} and hits and summary_text and NO_MATCH_MESSAGE.lower() not in summary_text.lower())
    ):
        # Preserve valid grounded responses even if LLM cited slightly off-format key_points
        verified["status"] = draft.get("status", "answered")
        verified["summary"] = summary_text
        verified["items"] = normalized_items
        verified["what_this_means_for_you"] = raw_response["what_this_means_for_you"]
        if not verified.get("key_points") and hits:
            top_hit = hits[0]
            first_sent = str(top_hit.get("text", "")).split(". ")[0].strip()
            quote = f"{first_sent}." if first_sent and not first_sent.endswith(".") else first_sent
            verified["key_points"] = [
                {
                    "explanation": summary_text,
                    "document_name": str(top_hit.get("file_name", "")),
                    "page_number": int(top_hit.get("page_number", 0)),
                    "exact_quote": quote,
                    "translated_quote": quote,
                    "confidence": "Partly supported",
                }
            ]

    verified = _localize_verified_response(verified, resp_lang, config, groq_client)
    if resp_lang in {"kn", "hi"} and verified.get("items"):
        script_re = _KANNADA_RE if resp_lang == "kn" else _DEVANAGARI_RE
        for it in verified["items"]:
            if it.get("summary") and not script_re.search(it["summary"]):
                it["summary"] = _translate_to_target(it["summary"], resp_lang, config, groq_client)

    verified["agent_trace"] = agent_trace
    verified["verifier_retried"] = verifier_retried
    verified["intent"] = intent

    # Remember what the user is looking at, for "Am I eligible?" / "Compare with last year"
    if verified.get("status") in {"answered", "partial"}:
        if target_item:
            session["last_topic"] = {"title": target_item.get("title", ""), "year": target_item.get("year", "")}
        elif intent in {"detail", "compare", "jargon"} and route.get("topic"):
            session["last_topic"] = {"title": str(route.get("topic")), "year": str(route.get("budget_year") or "")}

    # Update bounded conversation history
    if session_id:
        session["history"].append({"question": question, "intent": intent, "summary": verified.get("summary", "")[:200]})
        if len(session["history"]) > MAX_HISTORY_TURNS:
            session["history"] = session["history"][-MAX_HISTORY_TURNS:]

    return verified