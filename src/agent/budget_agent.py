"""Lightweight Tool-Calling Budget Research Agent for ARTHA-LLM (zero extra frameworks)."""

from __future__ import annotations

import json
import logging
from typing import Any

from groq import Groq

from src.generation.llm_client import (
    _KANNADA_RE,
    _ROMAN_KANNADA_RE,
    _parse_json_response,
    _translate_to_english,
    _translate_to_kannada,
    detect_language,
    get_llm_config,
)
from src.generation.prompts import build_system_prompt, format_chunks_context
from src.guardrails.input_guard import check_input
from src.guardrails.output_guard import verify_output
from src.retrieval.personas import get_persona_profile
from src.retrieval.retriever import NO_MATCH_MESSAGE, retrieve

logger = logging.getLogger(__name__)

NO_MATCH_MESSAGE_KN = "ಕ್ಷಮಿಸಿ, ಇದಕ್ಕಾಗಿ ಬಜೆಟ್ ದಾಖಲೆಗಳಲ್ಲಿ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ. (Sorry I am unable to get the content for this)"
MAX_AGENT_TURNS = 3

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_budget",
            "description": "Search official Union Budget PDFs in ChromaDB for a query and optional fiscal year (e.g. '2025-26', '2024-25', '2023-24').",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "English search query for budget documents."},
                    "budget_year": {"type": "string", "description": "Optional fiscal year like '2025-26' or 'all'."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_years",
            "description": "Compare a Union Budget topic across two fiscal years (e.g. '2023-24' and '2025-26').",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Topic or scheme to compare."},
                    "year_a": {"type": "string", "description": "First fiscal year, e.g. '2023-24'."},
                    "year_b": {"type": "string", "description": "Second fiscal year, e.g. '2025-26'."},
                },
                "required": ["topic", "year_a", "year_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_jargon",
            "description": "Look up a Union Budget technical term or scheme acronym in official PDFs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "description": "Budget term or acronym (e.g. 'KCC', 'Modified Interest Subvention')."},
                },
                "required": ["term"],
            },
        },
    },
]


def search_budget(
    query: str,
    budget_year: str = "",
    persona_name: str = "Farmer",
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Search official Union Budget PDFs in ChromaDB for a query and optional fiscal year."""
    q = query.strip()
    year = budget_year.strip()
    effective_q = f"{q} ({year})" if year and year.lower() != "all" and year not in q else q
    res = retrieve(query=effective_q, persona=persona_name, mode="persona_aware", top_k=top_k)
    if res.get("status") == "matched":
        return res.get("hits", [])
    # Fallback to conventional search with slightly relaxed threshold so valid queries don't miss
    res_conv = retrieve(query=effective_q, persona=persona_name, mode="conventional", top_k=top_k, min_similarity=0.58)
    if res_conv.get("status") == "matched":
        return res_conv.get("hits", [])
    # If a specific year filter yielded nothing, retry across all years
    if year and year.lower() != "all":
        res_all = retrieve(query=q, persona=persona_name, mode="conventional", top_k=top_k, min_similarity=0.58)
        if res_all.get("status") == "matched":
            return res_all.get("hits", [])
    return []


def compare_years(
    topic: str,
    year_a: str = "2023-24",
    year_b: str = "2025-26",
    persona_name: str = "Farmer",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Compare a Union Budget topic across two fiscal years."""
    t = topic.strip()
    ya = year_a.strip() or "2023-24"
    yb = year_b.strip() or "2025-26"
    res_a = retrieve(query=f"{t} ({ya})", persona=persona_name, mode="persona_aware", top_k=top_k)
    res_b = retrieve(query=f"{t} ({yb})", persona=persona_name, mode="persona_aware", top_k=top_k)
    hits_a = res_a.get("hits", []) if res_a.get("status") == "matched" else []
    hits_b = res_b.get("hits", []) if res_b.get("status") == "matched" else []
    return hits_a + hits_b


def lookup_jargon(
    term: str,
    persona_name: str = "Salaried Employee",
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Look up a Union Budget technical term or scheme acronym in official PDFs."""
    res = retrieve(query=term.strip(), persona=persona_name, mode="conventional", top_k=top_k, min_similarity=0.60)
    return res.get("hits", []) if res.get("status") == "matched" else []


def _execute_tool(
    name: str,
    args: dict[str, Any],
    persona_name: str,
    collected_hits: list[dict[str, Any]],
) -> str:
    """Execute one agent retrieval tool and accumulate verified chunks."""
    if name == "search_budget":
        hits = search_budget(
            query=str(args.get("query", "")),
            budget_year=str(args.get("budget_year", "")),
            persona_name=persona_name,
        )
        collected_hits.extend(hits)
        return format_chunks_context(hits) if hits else "No matching chunks found."

    if name == "compare_years":
        year_a = str(args.get("year_a", "2023-24")).strip()
        year_b = str(args.get("year_b", "2025-26")).strip()
        combined = compare_years(
            topic=str(args.get("topic", "")),
            year_a=year_a,
            year_b=year_b,
            persona_name=persona_name,
        )
        collected_hits.extend(combined)
        return format_chunks_context(combined) if combined else f"No matching chunks found for {year_a} or {year_b}."

    if name == "lookup_jargon":
        term = str(args.get("term", "")).strip()
        hits = lookup_jargon(term=term, persona_name=persona_name)
        collected_hits.extend(hits)
        return format_chunks_context(hits) if hits else f"No definition found for '{term}'."

    return f"Unknown tool: {name}"


def run_budget_agent(
    query: str,
    persona: str = "Farmer",
    language: str = "auto",
    client: Groq | None = None,
) -> dict[str, Any]:
    """Run the multi-step Tool-Calling Budget Research Agent with Phase 6 guardrails."""
    profile = get_persona_profile(persona)
    resp_lang = detect_language(query, language)
    config = get_llm_config()
    agent_steps: list[str] = []

    guard = check_input(query)
    if not guard.allowed:
        agent_steps.append(f"input_guard(blocked:{guard.reason})")
        msg = _translate_to_kannada(guard.message, config, client) if resp_lang == "kn" else guard.message
        suggestions = (
            [_translate_to_kannada(q, config, client) for q in profile.suggested_questions]
            if resp_lang == "kn"
            else list(profile.suggested_questions)
        )
        return {
            "status": "blocked",
            "block_reason": guard.reason,
            "mode": "agent",
            "persona": profile.name,
            "language": resp_lang,
            "model_used": None,
            "summary": msg,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": suggestions,
            "retrieved_hits": [],
            "agent_steps": agent_steps,
        }

    agent_steps.append("input_guard(ok)")
    api_key = config["api_key"]
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY is not configured in .env.")

    groq_client = client or Groq(api_key=api_key)
    search_query = (
        _translate_to_english(query, config, client)
        if (_KANNADA_RE.search(query) or _ROMAN_KANNADA_RE.search(query))
        else query
    )

    system_prompt = (
        build_system_prompt(profile.name, response_language=resp_lang)
        + "\n\nAGENT INSTRUCTIONS: You have tools (search_budget, compare_years, lookup_jargon) to gather official Union Budget chunks before answering. "
        "Always call at least one tool first. Once you have sufficient evidence chunks, output ONLY the final JSON response."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Selected Persona: {profile.name}\nUser Question (English search hint): {search_query}\nOriginal Question: {query}"},
    ]

    collected_hits: list[dict[str, Any]] = []
    model_used = config["model"]
    final_raw = ""

    for turn in range(MAX_AGENT_TURNS):
        is_reasoning = "gpt-oss" in model_used.lower()
        kwargs: dict[str, Any] = {
            "model": model_used,
            "messages": messages,
            "tools": AGENT_TOOLS,
            "tool_choice": "auto" if turn < MAX_AGENT_TURNS - 1 else "none",
            "temperature": config["temperature"],
            "max_tokens": max(config["max_tokens"], 1200) if is_reasoning else config["max_tokens"],
        }
        if is_reasoning:
            kwargs["reasoning_effort"] = "low"

        try:
            resp = groq_client.chat.completions.create(**kwargs)
        except Exception as exc:
            if config["fallback_model"] and model_used != config["fallback_model"]:
                logger.warning("Agent model %s failed (%s), switching to %s", model_used, exc, config["fallback_model"])
                model_used = config["fallback_model"]
                kwargs["model"] = model_used
                resp = groq_client.chat.completions.create(**kwargs)
            else:
                raise

        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if tool_calls and turn < MAX_AGENT_TURNS - 1:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                try:
                    t_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    t_args = {"query": search_query}
                step_label = f"{tc.function.name}({', '.join(f'{k}={v!r}' for k, v in t_args.items())})"
                agent_steps.append(step_label)
                tool_output = _execute_tool(tc.function.name, t_args, profile.name, collected_hits)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_output})
            continue

        final_raw = msg.content or ""
        break

    # Deduplicate collected chunks by chunk_id
    dedup_hits: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for h in collected_hits:
        cid = h.get("chunk_id", "")
        if cid not in seen_ids:
            seen_ids.add(cid)
            dedup_hits.append(h)

    if not dedup_hits:
        agent_steps.append("output_guard(no_match)")
        suggestions = (
            [_translate_to_kannada(q, config, client) for q in profile.suggested_questions]
            if resp_lang == "kn"
            else list(profile.suggested_questions)
        )
        return {
            "status": "no_match",
            "mode": "agent",
            "persona": profile.name,
            "language": resp_lang,
            "model_used": model_used,
            "summary": NO_MATCH_MESSAGE_KN if resp_lang == "kn" else NO_MATCH_MESSAGE,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": suggestions,
            "retrieved_hits": [],
            "agent_steps": agent_steps,
        }

    try:
        parsed = _parse_json_response(final_raw)
    except Exception:
        parsed = {
            "status": "not_found",
            "summary": NO_MATCH_MESSAGE,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": "",
        }

    raw_response = {
        "status": parsed.get("status", "answered"),
        "mode": "agent",
        "persona": profile.name,
        "language": resp_lang,
        "model_used": model_used,
        "summary": parsed.get("summary", NO_MATCH_MESSAGE),
        "key_points": parsed.get("key_points", [])[:5],
        "missing_part": parsed.get("missing_part"),
        "what_this_means_for_you": parsed.get("what_this_means_for_you", ""),
        "suggested_questions": [],
        "retrieved_hits": dedup_hits,
    }
    verified = verify_output(raw_response)
    if resp_lang == "kn":
        if verified.get("summary") and not _KANNADA_RE.search(verified["summary"]):
            verified["summary"] = _translate_to_kannada(verified["summary"], config, client)
        if verified.get("what_this_means_for_you") and not _KANNADA_RE.search(verified["what_this_means_for_you"]):
            verified["what_this_means_for_you"] = _translate_to_kannada(verified["what_this_means_for_you"], config, client)
        for kp in verified.get("key_points", []):
            if kp.get("explanation") and not _KANNADA_RE.search(kp["explanation"]):
                kp["explanation"] = _translate_to_kannada(kp["explanation"], config, client)
            tq = kp.get("translated_quote", "")
            if not _KANNADA_RE.search(tq):
                kp["translated_quote"] = _translate_to_kannada(kp.get("exact_quote", tq), config, client)

    agent_steps.append(f"output_guard(verified={len(verified.get('key_points', []))})")
    verified["agent_steps"] = agent_steps
    return verified
