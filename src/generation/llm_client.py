"""Phase 5: Groq free-tier LLM client (openai/gpt-oss-20b, temp=0.2, max_tokens=500)."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.generation.prompts import build_jargon_prompt, build_system_prompt, build_user_prompt
from src.guardrails.input_guard import check_input
from src.guardrails.output_guard import verify_output
from src.retrieval.personas import get_persona_profile
from src.retrieval.retriever import NO_MATCH_MESSAGE, RetrievalMode, retrieve

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-120b"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 500
NOT_FOUND_MESSAGE = "Not found in the budget documents"
NO_MATCH_MESSAGE_KN = "ಕ್ಷಮಿಸಿ, ಇದಕ್ಕಾಗಿ ಬಜೆಟ್ ದಾಖಲೆಗಳಲ್ಲಿ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ. (Sorry I am unable to get the content for this)"

_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_ROMAN_KANNADA_RE = re.compile(
    r"\b(?:kannada|dalli|enide|yenide|yava|raitarge|raitha|hegide|hege|beku|maadu|kodu|helu|nanna|namage)\b",
    re.IGNORECASE,
)


def detect_language(text: str, preferred: str = "auto") -> str:
    """Detect Kannada script/Romanized Kannada automatically or use `preferred` ('en' or 'kn')."""
    if _KANNADA_RE.search(text or "") or _ROMAN_KANNADA_RE.search(text or ""):
        return "kn"
    if preferred in {"en", "kn"}:
        return preferred
    return "en"


def _translate_to_english(text: str, config: dict[str, Any], client: Groq | None = None) -> str:
    """Translate a non-English (Kannada) query to concise English for ChromaDB retrieval."""
    messages = [
        {
            "role": "system",
            "content": "Translate the user's Indian Union Budget question into concise, clear English for document search. Output ONLY the English question.",
        },
        {"role": "user", "content": text},
    ]
    translated, _ = _call_groq(messages=messages, config=config, client=client, json_mode=False)
    return translated.strip() or text


def get_llm_config() -> dict[str, Any]:
    """Read free-tier LLM configuration from environment variables."""
    return {
        "api_key": os.getenv("GROQ_API_KEY", "").strip(),
        "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip(),
        "fallback_model": os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip(),
        "temperature": float(os.getenv("LLM_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", str(DEFAULT_MAX_TOKENS))),
    }


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output, stripping markdown fences or surrounding text."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    if isinstance(data.get("key_points"), list):
        data["key_points"] = data["key_points"][:5]
    return data


def _call_groq(
    messages: list[dict[str, str]],
    config: dict[str, Any],
    client: Groq | None = None,
    json_mode: bool = True,
) -> tuple[str, str]:
    """Call Groq primary model with automatic fallback to `fallback_model`."""
    api_key = config["api_key"]
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is not configured in .env. Add a free Groq API key to generate answers."
        )

    groq_client = client or Groq(api_key=api_key)
    models_to_try = [config["model"]]
    if config["fallback_model"] and config["fallback_model"] != config["model"]:
        models_to_try.append(config["fallback_model"])

    last_exc: Exception | None = None
    for model_name in models_to_try:
        try:
            is_reasoning = "gpt-oss" in model_name.lower()
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": config["temperature"],
                # Reasoning models spend tokens on internal CoT before outputting JSON.
                "max_tokens": max(config["max_tokens"], 1200) if is_reasoning else config["max_tokens"],
            }
            if is_reasoning:
                kwargs["reasoning_effort"] = "low"
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = groq_client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            return content, model_name
        except Exception as exc:
            logger.warning("Groq call failed on model %s: %s", model_name, exc)
            last_exc = exc

    raise RuntimeError(f"All Groq models failed: {last_exc}")


def _translate_to_kannada(text: str, config: dict[str, Any], client: Groq | None = None) -> str:
    """Translate a short UI/guardrail string into simple Kannada."""
    try:
        messages = [
            {
                "role": "system",
                "content": "Translate the text into simple, natural Kannada (ಕನ್ನಡ). Output ONLY the Kannada translation.",
            },
            {"role": "user", "content": text},
        ]
        translated, _ = _call_groq(messages=messages, config=config, client=client, json_mode=False)
        return translated.strip() or text
    except Exception:
        return text


def generate_answer(
    query: str,
    persona: str = "Farmer",
    mode: RetrievalMode = "persona_aware",
    top_k: int = 5,
    client: Groq | None = None,
    language: str = "auto",
) -> dict[str, Any]:
    """Run Phase 6 input guard, Phase 4 retrieval, Phase 5 Groq generation, and Phase 6 output guard."""
    profile = get_persona_profile(persona)
    resp_lang = detect_language(query, language)
    config = get_llm_config()
    guard = check_input(query)
    if not guard.allowed:
        msg = _translate_to_kannada(guard.message, config, client) if resp_lang == "kn" else guard.message
        suggestions = (
            [_translate_to_kannada(q, config, client) for q in profile.suggested_questions]
            if resp_lang == "kn"
            else list(profile.suggested_questions)
        )
        return {
            "status": "blocked",
            "block_reason": guard.reason,
            "mode": mode,
            "persona": profile.name,
            "language": resp_lang,
            "model_used": None,
            "summary": msg,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": suggestions,
            "retrieved_hits": [],
        }

    search_query = (
        _translate_to_english(query, config, client)
        if (_KANNADA_RE.search(query) or _ROMAN_KANNADA_RE.search(query))
        else query
    )
    retrieval = retrieve(query=search_query, persona=profile.name, mode=mode, top_k=top_k)

    if retrieval["status"] == "no_match":
        suggestions = (
            [_translate_to_kannada(q, config, client) for q in retrieval["suggested_questions"]]
            if resp_lang == "kn"
            else retrieval["suggested_questions"]
        )
        return {
            "status": "no_match",
            "mode": mode,
            "persona": retrieval["persona"],
            "language": resp_lang,
            "model_used": None,
            "summary": NO_MATCH_MESSAGE_KN if resp_lang == "kn" else NO_MATCH_MESSAGE,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": suggestions,
            "retrieved_hits": retrieval["hits"],
        }

    messages = [
        {"role": "system", "content": build_system_prompt(retrieval["persona"], response_language=resp_lang)},
        {"role": "user", "content": build_user_prompt(query, retrieval["persona"], retrieval["hits"])},
    ]

    raw_output, model_used = _call_groq(messages=messages, config=config, client=client, json_mode=True)
    parsed = _parse_json_response(raw_output)

    raw_response = {
        "status": parsed.get("status", "answered"),
        "mode": mode,
        "persona": retrieval["persona"],
        "language": resp_lang,
        "model_used": model_used,
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
        "summary": parsed.get("summary", NOT_FOUND_MESSAGE),
        "key_points": parsed.get("key_points", [])[:5],
        "missing_part": parsed.get("missing_part"),
        "what_this_means_for_you": parsed.get("what_this_means_for_you", ""),
        "suggested_questions": [],
        "retrieved_hits": retrieval["hits"],
    }
    verified = verify_output(raw_response)
    if resp_lang == "kn":
        if verified.get("summary") and not _KANNADA_RE.search(verified["summary"]):
            verified["summary"] = _translate_to_kannada(verified["summary"], config, client)
        if verified.get("what_this_means_for_you") and not _KANNADA_RE.search(verified["what_this_means_for_you"]):
            verified["what_this_means_for_you"] = _translate_to_kannada(verified["what_this_means_for_you"], config, client)
        if verified.get("missing_part") and not _KANNADA_RE.search(verified["missing_part"]):
            verified["missing_part"] = _translate_to_kannada(verified["missing_part"], config, client)
        for kp in verified.get("key_points", []):
            if kp.get("explanation") and not _KANNADA_RE.search(kp["explanation"]):
                kp["explanation"] = _translate_to_kannada(kp["explanation"], config, client)
            tq = kp.get("translated_quote", "")
            if not _KANNADA_RE.search(tq):
                kp["translated_quote"] = _translate_to_kannada(kp.get("exact_quote", tq), config, client)
    return verified


def explain_jargon(term: str, client: Groq | None = None, language: str = "auto") -> dict[str, Any]:
    """Explain a Union Budget term grounded in retrieved ChromaDB chunks."""
    resp_lang = detect_language(term, language)
    config = get_llm_config()
    search_term = _translate_to_english(term, config, client) if _KANNADA_RE.search(term) else term
    retrieval = retrieve(
        query=search_term,
        persona="Salaried Employee",
        mode="conventional",
        top_k=3,
        min_similarity=0.60,
    )
    if retrieval["status"] == "no_match":
        return {"term": term, "language": resp_lang, "explanation": NOT_FOUND_MESSAGE, "hits": []}

    messages = [
        {"role": "system", "content": "Explain Union Budget terms simply using ONLY the provided chunks."},
        {"role": "user", "content": build_jargon_prompt(term, retrieval["hits"], response_language=resp_lang)},
    ]
    text, model_used = _call_groq(messages=messages, config=config, client=client, json_mode=False)
    return {
        "term": term,
        "language": resp_lang,
        "model_used": model_used,
        "explanation": text.strip(),
        "hits": retrieval["hits"],
    }


def generate_impact_card(persona: str, client: Groq | None = None, language: str = "en") -> dict[str, Any]:
    """Generate a 'Top 3 for you' Budget Impact Card for the selected persona."""
    profile = get_persona_profile(persona)
    return generate_answer(
        query=profile.suggested_questions[0],
        persona=profile.name,
        mode="persona_aware",
        top_k=5,
        client=client,
        language=language,
    )
