"""Phase 5: Groq free-tier LLM client (openai/gpt-oss-20b, temp=0.2, max_tokens=500)."""

from __future__ import annotations

import json
import logging
import os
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


def generate_answer(
    query: str,
    persona: str = "Farmer",
    mode: RetrievalMode = "persona_aware",
    top_k: int = 5,
    client: Groq | None = None,
) -> dict[str, Any]:
    """Run Phase 6 input guard, Phase 4 retrieval, Phase 5 Groq generation, and Phase 6 output guard."""
    profile = get_persona_profile(persona)
    guard = check_input(query)
    if not guard.allowed:
        return {
            "status": "blocked",
            "block_reason": guard.reason,
            "mode": mode,
            "persona": profile.name,
            "model_used": None,
            "summary": guard.message,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": list(profile.suggested_questions),
            "retrieved_hits": [],
        }

    retrieval = retrieve(query=query, persona=profile.name, mode=mode, top_k=top_k)

    if retrieval["status"] == "no_match":
        return {
            "status": "no_match",
            "mode": mode,
            "persona": retrieval["persona"],
            "model_used": None,
            "summary": NO_MATCH_MESSAGE,
            "key_points": [],
            "missing_part": None,
            "what_this_means_for_you": None,
            "suggested_questions": retrieval["suggested_questions"],
            "retrieved_hits": retrieval["hits"],
        }

    config = get_llm_config()
    messages = [
        {"role": "system", "content": build_system_prompt(retrieval["persona"])},
        {"role": "user", "content": build_user_prompt(query, retrieval["persona"], retrieval["hits"])},
    ]

    raw_output, model_used = _call_groq(messages=messages, config=config, client=client, json_mode=True)
    parsed = _parse_json_response(raw_output)

    raw_response = {
        "status": parsed.get("status", "answered"),
        "mode": mode,
        "persona": retrieval["persona"],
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
    return verify_output(raw_response)


def explain_jargon(term: str, client: Groq | None = None) -> dict[str, Any]:
    """Explain a Union Budget term grounded in retrieved ChromaDB chunks."""
    retrieval = retrieve(
        query=term,
        persona="Salaried Employee",
        mode="conventional",
        top_k=3,
        min_similarity=0.60,
    )
    if retrieval["status"] == "no_match":
        return {"term": term, "explanation": NOT_FOUND_MESSAGE, "hits": []}

    config = get_llm_config()
    messages = [
        {"role": "system", "content": "Explain Union Budget terms simply using ONLY the provided chunks."},
        {"role": "user", "content": build_jargon_prompt(term, retrieval["hits"])},
    ]
    text, model_used = _call_groq(messages=messages, config=config, client=client, json_mode=False)
    return {"term": term, "model_used": model_used, "explanation": text.strip(), "hits": retrieval["hits"]}


def generate_impact_card(persona: str, client: Groq | None = None) -> dict[str, Any]:
    """Generate a 'Top 3 for you' Budget Impact Card for the selected persona."""
    profile = get_persona_profile(persona)
    return generate_answer(
        query=profile.suggested_questions[0],
        persona=profile.name,
        mode="persona_aware",
        top_k=5,
        client=client,
    )
