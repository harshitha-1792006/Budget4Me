"""Phase 5: Groq free-tier LLM client (openai/gpt-oss-20b, temp=0.2, max_tokens=500)."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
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
NO_MATCH_MESSAGE_HI = "क्षमा करें, इसके लिए बजट दस्तावेजों में जानकारी उपलब्ध नहीं है। (Sorry I am unable to get the content for this)"

_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_GROQ_RPD_COOLDOWN: dict[str, float] = {}
_ROMAN_KANNADA_RE = re.compile(
    r"\b(?:kannada|dalli|enide|yenide|yava|raitarge|raitha|hegide|hege|beku|maadu|kodu|helu|nanna|namage)\b",
    re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_ROMAN_HINDI_RE = re.compile(
    r"\b(?:hindi|kya|kaise|kitna|kitne|kitni|kisanon|kisano|mahilaon|chhatron|shikshak|majdoor|"
    r"vyapari|chhoot|yojana|yojanayen|batao|bataiye|humare|hamare|mujhe|milega|milegi|"
    r"samjhao|samjhaiye|mein|bharat|sarkar|ke liye)\b",
    re.IGNORECASE,
)


def detect_language(text: str, preferred: str = "auto") -> str:
    """Detect Kannada or Hindi (native script or Romanized) or use `preferred` ('en', 'kn', 'hi')."""
    if _KANNADA_RE.search(text or "") or _ROMAN_KANNADA_RE.search(text or ""):
        return "kn"
    if _DEVANAGARI_RE.search(text or "") or _ROMAN_HINDI_RE.search(text or ""):
        return "hi"
    if preferred in {"en", "kn", "hi"}:
        return preferred
    return "en"


def needs_english_translation(text: str) -> bool:
    """Return True if `text` contains Kannada or Hindi script/Romanized words."""
    t = text or ""
    return bool(
        _KANNADA_RE.search(t)
        or _ROMAN_KANNADA_RE.search(t)
        or _DEVANAGARI_RE.search(t)
        or _ROMAN_HINDI_RE.search(t)
    )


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
    max_tokens: int | None = None,
) -> tuple[str, str]:
    """Call Groq primary model with automatic fallback to `fallback_model`.

    `max_tokens` lets small calls (router, query planner, verifier) ask for fewer tokens, which matters
    on the Groq free tier because the requested max_tokens counts against the tokens-per-minute limit.
    On a 429 rate limit, waits the time Groq suggests (up to 20 s) and retries once before falling back.
    """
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
    now = time.monotonic()
    for model_name in models_to_try:
        if _GROQ_RPD_COOLDOWN.get(model_name, 0.0) > now:
            continue
        is_reasoning = "gpt-oss" in model_name.lower()
        if max_tokens is not None:
            token_budget = max_tokens
        else:
            # Reasoning models spend tokens on internal CoT before outputting JSON.
            token_budget = max(config["max_tokens"], 1200) if is_reasoning else config["max_tokens"]
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": config["temperature"],
            "max_tokens": token_budget,
        }
        if is_reasoning:
            kwargs["reasoning_effort"] = "low"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(2):
            try:
                resp = groq_client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                return content, model_name
            except Exception as exc:
                last_exc = exc
                wait_s = _rate_limit_wait_seconds(exc)
                if attempt == 0 and wait_s is not None:
                    logger.warning("Groq rate limit on %s; waiting %.1f s and retrying.", model_name, wait_s)
                    time.sleep(wait_s)
                    continue
                if attempt == 0 and any(k in str(exc).lower() for k in ("connection", "timeout", "reset", "temporarily")):
                    logger.warning("Transient Groq error on %s (%s); retrying in 1.5s.", model_name, exc)
                    time.sleep(1.5)
                    continue
                if "requests per day" in str(exc).lower() or "rpd" in str(exc).lower():
                    _GROQ_RPD_COOLDOWN[model_name] = time.monotonic() + 120.0
                logger.warning("Groq call failed on model %s: %s", model_name, exc)
                break

    gemini_exc_msg = ""
    try:
        gemini_res = _call_gemini_fallback(
            messages=messages,
            temperature=config["temperature"],
            max_tokens=max_tokens or config["max_tokens"],
            json_mode=json_mode,
        )
        if gemini_res is not None:
            logger.warning("Groq exhausted; served response via Gemini fallback.")
            return gemini_res
    except Exception as gemini_exc:
        gemini_exc_msg = str(gemini_exc)
        logger.warning("Gemini fallback failed: %s", gemini_exc)

    if last_exc is None:
        # All Groq models were skipped due to cooldown and Gemini failed; clear cooldown and try primary once.
        _GROQ_RPD_COOLDOWN.clear()
        try:
            resp = groq_client.chat.completions.create(
                model=config["model"],
                messages=messages,
                temperature=config["temperature"],
                max_tokens=max(config["max_tokens"], 1200) if "gpt-oss" in config["model"].lower() else (max_tokens or config["max_tokens"]),
                **({"response_format": {"type": "json_object"}} if json_mode else {}),
            )
            return (resp.choices[0].message.content or ""), config["model"]
        except Exception as retry_exc:
            last_exc = retry_exc

    raise RuntimeError(f"All Groq models failed: {last_exc}" + (f" (Gemini: {gemini_exc_msg})" if gemini_exc_msg else ""))


def _rate_limit_wait_seconds(exc: Exception) -> float | None:
    """Return how long to wait if `exc` is a Groq 429 rate-limit error (capped at 20 s), else None."""
    text = str(exc)
    if "429" not in text and "rate_limit" not in text.lower():
        return None
    m = re.search(r"try again in\s*(?:(\d+)m)?\s*([\d.]+)\s*s", text)
    if m:
        wait = float(m.group(1) or 0) * 60 + float(m.group(2))
    else:
        wait = 5.0
    if wait > 20:
        return None
    return wait + 0.5


def _call_gemini_fallback(
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool = True,
) -> tuple[str, str] | None:
    """Fallback to Gemini 2.5 Flash via REST API if GEMINI_API_KEY is set and Groq is exhausted."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        return None
    system_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    user_parts = [m["content"] for m in messages if m.get("role") != "system" and m.get("content")]
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": "\n\n".join(user_parts)}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max(max_tokens, 1024),
        },
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    last_gem_exc: Exception | None = None
    for gem_model in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-flash-latest"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gem_model}:generateContent?key={gemini_key}"
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if not text:
                    raise RuntimeError(f"Empty response from {gem_model}")
                return text, gem_model
            except Exception as exc:
                last_gem_exc = exc
                if attempt == 0 and any(code in str(exc) for code in ("503", "429", "timeout")):
                    time.sleep(1.5)
                    continue
                break
    raise RuntimeError(f"Gemini fallback failed: {last_gem_exc}")


def _translate_to_target(text: str, lang: str, config: dict[str, Any], client: Groq | None = None) -> str:
    """Translate a short UI/guardrail string into simple Kannada ('kn') or Hindi ('hi')."""
    if lang not in {"kn", "hi"} or not text:
        return text
    lang_label = "Kannada (ಕನ್ನಡ)" if lang == "kn" else "Hindi (हिंदी, Devanagari script)"
    try:
        messages = [
            {
                "role": "system",
                "content": f"Translate the text into simple, natural {lang_label}. Output ONLY the translation.",
            },
            {"role": "user", "content": text},
        ]
        translated, _ = _call_groq(messages=messages, config=config, client=client, json_mode=False)
        return translated.strip() or text
    except Exception:
        return text


def _translate_to_kannada(text: str, config: dict[str, Any], client: Groq | None = None) -> str:
    """Translate a short UI/guardrail string into simple Kannada."""
    return _translate_to_target(text, "kn", config, client)


def _translate_to_hindi(text: str, config: dict[str, Any], client: Groq | None = None) -> str:
    """Translate a short UI/guardrail string into simple Hindi."""
    return _translate_to_target(text, "hi", config, client)


def _no_match_for_lang(lang: str) -> str:
    if lang == "kn":
        return NO_MATCH_MESSAGE_KN
    if lang == "hi":
        return NO_MATCH_MESSAGE_HI
    return NO_MATCH_MESSAGE


def _localize_verified_response(
    verified: dict[str, Any],
    resp_lang: str,
    config: dict[str, Any],
    client: Groq | None = None,
) -> dict[str, Any]:
    """Ensure summary, explanations, and translated quotes are in `resp_lang` ('kn' or 'hi')."""
    if resp_lang not in {"kn", "hi"}:
        return verified
    script_re = _KANNADA_RE if resp_lang == "kn" else _DEVANAGARI_RE
    for field in ("summary", "what_this_means_for_you", "missing_part"):
        val = verified.get(field)
        if val and not script_re.search(val):
            verified[field] = _translate_to_target(val, resp_lang, config, client)
    for kp in verified.get("key_points", []):
        if kp.get("explanation") and not script_re.search(kp["explanation"]):
            kp["explanation"] = _translate_to_target(kp["explanation"], resp_lang, config, client)
        tq = kp.get("translated_quote", "")
        if not script_re.search(tq):
            kp["translated_quote"] = _translate_to_target(kp.get("exact_quote", tq), resp_lang, config, client)
    return verified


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
        msg = _translate_to_target(guard.message, resp_lang, config, client) if resp_lang in {"kn", "hi"} else guard.message
        suggestions = (
            [_translate_to_target(q, resp_lang, config, client) for q in profile.suggested_questions]
            if resp_lang in {"kn", "hi"}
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

    search_query = _translate_to_english(query, config, client) if needs_english_translation(query) else query
    retrieval = retrieve(query=search_query, persona=profile.name, mode=mode, top_k=top_k)

    if retrieval["status"] == "no_match":
        suggestions = (
            [_translate_to_target(q, resp_lang, config, client) for q in retrieval["suggested_questions"]]
            if resp_lang in {"kn", "hi"}
            else retrieval["suggested_questions"]
        )
        return {
            "status": "no_match",
            "mode": mode,
            "persona": retrieval["persona"],
            "language": resp_lang,
            "model_used": None,
            "summary": _no_match_for_lang(resp_lang),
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
    return _localize_verified_response(verified, resp_lang, config, client)


def explain_jargon(term: str, client: Groq | None = None, language: str = "auto") -> dict[str, Any]:
    """Explain a Union Budget term grounded in retrieved ChromaDB chunks."""
    resp_lang = detect_language(term, language)
    config = get_llm_config()
    search_term = _translate_to_english(term, config, client) if needs_english_translation(term) else term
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