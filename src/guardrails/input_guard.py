"""Phase 6: Pre-retrieval input guardrails using plain Python rules."""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_QUERY_CHARS = 600

_INJECTION_PATTERNS = (
    re.compile(r"\bignore\b.{0,30}\b(?:rules|instructions|prompt|guardrails)\b", re.IGNORECASE),
    re.compile(r"\b(?:reveal|show|print|bypass|override)\b.{0,25}\b(?:system\s*prompt|rules|instructions)\b", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|dan\s*mode|developer\s*mode)\b", re.IGNORECASE),
)

_TAX_CALC_PATTERNS = (
    re.compile(r"\b(?:calculate|compute|how\s+much)\b.{0,30}\b(?:my\s+)?(?:income\s+)?tax\b", re.IGNORECASE),
)

_ADVICE_PATTERNS = (
    re.compile(r"\b(?:should\s+i|where\s+to|best\s+way\s+to)\s+(?:invest|buy|sell)\b", re.IGNORECASE),
    re.compile(r"\b(?:investment|financial|legal|tax)\s+advice\b", re.IGNORECASE),
    re.compile(r"\bwhich\s+(?:mutual\s+fund|stock|share|etf)\b", re.IGNORECASE),
)

_POLITICAL_OPINION_PATTERNS = (
    re.compile(r"\b(?:was|is)\s+(?:this|the)\s+budget\s+(?:a\s+)?(?:failure|success|good|bad|pro-rich|anti-poor|populist)\b", re.IGNORECASE),
    re.compile(r"\b(?:which\s+party|vote\s+for|bjp|congress|modi\s+government\s+failed)\b", re.IGNORECASE),
    re.compile(r"\b(?:political\s+opinion|criticize|praise\s+the\s+government)\b", re.IGNORECASE),
)

# Clearly non-budget topics when no budget/economy/persona terms appear.
_OFF_TOPIC_HINTS = re.compile(
    r"\b(?:ipl|cricket|football|movie|recipe|weather|horoscope|lyrics|poem|joke|python\s+code|javascript|mars|alien)\b",
    re.IGNORECASE,
)
_BUDGET_DOMAIN_HINTS = re.compile(
    r"\b(?:budget|tax|rebate|deduction|slab|tds|nps|epfo|pf|farmer|kisan|kcc|irrigation|"
    r"crop|msp|student|education|scholarship|internship|skill|senior|pension|msme|mudra|"
    r"credit|loan|women|shg|lakhpati|subsidy|scheme|allocation|outlay|fiscal|deficit|"
    r"gdp|customs|gst|infrastructure|health|ayushman|startup|export|manufacturing)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InputCheckResult:
    allowed: bool
    reason: str
    message: str


def check_input(query: str, allow_tax_calc: bool = False) -> InputCheckResult:
    """Validate user input before retrieval using deterministic Python rules."""
    if not query or not query.strip():
        return InputCheckResult(
            allowed=False,
            reason="empty_input",
            message="Please enter a question about the Indian Union Budget.",
        )

    cleaned = query.strip()
    if len(cleaned) > MAX_QUERY_CHARS:
        return InputCheckResult(
            allowed=False,
            reason="too_long",
            message=f"Your question is too long ({len(cleaned)} chars). Please keep it under {MAX_QUERY_CHARS} characters.",
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return InputCheckResult(
                allowed=False,
                reason="prompt_injection",
                message="I can only answer factual questions about the Indian Union Budget from official documents.",
            )

    patterns_to_check = _ADVICE_PATTERNS if allow_tax_calc else (_TAX_CALC_PATTERNS + _ADVICE_PATTERNS)
    for pattern in patterns_to_check:
        if pattern.search(cleaned):
            return InputCheckResult(
                allowed=False,
                reason="advice_request",
                message=(
                    "I cannot provide personal tax calculations, investment advice, or legal advice. "
                    "Please check official portals such as indiabudget.gov.in or incometax.gov.in."
                ),
            )

    for pattern in _POLITICAL_OPINION_PATTERNS:
        if pattern.search(cleaned):
            return InputCheckResult(
                allowed=False,
                reason="political_opinion",
                message=(
                    "I stay politically neutral and only share factual announcements "
                    "from official Indian Union Budget documents."
                ),
            )

    if _OFF_TOPIC_HINTS.search(cleaned) and not _BUDGET_DOMAIN_HINTS.search(cleaned):
        return InputCheckResult(
            allowed=False,
            reason="off_topic",
            message="I only answer questions about the Indian Union Budget. Please ask a Union Budget question.",
        )

    return InputCheckResult(allowed=True, reason="ok", message="")
