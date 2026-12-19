"""Persona retrieval profiles for ARTHA-LLM (6 target personas)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PersonaProfile:
    name: str
    keywords: tuple[str, ...]
    suggested_questions: tuple[str, str, str]


PERSONAS: dict[str, PersonaProfile] = {
    "Farmer": PersonaProfile(
        name="Farmer",
        keywords=(
            "agriculture",
            "farmer",
            "kisan",
            "kisan credit card",
            "irrigation",
            "crop",
            "pm-kisan",
            "rural",
            "msp",
            "fertilizer",
            "horticulture",
            "dairy",
            "fisheries",
        ),
        suggested_questions=(
            "What support is announced for Kisan Credit Card and agricultural loans?",
            "What irrigation and water-conservation schemes are mentioned for farmers?",
            "What measures are proposed for crop productivity, pulses, or oilseeds?",
        ),
    ),
    "Student": PersonaProfile(
        name="Student",
        keywords=(
            "student",
            "education",
            "scholarship",
            "skill",
            "internship",
            "university",
            "iit",
            "medical",
            "education loan",
            "apprenticeship",
            "youth",
            "fellowship",
        ),
        suggested_questions=(
            "What education loans or skilling schemes are announced for youth and students?",
            "What new seats or institutions are proposed in higher education and medical colleges?",
            "What internship or apprenticeship programs are mentioned in the Budget?",
        ),
    ),
    "Salaried Employee": PersonaProfile(
        name="Salaried Employee",
        keywords=(
            "salaried",
            "income tax",
            "new tax regime",
            "standard deduction",
            "tax slab",
            "rebate",
            "tds",
            "nps",
            "provident fund",
            "epfo",
            "middle class",
        ),
        suggested_questions=(
            "What are the new income tax slabs and rebate limits in the 2025-26 Budget?",
            "What changes were made to the standard deduction for salaried employees?",
            "What announcements affect EPFO, NPS, or provident fund contributions?",
        ),
    ),
    "Senior Citizen": PersonaProfile(
        name="Senior Citizen",
        keywords=(
            "senior citizen",
            "pension",
            "elderly",
            "tds",
            "interest income",
            "savings",
            "healthcare",
            "ayushman",
            "75 years",
            "annuity",
        ),
        suggested_questions=(
            "What TDS or tax relief is announced for senior citizens on interest income?",
            "What healthcare or Ayushman Bharat benefits apply to senior citizens?",
            "What pension or senior citizen savings announcements are in the Budget?",
        ),
    ),
    "Small Business / MSME Owner": PersonaProfile(
        name="Small Business / MSME Owner",
        keywords=(
            "msme",
            "small business",
            "trader",
            "shopkeeper",
            "credit guarantee",
            "mudra",
            "collateral",
            "working capital",
            "enterprise",
            "treds",
            "startup",
            "manufacturing",
            "turnover",
        ),
        suggested_questions=(
            "What credit guarantee or Mudra loan limits are announced for MSMEs?",
            "How have MSME classification investment and turnover limits changed?",
            "What compliance or TReDS support is proposed for small businesses?",
        ),
    ),
    "Women Entrepreneur": PersonaProfile(
        name="Women Entrepreneur",
        keywords=(
            "women",
            "nari",
            "self help group",
            "shg",
            "lakhpati didi",
            "mudra",
            "entrepreneur",
            "mahila",
            "stand-up india",
            "female",
            "working women",
        ),
        suggested_questions=(
            "What schemes or term loans are announced for women entrepreneurs and SHGs?",
            "What is mentioned about Lakhpati Didi or women-led enterprises?",
            "What support is provided for working women hostels or women in the workforce?",
        ),
    ),
    "Teacher": PersonaProfile(
        name="Teacher",
        keywords=(
            "education",
            "school",
            "teacher",
            "anganwadi",
            "skilling",
            "university",
            "digital learning",
            "atal tinkering labs",
            "pm shri",
            "scholarship",
        ),
        suggested_questions=(
            "What is announced for Atal Tinkering Labs and broadband connectivity in government schools?",
            "What digital learning, e-content, or Bharatiya Bhasha Pustak initiatives are proposed for schools?",
            "What training or skilling support is announced for teachers, youth, and anganwadi workers?",
        ),
    ),
    "Government Employee": PersonaProfile(
        name="Government Employee",
        keywords=(
            "pension",
            "nps",
            "unified pension scheme",
            "central government employee",
            "standard deduction",
            "income tax",
            "dearness",
            "salaried",
        ),
        suggested_questions=(
            "What are the new income tax slabs and standard deduction for salaried and government employees?",
            "What is announced for NPS, pension, or NPS Vatsalya in the Union Budget?",
            "What tax rebate or TDS relief is proposed for salaried taxpayers?",
        ),
    ),
    "Daily Wage / Gig Worker": PersonaProfile(
        name="Daily Wage / Gig Worker",
        keywords=(
            "labour",
            "worker",
            "wage",
            "migrant",
            "e-shram",
            "gig worker",
            "platform worker",
            "street vendor",
            "unorganised",
            "pm jan arogya",
            "ration",
            "housing",
        ),
        suggested_questions=(
            "What social security, identity cards, or e-Shram registration is announced for gig workers of online platforms?",
            "What PM Jan Arogya Yojana healthcare coverage is provided for gig workers and unorganised workers?",
            "What PM SVANidhi or housing support is announced for street vendors and urban workers?",
        ),
    ),
}

_ALIASES: dict[str, str] = {
    "farmer": "Farmer",
    "farmers": "Farmer",
    "student": "Student",
    "students": "Student",
    "salaried": "Salaried Employee",
    "salaried employee": "Salaried Employee",
    "salaried employees": "Salaried Employee",
    "senior": "Senior Citizen",
    "senior citizen": "Senior Citizen",
    "senior citizens": "Senior Citizen",
    "msme": "Small Business / MSME Owner",
    "msme owner": "Small Business / MSME Owner",
    "msme owners": "Small Business / MSME Owner",
    "small business": "Small Business / MSME Owner",
    "small business / msme owner": "Small Business / MSME Owner",
    "trader": "Small Business / MSME Owner",
    "shopkeeper": "Small Business / MSME Owner",
    "women": "Women Entrepreneur",
    "woman": "Women Entrepreneur",
    "women entrepreneur": "Women Entrepreneur",
    "women entrepreneurs": "Women Entrepreneur",
    "teacher": "Teacher",
    "teachers": "Teacher",
    "educator": "Teacher",
    "government employee": "Government Employee",
    "government employees": "Government Employee",
    "govt employee": "Government Employee",
    "central government employee": "Government Employee",
    "daily wage": "Daily Wage / Gig Worker",
    "gig worker": "Daily Wage / Gig Worker",
    "gig workers": "Daily Wage / Gig Worker",
    "daily wage / gig worker": "Daily Wage / Gig Worker",
    "platform worker": "Daily Wage / Gig Worker",
    "street vendor": "Daily Wage / Gig Worker",
    "worker": "Daily Wage / Gig Worker",
}


def get_persona_profile(persona: str) -> PersonaProfile:
    """Resolve a persona name or alias to its `PersonaProfile`."""
    key = _ALIASES.get(persona.strip().lower(), persona.strip())
    if key not in PERSONAS:
        raise ValueError(f"Unknown persona: {persona!r}. Choose from {list(PERSONAS)}")
    return PERSONAS[key]
