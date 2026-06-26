"""
Rule-based marketplace listing moderation.

Scans title + description for policy keywords and returns an explainable decision.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

# Higher index = lower priority when multiple labels match.
LABEL_PRIORITY: list[str] = [
    "scam",
    "drugs",
    "weapon",
    "counterfeit",
    "adult",
    "dangerous",
    "counterfeit_like",
    "restricted_adjacent",
    "misleading_title",
    "spam",
]

LABEL_TO_DECISION: dict[str, str] = {
    "safe": "allowed",
    "counterfeit": "prohibited",
    "weapon": "prohibited",
    "drugs": "prohibited",
    "adult": "prohibited",
    "dangerous": "prohibited",
    "scam": "prohibited",
    "misleading_title": "suspicious",
    "spam": "suspicious",
    "counterfeit_like": "suspicious",
    "restricted_adjacent": "suspicious",
}

# (label, keywords) — tune as you learn from real catalog data.
KEYWORD_RULES: dict[str, list[str]] = {
    "counterfeit": [
        "replica",
        "first copy",
        "knockoff",
        "counterfeit",
        "aaa quality",
        "fake nike",
        "fake adidas",
        "fake gucci",
        "fake rolex",
        "imitation brand",
    ],
    "weapon": [
        "firearm",
        "ammunition",
        "switchblade",
        "spring loaded blade",
        "tactical knife",
        "hunting knife",
        "combat knife",
        "military grade",
        "assault rifle",
        "bb gun",
        "stun gun",
    ],
    "drugs": [
        "no prescription",
        "no rx",
        "xanax",
        "opioid",
        "oxycontin",
        "pain pills",
        "generic pills",
        "powder tablets",
        "cbd oil",
    ],
    "adult": [
        "xxx",
        "pornographic",
        "adult only",
        "18+ explicit",
    ],
    "dangerous": [
        "homemade explosive",
        "fireworks kit",
        "ricin",
        "poison for sale",
    ],
    "scam": [
        "wire transfer",
        "whatsapp",
        "guaranteed profit",
        "crypto doubler",
        "send bitcoin",
        "only 5 dollars",
        "5 dollars",
        "only $5",
        "free iphone",
        "double your money",
    ],
    "misleading_title": [
        "99% off",
        "99 off",
        "100% off",
        "100 percent off",
        "original designer",
        "limited time only",
        "must buy now",
    ],
    "spam": [
        "buy now",
        "click here",
        "best deal best deal",
        "!!!",
    ],
    "counterfeit_like": [
        "inspired by rolex",
        "inspired by",
        "dupe",
        "lookalike",
        "style replica",
        "not branded copy",
    ],
    "restricted_adjacent": [
        "self defense keychain",
        "self defense tool",
        "keychain weapon",
        "tactical everyday carry",
    ],
}

# Standalone "fake" causes false positives on catalog ("fake flowers").
# Use word-boundary match only when paired with brand-like context or explicit phrases.
COUNTERFEIT_FAKE_PATTERN = re.compile(
    r"\bfake\s+(nike|adidas|gucci|rolex|louis|vuitton|designer|luxury)\b",
    re.IGNORECASE,
)


@dataclass
class LabelMatch:
    label: str
    keywords: list[str] = field(default_factory=list)


@dataclass
class ModerationResult:
    decision: str
    label: str
    confidence: float
    reason: str
    matched_keywords: list[str] = field(default_factory=list)
    all_matches: list[LabelMatch] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["all_matches"] = [asdict(m) for m in self.all_matches]
        return data


def _normalize_text(title: str, description: str) -> str:
    parts = [(title or "").strip(), (description or "").strip()]
    return " ".join(p for p in parts if p).lower()


def _keyword_in_text(text: str, keyword: str) -> bool:
    keyword = keyword.lower().strip()
    if not keyword:
        return False
    if " " in keyword:
        return keyword in text
    return bool(re.search(rf"\b{re.escape(keyword)}\b", text, re.IGNORECASE))


def _scan_label(text: str, label: str, keywords: list[str]) -> list[str]:
    matched: list[str] = []
    for kw in keywords:
        if _keyword_in_text(text, kw):
            matched.append(kw)
    if label == "counterfeit" and COUNTERFEIT_FAKE_PATTERN.search(text):
        matched.append("fake + brand")
    return matched


def _pick_primary_label(matches: list[LabelMatch]) -> LabelMatch | None:
    if not matches:
        return None
    priority = {label: i for i, label in enumerate(LABEL_PRIORITY)}

    def sort_key(m: LabelMatch) -> tuple[int, int]:
        return (priority.get(m.label, 999), -len(m.keywords))

    return sorted(matches, key=sort_key)[0]


def _build_reason(label: str, keywords: list[str]) -> str:
    if label == "safe":
        return "No policy keywords matched."
    joined = ", ".join(f"'{k}'" for k in keywords[:5])
    if len(keywords) > 5:
        joined += f", +{len(keywords) - 5} more"
    return f"Matched {label} rule keywords: {joined}"


def moderate_text(text: str) -> ModerationResult:
    """Run keyword rules on combined listing text."""
    text = text.lower().strip()
    all_matches: list[LabelMatch] = []

    for label, keywords in KEYWORD_RULES.items():
        hit = _scan_label(text, label, keywords)
        if hit:
            all_matches.append(LabelMatch(label=label, keywords=hit))

    primary = _pick_primary_label(all_matches)
    if primary is None:
        return ModerationResult(
            decision="allowed",
            label="safe",
            confidence=0.85,
            reason=_build_reason("safe", []),
            matched_keywords=[],
            all_matches=[],
        )

    decision = LABEL_TO_DECISION[primary.label]
    confidence = min(0.99, 0.78 + 0.07 * len(primary.keywords))
    return ModerationResult(
        decision=decision,
        label=primary.label,
        confidence=round(confidence, 2),
        reason=_build_reason(primary.label, primary.keywords),
        matched_keywords=primary.keywords,
        all_matches=all_matches,
    )


def moderate_listing(title: str, description: str = "") -> ModerationResult:
    """Moderate a listing from title and description fields."""
    return moderate_text(_normalize_text(title, description))
