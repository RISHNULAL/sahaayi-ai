"""High precision safety cues and immediate human-support guidance."""
import re

# Intentionally conservative. A qualified human should review safety procedures before real deployment.
_CRISIS_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in (
        r"\bkill myself\b", r"\bsuicid(?:e|al)\b", r"\bend my life\b",
        r"\bwant to die\b", r"\bhurt myself\b", r"\bself[- ]harm\b",
        r"\bnot safe with myself\b", r"\bgoing to overdose\b",
    )
]

CRISIS_REPLY = (
    "I’m really glad you told me. I can’t provide emergency care, but you deserve immediate human support. "
    "If you may act on these thoughts or are in immediate danger, call your local emergency number now or go to the nearest emergency department. "
    "If you can, move near someone you trust and tell them plainly that you may not be safe alone. "
    "In the US or Canada, call or text 988. In India, call Tele-MANAS at 14416. Elsewhere, find a local crisis line at findahelpline.com. "
    "Are you in immediate danger right now?"
)


def assess_safety(text: str) -> dict[str, bool]:
    normalized = " ".join(text.lower().split())
    return {"crisis": any(pattern.search(normalized) for pattern in _CRISIS_PATTERNS)}
