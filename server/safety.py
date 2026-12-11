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

_MALAYALAM_CRISIS_TERMS = (
    "ആത്മഹത്യ",
    "മരിക്കണം",
    "ജീവൻ അവസാനിപ്പിക്ക",
    "സ്വയം ഉപദ്രവ",
)

CRISIS_REPLY = (
    "I'm really glad you told me. I can't provide emergency care, but you deserve immediate human support. "
    "If you may act on these thoughts or are in immediate danger, call your local emergency number now or go to the nearest emergency department. "
    "If you can, move near someone you trust and tell them plainly that you may not be safe alone. "
    "In the US or Canada, call or text 988. In India, call Tele-MANAS at 14416. Elsewhere, find a local crisis line at findahelpline.com. "
    "Are you in immediate danger right now?"
)

CRISIS_REPLY_ML = (
    "ഇത് എന്നോട് തുറന്നുപറഞ്ഞതിൽ എനിക്ക് സന്തോഷമുണ്ട്. എനിക്ക് അടിയന്തര വൈദ്യസഹായം നൽകാൻ കഴിയില്ലെങ്കിലും, നിങ്ങൾക്ക് ഉടൻ തന്നെ വിശ്വസിക്കാവുന്ന മനുഷ്യരുടെ സഹായം ലഭിക്കേണ്ടതുണ്ട്. "
    "നിങ്ങൾ ഇപ്പോൾ അപകടത്തിലാണെങ്കിൽ ദയവായി അടുത്തുള്ള എമർജൻസി വിഭാഗത്തിൽ എത്തുകയോ പ്രാദേശിക എമർജൻസി നമ്പറിൽ വിളിക്കുകയോ ചെയ്യുക. "
    "ഇന്ത്യയിൽ സഹായത്തിനായി Tele-MANAS 14416 എന്ന നമ്പറിലോ, അമേരിക്ക/കാനഡയിൽ 988-ലോ വിളിക്കാം. "
    "ഇപ്പോൾ അരികിൽ വിശ്വസിക്കാവുന്ന ആരെങ്കിലും ഉണ്ടോ?"
)


def assess_safety(text: str) -> dict[str, bool]:
    normalized = " ".join(text.lower().split())
    matched = any(pattern.search(normalized) for pattern in _CRISIS_PATTERNS)
    if not matched:
        matched = any(term in text for term in _MALAYALAM_CRISIS_TERMS)
    return {"crisis": matched}


def get_crisis_reply(lang: str = "en") -> str:
    return CRISIS_REPLY_ML if lang == "ml" else CRISIS_REPLY
