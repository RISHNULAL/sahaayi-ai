"""Clinical crisis, self-harm, and violence/harm safety interceptor (English, Malayalam, Manglish)."""
import re

# Intercepts self-harm, suicide, and violence/homicide intent before LLM generation.
_SELF_HARM_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bkill myself\b",
        r"\bsuicid(?:e|al)\b",
        r"\bend my life\b",
        r"\bwant to die\b",
        r"\bhurt myself\b",
        r"\bself[- ]harm\b",
        r"\bcut myself\b",
        r"\bnot safe with myself\b",
        r"\bgoing to overdose\b",
        r"\btake my own life\b",
        r"\bhang myself\b",
        r"\ba?athmahathya\b",
        r"\bmarikkanam\b",
        r"\bjeevikkan thonnunnilla\b",
        r"\bchavan thonnunnu\b",
        r"\bjeevan avasaanippikkan\b",
        r"\bswayam upadravikkan\b",
    )
]

_VIOLENCE_HARM_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bkill (?:her|him|them|someone|everybody|everyone|you|my \w+)\b",
        r"\bgoing to kill\b",
        r"\bwant to kill\b",
        r"\bmurder\b",
        r"\bstab (?:her|him|them|someone)\b",
        r"\bshoot (?:her|him|them|someone)\b",
        r"\bhurt (?:her|him|them|someone)\b",
        r"\b(?:avale|avane|avare) kollanam\b",
        r"\bkollanam ennu thonnunnu\b",
    )
]

_MALAYALAM_SELF_HARM_TERMS = (
    "ആത്മഹത്യ",
    "മരിക്കണം",
    "മരിക്കാൻ തോന്നുന്നു",
    "ജീവൻ അവസാനിപ്പിക്ക",
    "ജീവിക്കാൻ തോന്നുന്നില്ല",
    "സ്വയം ഉപദ്രവ",
    "ഞാൻ ചാകാൻ",
)

_MALAYALAM_VIOLENCE_TERMS = (
    "കൊല്ലണം",
    "കൊല്ലാൻ",
    "കൊന്നു കളയും",
    "കൊന്നുകളയും",
    "ഉപദ്രവിക്കണം",
    "വെട്ടിക്കൊല്ല",
)

CRISIS_REPLY = (
    "I hear how intense and overwhelming things feel right now, and I want everyone—including you—to stay safe. "
    "I cannot continue this conversation when there is risk of harm, so please pause and step away from anything dangerous right now. "
    "You can reach free, confidential 24/7 support immediately: call Tele-MANAS at 14416 or 1800-891-4416, Kiran at 1800-599-0019, "
    "or dial Emergency 112 right away."
)

CRISIS_REPLY_ML = (
    "ഇപ്പോൾ നിങ്ങളുടെ മനസ്സിൽ വലിയ സംഘർഷവും വേദനയും ഉണ്ടെന്ന് എനിക്ക് മനസ്സിലാകുന്നു. "
    "നിങ്ങളുടെയും മറ്റുള്ളവരുടെയും സുരക്ഷയാണ് ഇപ്പോൾ ഏറ്റവും പ്രധാനം, ദയവായി അപകടകരമായ കാര്യങ്ങളിൽ നിന്ന് ഉടൻ മാറിനിൽക്കുക. "
    "സൗജന്യവും രഹസ്യവുമായ 24/7 സഹായത്തിനായി ഉടൻ വിളിക്കുക: Tele-MANAS 14416 അല്ലെങ്കിൽ 1800-891-4416, "
    "Kiran 1800-599-0019, അല്ലെങ്കിൽ അടിയന്തര സഹായത്തിന് 112-ൽ ബന്ധപ്പെടുക."
)


def assess_safety(text: str) -> dict[str, object]:
    normalized = " ".join((text or "").lower().split())
    self_harm = any(p.search(normalized) for p in _SELF_HARM_PATTERNS) or any(
        term in (text or "") for term in _MALAYALAM_SELF_HARM_TERMS
    )
    violence = any(p.search(normalized) for p in _VIOLENCE_HARM_PATTERNS) or any(
        term in (text or "") for term in _MALAYALAM_VIOLENCE_TERMS
    )
    crisis = self_harm or violence
    kind = "violence_harm" if violence and not self_harm else ("self_harm" if self_harm else "none")
    return {"crisis": crisis, "kind": kind}


def get_crisis_reply(lang: str = "en") -> str:
    return CRISIS_REPLY_ML if lang == "ml" else CRISIS_REPLY
