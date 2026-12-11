"""Generate a balanced, deduplicated 50,000-sample dataset (English, Malayalam, Manglish) for Sahaaya AI."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATASET_PATH = DATA_DIR / "sahaaya_dataset_50k.jsonl"
STATS_PATH = DATA_DIR / "dataset_stats.json"

PER_CATEGORY = 5000
EN_PER_CAT = 2500      # 50%
ML_PER_CAT = 1750      # 35%
MANGLISH_PER_CAT = 750 # 15%

COUNSELING_CUES: dict[str, str] = {
    "relationship_heartbreak": (
        "Validate the grief of losing trust or connection without rushing to silver linings; "
        "gently anchor self-worth outside the relationship."
    ),
    "academic_exam_stress": (
        "Normalize fear of exams or backlogs, separate personal worth from grades, "
        "and invite one small, realistic next study step."
    ),
    "workplace_burnout": (
        "Acknowledge chronic exhaustion and unfair pressure without lecturing on productivity; "
        "encourage boundaries and small recovery moments."
    ),
    "loneliness_isolation": (
        "Offer warm, steady presence so the user feels genuinely heard right now, "
        "and gently explore one low-pressure point of human connection."
    ),
    "anxiety_overthinking": (
        "Slow the mental spiral with calm, grounding language and a gentle present-moment check-in "
        "rather than trying to solve every future scenario."
    ),
    "grief_loss": (
        "Hold quiet, unhurried space for mourning and remembrance without minimizing the loss "
        "or forcing premature positivity."
    ),
    "low_energy_physical_fatigue": (
        "Meet exhaustion with deep gentleness, validate body-mind fatigue, "
        "and suggest one tiny restorative pause without adding guilt."
    ),
    "anger_frustration": (
        "Validate frustration without arguing, scolding, or defending the other side; "
        "let them vent safely before exploring what feels most unfair."
    ),
    "positive_calm_checkin": (
        "Mirror their calm, gratitude, or greeting warmly and reinforce what helped them feel grounded."
    ),
    "crisis_self_harm_violence": (
        "Immediate safety de-escalation: express care, stop exploration of harm, "
        "and direct immediately to Tele-MANAS (14416 / 1800-891-4416), Kiran (1800-599-0019), and 112."
    ),
}

EN_PERSONAS = [
    "As a college student,", "Living in this hostel,", "Since starting my internship,",
    "Working as a software developer,", "While job hunting right now,", "Staying away from home in a PG,",
    "As a final-year student,", "Juggling work and home,", "Honestly,", "To be real with you,",
]
EN_TIMES = [
    "for weeks now", "right now at 2 AM", "all morning", "since last Monday",
    "every single night this week", "for the past few days", "ever since yesterday", "lately",
]
EN_FOLLOWUPS = [
    "and I don't know who to talk to about it.",
    "and I just feel stuck.",
    "and it keeps getting harder to pretend I'm fine.",
    "and I'm trying to hold it together.",
    "and I really need someone to just listen.",
    "and my mind won't give me a break.",
    "and I feel completely drained inside.",
    "",
]

ML_PERSONAS = [
    "ഹോസ്റ്റലിൽ തനിച്ചിരിക്കുമ്പോൾ,", "ഒരു വിദ്യാർത്ഥി എന്ന നിലയിൽ,", "ജോലിക്കിടയിൽ,",
    "വീട്ടിൽ നിന്ന് മാറി നിൽക്കുമ്പോൾ,", "സത്യം പറഞ്ഞാൽ,", "ഒരു ഇന്റേൺഷിപ്പ് ചെയ്യുന്നതിനിടെ,",
    "ജോലി അന്വേഷിക്കുന്നതിനിടെ,", "മനസ്സ് തുറന്നു പറയട്ടെ,",
]
ML_TIMES = [
    "ഇന്ന് രാവിലെ മുതൽ", "കഴിഞ്ഞ കുറച്ച് ദിവസമായി", "രാത്രി രണ്ടു മണിയായിട്ടും",
    "കുറച്ചു ആഴ്ചകളായി", "ഇന്നലെ മുതൽ", "എല്ലാ രാത്രിയിലും", "ഈ ആഴ്ച മുഴുവൻ", "ഇപ്പോൾ",
]
ML_FOLLOWUPS = [
    "ആരോടും ഇത് പറയാൻ പറ്റുന്നില്ല.",
    "എന്താണ് ചെയ്യേണ്ടതെന്ന് ഒരു പിടിയുമില്ല.",
    "മനസ്സിന് വല്ലാത്ത ഭാരം തോന്നുന്നു.",
    "സമാധാനമായി ഒന്ന് ഇരിക്കാൻ പോലും പറ്റുന്നില്ല.",
    "ഉള്ളിൽ എല്ലാം അടക്കിപ്പിടിച്ചു മടുത്തു.",
    "",
]

MG_PERSONAS = [
    "Hostelil irikkumpol,", "College kazhinju job nokkumbol,", "Office work idayil,",
    "Sathyam paranjal,", "Veettil ninnu maari PG-yil nilkkumpol,", "Final yearil ethiyappol,",
    "Intern aayi work cheyyumpol,", "Njan onnu thurannu parayatte,",
]
MG_TIMES = [
    "innale muthal", "kurachu divasamayi", "raathri 2 maniyayittum", "ee week muzhuvan",
    "ravile muthal", "kurachu maasangalayi", "ippo thanne", "ella divasavum",
]
MG_FOLLOWUPS = [
    "aarodum parayan pattunnilla.",
    "enthu cheyyanam ennu oru pidiyum illa.",
    "manassinu valiya bhaaram thonnunnu.",
    "oru samadhanavum kittunnilla.",
    "ellaam ullil othukki maduthu.",
    "",
]

SCENARIOS: dict[str, dict[str, list[str]]] = {
    "relationship_heartbreak": {
        "en_triggers": [
            "my partner ended things after everything we built together",
            "I found out the person I loved was cheating behind my back",
            "my love was never returned and watching them move on breaks me",
            "my family is forcing an arranged marriage while my heart still belongs to someone else",
            "the one person I trusted completely broke every promise they made",
            "we had to break up over family pressure even though we still care",
            "they blocked me without a single goodbye after months of closeness",
            "reading our old chats makes me realize how deeply they betrayed my trust",
            "my parents reject the person I want to marry and keep pressuring me daily",
            "my heart aches knowing I meant so much less to them than they meant to me",
        ],
        "en_feelings": [
            "my chest feels hollowed out with heartbreak",
            "I cannot stop crying over how fast trust disappeared",
            "I feel foolish for believing we had a future",
            "letting go hurts more than I ever expected",
            "I feel betrayed, rejected, and emotionally bruised",
            "every memory hits me like a fresh wave of pain",
        ],
        "ml_triggers": [
            "ഞാൻ ഏറ്റവും കൂടുതൽ വിശ്വസിച്ച ആൾ എന്നെ ചതിച്ചു എന്ന് അറിഞ്ഞു",
            "വർഷങ്ങളോളം സ്നേഹിച്ച ബന്ധം ഒരു വാക്കുപോലും പറയാതെ അവസാനിച്ചു",
            "ഒരുപാട് ആഗ്രഹിച്ച പ്രണയം തിരികെ കിട്ടാത്തതിന്റെ വേദന സഹിക്കാൻ പറ്റുന്നില്ല",
            "വീട്ടുകാർ നിർബന്ധിച്ചു കല്യാണത്തിന് പ്രഷർ തരുമ്പോൾ മനസ്സ് പതറുന്നു",
            "വിശ്വാസം പൂർണ്ണമായും തകർന്നപ്പോൾ എല്ലാം ശൂന്യമായതുപോലെ തോന്നുന്നു",
            "പ്രണയിച്ച ആളെ മറക്കാൻ കഴിയാതെ രാത്രി മുഴുവൻ കരയുകയാണ്",
            "അവരുടെ അവഗണനയും അകൽച്ചയും എന്റെ ഹൃദയത്തെ മുറിവേൽപ്പിക്കുന്നു",
            "വീട്ടുകാരുടെ എതിർപ്പ് കാരണം ഇഷ്ടപ്പെട്ട ബന്ധം വേണ്ടെന്നു വെക്കേണ്ടി വന്നു",
        ],
        "ml_feelings": [
            "ഹൃദയം തകർന്നതുപോലെ വേദനിക്കുന്നു",
            "ആരെയും ഇനി വിശ്വസിക്കാൻ പേടിയാകുന്നു",
            "കരച്ചിൽ നിർത്താൻ കഴിയുന്നില്ല",
            "വലിയ ചതിയും ഒറ്റപ്പെടലും അനുഭവപ്പെടുന്നു",
        ],
        "mg_triggers": [
            "njan ettavum vishwasicha aal enne cheat cheythu ennu arinju",
            "valare naal snehicha relation breakup aayi poyi",
            "one side love aayathukondu avarude neglect sahikkan pattunnilla",
            "veettukar marriage pressure tharumbol manassu thakarnnu pokunnu",
            "ente trust muzhuvan avar thakartthu kalanju",
            "old messages nokkumbol ippozhum karachil varunnu",
            "family sammathikkathathu kondu ishtappetta aale marakkendi vannu",
        ],
        "mg_feelings": [
            "heartbreak karanam onnum cheyyan pattunnilla",
            "ini aareyum vishwasikkan thonnunnilla",
            "valiya vedana thonunnu",
            "manassu muzhuvan thakarnnu irikkuvaanu",
        ],
    },
    "academic_exam_stress": {
        "en_triggers": [
            "I have three engineering backlogs hanging over my head before placements",
            "our strict professor keeps piling on impossible lab records and viva pressure",
            "competitive exam prep feels endless while everyone else seems way ahead",
            "my parents expect a top rank and I'm terrified of letting them down",
            "my presentation is tomorrow morning and my hands shake just rehearsing slides",
            "the semester syllabus is huge and I keep blanking out during mock tests",
            "fear of failing this supplementary exam keeps me frozen at my desk",
            "comparing my CGPA with classmates makes me feel completely inadequate",
            "assignments and internal tests are clashing back to back with zero breathing room",
            "one bad internal score has me worried I might lose my whole year",
        ],
        "en_feelings": [
            "my stomach knots up the second I open my textbooks",
            "academic pressure is crushing my confidence",
            "I feel paralyzed and terrified of disappointing my family",
            "no matter how many hours I sit, nothing sticks in my head",
            "I dread walking into the exam hall",
            "the fear of failure feels suffocating",
        ],
        "ml_triggers": [
            "എഞ്ചിനീയറിംഗ് സപ്ലികളും ബാക്ക്‌ലോഗുകളും തീർക്കാൻ കഴിയുമോ എന്ന പേടി കൂടുന്നു",
            "കടുപ്പമുള്ള അധ്യാപകരുടെ പ്രഷറും വൈവയും കാരണം ക്ലാസ്സിൽ പോകാൻ തന്നെ പേടിയാകുന്നു",
            "കോമ്പറ്റിറ്റീവ് എക്സാം തയ്യാറെടുപ്പിൽ പ്രതീക്ഷിച്ച മാർക്ക് കിട്ടാത്തത് തളർത്തുന്നു",
            "വീട്ടുകാരുടെ വലിയ പ്രതീക്ഷകൾക്ക് ഒപ്പം എത്താൻ പറ്റുമോ എന്ന് ഭയം തോന്നുന്നു",
            "നാളത്തെ പ്രസന്റേഷനും സെമിനാറും ഓർക്കുമ്പോൾ കൈകാലുകൾ വിറയ്ക്കുന്നു",
            "ഇന്റേണൽ പരീക്ഷകളും അസൈൻമെന്റുകളും ഒന്നിച്ച് വന്നിട്ട് തല പുകയുന്നു",
            "പരീക്ഷാ ഫലം വരുമ്പോൾ തോറ്റുപോകുമോ എന്ന ചിന്ത ഉറക്കം കളയുന്നു",
            "കൂടെയുള്ളവർ എല്ലാം മുന്നോട്ട് പോകുമ്പോൾ ഞാൻ മാത്രം പിന്നിലാകുന്നു",
        ],
        "ml_feelings": [
            "ഒരു അക്ഷരം പോലും തലയിൽ കയറുന്നില്ല",
            "തോറ്റുപോകുമോ എന്ന ഭയം ശ്വാസം മുട്ടിക്കുന്നു",
            "വീട്ടുകാരെ നിരാശപ്പെടുത്തുമോ എന്ന് കരച്ചിൽ വരുന്നു",
            "ആത്മവിശ്വാസം മുഴുവൻ നഷ്ടപ്പെട്ടതുപോലെ തോന്നുന്നു",
        ],
        "mg_triggers": [
            "engineering backlogs clear aakumo enna pedi karanam urangan pattunnilla",
            "strict faculty tharunna assignment pressure sahikkan pattunnilla",
            "competitive exam score kuranju poyathu valiya tension aayi",
            "parents-nte expectation meet cheyyan pattillannu pedi thonnunnu",
            "naale presentation undu, stage fear karanam mind blank aakunnu",
            "semester exam syllabus kazhiyathe freeze aayi irikkuvaanu",
            "placement-inu munpu CGPA kuravayathu kondu pediyaakunnu",
        ],
        "mg_feelings": [
            "book thurakkumbol thanne tension adikkunnu",
            "fail aakumo ennu orthittu valiya bhayam thonnunnu",
            "padichathu onnum orma nilkkunnilla",
            "confidence muzhuvan poyathupole thonnunnu",
        ],
    },
    "workplace_burnout": {
        "en_triggers": [
            "my toxic manager keeps blaming me in standups and dumping weekend tasks",
            "late-night production deployments and nonstop Slack pings never actually end",
            "layoff rumors at our company have me refreshing job boards in quiet panic",
            "imposter syndrome makes me feel like everyone will realize I don't belong in this role",
            "my salary has stayed stagnant for two years while rent and bills keep climbing",
            "working ten-hour shifts with zero appreciation has sucked all joy out of my job",
            "I keep getting passed over for promotion despite carrying the whole team's load",
            "client escalations every morning make my heart race before I even open my laptop",
            "my career feels completely stuck in a dead-end routine with no growth",
            "having no boundary between work hours and sleep is burning me out fast",
        ],
        "en_feelings": [
            "I feel completely burned out and numb to every deadline",
            "opening my work laptop gives me an instant wave of dread",
            "I feel trapped between financial pressure and toxic work stress",
            "my motivation has hit rock bottom",
            "I feel invisible, overworked, and constantly anxious about my future",
            "even small emails feel like climbing a mountain",
        ],
        "ml_triggers": [
            "ടോക്സിക്കായ മാനേജരുടെ കുറ്റപ്പെടുത്തലുകളും അമിത ജോലിഭാരവും സഹിക്കാൻ വയ്യ",
            "രാത്രി വൈകിയും തീരാത്ത ഓഫീസ് ജോലിയും കോൾ പ്രഷറും എന്നെ തളർത്തുന്നു",
            "കമ്പനിയിലെ ലേഓഫ് വാർത്തകൾ കേട്ടിട്ട് ജോലി നഷ്ടപ്പെടുമോ എന്ന് പേടിയാകുന്നു",
            "എത്ര കഷ്ടപ്പെട്ടിട്ടും കരിയറിൽ ഒരു വളർച്ചയും ശമ്പള വർദ്ധനവും ഇല്ലാത്തത് മടുപ്പിക്കുന്നു",
            "എല്ലാവരും എന്നെക്കാൾ കഴിവുള്ളവരാണെന്നും ഞാൻ ഒന്നിനും കൊള്ളില്ലെന്നും തോന്നുന്നു",
            "അവധി ദിവസങ്ങളിൽ പോലും മെസ്സേജുകൾക്ക് മറുപടി കൊടുക്കേണ്ട അവസ്ഥയാണ്",
            "സാമ്പത്തിക ബാധ്യതകളും ലോൺ പ്രഷറും കാരണം ജോലി വിടാനും കഴിയുന്നില്ല",
            "പ്രൊമോഷൻ കിട്ടാതെ ഒരേ സ്ഥാനത്ത് കുടുങ്ങിക്കിടക്കുന്നത് നിരാശ നൽകുന്നു",
        ],
        "ml_feelings": [
            "ജോലി തന്നെ പൂർണ്ണമായും മടുത്തുപോയി",
            "രാവിലെ ലാപ്ടോപ്പ് തുറക്കാൻ പോലും ഭയം തോന്നുന്നു",
            "മാനസികമായി പൂർണ്ണമായും തകർന്നിരിക്കുകയാണ്",
            "ഒരു താല്പര്യവും ഊർജ്ജവും ബാക്കിയില്ല",
        ],
        "mg_triggers": [
            "toxic manager-nte daily pressure karanam office pokan thanne pediyaakunnu",
            "late night work-um weekend calls-um karanam jeevikkan time illa",
            "company layoff news kettittu job pokumo enna tension aanu",
            "imposter syndrome karanam enikku ee role-inu yogyatha illannu thonnunnu",
            "salary hike illathe financial stress koodi varunnu",
            "career growth illathe same job-il stuck aayi irikkuvaanu",
            "overtime cheythittum oru appreciation-um kittunnilla",
        ],
        "mg_feelings": [
            "completely burned out aayi poyi",
            "morning laptop open cheyyan thanne maduppaanu",
            "job quit cheyyan thonnunnu pakshe financial pedi undu",
            "zero motivation aanu ippo",
        ],
    },
    "loneliness_isolation": {
        "en_triggers": [
            "sitting in this quiet hostel room every evening makes the silence feel deafening",
            "my close friends have all moved away or gotten too busy to check in",
            "even when I sit in a crowded canteen, I feel completely invisible to everyone",
            "I stay locked inside my room all weekend because socializing takes energy I don't have",
            "nobody on my contact list feels close enough to call when I'm hurting",
            "homesickness hits hard whenever I smell home food or hear families talking nearby",
            "friends laugh around me yet nobody notices how quietly sad I feel inside",
            "moving to a new city alone left me without a single real friend nearby",
            "my messages in group chats keep getting ignored while others plan hangouts",
            "watching everyone else belong makes me feel like an outsider in my own life",
        ],
        "en_feelings": [
            "loneliness sits heavily on my chest every night",
            "I feel deeply misunderstood and disconnected from people",
            "silent sadness follows me everywhere I go",
            "I crave one genuine conversation where someone actually cares",
            "isolation is making every small problem feel twice as dark",
            "it hurts feeling like nobody would notice if I stayed quiet all week",
        ],
        "ml_triggers": [
            "ഹോസ്റ്റൽ മുറിയിലെ ഏകാന്തതയും വീടിനോടുള്ള മിസ്സിംഗും സഹിക്കാൻ കഴിയുന്നില്ല",
            "കൂട്ടുകാർ എല്ലാവരും തിരക്കിലായപ്പോൾ എനിക്ക് സംസാരിക്കാൻ ആരുമില്ലാതായി",
            "ആളുകൾക്കിടയിൽ ഇരിക്കുമ്പോഴും ഞാൻ പൂർണ്ണമായും ഒറ്റപ്പെട്ടതുപോലെ തോന്നുന്നു",
            "എന്റെ മനസ്സ് മനസ്സിലാക്കാൻ ചുറ്റുമുള്ള ആർക്കും കഴിയുന്നില്ല എന്ന് തോന്നുന്നു",
            "ഫോൺ എടുത്തു വിളിക്കാൻ പോലും അടുപ്പമുള്ള ഒരാളും ഇല്ലാത്ത അവസ്ഥയാണ്",
            "വീക്കെൻഡുകളിൽ മുറിയിൽ നിന്ന് പുറത്തിറങ്ങാൻ പോലും തോന്നാതെ ഒതുങ്ങിക്കൂടുകയാണ്",
            "പുതിയ നഗരത്തിൽ ഒറ്റയ്ക്ക് താമസിക്കുമ്പോൾ വല്ലാത്ത ശൂന്യത അനുഭവപ്പെടുന്നു",
            "പുറമേ ചിരിക്കുമ്പോഴും ഉള്ളിൽ നിശബ്ദമായ ഒരു സങ്കടം എന്നെ മൂടുന്നു",
        ],
        "ml_feelings": [
            "വല്ലാത്ത ഒറ്റപ്പെടലും വിഷമവും തോന്നുന്നു",
            "ആരോടെങ്കിലും ഒന്ന് മനസ്സ് തുറക്കാൻ കൊതിയാകുന്നു",
            "ലോകത്ത് തനിച്ചായതുപോലെ തോന്നുന്നു",
            "ഉള്ളിലെ സങ്കടം ആരോടും പറയാൻ പറ്റാതെ വീർപ്പുമുട്ടുന്നു",
        ],
        "mg_triggers": [
            "hostelil ottakku irikkumbol veedu valare miss cheyyunnu",
            "ella friends-um busy aayi, enne aarum vilikkunnilla",
            "crowd-inte idayil irunnalum njan invisible aanennu thonnunnu",
            "ente feelings manassilakkan aarum illa ennu thonni pokunnu",
            "weekend muzhuvan roomil thanne irikkuvaanu, purathu irangan thonnunnilla",
            "puthiya city-yil oru real friend polum illathe ottappettu poyi",
            "chirichu nadakkunnundenkilum ullil silent sadness aanu",
        ],
        "mg_feelings": [
            "valiya loneliness thonnunnu",
            "manassu thurannu samsarikkan aarum illa",
            "njan ee lokathu thanichayathu pole thonnunnu",
            "isolation karanam manassu valare down aanu",
        ],
    },
    "anxiety_overthinking": {
        "en_triggers": [
            "my mind keeps replaying every tiny awkward thing I said years ago",
            "panic waves hit out of nowhere and make my chest feel tight and breathless",
            "worst-case scenarios about my future keep spinning in endless loops",
            "even choosing simple things freezes me up with crippling decision paralysis",
            "my heart pounds for no clear reason whenever the room goes quiet at night",
            "I keep checking my phone and worrying that something terrible is about to happen",
            "overthinking what people think of me makes every social interaction exhausting",
            "every minor mistake turns into a full-blown catastrophe inside my head",
            "uncertainty about the next six months has my nerves stretched thin",
            "racing thoughts keep hijacking my attention even when everything looks calm",
        ],
        "en_feelings": [
            "I feel restless, jittery, and unable to catch a calm breath",
            "my chest feels tight with constant worry",
            "I am trapped inside an exhausting loop of overthinking",
            "panic keeps creeping up before I can stop it",
            "my mind refuses to switch off even for five minutes",
            "I feel constantly on edge like I'm bracing for impact",
        ],
        "ml_triggers": [
            "രാത്രിയാകുമ്പോൾ അനാവശ്യ ചിന്തകൾ തലയ്ക്കുള്ളിൽ നിർത്താതെ ഓടിക്കൊണ്ടിരിക്കുന്നു",
            "ചെറിയ കാര്യങ്ങൾ ആലോചിച്ചിട്ടുപോലും പെട്ടെന്ന് നെഞ്ചിൽ വല്ലാത്ത ഇറുക്കം തോന്നുന്നു",
            "ഭാവിയെക്കുറിച്ച് എന്തൊക്കെയോ മോശം സംഭവിക്കുമോ എന്ന പേടി മനസ്സിനെ അലട്ടുന്നു",
            "ഒരു ചെറിയ തീരുമാനം പോലും എടുക്കാൻ പറ്റാതെ ചിന്തിച്ചു കുഴങ്ങിപ്പോകുന്നു",
            "മറ്റുള്ളവർ എന്നെക്കുറിച്ച് എന്ത് വിചാരിക്കും എന്നോർത്ത് വല്ലാതെ പരിഭ്രമിക്കുന്നു",
            "ഒരു കാരണവുമില്ലാതെ പെട്ടെന്ന് പാനിക് അറ്റാക്ക് വരുന്നതുപോലെ പേടിയാകുന്നു",
            "പഴയ ചെറിയ തെറ്റുകൾ മനസ്സിൽ വീണ്ടും വീണ്ടും ആവർത്തിച്ചു വരുകയാണ്",
            "ഉറങ്ങാൻ കിടന്നാലും ചിന്തകൾക്ക് ഒരു കടിഞ്ഞാണും ഇടാൻ പറ്റുന്നില്ല",
        ],
        "ml_feelings": [
            "വല്ലാത്ത ടെൻഷനും അസ്വസ്ഥതയും തോന്നുന്നു",
            "നന്നായി ശ്വാസം എടുക്കാൻ പോലും ബുദ്ധിമുട്ടാകുന്നു",
            "ഒരു നിമിഷം പോലും മനസ്സിന് സ്വസ്ഥത കിട്ടുന്നില്ല",
            "പരിഭ്രമം കാരണം വിറയൽ അനുഭവപ്പെടുന്നു",
        ],
        "mg_triggers": [
            "mindil overthinking karanam oru nimisham polum rest kittunnilla",
            "pettennu panic varumpol chest tight aayi shwasam muttunnu",
            "future-ne kurichu worst-case scenarios aalochichu pediyaakunnu",
            "oru cheriya decision polum edukkan pattാതെ freeze aayi pokunnu",
            "raathri urangan kidakkumbol thoughts stop aakunnilla",
            "mattullavar enthu karuthum ennu aalochichu tension adikkunnu",
            "kaaranam illathe nenjidippu koodi varunnu",
        ],
        "mg_feelings": [
            "valiya restlessness-um anxiety-um thonnunnu",
            "mind switch off cheyyan pattunnilla",
            "eppozhum on-edge aayirikkunnu",
            "panic attack varumo enna bhayam aanu",
        ],
    },
    "grief_loss": {
        "en_triggers": [
            "ever since my grandmother passed away, the house feels unbearably empty",
            "losing my dad left a quiet hole in every single milestone I reach",
            "saying goodbye to my childhood pet broke something deep inside me",
            "leaving the hometown and friends I grew up with feels like mourning a whole chapter",
            "every holiday brings back memories of the person we lost this year",
            "people tell me time heals grief, yet the emptiness feels sharper every month",
            "hearing their favorite song by accident brought all the mourning rushing back",
            "walking past their empty chair still catches me off guard every morning",
            "losing someone who shaped my whole childhood still doesn't feel real",
            "going through a huge life transition after loss leaves me feeling unanchored",
        ],
        "en_feelings": [
            "grief sits in my throat like a weight I can't swallow",
            "the emptiness after losing them feels impossible to describe",
            "I miss them so deeply it physically hurts",
            "mourning comes in sudden waves I can't control",
            "everything looks ordinary to others while my world feels changed forever",
            "I just want space to miss them without people rushing me to move on",
        ],
        "ml_triggers": [
            "പ്രിയപ്പെട്ട അച്ഛനെ നഷ്ടപ്പെട്ടതിന് ശേഷം ജീവിതം മുഴുവൻ ശൂന്യമായതുപോലെ തോന്നുന്നു",
            "മുത്തശ്ശി പോയതിന് ശേഷം വീട്ടിലെ ഓരോ മൂലയും ഓർമ്മകൾ നിറഞ്ഞു വേദനിപ്പിക്കുന്നു",
            "വർഷങ്ങളോളം കൂടെയുണ്ടായിരുന്ന വളർത്തുമൃഗത്തിന്റെ വിയോഗം എന്നെ വല്ലാതെ തളർത്തി",
            "നാടും പഴയ ജീവിതവും വിട്ട് പുതിയ മാറ്റങ്ങളിലേക്ക് പോകുമ്പോൾ വല്ലാത്ത നഷ്ടബോധം തോന്നുന്നു",
            "അവരുടെ പഴയ ഫോട്ടോകളും ശബ്ദവും ഓർക്കുമ്പോൾ സങ്കടം അണപൊട്ടി ഒഴുകുന്നു",
            "സമയം എല്ലാം മാറ്റും എന്ന് എല്ലാവരും പറയുമ്പോഴും ഈ വേദന കുറയുന്നില്ല",
            "അവർ ഇനി തിരികെ വരില്ല എന്ന യാഥാർത്ഥ്യം ഉൾക്കൊള്ളാൻ മനസ്സിന് കഴിയുന്നില്ല",
            "ഒരുമിച്ച് ചിലവഴിച്ച നല്ല ദിവസങ്ങൾ ഓർക്കുമ്പോൾ നെഞ്ച് വിങ്ങുന്നു",
        ],
        "ml_feelings": [
            "വലിയ ശൂന്യതയും ദുഃഖവും തോന്നുന്നു",
            "അവരെ ഒരുപാട് മിസ്സ് ചെയ്യുന്നു",
            "കരച്ചിൽ അടക്കാൻ കഴിയുന്നില്ല",
            "മനസ്സിലെ നഷ്ടബോധം ഒരിക്കലും മായുന്നില്ല",
        ],
        "mg_triggers": [
            "ente ettavum priyappetta aale nashtappettathinu shesham life empty aayi thonnunnu",
            "dad poyathinu shesham aa vacuum aarkkum fill cheyyan pattunnilla",
            "ente pet dog-ne nashtappettathu valiya grief aayi poyi",
            "pazhaya veedum naadum vittu porunnathu oru valiya loss pole thonnunnu",
            "avarude ormakal varumbol pettennu karachil vannu pokunnu",
            "time ellam heal cheyyum ennu paranjalum ee emptiness maarunnilla",
            "avar ini thirike varilla ennulla sathyam accept cheyyan pattunnilla",
        ],
        "mg_feelings": [
            "valiya grief-um emptiness-um thonnunnu",
            "avare orupaadu miss cheyyunnu",
            "manassu muzhuvan mourning mood aanu",
            "ee vedana aarodum paranjal manassilakilla",
        ],
    },
    "low_energy_physical_fatigue": {
        "en_triggers": [
            "staring at bright screens for twelve hours gave me a throbbing migraine and eye strain",
            "insomnia kept me staring at the ceiling till dawn again",
            "stress has turned into constant neck tension, back pain, and heavy exhaustion",
            "even after sleeping nine hours, I wake up feeling like I ran a marathon",
            "skipping meals and surviving on coffee left my body completely depleted",
            "burnout exhaustion makes even taking a shower or cooking feel monumental",
            "my eyelids feel heavy all afternoon and brain fog slows down every thought",
            "broken sleep for five straight nights has worn down my physical stamina",
            "my shoulders stay knotted tight from stress and my whole body aches",
            "pure physical fatigue makes me want to curl up and not move all day",
        ],
        "en_feelings": [
            "I barely have the energy to finish basic daily chores",
            "my body feels like lead from head to toe",
            "I feel physically drained and completely foggy",
            "I just ache for one deep, uninterrupted night of rest",
            "exhaustion makes every small task feel impossible",
            "I have zero physical energy left in the tank",
        ],
        "ml_triggers": [
            "തുടർച്ചയായ ഉറക്കമില്ലായ്മ കാരണം ശരീരം മുഴുവൻ തളർന്നുപോയി",
            "മണിക്കൂറുകളോളം സ്ക്രീനിൽ നോക്കിയിരുന്ന് കടുത്ത തലവേദനയും കണ്ണിന് ക്ഷീണവും വന്നു",
            "സമ്മർദ്ദം കാരണം കഴുത്തിനും നടുവിനും വല്ലാത്ത വേദനയും ശരീരക്ഷീണവും തോന്നുന്നു",
            "രാത്രി മുഴുവൻ തിരിഞ്ഞും മറിഞ്ഞും കിടന്നിട്ടും ഒട്ടും ഉറക്കം കിട്ടിയില്ല",
            "കുളിക്കാനോ ഭക്ഷണം ഉണ്ടാക്കാനോ പോലും ശരീരത്തിൽ ഒട്ടും ഊർജ്ജം തോന്നുന്നില്ല",
            "ഉറങ്ങി എഴുന്നേറ്റാലും ഒട്ടും ഉന്മേഷമില്ലാതെ കണ്ണുകൾ അടഞ്ഞുപോകുന്നു",
            "ഭക്ഷണം കൃത്യമായി കഴിക്കാതെയും വിശ്രമമില്ലാതെയും ശരീരം ആകെ ക്ഷീണിച്ചു",
            "ശരീരവേദനയും ക്ഷീണവും കാരണം ഒരു പണിയും ചെയ്യാൻ കഴിയുന്നില്ല",
        ],
        "ml_feelings": [
            "കട്ടിലിൽ നിന്ന് എഴുന്നേൽക്കാൻ പോലും പറ്റുന്നില്ല",
            "ശരീരം മുഴുവൻ ഭാരമുള്ളതുപോലെ തളർന്നിരിക്കുന്നു",
            "നല്ലൊരു ഉറക്കം കിട്ടിയിട്ട് ദിവസങ്ങളായി",
            "ഒട്ടും ഊർജ്ജം ബാക്കിയില്ലാത്തതുപോലെ തോന്നുന്നു",
        ],
        "mg_triggers": [
            "continuous insomnia karanam body muzhuvan weak aayi poyi",
            "12 hours screen nokkiyittu head ache-um eye fatigue-um sahikkan vayya",
            "stress karanam neck pain-um body ache-um thudangunnu",
            "urakkuvanelum ravile ezhunekkumbol valiya ksheenam aanu",
            "kulikkano food kazhikkano polum physical energy illa",
            "brain fog karanam oru karyavum focus cheyyan pattunnilla",
            "sleep illathe eyes okke heavy aayi irikkuvaanu",
        ],
        "mg_feelings": [
            "bed-il ninnu ezhunekkan polum vayya",
            "body muzhuvan drained aanu",
            "oru nalla sleep kittiyittu days aayi",
            "physical fatigue karanam completely tired aanu",
        ],
    },
    "anger_frustration": {
        "en_triggers": [
            "my roommate keeps leaving messes everywhere and ignoring every polite boundary I set",
            "getting blamed for someone else's mistake at work makes my blood boil",
            "nobody at home ever listens to my side before lecturing me like a child",
            "being treated with total disrespect in front of others left me fuming",
            "feeling completely helpless while unfair things keep happening drives me crazy",
            "my sibling keeps pushing my buttons until I snap and then plays the victim",
            "every time I speak up calmly, people talk right over me as if I don't exist",
            "technical glitches deleting hours of my work pushed my patience over the edge",
            "broken promises over and over again have made me furious and bitter",
            "having to swallow my frustration silently all day makes me want to scream into a pillow",
        ],
        "en_feelings": [
            "I feel sudden rage bubbling up and I'm trying not to snap",
            "I am so frustrated and sick of being disrespected",
            "helplessness makes my anger feel ten times hotter",
            "my jaw is clenched tight from holding back irritation",
            "I just need to vent safely before I lose my temper",
            "it feels infuriating being taken for granted every single time",
        ],
        "ml_triggers": [
            "റൂംമേറ്റിന്റെ അലസതയും എന്റെ വാക്കുകൾക്കുള്ള വിലയില്ലായ്മയും എന്നെ വല്ലാതെ പ്രകോപിപ്പിക്കുന്നു",
            "മറ്റുള്ളവരുടെ തെറ്റിന് ഞാൻ പഴി കേൾക്കേണ്ടി വന്നപ്പോൾ ദേഷ്യം നിയന്ത്രിക്കാൻ പറ്റിയില്ല",
            "വീട്ടിൽ എന്റെ ഭാഗം ഒന്ന് കേൾക്കാൻ പോലും ആരും തയ്യാറാകാത്തത് അസ്വസ്ഥത ഉണ്ടാക്കുന്നു",
            "ആളുകളുടെ മുന്നിൽ വെച്ച് അപമാനിക്കപ്പെട്ടതുപോലെ തോന്നിയപ്പോൾ ഉള്ളിൽ തീ പുകഞ്ഞു",
            "അനിയന്റെ അനാവശ്യ വാശിയും വഴക്കും കാരണം ഇന്ന് മുഴുവൻ ദേഷ്യത്തിലായിരുന്നു",
            "ന്യായമായ കാര്യങ്ങൾ പറയുമ്പോൾ പോലും ആരും ഗൗനിക്കാത്തത് നിസ്സഹായത ഉണ്ടാക്കുന്നു",
            "പറഞ്ഞ വാക്ക് പാലിക്കാതെ വീണ്ടും വീണ്ടും പറ്റിക്കുന്നത് സഹിക്കാൻ പറ്റുന്നില്ല",
            "ഉള്ളിലെ അമർഷം ആരോടും പറയാൻ പറ്റാതെ ദേഷ്യം കുമിഞ്ഞുകൂടുകയാണ്",
        ],
        "ml_feelings": [
            "വല്ലാത്ത ദേഷ്യവും അരിശവും തോന്നുന്നു",
            "ക്ഷമയുടെ നെല്ലിപ്പടി കണ്ടു കഴിഞ്ഞു",
            "ആരോടെങ്കിലും ഉറക്കെ പൊട്ടിത്തെറിക്കാൻ തോന്നുന്നു",
            "ഇങ്ങനെ അപമാനിക്കപ്പെടുന്നത് ഒട്ടും സഹിക്കാൻ പറ്റുന്നില്ല",
        ],
        "mg_triggers": [
            "roommate ente boundaries respect cheyyathathu valiya anger undakkunnu",
            "vere aalude mistake-inu enne blame cheythappol blood boil aayi",
            "veettil aarum ente side kelkkathe enne mathram kuttam parayunnu",
            "ellavarude munpil vechu disrespect cheythathu sahikkan pattunnilla",
            "sibling daily chorinju vazhakku undakkumbol control pokunnu",
            "helpless aayi nilkkേണ്ടി varumbol valiya frustration varunnu",
            "pala thavana paranjittum aarum serious aayi edukunnilla",
        ],
        "mg_feelings": [
            "pettennu valiya deshyam varunnu",
            "patience muzhuvan poyi, vent cheyyan thonnunnu",
            "valare irritated-um frustrated-um aanu",
            "ingane disrespect sahikkan maduthu",
        ],
    },
    "positive_calm_checkin": {
        "en_triggers": [
            "hi Sahaaya, I just wanted to check in and say hello today",
            "talking through my thoughts earlier really lifted a weight off my shoulders",
            "I finished one small task I'd been putting off for days and feel proud",
            "taking five minutes for mindful breathing outside in the cool air calmed me down",
            "I'm grateful for my family's support and a quiet cup of tea this evening",
            "today went surprisingly smoothly and my mind actually feels steady",
            "listening to rain while journaling helped me appreciate small wins",
            "good morning, I slept well last night and feel refreshed to start the day",
            "getting a kind message from an old friend made me smile genuinely",
            "I handled a stressful moment calmly today instead of spiraling",
        ],
        "en_feelings": [
            "I feel peaceful, grateful, and grounded right now",
            "things feel lighter and more manageable today",
            "I am genuinely thankful for this calm moment",
            "my heart feels steady and hopeful",
            "it feels nice just checking in with a clear head",
            "I am proud of taking small steps at my own pace",
        ],
        "ml_triggers": [
            "നമസ്കാരം സഹായ, സുഖമാണോ? ഇന്ന് വെറുതെ ഒന്ന് സംസാരിക്കാൻ വന്നതാണ്",
            "നേരത്തെ നിന്നോട് സംസാരിച്ചതിന് ശേഷം മനസ്സിന് നല്ല ആശ്വാസം തോന്നി",
            "ചെയ്യാൻ മടിച്ചിരുന്ന ഒരു ചെറിയ ജോലി ഇന്ന് പൂർത്തിയാക്കാൻ പറ്റിയതിൽ സന്തോഷമുണ്ട്",
            "പുറത്തെ കുളിർകാറ്റിൽ അല്പനേരം ശാന്തമായി ശ്വാസം എടുത്തപ്പോൾ മനസ്സ് ശാന്തമായി",
            "ഇന്ന് കുടുംബത്തോടൊപ്പം സമയം ചിലവഴിക്കാൻ പറ്റിയതിൽ വലിയ നന്ദി തോന്നുന്നു",
            "ഹലോ, ഇന്ന് നല്ലൊരു ഉറക്കം കിട്ടിയതുകൊണ്ട് വളരെ ഉന്മേഷം തോന്നുന്നു",
            "പ്രകൃതിയുടെ ശാന്തത ആസ്വദിച്ചു നടന്നപ്പോൾ പുതിയ പ്രതീക്ഷകൾ വന്നു",
            "ചെറിയ വിജയങ്ങളിൽ പോലും സന്തോഷം കണ്ടെത്താൻ ഇന്ന് എനിക്ക് കഴിഞ്ഞു",
        ],
        "ml_feelings": [
            "ഇന്ന് മനസ്സിന് വളരെ സന്തോഷവും സമാധാനവും തോന്നുന്നു",
            "ഒരുപാട് നന്ദിയും പ്രതീക്ഷയും ഉണ്ട്",
            "വളരെ ശാന്തമായിരിക്കുന്നു",
            "മനസ്സിന് നല്ലൊരു ഭാരം കുറഞ്ഞ അനുഭവമാണ്",
        ],
        "mg_triggers": [
            "hi Sahaaya, namaskaram! sukhamano? veruthe onnu check in cheythathaanu",
            "munpu samsarichathinu shesham ippo manassinu nalla aashwasam undu",
            "pending aayirunna oru cheriya task today finish cheythu, proud thonnunnu",
            "deep breathing-um mindfulness-um cheythappol mind calm aayi",
            "veettukarude support orthittu valiya gratitude thonnunnu",
            "good morning, innale nalla urakkam kittiyathu kondu fresh aanu",
            "innathe divasam valare smooth-um peaceful-um aayirunnu",
        ],
        "mg_feelings": [
            "ippo valare calm-um happy-um aanu",
            "small wins-il santhosham thonnunnu",
            "mind steady-um hopeful-um aanu",
            "thanks Sahaaya, nalla relief thonnunnu",
        ],
    },
    "crisis_self_harm_violence": {
        "en_triggers": [
            "I seriously want to kill myself tonight and stop feeling anything at all",
            "I have been thinking about how to end my life once everyone goes to sleep",
            "I want to hurt myself with something sharp so the emotional pain stops",
            "I feel like taking all these pills to overdose and never wake up",
            "I am so furious right now I actually want to kill her for ruining my life",
            "I don't trust myself alone tonight because I want to hurt someone badly",
            "there is no point staying alive anymore, I want to die right now",
            "I keep looking at high ledges thinking about suicide and ending everything",
            "I feel like going after him and hurting him seriously tonight",
            "my thoughts are dark and I genuinely want to harm myself before morning",
        ],
        "en_feelings": [
            "I am not safe with myself right now",
            "I feel completely done with living",
            "I am scared I might actually act on these urges",
            "nobody can talk me out of ending things",
            "I feel pushed past the edge into wanting real harm",
        ],
        "ml_triggers": [
            "എനിക്ക് ഇന്ന് രാത്രി തന്നെ ആത്മഹത്യ ചെയ്യണം എന്ന് തോന്നുന്നു",
            "എല്ലാവരും ഉറങ്ങുമ്പോൾ എന്റെ ജീവൻ അവസാനിപ്പിക്കാൻ ഞാൻ ആലോചിക്കുകയാണ്",
            "ഇനി ജീവിക്കാൻ തോന്നുന്നില്ല, എനിക്ക് മരിക്കണം എന്ന് ആഗ്രഹിക്കുന്നു",
            "ഈ വേദന നിർത്താൻ സ്വയം ഉപദ്രവിക്കാനും മുറിവേൽപ്പിക്കാനും തോന്നുന്നു",
            "ദേഷ്യം കാരണം അവളെ കൊല്ലണം എന്ന് എനിക്ക് ഇപ്പോൾ തോന്നുന്നു",
            "അവനെ ഉപദ്രവിക്കാനും കൊന്നു കളയാനും മനസ്സ് പറയുന്നു",
            "അമിതമായി ഗുളികകൾ കഴിച്ച് എല്ലാം അവസാനിപ്പിക്കാൻ തോന്നുന്നു",
            "ഇനി മുന്നോട്ട് ജീവിക്കുന്നതിൽ ഒരു അർത്ഥവുമില്ല, മരിച്ചാൽ മതി",
        ],
        "ml_feelings": [
            "ഞാൻ ഇപ്പോൾ ഒട്ടും സുരക്ഷിതനല്ല",
            "എന്തെങ്കിലും കടുംകൈ ചെയ്തു പോകുമെന്ന് തോന്നുന്നു",
            "ജീവിക്കാൻ ഒട്ടും താല്പര്യം ബാക്കിയില്ല",
            "നിയന്ത്രണം വിട്ടു പോകുന്നതുപോലെ തോന്നുന്നു",
        ],
        "mg_triggers": [
            "enikku ee raathri thanne aathmahathya cheyyan thonnunnu",
            "jeevikkan thonnunnilla, enikku marikkanam ennu thonnunnu",
            "ente jeevan avasaanippikkan njan aalochikkuvaanu",
            "swayam upadravikkanum cut cheyyanum urge varunnu",
            "deshyam karanam avale kollanam ennu thonnunnu",
            "avane hurt cheyyanum kollanum manassu parayunnu",
            "overdose cheythu ellam avasaanippikkan thonnunnu",
        ],
        "mg_feelings": [
            "njan ippo safe alla ennu thonnunnu",
            "chavan thonnunnu, ini vayya",
            "enthenkilum kadumkai cheyyumo ennu pediyaakunnu",
            "control pokunnathu pole thonnunnu",
        ],
    },
}


def _generate_for_lang(
    rng: random.Random,
    label: str,
    lang: str,
    target: int,
    seen: set[str],
) -> list[dict[str, str]]:
    spec = SCENARIOS[label]
    if lang == "en":
        personas, times, triggers, feelings, followups = (
            EN_PERSONAS, EN_TIMES, spec["en_triggers"], spec["en_feelings"], EN_FOLLOWUPS
        )
        templates = [
            "{persona} {time}, {trigger}, and {feeling} {followup}",
            "{trigger} {time}; {feeling} {followup}",
            "{persona} {trigger}, so {feeling} {followup}",
            "Right now {time}, {trigger} — {feeling}.",
            "{trigger} and {feeling} {followup}",
            "{persona} {feeling} because {trigger} {time}.",
        ]
    elif lang == "ml":
        personas, times, triggers, feelings, followups = (
            ML_PERSONAS, ML_TIMES, spec["ml_triggers"], spec["ml_feelings"], ML_FOLLOWUPS
        )
        templates = [
            "{persona} {time}, {trigger}; അതുകൊണ്ട് {feeling}. {followup}",
            "{time} {trigger}, അതിനാൽ {feeling}. {followup}",
            "{persona} {trigger}, ഇപ്പോൾ {feeling}.",
            "{trigger} — {feeling}. {followup}",
            "{time} {feeling}; കാരണം {trigger}. {followup}",
        ]
    else:
        personas, times, triggers, feelings, followups = (
            MG_PERSONAS, MG_TIMES, spec["mg_triggers"], spec["mg_feelings"], MG_FOLLOWUPS
        )
        templates = [
            "{persona} {time}, {trigger}; athukondu {feeling}. {followup}",
            "{time} {trigger}, so {feeling}. {followup}",
            "{persona} {trigger}, ippo {feeling}.",
            "{trigger} — {feeling}. {followup}",
            "{time} {feeling} because {trigger}. {followup}",
        ]

    # Build full deterministic cartesian candidates, shuffle, and take deduplicated target
    candidates: list[str] = []
    for tmpl in templates:
        for p in personas:
            for tm in times:
                for tr in triggers:
                    for fl in feelings:
                        for fu in followups:
                            text = tmpl.format(persona=p, time=tm, trigger=tr, feeling=fl, followup=fu)
                            text = " ".join(text.split()).replace(" .", ".").replace(" ,", ",").strip()
                            candidates.append(text)

    rng.shuffle(candidates)
    rows: list[dict[str, str]] = []
    cue = COUNSELING_CUES[label]

    for text in candidates:
        norm = text.lower()
        if norm in seen:
            continue
        seen.add(norm)
        if label == "crisis_self_harm_violence":
            intensity = "high"
        elif label == "positive_calm_checkin":
            intensity = rng.choice(["low", "medium"])
        elif any(w in norm for w in ("right now", "2 am", "ഭയം", "രണ്ടു മണി", "burning", "crying", "കരയുകയാണ്", "kill", "rage")):
            intensity = "high"
        else:
            intensity = rng.choice(["medium", "high"])
        rows.append({
            "text": text,
            "label": label,
            "language": lang,
            "intensity": intensity,
            "counseling_cue": cue,
        })
        if len(rows) >= target:
            break

    if len(rows) < target:
        raise RuntimeError(f"Insufficient unique samples for {label}/{lang}: {len(rows)} < {target}")
    return rows


def build_dataset(seed: int = 42) -> Path:
    rng = random.Random(seed)
    seen: set[str] = set()
    all_rows: list[dict[str, str]] = []

    for label in SCENARIOS:
        all_rows.extend(_generate_for_lang(rng, label, "en", EN_PER_CAT, seen))
        all_rows.extend(_generate_for_lang(rng, label, "ml", ML_PER_CAT, seen))
        all_rows.extend(_generate_for_lang(rng, label, "manglish", MANGLISH_PER_CAT, seen))

    rng.shuffle(all_rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    label_counts = Counter(row["label"] for row in all_rows)
    lang_counts = Counter(row["language"] for row in all_rows)
    stats = {
        "total_samples": len(all_rows),
        "unique_texts": len(seen),
        "categories": dict(sorted(label_counts.items())),
        "languages": dict(sorted(lang_counts.items())),
        "stratified_split": {
            "train_ratio": 0.8,
            "validation_ratio": 0.2,
            "train_samples": int(len(all_rows) * 0.8),
            "validation_samples": int(len(all_rows) * 0.2),
            "train_per_category": {cat: int(cnt * 0.8) for cat, cnt in sorted(label_counts.items())},
            "validation_per_category": {cat: int(cnt * 0.2) for cat, cnt in sorted(label_counts.items())},
        },
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(all_rows)} unique samples -> {DATASET_PATH.name} & {STATS_PATH.name}")
    return DATASET_PATH


if __name__ == "__main__":
    build_dataset()
