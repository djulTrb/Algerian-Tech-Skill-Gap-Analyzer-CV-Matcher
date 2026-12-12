import hashlib
import re
from collections import Counter

_TECH_CATEGORIES = frozenset(
    {"Full-stack Engineering", "Data & AI", "IT & Security", "Backend Engineering"}
)
_FR_MARKERS = frozenset(
    {
        "le",
        "la",
        "les",
        "des",
        "une",
        "dans",
        "avec",
        "pour",
        "poste",
        "profil",
        "expérience",
        "compétences",
        "nous",
        "vous",
        "être",
        "avoir",
        "sur",
        "et",
        "en",
        "de",
    }
)
_EN_MARKERS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "you",
        "will",
        "our",
        "experience",
        "skills",
        "required",
        "team",
        "work",
        "from",
        "this",
        "have",
        "are",
        "to",
        "of",
        "in",
        "on",
    }
)
_WORD_RE = re.compile(r"[a-zàâçéèêëîïôûùüÿñæœ]+")
_NON_TECH_TITLE_RE = re.compile(
    r"\b(business develop\w*|after sales|réseaux? sociaux|social media|"
    r"community manager|génie civil|civil engineer|hvac|hse|chantier|"
    r"comptab\w*|pharmaceuti\w*|commercial\w*|vente|recrutement|"
    r"ressources humaines|marketing|copywriter|graphic designer)\b"
)
_TECH_TITLE_RE = re.compile(
    r"\b(développ\w*|develop\w*|software|full[- ]?stack|back[- ]?end|"
    r"front[- ]?end|devops|devsecops|data scientist|data engineer|"
    r"data analyst|machine learning|deep learning|ai engineer|cloud|"
    r"cybersécurité|cybersecurity|pentest|ethical hacker|sysadmin|"
    r"administrateur syst[eè]mes?|administrateur r[eé]seaux?|"
    r"syst[eè]mes? d['’]information|informaticien|informatique|logiciel|"
    r"erp|sap|odoo|business intelligence|scrum master|product owner|"
    r"ui/ux|unity|java|python|typescript|javascript|php|laravel|react|"
    r"angular|vue\.?js|node\.?js|spring|dotnet|\.net|sql|dba|database|"
    r"r[eé]seau et infrastructure|network engineer|it support|helpdesk|"
    r"technicien informatique|security analyst|qa engineer|bi analyst|"
    r"site reliability|sre)\b"
)
_STACK_KEYWORD_RE = re.compile(
    r"\b(python|java|javascript|typescript|docker|kubernetes|sql|postgresql|"
    r"mysql|mongodb|react|angular|vue\.?js|spring|django|fastapi|flask|"
    r"aws|azure|linux|git|ci/cd|rest\s*api|erp|sap|odoo|power\s*bi|node\.?js)\b"
)
_CURATED_TECH_TERMS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern))
    for label, pattern in (
        ("sql", r"\bsql\b"),
        ("python", r"\bpython\b"),
        ("java", r"\bjava\b"),
        ("javascript", r"\bjavascript\b"),
        ("typescript", r"\btypescript\b"),
        ("erp", r"\berp\b"),
        ("sap", r"\bsap\b"),
        ("docker", r"\bdocker\b"),
        ("linux", r"\blinux\b"),
        ("git", r"\bgit\b"),
        ("react", r"\breact(?:\.?js)?\b"),
        ("angular", r"\bangular\b"),
        ("node.js", r"\bnode\.?js\b"),
        ("php", r"\bphp\b"),
        ("spring", r"\bspring(?:\s*boot)?\b"),
        ("power bi", r"\bpower\s*bi\b"),
        ("odoo", r"\bodoo\b"),
        ("aws", r"\baws\b"),
        ("kubernetes", r"\b(?:kubernetes|k8s)\b"),
        ("postgresql", r"\bpostgresql\b"),
        ("mysql", r"\bmysql\b"),
        ("laravel", r"\blaravel\b"),
        ("vue.js", r"\bvue\.?js\b"),
        (".net / c#", r"(?:\.net\b|\bc#)"),
        ("html / css", r"\b(?:html|css)\b"),
    )
)


def detect_language(text: str) -> str:
    """Classify text into 'fr', 'en', 'mixed', or 'other' using lexical markers."""
    tokens = _WORD_RE.findall(text.lower())
    fr_hits = sum(1 for token in tokens if token in _FR_MARKERS)
    en_hits = sum(1 for token in tokens if token in _EN_MARKERS)
    total_hits = fr_hits + en_hits
    if total_hits < 3:
        return "other"
    fr_share = fr_hits / total_hits
    if 0.25 <= fr_share <= 0.75:
        return "mixed"
    return "fr" if fr_share > 0.75 else "en"


def is_tech_job(title: str, category: str | None, description: str = "") -> bool:
    """Return True when a job posting represents a software, data, IT, or cloud role."""
    if category in _TECH_CATEGORIES:
        return True
    title_lower = title.lower()
    if _NON_TECH_TITLE_RE.search(title_lower):
        return False
    if _TECH_TITLE_RE.search(title_lower):
        return True
    stack_hits = {m.group(0) for m in _STACK_KEYWORD_RE.finditer(description.lower())}
    return len(stack_hits) >= 2


def assign_grouped_split(
    group_id: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> str:
    """Deterministically assign a group identifier to 'train', 'val', or 'test'."""
    digest = hashlib.sha256(group_id.encode("utf-8")).digest()
    unit_value = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if unit_value < train_ratio:
        return "train"
    if unit_value < train_ratio + val_ratio:
        return "val"
    return "test"


def extract_top_tech_terms(
    tech_texts: list[str],
    top_n: int = 25,
) -> tuple[tuple[str, int], ...]:
    """Count document frequencies of curated tech terms across job texts."""
    term_counts: Counter[str] = Counter()
    for text in tech_texts:
        lowered = text.lower()
        for label, pattern in _CURATED_TECH_TERMS:
            if pattern.search(lowered):
                term_counts[label] += 1
    return tuple(term_counts.most_common(top_n))
