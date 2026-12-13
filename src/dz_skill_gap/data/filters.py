import hashlib
import re
from collections import Counter
from collections.abc import Sequence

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
    r"(?<![a-z0-9_+#.])("
    r"business develop\w*|after sales|réseaux? sociaux|social media|"
    r"community manager|génie civil|civil engineer|hvac|hse|chantier|"
    r"comptab\w*|pharmaceuti\w*|commercial\w*|vente|recrutement|"
    r"ressources humaines|marketing|copywriter|graphic designer|"
    r"tr[eé]sorerie|administration et finance|directeur financier|"
    r"contr[oô]leur de gestion"
    r")(?![a-z0-9_+#])"
)
_FINANCE_NON_TECH_RE = re.compile(
    r"(?<![a-z0-9_+#.])("
    r"tr[eé]sorerie|administration et finance|directeur financier|contr[oô]leur de gestion"
    r")(?![a-z0-9_+#])"
)
_CORE_ENG_STACK_RE = re.compile(
    r"(?<![a-z0-9_+#.])("
    r"python|java|javascript|typescript|c#|c\+\+|docker|kubernetes|k8s|"
    r"react|angular|next\.js|node\.js|spring|django|fastapi|linux|git|"
    r"aws|azure|postgresql|terraform|ansible"
    r")(?![a-z0-9_+#]|\.[a-z0-9])"
)
_TECH_TITLE_RE = re.compile(
    r"(?<![a-z0-9_+#.])("
    r"développeu\w*|developpeu\w*|developer\w*|"
    r"(?:software|web|mobile|application|logiciel|full\s+stack|back\s+end|front\s+end|it)\s+"
    r"(?:development|développement)|"
    r"développement\s+(?:web|mobile|logiciel|applicatif|informatique)|"
    r"software|full\s+stack|back\s+end|"
    r"front\s+end|devops|devsecops|data scientist|data engineer|"
    r"data analyst|machine learning|deep learning|ai engineer|cloud|"
    r"cybersécurité|cybersecurity|pentest|ethical hacker|sysadmin|"
    r"administrateur syst[eè]mes?|administrateur r[eé]seaux?|"
    r"syst[eè]mes? d['’]information|informaticien|informatique|logiciel|"
    r"erp|sap|odoo|windev|webdev|oracle|vmware|cisco|fortinet|"
    r"active directory|sharepoint|power bi|business intelligence|"
    r"scrum master|product owner|ui/ux|unity|java|python|typescript|"
    r"javascript|php|laravel|symfony|react|angular|vue\.?js|node\.?js|"
    r"nestjs|spring|dotnet|\.net|c#|c\+\+|sql|pl/sql|dba|database|"
    r"r[eé]seau et infrastructure|network engineer|datacom|it auditor|"
    r"it support|helpdesk|technicien informatique|security analyst|"
    r"qa engineer|bi analyst|site reliability|sre"
    r")(?![a-z0-9_+#]|\.[a-z0-9])"
)
_STACK_KEYWORD_RE = re.compile(
    r"(?<![a-z0-9_+#.])("
    r"python|java|javascript|typescript|c#|c\+\+|\.net|asp\.net|sql|"
    r"pl/sql|plsql|t\s*sql|postgresql|mysql|oracle|sql server|mongodb|"
    r"nosql|redis|docker|kubernetes|k8s|react|next\.js|nextjs|angular|"
    r"vue\.?js|vuejs|node\.?js|nodejs|nestjs|spring|hibernate|jsf|"
    r"django|fastapi|flask|php|laravel|symfony|aws|azure|gcp|linux|git|"
    r"gitlab|github|ci/cd|jenkins|ansible|terraform|vmware|cisco|ccna|"
    r"fortinet|active directory|windev|webdev|merise|uml|talend|odoo|"
    r"sap|power\s*bi|unity|flutter|react native|pytorch|tensorflow|"
    r"core banking|bgp|ospf|vlan|mpls|siem|soc"
    r")(?![a-z0-9_+#]|\.[a-z0-9])"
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


def _normalize_text_for_matching(text: str) -> str:
    return re.sub(r"[-_·,;()]+", " ", text.lower())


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
    if not title.strip() and not description.strip():
        return False
    if category in _TECH_CATEGORIES:
        return True
    norm_title = _normalize_text_for_matching(title)
    norm_combined = _normalize_text_for_matching(f"{title}\n{description}")
    title_is_tech = bool(_TECH_TITLE_RE.search(norm_title))
    title_is_non_tech = bool(_NON_TECH_TITLE_RE.search(norm_title))
    if title_is_non_tech and not title_is_tech:
        core_hits = {match.group(0) for match in _CORE_ENG_STACK_RE.finditer(norm_combined)}
        return len(core_hits) >= 3
    stack_hits = {match.group(0) for match in _STACK_KEYWORD_RE.finditer(norm_combined)}
    return title_is_tech or len(stack_hits) >= 2


def is_clean_catalog_role(title: str, description: str, skill_uris: Sequence[str]) -> bool:
    """Return True if a catalog role has a non-blank title, skills, and tech scope."""
    if not title.strip() or not skill_uris:
        return False
    norm_title = _normalize_text_for_matching(title)
    if _FINANCE_NON_TECH_RE.search(norm_title) and not _TECH_TITLE_RE.search(norm_title):
        return False
    return is_tech_job(title, None, description)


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
