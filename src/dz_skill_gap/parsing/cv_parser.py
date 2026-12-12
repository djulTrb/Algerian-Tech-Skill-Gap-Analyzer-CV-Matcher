import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from dz_skill_gap.data.filters import detect_language
from dz_skill_gap.taxonomy.builder import fold_skill_key

_HEADING_MAP: dict[str, str] = {
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "competences": "skills",
    "competences techniques": "skills",
    "savoir-faire": "skills",
    "technologies": "skills",
    "outils": "skills",
    "stack technique": "skills",
    "experience": "experience",
    "experiences": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "experience professionnelle": "experience",
    "experiences professionnelles": "experience",
    "parcours professionnel": "experience",
    "stage": "experience",
    "stages": "experience",
    "projects": "projects",
    "personal projects": "projects",
    "academic projects": "projects",
    "projets": "projects",
    "projets academiques": "projects",
    "projets personnels": "projects",
    "education": "education",
    "academic background": "education",
    "formation": "education",
    "formations": "education",
    "etudes": "education",
    "diplomes": "education",
    "cursus": "education",
}
_HEADING_TRIM_RE = re.compile(r"[:\-\s•|]+")


@dataclass(frozen=True)
class ParsedCV:
    """Segmented CV text and detected primary language."""

    raw_text: str
    sections: dict[str, str]
    language: str


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract plain text from all pages of a PDF CV using PyMuPDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"CV file not found: {pdf_path}")
    with pymupdf.open(pdf_path) as document:  # type: ignore[no-untyped-call]
        pages = [str(page.get_text("text")) for page in document]
    return "\n".join(page.strip() for page in pages if page.strip())


def _match_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 55:
        return None
    normalized = _HEADING_TRIM_RE.sub(" ", fold_skill_key(stripped)).strip()
    return _HEADING_MAP.get(normalized)


def segment_cv_sections(text: str) -> dict[str, str]:
    """Segment bilingual FR/EN CV text into canonical section buckets."""
    buckets: dict[str, list[str]] = {"header": []}
    current = "header"
    for raw_line in text.splitlines():
        heading = _match_heading(raw_line)
        if heading is not None:
            current = heading
            buckets.setdefault(current, [])
            continue
        cleaned = raw_line.strip()
        if cleaned:
            buckets.setdefault(current, []).append(cleaned)
    return {section: "\n".join(lines) for section, lines in buckets.items() if lines}


def parse_cv_text(text: str) -> ParsedCV:
    """Parse raw CV text into normalized sections and detected language."""
    return ParsedCV(
        raw_text=text,
        sections=segment_cv_sections(text),
        language=detect_language(text),
    )


def parse_cv(path: Path) -> ParsedCV:
    """Read a PDF or plain-text CV file and return structured sections."""
    if not path.exists():
        raise FileNotFoundError(f"CV file not found: {path}")
    if path.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(path)
    else:
        text = path.read_text(encoding="utf-8")
    return parse_cv_text(text)
