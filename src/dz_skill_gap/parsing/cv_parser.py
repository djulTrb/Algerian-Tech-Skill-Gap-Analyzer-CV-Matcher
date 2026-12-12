import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from dz_skill_gap.data.filters import detect_language
from dz_skill_gap.taxonomy.builder import fold_skill_key

_HEADING_MAP: dict[str, str] = {
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "skills and tools": "skills",
    "technical expertise": "skills",
    "languages and skills": "skills",
    "competences": "skills",
    "competences cles": "skills",
    "competences informatiques": "skills",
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
    "experiences professionnelle": "experience",
    "experiences professionnelles": "experience",
    "experience professionnelles": "experience",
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
    "formation et diplome": "education",
    "formations et diplomes": "education",
    "formation et certification": "education",
    "formations et certifications": "education",
    "etudes": "education",
    "diplomes": "education",
    "cursus": "education",
}
_HEADING_TRIM_RE = re.compile(r"[:\-\s•|]+")
_SPACED_LETTERS_RE = re.compile(r"^(?:[a-z]\s+){3,}[a-z]$")
_BULLET_GLYPHS = ("\uf0b7", "\uf0a7", "\uf076", "\uf0d8")

_Block = tuple[float, float, float, float, str]


@dataclass(frozen=True)
class ParsedCV:
    """Segmented CV text and detected primary language."""

    raw_text: str
    sections: dict[str, str]
    language: str


def _clean_block_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    for glyph in _BULLET_GLYPHS:
        normalized = normalized.replace(glyph, "-")
    return normalized.strip()


def _order_two_column_blocks(blocks: list[_Block], width: float) -> list[_Block]:
    narrow = [b for b in blocks if (b[2] - b[0]) < 0.65 * width]
    left = [b for b in narrow if ((b[0] + b[2]) / 2.0) < 0.48 * width]
    right = [b for b in narrow if b[0] >= 0.40 * width and ((b[0] + b[2]) / 2.0) >= 0.48 * width]
    if len(left) < 3 or len(right) < 3:
        return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    col_ids = {id(b) for b in left} | {id(b) for b in right}
    wide = [b for b in blocks if id(b) not in col_ids]
    min_col_y = min(b[1] for b in [*left, *right])
    top_wide = sorted((b for b in wide if b[1] < min_col_y), key=lambda b: (b[1], b[0]))
    bot_wide = sorted((b for b in wide if b[1] >= min_col_y), key=lambda b: (b[1], b[0]))
    left_sorted = sorted(left, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    right_sorted = sorted(right, key=lambda b: (round(b[1], 1), round(b[0], 1)))
    return [*top_wide, *left_sorted, *right_sorted, *bot_wide]


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract column-ordered, accent-normalized plain text from a PDF CV."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"CV file not found: {pdf_path}")
    pages: list[str] = []
    with pymupdf.open(pdf_path) as document:  # type: ignore[no-untyped-call]
        for page in document:
            raw_blocks = page.get_text("blocks")
            blocks: list[_Block] = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]), _clean_block_text(str(b[4])))
                for b in raw_blocks
                if int(b[6]) == 0 and str(b[4]).strip()
            ]
            width = float(page.rect.width) if page.rect.width > 0 else 595.0
            ordered = _order_two_column_blocks(blocks, width)
            page_text = "\n".join(b[4] for b in ordered if b[4])
            if page_text:
                pages.append(page_text)
    return "\n".join(pages)


def _match_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 55:
        return None
    normalized = _HEADING_TRIM_RE.sub(" ", fold_skill_key(stripped)).strip()
    if _SPACED_LETTERS_RE.match(normalized):
        normalized = normalized.replace(" ", "")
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
