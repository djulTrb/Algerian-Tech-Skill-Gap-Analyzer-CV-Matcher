import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from dz_skill_gap.taxonomy.aliases import (
    AMBIGUOUS_BARE_LABELS,
    CURATED_TECH_SPECS,
    EXTENSION_URI_PREFIX,
    is_umbrella_label,
)
from dz_skill_gap.taxonomy.dz_enterprise_specs import CuratedSkillSpec

_WHITESPACE_RE = re.compile(r"\s+")
_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")


@dataclass(frozen=True)
class CanonicalSkill:
    """Unified bilingual skill record keyed by canonical URI."""

    skill_uri: str
    label_en: str
    label_fr: str
    alt_labels: tuple[str, ...]
    aliases: tuple[str, ...]
    is_digital: bool
    source: str
    is_umbrella: bool = False


def normalize_skill_text(text: str) -> str:
    """Normalize whitespace and casing while preserving Unicode letters."""
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text).strip().lower())


def fold_skill_key(text: str) -> str:
    """Normalize text and strip combining diacritics for accent-tolerant lookup."""
    decomposed = unicodedata.normalize("NFKD", normalize_skill_text(text))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _split_alt_labels(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    seen: list[str] = []
    for line in raw.splitlines():
        cleaned = _WHITESPACE_RE.sub(" ", line.strip())
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _deduplicate_esco_frame(csv_path: Path) -> dict[str, tuple[str, tuple[str, ...]]]:
    frame = pl.read_csv(
        csv_path,
        columns=["conceptUri", "preferredLabel", "altLabels"],
        infer_schema_length=10000,
    )
    records: dict[str, tuple[str, tuple[str, ...]]] = {}
    for uri, label, alts in frame.iter_rows():
        if not uri or not label:
            continue
        uri_str = str(uri).strip()
        label_str = _WHITESPACE_RE.sub(" ", str(label).strip())
        parsed_alts = _split_alt_labels(str(alts) if alts is not None else None)
        if uri_str not in records:
            records[uri_str] = (label_str, parsed_alts)
            continue
        existing_label, existing_alts = records[uri_str]
        merged = tuple(dict.fromkeys((*existing_alts, *parsed_alts)))
        records[uri_str] = (existing_label, merged)
    return records


def _load_digital_uris(esco_dir: Path) -> set[str]:
    digital_uris: set[str] = set()
    for name in ("digitalSkillsCollection_en.csv", "digCompSkillsCollection_en.csv"):
        csv_path = esco_dir / "en" / name
        if csv_path.exists():
            frame = pl.read_csv(csv_path, columns=["conceptUri"], infer_schema_length=10000)
            digital_uris.update(str(u).strip() for u in frame["conceptUri"].drop_nulls().to_list())
    return digital_uris


def _curated_specs_by_esco_label() -> dict[str, CuratedSkillSpec]:
    return {
        fold_skill_key(spec.esco_label_en): spec
        for spec in CURATED_TECH_SPECS
        if spec.esco_label_en is not None
    }


def _safe_stripped_parenthetical(label: str) -> str | None:
    base = _PAREN_SUFFIX_RE.sub("", label).strip()
    if not base or base.lower() == label.lower():
        return None
    folded = fold_skill_key(base)
    if len(folded) < 3 or folded in AMBIGUOUS_BARE_LABELS:
        return None
    return base


def _build_esco_aliases(
    label_en: str,
    label_fr: str,
    is_digital: bool,
    spec: CuratedSkillSpec | None,
) -> list[str]:
    aliases: list[str] = list(spec.aliases) if spec is not None else []
    if not is_digital:
        return list(dict.fromkeys(aliases))
    for label in (label_en, label_fr):
        base = _safe_stripped_parenthetical(label)
        if base is not None:
            aliases.append(base)
    return list(dict.fromkeys(aliases))


def _collect_esco_rows(
    en_records: dict[str, tuple[str, tuple[str, ...]]],
    fr_records: dict[str, tuple[str, tuple[str, ...]]],
    digital_uris: set[str],
) -> tuple[list[dict[str, object]], set[str]]:
    curated_by_label = _curated_specs_by_esco_label()
    matched_slugs: set[str] = set()
    rows: list[dict[str, object]] = []
    for uri, (label_en, alts_en) in en_records.items():
        label_fr, alts_fr = fr_records.get(uri, (label_en, ()))
        spec = curated_by_label.get(fold_skill_key(label_en))
        if spec is not None:
            matched_slugs.add(spec.slug)
        is_digital = uri in digital_uris or spec is not None
        aliases = _build_esco_aliases(label_en, label_fr, is_digital, spec)
        merged_alts = tuple(dict.fromkeys((*alts_en, *alts_fr)))
        rows.append(
            {
                "skill_uri": uri,
                "label_en": label_en,
                "label_fr": label_fr,
                "alt_labels": list(merged_alts),
                "aliases": aliases,
                "is_digital": is_digital,
                "is_umbrella": is_umbrella_label(label_en, label_fr),
                "source": "esco_v1.2.1",
            }
        )
    return rows, matched_slugs


def _append_extension_rows(
    rows: list[dict[str, object]],
    matched_slugs: set[str],
) -> None:
    for spec in CURATED_TECH_SPECS:
        if spec.slug in matched_slugs:
            continue
        rows.append(
            {
                "skill_uri": f"{EXTENSION_URI_PREFIX}{spec.slug}",
                "label_en": spec.label_en,
                "label_fr": spec.label_fr,
                "alt_labels": [],
                "aliases": list(dict.fromkeys(spec.aliases)),
                "is_digital": True,
                "is_umbrella": is_umbrella_label(spec.label_en, spec.label_fr),
                "source": "dz_tech_extension",
            }
        )


def build_canonical_skills(
    esco_dir: Path,
    output_path: Path = Path("data/processed/canonical_skills.parquet"),
) -> pl.DataFrame:
    """Merge ESCO EN/FR skills with curated tech aliases and write Parquet."""
    en_csv = esco_dir / "en" / "skills_en.csv"
    fr_csv = esco_dir / "fr" / "skills_fr.csv"
    if not en_csv.exists() or not fr_csv.exists():
        raise FileNotFoundError(f"Expected skills_en.csv and skills_fr.csv under {esco_dir}")
    en_records = _deduplicate_esco_frame(en_csv)
    fr_records = _deduplicate_esco_frame(fr_csv)
    digital_uris = _load_digital_uris(esco_dir)
    rows, matched_slugs = _collect_esco_rows(en_records, fr_records, digital_uris)
    _append_extension_rows(rows, matched_slugs)
    frame = pl.DataFrame(rows).sort("skill_uri")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(output_path)
    return frame


class SkillResolver:
    """Deterministic bilingual resolver mapping FR/EN labels and aliases to URIs."""

    def __init__(self, skills: list[CanonicalSkill]) -> None:
        self._by_uri: dict[str, CanonicalSkill] = {s.skill_uri: s for s in skills}
        self._lookup: dict[str, tuple[int, str]] = {}
        self._build_index(skills)

    def _register(self, term: str, priority: int, uri: str) -> None:
        key = fold_skill_key(term)
        if not key:
            return
        if priority < 5 and key in AMBIGUOUS_BARE_LABELS:
            return
        existing = self._lookup.get(key)
        if existing is None or priority > existing[0]:
            self._lookup[key] = (priority, uri)

    def _build_index(self, skills: list[CanonicalSkill]) -> None:
        for skill in skills:
            is_ext = skill.source == "dz_tech_extension"
            label_prio = 4 if is_ext else (3 if skill.is_digital else 2)
            self._register(skill.label_en, label_prio, skill.skill_uri)
            self._register(skill.label_fr, label_prio, skill.skill_uri)
            for alias in skill.aliases:
                self._register(alias, 5, skill.skill_uri)
            for alt in skill.alt_labels:
                self._register(alt, 1, skill.skill_uri)

    @classmethod
    def from_dataframe(cls, frame: pl.DataFrame) -> "SkillResolver":
        """Build a resolver from an in-memory canonical skills DataFrame."""
        cols = [
            "skill_uri",
            "label_en",
            "label_fr",
            "alt_labels",
            "aliases",
            "is_digital",
            "source",
        ]
        has_umbrella = "is_umbrella" in frame.columns
        if has_umbrella:
            cols.append("is_umbrella")
        skills: list[CanonicalSkill] = []
        for row in frame.select(cols).iter_rows():
            uri, label_en, label_fr, alt_labels, aliases, is_digital, source = row[:7]
            umb = bool(row[7]) if has_umbrella else is_umbrella_label(str(label_en), str(label_fr))
            skills.append(
                CanonicalSkill(
                    skill_uri=str(uri),
                    label_en=str(label_en),
                    label_fr=str(label_fr),
                    alt_labels=tuple(str(v) for v in (alt_labels or [])),
                    aliases=tuple(str(v) for v in (aliases or [])),
                    is_digital=bool(is_digital),
                    source=str(source),
                    is_umbrella=umb,
                )
            )
        return cls(skills)

    @classmethod
    def from_parquet(cls, parquet_path: Path) -> "SkillResolver":
        """Load a canonical skills Parquet file and return a SkillResolver."""
        return cls.from_dataframe(pl.read_parquet(parquet_path))

    def resolve(self, term: str) -> str | None:
        """Resolve an English, French, or alias skill surface form to a canonical URI."""
        entry = self._lookup.get(fold_skill_key(term))
        return entry[1] if entry is not None else None

    def get_skill(self, skill_uri: str) -> CanonicalSkill:
        """Return the CanonicalSkill record for a canonical URI."""
        return self._by_uri[skill_uri]

    def tech_skills(self) -> list[CanonicalSkill]:
        """Return all digital ESCO and tech-extension canonical skills."""
        return [s for s in self._by_uri.values() if s.is_digital]
