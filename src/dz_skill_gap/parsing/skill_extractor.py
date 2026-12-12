import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from dz_skill_gap.data.filters import detect_language, is_tech_job
from dz_skill_gap.parsing.cv_parser import ParsedCV
from dz_skill_gap.taxonomy.aliases import AMBIGUOUS_BARE_LABELS, CURATED_TECH_SPECS
from dz_skill_gap.taxonomy.builder import CanonicalSkill, SkillResolver, fold_skill_key

_SHORT_ALLOWED = frozenset({"c#", "bi", "ml", "dl", "tf", "js", "ts", "py"})
_CURATED_LABELS_FOLDED = (
    frozenset(fold_skill_key(alias) for spec in CURATED_TECH_SPECS for alias in spec.aliases)
    | frozenset(fold_skill_key(spec.label_en) for spec in CURATED_TECH_SPECS)
    | frozenset(fold_skill_key(spec.label_fr) for spec in CURATED_TECH_SPECS)
)


@dataclass(frozen=True)
class MarketDemandStats:
    """Aggregated Algerian tech skill frequencies and role co-occurrence edges."""

    total_tech_postings: int
    skill_counts: dict[str, int]
    role_skill_edges: tuple[tuple[str, str, int], ...] = ()

    def frequency(self, skill_uri: str) -> float:
        """Return the share of Algerian tech postings requesting skill_uri."""
        if self.total_tech_postings <= 0:
            return 0.0
        return self.skill_counts.get(skill_uri, 0) / self.total_tech_postings


@dataclass(frozen=True)
class ExtractedSkill:
    """Canonical skill extracted from a CV with Algerian demand metadata."""

    skill_uri: str
    label_en: str
    label_fr: str
    matched_term: str
    sections: tuple[str, ...]
    dz_postings_count: int
    dz_market_frequency: float
    is_umbrella: bool = False


def _is_indexable_term(term: str, is_curated: bool) -> bool:
    if not term or term in AMBIGUOUS_BARE_LABELS:
        return False
    if len(term) < 3 and term not in _SHORT_ALLOWED:
        return False
    if is_curated:
        return True
    return len(term) >= 4 and len(term.split()) <= 4


def _collect_skill_terms(skill: CanonicalSkill) -> list[tuple[str, str]]:
    is_curated = (
        skill.source == "dz_tech_extension"
        or fold_skill_key(skill.label_en) in _CURATED_LABELS_FOLDED
    )
    candidates = [*skill.aliases, skill.label_en, skill.label_fr]
    collected: list[tuple[str, str]] = []
    for raw_term in candidates:
        key = fold_skill_key(raw_term)
        if _is_indexable_term(key, is_curated=is_curated):
            collected.append((key, raw_term))
    return collected


class HybridSkillExtractor:
    """Boundary-aware bilingual skill extractor backed by canonical taxonomy URIs."""

    def __init__(self, resolver: SkillResolver) -> None:
        self._resolver = resolver
        self._patterns: tuple[tuple[str, str, bool, re.Pattern[str]], ...] = self._compile(resolver)

    def _compile(
        self,
        resolver: SkillResolver,
    ) -> tuple[tuple[str, str, bool, re.Pattern[str]], ...]:
        term_map: dict[str, tuple[str, str, bool]] = {}
        for skill in resolver.tech_skills():
            for key, surface in _collect_skill_terms(skill):
                if key not in term_map:
                    term_map[key] = (skill.skill_uri, surface, skill.is_umbrella)
        ordered = sorted(term_map.items(), key=lambda item: len(item[0]), reverse=True)
        return tuple(
            (
                uri,
                surface,
                is_umb,
                re.compile(r"(?<![a-z0-9_+#.])" + re.escape(key) + r"(?![a-z0-9_+#]|\.[a-z0-9])"),
            )
            for key, (uri, surface, is_umb) in ordered
        )

    def extract_uris(self, text: str, include_umbrella: bool = False) -> dict[str, str]:
        """Extract canonical skill URIs mapped to matched surface terms."""
        folded = fold_skill_key(text)
        if not folded:
            return {}
        occupied: list[tuple[int, int]] = []
        found: dict[str, str] = {}
        for uri, surface, is_umb, pattern in self._patterns:
            for match in pattern.finditer(folded):
                start, end = match.span()
                if any(start < o_end and end > o_start for o_start, o_end in occupied):
                    continue
                occupied.append((start, end))
                if (not is_umb or include_umbrella) and uri not in found:
                    found[uri] = surface
                break
        return found

    def extract_from_cv(
        self,
        parsed_cv: ParsedCV,
        demand: MarketDemandStats | None = None,
        include_umbrella: bool = False,
    ) -> list[ExtractedSkill]:
        """Extract canonical skills across CV sections and enrich with market demand."""
        section_hits: dict[str, list[str]] = {}
        matched_surface: dict[str, str] = {}
        for section, body in parsed_cv.sections.items():
            for uri, surface in self.extract_uris(body, include_umbrella=include_umbrella).items():
                section_hits.setdefault(uri, []).append(section)
                matched_surface.setdefault(uri, surface)
        for uri, surface in self.extract_uris(
            parsed_cv.raw_text, include_umbrella=include_umbrella
        ).items():
            section_hits.setdefault(uri, ["full_text"])
            matched_surface.setdefault(uri, surface)
        results: list[ExtractedSkill] = []
        for uri, sections in section_hits.items():
            skill = self._resolver.get_skill(uri)
            count = demand.skill_counts.get(uri, 0) if demand is not None else 0
            freq = demand.frequency(uri) if demand is not None else 0.0
            results.append(
                ExtractedSkill(
                    skill_uri=uri,
                    label_en=skill.label_en,
                    label_fr=skill.label_fr,
                    matched_term=matched_surface[uri],
                    sections=tuple(sections),
                    dz_postings_count=count,
                    dz_market_frequency=freq,
                    is_umbrella=skill.is_umbrella,
                )
            )
        return sorted(results, key=lambda item: (-item.dz_postings_count, item.label_en.lower()))


def _collect_emploitic_tech_rows(
    emploitic_dir: Path,
    extractor: HybridSkillExtractor,
) -> tuple[list[dict[str, object]], Counter[str], Counter[tuple[str, str]]]:
    shards = sorted(emploitic_dir.glob("shards/source=emploitic/**/*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Emploitic shards found under {emploitic_dir}")
    frame = pl.concat([pl.read_parquet(p) for p in shards])
    cols = [
        "source_job_id",
        "title_original",
        "title_en",
        "company_name",
        "job_category",
        "description_clean",
        "skills_normalized",
    ]
    skill_counts: Counter[str] = Counter()
    edge_counts: Counter[tuple[str, str]] = Counter()
    job_rows: list[dict[str, object]] = []
    for job_id, title, title_en, company, cat, desc, skills_raw in frame.select(cols).iter_rows():
        t_str = str(title or "")
        d_str = str(desc or "")
        if not is_tech_job(t_str, str(cat) if cat is not None else None, d_str):
            continue
        uris = sorted(
            extractor.extract_uris(
                f"{t_str}\n{d_str}\n{skills_raw or ''}", include_umbrella=False
            ).keys()
        )
        for uri in uris:
            skill_counts[uri] += 1
            edge_counts[(t_str, uri)] += 1
        job_rows.append(
            {
                "source_job_id": str(job_id or ""),
                "title_original": t_str,
                "title_en": str(title_en or t_str),
                "company_name": str(company or ""),
                "language": detect_language(d_str),
                "description_clean": d_str,
                "skills_raw": str(skills_raw or ""),
                "extracted_skill_uris": uris,
            }
        )
    return job_rows, skill_counts, edge_counts


def _write_demand_table(
    skill_counts: Counter[str],
    total: int,
    resolver: SkillResolver,
    output_demand_path: Path,
) -> None:
    output_demand_path.parent.mkdir(parents=True, exist_ok=True)
    demand_rows = [
        {
            "skill_uri": uri,
            "label_en": resolver.get_skill(uri).label_en,
            "label_fr": resolver.get_skill(uri).label_fr,
            "dz_postings_count": cnt,
            "dz_market_frequency": cnt / total if total else 0.0,
            "total_tech_postings": total,
        }
        for uri, cnt in skill_counts.most_common()
    ]
    pl.DataFrame(demand_rows).write_parquet(output_demand_path)


def compute_algerian_market_demand(
    emploitic_dir: Path,
    extractor: HybridSkillExtractor,
    resolver: SkillResolver,
    output_jobs_path: Path | None = None,
    output_demand_path: Path | None = None,
) -> MarketDemandStats:
    """Extract canonical skills from Emploitic tech postings and save processed tables."""
    job_rows, skill_counts, edge_counts = _collect_emploitic_tech_rows(emploitic_dir, extractor)
    if output_jobs_path is not None:
        output_jobs_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(job_rows).write_parquet(output_jobs_path)
    total = len(job_rows)
    if output_demand_path is not None:
        _write_demand_table(skill_counts, total, resolver, output_demand_path)
    edges = tuple(
        (role, uri, cnt)
        for (role, uri), cnt in sorted(edge_counts.items(), key=lambda x: (-x[1], x[0][0]))
    )
    return MarketDemandStats(
        total_tech_postings=total,
        skill_counts=dict(skill_counts),
        role_skill_edges=edges,
    )


def load_market_demand(demand_parquet: Path, jobs_parquet: Path | None = None) -> MarketDemandStats:
    """Load precomputed Algerian market demand stats and optional role-skill edges."""
    demand_df = pl.read_parquet(demand_parquet)
    if demand_df.is_empty():
        return MarketDemandStats(total_tech_postings=0, skill_counts={})
    total = int(demand_df["total_tech_postings"][0])
    counts = {
        str(uri): int(cnt)
        for uri, cnt in demand_df.select(["skill_uri", "dz_postings_count"]).iter_rows()
    }
    edges: list[tuple[str, str, int]] = []
    if jobs_parquet is not None and jobs_parquet.exists():
        edge_counter: Counter[tuple[str, str]] = Counter()
        jobs_df = pl.read_parquet(jobs_parquet, columns=["title_original", "extracted_skill_uris"])
        for role, uris in jobs_df.iter_rows():
            for uri in uris or []:
                edge_counter[(str(role), str(uri))] += 1
        edges = [
            (role, uri, cnt)
            for (role, uri), cnt in sorted(edge_counter.items(), key=lambda x: (-x[1], x[0][0]))
        ]
    return MarketDemandStats(
        total_tech_postings=total,
        skill_counts=counts,
        role_skill_edges=tuple(edges),
    )
