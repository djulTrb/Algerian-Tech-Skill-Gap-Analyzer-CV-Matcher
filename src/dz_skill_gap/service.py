from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dz_skill_gap.matching.catalog import RoleCatalogData, load_filtered_role_catalog
from dz_skill_gap.matching.encoder import SentenceTransformerEncoder, TextEncoder
from dz_skill_gap.matching.matcher import (
    MissingSkillGap,
    RoleMatch,
    RoleProfile,
    match_cv_to_roles,
    rank_missing_skills,
)
from dz_skill_gap.matching.tfidf_encoder import TfidfEncoder
from dz_skill_gap.parsing.cv_parser import ParsedCV, parse_cv, parse_cv_text
from dz_skill_gap.parsing.skill_extractor import (
    ExtractedSkill,
    HybridSkillExtractor,
    MarketDemandStats,
    load_market_demand,
)
from dz_skill_gap.taxonomy.builder import SkillResolver, fold_skill_key


@dataclass(frozen=True)
class SkillItem:
    """Canonical skill entry with Algerian market demand metadata."""

    skill_uri: str
    label_en: str
    label_fr: str
    dz_postings_count: int
    dz_market_frequency: float
    sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoleSkillEdge:
    """Role-to-skill co-occurrence edge prepared for graph construction."""

    role_title: str
    skill_uri: str
    label_en: str
    count: int


@dataclass(frozen=True)
class RoleScoreSummary:
    """Compact summary of a matched role candidate."""

    role_id: str
    role_title: str
    source: str
    semantic_score: float
    matched_count: int
    missing_count: int


@dataclass(frozen=True)
class AnalysisResult:
    """Structured output returned by AnalysisService for CLI and UI consumers."""

    mode: str
    encoder_name: str
    language: str
    cv_language: str
    target_role: str
    target_role_id: str
    overall_semantic_score: float
    matched_skills: tuple[SkillItem, ...]
    missing_skills: tuple[SkillItem, ...]
    top_roles: tuple[RoleScoreSummary, ...]
    role_skill_edges: tuple[RoleSkillEdge, ...]
    cv_sections: tuple[str, ...]
    match_score_pct: float = 0.0
    skill_coverage_pct: float = 0.0
    match_tier: str = ""

    def to_dict(self) -> dict[str, object]:
        """Serialize analysis results into a JSON-compatible dictionary."""
        return asdict(self)


def compute_match_assessment(
    semantic_score: float,
    matched_count: int,
    missing_count: int,
    encoder_mode: str,
    lang: str = "en",
) -> tuple[float, float, str]:
    """Compute calibrated match percentage, skill coverage, and human-readable tier."""
    total_req = matched_count + missing_count
    coverage = (matched_count / total_req) if total_req > 0 else 0.0
    if encoder_mode == "bge-m3":
        sem_norm = min(max((semantic_score - 0.35) / 0.50, 0.0), 1.0)
    else:
        sem_norm = min(max(semantic_score / 0.40, 0.0), 1.0)
    blended = (0.65 * coverage + 0.35 * sem_norm) if total_req > 0 else sem_norm
    score_pct = round(100.0 * blended, 1)
    coverage_pct = round(100.0 * coverage, 1)
    if lang == "fr":
        tiers = (
            (75.0, "Très bon alignement"),
            (50.0, "Bon alignement"),
            (25.0, "Alignement moyen"),
            (0.0, "Alignement faible"),
        )
    else:
        tiers = (
            (75.0, "Strong Match"),
            (50.0, "Good Match"),
            (25.0, "Moderate Match"),
            (0.0, "Weak Match"),
        )
    tier = next(label for threshold, label in tiers if score_pct >= threshold)
    return score_pct, coverage_pct, tier


def _to_skill_item_from_extracted(item: ExtractedSkill) -> SkillItem:
    return SkillItem(
        skill_uri=item.skill_uri,
        label_en=item.label_en,
        label_fr=item.label_fr,
        dz_postings_count=item.dz_postings_count,
        dz_market_frequency=item.dz_market_frequency,
        sections=item.sections,
    )


def _to_skill_item_from_gap(gap: MissingSkillGap) -> SkillItem:
    return SkillItem(
        skill_uri=gap.skill_uri,
        label_en=gap.label_en,
        label_fr=gap.label_fr,
        dz_postings_count=gap.dz_postings_count,
        dz_market_frequency=gap.dz_market_frequency,
    )


def _extract_custom_title(custom_jd: str) -> str:
    for line in custom_jd.splitlines():
        cleaned = line.strip().lstrip("#").strip()
        if cleaned:
            return cleaned[:100]
    return "Custom Job Description"


class AnalysisService:
    """Unified CV matching and skill-gap analysis service for CLI and UI."""

    def __init__(
        self,
        resolver: SkillResolver,
        demand: MarketDemandStats,
        catalog: RoleCatalogData,
    ) -> None:
        self.resolver = resolver
        self.demand = demand
        self.catalog = catalog
        self._extractor = HybridSkillExtractor(resolver)
        self._source_by_id = {
            role.role_id: src for role, src in zip(catalog.roles, catalog.sources, strict=True)
        }

    @classmethod
    def from_paths(
        cls,
        processed_dir: Path = Path("data/processed"),
        artifacts_dir: Path = Path("artifacts"),
    ) -> "AnalysisService":
        """Load taxonomy, Algerian market demand, and filtered role catalog from disk."""
        resolver = SkillResolver.from_parquet(processed_dir / "canonical_skills.parquet")
        demand = load_market_demand(
            processed_dir / "dz_skill_demand.parquet",
            jobs_parquet=processed_dir / "algerian_tech_jobs.parquet",
        )
        artifact_catalog = artifacts_dir / "role_catalog.parquet"
        catalog_path = (
            artifact_catalog
            if artifact_catalog.exists()
            else processed_dir / "role_catalog.parquet"
        )
        catalog = load_filtered_role_catalog(
            catalog_path=catalog_path,
            embeddings_path=artifacts_dir / "role_embeddings.npy",
        )
        return cls(resolver=resolver, demand=demand, catalog=catalog)

    def filter_catalog(self, source_filter: str | None = None) -> RoleCatalogData:
        """Return a source-filtered view of the loaded role catalog and embeddings."""
        if not source_filter or source_filter == "all":
            return self.catalog
        indices = [idx for idx, src in enumerate(self.catalog.sources) if src == source_filter]
        roles = tuple(self.catalog.roles[i] for i in indices)
        sources = tuple(self.catalog.sources[i] for i in indices)
        embeddings = (
            np.asarray(self.catalog.embeddings[indices], dtype=np.float32)
            if indices
            else np.zeros((0, self.catalog.embeddings.shape[1]), dtype=np.float32)
        )
        return RoleCatalogData(
            roles=roles,
            sources=sources,
            embeddings=embeddings,
            dropped_count=self.catalog.dropped_count,
        )

    def available_roles(self, source_filter: str | None = None) -> list[str]:
        """Return sorted distinct role titles available for selection."""
        subset = self.filter_catalog(source_filter)
        return sorted({role.title for role in subset.roles})

    def _build_encoder(
        self,
        encoder_mode: str,
        roles: Sequence[RoleProfile],
        precomputed: NDArray[np.float32] | None,
    ) -> tuple[TextEncoder, NDArray[np.float32] | None]:
        if encoder_mode == "bge-m3":
            usable = precomputed if precomputed is not None and precomputed.shape[1] > 0 else None
            return SentenceTransformerEncoder(), usable
        if encoder_mode == "tfidf":
            tfidf = TfidfEncoder().fit([f"{r.title}\n{r.description}" for r in roles])
            role_vecs = tfidf.encode([f"{r.title}\n{r.description}" for r in roles])
            return tfidf, role_vecs
        raise ValueError(f"Unsupported encoder '{encoder_mode}'. Choose 'bge-m3' or 'tfidf'.")

    def _find_target_role(
        self, target_role: str, catalog: RoleCatalogData
    ) -> tuple[int, RoleProfile]:
        query = fold_skill_key(target_role)
        for idx, role in enumerate(catalog.roles):
            if fold_skill_key(role.title) == query:
                return idx, role
        for idx, role in enumerate(catalog.roles):
            if query in fold_skill_key(role.title):
                return idx, role
        raise ValueError(f"Target role '{target_role}' was not found in the filtered role catalog.")

    def _collect_edges(
        self,
        target_role: str,
        role_uris: set[str],
    ) -> tuple[RoleSkillEdge, ...]:
        edges: list[RoleSkillEdge] = []
        for role_title, uri, cnt in self.demand.role_skill_edges:
            if uri not in role_uris:
                continue
            skill = self.resolver.get_skill(uri)
            if skill.is_umbrella:
                continue
            if fold_skill_key(role_title) == fold_skill_key(target_role) or len(edges) < 15:
                edges.append(
                    RoleSkillEdge(
                        role_title=role_title,
                        skill_uri=uri,
                        label_en=skill.label_en,
                        count=cnt,
                    )
                )
            if len(edges) >= 20:
                break
        return tuple(edges)

    def _summarize_top_roles(self, matches: Sequence[RoleMatch]) -> tuple[RoleScoreSummary, ...]:
        return tuple(
            RoleScoreSummary(
                role_id=m.role_id,
                role_title=m.role_title,
                source=self._source_by_id.get(m.role_id, "custom"),
                semantic_score=round(m.semantic_score, 4),
                matched_count=len(m.matched_skills),
                missing_count=len(m.missing_skills),
            )
            for m in matches
        )

    def analyze_cv(
        self,
        cv_source: Path | str,
        *,
        target_role: str | None = None,
        custom_jd: str | None = None,
        top_k: int = 5,
        encoder_mode: str = "tfidf",
        lang: str = "en",
        source_filter: str | None = None,
    ) -> AnalysisResult:
        """Analyze a CV against top roles, a target role, or a custom job description."""
        parsed: ParsedCV = (
            parse_cv(cv_source) if isinstance(cv_source, Path) else parse_cv_text(cv_source)
        )
        cv_extracted = self._extractor.extract_from_cv(parsed, demand=self.demand)
        cv_skill_map = {
            item.skill_uri: _to_skill_item_from_extracted(item) for item in cv_extracted
        }
        cv_uris = set(cv_skill_map.keys())
        subset = self.filter_catalog(source_filter)
        if not subset.roles:
            raise ValueError("Filtered role catalog is empty.")

        if custom_jd and custom_jd.strip():
            return self._analyze_custom_jd(
                parsed, cv_skill_map, cv_uris, custom_jd, subset, top_k, encoder_mode, lang
            )

        encoder, role_vecs = self._build_encoder(encoder_mode, subset.roles, subset.embeddings)
        ranked = match_cv_to_roles(
            parsed.raw_text,
            cv_uris,
            subset.roles,
            encoder,
            self.resolver,
            self.demand,
            top_k=top_k,
            role_embeddings=role_vecs,
        )
        if target_role and target_role.strip():
            idx, focused_role = self._find_target_role(target_role, subset)
            focused_vec = role_vecs[idx : idx + 1] if role_vecs is not None else None
            focused = match_cv_to_roles(
                parsed.raw_text,
                cv_uris,
                [focused_role],
                encoder,
                self.resolver,
                self.demand,
                top_k=1,
                role_embeddings=focused_vec,
            )[0]
            mode = "target_role"
        else:
            focused = ranked[0]
            focused_role = next(r for r in subset.roles if r.role_id == focused.role_id)
            mode = "auto"

        matched_items = tuple(
            cv_skill_map[uri]
            for uri in sorted(
                focused.matched_skills,
                key=lambda u: (
                    -cv_skill_map[u].dz_postings_count,
                    cv_skill_map[u].label_en.lower(),
                ),
            )
            if uri in cv_skill_map
        )
        missing_items = tuple(_to_skill_item_from_gap(gap) for gap in focused.missing_skills)
        score_pct, coverage_pct, tier = compute_match_assessment(
            focused.semantic_score, len(matched_items), len(missing_items), encoder_mode, lang
        )
        return AnalysisResult(
            mode=mode,
            encoder_name=encoder_mode,
            language=lang,
            cv_language=parsed.language,
            target_role=focused.role_title,
            target_role_id=focused.role_id,
            overall_semantic_score=round(focused.semantic_score, 4),
            matched_skills=matched_items,
            missing_skills=missing_items,
            top_roles=self._summarize_top_roles(ranked),
            role_skill_edges=self._collect_edges(
                focused.role_title, set(focused_role.required_skill_uris)
            ),
            cv_sections=tuple(parsed.sections.keys()),
            match_score_pct=score_pct,
            skill_coverage_pct=coverage_pct,
            match_tier=tier,
        )

    def _analyze_custom_jd(
        self,
        parsed: ParsedCV,
        cv_skill_map: dict[str, SkillItem],
        cv_uris: set[str],
        custom_jd: str,
        subset: RoleCatalogData,
        top_k: int,
        encoder_mode: str,
        lang: str,
    ) -> AnalysisResult:
        jd_uris = set(self._extractor.extract_uris(custom_jd, include_umbrella=False).keys())
        custom_role = RoleProfile(
            role_id="custom_jd",
            title=_extract_custom_title(custom_jd),
            description=custom_jd,
            required_skill_uris=tuple(sorted(jd_uris)),
        )
        encoder, role_vecs = self._build_encoder(encoder_mode, subset.roles, subset.embeddings)
        custom_match = match_cv_to_roles(
            parsed.raw_text, cv_uris, [custom_role], encoder, self.resolver, self.demand, top_k=1
        )[0]
        ranked = match_cv_to_roles(
            parsed.raw_text,
            cv_uris,
            subset.roles,
            encoder,
            self.resolver,
            self.demand,
            top_k=top_k,
            role_embeddings=role_vecs,
        )
        matched_items = tuple(
            cv_skill_map[u] for u in custom_match.matched_skills if u in cv_skill_map
        )
        missing_gaps = rank_missing_skills(cv_uris, jd_uris, self.resolver, self.demand)
        missing_items = tuple(_to_skill_item_from_gap(g) for g in missing_gaps)
        score_pct, coverage_pct, tier = compute_match_assessment(
            custom_match.semantic_score, len(matched_items), len(missing_items), encoder_mode, lang
        )
        return AnalysisResult(
            mode="custom_jd",
            encoder_name=encoder_mode,
            language=lang,
            cv_language=parsed.language,
            target_role=custom_role.title,
            target_role_id=custom_role.role_id,
            overall_semantic_score=round(custom_match.semantic_score, 4),
            matched_skills=matched_items,
            missing_skills=missing_items,
            top_roles=self._summarize_top_roles([custom_match, *ranked[: max(top_k - 1, 0)]]),
            role_skill_edges=self._collect_edges(custom_role.title, jd_uris),
            cv_sections=tuple(parsed.sections.keys()),
            match_score_pct=score_pct,
            skill_coverage_pct=coverage_pct,
            match_tier=tier,
        )
