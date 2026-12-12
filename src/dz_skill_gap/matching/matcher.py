from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from dz_skill_gap.matching.encoder import TextEncoder, cosine_similarity_matrix
from dz_skill_gap.parsing.skill_extractor import MarketDemandStats
from dz_skill_gap.taxonomy.builder import SkillResolver


@dataclass(frozen=True)
class RoleProfile:
    """Target tech role entry with description and canonical skill URIs."""

    role_id: str
    title: str
    description: str
    required_skill_uris: tuple[str, ...]


@dataclass(frozen=True)
class MissingSkillGap:
    """Canonical missing skill ranked by Algerian market demand."""

    skill_uri: str
    label_en: str
    label_fr: str
    dz_postings_count: int
    dz_market_frequency: float
    priority_score: float


@dataclass(frozen=True)
class RoleMatch:
    """Ranked role match pairing semantic similarity with skill gap breakdown."""

    role_id: str
    role_title: str
    semantic_score: float
    matched_skills: tuple[str, ...]
    missing_skills: tuple[MissingSkillGap, ...]


def rank_missing_skills(
    cv_skill_uris: set[str],
    role_skill_uris: set[str],
    resolver: SkillResolver,
    demand: MarketDemandStats,
) -> tuple[MissingSkillGap, ...]:
    """Return missing canonical skills ordered by Algerian market demand."""
    missing = role_skill_uris - cv_skill_uris
    gaps: list[MissingSkillGap] = []
    for uri in missing:
        skill = resolver.get_skill(uri)
        if skill.is_umbrella:
            continue
        count = demand.skill_counts.get(uri, 0)
        freq = demand.frequency(uri)
        priority = round(freq if freq > 0.0 else 1e-6, 6)
        gaps.append(
            MissingSkillGap(
                skill_uri=uri,
                label_en=skill.label_en,
                label_fr=skill.label_fr,
                dz_postings_count=count,
                dz_market_frequency=freq,
                priority_score=priority,
            )
        )
    gaps.sort(key=lambda gap: (-gap.dz_postings_count, -gap.priority_score, gap.label_en.lower()))
    return tuple(gaps)


def match_cv_to_roles(
    cv_text: str,
    cv_skill_uris: set[str],
    roles: Sequence[RoleProfile],
    encoder: TextEncoder,
    resolver: SkillResolver,
    demand: MarketDemandStats,
    top_k: int = 5,
    role_embeddings: NDArray[np.float32] | None = None,
) -> list[RoleMatch]:
    """Score a CV against target roles via cosine similarity and rank missing skills."""
    if not roles or top_k <= 0:
        return []
    cv_vec = encoder.encode([cv_text], batch_size=1, normalize=True, is_query=True)
    doc_vecs = (
        role_embeddings
        if role_embeddings is not None
        else encoder.encode(
            [f"{role.title}\n{role.description}" for role in roles],
            normalize=True,
            is_query=False,
        )
    )
    scores = cosine_similarity_matrix(cv_vec, doc_vecs)[0]
    ranked_indices = np.argsort(-scores)[:top_k]
    matches: list[RoleMatch] = []
    for idx in ranked_indices:
        role = roles[int(idx)]
        role_uri_set = set(role.required_skill_uris)
        matched = tuple(sorted(cv_skill_uris & role_uri_set))
        missing = rank_missing_skills(cv_skill_uris, role_uri_set, resolver, demand)
        matches.append(
            RoleMatch(
                role_id=role.role_id,
                role_title=role.title,
                semantic_score=float(scores[int(idx)]),
                matched_skills=matched,
                missing_skills=missing,
            )
        )
    return matches
