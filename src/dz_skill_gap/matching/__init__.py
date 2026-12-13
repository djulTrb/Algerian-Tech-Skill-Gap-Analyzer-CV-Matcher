from dz_skill_gap.matching.catalog import RoleCatalogData, load_filtered_role_catalog
from dz_skill_gap.matching.encoder import (
    DEFAULT_ENCODER_MODEL,
    SentenceTransformerEncoder,
    TextEncoder,
    cosine_similarity_matrix,
    is_neural_encoder_available,
)
from dz_skill_gap.matching.matcher import (
    MissingSkillGap,
    RoleMatch,
    RoleProfile,
    match_cv_to_roles,
    rank_missing_skills,
)
from dz_skill_gap.matching.tfidf_encoder import TfidfEncoder

__all__ = [
    "DEFAULT_ENCODER_MODEL",
    "MissingSkillGap",
    "RoleCatalogData",
    "RoleMatch",
    "RoleProfile",
    "SentenceTransformerEncoder",
    "TextEncoder",
    "TfidfEncoder",
    "cosine_similarity_matrix",
    "is_neural_encoder_available",
    "load_filtered_role_catalog",
    "match_cv_to_roles",
    "rank_missing_skills",
]
