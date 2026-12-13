from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from dz_skill_gap.data.filters import is_clean_catalog_role
from dz_skill_gap.matching.matcher import RoleProfile


@dataclass(frozen=True)
class RoleCatalogData:
    """Filtered role catalog paired 1-to-1 with aligned role embeddings."""

    roles: tuple[RoleProfile, ...]
    sources: tuple[str, ...]
    embeddings: NDArray[np.float32]
    dropped_count: int


def load_filtered_role_catalog(
    catalog_path: Path = Path("artifacts/role_catalog.parquet"),
    embeddings_path: Path = Path("artifacts/role_embeddings.npy"),
    source_filter: str | None = None,
) -> RoleCatalogData:
    """Load role catalog and embeddings while filtering blank, 0-skill, and finance rows."""
    catalog = pl.read_parquet(catalog_path)
    embeddings = np.asarray(np.load(embeddings_path), dtype=np.float32)
    if catalog.height != int(embeddings.shape[0]):
        raise ValueError(
            f"Catalog rows ({catalog.height}) do not match embeddings ({embeddings.shape[0]})."
        )
    roles: list[RoleProfile] = []
    sources: list[str] = []
    keep_indices: list[int] = []
    cols = ["role_id", "title", "source", "description", "required_skill_uris"]
    for idx, (role_id, title, source, desc, raw_uris) in enumerate(
        catalog.select(cols).iter_rows()
    ):
        title_str = str(title or "")
        source_str = str(source or "")
        desc_str = str(desc or "")
        uris = tuple(str(u) for u in (raw_uris or []))
        if source_filter and source_filter != "all" and source_str != source_filter:
            continue
        if not is_clean_catalog_role(title_str, desc_str, uris):
            continue
        keep_indices.append(idx)
        sources.append(source_str)
        roles.append(
            RoleProfile(
                role_id=str(role_id),
                title=title_str,
                description=desc_str,
                required_skill_uris=uris,
            )
        )
    filtered_embeddings = (
        np.asarray(embeddings[keep_indices], dtype=np.float32)
        if keep_indices
        else np.zeros((0, embeddings.shape[1]), dtype=np.float32)
    )
    return RoleCatalogData(
        roles=tuple(roles),
        sources=tuple(sources),
        embeddings=filtered_embeddings,
        dropped_count=catalog.height - len(keep_indices),
    )
