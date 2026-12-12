import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from dz_skill_gap.data.filters import assign_grouped_split, is_tech_job
from dz_skill_gap.eval.metrics import evaluate_ranking_predictions
from dz_skill_gap.matching.encoder import (
    DEFAULT_ENCODER_MODEL,
    SentenceTransformerEncoder,
    cosine_similarity_matrix,
)
from dz_skill_gap.parsing.skill_extractor import (
    HybridSkillExtractor,
    compute_algerian_market_demand,
)
from dz_skill_gap.taxonomy.builder import SkillResolver, build_canonical_skills


def prepare_matching_splits(raw_dir: Path, processed_dir: Path) -> Path:
    """Create deterministic grouped train/val/test Parquet tables without embeddings."""
    matching_dir = raw_dir / "job_resume_matching"
    out_dir = processed_dir / "matching_splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = pl.read_csv(matching_dir / "matches.csv")
    cv = pl.read_csv(
        matching_dir / "cv.csv",
        columns=["candidate_id", "target_position", "resume_text", "inferred_category"],
    )
    job = pl.read_csv(
        matching_dir / "job.csv",
        columns=["job_id", "job_title", "category", "job_description"],
    )
    cand_map = {
        str(cid): assign_grouped_split(f"cand:{cid}")
        for cid in matches["candidate_id"].unique().to_list()
    }
    job_map = {
        str(jid): assign_grouped_split(f"job:{jid}") for jid in matches["job_id"].unique().to_list()
    }
    enriched = matches.with_columns(
        pl.col("candidate_id").cast(pl.Utf8).replace(cand_map).alias("cand_split"),
        pl.col("job_id").cast(pl.Utf8).replace(job_map).alias("job_split"),
    )
    cv.write_parquet(out_dir / "cv.parquet")
    job.write_parquet(out_dir / "job.parquet")
    enriched.write_parquet(out_dir / "matches.parquet")
    return out_dir


def _kaggle_role_rows(kaggle_dir: Path, extractor: HybridSkillExtractor) -> list[dict[str, object]]:
    csvs = sorted(kaggle_dir.glob("*.csv"))
    if not csvs:
        return []
    kag = pl.read_csv(csvs[0])
    grouped: dict[str, list[str]] = {}
    for title, skills, resp in kag.select(["Title", "Skills", "Responsibilities"]).iter_rows():
        t_str = str(title or "").strip()
        desc = f"{skills or ''}\n{resp or ''}".strip()
        if is_tech_job(t_str, None, desc):
            grouped.setdefault(t_str, []).append(desc)
    rows: list[dict[str, object]] = []
    for idx, (title, descs) in enumerate(sorted(grouped.items())):
        merged = "\n".join(descs[:3])
        rows.append(
            {
                "role_id": f"kaggle_{idx:04d}",
                "title": title,
                "source": "kaggle_2025",
                "description": merged,
                "required_skill_uris": sorted(extractor.extract_uris(f"{title}\n{merged}").keys()),
            }
        )
    return rows


def build_role_catalog(
    raw_dir: Path,
    processed_dir: Path,
    extractor: HybridSkillExtractor,
) -> pl.DataFrame:
    """Build a unified Algerian + secondary Kaggle tech role catalog Parquet table."""
    dz_jobs = pl.read_parquet(processed_dir / "algerian_tech_jobs.parquet")
    rows: list[dict[str, object]] = [
        {
            "role_id": f"dz_{job_id}",
            "title": str(title),
            "source": "emploitic_dz",
            "description": str(desc),
            "required_skill_uris": list(uris or []),
        }
        for job_id, title, desc, uris in dz_jobs.select(
            ["source_job_id", "title_original", "description_clean", "extracted_skill_uris"]
        ).iter_rows()
    ]
    rows.extend(_kaggle_role_rows(raw_dir / "kaggle", extractor))
    catalog = pl.DataFrame(rows)
    out_path = processed_dir / "role_catalog.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.write_parquet(out_path)
    return catalog


def prepare_processed_data(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
) -> dict[str, Path]:
    """Build canonical taxonomy, Emploitic demand tables, role catalog, and splits."""
    canonical_path = processed_dir / "canonical_skills.parquet"
    skills_df = build_canonical_skills(raw_dir / "esco", output_path=canonical_path)
    resolver = SkillResolver.from_dataframe(skills_df)
    extractor = HybridSkillExtractor(resolver)
    jobs_path = processed_dir / "algerian_tech_jobs.parquet"
    demand_path = processed_dir / "dz_skill_demand.parquet"
    compute_algerian_market_demand(
        raw_dir / "emploitic",
        extractor=extractor,
        resolver=resolver,
        output_jobs_path=jobs_path,
        output_demand_path=demand_path,
    )
    build_role_catalog(raw_dir, processed_dir, extractor)
    splits_dir = prepare_matching_splits(raw_dir, processed_dir)
    return {
        "canonical_skills": canonical_path,
        "algerian_tech_jobs": jobs_path,
        "dz_skill_demand": demand_path,
        "role_catalog": processed_dir / "role_catalog.parquet",
        "matching_splits": splits_dir,
    }


def _maybe_fine_tune(
    model_name: str,
    splits_dir: Path,
    epochs: int,
    batch_size: int,
    artifacts_dir: Path,
) -> str:
    if epochs <= 0:
        return model_name
    from sentence_transformers import InputExample, losses
    from torch.utils.data import DataLoader

    encoder = SentenceTransformerEncoder(model_name)
    matches = pl.read_parquet(splits_dir / "matches.parquet").filter(
        (pl.col("cand_split") == "train") & (pl.col("job_split") == "train")
    )
    cv_map = dict(
        pl.read_parquet(splits_dir / "cv.parquet")
        .select(["candidate_id", "resume_text"])
        .iter_rows()
    )
    job_map = dict(
        pl.read_parquet(splits_dir / "job.parquet")
        .select(["job_id", "job_description"])
        .iter_rows()
    )
    examples = [
        InputExample(
            texts=[str(cv_map.get(cid, "")), str(job_map.get(jid, ""))],
            label=float(score),
        )
        for cid, jid, score in matches.select(["candidate_id", "job_id", "final_score"]).iter_rows()
    ]
    loader = DataLoader(examples, shuffle=True, batch_size=min(batch_size, 16))
    loss = losses.CosineSimilarityLoss(encoder._model)
    tuned_dir = artifacts_dir / "fine_tuned_encoder"
    encoder._model.fit(
        train_objectives=[(loader, loss)],
        epochs=epochs,
        warmup_steps=max(10, len(loader) // 10),
        show_progress_bar=True,
    )
    encoder._model.save(str(tuned_dir))
    return str(tuned_dir)


def _score_matching_split(
    pairs_df: pl.DataFrame,
    cv_df: pl.DataFrame,
    job_df: pl.DataFrame,
    encoder: SentenceTransformerEncoder,
    batch_size: int,
) -> pl.DataFrame:
    cids = sorted(set(pairs_df["candidate_id"].to_list()))
    jids = sorted(set(pairs_df["job_id"].to_list()))
    cv_lookup = dict(cv_df.select(["candidate_id", "resume_text"]).iter_rows())
    job_lookup = dict(job_df.select(["job_id", "job_description"]).iter_rows())
    cv_vecs = encoder.encode(
        [str(cv_lookup.get(c, "")) for c in cids], batch_size=batch_size, is_query=True
    )
    job_vecs = encoder.encode(
        [str(job_lookup.get(j, "")) for j in jids], batch_size=batch_size, is_query=False
    )
    sim = cosine_similarity_matrix(cv_vecs, job_vecs)
    cid_idx = {c: i for i, c in enumerate(cids)}
    jid_idx = {j: i for i, j in enumerate(jids)}
    preds = [
        float(sim[cid_idx[c], jid_idx[j]])
        for c, j in pairs_df.select(["candidate_id", "job_id"]).iter_rows()
    ]
    return pairs_df.with_columns(pl.Series("pred_score", preds))


def run_gpu_embedding_pipeline(
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    artifacts_dir: Path = Path("artifacts"),
    model_name: str = DEFAULT_ENCODER_MODEL,
    batch_size: int = 64,
    fine_tune_epochs: int = 0,
) -> Path:
    """Build processed data, evaluate bi-encoder on held-out splits, and save artifacts."""
    paths = prepare_processed_data(raw_dir=raw_dir, processed_dir=processed_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = paths["matching_splits"]
    active_model = _maybe_fine_tune(
        model_name, splits_dir, fine_tune_epochs, batch_size, artifacts_dir
    )
    encoder = SentenceTransformerEncoder(active_model)
    catalog = pl.read_parquet(paths["role_catalog"])
    role_texts = [
        f"{title}\n{desc}" for title, desc in catalog.select(["title", "description"]).iter_rows()
    ]
    role_vecs: NDArray[np.float32] = encoder.encode(
        role_texts, batch_size=batch_size, is_query=False
    )
    np.save(artifacts_dir / "role_embeddings.npy", role_vecs)
    catalog.write_parquet(artifacts_dir / "role_catalog.parquet")

    cv_df = pl.read_parquet(splits_dir / "cv.parquet")
    job_df = pl.read_parquet(splits_dir / "job.parquet")
    matches_df = pl.read_parquet(splits_dir / "matches.parquet")
    cand_test = matches_df.filter(pl.col("cand_split") == "test")
    dual_test = cand_test.filter(pl.col("job_split") == "test")
    cand_scored = _score_matching_split(cand_test, cv_df, job_df, encoder, batch_size)
    dual_scored = _score_matching_split(dual_test, cv_df, job_df, encoder, batch_size)
    summaries: dict[str, dict[str, object]] = {
        "candidate_grouped_test": asdict(
            evaluate_ranking_predictions(cand_scored, "candidate_grouped_test")
        ),
        "dual_disjoint_test": asdict(
            evaluate_ranking_predictions(dual_scored, "dual_disjoint_test")
        ),
    }
    metrics_path = artifacts_dir / "eval_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {"model": model_name, "fine_tune_epochs": fine_tune_epochs, **summaries}, indent=2
        ),
        encoding="utf-8",
    )
    return metrics_path
