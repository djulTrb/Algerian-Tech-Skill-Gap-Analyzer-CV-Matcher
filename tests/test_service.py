import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from dz_skill_gap.cli import app
from dz_skill_gap.data.filters import is_clean_catalog_role
from dz_skill_gap.matching.catalog import load_filtered_role_catalog
from dz_skill_gap.parsing.skill_extractor import MarketDemandStats
from dz_skill_gap.service import AnalysisService, compute_match_assessment
from dz_skill_gap.taxonomy.builder import SkillResolver, build_canonical_skills


def _build_fixture_env(tmp_path: Path) -> tuple[Path, Path]:
    esco_dir = tmp_path / "raw" / "esco"
    (esco_dir / "en").mkdir(parents=True)
    (esco_dir / "fr").mkdir(parents=True)
    uris = [
        "http://data.europa.eu/esco/skill/py",
        "http://data.europa.eu/esco/skill/sql",
        "http://data.europa.eu/esco/skill/ml",
    ]
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": ["Python (computer programming)", "SQL", "machine learning"],
            "altLabels": ["Python", "SQL", "ML"],
        }
    ).write_csv(esco_dir / "en" / "skills_en.csv")
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": [
                "Python (programmation informatique)",
                "SQL",
                "apprentissage automatique",
            ],
            "altLabels": ["Python", "SQL", "ML"],
        }
    ).write_csv(esco_dir / "fr" / "skills_fr.csv")
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": ["Python (computer programming)", "SQL", "machine learning"],
        }
    ).write_csv(esco_dir / "en" / "digitalSkillsCollection_en.csv")

    processed_dir = tmp_path / "processed"
    skills_df = build_canonical_skills(
        esco_dir, output_path=processed_dir / "canonical_skills.parquet"
    )
    resolver = SkillResolver.from_dataframe(skills_df)
    py_uri = resolver.resolve("python") or ""
    sql_uri = resolver.resolve("sql") or ""
    ml_uri = resolver.resolve("machine learning") or ""
    docker_uri = resolver.resolve("docker") or ""
    fastapi_uri = resolver.resolve("fastapi") or ""

    pl.DataFrame(
        {
            "skill_uri": [py_uri, sql_uri, docker_uri, fastapi_uri],
            "label_en": ["Python (computer programming)", "SQL", "Docker", "FastAPI"],
            "label_fr": ["Python (programmation informatique)", "SQL", "Docker", "FastAPI"],
            "dz_postings_count": [30, 25, 20, 10],
            "dz_market_frequency": [0.6, 0.5, 0.4, 0.2],
            "total_tech_postings": [50, 50, 50, 50],
        }
    ).write_parquet(processed_dir / "dz_skill_demand.parquet")

    pl.DataFrame(
        {
            "source_job_id": ["j1"],
            "title_original": ["Python Backend Engineer"],
            "extracted_skill_uris": [[py_uri, docker_uri, fastapi_uri]],
        }
    ).write_parquet(processed_dir / "algerian_tech_jobs.parquet")

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)
    catalog_df = pl.DataFrame(
        {
            "role_id": ["r_blank", "r_zero", "r_fin", "r_ml", "r_be"],
            "title": [
                "",
                "Ingénieur En Informatique",
                "Chargé de Trésorerie (Flux Local/Commex)",
                "ML Engineer",
                "Backend Python Developer",
            ],
            "source": [
                "kaggle_2025",
                "emploitic_dz",
                "emploitic_dz",
                "emploitic_dz",
                "kaggle_2025",
            ],
            "description": [
                "Python Docker",
                "No extracted skills",
                "SAP Power BI ERP",
                "Python machine learning Docker SQL",
                "Python FastAPI Docker PostgreSQL",
            ],
            "required_skill_uris": [
                [py_uri],
                [],
                ["dz_custom:erp", "dz_custom:power-bi"],
                [py_uri, ml_uri, docker_uri, sql_uri],
                [py_uri, fastapi_uri, docker_uri],
            ],
        }
    )
    catalog_df.write_parquet(artifacts_dir / "role_catalog.parquet")
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.8, 0.6, 0.0],
            [0.6, 0.0, 0.8],
        ],
        dtype=np.float32,
    )
    np.save(artifacts_dir / "role_embeddings.npy", embeddings)
    return processed_dir, artifacts_dir


def test_catalog_hygiene_filters_and_preserves_alignment(tmp_path: Path) -> None:
    _, artifacts_dir = _build_fixture_env(tmp_path)
    loaded = load_filtered_role_catalog(
        catalog_path=artifacts_dir / "role_catalog.parquet",
        embeddings_path=artifacts_dir / "role_embeddings.npy",
    )
    assert loaded.dropped_count == 3
    assert [r.role_id for r in loaded.roles] == ["r_ml", "r_be"]
    assert loaded.embeddings.shape == (2, 3)
    assert float(loaded.embeddings[0, 1]) == pytest.approx(0.6)
    assert not is_clean_catalog_role(
        "Responsable Administration Et Finance", "HTML CSS PHP", ["u1"]
    )
    assert not is_clean_catalog_role("Chargé de Trésorerie", "SAP ERP", ["u1"])


def test_analysis_service_modes_and_cli_json(tmp_path: Path) -> None:
    processed_dir, artifacts_dir = _build_fixture_env(tmp_path)
    service = AnalysisService.from_paths(processed_dir=processed_dir, artifacts_dir=artifacts_dir)
    assert isinstance(service.demand, MarketDemandStats)
    cv_path = tmp_path / "cv.txt"
    cv_path.write_text("Skills\nPython, SQL\nExperience\nData pipelines", encoding="utf-8")

    auto_res = service.analyze_cv(cv_path, encoder_mode="tfidf", lang="en")
    assert auto_res.mode == "auto"
    assert auto_res.target_role in {"ML Engineer", "Backend Python Developer"}
    assert any(item.label_en == "Python (computer programming)" for item in auto_res.matched_skills)

    target_res = service.analyze_cv(
        cv_path, target_role="Backend Python Developer", encoder_mode="tfidf"
    )
    assert target_res.mode == "target_role"
    assert target_res.target_role == "Backend Python Developer"
    assert {m.label_en for m in target_res.missing_skills} >= {"Docker", "FastAPI"}

    jd_res = service.analyze_cv(
        cv_path,
        custom_jd="Senior FastAPI Engineer\nRequires Python, FastAPI, Docker, SQL.",
        encoder_mode="tfidf",
    )
    assert jd_res.mode == "custom_jd"
    assert jd_res.target_role == "Senior FastAPI Engineer"

    out_json = tmp_path / "result.json"
    runner = CliRunner()
    cli_result = runner.invoke(
        app,
        [
            "analyze",
            "--cv",
            str(cv_path),
            "--target-role",
            "ML Engineer",
            "--encoder",
            "tfidf",
            "--processed-dir",
            str(processed_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--output",
            str(out_json),
        ],
    )
    assert cli_result.exit_code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["mode"] == "target_role"
    assert payload["target_role"] == "ML Engineer"


def test_compute_match_assessment_tiers_en_and_fr() -> None:
    strong = compute_match_assessment(0.40, 8, 2, "tfidf", lang="en")
    good = compute_match_assessment(0.25, 5, 5, "tfidf", lang="en")
    moderate = compute_match_assessment(0.15, 2, 8, "tfidf", lang="fr")
    weak = compute_match_assessment(0.04, 1, 10, "tfidf", lang="fr")
    assert strong[2] == "Strong Match"
    assert strong[0] >= 75.0
    assert good[2] == "Good Match"
    assert moderate[2] == "Alignement moyen"
    assert weak[2] == "Alignement faible"
    assert weak[1] == pytest.approx(9.1)


def test_service_from_paths_falls_back_to_processed_catalog(tmp_path: Path) -> None:
    processed_dir, artifacts_dir = _build_fixture_env(tmp_path)
    (artifacts_dir / "role_catalog.parquet").replace(processed_dir / "role_catalog.parquet")
    (artifacts_dir / "role_embeddings.npy").unlink()
    service = AnalysisService.from_paths(processed_dir=processed_dir, artifacts_dir=artifacts_dir)
    assert service.catalog.embeddings.shape == (2, 0)
    result = service.analyze_cv("Skills\nPython, SQL", encoder_mode="tfidf")
    assert result.target_role in {"ML Engineer", "Backend Python Developer"}
