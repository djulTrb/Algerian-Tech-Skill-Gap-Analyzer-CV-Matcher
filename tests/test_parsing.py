from pathlib import Path

import polars as pl
import pymupdf

from dz_skill_gap.parsing.cv_parser import parse_cv, parse_cv_text
from dz_skill_gap.parsing.skill_extractor import HybridSkillExtractor, MarketDemandStats
from dz_skill_gap.taxonomy.builder import SkillResolver, build_canonical_skills


def _build_test_resolver(tmp_path: Path) -> SkillResolver:
    en_dir = tmp_path / "esco" / "en"
    fr_dir = tmp_path / "esco" / "fr"
    en_dir.mkdir(parents=True)
    fr_dir.mkdir(parents=True)
    uris = [
        "http://data.europa.eu/esco/skill/py",
        "http://data.europa.eu/esco/skill/java",
        "http://data.europa.eu/esco/skill/js",
        "http://data.europa.eu/esco/skill/ml",
        "http://data.europa.eu/esco/skill/sql",
    ]
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": [
                "Python (computer programming)",
                "Java (computer programming)",
                "JavaScript",
                "machine learning",
                "SQL",
            ],
            "altLabels": ["Python", "Java", "JS", "ML", "SQL"],
        }
    ).write_csv(en_dir / "skills_en.csv")
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": [
                "Python (programmation informatique)",
                "Java (programmation informatique)",
                "JavaScript",
                "apprentissage automatique",
                "SQL",
            ],
            "altLabels": ["Python", "Java", "JS", "ML", "SQL"],
        }
    ).write_csv(fr_dir / "skills_fr.csv")
    df: pl.DataFrame = build_canonical_skills(
        tmp_path / "esco",
        output_path=tmp_path / "canonical.parquet",
    )
    return SkillResolver.from_dataframe(df)


def test_parse_french_cv_and_extract_skills(tmp_path: Path) -> None:
    resolver = _build_test_resolver(tmp_path)
    extractor = HybridSkillExtractor(resolver)
    fr_cv = (
        "Amine Benali - Alger\n"
        "Compétences Techniques:\n"
        "Python, FastAPI, PostgreSQL, Docker, apprentissage automatique\n"
        "Expériences Professionnelles:\n"
        "Développement d'APIs REST avec JavaScript et SQL.\n"
        "Projets:\n"
        "Classification de documents en Python.\n"
        "Formation:\n"
        "Master Informatique USTHB\n"
    )
    parsed = parse_cv_text(fr_cv)
    assert set(parsed.sections.keys()) >= {
        "header",
        "skills",
        "experience",
        "projects",
        "education",
    }
    assert parsed.language == "fr"

    demand = MarketDemandStats(
        total_tech_postings=100,
        skill_counts={"http://data.europa.eu/esco/skill/sql": 40},
    )
    extracted = extractor.extract_from_cv(parsed, demand=demand)
    uris = {item.skill_uri for item in extracted}
    assert "http://data.europa.eu/esco/skill/py" in uris
    assert "http://data.europa.eu/esco/skill/ml" in uris
    assert "http://data.europa.eu/esco/skill/js" in uris
    assert "http://data.europa.eu/esco/skill/java" not in uris
    assert "urn:dz-skill-gap:skill:fastapi" in uris
    assert extracted[0].skill_uri == "http://data.europa.eu/esco/skill/sql"


def test_parse_english_and_mixed_pdf_cv(tmp_path: Path) -> None:
    resolver = _build_test_resolver(tmp_path)
    extractor = HybridSkillExtractor(resolver)
    pdf_path = tmp_path / "candidate_cv.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "Lina Mansouri\n"
        "Skills\n"
        "k8s, tf, FastAPI, Next.js, Machine Learning\n"
        "Experience\n"
        "Stage en apprentissage automatique et Python.\n"
        "Education\n"
        "ESI Algiers\n",
    )
    doc.save(pdf_path)
    doc.close()

    parsed = parse_cv(pdf_path)
    assert "skills" in parsed.sections
    assert "experience" in parsed.sections
    assert "education" in parsed.sections

    extracted = extractor.extract_from_cv(parsed)
    uris = [item.skill_uri for item in extracted]
    assert uris.count("http://data.europa.eu/esco/skill/ml") == 1
    assert "urn:dz-skill-gap:skill:kubernetes" in uris
    assert "urn:dz-skill-gap:skill:tensorflow" in uris
    assert "urn:dz-skill-gap:skill:nextjs" in uris
