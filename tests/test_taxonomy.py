from pathlib import Path

import polars as pl
import pytest

from dz_skill_gap.taxonomy.builder import SkillResolver, build_canonical_skills


def _write_esco_fixture(esco_dir: Path) -> None:
    en_dir = esco_dir / "en"
    fr_dir = esco_dir / "fr"
    en_dir.mkdir(parents=True)
    fr_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "conceptUri": [
                "http://data.europa.eu/esco/skill/py",
                "http://data.europa.eu/esco/skill/ml",
                "http://data.europa.eu/esco/skill/ml",
                "http://data.europa.eu/esco/skill/bi",
                "http://data.europa.eu/esco/skill/react-bad",
            ],
            "preferredLabel": [
                "Python (computer programming)",
                "machine learning",
                "machine learning",
                "business intelligence",
                "respond to changing situations",
            ],
            "altLabels": [
                "Python\npy3",
                "ML",
                "statistical learning",
                "BI",
                "react",
            ],
        }
    ).write_csv(en_dir / "skills_en.csv")
    pl.DataFrame(
        {
            "conceptUri": [
                "http://data.europa.eu/esco/skill/py",
                "http://data.europa.eu/esco/skill/ml",
                "http://data.europa.eu/esco/skill/bi",
                "http://data.europa.eu/esco/skill/react-bad",
            ],
            "preferredLabel": [
                "Python (programmation informatique)",
                "apprentissage automatique",
                "informatique décisionnelle",
                "réagir aux changements",
            ],
            "altLabels": ["Python", "machine learning", "BI", "réagir"],
        }
    ).write_csv(fr_dir / "skills_fr.csv")
    pl.DataFrame(
        {
            "conceptUri": [
                "http://data.europa.eu/esco/skill/py",
                "http://data.europa.eu/esco/skill/ml",
                "http://data.europa.eu/esco/skill/bi",
            ],
            "preferredLabel": [
                "Python (computer programming)",
                "machine learning",
                "business intelligence",
            ],
        }
    ).write_csv(en_dir / "digitalSkillsCollection_en.csv")


def test_bilingual_esco_build_and_resolution(tmp_path: Path) -> None:
    esco_dir = tmp_path / "esco"
    _write_esco_fixture(esco_dir)
    out_path = tmp_path / "processed" / "canonical_skills.parquet"
    df = build_canonical_skills(esco_dir, output_path=out_path)
    assert out_path.exists()
    assert df["skill_uri"].n_unique() == df.height

    resolver = SkillResolver.from_parquet(out_path)
    ml_uri = resolver.resolve("machine learning")
    assert ml_uri == "http://data.europa.eu/esco/skill/ml"
    assert resolver.resolve("apprentissage automatique") == ml_uri
    assert resolver.resolve("ML") == ml_uri

    py_uri = resolver.resolve("Python (programmation informatique)")
    assert py_uri == "http://data.europa.eu/esco/skill/py"
    assert resolver.resolve("python") == py_uri

    bi_uri = resolver.resolve("informatique decisionnelle")
    assert bi_uri == "http://data.europa.eu/esco/skill/bi"
    assert resolver.resolve("BI") == bi_uri

    assert resolver.resolve("k8s") == resolver.resolve("Kubernetes")
    assert resolver.resolve("tf") == resolver.resolve("TensorFlow")
    assert resolver.resolve("nextjs") == resolver.resolve("Next.js")
    assert resolver.resolve("react") == "urn:dz-skill-gap:skill:react"
    assert resolver.resolve("cybersécurité") == resolver.resolve("Cybersecurity")


def test_real_esco_bilingual_resolution_if_present(tmp_path: Path) -> None:
    esco_dir = Path("data/raw/esco")
    if not (esco_dir / "en" / "skills_en.csv").exists():
        pytest.skip("Real ESCO CSVs not present locally.")
    df = build_canonical_skills(esco_dir, output_path=tmp_path / "canonical_skills.parquet")
    assert df.height >= 13939
    resolver = SkillResolver.from_dataframe(df)
    assert resolver.resolve("apprentissage automatique") == resolver.resolve("machine learning")
    assert resolver.resolve("Java (programmation informatique)") == resolver.resolve("java jee")
    assert resolver.resolve("k8s") == resolver.resolve("Kubernetes")
