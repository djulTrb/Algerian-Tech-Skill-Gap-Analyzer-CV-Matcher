from pathlib import Path

import polars as pl
import pytest

from dz_skill_gap.taxonomy.aliases import is_umbrella_label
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
                "http://data.europa.eu/esco/skill/cs",
                "http://data.europa.eu/esco/skill/source-bad",
                "http://data.europa.eu/esco/skill/react-bad",
            ],
            "preferredLabel": [
                "Python (computer programming)",
                "machine learning",
                "machine learning",
                "business intelligence",
                "computer science",
                "Source (digital game creation systems)",
                "respond to changing situations",
            ],
            "altLabels": [
                "Python\npy3",
                "ML",
                "statistical learning",
                "BI",
                "CS",
                "Source",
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
                "http://data.europa.eu/esco/skill/cs",
                "http://data.europa.eu/esco/skill/source-bad",
                "http://data.europa.eu/esco/skill/react-bad",
            ],
            "preferredLabel": [
                "Python (programmation informatique)",
                "apprentissage automatique",
                "informatique décisionnelle",
                "informatique",
                "Source (systèmes de création de jeux numériques)",
                "réagir aux changements",
            ],
            "altLabels": ["Python", "machine learning", "BI", "informatique", "Source", "réagir"],
        }
    ).write_csv(fr_dir / "skills_fr.csv")
    pl.DataFrame(
        {
            "conceptUri": [
                "http://data.europa.eu/esco/skill/py",
                "http://data.europa.eu/esco/skill/ml",
                "http://data.europa.eu/esco/skill/bi",
                "http://data.europa.eu/esco/skill/cs",
                "http://data.europa.eu/esco/skill/source-bad",
            ],
            "preferredLabel": [
                "Python (computer programming)",
                "machine learning",
                "business intelligence",
                "computer science",
                "Source (digital game creation systems)",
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

    assert resolver.resolve("source") is None
    assert is_umbrella_label("computer science", "informatique")
    assert resolver.get_skill("http://data.europa.eu/esco/skill/cs").is_umbrella

    assert resolver.resolve("k8s") == resolver.resolve("Kubernetes")
    assert resolver.resolve("tf") == resolver.resolve("TensorFlow")
    assert resolver.resolve("nextjs") == resolver.resolve("Next.js")
    assert resolver.resolve("react") == "dz_custom:react"
    assert resolver.resolve("windev") == "dz_custom:windev"
    assert resolver.resolve("merise") == "dz_custom:merise"
    assert resolver.resolve("odoo") == "dz_custom:odoo"
    assert resolver.resolve("pl/sql") == "dz_custom:pl-sql"
    assert resolver.resolve("cybersécurité") == resolver.resolve("cyber security")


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
    assert resolver.resolve("oracle") == resolver.resolve("Oracle Relational Database")
    assert resolver.resolve("sql server") == resolver.resolve("SQL Server")
    assert resolver.resolve("cisco") == resolver.resolve("Cisco")
    assert resolver.resolve("cybersécurité") == resolver.resolve("cyber security")
    assert resolver.resolve("source") is None
