from pathlib import Path

import polars as pl
import pymupdf
import pytest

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
        "http://data.europa.eu/esco/skill/cs",
        "http://data.europa.eu/esco/skill/web",
        "http://data.europa.eu/esco/skill/src",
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
                "computer science",
                "web programming",
                "Source (digital game creation systems)",
            ],
            "altLabels": ["Python", "Java", "JS", "ML", "SQL", "CS", "web", "Source"],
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
                "informatique",
                "programmation web",
                "Source (systèmes de création de jeux numériques)",
            ],
            "altLabels": ["Python", "Java", "JS", "ML", "SQL", "informatique", "web", "Source"],
        }
    ).write_csv(fr_dir / "skills_fr.csv")
    pl.DataFrame(
        {
            "conceptUri": uris,
            "preferredLabel": [
                "Python (computer programming)",
                "Java (computer programming)",
                "JavaScript",
                "machine learning",
                "SQL",
                "computer science",
                "web programming",
                "Source (digital game creation systems)",
            ],
        }
    ).write_csv(en_dir / "digitalSkillsCollection_en.csv")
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
        "Développement d'APIs REST avec JavaScript, open source et SQL.\n"
        "Projets:\n"
        "Classification de documents en informatique et Python.\n"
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
    assert "http://data.europa.eu/esco/skill/cs" not in uris
    assert "http://data.europa.eu/esco/skill/src" not in uris
    assert "dz_custom:fastapi" in uris
    assert extracted[0].skill_uri == "http://data.europa.eu/esco/skill/sql"


def test_al_baraka_bank_and_canva_headings(tmp_path: Path) -> None:
    resolver = _build_test_resolver(tmp_path)
    extractor = HybridSkillExtractor(resolver)
    bank_jd = (
        "Développer et maintenir des applications web liées aux activités bancaires.\n"
        "Assurer l'intégration des application web avec core banking system.\n"
        "Diplômes BAC +5 en informatique, expérience en Développements Web.\n"
    )
    uris = extractor.extract_uris(bank_jd)
    assert "http://data.europa.eu/esco/skill/web" in uris
    assert "dz_custom:core-banking" in uris
    assert "http://data.europa.eu/esco/skill/cs" not in uris

    canva_cv = "S K I L L S\nPython, Docker\nE X P E R I E N C E\nFastAPI\nE D U C A T I O N\nESI\n"
    parsed = parse_cv_text(canva_cv)
    assert set(parsed.sections.keys()) >= {"skills", "experience", "education"}


def test_parse_english_and_two_column_pdf_cv(tmp_path: Path) -> None:
    resolver = _build_test_resolver(tmp_path)
    extractor = HybridSkillExtractor(resolver)
    pdf_path = tmp_path / "candidate_cv.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((30, 80), "Skills\nk8s\ntf\nNext.js")
    page.insert_text((30, 200), "Education\nESI Algiers")
    page.insert_text((30, 320), "Languages\nFrench, English")
    page.insert_text((310, 80), "Experience\nFastAPI and Machine Learning")
    page.insert_text((310, 200), "Projects\nApprentissage automatique")
    page.insert_text((310, 320), "Summary\nPython engineer")
    doc.save(pdf_path)
    doc.close()

    parsed = parse_cv(pdf_path)
    assert "skills" in parsed.sections
    assert "experience" in parsed.sections
    assert "education" in parsed.sections
    assert parsed.raw_text.index("Next.js") < parsed.raw_text.index("Summary")

    extracted = extractor.extract_from_cv(parsed)
    uris = [item.skill_uri for item in extracted]
    assert uris.count("http://data.europa.eu/esco/skill/ml") == 1
    assert "dz_custom:kubernetes" in uris
    assert "dz_custom:tensorflow" in uris
    assert "dz_custom:nextjs" in uris


def test_it_support_french_jd_extracts_rich_stack(tmp_path: Path) -> None:
    resolver = _build_test_resolver(tmp_path)
    extractor = HybridSkillExtractor(resolver)
    it_support_jd = (
        "Réceptionner et qualifier les demandes via l'outil de ticketing (ITSM, GLPI).\n"
        "Assister les utilisateurs (environnement Windows, suite bureautique, Office 365).\n"
        "Diagnostiquer les pannes matérielles, escalade Système, Réseau, ERP.\n"
        "Assurer la masterisation, images masters, clonage et déploiement de logiciels.\n"
        "Maintenir l'inventaire physique et logique dans la CMDB / gestion de parc.\n"
        "Veiller aux imprimantes réseau, switchs de brassage, bornes Wi-Fi, câblage réseau.\n"
        "Maîtrise de Windows 10/11, macOS/Linux, adressage IP, DHCP, DNS, VPN.\n"
        "Rédiger des procédures de dépannage et guides utilisateurs."
    )
    extracted = {resolver.get_skill(u).label_en for u in extractor.extract_uris(it_support_jd)}
    expected = {
        "ITSM & Ticketing (GLPI)",
        "IT Asset Management & CMDB",
        "Windows 10/11",
        "macOS",
        "Linux",
        "Microsoft 365 / Office 365",
        "TCP/IP, DHCP & DNS",
        "Wi-Fi & Wireless Networking",
        "Network Cabling & Switching",
        "OS Imaging & Software Deployment",
        "Hardware & Software Troubleshooting",
        "Enterprise Resource Planning (ERP)",
    }
    assert expected.issubset(extracted)
    assert len(extracted) >= 12


def test_real_algerian_pdf_cvs_if_present() -> None:
    cvs_dir = Path("data/raw/algeria_eval/cvs")
    canonical_path = Path("data/processed/canonical_skills.parquet")
    if not cvs_dir.exists() or not canonical_path.exists():
        pytest.skip("Real Algerian CVs or canonical_skills.parquet not present.")
    resolver = SkillResolver.from_parquet(canonical_path)
    extractor = HybridSkillExtractor(resolver)
    pdfs = sorted(cvs_dir.glob("*.pdf"))
    assert len(pdfs) == 10
    for pdf in pdfs:
        parsed = parse_cv(pdf)
        assert len(parsed.raw_text) > 500
        assert "\uf0b7" not in parsed.raw_text
        skills = extractor.extract_from_cv(parsed)
        assert all(not s.is_umbrella for s in skills)
        assert all("Source (" not in s.label_en for s in skills)
        if "geotech" in pdf.name:
            assert len(skills) == 0
        else:
            assert len(skills) >= 5
        if pdf.name in {
            "cv_06_franglais_esisba_ml_canva_2col.pdf",
            "cv_09_fr_bejaia_it_word_2col.pdf",
        }:
            assert len(parsed.sections) >= 2
