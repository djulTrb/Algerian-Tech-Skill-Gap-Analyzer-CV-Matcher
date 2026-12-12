from pathlib import Path

import polars as pl

from dz_skill_gap.data.audit import (
    _count_algeria_eval_samples,
    compute_matching_split_stats,
    detect_language,
    is_tech_job,
)


def test_detect_language_french_english_mixed_and_other() -> None:
    fr_text = (
        "Nous recherchons un développeur avec une solide expérience en Java et dans la gestion."
    )
    en_text = "We are looking for a developer with strong experience in Python for our team."
    mixed_text = (
        "Nous recherchons un engineer with strong experience dans la conception and the deployment."
    )
    assert detect_language(fr_text) == "fr"
    assert detect_language(en_text) == "en"
    assert detect_language(mixed_text) == "mixed"
    assert detect_language("Java SQL Docker") == "other"


def test_is_tech_job_distinguishes_bilingual_tech_and_non_tech() -> None:
    assert is_tech_job("Ingénieur Développeur Java JEE Full Stack", None, "Spring Hibernate VueJS")
    assert is_tech_job("Data Engineer", None, "Python Spark SQL")
    assert is_tech_job("DevOps Engineer", "Full-stack Engineering", "")
    assert is_tech_job("Ingénieur", "Engineering", "Python, Docker, PostgreSQL, FastAPI")
    assert not is_tech_job(
        "Business Development Manager After Sales",
        None,
        "Développement commercial réseau après-vente automobile.",
    )
    assert not is_tech_job(
        "Ingénieur En Génie Civil",
        "Engineering",
        "Suivi des travaux de chantier et béton armé.",
    )
    assert not is_tech_job(
        "Responsable Développement Pharmaceutique",
        None,
        "Affaires réglementaires et enregistrement médicaments.",
    )
    noisy_url = (
        "https://emploitic.com/entreprises/strong-finance/offres-d-emploi/"
        "informatique-telecom-internet/"
        "developpeurse-full-stack-typescript-poncelet-scope-modules-manda-ubp07"
    )
    assert is_tech_job(
        noisy_url,
        None,
        "Cabinet expertise comptable avec stack TypeScript, PostgreSQL, Next.js et React.",
    )
    bizdev_url = (
        "https://emploitic.com/entreprises/stellantis-el-djazair/offres-d-emploi/"
        "distribution-commerce/business-developpement-manager-after-sales-91a2g"
    )
    assert not is_tech_job(
        bizdev_url,
        None,
        "Développer la satisfaction client, pièces de rechange et KPI atelier.",
    )
    assert is_tech_job("Développeur Senior", None, "Maîtrise de PL/SQL, C#, C++ et Next.js.")


def test_compute_matching_split_stats_prevents_leakage_deterministically() -> None:
    rows = [{"candidate_id": f"c{c}", "job_id": f"j{j}"} for c in range(30) for j in range(6)]
    df = pl.DataFrame(rows)
    first = compute_matching_split_stats(df)
    second = compute_matching_split_stats(df)

    assert first == second
    assert first.candidate_overlap_count == 0
    assert first.dual_job_overlap_count == 0
    assert (
        first.candidate_grouped_pairs.train
        + first.candidate_grouped_pairs.val
        + first.candidate_grouped_pairs.test
    ) == 180
    assert (
        first.dual_disjoint_pairs.train
        + first.dual_disjoint_pairs.val
        + first.dual_disjoint_pairs.test
    ) > 0


def test_count_algeria_eval_samples_parses_structured_jd_headings(tmp_path: Path) -> None:
    content = (
        "# Master Index\n\nIntro summary\n\n"
        "### JD-01 — Développeur Java (Protid Systems)\n"
        "Spring Boot, Hibernate, SQL.\n\n"
        "### JD-02 — Data Analyst Python (CAN Hygiène)\n"
        "Python, Power BI, SQL.\n"
    )
    (tmp_path / "algerian_job_descriptions_real.md").write_text(content, encoding="utf-8")
    assert _count_algeria_eval_samples(tmp_path) == (2, 2)
