from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageCounts:
    """Counts of postings across French, English, mixed, and other languages."""

    fr: int
    en: int
    mixed: int
    other: int


@dataclass(frozen=True)
class SplitBucketStats:
    """Row or entity counts across train, validation, and test splits."""

    train: int
    val: int
    test: int


@dataclass(frozen=True)
class MatchingSplitAudit:
    """Leakage-free split comparison for the job-resume matching benchmark."""

    candidate_grouped_pairs: SplitBucketStats
    candidate_grouped_candidates: SplitBucketStats
    dual_disjoint_pairs: SplitBucketStats
    dual_disjoint_candidates: SplitBucketStats
    dual_disjoint_jobs: SplitBucketStats
    dual_disjoint_candidates_ge5: int
    candidate_overlap_count: int
    dual_job_overlap_count: int


@dataclass(frozen=True)
class EmploiticAudit:
    """Profiling metrics for the Algerian Emploitic job corpus."""

    total_rows: int
    tech_rows: int
    all_languages: LanguageCounts
    tech_languages: LanguageCounts
    top_tech_terms: tuple[tuple[str, int], ...]
    word_count_p50: float
    word_count_p90: float
    tech_word_count_p50: float
    tech_word_count_p90: float


@dataclass(frozen=True)
class MatchingAudit:
    """Profiling metrics for the Saharsha11 job-resume matching benchmark."""

    cv_count: int
    job_count: int
    match_count: int
    label_strength_counts: dict[str, int]
    cv_wc_p50: float
    cv_wc_p90: float
    job_wc_p50: float
    job_wc_p90: float
    split_audit: MatchingSplitAudit


@dataclass(frozen=True)
class SecondarySourcesAudit:
    """Inventory counts for Kaggle, ESCO v1.2.1 EN/FR, and Algerian eval samples."""

    kaggle_total_rows: int
    kaggle_tech_rows: int
    kaggle_unique_roles: int
    kaggle_tech_roles: int
    esco_en_skills: int
    esco_fr_skills: int
    esco_shared_uris: int
    esco_digital_skills: int
    algeria_eval_total: int
    algeria_eval_tech: int


def _format_pct(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def _render_language_rows(label: str, counts: LanguageCounts, total: int) -> str:
    return (
        f"| {label} | {counts.fr} ({_format_pct(counts.fr, total)}) | "
        f"{counts.en} ({_format_pct(counts.en, total)}) | "
        f"{counts.mixed} ({_format_pct(counts.mixed, total)}) | "
        f"{counts.other} ({_format_pct(counts.other, total)}) |"
    )


def _render_emploitic_section(emploitic: EmploiticAudit) -> list[str]:
    top_terms_rows = "\n".join(
        f"| {idx} | `{term}` | {count} |"
        for idx, (term, count) in enumerate(emploitic.top_tech_terms, start=1)
    )
    return [
        "## 1. Algerian Corpus (`emploitic` from `Shifat2110724169/job-market-intel-corpus`)",
        f"- **Total Emploitic postings:** {emploitic.total_rows:,}",
        (
            f"- **Filtered tech postings:** {emploitic.tech_rows:,} "
            f"({_format_pct(emploitic.tech_rows, emploitic.total_rows)})"
        ),
        (
            f"- **Description length (words):** all p50={emploitic.word_count_p50:.0f} / "
            f"p90={emploitic.word_count_p90:.0f}; tech p50={emploitic.tech_word_count_p50:.0f}"
            f" / p90={emploitic.tech_word_count_p90:.0f}"
        ),
        (
            "- **Tech filter rule:** keeps explicit IT categories (`Full-stack Engineering`, "
            "`Data & AI`, `IT & Security`, `Backend Engineering`) plus bilingual FR/EN tech "
            "titles/stack signals while guarding against non-IT `Engineering` (civil, HVAC, "
            "HSE, electromechanical) and commercial/pharma roles."
        ),
        "",
        "### Language Breakdown (Heuristic Lexical Classifier)",
        "| Subset | FR | EN | Mixed (FR+EN) | Other |",
        "|---|---:|---:|---:|---:|",
        _render_language_rows("All Emploitic", emploitic.all_languages, emploitic.total_rows),
        _render_language_rows("Filtered Tech", emploitic.tech_languages, emploitic.tech_rows),
        "",
        "### Top Raw Tech Terms in Filtered Emploitic Postings",
        "| Rank | Term | Tech Postings |",
        "|---:|---|---:|",
        top_terms_rows,
        "",
    ]


def _render_matching_section(matching: MatchingAudit) -> list[str]:
    sa = matching.split_audit
    labels = matching.label_strength_counts
    return [
        "## 2. Matching Benchmark (`Saharsha11/job-resume-matching`)",
        (
            f"- **Counts:** {matching.cv_count:,} CVs, {matching.job_count:,} jobs, "
            f"{matching.match_count:,} labeled pairs"
        ),
        (
            f"- **Label strengths:** `strong_positive`={labels.get('strong_positive', 0):,}, "
            f"`medium_positive`={labels.get('medium_positive', 0):,}, "
            f"`weak_positive`={labels.get('weak_positive', 0):,}"
        ),
        (
            f"- **Word counts:** CV p50={matching.cv_wc_p50:.0f} / "
            f"p90={matching.cv_wc_p90:.0f}; JD p50={matching.job_wc_p50:.0f} / "
            f"p90={matching.job_wc_p90:.0f}"
        ),
        "",
        "### Leakage-Free Train / Val / Test Split Options (70 / 15 / 15)",
        "| Strategy | Train Pairs | Val Pairs | Test Pairs | Candidate Overlap | Job Overlap |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Candidate-grouped | {sa.candidate_grouped_pairs.train:,} | "
            f"{sa.candidate_grouped_pairs.val:,} | {sa.candidate_grouped_pairs.test:,} | "
            f"{sa.candidate_overlap_count} | shared pool |"
        ),
        (
            f"| Dual-disjoint (cand + job) | {sa.dual_disjoint_pairs.train:,} | "
            f"{sa.dual_disjoint_pairs.val:,} | {sa.dual_disjoint_pairs.test:,} | "
            f"{sa.candidate_overlap_count} | {sa.dual_job_overlap_count} |"
        ),
        (
            f"- **Dual-disjoint candidates with >=5 matches:** "
            f"{sa.dual_disjoint_candidates_ge5:,} (candidates: "
            f"{sa.dual_disjoint_candidates.train:,} / {sa.dual_disjoint_candidates.val:,} / "
            f"{sa.dual_disjoint_candidates.test:,}; jobs: "
            f"{sa.dual_disjoint_jobs.train:,} / {sa.dual_disjoint_jobs.val:,} / "
            f"{sa.dual_disjoint_jobs.test:,})"
        ),
        (
            "- **Recommendation:** Evaluate retrieval ranking (`NDCG@5`, `MRR`, Spearman) on "
            "**Candidate-grouped** (preserves full per-candidate ranking lists against all "
            "1,164 jobs) and run **Dual-disjoint** as the strict zero-leakage generalization "
            "check."
        ),
        "",
    ]


def _render_secondary_and_models(
    emploitic: EmploiticAudit,
    matching: MatchingAudit,
    secondary: SecondarySourcesAudit,
) -> list[str]:
    jd_p90 = f"{matching.job_wc_p90:.0f}"
    dz_p90 = f"{emploitic.tech_word_count_p90:.0f}"
    return [
        "## 3. Secondary Catalog, ESCO v1.2.1 & Real Algerian Eval Samples",
        (
            f"- **Kaggle 2025 role catalog:** {secondary.kaggle_total_rows:,} rows "
            f"({secondary.kaggle_unique_roles} roles) -> {secondary.kaggle_tech_rows:,} tech "
            f"rows ({secondary.kaggle_tech_roles} tech roles)"
        ),
        (
            f"- **ESCO v1.2.1:** {secondary.esco_en_skills:,} EN skills, "
            f"{secondary.esco_fr_skills:,} FR skills, {secondary.esco_shared_uris:,} shared "
            f"`conceptUri` links, {secondary.esco_digital_skills:,} digital collection skills"
        ),
        (
            f"- **Real Algerian eval (`algeria_eval`):** {secondary.algeria_eval_total} "
            f"scraped Emploitic JDs ({secondary.algeria_eval_tech} tech, "
            f"{secondary.algeria_eval_total - secondary.algeria_eval_tech} non-tech negative "
            "control)"
        ),
        "",
        "## 4. Proposed Cleaned Schemas",
        (
            "- `data/processed/canonical_skills.parquet`: `skill_uri`, `label_en`, `label_fr`, "
            "`alt_labels_en`, `alt_labels_fr`, `is_digital`, `aliases`, `dz_postings_count`"
        ),
        (
            "- `data/processed/algerian_tech_jobs.parquet`: `source_job_id`, `title_original`, "
            "`title_en`, `company_name`, `language`, `description_clean`, `skills_raw`"
        ),
        (
            "- `data/processed/matching_splits/`: grouped `train`/`val`/`test` Parquet tables "
            "for `cv`, `job`, and `matches` (omitting precomputed upstream embeddings)"
        ),
        "",
        "## 5. Bilingual Bi-Encoder Choice (`intfloat/multilingual-e5-base` vs. `BAAI/bge-m3`)",
        (
            "| Model | Params | Max Tokens | Practical Fit for Observed Lengths "
            f"(JD p90={jd_p90} words, DZ p90={dz_p90} words) | Colab T4 Speed |"
        ),
        "|---|---:|---:|---|---|",
        (
            "| `intfloat/multilingual-e5-base` | 278M | 512 | "
            "Fits Algerian tech JD p90 cleanly; truncates long English `job.csv` tails "
            "(>~380 words) unless chunked | Fast (~3–5x) |"
        ),
        (
            "| `BAAI/bge-m3` | 568M | 8192 | Covers full `job.csv` p90 without truncation; "
            "strong FR/EN retrieval + fine-tuning headroom | Moderate (~16 GB T4 fits fp16) |"
        ),
        "",
    ]


def render_audit_markdown(
    emploitic: EmploiticAudit,
    matching: MatchingAudit,
    secondary: SecondarySourcesAudit,
) -> str:
    """Render the complete Checkpoint 2 data audit report in Markdown."""
    lines = [
        "# Data Audit & Schema Proposal (Part 1 — Checkpoint 2)",
        "",
        *_render_emploitic_section(emploitic),
        *_render_matching_section(matching),
        *_render_secondary_and_models(emploitic, matching, secondary),
    ]
    return "\n".join(lines)
