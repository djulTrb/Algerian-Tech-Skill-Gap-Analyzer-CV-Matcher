import re
from collections import Counter
from pathlib import Path

import polars as pl

from dz_skill_gap.data.audit_report import (
    EmploiticAudit,
    LanguageCounts,
    MatchingAudit,
    MatchingSplitAudit,
    SecondarySourcesAudit,
    SplitBucketStats,
    render_audit_markdown,
)
from dz_skill_gap.data.filters import (
    assign_grouped_split,
    detect_language,
    extract_top_tech_terms,
    is_tech_job,
)

__all__ = [
    "EmploiticAudit",
    "LanguageCounts",
    "MatchingAudit",
    "MatchingSplitAudit",
    "SecondarySourcesAudit",
    "SplitBucketStats",
    "assign_grouped_split",
    "audit_emploitic",
    "audit_matching_benchmark",
    "audit_secondary_sources",
    "compute_matching_split_stats",
    "detect_language",
    "is_tech_job",
    "render_audit_markdown",
    "run_data_audit",
]


def _count_languages(texts: list[str]) -> LanguageCounts:
    counts = Counter(detect_language(text) for text in texts)
    return LanguageCounts(
        fr=counts.get("fr", 0),
        en=counts.get("en", 0),
        mixed=counts.get("mixed", 0),
        other=counts.get("other", 0),
    )


def _word_quantiles(frame: pl.DataFrame, column: str) -> tuple[float, float]:
    lengths = frame.select(pl.col(column).fill_null("").str.split(" ").list.len().alias("wc"))["wc"]
    p50 = lengths.median()
    p90 = lengths.quantile(0.9)
    p50_val = float(p50) if isinstance(p50, (int, float)) else 0.0
    p90_val = float(p90) if isinstance(p90, (int, float)) else 0.0
    return p50_val, p90_val


def audit_emploitic(emploitic_dir: Path) -> EmploiticAudit:
    """Profile row counts, tech filtering, languages, and tech terms on Emploitic."""
    shards = sorted(emploitic_dir.glob("shards/source=emploitic/**/*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No Emploitic Parquet shards found in {emploitic_dir}")
    frame = pl.concat([pl.read_parquet(path) for path in shards])
    rows = frame.select(
        [
            pl.col("title_original").fill_null(""),
            pl.col("job_category"),
            pl.col("description_clean").fill_null(""),
        ]
    ).iter_rows()
    tech_mask = [is_tech_job(title, cat, desc) for title, cat, desc in rows]
    tech_frame = frame.filter(pl.Series(tech_mask))
    all_texts = frame.select(pl.col("description_clean").fill_null("")).to_series().to_list()
    tech_texts = [
        f"{t} {d} {s}".strip()
        for t, d, s in tech_frame.select(
            [
                pl.col("title_original").fill_null(""),
                pl.col("description_clean").fill_null(""),
                pl.col("skills_normalized").fill_null(""),
            ]
        ).iter_rows()
    ]
    all_p50, all_p90 = _word_quantiles(frame, "description_clean")
    tech_p50, tech_p90 = _word_quantiles(tech_frame, "description_clean")
    return EmploiticAudit(
        total_rows=frame.height,
        tech_rows=tech_frame.height,
        all_languages=_count_languages(all_texts),
        tech_languages=_count_languages(
            tech_frame.select(pl.col("description_clean").fill_null("")).to_series().to_list()
        ),
        top_tech_terms=extract_top_tech_terms(tech_texts),
        word_count_p50=all_p50,
        word_count_p90=all_p90,
        tech_word_count_p50=tech_p50,
        tech_word_count_p90=tech_p90,
    )


def _bucket_counts(splits: list[str]) -> SplitBucketStats:
    counts = Counter(splits)
    return SplitBucketStats(
        train=counts.get("train", 0),
        val=counts.get("val", 0),
        test=counts.get("test", 0),
    )


def _cross_split_overlap(items: dict[str, set[str]]) -> int:
    seen: set[str] = set()
    overlaps = 0
    for split_set in items.values():
        overlaps += len(seen & split_set)
        seen |= split_set
    return overlaps


def compute_matching_split_stats(matches_df: pl.DataFrame) -> MatchingSplitAudit:
    """Compute candidate-grouped and strict dual-disjoint split statistics."""
    cand_map = {
        str(cid): assign_grouped_split(f"cand:{cid}")
        for cid in matches_df["candidate_id"].unique().to_list()
    }
    job_map = {
        str(jid): assign_grouped_split(f"job:{jid}")
        for jid in matches_df["job_id"].unique().to_list()
    }
    enriched = matches_df.with_columns(
        pl.col("candidate_id").cast(pl.Utf8).replace(cand_map).alias("cand_split"),
        pl.col("job_id").cast(pl.Utf8).replace(job_map).alias("job_split"),
    )
    dual = enriched.filter(pl.col("cand_split") == pl.col("job_split"))
    cand_buckets: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for cid, split in cand_map.items():
        cand_buckets[split].add(cid)
    dual_cands: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    dual_jobs: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for cid, jid, split in dual.select(["candidate_id", "job_id", "cand_split"]).iter_rows():
        dual_cands[str(split)].add(str(cid))
        dual_jobs[str(split)].add(str(jid))
    ge5 = int(dual.group_by("candidate_id").len().filter(pl.col("len") >= 5).height)
    return MatchingSplitAudit(
        candidate_grouped_pairs=_bucket_counts(enriched["cand_split"].to_list()),
        candidate_grouped_candidates=_bucket_counts(list(cand_map.values())),
        dual_disjoint_pairs=_bucket_counts(dual["cand_split"].to_list()),
        dual_disjoint_candidates=SplitBucketStats(
            len(dual_cands["train"]), len(dual_cands["val"]), len(dual_cands["test"])
        ),
        dual_disjoint_jobs=SplitBucketStats(
            len(dual_jobs["train"]), len(dual_jobs["val"]), len(dual_jobs["test"])
        ),
        dual_disjoint_candidates_ge5=ge5,
        candidate_overlap_count=_cross_split_overlap(cand_buckets),
        dual_job_overlap_count=_cross_split_overlap(dual_jobs),
    )


def audit_matching_benchmark(matching_dir: Path) -> MatchingAudit:
    """Profile CV, job, and labeled match counts plus split leakage checks."""
    matches_df = pl.read_csv(matching_dir / "matches.csv")
    cv_df = pl.read_csv(matching_dir / "cv.csv", columns=["candidate_id", "resume_text"])
    job_df = pl.read_csv(matching_dir / "job.csv", columns=["job_id", "job_description"])
    label_rows = matches_df.group_by("label_strength").len().iter_rows()
    label_counts = {str(label): int(count) for label, count in label_rows}
    cv_p50, cv_p90 = _word_quantiles(cv_df, "resume_text")
    job_p50, job_p90 = _word_quantiles(job_df, "job_description")
    return MatchingAudit(
        cv_count=cv_df.height,
        job_count=job_df.height,
        match_count=matches_df.height,
        label_strength_counts=label_counts,
        cv_wc_p50=cv_p50,
        cv_wc_p90=cv_p90,
        job_wc_p50=job_p50,
        job_wc_p90=job_p90,
        split_audit=compute_matching_split_stats(matches_df),
    )


def _extract_section_headline(lines: list[str]) -> str:
    for line in lines[:3]:
        if line.startswith("http"):
            return line
    generic = {
        "first",
        "second",
        "third",
        "fourth",
        "sixth",
        "seventh",
        "eighth",
        "tenth",
        "eleventh",
        "another",
    }
    for line in lines:
        if line.lower().rstrip(":") not in generic:
            return line
    return " ".join(lines[:2])


def _split_eval_jd_sections(text: str) -> list[str]:
    if re.search(r"(?m)^###\s+JD-\d+", text):
        parts = re.split(r"(?m)^###\s+(?=JD-\d+)", text)
        return [part.strip() for part in parts[1:] if part.strip()]
    return [part.strip() for part in re.split(r"(?m)^#\s+", text) if part.strip()]


def _count_algeria_eval_samples(algeria_eval_dir: Path) -> tuple[int, int]:
    md_files = sorted(algeria_eval_dir.glob("*.md"))
    if not md_files:
        return 0, 0
    total = 0
    tech = 0
    for md_path in md_files:
        sections = _split_eval_jd_sections(md_path.read_text("utf-8"))
        for section in sections:
            total += 1
            lines = [line.strip() for line in section.splitlines() if line.strip()]
            headline = _extract_section_headline(lines)
            if is_tech_job(headline, None, section):
                tech += 1
    return total, tech


def audit_secondary_sources(
    kaggle_dir: Path,
    esco_dir: Path,
    algeria_eval_dir: Path,
) -> SecondarySourcesAudit:
    """Profile Kaggle tech role coverage, ESCO EN/FR URI overlap, and real DZ JDs."""
    kaggle_csvs = sorted(kaggle_dir.glob("*.csv"))
    if not kaggle_csvs:
        raise FileNotFoundError(f"No Kaggle CSV found in {kaggle_dir}")
    kaggle_df = pl.read_csv(kaggle_csvs[0])
    kag_mask = [
        is_tech_job(str(title), None, f"{skills} {resp}")
        for title, skills, resp in kaggle_df.select(
            ["Title", "Skills", "Responsibilities"]
        ).iter_rows()
    ]
    kag_tech = kaggle_df.filter(pl.Series(kag_mask))
    skills_en = pl.read_csv(esco_dir / "en" / "skills_en.csv", infer_schema_length=10000)
    skills_fr = pl.read_csv(esco_dir / "fr" / "skills_fr.csv", infer_schema_length=10000)
    digital_en = pl.read_csv(
        esco_dir / "en" / "digitalSkillsCollection_en.csv", infer_schema_length=10000
    )
    en_uris = set(skills_en["conceptUri"].drop_nulls().to_list())
    fr_uris = set(skills_fr["conceptUri"].drop_nulls().to_list())
    dz_total, dz_tech = _count_algeria_eval_samples(algeria_eval_dir)
    return SecondarySourcesAudit(
        kaggle_total_rows=kaggle_df.height,
        kaggle_tech_rows=kag_tech.height,
        kaggle_unique_roles=kaggle_df["Title"].n_unique(),
        kaggle_tech_roles=kag_tech["Title"].n_unique(),
        esco_en_skills=skills_en.height,
        esco_fr_skills=skills_fr.height,
        esco_shared_uris=len(en_uris & fr_uris),
        esco_digital_skills=digital_en.height,
        algeria_eval_total=dz_total,
        algeria_eval_tech=dz_tech,
    )


def run_data_audit(
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("docs/data_audit.md"),
) -> Path:
    """Run automated data profiling and write the Markdown audit report."""
    emploitic = audit_emploitic(raw_dir / "emploitic")
    matching = audit_matching_benchmark(raw_dir / "job_resume_matching")
    secondary = audit_secondary_sources(
        kaggle_dir=raw_dir / "kaggle",
        esco_dir=raw_dir / "esco",
        algeria_eval_dir=raw_dir / "algeria_eval",
    )
    report = render_audit_markdown(emploitic=emploitic, matching=matching, secondary=secondary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return output_path
