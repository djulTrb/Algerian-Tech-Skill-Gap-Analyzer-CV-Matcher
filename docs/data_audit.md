# Data Audit & Schema Proposal (Part 1 — Checkpoint 2)

## 1. Algerian Corpus (`emploitic` from `Shifat2110724169/job-market-intel-corpus`)
- **Total Emploitic postings:** 3,319
- **Filtered tech postings:** 158 (4.8%)
- **Description length (words):** all p50=226 / p90=388; tech p50=250 / p90=552
- **Tech filter rule:** keeps explicit IT categories (`Full-stack Engineering`, `Data & AI`, `IT & Security`, `Backend Engineering`) plus bilingual FR/EN tech titles/stack signals while guarding against non-IT `Engineering` (civil, HVAC, HSE, electromechanical) and commercial/pharma roles.

### Language Breakdown (Heuristic Lexical Classifier)
| Subset | FR | EN | Mixed (FR+EN) | Other |
|---|---:|---:|---:|---:|
| All Emploitic | 3233 (97.4%) | 75 (2.3%) | 3 (0.1%) | 8 (0.2%) |
| Filtered Tech | 147 (93.0%) | 11 (7.0%) | 0 (0.0%) | 0 (0.0%) |

### Top Raw Tech Terms in Filtered Emploitic Postings
| Rank | Term | Tech Postings |
|---:|---|---:|
| 1 | `erp` | 47 |
| 2 | `sap` | 34 |
| 3 | `sql` | 33 |
| 4 | `python` | 25 |
| 5 | `linux` | 24 |
| 6 | `odoo` | 19 |
| 7 | `git` | 18 |
| 8 | `postgresql` | 16 |
| 9 | `docker` | 15 |
| 10 | `javascript` | 14 |
| 11 | `mysql` | 12 |
| 12 | `power bi` | 11 |
| 13 | `typescript` | 10 |
| 14 | `react` | 9 |
| 15 | `html / css` | 9 |
| 16 | `java` | 8 |
| 17 | `php` | 7 |
| 18 | `kubernetes` | 6 |
| 19 | `node.js` | 6 |
| 20 | `aws` | 5 |
| 21 | `angular` | 4 |
| 22 | `laravel` | 4 |
| 23 | `.net / c#` | 4 |
| 24 | `vue.js` | 4 |
| 25 | `spring` | 2 |

## 2. Matching Benchmark (`Saharsha11/job-resume-matching`)
- **Counts:** 9,544 CVs, 1,167 jobs, 122,560 labeled pairs
- **Label strengths:** `strong_positive`=774, `medium_positive`=70,636, `weak_positive`=51,150
- **Word counts:** CV p50=156 / p90=239; JD p50=464 / p90=916

### Leakage-Free Train / Val / Test Split Options (70 / 15 / 15)
| Strategy | Train Pairs | Val Pairs | Test Pairs | Candidate Overlap | Job Overlap |
|---|---:|---:|---:|---:|---:|
| Candidate-grouped | 85,791 | 18,468 | 18,301 | 0 | shared pool |
| Dual-disjoint (cand + job) | 56,691 | 2,539 | 3,612 | 0 | 0 |
- **Dual-disjoint candidates with >=5 matches:** 4,888 (candidates: 6,625 / 1,156 / 1,234; jobs: 811 / 139 / 173)
- **Recommendation:** Evaluate retrieval ranking (`NDCG@5`, `MRR`, Spearman) on **Candidate-grouped** (preserves full per-candidate ranking lists against all 1,164 jobs) and run **Dual-disjoint** as the strict zero-leakage generalization check.

## 3. Secondary Catalog, ESCO v1.2.1 & Real Algerian Eval Samples
- **Kaggle 2025 role catalog:** 1,068 rows (219 roles) -> 732 tech rows (163 tech roles)
- **ESCO v1.2.1:** 13,960 EN skills, 13,960 FR skills, 13,939 shared `conceptUri` links, 1,284 digital collection skills
- **Real Algerian eval (`algeria_eval`):** 11 scraped Emploitic JDs (10 tech, 1 non-tech negative control)

## 4. Proposed Cleaned Schemas
- `data/processed/canonical_skills.parquet`: `skill_uri`, `label_en`, `label_fr`, `alt_labels_en`, `alt_labels_fr`, `is_digital`, `aliases`, `dz_postings_count`
- `data/processed/algerian_tech_jobs.parquet`: `source_job_id`, `title_original`, `title_en`, `company_name`, `language`, `description_clean`, `skills_raw`
- `data/processed/matching_splits/`: grouped `train`/`val`/`test` Parquet tables for `cv`, `job`, and `matches` (omitting precomputed upstream embeddings)

## 5. Bilingual Bi-Encoder Choice (`intfloat/multilingual-e5-base` vs. `BAAI/bge-m3`)
| Model | Params | Max Tokens | Practical Fit for Observed Lengths (JD p90=916 words, DZ p90=552 words) | Colab T4 Speed |
|---|---:|---:|---|---|
| `intfloat/multilingual-e5-base` | 278M | 512 | Fits Algerian tech JD p90 cleanly; truncates long English `job.csv` tails (>~380 words) unless chunked | Fast (~3–5x) |
| `BAAI/bge-m3` | 568M | 8192 | Covers full `job.csv` p90 without truncation; strong FR/EN retrieval + fine-tuning headroom | Moderate (~16 GB T4 fits fp16) |
