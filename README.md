# Algerian Tech-Skill Gap Analyzer & CV Matcher

Matches French and English graduate CVs against Algerian tech job descriptions, ranks missing skills by local Emploitic demand, shows how those skills connect, and builds a 4-week learning plan.

Built around a bilingual ESCO v1.2.1 taxonomy extended with tech, enterprise, and IT-support stacks common in Algeria (WinDev, Merise, Odoo, PL/SQL, ITSM/GLPI, Active Directory, Cisco/Fortinet).

## What it does

- **Parses CVs and job descriptions** from PDF or plain text (handling two-column layouts and French/English phrasing).
- **Scores CV-to-job fit** against a pasted job description, a chosen role, or the top matching roles using TF-IDF on CPU or `BAAI/bge-m3` on GPU.
- **Ranks skill gaps by Algerian demand** so you focus on skills actually asked for in local postings rather than generic buzzwords.
- **Renders a 3-column skill graph & 4-week plan** showing matched skills, missing requirements, bridge skills, and weekly project milestones (offline by default, or powered by Gemini when an API key is configured).

## Architecture

```mermaid
flowchart LR
    A[CV PDF / TXT] --> B[PyMuPDF + Hybrid ESCO Extractor]
    B --> C[AnalysisService: TF-IDF / bge-m3]
    C --> D[Skill Graph & 4-Week Planner]
    D --> E[CLI / Streamlit UI]
```

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

1. **Clone and install dependencies**

   ```bash
   git clone https://github.com/djulTrb/Algerian-Tech-Skill-Gap-Analyzer-CV-Matcher.git
   cd Algerian-Tech-Skill-Gap-Analyzer-CV-Matcher
   uv sync --extra app
   ```

2. **Optional: configure Gemini for LLM roadmaps**

   The planner works offline out of the box. If you want Gemini-generated project plans:

   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env
   ```

3. **Ingest datasets and build local tables**

   ```bash
   HF_HUB_DISABLE_XET=1 uv run dz-match ingest
   ```

   Download the ESCO v1.2.1 CSV bundles (English and French) from the [ESCO Download Portal](https://esco.ec.europa.eu/en/use-esco/download) into `data/raw/esco/en/` and `data/raw/esco/fr/`, then run:

   ```bash
   uv run dz-match prepare-data
   ```

4. **Run the web app or CLI**

   ```bash
   uv run dz-match serve
   ```

   Or analyze a CV directly from the terminal:

   ```bash
   uv run dz-match analyze --cv path/to/cv.pdf --jd-file path/to/jd.txt --encoder tfidf
   ```

5. **Optional: generate `BAAI/bge-m3` GPU embeddings**

   Run [notebooks/colab_gpu_runner.ipynb](notebooks/colab_gpu_runner.ipynb) on Google Colab (T4 GPU) to produce `artifacts/role_embeddings.npy`, `artifacts/role_catalog.parquet`, and `artifacts/eval_metrics.json`, then install `--extra ml` to run `bge-m3` locally.

## Datasets & Evaluation

- **Emploitic Algeria shard** (`Shifat2110724169/job-market-intel-corpus`): 3,319 postings filtered to 130 Algerian tech jobs (93% French, 7% English).
- **CV-Job pairs** (`Saharsha11/job-resume-matching`): 9,544 CVs, 1,167 jobs, 122,560 labeled pairs.
- **Taxonomy**: Bilingual ESCO v1.2.1 EN/FR (13,939 skills) + custom Algerian tech aliases (`dz_custom:*`).
- **Role catalog**: 130 Emploitic Algeria tech postings + 170 Kaggle 2025 tech roles (286 active roles after catalog hygiene filtering).

Zero-shot `BAAI/bge-m3` results measured on Colab T4 (`artifacts/eval_metrics.json`, `fine_tune_epochs = 0`):

| Split | Candidates | Pairs | NDCG@5 | MRR | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| `candidate_grouped_test` | 1,420 | 18,301 | 0.8247 | 0.6802 | 0.2514 |
| `dual_disjoint_test` | 1,234 | 3,612 | 0.9614 | 0.6816 | 0.2270 |

## License

Released under the [MIT License](LICENSE).
