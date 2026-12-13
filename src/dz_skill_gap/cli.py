import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from dz_skill_gap import __version__
from dz_skill_gap.data.audit import run_data_audit
from dz_skill_gap.data.ingest import ingest_huggingface_datasets
from dz_skill_gap.eval.colab_pipeline import prepare_processed_data, run_gpu_embedding_pipeline
from dz_skill_gap.matching.encoder import DEFAULT_ENCODER_MODEL
from dz_skill_gap.service import AnalysisService
from dz_skill_gap.taxonomy.builder import build_canonical_skills

app = typer.Typer(
    name="dz-match",
    help="Algerian graduate tech-skill gap analyzer and CV matcher.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """CLI entrypoint for Algerian tech-skill gap analysis."""


@app.command()
def version() -> None:
    """Print the installed package version."""
    typer.echo(__version__)


@app.command()
def ingest(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Root directory for raw datasets."),
    ] = Path("data/raw"),
) -> None:
    """Download public Hugging Face datasets and prepare raw input directories."""
    result = ingest_huggingface_datasets(raw_dir=raw_dir)
    for shard_path in result.emploitic_shards:
        typer.echo(f"emploitic_shard={shard_path}")
    typer.echo(f"normalized_titles={result.normalized_titles_path}")
    for name, csv_path in result.matching_files.items():
        typer.echo(f"matching_{name}={csv_path}")
    typer.echo(f"esco_dir={result.esco_dir}")
    typer.echo(f"algeria_eval_dir={result.algeria_eval_dir}")


@app.command()
def audit(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Root directory containing raw datasets."),
    ] = Path("data/raw"),
    output: Annotated[
        Path,
        typer.Option("--output", help="Markdown report path."),
    ] = Path("docs/data_audit.md"),
) -> None:
    """Profile raw datasets and generate the Markdown data audit report."""
    report_path = run_data_audit(raw_dir=raw_dir, output_path=output)
    typer.echo(f"audit_report={report_path}")


@app.command("build-taxonomy")
def build_taxonomy(
    esco_dir: Annotated[
        Path,
        typer.Option("--esco-dir", help="Directory containing ESCO en/ and fr/ CSV folders."),
    ] = Path("data/raw/esco"),
    output: Annotated[
        Path,
        typer.Option("--output", help="Output canonical skills Parquet path."),
    ] = Path("data/processed/canonical_skills.parquet"),
) -> None:
    """Build the unified bilingual ESCO and tech-alias canonical skill table."""
    frame = build_canonical_skills(esco_dir=esco_dir, output_path=output)
    typer.echo(f"canonical_skills={output} rows={frame.height}")


@app.command("prepare-data")
def prepare_data(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Root directory containing raw datasets."),
    ] = Path("data/raw"),
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Output directory for processed tables."),
    ] = Path("data/processed"),
) -> None:
    """Build processed taxonomy, Algerian demand tables, role catalog, and splits."""
    outputs = prepare_processed_data(raw_dir=raw_dir, processed_dir=processed_dir)
    for name, path in outputs.items():
        typer.echo(f"{name}={path}")


@app.command("run-gpu-eval")
def run_gpu_eval(
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Root directory containing raw datasets."),
    ] = Path("data/raw"),
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Directory for processed tables."),
    ] = Path("data/processed"),
    artifacts_dir: Annotated[
        Path,
        typer.Option("--artifacts-dir", help="Directory for embeddings and metrics."),
    ] = Path("artifacts"),
    model: Annotated[
        str,
        typer.Option("--model", help="SentenceTransformer model name or local path."),
    ] = DEFAULT_ENCODER_MODEL,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", help="Encoding batch size."),
    ] = 64,
    fine_tune_epochs: Annotated[
        int,
        typer.Option("--fine-tune-epochs", help="Optional contrastive training epochs."),
    ] = 0,
) -> None:
    """Run bilingual bi-encoder embedding generation and offline evaluation."""
    metrics_path = run_gpu_embedding_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        model_name=model,
        batch_size=batch_size,
        fine_tune_epochs=fine_tune_epochs,
    )
    typer.echo(f"eval_metrics={metrics_path}")


@app.command()
def analyze(
    cv: Annotated[
        Path,
        typer.Option("--cv", help="Path to PDF or text CV."),
    ],
    target_role: Annotated[
        str | None,
        typer.Option("--target-role", help="Optional target role title to evaluate against."),
    ] = None,
    jd_file: Annotated[
        Path | None,
        typer.Option("--jd-file", help="Optional path to a custom job description text file."),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Number of top roles to return."),
    ] = 5,
    encoder: Annotated[
        str,
        typer.Option("--encoder", help="Encoder mode: 'bge-m3' or 'tfidf'."),
    ] = "bge-m3",
    lang: Annotated[
        str,
        typer.Option("--lang", help="Output language: 'en' or 'fr'."),
    ] = "en",
    source: Annotated[
        str,
        typer.Option(
            "--source", help="Role source filter: 'all', 'emploitic_dz', or 'kaggle_2025'."
        ),
    ] = "all",
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional path to save JSON analysis output."),
    ] = None,
    processed_dir: Annotated[
        Path,
        typer.Option("--processed-dir", help="Directory containing processed tables."),
    ] = Path("data/processed"),
    artifacts_dir: Annotated[
        Path,
        typer.Option("--artifacts-dir", help="Directory containing role catalog and embeddings."),
    ] = Path("artifacts"),
) -> None:
    """Analyze a CV against Algerian tech roles or a custom job description."""
    service = AnalysisService.from_paths(processed_dir=processed_dir, artifacts_dir=artifacts_dir)
    custom_jd = jd_file.read_text(encoding="utf-8") if jd_file is not None else None
    result = service.analyze_cv(
        cv,
        target_role=target_role,
        custom_jd=custom_jd,
        top_k=top_k,
        encoder_mode=encoder,
        lang=lang,
        source_filter=source,
    )
    payload = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        typer.echo(f"analysis_output={output}")
        return
    typer.echo(payload)


@app.command()
def serve(
    port: Annotated[
        int,
        typer.Option("--port", help="Streamlit server port."),
    ] = 8501,
    host: Annotated[
        str,
        typer.Option("--host", help="Streamlit server address."),
    ] = "localhost",
) -> None:
    """Launch the interactive Streamlit web application."""
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]
    raise typer.Exit(code=subprocess.call(cmd))
