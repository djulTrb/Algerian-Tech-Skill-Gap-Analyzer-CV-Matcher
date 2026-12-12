from pathlib import Path
from typing import Annotated

import typer

from dz_skill_gap import __version__
from dz_skill_gap.data.audit import run_data_audit
from dz_skill_gap.data.ingest import ingest_huggingface_datasets
from dz_skill_gap.eval.colab_pipeline import prepare_processed_data, run_gpu_embedding_pipeline
from dz_skill_gap.matching.encoder import DEFAULT_ENCODER_MODEL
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
