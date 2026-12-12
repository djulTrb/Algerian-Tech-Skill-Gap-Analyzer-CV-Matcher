from pathlib import Path
from typing import Annotated

import typer

from dz_skill_gap import __version__
from dz_skill_gap.data.audit import run_data_audit
from dz_skill_gap.data.ingest import ingest_huggingface_datasets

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
