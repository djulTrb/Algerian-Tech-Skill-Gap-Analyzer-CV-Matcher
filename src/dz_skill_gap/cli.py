import typer

from dz_skill_gap import __version__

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
