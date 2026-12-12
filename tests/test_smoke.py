from typer.testing import CliRunner

import dz_skill_gap
import dz_skill_gap.data
import dz_skill_gap.eval
import dz_skill_gap.matching
import dz_skill_gap.parsing
import dz_skill_gap.taxonomy
from dz_skill_gap.cli import app


def test_package_imports_and_version() -> None:
    assert dz_skill_gap.__version__ == "0.1.0"
    assert dz_skill_gap.data is not None
    assert dz_skill_gap.taxonomy is not None
    assert dz_skill_gap.parsing is not None
    assert dz_skill_gap.matching is not None
    assert dz_skill_gap.eval is not None


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output
