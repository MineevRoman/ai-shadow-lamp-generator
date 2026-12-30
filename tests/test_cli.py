"""Integration tests for Typer CLI commands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from pipeline.cli import app as cli_app
from pipeline.config import PROJECT_ROOT

CAT_IMG = PROJECT_ROOT / "source" / "examples" / "asymmetric_cat.png"
runner = CliRunner()


def test_cli_extract_and_validate(tmp_path: Path) -> None:
    out_dir = tmp_path / "extracted"
    res = runner.invoke(
        cli_app,
        ["extract", str(CAT_IMG), "--out-dir", str(out_dir), "--ai-mode", "never"],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "mask_raw.png").exists()
    assert (out_dir / "mask_bridged.png").exists()
