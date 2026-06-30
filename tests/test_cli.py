import subprocess
import sys


def test_cli_track_help_lists_subcommand():
    out = subprocess.run(
        [sys.executable, "-m", "stockpred", "--help"],
        capture_output=True, text=True,
    )
    assert "track" in out.stdout


def test_cli_export_space_help_lists_subcommand():
    out = subprocess.run(
        [sys.executable, "-m", "stockpred", "--help"],
        capture_output=True, text=True,
    )
    assert "export-space" in out.stdout
