"""Restore color and detail to 17-frame archival-style video."""

from pathlib import Path

from tianyi.models.ltx_restoration import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).parent, __doc__)
