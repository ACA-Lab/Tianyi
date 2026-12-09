"""Restore 17-frame archival-style video with LTX-2.3 on MetaX C500."""

from pathlib import Path

from tianyi.models.ltx_restoration import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_dearchive"

if __name__ == "__main__":
    run_cli(MODEL, __doc__)
