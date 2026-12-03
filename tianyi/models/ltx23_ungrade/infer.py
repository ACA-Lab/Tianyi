"""Restore neutral tones to warm-graded video with the LTX-2.3 Ungrade adapter."""

from pathlib import Path

from tianyi.models.ltx_restoration import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).parent, __doc__)
