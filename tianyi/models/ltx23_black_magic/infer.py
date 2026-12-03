"""Recover shadow detail in an underexposed 17-frame clip with Black Magic."""

from pathlib import Path

from tianyi.models.ltx_video_edit import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).parent, __doc__)
