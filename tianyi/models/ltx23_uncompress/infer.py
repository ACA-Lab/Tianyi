"""Restore an H.264-compressed 17-frame clip with LTX-2.3 Uncompress."""

from pathlib import Path

from tianyi.models.ltx_restoration import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).parent, __doc__)
