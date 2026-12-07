"""Restore an H.264-compressed clip with LTX-2.3 Uncompress on MLU590."""

from pathlib import Path

from tianyi.models.ltx_restoration import run_cli
from tianyi.platforms.MLU_590.ltx_restoration import prepare_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "ltx23_uncompress"

if __name__ == "__main__":
    run_cli(MODEL, __doc__, prepare_server)
