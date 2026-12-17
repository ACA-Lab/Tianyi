"""Restore a dark clip with LTX-2.3 Black Magic on MLU590."""

from pathlib import Path

from tianyi.models.ltx_video_edit import run_cli
from tianyi.platforms.MLU_590.ltx_video_edit import edit_server

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(models / "ltx23_black_magic", __doc__, server=edit_server)
